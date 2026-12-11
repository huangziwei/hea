"""``hist`` — graphics' ``hist.default`` and ``plot.histogram``.

The breaks, counts and densities are R's: a class count from
``nclass.Sturges`` (or Scott's or Freedman–Diaconis' rule, a number or a
function) made into breaks by ``pretty`` of the range, or the breaks
given; the ``fuzz`` that moves each break by ``1e-7`` of a typical bin
width; ``C_bincount``. The bars are matplotlib rectangles on the breaks.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl

from ._util import resolve_ax, to_value_series


@dataclass(frozen=True)
class Histogram:
    """R's ``"histogram"`` object: ``breaks``, ``counts`` (integers),
    ``density`` (``counts / (n * diff(breaks))``), ``mids``, ``xname`` and
    ``equidist`` (whether the breaks are equally spaced)."""

    breaks: np.ndarray
    counts: np.ndarray
    density: np.ndarray
    mids: np.ndarray
    xname: str
    equidist: bool


def nclass_sturges(x) -> float:
    """grDevices' ``nclass.Sturges``: ``ceiling(log2(length(x)) + 1)``."""
    n = len(x)
    return float(math.ceil(math.log2(n) + 1)) if n else -math.inf


def nclass_scott(x) -> float:
    """grDevices' ``nclass.scott``: the bin width ``h = 3.5 * sd(x) *
    n^(-1/3)`` and ``max(1, ceiling(diff(range(x)) / h))`` classes, 1
    when ``h`` is 0."""
    from .._rpow import _r_pow_scalar
    from .._rsum import r_var

    x = np.asarray(x, dtype=float)
    h = 3.5 * math.sqrt(r_var(x)) * _r_pow_scalar(float(x.size), -1 / 3)
    if math.isnan(h):
        raise ValueError("missing value where TRUE/FALSE needed")
    if h > 0:
        return max(1.0, float(math.ceil((x.max() - x.min()) / h)))
    return 1.0


def nclass_fd(x, digits: int = 5) -> float:
    """grDevices' ``nclass.FD``: the bin width twice the interquartile range
    of ``signif(x, digits)``, else of the ``(al, 1 - al)`` quantiles over
    ``1 - 2*al`` for ``al`` from 1/8 halving down to 1/512, else Scott's
    ``3.5 * sd(x)``; ``ceiling(diff(range(x)) / h * n^(1/3))`` classes, 1
    when ``h`` is 0."""
    from .._rpow import _r_pow_scalar
    from .._rquantile import r_quantile
    from .._rsum import r_var
    from ..R.nmath import fprec

    x = np.asarray(x, dtype=float)
    xs = np.array([fprec(v, digits) for v in x.tolist()])
    q = r_quantile(xs, (0.25, 0.75))
    h = 2 * (q[1] - q[0])
    if h == 0:
        xs = np.sort(xs)
        al, al_min = 1 / 4, 1 / 512
        while h == 0:
            al = al / 2
            if not al >= al_min:
                break
            q = r_quantile(xs, (al, 1 - al))
            h = (q[1] - q[0]) / (1 - 2 * al)
    if h == 0:
        h = 3.5 * math.sqrt(r_var(x))
    if math.isnan(h):
        raise ValueError("missing value where TRUE/FALSE needed")
    if h > 0:
        return float(
            math.ceil((x.max() - x.min()) / h * _r_pow_scalar(float(x.size), 1 / 3))
        )
    return 1.0


_NCLASS = {
    "sturges": nclass_sturges,
    "fd": nclass_fd,
    "freedman-diaconis": nclass_fd,
    "scott": nclass_scott,
}


def bincount(x, breaks, right: bool = True, include_border: bool = True) -> np.ndarray:
    """graphics' ``C_bincount``: for each ``x`` in ``[breaks[0],
    breaks[-1])`` (or at ``breaks[-1]`` with ``include_border``), the bin
    its binary search over ``breaks`` ends in, with ``x`` above a break
    (or, unless ``right``, at it) moving the search up; the counts per
    bin as integers."""
    breaks = np.asarray(breaks, dtype=float)
    nb1 = breaks.size - 1
    counts = np.zeros(max(nb1, 0), dtype=np.int32)
    if nb1 < 1:
        return counts
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    inside = (breaks[0] <= x) & (
        (x < breaks[nb1]) | ((x == breaks[nb1]) & bool(include_border))
    )
    xi = x[inside]
    lo = np.zeros(xi.size, dtype=np.intp)
    hi = np.full(xi.size, nb1, dtype=np.intp)
    active = hi - lo >= 2
    while active.any():
        new = (hi + lo) // 2
        b = breaks[new]
        up = (xi > b) | ((not right) & (xi == b))
        lo = np.where(active & up, new, lo)
        hi = np.where(active & ~up, new, hi)
        active = hi - lo >= 2
    counts += np.bincount(lo, minlength=nb1).astype(np.int32)
    return counts


def _recycled(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R's recycling of two operands to the longer length, with its warning
    when that is not a multiple of the shorter."""
    na, nb = a.size, b.size
    if na == nb or not na or not nb:
        return a, b
    n = max(na, nb)
    if n % min(na, nb):
        warnings.warn(
            "longer object length is not a multiple of shorter object length",
            UserWarning,
            stacklevel=3,
        )
    return np.resize(a, n), np.resize(b, n)


def _length(v) -> int:
    """``length()`` of a ``breaks`` value: one for a string or a function."""
    if isinstance(v, str) or callable(v):
        return 1
    return int(np.size(v))


def hist_default(
    x,
    breaks=None,
    *,
    nclass=None,
    include_lowest: bool = True,
    right: bool = True,
    fuzz: float = 1e-7,
    xname: str = "",
) -> tuple[Histogram, bool]:
    """``hist.default``'s computation: the :class:`Histogram` of the finite
    values of ``x`` and whether ``breaks`` was used as given (a vector of
    breaks, or one a function returned). ``breaks=None`` is R's missing
    ``breaks``: ``nclass`` when that is one number, else ``"Sturges"``."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    use_br = breaks is not None
    if use_br:
        if nclass is not None:
            warnings.warn(
                "'nclass' not used when 'breaks' is specified",
                UserWarning,
                stacklevel=3,
            )
    elif nclass is not None and _length(nclass) == 1:
        breaks = nclass
    if breaks is None:
        breaks = "Sturges"
    nb = _length(breaks)
    use_br = use_br and nb > 1
    if use_br:
        breaks = np.asarray(breaks, dtype=float).ravel()
        breaks = np.sort(breaks[~np.isnan(breaks)])
    else:
        if not include_lowest:
            include_lowest = True
            warnings.warn(
                "'include.lowest' ignored as 'breaks' is not a vector",
                UserWarning,
                stacklevel=3,
            )
        if isinstance(breaks, str):
            from ..R._shared import match_arg

            breaks = _NCLASS[match_arg(breaks.lower(), list(_NCLASS))](x)
        elif callable(breaks):
            breaks = breaks(x)
        if _length(breaks) == 1:
            b = np.asarray(breaks).ravel()[0] if not isinstance(breaks, str) else None
            if not isinstance(b, (int, float, np.integer, np.floating)) or not (
                math.isfinite(b) and b >= 1
            ):
                raise ValueError("invalid number of 'breaks'")
            if b > 1e6:
                warnings.warn(
                    f"'breaks = {float(b):g}' is too large and set to 1e6",
                    UserWarning,
                    stacklevel=3,
                )
                b = 1000000
            from ..R.vector import pretty

            breaks = pretty(
                [x.min(), x.max()] if n else [math.inf, -math.inf], n=b, min_n=1
            )
            nb = breaks.size
            if nb <= 1:
                raise ValueError(
                    "hist.default: pretty() error, breaks="
                    + " ".join(f"{v:g}" for v in breaks)
                )
        else:
            arr = np.asarray(breaks)
            if arr.dtype.kind not in "iuf" or arr.size <= 1:
                raise ValueError(
                    "Invalid breakpoints produced by 'breaks(x)': "
                    + " ".join(str(v) for v in arr.ravel())
                )
            arr = arr.astype(float).ravel()
            breaks = np.sort(arr[~np.isnan(arr)])
            nb = arr.size
            use_br = True
    h = np.diff(breaks)
    from .._rquantile import r_median
    from .._rsum import r_mean

    equidist = (not use_br) or bool(h.max() - h.min() < 1e-7 * r_mean(h))
    if not use_br and np.any(h <= 0):
        raise ValueError("'breaks' are not strictly increasing")
    if not fuzz >= 0:
        raise ValueError("fuzz must be non-negative")
    if nb > 5:
        diddle = fuzz * r_median(h)
    elif nb <= 3:
        diddle = fuzz * (x.max() - x.min() if n else -math.inf)
    else:
        diddle = fuzz * float(h[h > 0].min())
    if right:
        fz = np.r_[-diddle if include_lowest else diddle, np.full(nb - 1, diddle)]
    else:
        fz = np.r_[np.full(nb - 1, -diddle), diddle if include_lowest else -diddle]
    fb, fz = _recycled(breaks, fz)
    counts = bincount(x, fb + fz, right, include_lowest)
    if np.any(counts < 0):
        raise ValueError("negative 'counts'. Internal Error.")
    if int(counts.sum()) < n:
        raise ValueError(
            "some 'x' not counted; maybe 'breaks' do not span range of 'x'"
        )
    c, nh = _recycled(counts.astype(float), n * h)
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = c / nh
    tail = np.delete(breaks, nb - 1) if nb <= breaks.size else breaks
    a, b = _recycled(breaks[1:], tail)
    mids = 0.5 * (a + b)
    return Histogram(breaks, counts, dens, mids, xname, equidist), use_br


def hist(
    x,
    breaks=None,
    *,
    freq=None,
    probability=None,
    include_lowest: bool = True,
    right: bool = True,
    fuzz: float = 1e-7,
    col=None,
    border=None,
    main: str | None = None,
    xlim=None,
    ylim=None,
    xlab: str | None = None,
    ylab: str | None = None,
    plot: bool = True,
    nclass=None,
    warn_unused: bool = True,
    ax=None,
):
    """Histogram of ``x``: graphics' ``hist.default`` and
    ``plot.histogram``.

    Parameters
    ----------
    x : polars Series, numpy array, or list of numbers
        The values; the non-finite ones are dropped.
    breaks
        Unset (R's ``"Sturges"``): ``nclass.Sturges`` classes. A rule
        (``"Sturges"``, ``"Scott"``, ``"FD"``/``"Freedman-Diaconis"``,
        matched case-blind and by prefix), a number of classes or a
        function of ``x`` giving either: breaks from ``pretty(range(x),
        n, min.n = 1)``, so about that many. A vector (or a function
        giving one): the breaks themselves, sorted.
    freq, probability
        ``freq=True`` draws counts, ``freq=False`` densities;
        ``probability`` is ``not freq`` and must agree with ``freq`` when
        both are given. By default counts when the breaks are equally
        spaced; counts of unequal bins draw R's warning about the areas.
    include_lowest, right
        Bins are right-closed ``(a, b]`` with the lowest closed at ``a``,
        or with ``right=False`` left-closed with the highest closed.
    fuzz
        Each break moves by ``fuzz`` times the median bin width (the
        smallest positive one for four or five breaks, the range of ``x``
        for two or three), so that a value that far from a break counts
        as on it.
    col, border
        Bar fill (``"lightgray"``) and edges (``"black"``).
    main, xlab, ylab
        Title (``"Histogram of <name>"``) and axis labels (the Series
        name; ``"Frequency"`` or ``"Density"``).
    xlim, ylim
        Axis limits.
    plot
        ``False``: return the :class:`Histogram` instead of drawing it,
        warning about the drawing arguments given (unless
        ``warn_unused=False``).
    nclass
        With ``breaks`` unset, one number used as ``breaks``.
    ax
        Existing matplotlib ``Axes`` to draw into. A new figure is created
        when ``None``.
    """
    s = to_value_series(x, "hist")
    if not s.dtype.is_numeric():
        raise TypeError("'x' must be numeric")
    name = s.name or ""
    vals = s.cast(pl.Float64).fill_null(np.nan).to_numpy()
    res, _ = hist_default(
        vals,
        breaks,
        nclass=nclass,
        include_lowest=include_lowest,
        right=right,
        fuzz=fuzz,
        xname=name,
    )
    freq1 = freq
    if freq is None:
        freq1 = (not bool(probability)) if probability is not None else res.equidist
    elif probability is not None and bool(probability) == bool(freq):
        raise ValueError("'probability' is an alias for '!freq', however they differ.")
    if not plot:
        if warn_unused:
            given = [
                k
                for k, v in (
                    ("freq", freq),
                    ("probability", probability),
                    ("col", col),
                    ("border", border),
                    ("main", main),
                    ("xlim", xlim),
                    ("ylim", ylim),
                    ("xlab", xlab),
                    ("ylab", ylab),
                    ("ax", ax),
                )
                if v is not None
            ]
            if given:
                names = ", ".join(f"‘{k}’" for k in given)
                warnings.warn(
                    f"argument {names} is not made use of"
                    if len(given) == 1
                    else f"arguments {names} are not made use of",
                    UserWarning,
                    stacklevel=2,
                )
        return res

    if freq1 and not res.equidist:
        warnings.warn(
            "the AREAS in the plot are wrong -- rather use 'freq = FALSE'",
            UserWarning,
            stacklevel=2,
        )
    ax = resolve_ax(ax)
    heights = res.counts.astype(float) if freq1 else res.density
    ax.bar(
        res.breaks[:-1],
        heights,
        width=np.diff(res.breaks),
        align="edge",
        color=col if col is not None else "lightgray",
        edgecolor=border if border is not None else "black",
    )
    if xlab is None:
        xlab = name
    if main is None:
        main = f"Histogram of {name}" if name else ""
    if ylab is None:
        ylab = "Frequency" if freq1 else "Density"
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    ax.set_title(main)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    return ax

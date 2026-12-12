"""scales' break functions (breaks.R, breaks-log.R, minor_breaks.R,
full-seq.R, round-any.R): factories returning a function of a scale's
limits in data space that gives its breaks; the ``minor_breaks_*`` ones a
function of the limits and the major breaks."""

from __future__ import annotations

import math

import numpy as np


class _Named(np.ndarray):
    """A double vector with R's ``names``: breaks a transform labelled
    (``breaks_pretty`` names dates by ``pretty``'s labels)."""

    names: list | None = None

    def __array_finalize__(self, obj):
        self.names = getattr(obj, "names", None)


def with_names(values, names) -> np.ndarray:
    """``values`` as doubles carrying ``names`` (none for None)."""
    out = np.asarray(values, dtype=float)
    if names is None:
        return out
    out = out.view(_Named)
    out.names = list(names)
    return out


def names_of(x) -> list | None:
    """The ``names`` of a vector :func:`with_names` made; None for none."""
    return getattr(x, "names", None)


def round_any(x, accuracy, f=None):
    """scales' ``round_any``: ``f(x / accuracy) * accuracy``, ``f`` R's
    ``round`` by default."""
    from ...R.nmath import fround_vec

    x = np.asarray(x, dtype=float)
    q = x / accuracy
    r = fround_vec(q, 0.0) if f is None else np.vectorize(f, otypes=[float])(q)
    out = np.asarray(r, dtype=float) * accuracy
    return float(out) if out.ndim == 0 else out


def fullseq(rng, size, pad: bool = False) -> np.ndarray:
    """scales' ``fullseq.numeric``: ``seq(round_any(min, size, floor),
    round_any(max, size, ceiling), by = size)``, or the one point widened
    by half a ``size`` each way for a zero range; ``pad`` adds a step at
    each end."""
    from ...R.vector import _seq_by
    from .continuous import _zero_range

    vals = np.asarray(rng, dtype=float).ravel()
    vals = np.sort(vals[~np.isnan(vals)])
    size = float(size)
    if vals.size == 1:
        return vals + size * np.array([-1.0, 1.0]) / 2
    if vals.size != 2:
        raise ValueError("`x` must be length 1 or 2")
    lo, hi = float(vals[0]), float(vals[1])
    if _zero_range(lo, hi):
        return np.array([lo, hi]) + size * np.array([-1.0, 1.0]) / 2
    x = _seq_by(round_any(lo, size, math.floor), round_any(hi, size, math.ceil), size)
    x = np.asarray(x, dtype=float)
    if pad:
        return np.r_[x.min() - size, x, x.max() + size]
    return x


def breaks_width(width, offset=0):
    """scales' ``breaks_width``: every ``width`` over the limits from a
    multiple of it (``fullseq``), shifted by each ``offset`` in turn
    (``offset_by``). Dates, date-times and time spans take their own
    methods, ``width`` and ``offset`` then strings such as ``"2 months"``
    (or numbers of days, or seconds), and give back their kind."""
    offsets = offset if isinstance(offset, (list, tuple, np.ndarray)) else [offset]

    def breaks(x):
        from .temporal import fullseq_temporal, offset_by_temporal, temporal_kind

        if temporal_kind(x) is not None:
            out = fullseq_temporal(x, width)
            for i in offsets:
                out = offset_by_temporal(out, i)
            return out
        out = fullseq(x, width)
        for i in np.atleast_1d(np.asarray(offset, dtype=float)).tolist():
            out = out + i
        return out

    return breaks


def breaks_extended(
    n=5, Q=(1, 5, 2, 2.5, 4, 3), only_loose=False, w=(0.25, 0.2, 0.5, 0.05)
):
    """scales' ``breaks_extended`` (``extended_breaks``): labeling's
    ``extended`` over the range of the finite values, about ``n`` breaks."""
    from ._breaks import extended_breaks as _labeling_extended

    n_default = n

    def breaks(x, n=n_default):
        x = np.asarray(x, dtype=float).ravel()
        x = x[np.isfinite(x)]
        if x.size == 0:
            return np.array([], dtype=float)
        return np.asarray(
            _labeling_extended(
                float(x.min()),
                float(x.max()),
                n,
                Q=tuple(Q),
                only_loose=only_loose,
                weights=tuple(w),
            ),
            dtype=float,
        )

    return breaks


extended_breaks = breaks_extended


def breaks_pretty(n=5, **kwargs):
    """scales' ``breaks_pretty`` (``pretty_breaks``): base's ``pretty``
    with about ``n`` intervals (its other arguments in ``kwargs``); the
    first value alone at a zero range."""
    from ...R.vector import pretty
    from .continuous import _zero_range

    n_default = n

    def breaks(x, n=n_default):
        x = np.asarray(x, dtype=float).ravel()
        if x.size > 0:
            ok = x[~np.isnan(x)]
            if ok.size and _zero_range(float(ok.min()), float(ok.max())):
                return x[:1]
        return pretty(x, n, **kwargs)

    return breaks


pretty_breaks = breaks_pretty


def breaks_exp(n=5, **kwargs):
    """scales' ``breaks_exp``: for a range reaching 3 or more and at
    least 3 wide, the integers counting down from its top to ``n - 1`` of
    them and 0; otherwise :func:`breaks_extended`. The returned function's
    ``n`` is unused, as in scales."""
    n_default = n
    default = breaks_extended(n=n_default, **kwargs)

    def breaks(x, n=n_default):
        x = np.sort(np.maximum(np.asarray(x, dtype=float).ravel(), 0))
        top = math.floor(x[1])
        if top >= 3 and abs(float(np.diff(x)[0])) >= 3:
            out = [top - k + 1.0 for k in range(1, min(top, n_default - 1) + 1)]
            out.append(0.0)
            return np.array(list(dict.fromkeys(out)), dtype=float)
        return default(x)

    return breaks


def breaks_log(n=5, base=10):
    """scales' ``breaks_log`` (``log_breaks``): integer powers of ``base``
    at the widest step leaving ``n - 2`` inside the range, else multiples
    of them (``log_sub_breaks``)."""
    from .transformed import _breaks_log

    n_default = n

    def breaks(x, n=n_default):
        return _breaks_log(x, n=n, base=float(base))

    return breaks


log_breaks = breaks_log


def _loop_breaks(rng, breaks, f) -> np.ndarray:
    """scales' ``loop_breaks``: ``f`` of each interval from the lower
    limit through the breaks to the upper limit, the values unique."""
    breaks = list(np.asarray(breaks, dtype=float).ravel())
    n = len(breaks)
    out: list[float] = []
    pieces = [(rng[0], breaks[0])]
    pieces += [(breaks[i - 1], breaks[i]) for i in range(1, n)]
    pieces.append((breaks[n - 1], rng[1]))
    for a, b in pieces:
        out.extend(np.asarray(f(np.array([a, b], dtype=float)), dtype=float).tolist())
    seen: list[float] = []
    for v in out:
        if not any(v == s or (math.isnan(v) and math.isnan(s)) for s in seen):
            seen.append(v)
    return np.array(seen, dtype=float)


def minor_breaks_width(width, offset):
    """scales' ``minor_breaks_width``: :func:`breaks_width` within each
    interval the major breaks make with the limits."""
    f = breaks_width(width, offset)

    def minor(rng, breaks):
        return _loop_breaks(rng, breaks, f)

    return minor


def minor_breaks_n(n):
    """scales' ``minor_breaks_n``: ``n`` equally spaced values across each
    interval the major breaks make with the limits."""
    from ...R.vector import _seq_default_length_out

    def f(rng):
        return _seq_default_length_out(float(rng[0]), float(rng[1]), math.ceil(n))

    def minor(rng, breaks):
        return _loop_breaks(rng, breaks, f)

    return minor


def regular_minor_breaks(reverse: bool = False):
    """scales' ``regular_minor_breaks``: a function of the major breaks,
    the limits and ``n`` giving ``n - 1`` breaks between each pair of
    majors, extended a step toward each limit (the other way with
    ``reverse``)."""
    from .transformed import _regular_minor_breaks

    def minor(b, limits, n):
        return _regular_minor_breaks(b, limits, n, reverse=reverse)

    return minor


def minor_breaks_log(detail=None, smallest=None):
    """scales' ``minor_breaks_log``: the powers of ten (``detail`` 10),
    with five times them (5) and every multiple (1) from a decade below
    the range to one above; with values at or below 0, those at least
    ``smallest`` mirrored and 0. ``detail`` by default by the number of
    decades: 1 up to 8, 5 up to 15, else 10."""
    if detail is not None and (
        np.ndim(detail) != 0 or float(detail) not in (1.0, 5.0, 10.0)
    ):
        raise ValueError("The `detail` argument must be one of 1, 5 or 10.")
    if smallest is not None and (
        np.ndim(smallest) != 0
        or not math.isfinite(float(smallest))
        or float(smallest) < 1e-100
    ):
        raise ValueError(
            "The `smallest` argument must be a finite, positive, non-zero number."
        )

    def minor(x, *args):
        from ..._rpow import _r_pow_scalar

        x = np.asarray(x, dtype=float).ravel()
        has_negatives = bool(np.any(x <= 0))
        small = None
        if has_negatives:
            large = float(np.max(np.abs(x)))
            small = (
                float(smallest)
                if smallest is not None
                else float(np.min(np.array([1.0, large]) * 0.1))
            )
            x = np.sort(np.array([small * 10, large]))
        start = math.floor(math.log10(float(np.min(x)))) - 1
        end = math.ceil(math.log10(float(np.max(x)))) + 1
        det = detail
        if det is None:
            span = abs(end - start)
            det = 1.0 if span <= 8 else (5.0 if span <= 15 else 10.0)
        det = float(det)
        ladder = np.array(
            [_r_pow_scalar(10.0, float(k)) for k in range(start, end + 1)]
        )
        tens = ladder if det in (10.0, 5.0, 1.0) else np.array([])
        fives = 5 * ladder if det in (5.0, 1.0) else np.array([])
        ones = np.array([])
        if det == 1.0:
            ones = np.outer(np.arange(1, 10, dtype=float), ladder).ravel(order="F")
            exclude = set(tens.tolist()) | set(fives.tolist())
            ones = np.array(
                list(dict.fromkeys(v for v in ones.tolist() if v not in exclude)),
                dtype=float,
            )
        if has_negatives:
            tens = tens[tens >= small]
            tens = np.concatenate([tens, -tens, [0.0]])
            fives = fives[fives >= small]
            fives = np.concatenate([fives, -fives])
            ones = ones[ones >= small]
            ones = np.concatenate([ones, -ones])
        return np.concatenate([tens, fives, ones])

    return minor

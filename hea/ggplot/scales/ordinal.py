"""``scale_x/y_discrete`` (``scale_*_ordinal``): ggplot2's
``ScaleDiscretePosition`` with scales' ``DiscreteRange``.

A discrete value maps to the position ``palette(length(limits))`` gives
its place among the limits (``seq_len``: 1, 2, ...), and a value outside
them to NA. Continuous values pass through unchanged and train a separate
continuous range, which can widen the axis beyond the expanded discrete
limits.

The levels are trained as scales' ``discrete_range`` does: a factor's
used levels in level order, other values sorted (R's collation, NA last);
a scale first trained on a factor appends new levels, otherwise the union
is sorted again. ``limits=`` is ``None`` (the trained levels), a list (the
levels and their order) or a callable of the trained levels
(``limits=reversed`` for ggplot2's ``limits = rev``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ..._polars_compat import cat_pool
from .._util import _WAIVER, is_waiver
from .continuous import _zero_range, expansion4
from .scale import Scale

_FACTOR_DTYPES = (pl.Categorical, pl.Enum)


def _seq_len(n):
    """R's ``seq_len``, the discrete position scales' palette."""
    return np.arange(1, n + 1, dtype=np.int32)


def is_discrete_dtype(dtype) -> bool:
    """ggplot2's ``is_discrete``: a factor, character or logical vector
    (an all-NA column is logical in R)."""
    return dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean, pl.Null)


def _as_chr(v):
    """R's ``as.character`` of one value, ``None`` for NA."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (float, np.floating)):
        from ..._rformat import r_as_character_double

        return r_as_character_double(float(v))
    return str(v)


def chr_series(s: pl.Series) -> pl.Series:
    """``as.character(x)`` of a discrete series as a string series."""
    if s.dtype == pl.Boolean:
        return s.replace_strict(
            {True: "TRUE", False: "FALSE"}, default=None, return_dtype=pl.Utf8
        )
    return s.cast(pl.Utf8)


def _sort_chr(values, na_rm: bool) -> list:
    """``sort(x, na.last = if (na.rm) NA else TRUE)`` of a character vector
    under R's collation."""
    from ...formula import _factor_sort_key

    out = sorted((v for v in values if v is not None), key=_factor_sort_key)
    if not na_rm and any(v is None for v in values):
        out.append(None)
    return out


def _clevels(s: pl.Series, drop: bool, na_rm: bool) -> list:
    """scales' ``clevels``: a factor's levels (the used ones with ``drop``)
    with NA appended when present, else the sorted unique values."""
    if s.dtype in _FACTOR_DTYPES:
        full = cat_pool(s).to_list()
        if drop or s.dtype != pl.Enum:
            # a Categorical's pool is process-global, so its levels are the
            # used categories in code order
            codes = s.drop_nulls().to_physical().to_numpy().astype(np.int64)
            values = [full[int(c)] for c in np.unique(codes)]
        else:
            values = list(full)
        if not na_rm and s.null_count() > 0:
            values.append(None)
        return values
    return _sort_chr(chr_series(s).unique().to_list(), na_rm)


def _discrete_range(old, new: pl.Series, drop: bool, na_rm: bool, fct: bool) -> list:
    """scales' ``discrete_range``: the levels of ``new`` added to ``old``.
    Factor levels keep their order, a factor's ahead of others; a union of
    non-factor levels is sorted."""
    new_is_factor = new.dtype in _FACTOR_DTYPES
    old_is_factor = bool(fct)
    new_lv = _clevels(new, drop, na_rm)
    if old is None:
        return new_lv
    if old_is_factor:
        old = [v for v in old if v is not None] + (
            [None] if (not na_rm and None in old) else []
        )
    else:
        old = _sort_chr(old, na_rm)
    if new_is_factor and not old_is_factor:
        old, new_lv = new_lv, old
        old_is_factor = True
    added = []
    for v in new_lv:
        if v not in old and v not in added:
            added.append(v)
    if not added:
        return old
    rng = old + added
    if old_is_factor:
        return rng
    return _sort_chr(rng, na_rm)


def _expand_limits_identity(limits, expand4, coord_limits) -> tuple[float, float]:
    """ggplot2's ``expand_limits_continuous_trans`` under the identity
    transform: non-NA coord limits replace the limits, which
    ``expand_range4`` widens (the width 1 at a zero range); an end whose
    expansion is not finite keeps the limit."""
    lim = [float(v) for v in limits]
    if coord_limits is not None:
        for i in (0, 1):
            c = coord_limits[i]
            if c is not None and not math.isnan(float(c)):
                lim[i] = float(c)
    a, b = lim
    reverse = math.isfinite(a) and math.isfinite(b) and b - a < 0
    if reverse:
        a, b = b, a
    if not (math.isfinite(a) or math.isfinite(b)):
        ea, eb = -math.inf, math.inf
    else:
        m_lo, a_lo, m_hi, a_hi = expand4
        width = 1.0 if _zero_range(a, b) else b - a
        ea, eb = a - (width * m_lo + a_lo), b + (width * m_hi + a_hi)
    rng = [eb, ea] if reverse else [ea, eb]
    return tuple(rng[i] if math.isfinite(rng[i]) else lim[i] for i in (0, 1))


@dataclass
class ScaleOrdinal(Scale):
    expand: Any = _WAIVER
    drop: bool = True
    na_translate: bool = True
    position: str = "left"
    # ``palette(n)``: the positions of the n limits
    palette: Any = _seq_len
    fallback_palette: Any = None
    minor_breaks: Any = _WAIVER
    # ``discrete_scale``'s ``na.value``, which a position scale's map
    # does not use
    na_value: Any = None
    # ``continuous.limits``: the axis's range before expansion, two numbers
    # (an NA one keeping the mapped limits' end) or a function of the
    # mapped limits
    continuous_limits: Any = None
    # an :class:`AxisSecondary`; None for ``waiver()``
    secondary_axis: Any = None
    levels: list | None = field(default=None, init=False, repr=False)
    factor: bool | None = field(default=None, init=False, repr=False)
    range_c: list | None = field(default=None, init=False, repr=False)

    def is_discrete(self) -> bool:
        return True

    def train(self, data) -> None:
        """``ScaleDiscretePosition$train``: discrete values into the levels
        (``DiscreteRange$train(x, drop, na.rm = !na.translate)``), others
        into the continuous range of their finite values."""
        if data is None:
            return
        s = data if isinstance(data, pl.Series) else pl.Series(list(data))
        if len(s) == 0:
            return
        if is_discrete_dtype(s.dtype):
            if self.factor is None:
                self.factor = s.dtype in _FACTOR_DTYPES
            self.levels = _discrete_range(
                self.levels, s, self.drop, not self.na_translate, self.factor
            )
            return
        try:
            arr = np.asarray(s.cast(pl.Float64).to_numpy(), dtype=float)
        except (pl.exceptions.InvalidOperationError, TypeError, ValueError):
            return
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        lo, hi = float(arr.min()), float(arr.max())
        if self.range_c is None:
            self.range_c = [lo, hi]
        else:
            self.range_c = [min(self.range_c[0], lo), max(self.range_c[1], hi)]

    def reset(self) -> None:
        """``ScaleDiscretePosition$reset``: only the continuous range (the
        levels cannot be recovered from mapped data)."""
        self.range_c = None

    def is_empty(self) -> bool:
        return (
            self.levels is None
            and (self.limits is None or callable(self.limits))
            and self.range_c is None
        )

    def get_limits(self) -> list:
        """``ScaleDiscretePosition$get_limits``: ``c(0, 1)`` for an empty
        scale, a callable's limits of the levels, the given limits, or the
        trained levels."""
        if self.is_empty():
            return [0.0, 1.0]
        if callable(self.limits):
            return [_as_chr(v) for v in self.limits(self.levels)]
        if self.limits is not None:
            return [_as_chr(v) for v in self.limits]
        return list(self.levels) if self.levels is not None else []

    def resolved_limits(self) -> list[str]:
        """The limits as axis labels (``"NA"`` for the NA level); empty for
        an empty scale."""
        if self.is_empty():
            return []
        return ["NA" if v is None else v for v in self.get_limits()]

    def _palette_values(self, n: int) -> np.ndarray:
        """``palette(n)``, which must give at least ``n`` numbers."""
        from .._util import _r_vector

        values = self.palette(n)
        if _r_vector(values)[0] not in ("double", "integer"):
            raise ValueError("The `palette` function must return a <numeric> vector.")
        values = np.asarray(values, dtype=float)
        if values.size < n:
            raise ValueError(f"The `palette` function must return at least {n} values.")
        return values

    def map(self, data, limits=None):
        """``ScaleDiscretePosition$map``: a discrete value to the palette's
        position of its place among ``limits`` (the scale's by default; NA
        outside them); a continuous one unchanged, as a double."""
        s = data if isinstance(data, pl.Series) else pl.Series(list(data))
        if not is_discrete_dtype(s.dtype):
            return s.cast(pl.Float64)
        if limits is None:
            limits = self.get_limits()
        values = self._palette_values(len(limits))
        index: dict = {}
        for i, v in enumerate(limits):
            index.setdefault(v, float(values[i]))
        chr_s = chr_series(s)
        na_pos = index.get(None)
        keys = {k: v for k, v in index.items() if k is not None}
        mapped = chr_s.replace_strict(keys, default=None, return_dtype=pl.Float64)
        if na_pos is not None:
            mapped = (
                pl.select(
                    pl.when(chr_s.is_null()).then(pl.lit(na_pos)).otherwise(mapped)
                )
                .to_series()
                .alias(s.name)
            )
        return mapped.fill_null(float("nan")).alias(s.name)

    def dimension(self, expand4=(0.0, 0.0, 0.0, 0.0), coord_limits=None):
        """ggplot2's ``expand_limits_scale`` for a discrete scale: the
        mapped limits' range (or ``continuous_limits``, ranged, of them)
        expanded by ``expand4`` (``c(mult_lo, add_lo, mult_hi, add_hi)``),
        widened by the unexpanded continuous range when there is one;
        ``c(0, 1)`` expanded for an empty scale."""
        limits = self.get_limits()
        mapped = self.map(pl.Series(limits)).to_numpy() if limits else np.array([])
        discrete = (
            (float(np.min(mapped)), float(np.max(mapped))) if mapped.size else None
        )
        if self.continuous_limits is not None:
            discrete = self._continuous_limits(mapped)
        if discrete is None and self.range_c is None:
            return _expand_limits_identity((0.0, 1.0), expand4, coord_limits)
        if discrete is None:
            return _expand_limits_identity(self.range_c, expand4, coord_limits)
        d = _expand_limits_identity(discrete, expand4, coord_limits)
        if self.range_c is None:
            return d
        c = _expand_limits_identity(self.range_c, (0.0, 0.0, 0.0, 0.0), coord_limits)
        return (min(d[0], d[1], c[0], c[1]), max(d[0], d[1], c[0], c[1]))

    def _continuous_limits(self, mapped: np.ndarray) -> tuple[float, float]:
        """``expand_limits_discrete``'s ``continuous.limits``: a function's
        of the mapped limits; ranged unless one is NA, which keeps the
        mapped limits' end there; checked numeric and of length 2."""
        from .._util import _r_vector, check_length, check_numeric

        cl = self.continuous_limits
        if callable(cl):
            cl = cl(mapped)
        kind, items, _ = _r_vector(cl)
        items = list(items or [])
        missing = [v is None or (isinstance(v, float) and math.isnan(v)) for v in items]
        if items and not any(missing) and kind in ("double", "integer", "logical"):
            items = [min(items), max(items)]
            if kind == "logical":
                items = [int(v) for v in items]
            cl, missing = items, [False, False]
        check_numeric(cl, "continuous.limits")
        check_length(cl, 2, "continuous.limits")
        rng = (
            (float(mapped.min()), float(mapped.max()))
            if mapped.size
            else (math.inf, -math.inf)
        )
        out = [rng[i] if missing[i] else float(items[i]) for i in (0, 1)]
        return (min(out), max(out))

    def default_expansion(self, expand=True, discrete=(0.0, 0.6)):
        """ggplot2's ``default_expansion``: the scale's ``expand``, else
        ``discrete`` (``c(mult, add)``), on the sides the coord's
        ``expand`` allows."""
        flags = (expand, expand) if isinstance(expand, bool) else tuple(expand)
        m_lo, a_lo, m_hi, a_hi = expansion4(
            discrete if is_waiver(self.expand) else self.expand
        )
        if not flags[0]:
            m_lo = a_lo = 0.0
        if not flags[1]:
            m_hi = a_hi = 0.0
        return (m_lo, a_lo, m_hi, a_hi)

    def view_range(self, coord_limits=None, expand=True) -> tuple[float, float]:
        """The axis' continuous range under the coord's limits and
        ``expand`` flag."""
        return self.dimension(self.default_expansion(expand), coord_limits)

    def get_breaks(self, limits=None):
        """``ScaleDiscrete$get_breaks``: the limits, a callable's breaks of
        them, or the given ones, as characters, kept once each when among
        the limits, with their positions among the given breaks (``pos``);
        ``None`` for ``breaks=None``."""
        if self.is_empty():
            return [], []
        if self.breaks is None:
            return None, None
        lim = self.get_limits() if limits is None else limits
        if is_waiver(self.breaks):
            brk = list(lim)
        elif callable(self.breaks):
            brk = list(self.breaks(lim))
        else:
            brk = list(self.breaks)
        brk = [_as_chr(b) for b in brk]
        lim_chr = [_as_chr(v) for v in lim]
        in_domain: list = []
        for b in brk:
            if b in lim_chr and b not in in_domain:
                in_domain.append(b)
        return in_domain, [brk.index(b) for b in in_domain]

    def get_labels(self, breaks, pos=None):
        """``ScaleDiscrete$get_labels``: the breaks as characters, a
        callable's labels, named labels matched to the breaks, or the given
        labels at the kept breaks' positions."""
        if self.is_empty():
            return []
        if breaks is None or self.labels is None:
            return None
        labels = self.labels
        if is_waiver(labels):
            return ["NA" if b is None else b for b in breaks]
        if callable(labels):
            return [str(v) for v in labels(list(breaks))]
        if isinstance(labels, dict):
            named = {_as_chr(k): v for k, v in labels.items()}
            return [
                str(named[b]) if b in named else ("NA" if b is None else b)
                for b in breaks
            ]
        labels = list(labels)
        if pos is not None:
            labels = [labels[p] if p < len(labels) else None for p in pos]
        return ["NA" if v is None else str(v) for v in labels]

    def get_breaks_minor(self, n: int = 2, b=None, limits=None):
        """``ScaleDiscrete$get_breaks_minor``: none by default; the given
        ones, or a function's of the limits (and of the breaks' positions
        when it takes two arguments). Breaks that are not numbers are
        mapped; limits that are not are mapped and expanded by the scale's
        ``expand``."""
        from .continuous import _n_args

        breaks = self.minor_breaks
        if breaks is None or is_waiver(breaks):
            return None
        if not callable(breaks):
            return breaks
        if b is None:
            b, _ = self.get_breaks()
        if b is None:
            b = np.array([], dtype=float)
        elif not _is_numeric(b):
            b = self.map(pl.Series(list(b), dtype=pl.Utf8)).to_numpy()
        if limits is None:
            limits = self.get_limits()
        if not _is_numeric(limits):
            if is_waiver(self.expand):
                raise ValueError(
                    "`expand` must be a numeric vector with 2 or 4 elements."
                )
            limits = self.dimension(expansion4(self.expand))
        if _n_args(breaks) == 1:
            return breaks(limits)
        return breaks(limits, b)

    def _view_minor_breaks(self, continuous_range, major) -> list[float]:
        """The minor grid lines of ``view_scale_primary`` over
        ``continuous_range``: ``get_breaks_minor`` of the breaks and the
        sorted range, censored to it, without the majors ``major``
        (``guide_grid``'s ``setdiff``)."""
        lo, hi = sorted(float(v) for v in continuous_range)
        breaks, _ = self.get_breaks()
        minor = self.get_breaks_minor(b=breaks, limits=(lo, hi))
        if minor is None:
            return []
        majors = {float(v) for v in np.asarray(major, dtype=float).tolist()}
        out: list[float] = []
        for v in np.asarray(minor, dtype=float).tolist():
            if math.isnan(v) or v < lo or v > hi or v in majors or v in out:
                continue
            out.append(v)
        return out

    def apply_to_axis(self, ax, axis: str, view_limits=None, expand=True) -> None:
        """Place the breaks at their positions with their labels and the
        minor breaks, then set the axis to :meth:`view_range`. Discrete
        breaks are not censored to the range, and the limits go last
        because matplotlib widens the view to every tick it is given."""
        breaks, pos = self.get_breaks()
        set_ticks = ax.set_xticks if axis == "x" else ax.set_yticks
        ticks: list = []
        if not breaks:
            set_ticks([])
        else:
            ticks = self.map(pl.Series(breaks, dtype=pl.Utf8)).to_list()
            labels = self.get_labels(breaks, pos)
            set_ticks(ticks)
            (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(labels)
        lo, hi = self.view_range(view_limits, expand)
        set_ticks(self._view_minor_breaks((lo, hi), ticks), minor=True)
        (ax.set_xlim if axis == "x" else ax.set_ylim)(lo, hi)

    def view_axis(self, view_limits=None, expand=True) -> tuple[list, list]:
        """The axis's ticks and labels, as :meth:`apply_to_axis` places
        them."""
        breaks, pos = self.get_breaks()
        if not breaks:
            return [], []
        ticks = self.map(pl.Series(breaks, dtype=pl.Utf8)).to_list()
        return ticks, self.get_labels(breaks, pos)

    def axis_labels(self) -> list[str] | None:
        """The tick labels :meth:`apply_to_axis` draws."""
        breaks, pos = self.get_breaks()
        if breaks is None:
            return []
        return self.get_labels(breaks, pos) or None

    def sec_name(self):
        """The secondary axis's name; a waiver without one."""
        if self.secondary_axis is None:
            return _WAIVER
        return self.secondary_axis.name

    def make_sec_title(self, *args):
        """``Scale$make_sec_title``: the scale's ``make_title``."""
        from ..labels import make_title

        return make_title(*args)

    def secondary_view(self, view_limits=None, expand=True) -> tuple[list, list] | None:
        """The secondary axis's ticks (positions on this scale) and labels
        over :meth:`view_range` (``view_scale_secondary``)."""
        from .axis_secondary import secondary_key

        breaks, _ = self.get_breaks()
        return secondary_key(
            self, self.view_range(view_limits, expand), breaks is not None
        )


def _is_numeric(x) -> bool:
    """R's ``is.numeric`` of a vector."""
    from .._util import _r_vector

    return _r_vector(x)[0] in ("double", "integer")


def _discrete_position(
    aesthetics,
    name,
    palette,
    expand,
    guide,
    position,
    sec_axis,
    continuous_limits,
    kwargs,
):
    """``scale_x_discrete``/``scale_y_discrete``'s body: ``discrete_scale``
    of a :class:`ScaleOrdinal`, its continuous limits, and its secondary
    axis."""
    from .axis_secondary import set_sec_axis
    from .discrete import discrete_scale

    sc = discrete_scale(
        aesthetics,
        name=name,
        palette=palette,
        **kwargs,
        expand=expand,
        guide=guide,
        position=position,
        super=ScaleOrdinal,
    )
    sc.range_c = None
    sc.continuous_limits = continuous_limits
    return set_sec_axis(sec_axis, sc)


def scale_x_discrete(
    name=_WAIVER,
    *,
    palette=_seq_len,
    expand=_WAIVER,
    guide=None,
    position="bottom",
    sec_axis=None,
    continuous_limits=None,
    **kwargs,
):
    """ggplot2's ``scale_x_discrete``; ``kwargs`` are ``discrete_scale``'s
    other arguments (``breaks``, ``minor_breaks``, ``labels``, ``limits``,
    ``na_translate``, ``na_value``, ``drop``, ...)."""
    return _discrete_position(
        ("x",),
        name,
        palette,
        expand,
        guide,
        position,
        sec_axis,
        continuous_limits,
        kwargs,
    )


def scale_y_discrete(
    name=_WAIVER,
    *,
    palette=_seq_len,
    expand=_WAIVER,
    guide=None,
    position="left",
    sec_axis=None,
    continuous_limits=None,
    **kwargs,
):
    """ggplot2's ``scale_y_discrete``; ``kwargs`` are ``discrete_scale``'s
    other arguments (``breaks``, ``minor_breaks``, ``labels``, ``limits``,
    ``na_translate``, ``na_value``, ``drop``, ...)."""
    return _discrete_position(
        ("y",),
        name,
        palette,
        expand,
        guide,
        position,
        sec_axis,
        continuous_limits,
        kwargs,
    )


scale_x_ordinal = scale_x_discrete
scale_y_ordinal = scale_y_discrete

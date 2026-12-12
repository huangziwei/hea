"""``ScaleContinuous`` + ``scale_x_continuous`` / ``scale_y_continuous``.

The axis shows ggplot2's continuous range (``view_scales_from_scale``):
the scale limits (the range trained over every positional aesthetic,
geom extents included), replaced by the coord's zoom where one is set,
expanded by the scale's ``expand`` unless the coord says not to. Breaks
and labels follow ggplot2's ``get_breaks`` / ``get_labels`` over the
continuous range.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from .._util import _WAIVER, is_waiver
from .breaks import names_of, with_names
from .oob import oob_censor
from .scale import Scale
from .transformed import IdentityTrans, Trans

# lifecycle's ``deprecated()``: an argument left out
_DEPRECATED: Any = object()


def _zero_range(
    lo: float, hi: float, tol: float = 1000 * 2.220446049250313e-16
) -> bool:
    """scales' ``zero_range`` for a length-2 range of non-NA doubles: equal
    ends, or finite ends whose difference relative to the smaller absolute
    end is under ``tol``."""
    if lo == hi:
        return True
    if math.isinf(lo) or math.isinf(hi):
        return False
    m = min(abs(lo), abs(hi))
    if m == 0:
        return False
    return abs((lo - hi) / m) < tol


def _n_args(fun) -> int:
    """The number of a function's formal arguments (``fn_fmls_names``)."""
    import inspect

    try:
        return len(inspect.signature(fun).parameters)
    except (TypeError, ValueError):
        return 1


def _support_nbreaks(fun) -> bool:
    """ggplot2's ``support_nbreaks``: the function has an argument ``n``."""
    import inspect

    try:
        return "n" in inspect.signature(fun).parameters
    except (TypeError, ValueError):
        return False


def _is_na_scalar(x) -> bool:
    """``identical(x, NA)``: one missing number."""
    return isinstance(x, float) and math.isnan(x)


def expansion4(exp) -> tuple[float, float, float, float]:
    """``c(mult_lo, add_lo, mult_hi, add_hi)`` of an ``expand``: an
    :class:`Expansion`, or R's numeric ``c(mult, add)`` or
    ``c(mult_lo, add_lo, mult_hi, add_hi)``."""
    from ..expansion import Expansion

    if isinstance(exp, Expansion):
        m_lo, m_hi, a_lo, a_hi = exp.split()
        return (m_lo, a_lo, m_hi, a_hi)
    if len(exp) not in (2, 4):
        raise ValueError("`expand` must be a numeric vector with 2 or 4 elements.")
    vals = [float(v) for v in exp]
    return tuple(vals if len(vals) == 4 else vals + vals)


@dataclass
class ScaleContinuous(Scale):
    """ggplot2's ``ScaleContinuousPosition``. None stands for
    ``waiver()`` in ``guide``; ``limits`` are kept in data space."""

    transform: Trans = field(default_factory=IdentityTrans)
    minor_breaks: Any = _WAIVER
    n_breaks: Any = None
    expand: Any = _WAIVER
    oob: Any = oob_censor
    na_value: float = math.nan
    position: str = "left"
    # an :class:`AxisSecondary`; None for ``waiver()``, none
    secondary_axis: Any = None
    range_: list | None = field(default=None, init=False, repr=False)

    def train(self, data) -> None:
        """``ScaleContinuous$train``: scales' ``train_continuous`` of the
        values into the trained range."""
        if data is None or len(data) == 0:
            return
        self.range_ = train_continuous(data, self.range_)

    def map(self, x, limits=None) -> np.ndarray:
        """ggplot2's ``ScaleContinuousPosition$map``: the scale's ``oob``
        of the doubles ``x`` against ``limits`` (``get_limits()``,
        transformed space, unsorted), each missing value then
        ``na_value``."""
        if limits is None:
            limits = self._scale_limits()
        scaled = np.array(
            self.oob(np.asarray(x, dtype=float), tuple(limits)), dtype=float
        )
        missing = np.isnan(scaled)
        if missing.any():
            scaled[missing] = self.na_value
        return scaled

    def apply_to_axis(self, ax, axis: str, view_limits=None, expand=True) -> None:
        """Set the axis to :meth:`view_range` (the coord's zoom
        ``view_limits``, data space, and its ``expand`` flag); place the
        censored breaks with their labels and the minor breaks."""
        lo, hi = self.view_range(view_limits, expand)
        if axis == "x":
            ax.set_xlim(lo, hi)
        else:
            ax.set_ylim(lo, hi)
        tick_positions, labels = self._view_breaks((lo, hi))
        minor = self._view_minor_breaks((lo, hi), tick_positions)
        set_ticks = ax.set_xticks if axis == "x" else ax.set_yticks
        set_ticks(tick_positions)
        if len(tick_positions):
            (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(labels)
        set_ticks(minor, minor=True)

    def view_axis(self, view_limits=None, expand=True) -> tuple[np.ndarray, list]:
        """The axis's ticks and labels over :meth:`view_range`."""
        return self._view_breaks(self.view_range(view_limits, expand))

    def secondary_view(self, view_limits=None, expand=True) -> tuple[list, list] | None:
        """The secondary axis's ticks (in this scale's transformed space)
        and labels over :meth:`view_range` (``view_scale_secondary``)."""
        from .axis_secondary import secondary_key

        rng = self.view_range(view_limits, expand)
        return secondary_key(self, rng, lambda: self._compute_breaks(rng) is not None)

    def _view_breaks(
        self, continuous_range, breaks="compute"
    ) -> tuple[np.ndarray, list]:
        """ggplot2's ``view_scale_primary`` over ``continuous_range``
        (transformed space): the breaks (``get_breaks`` of the sorted
        range unless given), censored to it, are labelled as a whole
        vector, censored ones included, and the axis keeps the ones
        inside."""
        lo, hi = sorted(float(v) for v in continuous_range)
        if isinstance(breaks, str):
            breaks = self._compute_breaks((lo, hi))
        if breaks is None:
            return np.array([], dtype=float), []
        names = names_of(breaks)
        breaks = np.asarray(breaks, dtype=float)
        breaks = with_names(
            np.where((breaks < lo) | (breaks > hi), np.nan, breaks), names
        )
        labels = self._compute_labels(breaks)
        if labels is None:
            labels = [""] * breaks.size
        keep = ~np.isnan(breaks)
        return breaks[keep], [lab for lab, k in zip(labels, keep) if k]

    def _view_minor_breaks(self, continuous_range, major) -> list[float]:
        """The minor grid lines of ``view_scale_primary`` over
        ``continuous_range`` (transformed space): ``get_breaks_minor`` of
        the censored major breaks ``major``, censored to the range,
        without the majors (``guide_grid``'s ``setdiff``)."""
        lo, hi = sorted(float(v) for v in continuous_range)
        minor = self._compute_minor_breaks(major, (lo, hi))
        if minor is None:
            return []
        majors = {float(v) for v in np.asarray(major, dtype=float)}
        out: list[float] = []
        for v in np.asarray(minor, dtype=float).tolist():
            if math.isnan(v) or v < lo or v > hi or v in majors or v in out:
                continue
            out.append(v)
        return out

    def _compute_minor_breaks(self, b, limits, n: int = 2):
        """ggplot2's ``ScaleContinuous$get_breaks_minor(n, b, limits)``
        (transformed space): none at a zero range or without minor breaks;
        the transform's (a waiver, from the finite major breaks
        ``b``), a callable's of the limits (and of the majors, when it takes
        two arguments) in data space, or the given ones, transformed; those
        outside ``limits`` dropped."""
        from .oob import oob_discard

        lo, hi = float(limits[0]), float(limits[1])
        if _zero_range(lo, hi):
            return None
        mb = self.minor_breaks
        if mb is None:
            return None
        if isinstance(mb, float) and math.isnan(mb):
            raise ValueError(
                "Invalid `minor_breaks` specification. Use `NULL`, not `NA`."
            )
        tr = self.transform
        if b is not None:
            b = np.asarray(b, dtype=float)
            b = b[np.isfinite(b)]
        with np.errstate(all="ignore"):
            if is_waiver(mb):
                if b is None:
                    return None
                breaks = tr.minor_breaks(b, np.array([lo, hi]), n)
                if breaks is None:
                    return None
            elif callable(mb):
                lim = tuple(_as_data(mb, tr, tr.inverse(np.array([lo, hi]))))
                if _n_args(mb) == 1:
                    breaks = mb(lim)
                else:
                    majors = () if b is None else tuple(_as_data(mb, tr, tr.inverse(b)))
                    breaks = mb(lim, majors)
                breaks = tr.transform(tr.coerce(breaks))
            else:
                breaks = tr.transform(tr.coerce(mb))
        return oob_discard(np.asarray(breaks, dtype=float), (lo, hi))

    def _is_empty(self) -> bool:
        """ggplot2's ``ScaleContinuous$is_empty``: no trained range and no
        limits but a function or two finite ones."""
        if self.range_ is not None or callable(self.limits):
            return False
        if self.limits is None:
            return True
        given = [math.nan if v is None else float(v) for v in self.limits]
        return not all(math.isfinite(v) for v in given)

    def _scale_limits(self) -> tuple[float, float]:
        """ggplot2's ``ScaleContinuous$get_limits`` in transformed space:
        ``(0, 1)`` for an empty scale; the trained range; a callable's
        limits of the back-transformed range, transformed; or the given
        limits transformed and sorted, a ``None`` end taking the trained
        one."""
        if self._is_empty():
            return (0.0, 1.0)
        rng = self.range_
        if self.limits is None:
            return (float(rng[0]), float(rng[1]))
        tr = self.transform
        with np.errstate(all="ignore"):
            if callable(self.limits):
                data_rng = tuple(tr.data(tr.inverse(np.array(rng, dtype=float))))
                lim = tr.transform(tr.coerce(self.limits(data_rng)))
                return (float(lim[0]), float(lim[1]))
            given = np.array(
                [math.nan if v is None else float(v) for v in self.limits], dtype=float
            )
            lim = np.asarray(tr.transform(given), dtype=float)
        if not np.isnan(lim).any():
            lim = np.sort(lim)
        out = [float(v) for v in lim]
        for i in (0, 1):
            if math.isnan(out[i]):
                out[i] = float(rng[i]) if rng is not None else math.nan
        return (out[0], out[1])

    def default_expansion(
        self, expand=True, continuous=(0.05, 0.0, 0.05, 0.0)
    ) -> tuple[float, float, float, float]:
        """ggplot2's ``default_expansion`` of a continuous scale: its
        ``expand``, else ``continuous``, on the sides ``expand`` (a bool or
        a ``(lower, upper)`` pair) allows, nothing on the others."""
        flags = (expand, expand) if isinstance(expand, bool) else tuple(expand)
        out = [0.0, 0.0, 0.0, 0.0]
        if not any(flags):
            return tuple(out)
        m_lo, a_lo, m_hi, a_hi = expansion4(
            continuous if is_waiver(self.expand) else self.expand
        )
        if flags[0]:
            out[0:2] = [m_lo, a_lo]
        if flags[1]:
            out[2:4] = [m_hi, a_hi]
        return tuple(out)

    def dimension(self, expand4=(0.0, 0.0, 0.0, 0.0)) -> tuple[float, float]:
        """ggplot2's ``ScaleContinuous$dimension``: the limits (transformed
        space) widened by ``expand_range4`` (not at all by default)."""
        from .ordinal import _expand_limits_identity

        return tuple(_expand_limits_identity(self._scale_limits(), expand4, None))

    def view_range(self, coord_limits=None, expand=True) -> tuple[float, float]:
        """ggplot2's continuous range of this scale (``expand_limits_scale``
        with ``default_expansion``), in transformed space and sorted: the
        scale limits, each end replaced by the coord's (``coord_limits``,
        data space, ``None`` keeping the scale's) once transformed, then
        widened by ``expand_range4`` — ``lo - (width * mult + add)``,
        ``hi + (width * mult + add)``, the width 1 at a zero range — on the
        sides where the coord's ``expand`` (a bool or a ``(lower, upper)``
        pair) allows. An end whose expansion is not finite stays put."""
        limits = list(self._scale_limits())
        if coord_limits is not None:
            tr = self.transform
            given = [math.nan if v is None else v for v in coord_limits]
            with np.errstate(all="ignore"):
                cl = np.asarray(tr.transform(tr.coerce(given)), dtype=float)
            limits = [limits[i] if math.isnan(cl[i]) else float(cl[i]) for i in (0, 1)]
        m_lo, a_lo, m_hi, a_hi = self.default_expansion(expand)
        lo, hi = limits
        reverse = math.isfinite(lo) and math.isfinite(hi) and hi - lo < 0
        a, b = (hi, lo) if reverse else (lo, hi)
        if not (math.isfinite(a) or math.isfinite(b)):
            ea, eb = -math.inf, math.inf
        else:
            width = 1.0 if _zero_range(a, b) else b - a
            ea, eb = a - (width * m_lo + a_lo), b + (width * m_hi + a_hi)
        final = [eb, ea] if reverse else [ea, eb]
        out = [final[i] if math.isfinite(final[i]) else limits[i] for i in (0, 1)]
        return (min(out), max(out))

    def _compute_breaks(self, lim):
        """ggplot2's ``ScaleContinuous$get_breaks`` over the sorted range
        ``lim`` (transformed space), as transformed-space positions: the
        limits squished into the transformed domain, the lower limit alone
        at a zero range, otherwise the transform's breaks (a waiver),
        a callable's or the given ones, in data space, transformed."""
        if self._is_empty():
            return np.array([], dtype=float)
        if self.breaks is None:
            return None
        tr = self.transform
        lo, hi = float(lim[0]), float(lim[1])
        with np.errstate(all="ignore"):
            dom = np.sort(np.asarray(tr.transform(np.array(tr.domain, dtype=float))))
        dom = dom[~np.isnan(dom)]
        if dom.size == 2 and not _zero_range(float(dom[0]), float(dom[1])):
            lo, hi = (
                min(max(v, float(dom[0])), float(dom[1])) if math.isfinite(v) else v
                for v in (lo, hi)
            )
        if _zero_range(lo, hi):
            return np.array([lo])
        breaks = self.breaks
        if is_waiver(breaks):
            breaks = tr.breaks
        if callable(breaks):
            limits = tuple(_as_data(breaks, tr, tr.inverse(np.array([lo, hi]))))
            if self.n_breaks is not None and _support_nbreaks(breaks):
                breaks = breaks(limits, n=self.n_breaks)
            else:
                breaks = breaks(limits)
                if self.n_breaks is not None:
                    from .._util import user_stacklevel

                    warnings.warn(
                        "Ignoring `n.breaks`. Use a <transform> object or "
                        "`breaks` function that supports setting number of "
                        "breaks",
                        UserWarning,
                        stacklevel=user_stacklevel(),
                    )
        names = names_of(breaks)
        with np.errstate(all="ignore"):
            out = np.asarray(tr.transform(tr.coerce(breaks)), dtype=float)
        return with_names(out, names)

    def _compute_labels(self, breaks):
        """ggplot2's ``ScaleContinuous$get_labels`` of transformed-space
        ``breaks``: None without breaks or labels; back-transformed (their
        names kept), then the transform's ``format`` (a waiver), a
        callable's of them as data, or the given labels, as many as the
        breaks."""
        if breaks is None or self.labels is None:
            return None
        if _is_na_scalar(self.labels):
            raise ValueError("Invalid `labels` specification. Use `NULL`, not `NA`.")
        tr = self.transform
        values = with_names(
            np.asarray(tr.inverse(np.asarray(breaks, dtype=float))), names_of(breaks)
        )
        if is_waiver(self.labels):
            labels = tr.format(values)
        elif callable(self.labels):
            labels = [_label_text(v) for v in self.labels(tr.data(values))]
        elif isinstance(self.labels, dict):
            labels = [_label_text(self.labels.get(b, b)) for b in values.tolist()]
        else:
            labels = [_label_text(x) for x in np.atleast_1d(self.labels)]
        if len(labels) != values.size:
            raise ValueError("`breaks` and `labels` have different lengths.")
        return labels

    def break_info(self, range_=None) -> dict:
        """ggplot2's ``ScaleContinuous$break_info`` over ``range_``
        (transformed space; the scale's ``dimension()`` by default): the
        breaks inside it and their labels, the minor breaks, as positions
        in the range rescaled to [0, 1] (``major``, ``minor``) and as
        values (``major_source``, ``minor_source``); then, with a
        secondary axis, its ``sec.``-prefixed fields."""
        from .oob import oob_censor_any, rescale

        if range_ is None:
            range_ = self.dimension()
        range_ = (float(range_[0]), float(range_[1]))
        major = self._compute_breaks(range_)
        labels = self._compute_labels(major)
        minor = self._compute_minor_breaks(major, range_)
        if minor is not None:
            minor = np.asarray(minor, dtype=float)
            minor = minor[~np.isnan(minor)]
        if major is not None:
            major = oob_censor_any(np.asarray(major, dtype=float), range_)
            inside = ~np.isnan(major)
            if labels is not None:
                labels = [
                    lab for lab, k in zip(labels, inside.tolist(), strict=True) if k
                ]
            major = major[inside]
        info = {
            "range": range_,
            "labels": labels,
            "major": None if major is None else rescale(major, from_=range_),
            "minor": None if minor is None else rescale(minor, from_=range_),
            "major_source": major,
            "minor_source": minor,
        }
        sec = self.secondary_axis
        if sec is not None and not sec.empty():
            sec.init(self)
            info.update(sec.break_info(info["range"], self))
        return info

    def sec_name(self):
        """The secondary axis's name; a waiver without one."""
        if self.secondary_axis is None:
            return _WAIVER
        return self.secondary_axis.name

    def make_sec_title(self, *args):
        """``make_title`` of the secondary axis's title, by the secondary
        axis when there is one."""
        from ..labels import make_title

        if self.secondary_axis is not None:
            return self.secondary_axis.make_title(*args)
        return make_title(*args)


def _label_text(v):
    """A label as grid draws it (``as.character``): a number in R's 15
    significant digits, a logical ``TRUE``/``FALSE``, NA (None or NaN)
    None, text as it is."""
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        from ..._rformat import r_as_character_double

        return None if math.isnan(v) else r_as_character_double(float(v))
    return str(v)


def _as_data(fn, tr, values):
    """Back-transformed values as the breaks function ``fn`` receives
    them: the numbers for the transform's own breaks, the transform's data
    objects (dates for a date scale) for any other."""
    if getattr(fn, "__self__", None) is tr:
        return np.asarray(values, dtype=float).tolist()
    return tr.data(values)


def _check_breaks_labels(breaks, labels) -> None:
    """ggplot2's ``check_breaks_labels``: ``breaks`` not NA, and as many
    labels as breaks when both are vectors."""
    from .._util import is_lambda_formula

    if breaks is None or labels is None:
        return
    if _is_na_scalar(breaks):
        raise ValueError("Invalid `breaks` specification. Use `NULL`, not `NA`.")

    def is_vector(v):
        return not (callable(v) or (is_waiver(v)) or is_lambda_formula(v))

    if (
        is_vector(breaks)
        and is_vector(labels)
        and not isinstance(labels, dict)
        and np.size(breaks) != np.size(labels)
    ):
        raise ValueError("`breaks` and `labels` must have the same length.")


def train_continuous(new, existing):
    """scales' ``train_continuous``: ``existing`` widened to the finite
    values of ``new`` (a logical as 0 and 1); unchanged when there are
    none. A factor or a character vector aborts, its example values a
    factor's first five, a character vector's ``range()`` (first and
    last in R's collation)."""
    from ...formula import _factor_sort_key
    from .discrete import _cli_and, _cli_val

    s = new if isinstance(new, pl.Series) else pl.Series(_values_of(new), strict=False)
    if s.dtype in (pl.Enum, pl.Categorical) or s.dtype in (pl.String, pl.Object):
        if s.dtype in (pl.Enum, pl.Categorical):
            example = [_Bare(v) for v in s.cast(pl.String).unique(maintain_order=True)]
        else:
            vals = [str(v) for v in s.drop_nulls().to_list()]
            example = (
                list(
                    dict.fromkeys(
                        (
                            min(vals, key=_factor_sort_key),
                            max(vals, key=_factor_sort_key),
                        )
                    )
                )
                if vals
                else [None]
            )
        example = example[:5]
        raise ValueError(
            "Discrete value supplied to a continuous scale.\n"
            f"ℹ Example values: {_cli_and([_cli_val(v) for v in example])}."
        )
    arr = s.cast(pl.Float64).fill_null(np.nan).to_numpy()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return existing
    lo, hi = float(arr.min()), float(arr.max())
    if existing is None:
        return [lo, hi]
    return [min(existing[0], lo), max(existing[1], hi)]


class _Bare(str):
    """A factor value, which cli's ``{.val}`` writes unquoted."""


def _values_of(x) -> list:
    arr = np.asarray(x)
    return arr.tolist() if arr.ndim else [arr.item()]


def _check_continuous_limits(limits) -> None:
    """ggplot2's ``check_continuous_limits``: None, a function, or two
    numbers (NA allowed)."""
    from .._util import _r_vector, check_length, stop_input_type

    if limits is None or callable(limits):
        return
    kind, items, _ = _r_vector(limits)
    numeric = kind in ("double", "integer")
    all_na = kind == "logical" and all(v is None for v in items or [])
    if not (numeric or all_na):
        stop_input_type(limits, "a <numeric> vector", "limits")
    check_length(limits, 2, "limits")


def continuous_scale(
    aesthetics,
    scale_name=_DEPRECATED,
    palette=None,
    name=_WAIVER,
    breaks=_WAIVER,
    minor_breaks=_WAIVER,
    n_breaks=None,
    labels=_WAIVER,
    limits=None,
    rescaler=None,
    oob=oob_censor,
    expand=_WAIVER,
    na_value=math.nan,
    transform="identity",
    trans=_DEPRECATED,
    guide="legend",
    position="left",
    fallback_palette=None,
    call=None,
    super=None,
):
    """ggplot2's ``continuous_scale``: the deprecated ``trans`` (3.5.0) as
    ``transform``, checked ``breaks``, ``labels``, ``position`` and
    ``limits``, the transform from :func:`as_transform`. A scale of the
    other aesthetics is a :class:`ScaleContinuousColor`: its palette, else
    a fallback (``validate_fallback_palette``) for ``set_palettes``, its
    ``rescaler``, no guide without breaks, and its limits transformed and
    sorted. A position scale keeps its limits in data space."""
    from .._util import X_AES, Y_AES, allow_lambda, arg_match0, deprecate_warn
    from ..aes import _canon
    from .color_continuous import ScaleContinuousColor
    from .transformed import as_transform

    if scale_name is not _DEPRECATED:
        deprecate_warn(
            "The `scale_name` argument of `continuous_scale()` is deprecated as "
            "of ggplot2 3.5.0.",
            stacklevel=3,
        )
    if trans is not _DEPRECATED:
        if call is None:
            deprecate_warn(
                "The `trans` argument of `continuous_scale()` is deprecated as "
                "of ggplot2 3.5.0.\nℹ Please use the `transform` argument "
                "instead.",
                stacklevel=3,
            )
        transform = trans
    aesthetics = (aesthetics,) if isinstance(aesthetics, str) else tuple(aesthetics)
    aesthetics = tuple(_canon(a) for a in aesthetics)
    _check_breaks_labels(breaks, labels)
    positional = any(a in X_AES or a in Y_AES for a in aesthetics)
    other = (super is None and not positional) or (
        super is not None and issubclass(super, ScaleContinuousColor)
    )
    if other:
        from ._palettes import validate_fallback_palette

        fallback_palette = validate_fallback_palette(
            palette, fallback_palette, aesthetics
        )
    position = arg_match0(position, ["left", "right", "top", "bottom"], "position")
    if breaks is None and not positional:
        guide = "none"
    transform = as_transform(transform)
    limits = allow_lambda(limits)
    breaks = allow_lambda(breaks)
    labels = allow_lambda(labels)
    rescaler = allow_lambda(rescaler)
    oob = allow_lambda(oob)
    minor_breaks = allow_lambda(minor_breaks)
    _check_continuous_limits(limits)
    if other:
        if limits is not None and not callable(limits):
            vals = [math.nan if v is None else float(v) for v in limits]
            with np.errstate(all="ignore"):
                lim = np.asarray(transform.transform(np.asarray(vals)), dtype=float)
            if not np.isnan(lim).any():
                lim = np.sort(lim)
            limits = tuple(None if math.isnan(v) else float(v) for v in lim)
        missing_na = isinstance(na_value, float) and math.isnan(na_value)
        return (ScaleContinuousColor if super is None else super)(
            aesthetics=aesthetics,
            palette=palette,
            fallback_palette=fallback_palette,
            limits=limits,
            transform=transform,
            na_value=None if missing_na else na_value,
            expand=expand,
            rescaler=rescaler,
            oob=oob,
            name=name,
            breaks=breaks,
            minor_breaks=minor_breaks,
            n_breaks=n_breaks,
            labels=labels,
            guide=guide,
            position=position,
        )
    cls = ScaleContinuous if super is None else super
    return cls(
        aesthetics=aesthetics,
        name=name,
        breaks=breaks,
        minor_breaks=minor_breaks,
        n_breaks=n_breaks,
        labels=labels,
        limits=limits if limits is None or callable(limits) else tuple(limits),
        expand=expand,
        oob=oob,
        na_value=na_value,
        transform=transform,
        guide=guide,
        position=position,
    )


def scale_x_continuous(
    name=_WAIVER,
    breaks=_WAIVER,
    minor_breaks=_WAIVER,
    n_breaks=None,
    labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    na_value=math.nan,
    transform="identity",
    trans=_DEPRECATED,
    guide=None,
    position="bottom",
    sec_axis=None,
):
    """ggplot2's ``scale_x_continuous``."""
    from .axis_secondary import set_sec_axis

    sc = continuous_scale(
        ("x",),
        name=name,
        breaks=breaks,
        n_breaks=n_breaks,
        minor_breaks=minor_breaks,
        labels=labels,
        limits=limits,
        expand=expand,
        oob=oob,
        na_value=na_value,
        transform=transform,
        trans=trans,
        guide=guide,
        position=position,
        call="scale_x_continuous",
    )
    return set_sec_axis(sec_axis, sc)


def scale_y_continuous(
    name=_WAIVER,
    breaks=_WAIVER,
    minor_breaks=_WAIVER,
    n_breaks=None,
    labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    na_value=math.nan,
    transform="identity",
    trans=_DEPRECATED,
    guide=None,
    position="left",
    sec_axis=None,
):
    """ggplot2's ``scale_y_continuous``."""
    from .axis_secondary import set_sec_axis

    sc = continuous_scale(
        ("y",),
        name=name,
        breaks=breaks,
        n_breaks=n_breaks,
        minor_breaks=minor_breaks,
        labels=labels,
        limits=limits,
        expand=expand,
        oob=oob,
        na_value=na_value,
        transform=transform,
        trans=trans,
        guide=guide,
        position=position,
        call="scale_y_continuous",
    )
    return set_sec_axis(sec_axis, sc)


def _limits_class(lims) -> str:
    """The R class ``limits()`` dispatches on, of the combined values:
    ``"Date"``, ``"POSIXct"``, ``"factor"``, ``"character"`` or
    ``"numeric"``."""
    import datetime

    import polars as pl

    if isinstance(lims, pl.Series):
        dtype = lims.dtype
        if dtype == pl.Date:
            return "Date"
        if isinstance(dtype, pl.Datetime):
            return "POSIXct"
        if isinstance(dtype, (pl.Categorical, pl.Enum)):
            return "factor"
        if dtype == pl.String:
            return "character"
        return "numeric"
    values = [v for v in lims if v is not None]
    if values and all(isinstance(v, str) for v in values):
        return "character"
    if values and all(isinstance(v, datetime.datetime) for v in values):
        return "POSIXct"
    if values and all(isinstance(v, datetime.date) for v in values):
        return "Date"
    if any(isinstance(v, (np.datetime64,)) for v in values):
        kinds = {np.datetime_data(v.dtype)[0] for v in values}
        return "Date" if kinds == {"D"} else "POSIXct"
    return "numeric"


def _make_scale(type_: str, var: str, **kwargs):
    """ggplot2's ``make_scale``: ``scale_<var>_<type>(...)``, as
    ``match.fun`` finds it in hea.ggplot."""
    import inspect

    from ... import ggplot as _gg

    name = f"scale_{var}_{type_}"
    try:
        scale = getattr(_gg, name)
    except AttributeError:
        raise LookupError(f"object '{name}' of mode 'function' was not found") from None
    if "transform" in kwargs:
        params = inspect.signature(scale).parameters
        takes = "transform" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if not takes:
            if kwargs["transform"] != "identity":
                raise NotImplementedError(
                    f"`{name}()` takes no `transform` yet, so reversed limits "
                    "cannot be set on it."
                )
            del kwargs["transform"]
    return scale(**kwargs)


def _limits(lims, var: str):
    """ggplot2's ``limits(lims, var)``: a continuous scale of ``var``
    (reversed when the first limit is the larger), a discrete one for
    strings or a factor, a date or datetime one for dates."""
    import polars as pl

    from .._util import check_length

    kind = _limits_class(lims)
    if kind == "character":
        return _make_scale("discrete", var, limits=list(lims))
    if kind == "factor":
        return _make_scale(
            "discrete", var, limits=[None if v is None else str(v) for v in lims]
        )
    check_length(lims, 2, var)
    if kind in ("Date", "POSIXct"):
        values = lims.to_list() if isinstance(lims, pl.Series) else list(lims)
        return _make_scale("date" if kind == "Date" else "datetime", var, limits=values)
    values = lims.to_list() if isinstance(lims, pl.Series) else list(lims)
    nums = [math.nan if v is None else float(v) for v in values]
    trans = (
        "reverse"
        if not any(math.isnan(v) for v in nums) and nums[0] > nums[1]
        else "identity"
    )
    return _make_scale("continuous", var, limits=tuple(values), transform=trans)


def _c(*args, **kwargs) -> list:
    """R's ``c(...)`` of the arguments, a vector flattened one level."""
    import polars as pl

    out: list = []
    for v in [*args, *kwargs.values()]:
        if isinstance(v, pl.Series):
            v = v.to_list()
        elif isinstance(v, np.ndarray):
            v = v.ravel().tolist()
        if isinstance(v, (list, tuple)):
            out.extend(v)
        else:
            out.append(v)
    return out


def xlim(*args, **kwargs):
    """ggplot2's ``xlim(...)``: ``limits(c(...), "x")``."""
    import polars as pl

    if len(args) == 1 and not kwargs and isinstance(args[0], pl.Series):
        return _limits(args[0], "x")
    return _limits(_c(*args, **kwargs), "x")


def ylim(*args, **kwargs):
    """ggplot2's ``ylim(...)``: ``limits(c(...), "y")``."""
    import polars as pl

    if len(args) == 1 and not kwargs and isinstance(args[0], pl.Series):
        return _limits(args[0], "y")
    return _limits(_c(*args, **kwargs), "y")


def lims(**kwargs):
    """ggplot2's ``lims(...)``: ``limits()`` of each named argument, a
    list of scales."""
    import polars as pl

    out = []
    for name, value in kwargs.items():
        lims_ = value if isinstance(value, pl.Series) else _c(value)
        out.append(_limits(lims_, name))
    return out

"""ggplot2's secondary axes (axis-secondary.R): ``sec_axis`` and
``dup_axis`` make an :class:`AxisSecondary`, which draws a position
scale's axis again on the opposite side with the values ``transform``
of the scale's, its breaks taken on the transformed range and placed back
on the scale by interpolation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ...R.vector import identity
from .._util import _WAIVER, is_waiver
from .breaks import with_names


class _Derived:
    """ggplot2's ``derive()``: a secondary axis setting taken from the
    primary axis."""

    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        return "derive()"


_DERIVED = _Derived()


def derive():
    """ggplot2's ``derive()``: inherit the setting from the primary axis."""
    return _DERIVED


def is_derived(x) -> bool:
    return isinstance(x, _Derived)


def _is_unique(x: np.ndarray) -> bool:
    """ggplot2's ``is_unique`` (``vec_unique_count(x) == 1``), NaN one
    value."""
    seen = {"nan" if math.isnan(v) else v for v in np.asarray(x, dtype=float).tolist()}
    return len(seen) == 1


def _duplicated(x: np.ndarray, from_last: bool = False) -> np.ndarray:
    """base's ``duplicated`` of doubles, NaN equal to NaN."""
    vals = np.asarray(x, dtype=float).tolist()
    order = range(len(vals) - 1, -1, -1) if from_last else range(len(vals))
    seen: set = set()
    out = np.zeros(len(vals), dtype=bool)
    for i in order:
        key = "nan" if math.isnan(vals[i]) else vals[i]
        out[i] = key in seen
        seen.add(key)
    return out


def _range(x: np.ndarray, na_rm: bool = False) -> tuple[float, float]:
    """base's ``range`` of doubles: NA ends when any is NA, unless
    ``na_rm``."""
    x = np.asarray(x, dtype=float)
    if na_rm:
        x = x[~np.isnan(x)]
    if x.size == 0:
        return (math.inf, -math.inf)
    if np.isnan(x).any():
        return (math.nan, math.nan)
    return (float(x.min()), float(x.max()))


# ``create_scale``'s default: the axis's own breaks
_OWN: Any = object()


@dataclass
class AxisSecondary:
    """ggplot2's ``AxisSecondary``; None stands for ``waiver()`` in
    ``guide``."""

    trans: Any = None
    name: Any = _WAIVER
    breaks: Any = _WAIVER
    labels: Any = _WAIVER
    guide: Any = None
    # the number of points of the primary range mapped to the secondary
    # one, the exactness of the secondary breaks' placement
    detail: int = 1000

    def empty(self) -> bool:
        return self.trans is None

    def init(self, scale) -> None:
        """Inherit the derived settings from the primary ``scale``; the
        default breaks are the scale's transform's breaks (of its
        ``n.breaks`` when they take a number), or for a discrete scale its
        breaks, named by themselves."""
        from .continuous import _support_nbreaks

        if self.empty():
            return
        if not callable(self.trans):
            raise TypeError("Transformation for secondary axes must be a function.")
        if is_derived(self.name) and scale.name is not _WAIVER:
            self.name = scale.name
        if is_derived(self.breaks):
            self.breaks = scale.breaks
        if is_waiver(self.breaks):
            if scale.is_discrete():
                breaks, _ = scale.get_breaks()
                self.breaks = None if breaks is None else {b: b for b in breaks}
            else:
                breaks = scale.transform.breaks
                n_breaks = scale.n_breaks
                if n_breaks is not None and _support_nbreaks(breaks):
                    self.breaks = lambda x: breaks(x, n=n_breaks)
                else:
                    self.breaks = breaks
        if is_derived(self.labels):
            self.labels = scale.labels
            date_labels = getattr(scale, "date_labels", None)
            if date_labels is not None:
                self.labels = scale.secondary_date_labels()
        if is_derived(self.guide):
            self.guide = scale.guide

    def transform_range(self, range_):
        return self.trans(range_)

    def mono_test(self, scale) -> None:
        """The error unless the transformation is strictly monotonic over
        ``detail`` points of the scale's trained range."""
        from ...R.vector import _seq_default_length_out

        rng = scale.range_
        if rng is None:
            return
        tr = scale.transform
        along = _seq_default_length_out(float(rng[0]), float(rng[1]), self.detail)
        with np.errstate(all="ignore"):
            old_range = np.asarray(tr.inverse(along), dtype=float)
            full_range = np.asarray(self.transform_range(old_range), dtype=float)
            signs = np.sign(np.diff(full_range))
        if not _is_unique(signs):
            raise ValueError(
                "Transformation for secondary axes must be strictly monotonic."
            )

    def break_info(self, range_, scale) -> dict | None:
        """The secondary axis's breaks over the primary continuous range
        ``range_`` (transformed space): the transformation of ``detail``
        points of it (duplicates in the expanded ends dropped) gives the
        secondary range, whose scale's breaks and labels are mapped back
        to the primary scale by linear interpolation (``approx``). The
        ``sec.``-prefixed fields of ``ScaleContinuous$break_info``, the
        ``*_source`` ones in the primary's transformed space and the
        ``*_source_user`` ones in the secondary's."""
        from ...R.nmath import fround_vec
        from ...R.vector import _seq_default_length_out, approx
        from .oob import rescale
        from .transformed import IdentityTrans

        if self.empty():
            return None
        if not scale.is_discrete():
            self.mono_test(scale)
            breaks = self.breaks
        elif self.breaks is None:
            breaks = None
        else:
            # a dict is a named vector, name to value
            named = isinstance(self.breaks, dict)
            values = list(self.breaks.values()) if named else list(self.breaks)
            mapped = scale.map(pl.Series(values, dtype=pl.Utf8)).to_numpy()
            breaks = with_names(mapped, list(self.breaks) if named else None)
        tr = getattr(scale, "transform", None) or IdentityTrans()
        lo, hi = float(range_[0]), float(range_[1])
        along = _seq_default_length_out(lo, hi, self.detail)
        with np.errstate(all="ignore"):
            old_range = np.asarray(tr.inverse(along), dtype=float)
            full_range = np.asarray(self.transform_range(old_range), dtype=float)
        half = self.detail // 2
        keep = np.concatenate(
            [
                ~_duplicated(full_range[:half], from_last=True),
                ~_duplicated(full_range[half:]),
            ]
        )
        old_range = old_range[keep]
        full_range = full_range[keep]
        new_range = _range(full_range, na_rm=True)

        if getattr(tr, "name", None) in ("date", "time"):
            # a date or date-time primary: the secondary range's own breaks
            # under the primary's transform, placed linearly on the primary
            # range (right for transformations that keep days or seconds)
            info = self.create_scale(new_range, transformation=tr).break_info()
            info["major_source_user"] = info["major_source"]
            info["minor_source_user"] = info["minor_source"]
            info["major_source"] = rescale(info["major"], to=(lo, hi), from_=(0, 1))
            info["minor_source"] = rescale(info["minor"], to=(lo, hi), from_=(0, 1))
            return {f"sec.{k}": v for k, v in info.items()}
        temp_scale = self.create_scale(new_range, breaks=breaks)
        info = temp_scale.break_info()

        def back(source):
            if source is None or len(source) == 0:
                return None, None
            old_val = approx(full_range, old_range, xout=source)["y"]
            with np.errstate(all="ignore"):
                old_val_trans = np.asarray(tr.transform(old_val), dtype=float)
            mapped = np.asarray(
                scale.map(old_val_trans, _range(old_val_trans)), dtype=float
            )
            positions = fround_vec(rescale(mapped, from_=(lo, hi)), 3)
            return old_val_trans, positions

        major_trans, major = back(info["major_source"])
        if major is not None:
            info["major"] = major
        minor_trans, minor = back(info["minor_source"])
        if minor is not None:
            info["minor"] = minor
        info["major_source_user"] = info["major_source"]
        info["minor_source_user"] = info["minor_source"]
        if major_trans is not None:
            info["major_source"] = major_trans
        if minor_trans is not None:
            info["minor_source"] = minor_trans
        return {f"sec.{k}": v for k, v in info.items()}

    def create_scale(self, range_, transformation=None, breaks=_OWN):
        """The temporary continuous position scale whose ``break_info``
        gives the secondary axis's breaks (the axis's own unless given):
        limits ``range_``, no expansion, trained on the range. Named
        breaks (a dict of position to name) are labelled by their names
        unless the axis has labels, as scales' ``format_format`` does."""
        from .continuous import ScaleContinuous
        from .transformed import IdentityTrans

        breaks = self.breaks if breaks is _OWN else breaks
        labels = self.labels
        if isinstance(breaks, dict):
            if is_waiver(labels):
                labels = [str(v) for v in breaks.values()]
            breaks = [float(k) for k in breaks]
        scale = ScaleContinuous(
            aesthetics=("x",),
            name=self.name,
            breaks=breaks,
            labels=labels,
            limits=tuple(range_),
            expand=(0.0, 0.0),
            transform=transformation if transformation is not None else IdentityTrans(),
        )
        scale.train(np.asarray(range_, dtype=float))
        return scale

    def make_title(self, *args):
        from ..labels import make_title

        return make_title(*args)


def secondary_key(scale, rng, primary_has_breaks) -> tuple[list, list] | None:
    """A secondary axis's ticks (positions on ``scale``) and labels over
    the primary's continuous range ``rng``: its ``break_info``'s, those
    outside the range dropped (``Guide$extract_key``); None when it has no
    breaks while the primary has some (``primary_has_breaks()``),
    ``GuideAxis$extract_key``'s NULL key, which drops the guide."""
    from .oob import oob_censor_any

    sec = scale.secondary_axis
    sec.init(scale)
    info = sec.break_info(rng, scale)
    breaks = info["sec.major_source"]
    if breaks is None or len(breaks) == 0:
        return None if primary_has_breaks() else ([], [])
    breaks = np.asarray(breaks, dtype=float)
    keep = np.isfinite(oob_censor_any(breaks, rng))
    labels = info["sec.labels"]
    labels = [""] * breaks.size if labels is None else list(labels)
    return (
        breaks[keep].tolist(),
        [lab for lab, k in zip(labels, keep.tolist(), strict=True) if k],
    )


def sec_axis(
    transform=None,
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    guide=None,
    trans=None,
):
    """ggplot2's ``sec_axis``: a secondary axis showing ``transform`` (a
    function, or a formula such as ``"~ . * 1.8 + 32"``, its left side
    dropped) of the primary axis's values; on a date, date-time or time
    scale it receives them as the scale's numbers (days, seconds).
    ``trans`` is the deprecated (3.5.0) name of ``transform``."""
    import sys

    from .._util import as_function, deprecate_warn

    if trans is not None:
        caller = sys._getframe(1).f_globals.get("__name__", "")
        if not caller.startswith("hea.ggplot"):
            deprecate_warn(
                "The `trans` argument of `sec_axis()` is deprecated as of ggplot2 "
                "3.5.0.\nℹ Please use the `transform` argument instead.",
                stacklevel=3,
            )
        transform = trans
    if isinstance(transform, str) and "~" in transform:
        from ...formula import deparse, parse

        f = parse(transform)
        if f.lhs is not None:
            transform = "~" + deparse(f.rhs)
    if transform is None:
        raise TypeError("Can't convert `transform`, NULL, to a function.")
    transform = as_function(transform, arg="transform")
    return AxisSecondary(
        trans=transform, name=name, breaks=breaks, labels=labels, guide=guide
    )


def dup_axis(
    transform=identity,
    name=_DERIVED,
    breaks=_DERIVED,
    labels=_DERIVED,
    guide=_DERIVED,
    trans=None,
):
    """ggplot2's ``dup_axis``: :func:`sec_axis` with the primary axis's
    name, breaks, labels and guide unless given."""
    return sec_axis(transform, name, breaks, labels, guide, trans=trans)


def set_sec_axis(sec_axis_, scale):
    """ggplot2's ``set_sec_axis``: the scale with its secondary axis (None
    for none), a formula made one by :func:`sec_axis`; a discrete scale's
    must keep the values (``identity``)."""
    if sec_axis_ is None:
        return scale
    if scale.is_discrete() and getattr(sec_axis_, "trans", None) is not identity:
        raise ValueError(
            "Discrete secondary axes must have the `identity()` transformation."
        )
    if isinstance(sec_axis_, str) and "~" in sec_axis_:
        sec_axis_ = sec_axis(sec_axis_)
    if not isinstance(sec_axis_, AxisSecondary):
        raise TypeError("Secondary axes must be specified using `sec_axis()`.")
    scale.secondary_axis = sec_axis_
    return scale

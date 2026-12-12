"""ggplot2's binned position scales (scale-binned.R): ``scale_x_binned``,
``scale_y_binned`` and their ``ScaleBinnedPosition``."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from .._util import _WAIVER
from .color_continuous import ScaleBinned, binned_scale
from .continuous import _DEPRECATED, ScaleContinuous, _label_text, train_continuous
from .oob import oob_squish


def _identity(x):
    return x


def _sort_unique(values) -> np.ndarray:
    """R's ``sort(unique0(x))``: the distinct values in increasing order,
    NA dropped."""
    arr = np.asarray(values, dtype=float)
    return np.unique(arr[~np.isnan(arr)])


@dataclass
class ScaleBinnedPosition(ScaleBinned, ScaleContinuous):
    """ggplot2's ``ScaleBinnedPosition``. Before the stat, ``map`` gives
    each value the number of its bin among the limits and breaks (an
    integer, so a stat treats the bins as discrete positions); ``reset``
    marks the scale as after the stat and retrains its range on the limits
    and breaks; ``map`` then puts each number back into its bin, ``k - 0.5``
    and ``k + 0.5`` at the bin's edges. The breaks are ``ScaleBinned``'s,
    which widen limits not given to whole bins, with the limits among them
    under ``show_limits``; the limits are kept transformed; there are no
    minor breaks."""

    palette: Any = None
    fallback_palette: Any = None
    rescaler: Any = None
    nice_breaks: bool = True
    right: bool = True
    show_limits: bool = False
    after_stat: bool = False
    palette_cache: list | None = field(default=None, init=False, repr=False)

    def train(self, data) -> None:
        """Numeric data only; nothing once the stat has run."""
        if isinstance(data, pl.Series):
            numeric = data.dtype.is_numeric() or data.dtype == pl.Null
        else:
            numeric = np.issubdtype(np.asarray(data).dtype, np.number)
        if not numeric:
            raise ValueError("Binned scales only support continuous data.")
        if len(data) == 0 or self.after_stat:
            return
        self.range_ = train_continuous(data, self.range_)

    def map(self, x, limits=None) -> np.ndarray:
        """The bins are ``cut`` at the limits and breaks (``limits`` as
        the breaks are computed from them, the scale's limits after).
        Before the stat: each value's 1-based bin (NaN for NA) after
        ``oob`` against the limits and ``na_value``. After it: ``(x - k +
        0.5) * width_k + lower_k`` for the bin ``k`` that ``x`` rounds to
        (cut at ``0.5, 1.5, ...``)."""
        from ...R.vector import cut

        if limits is None:
            limits = self.get_limits()
        breaks = self.get_breaks(limits)
        limits = self.get_limits()
        inner = [] if breaks is None else list(np.asarray(breaks, dtype=float))
        all_breaks = _sort_unique([limits[0], *inner, limits[1]])
        x = np.asarray(x, dtype=float)
        if self.after_stat:
            edges = np.arange(1, all_breaks.size + 2, dtype=float) - 0.5
            code = cut(x, edges, labels=False, include_lowest=True, right=self.right)
            widths = np.append(np.diff(all_breaks), np.nan)
            ok = ~np.isnan(code)
            k = np.where(ok, code, 0).astype(np.int64)
            out = (x - (k + 1.0) + 0.5) * widths[k] + all_breaks[k]
            out[~ok] = np.nan
            return out
        oob = self.oob if self.oob is not None else oob_squish
        x = np.asarray(oob(x, (float(limits[0]), float(limits[1]))), dtype=float)
        na = math.nan if self.na_value is None else float(self.na_value)
        x = np.where(np.isnan(x), na, x)
        code = cut(x, all_breaks, labels=False, include_lowest=True, right=self.right)
        return code + 1.0

    def reset(self) -> None:
        """After the stat: the range retrained on the limits and breaks."""
        self.after_stat = True
        limits = self.get_limits()
        breaks = self.get_breaks(limits)
        inner = [] if breaks is None else list(np.asarray(breaks, dtype=float))
        self.range_ = None
        self.range_ = train_continuous(
            np.asarray([*limits, *inner], dtype=float), self.range_
        )

    def get_breaks(self, limits=None):
        """``ScaleBinned``'s breaks, the limits added under
        ``show_limits``."""
        breaks = ScaleBinned.get_breaks(self, limits)
        if self.show_limits:
            inner = [] if breaks is None else list(np.asarray(breaks, dtype=float))
            breaks = _sort_unique([*self.get_limits(), *inner])
        return breaks

    def _is_empty(self) -> bool:
        return self.is_empty()

    def _scale_limits(self) -> tuple[float, float]:
        lo, hi = self.get_limits()
        return (float(lo), float(hi))

    def _compute_breaks(self, lim):
        return self.get_breaks(lim)

    def _compute_minor_breaks(self, b, limits, n: int = 2):
        return None

    def _compute_labels(self, breaks):
        labels = self.get_labels(breaks)
        return None if labels is None else [_label_text(v) for v in labels]


def scale_x_binned(
    name=_WAIVER,
    n_breaks=10,
    nice_breaks=True,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_squish,
    na_value=math.nan,
    right=True,
    show_limits=False,
    transform="identity",
    trans=_DEPRECATED,
    guide=None,
    position="bottom",
):
    """ggplot2's ``scale_x_binned``: ``binned_scale`` with an identity
    palette, registered under ``x`` as hea's other position scales are
    (the layout maps the other x aesthetics through it)."""
    return binned_scale(
        ("x",),
        palette=_identity,
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        expand=expand,
        oob=oob,
        na_value=na_value,
        n_breaks=n_breaks,
        nice_breaks=nice_breaks,
        right=right,
        transform=transform,
        trans=None if trans is _DEPRECATED else trans,
        show_limits=show_limits,
        guide=guide,
        position=position,
        super=ScaleBinnedPosition,
    )


def scale_y_binned(
    name=_WAIVER,
    n_breaks=10,
    nice_breaks=True,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_squish,
    na_value=math.nan,
    right=True,
    show_limits=False,
    transform="identity",
    trans=_DEPRECATED,
    guide=None,
    position="left",
):
    """ggplot2's ``scale_y_binned``: ``binned_scale`` with an identity
    palette, registered under ``y`` as hea's other position scales are
    (the layout maps the other y aesthetics through it)."""
    return binned_scale(
        ("y",),
        palette=_identity,
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        expand=expand,
        oob=oob,
        na_value=na_value,
        n_breaks=n_breaks,
        nice_breaks=nice_breaks,
        right=right,
        transform=transform,
        trans=None if trans is _DEPRECATED else trans,
        show_limits=show_limits,
        guide=guide,
        position=position,
        super=ScaleBinnedPosition,
    )

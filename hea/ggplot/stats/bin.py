"""``stat_bin()`` — histogram binning of a continuous x, ggplot2's
``StatBin`` with the bin computations of ggplot2's bin.R.

The breaks span the x scale's ``dimension()`` (its limits, trained before
the stat on every layer of the panel), or the data's range without a
scale: ``bins`` (default 30, with ggplot2's message) puts the range's ends
in the outer halves of their bins, ``binwidth`` steps from ``boundary``
(``center - width / 2``, default ``width / 2``), ``breaks`` are taken as
given (on a transformed scale, transformed). Values are counted, with their
``weight``, into fuzzed breaks closed on the ``right`` by default.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rmessage import message
from ..._rpow import _r_mod
from ..._rquantile import r_median
from ..._rsum import r_sum
from ...R.vector import _seq_by
from .._util import (
    arg_match0,
    check_number_decimal,
    check_number_whole,
    check_numeric,
    to_numeric_aes,
)
from ..scales.continuous import _zero_range
from ..scales.transformed import transform_column
from .stat import Stat


@dataclass
class StatBin(Stat):
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-bin.R
    required_aes: ClassVar[tuple[str, ...]] = ("x|y",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "x": "count",
        "y": "count",
    }  # stat-bin.R:66
    default_aes_constant: ClassVar[tuple[str, ...]] = ("weight",)
    bins: object = None
    binwidth: object = None
    boundary: float | None = None
    center: float | None = None
    closed: str = "right"
    pad: bool = False
    breaks: object = None
    drop: object = "none"

    def setup_params(self, data, params, panel_vars=()):
        """``StatBin$setup_params``: one of x and y, a ``drop`` of ``"all"``,
        ``"none"`` or ``"extremes"`` (``True``/``False`` for the first two),
        and ``fix_bin_params``' 30 bins, with its message, when none of
        ``breaks``, ``binwidth`` and ``bins`` is given."""
        params = dict(params)
        has_x = "x" in data.columns
        has_y = "y" in data.columns
        if not has_x and not has_y:
            raise ValueError("`stat_bin()` requires an x or y aesthetic.")
        if has_x and has_y:
            raise ValueError("`stat_bin()` must only have an x or y aesthetic.")
        drop = self.drop
        if isinstance(drop, bool):
            drop = "all" if drop else "none"
        drop = arg_match0(
            "none" if drop is None else drop, ("all", "none", "extremes"), "drop"
        )
        bins = self.bins
        if self.breaks is None and self.binwidth is None and bins is None:
            message("`stat_bin()` using `bins = 30`. Pick better value `binwidth`.")
            bins = 30
        params.update(flipped_aes=not has_x, drop=drop, bins=bins)
        return params

    def compute_group(self, data, params):
        if "flipped_aes" not in params:
            params = self.setup_params(data, params)
        flipped = params["flipped_aes"]
        var = "y" if flipped else "x"
        x = to_numeric_aes(data[var])
        scale = (params.get("scales") or {}).get(var)
        bins = compute_bins(
            x,
            scale,
            breaks=self.breaks,
            binwidth=self.binwidth,
            bins=params["bins"],
            center=self.center,
            boundary=self.boundary,
            closed=self.closed,
        )
        w = to_numeric_aes(data["weight"]) if "weight" in data.columns else None
        out = bin_vector(x, bins, weight=w, pad=self.pad)
        count = out["count"]
        if params["drop"] == "all":
            keep = count != 0
        elif params["drop"] == "extremes":
            keep = _inner_runs(count != 0)
        else:
            keep = np.ones(len(count), dtype=bool)
        df = pl.DataFrame({k: v[keep] for k, v in out.items()})
        df = df.with_columns(flipped_aes=pl.lit(flipped))
        if flipped:
            df = df.rename({"x": "y", "xmin": "ymin", "xmax": "ymax"})
        return df


def _bins(breaks, closed: str = "right") -> dict:
    """ggplot2's ``bins()``: the sorted breaks, and the breaks fuzzed by
    ``1e-8`` of the median gap (outwards at the closed ends) so the counts
    are safe from rounding, as ``base::hist`` does."""
    closed = arg_match0(closed, ("right", "left"), "closed")
    breaks = np.sort(np.asarray(breaks, dtype=float))
    fin = breaks[np.isfinite(breaks)]
    fuzz = 1e-08 * r_median(np.diff(fin)) if fin.size > 1 else np.nan
    if not np.isfinite(fuzz):
        fuzz = np.finfo(float).eps * 1e3
    n = len(breaks)
    if closed == "right":
        fuzzes = np.concatenate([[-fuzz], np.full(n - 1, fuzz)])
    else:
        fuzzes = np.concatenate([np.full(n - 1, -fuzz), [fuzz]])
    return {
        "breaks": breaks,
        "fuzzy": breaks + fuzzes,
        "right_closed": closed == "right",
    }


def _bin_breaks_width(x_range, width, center=None, boundary=None, closed="right"):
    """``bin_breaks_width``: breaks every ``width`` from the boundary at
    or below the range's start through its end."""
    if boundary is None:
        boundary = width / 2 if center is None else center - width / 2
    shift = np.floor((x_range[0] - boundary) / width)
    origin = boundary + shift * width
    max_x = x_range[1] + (1 - 1e-08) * width
    if (max_x - origin) / width > 1e6:
        raise ValueError(
            "The number of histogram bins must be less than 1,000,000.\n"
            "ℹ Did you make `binwidth` too small?"
        )
    breaks = _seq_by(float(origin), float(max_x), float(width))
    if len(breaks) == 1:
        breaks = np.array([breaks[0], breaks[0] + width])
    return _bins(breaks, closed)


def _bin_breaks_bins(x_range, bins=30, center=None, boundary=None, closed="right"):
    """``bin_breaks_bins``: ``bins`` bins whose outer halves hold the
    range's ends; a width of 0.1 for a zero range, the range itself for one
    bin, and the range over ``bins`` when an end falls on the boundary."""
    lo, hi = float(x_range[0]), float(x_range[1])
    if _zero_range(lo, hi):
        width = 0.1
    elif bins == 1:
        width = hi - lo
        boundary = lo
        center = None
    else:
        width = (hi - lo) / (bins - 1)
        if center is None:
            boundary = (lo - width / 2) if boundary is None else boundary
        if boundary is not None and np.any(
            _r_mod(np.array([lo, hi]), width) == _r_mod(boundary, width)
        ):
            width = (hi - lo) / bins
    return _bin_breaks_width(
        (lo, hi), width, boundary=boundary, center=center, closed=closed
    )


def compute_bins(
    x,
    scale=None,
    breaks=None,
    binwidth=None,
    bins=None,
    center=None,
    boundary=None,
    closed="right",
):
    """ggplot2's ``compute_bins`` over the scale's ``dimension()``, or the
    range of ``x`` without a scale."""
    if scale is not None and hasattr(scale, "dimension"):
        rng = tuple(float(v) for v in scale.dimension())
    else:
        rng = (float(np.min(x)), float(np.max(x)))
    if breaks is not None:
        if callable(breaks):
            breaks = breaks(x)
        check_numeric(breaks, "breaks")
        breaks = np.asarray(breaks, dtype=float)
        if scale is not None and hasattr(scale, "transform"):
            breaks = transform_column(scale.transform, breaks)
        return _bins(breaks, closed)
    check_number_decimal(boundary, "boundary", allow_infinite=False, allow_null=True)
    check_number_decimal(center, "center", allow_infinite=False, allow_null=True)
    if boundary is not None and center is not None:
        raise ValueError("Only one of `boundary` and `center` may be specified.")
    if binwidth is not None:
        if callable(binwidth):
            binwidth = binwidth(x)
        check_number_decimal(binwidth, "binwidth", min=0, allow_infinite=False)
        binwidth = float(binwidth)
        return _bin_breaks_width(
            rng, binwidth, center=center, boundary=boundary, closed=closed
        )
    if callable(bins):
        bins = bins(x)
    check_number_whole(bins, "bins", min=1, allow_infinite=False)
    return _bin_breaks_bins(
        rng, int(bins), center=center, boundary=boundary, closed=closed
    )


def _bincode(x: np.ndarray, breaks: np.ndarray, right: bool) -> np.ndarray:
    """R's ``.bincode(x, breaks, right, include.lowest = TRUE)``, the codes
    of ``cut.default``: each value's 0-based bin, ``-1`` outside the breaks
    or for NaN."""
    nb = len(breaks)
    code = np.full(len(x), -1, dtype=np.int64)
    ok = ~np.isnan(x) & (x >= breaks[0]) & (x <= breaks[-1])
    if right:
        idx = np.searchsorted(breaks, x[ok], side="left")
        idx[idx == 0] = 1
    else:
        idx = np.searchsorted(breaks, x[ok], side="right")
        idx[idx == nb] = nb - 1
    code[ok] = idx - 1
    return code


def bin_vector(x, bins: dict, weight=None, pad: bool = False) -> dict:
    """ggplot2's ``bin_vector``: the summed ``weight`` (NA counted as 0) of
    the values in each fuzzed bin, the bins' centres and widths, a zero bin
    on each side with ``pad``, and ``bin_out``'s columns."""
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return _bin_out(
            np.array([float(len(x))]), np.array([np.nan]), np.array([np.nan])
        )
    if weight is None:
        weight = np.ones(len(x))
    else:
        weight = np.asarray(weight, dtype=float)
        weight = np.where(np.isnan(weight), 0.0, weight)
    breaks = bins["breaks"]
    if len(np.unique(breaks)) != len(breaks):
        raise ValueError("'breaks' are not unique")
    code = _bincode(x, bins["fuzzy"], bins["right_closed"])
    order = np.argsort(code, kind="stable")
    bounds = np.searchsorted(code[order], np.arange(len(breaks)))
    count = np.array(
        [
            r_sum(weight[order[a:b]]) if b > a else 0.0
            for a, b in itertools.pairwise(bounds)
        ]
    )
    bin_x = (breaks[:-1] + breaks[1:]) / 2
    widths = np.diff(breaks)
    if pad:
        count = np.concatenate([[0.0], count, [0.0]])
        w1, wn = widths[0], widths[-1]
        widths = np.concatenate([[w1], widths, [wn]])
        bin_x = np.concatenate([[bin_x[0] - w1], bin_x, [bin_x[-1] + wn]])
    return _bin_out(count, bin_x, widths)


def _bin_out(count, x, width) -> dict:
    """ggplot2's ``bin_out``: counts, centres, edges, widths, the
    densities, and the counts and densities scaled to a maximum of 1."""
    count = np.asarray(count, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        density = count / width / r_sum(np.abs(count))
        return {
            "count": count,
            "x": x,
            "xmin": x - width / 2,
            "xmax": x + width / 2,
            "width": width,
            "density": density,
            "ncount": count / np.max(np.abs(count)),
            "ndensity": density / np.max(np.abs(density)),
        }


def _inner_runs(x: np.ndarray) -> np.ndarray:
    """ggplot2's ``inner_runs``: false only in a leading or trailing run of
    false values."""
    x = np.asarray(x, dtype=bool)
    idx = np.flatnonzero(x)
    out = np.zeros(len(x), dtype=bool)
    if idx.size:
        out[idx[0] : idx[-1] + 1] = True
    return out


def stat_bin(
    mapping=None,
    data=None,
    *,
    geom="bar",
    position="stack",
    orientation=None,
    binwidth=None,
    bins=None,
    center=None,
    boundary=None,
    closed="right",
    pad=False,
    breaks=None,
    drop="none",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_bin``: the layer of :class:`StatBin`, drawn
    as stacked bars by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="bin",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={
            "orientation": orientation,
            "binwidth": binwidth,
            "bins": bins,
            "center": center,
            "boundary": boundary,
            "closed": closed,
            "pad": pad,
            "breaks": breaks,
            "drop": drop,
            **kwargs,
        },
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )

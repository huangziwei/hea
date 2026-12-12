"""Reference-line geoms: ``geom_hline``, ``geom_vline``, ``geom_abline``
(ggplot2's geom-hline.R, geom-vline.R, geom-abline.R).

Each takes its intercepts (and slopes) from a mapping, or, when they are
given as arguments, acts like an annotation: the layer gets its own data of
them and no legend. Each distinct row is a segment across the panel's
range, drawn by ``GeomSegment$draw_panel``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ..aes import FromTheme, split_layer_kwargs
from ..coords.flip import after_coord, before_coord
from .geom import Geom

_MISSING = object()


def _as_list(x) -> list:
    """An argument's values as ``data_frame0`` takes a vector."""
    if x is None:
        return []
    if hasattr(x, "__iter__") and not isinstance(x, str):
        return list(x)
    return [x]


def _panel_ranges(ax) -> dict:
    """``coord$backtransform_range(panel_params)``: the panel's x and y
    ranges render stored on ``ax`` (the axes' limits for one drawn
    outside a plot)."""
    ranges = dict(getattr(ax, "_hea_panel_ranges", None) or {})
    ranges.setdefault("x", tuple(sorted(ax.get_xlim())))
    ranges.setdefault("y", tuple(sorted(ax.get_ylim())))
    return ranges


def _draw_segments(data, ax, swapped, lineend) -> None:
    """``GeomSegment$draw_panel(unique0(data), ...)``."""
    from .segment import segment_draw_panel

    segment_draw_panel(
        after_coord(data.unique(maintain_order=True), swapped), ax, lineend=lineend
    )


@dataclass
class GeomHline(Geom):
    """ggplot2's ``GeomHline``: a line across the panel at each distinct
    row's ``yintercept``."""

    key_glyph: str = "path"

    rename_size: ClassVar[bool] = True
    check_constant_aes: ClassVar[bool] = False
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("yintercept",)
    lineend: str = "butt"

    def draw_panel(self, data, ax) -> None:
        """``GeomHline$draw_panel``: each row's segment across the panel's
        x range at ``yintercept``."""
        if len(data) == 0:
            return
        data, swapped = before_coord(data, ax)
        lo, hi = _panel_ranges(ax)["x"]
        data = data.with_columns(
            x=pl.lit(lo, pl.Float64),
            xend=pl.lit(hi, pl.Float64),
            y=pl.col("yintercept"),
            yend=pl.col("yintercept"),
        )
        _draw_segments(data, ax, swapped, self.lineend)


@dataclass
class GeomVline(Geom):
    """ggplot2's ``GeomVline``: a line across the panel at each distinct
    row's ``xintercept``."""

    key_glyph: str = "vline"

    rename_size: ClassVar[bool] = True
    check_constant_aes: ClassVar[bool] = False
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("xintercept",)
    lineend: str = "butt"

    def draw_panel(self, data, ax) -> None:
        """``GeomVline$draw_panel``: each row's segment across the panel's
        y range at ``xintercept``."""
        if len(data) == 0:
            return
        data, swapped = before_coord(data, ax)
        lo, hi = _panel_ranges(ax)["y"]
        data = data.with_columns(
            x=pl.col("xintercept"),
            xend=pl.col("xintercept"),
            y=pl.lit(lo, pl.Float64),
            yend=pl.lit(hi, pl.Float64),
        )
        _draw_segments(data, ax, swapped, self.lineend)


@dataclass
class GeomAbline(Geom):
    """ggplot2's ``GeomAbline``: the line ``y = intercept + slope * x``
    across the panel for each distinct row."""

    key_glyph: str = "abline"

    rename_size: ClassVar[bool] = True
    check_constant_aes: ClassVar[bool] = False
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("slope", "intercept")
    lineend: str = "butt"

    def draw_panel(self, data, ax) -> None:
        """``GeomAbline$draw_panel``: each row's line between where it
        enters and leaves the panel (``x = (y - intercept) / slope`` at
        the y range's ends, kept within the x range), the ranges widened
        by their own width on a linear coord so a thick line's ends fall
        outside the clipped panel."""
        if len(data) == 0:
            return
        data, swapped = before_coord(data, ax)
        ranges = _panel_ranges(ax)
        rx = np.array(ranges["x"], dtype=float)
        ry = np.array(ranges["y"], dtype=float)
        if getattr(ax, "_hea_coord_linear", True):
            rx = rx + np.array([-1.0, 1.0]) * (rx[1] - rx[0])
            ry = ry + np.array([-1.0, 1.0]) * (ry[1] - ry[0])
        slope = data["slope"].cast(pl.Float64).to_numpy()
        intercept = data["intercept"].cast(pl.Float64).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            x1 = (ry[0] - intercept) / slope
            x2 = (ry[1] - intercept) / slope
        x = np.maximum(rx[0], np.minimum(x1, x2))
        xend = np.minimum(rx[1], np.maximum(x1, x2))
        data = data.with_columns(
            x=pl.Series(x),
            xend=pl.Series(xend),
            y=pl.Series(x * slope + intercept),
            yend=pl.Series(xend * slope + intercept),
        )
        _draw_segments(data, ax, swapped, self.lineend)


def _intercept_layer(
    geom, mapping, data, stat, position, na_rm, show_legend, inherit_aes, kwargs
):
    from ..layer import Layer, validate_subclass

    aes_params, geom_params = split_layer_kwargs(kwargs)
    return Layer(
        geom=geom,
        stat=validate_subclass(stat, "Stat"),
        position=validate_subclass(position, "Position"),
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
        inherit_aes=inherit_aes,
        show_legend=show_legend,
        na_rm=na_rm,
    )


def _ignoring(fn: str, what: str, given: str, verb: str = "was") -> None:
    warnings.warn(
        f"`{fn}()`: Ignoring `{what}` because {given} {verb} provided.",
        UserWarning,
        stacklevel=3,
    )


def geom_hline(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    yintercept=_MISSING,
    na_rm=False,
    show_legend=None,
    inherit_aes=False,
    **kwargs,
):
    """Horizontal lines at the mapped ``yintercept``, or at the given
    ``yintercept`` values, which replace ``mapping`` and ``data``."""
    from ..aes import Aes

    if yintercept is not _MISSING:
        if mapping is not None:
            _ignoring("geom_hline", "mapping", "`yintercept`")
        if data is not None:
            _ignoring("geom_hline", "data", "`yintercept`")
        data = pl.DataFrame({"yintercept": _as_list(yintercept)})
        mapping = Aes(yintercept="yintercept")
        show_legend = False
    geom = GeomHline(lineend=kwargs.pop("lineend", "butt"))
    return _intercept_layer(
        geom, mapping, data, stat, position, na_rm, show_legend, inherit_aes, kwargs
    )


def geom_vline(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    xintercept=_MISSING,
    na_rm=False,
    show_legend=None,
    inherit_aes=False,
    **kwargs,
):
    """Vertical lines at the mapped ``xintercept``, or at the given
    ``xintercept`` values, which replace ``mapping`` and ``data``."""
    from ..aes import Aes

    if xintercept is not _MISSING:
        if mapping is not None:
            _ignoring("geom_vline", "mapping", "`xintercept`")
        if data is not None:
            _ignoring("geom_vline", "data", "`xintercept`")
        data = pl.DataFrame({"xintercept": _as_list(xintercept)})
        mapping = Aes(xintercept="xintercept")
        show_legend = False
    geom = GeomVline(lineend=kwargs.pop("lineend", "butt"))
    return _intercept_layer(
        geom, mapping, data, stat, position, na_rm, show_legend, inherit_aes, kwargs
    )


def geom_abline(
    mapping=None,
    data=None,
    *,
    stat="identity",
    slope=_MISSING,
    intercept=_MISSING,
    na_rm=False,
    show_legend=None,
    inherit_aes=False,
    **kwargs,
):
    """Lines ``y = intercept + slope * x`` from the mapped ``slope`` and
    ``intercept``, or from the given ones (a missing one 1 or 0, a length-1
    one recycled), which replace ``mapping`` and ``data``; with neither a
    mapping nor either value, the line ``y = x``."""
    from ..aes import Aes

    if mapping is None and slope is _MISSING and intercept is _MISSING:
        slope, intercept = 1, 0
    if slope is not _MISSING or intercept is not _MISSING:
        given = "`slope` and/or `intercept`"
        if mapping is not None:
            _ignoring("geom_abline", "mapping", given, "were")
        if data is not None:
            _ignoring("geom_abline", "data", given, "were")
        s = _as_list(1 if slope is _MISSING else slope)
        b = _as_list(0 if intercept is _MISSING else intercept)
        n = max(len(s), len(b))
        cols = {}
        for name, v in (("intercept", b), ("slope", s)):
            if len(v) == 1:
                v = v * n
            elif len(v) != n:
                raise ValueError(f"Can't recycle `{name}` (size {len(v)}) to size {n}.")
            cols[name] = v
        data = pl.DataFrame(cols)
        mapping = Aes(intercept="intercept", slope="slope")
        show_legend = False
    geom = GeomAbline(lineend=kwargs.pop("lineend", "butt"))
    return _intercept_layer(
        geom, mapping, data, stat, "identity", na_rm, show_legend, inherit_aes, kwargs
    )

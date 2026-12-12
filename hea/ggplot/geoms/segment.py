"""``geom_segment``, ``geom_curve`` — line segments and curves between
``(x, y)`` and ``(xend, yend)``.

* :class:`GeomSegment` draws grid's ``segmentsGrob`` (:func:`draw_segments`),
  with ``arrow``'s heads (grid's ``calcArrow``) when it has one.
* :class:`GeomCurve` draws grid's ``curveGrob``: X-splines through control
  points computed in inches of the panel when drawn.

:func:`arrow` is grid's ``arrow()``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import LineCollection

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import (
    border_gp,
    column_list,
    fill_rgba,
    polar_arc_interp,
)
from ..aes import FromTheme
from .geom import Geom


def draw_segments(ax, data, lineend="butt", linejoin="round") -> None:
    """``segmentsGrob`` as GeomSegment draws it on a linear coord: each
    row's segment from ``(x, y)`` to ``(xend, yend)`` in ``alpha(colour,
    alpha)`` (an NA colour draws nothing), its ``linewidth`` and
    ``linetype``, the layer's ``lineend`` and ``linejoin``. On polar axes
    the segment is interpolated in data space, as ``coord_munch`` draws
    it on a non-linear coord."""
    if len(data) == 0:
        return
    ends = [data[c].cast(pl.Float64).to_numpy() for c in ("x", "y", "xend", "yend")]
    segments = np.stack([np.column_stack(ends[:2]), np.column_stack(ends[2:])], axis=1)
    _, widths, styles = border_gp(
        column_list(data, "colour", None),
        column_list(data, "linewidth", 0.5),
        column_list(data, "linetype", 1),
        lineend,
    )
    coll = LineCollection(
        segments,
        colors=fill_rgba(
            column_list(data, "colour", None), column_list(data, "alpha", None)
        ),
        linewidths=widths,
        linestyles=styles,
        capstyle=CAPSTYLE[lineend],
        joinstyle=JOINSTYLE[linejoin],
    )
    ax.add_collection(coll)
    polar_arc_interp(ax, coll)


def line_gp(data, *, arrow_fill=None, lineend="butt", linejoin="round"):
    """``gg_par(col = alpha(colour, alpha), fill = alpha(arrow.fill %||%
    colour, alpha), lwd = linewidth, lty = linetype)`` of each row, with
    the line end and join."""
    from ._curvegrob import LineGp

    colours = column_list(data, "colour", None)
    alphas = column_list(data, "alpha", None)
    fills = colours if arrow_fill is None else [arrow_fill] * len(data)
    _, widths, styles = border_gp(
        colours,
        column_list(data, "linewidth", 0.5),
        column_list(data, "linetype", 1),
        lineend,
    )
    return LineGp(
        fill_rgba(colours, alphas),
        fill_rgba(fills, alphas),
        widths,
        styles,
        lineend,
        linejoin,
    )


def add_arrows(ax, lines, arrow, gp) -> None:
    """grid's heads of ``arrow`` on ``lines`` (index, points in data
    coordinates, whether a head may be at the start and at the end),
    computed when drawn."""
    from ._curvegrob import GridArrows

    if arrow is not None and lines:
        ax.add_artist(GridArrows(lines, arrow, gp))


def segment_draw_panel(
    data,
    ax,
    *,
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    na_rm=False,
) -> None:
    """``GeomSegment$draw_panel``: ``xend`` and ``yend`` default to ``x``
    and ``y``; a ``size`` stands for a missing ``linewidth``
    (``fix_linewidth``, deprecated); rows missing a position, ``linetype``
    or ``linewidth`` are dropped (``remove_missing``, named
    "geom_segment"); then each row's segment, and ``arrow``'s heads on
    those with finite ends (grid.c ``L_segments``)."""
    from .._util import deprecate_warn, remove_missing

    if "xend" not in data.columns and "x" in data.columns:
        data = data.with_columns(xend=pl.col("x"))
    if "yend" not in data.columns and "y" in data.columns:
        data = data.with_columns(yend=pl.col("y"))
    if "linewidth" not in data.columns and "size" in data.columns:
        deprecate_warn(
            "Using the `size` aesthetic with geom_segment was deprecated in "
            "ggplot2 3.4.0.\nℹ Please use the `linewidth` aesthetic instead.",
            stacklevel=4,
        )
        data = data.with_columns(linewidth=pl.col("size"))
    data = remove_missing(
        data,
        na_rm,
        ["x", "y", "xend", "yend", "linetype", "linewidth"],
        name="geom_segment",
    )
    if len(data) == 0:
        return
    x = _to_numeric_axis(data["x"].to_numpy())
    y = _to_numeric_axis(data["y"].to_numpy())
    xend = _to_numeric_axis(data["xend"].to_numpy())
    yend = _to_numeric_axis(data["yend"].to_numpy())
    draw_segments(
        ax,
        data.with_columns(
            x=pl.Series(x, dtype=pl.Float64),
            y=pl.Series(y, dtype=pl.Float64),
            xend=pl.Series(xend, dtype=pl.Float64),
            yend=pl.Series(yend, dtype=pl.Float64),
        ),
        lineend,
        linejoin,
    )
    if arrow is not None:
        ends = np.column_stack([x, y, xend, yend]).astype(float)
        add_arrows(
            ax,
            [
                (i, ends[i].reshape(2, 2), True, True)
                for i in range(len(data))
                if np.isfinite(ends[i]).all()
            ],
            arrow,
            line_gp(data, arrow_fill=arrow_fill, lineend=lineend, linejoin=linejoin),
        )
    _update_lims(ax, np.concatenate([x, xend]), np.concatenate([y, yend]))


def _to_numeric_axis(arr):
    """Coerce datetime64 / timedelta64 arrays to matplotlib's float
    representation so they can sit in the same numpy array as numeric
    coordinates — needed by ``LineCollection`` / ``column_stack``, which
    require a uniform dtype.
    """
    kind = getattr(arr.dtype, "kind", None)
    if kind == "M":  # datetime64
        from matplotlib.dates import date2num

        return date2num(arr)
    if kind == "m":  # timedelta64
        return arr.astype("float64")
    return arr


def _update_lims(ax, xs, ys):
    ax.update_datalim(
        [(float(np.min(xs)), float(np.min(ys))), (float(np.max(xs)), float(np.max(ys)))]
    )
    ax.autoscale_view()


@dataclass(frozen=True)
class Arrow:
    """grid's ``arrow()``: for line ``i`` (each recycled), the angle in
    degrees between the line and each side of the head, the length of the
    sides, the ends that get a head (1 first, 2 last, 3 both) and the
    head's type (1 open, 2 closed)."""

    angle: tuple
    length: object
    ends: tuple
    type: tuple


def arrow(angle=30, length=None, ends="last", type="open"):
    """grid's ``arrow()``: a head on a line geom's ends. ``length`` is a
    :func:`~hea.ggplot.unit` (default ``unit(0.25, "inches")``); ``ends``
    "first", "last" or "both" and ``type`` "open" or "closed", each a
    value or a sequence recycled over the lines."""
    from .._unit import Unit, unit

    def seq(v):
        return [v] if np.ndim(v) == 0 else list(v)

    angles = tuple(float(a) for a in seq(angle))
    if length is None:
        length = unit(0.25, "inches")
    if not isinstance(length, Unit):
        raise TypeError("'length' must be a 'unit' object")
    end_codes = tuple({"first": 1, "last": 2, "both": 3}.get(e) for e in seq(ends))
    type_codes = tuple({"open": 1, "closed": 2}.get(t) for t in seq(type))
    if None in end_codes or None in type_codes or not end_codes or not type_codes:
        raise ValueError("invalid 'ends' or 'type' argument")
    return Arrow(angles, length, end_codes, type_codes)


@dataclass
class GeomSegment(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x", "y", "xend|yend")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("linetype", "linewidth")
    key_glyph: str = "path"
    arrow: object = None
    arrow_fill: object = None
    lineend: str = "butt"
    linejoin: str = "round"

    def draw_layer(self, data, ax, params) -> None:
        self.draw_panel(data, ax, na_rm=bool(params.get("na_rm", False)))

    def draw_panel(self, data, ax, na_rm=False) -> None:
        segment_draw_panel(
            data,
            ax,
            arrow=self.arrow,
            arrow_fill=self.arrow_fill,
            lineend=self.lineend,
            linejoin=self.linejoin,
            na_rm=na_rm,
        )


def flip_curve(ax) -> bool:
    """ggplot2's ``flip_curve``: whether the coord or the scales mirror
    the panel once (coord_flip, a coord_trans or scale ``reverse``
    transformation, a coord's ``reverse`` of one axis), so that a curve's
    ends are swapped to keep its side."""
    from ..coords.trans import CoordTransform, _resolve_trans

    coord = getattr(ax, "_hea_coord", None)
    flip = False
    if getattr(ax, "_hea_coord_flipped", False):
        flip = not flip
    elif isinstance(coord, CoordTransform):
        for spec in (coord.x, coord.y):
            t = _resolve_trans(spec)
            if t is not None and t.name == "reverse":
                flip = not flip
    if (getattr(coord, "reverse", None) or "none") in ("x", "y"):
        flip = not flip
    for scale in (getattr(ax, "_hea_panel_scales", None) or {}).values():
        trans = getattr(scale, "transform", None)
        if trans is not None and getattr(trans, "name", None) == "reverse":
            flip = not flip
    return flip


@dataclass
class GeomCurve(GeomSegment):
    """ggplot2's ``GeomCurve``: grid's ``curveGrob`` from ``(x, y)`` to
    ``(xend, yend)``, bending to the right for a positive ``curvature``
    (0 straight), ``ncp`` control points in a region whose corner makes
    ``angle`` degrees, open X-splines of shape 0.5."""

    curvature: float = 0.5
    angle: float = 90.0
    ncp: int = 5

    def draw_panel(self, data, ax, na_rm=False) -> None:
        """``GeomCurve$draw_panel``: a warning on a non-linear coord; rows
        missing a position, ``linetype`` or ``linewidth`` dropped
        (``remove_missing``, "geom_curve"); the ends swapped where the
        panel is mirrored (``flip_curve``), the arrow's ends with them;
        ``curveGrob`` with ``square = FALSE``, ``inflect = FALSE``."""
        import warnings

        from .._util import remove_missing
        from ._curvegrob import GridCurves

        if not getattr(ax, "_hea_coord_linear", True):
            warnings.warn(
                "`geom_curve()` is not implemented for non-linear coordinates",
                UserWarning,
                stacklevel=4,
            )
        data = remove_missing(
            data,
            na_rm,
            ["x", "y", "xend", "yend", "linetype", "linewidth"],
            name="geom_curve",
        )
        if len(data) == 0:
            return
        ends = [
            _to_numeric_axis(data[c].to_numpy()).astype(float)
            for c in ("x", "y", "xend", "yend")
        ]
        arrow = self.arrow
        if flip_curve(ax):
            ends = [ends[2], ends[3], ends[0], ends[1]]
            if arrow is not None:
                arrow = dataclasses.replace(
                    arrow, ends=tuple({2: 1, 1: 2}.get(e, e) for e in arrow.ends)
                )
        ax.add_artist(
            GridCurves(
                *ends,
                line_gp(data, arrow_fill=self.arrow_fill, lineend=self.lineend),
                arrow=arrow,
                curvature=float(self.curvature),
                angle=self.angle,
                ncp=int(self.ncp),
                shape=0.5,
                square=False,
                square_shape=1.0,
                inflect=False,
            )
        )
        _update_lims(
            ax, np.concatenate([ends[0], ends[2]]), np.concatenate([ends[1], ends[3]])
        )


def geom_segment(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_segment``: a line from ``(x, y)`` to ``(xend,
    yend)``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomSegment(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            **kwargs,
        },
    )


def geom_curve(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    curvature=0.5,
    angle=90,
    ncp=5,
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_curve``: a curve from ``(x, y)`` to ``(xend,
    yend)``, bent by ``curvature`` at ``angle`` with ``ncp`` control
    points."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomCurve(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "curvature": curvature,
            "angle": angle,
            "ncp": ncp,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            **kwargs,
        },
    )

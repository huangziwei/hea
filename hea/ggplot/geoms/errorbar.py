"""Error-range geoms — ``geom_errorbar``, ``geom_errorbarh``, ``geom_linerange``,
``geom_pointrange``, ``geom_crossbar``.

All five share a ``ymin``/``ymax`` (or ``xmin``/``xmax`` for ``errorbarh``)
range concept and differ in shape:

* :class:`GeomLinerange` — vertical line ``ymin → ymax``, no caps.
* :class:`GeomErrorbar` — vertical line plus horizontal end caps.
* :class:`GeomErrorbarh` — horizontal version of ``geom_errorbar``.
* :class:`GeomPointrange` — vertical line plus a point at ``(x, y)``.
* :class:`GeomCrossbar` — rectangular outline with a thicker bar at ``y``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rmessage import message
from .._util import (
    column_list,
    compute_data_size,
    deprecate_warn,
    flip_data,
    has_flipped_aes,
    is_mapped_discrete,
    switch_orientation,
    to_series,
)
from ..aes import FromTheme
from ..coords.flip import after_coord, before_coord
from .geom import Geom
from .segment import segment_draw_panel


def _defaults(gp: dict | None, frame: pl.DataFrame) -> pl.DataFrame:
    """``data_frame0(!!!defaults(compact(gp), frame))``: each given (not
    None) entry of ``gp`` replaces the frame's column of that name."""
    given = {k: v for k, v in (gp or {}).items() if v is not None}
    if not given:
        return frame
    return frame.with_columns(
        [to_series(v, len(frame), name=k).alias(k) for k, v in given.items()]
    )


def _rep_each(values: list, k: int) -> list:
    return [v for v in values for _ in range(k)]


@dataclass
class GeomLinerange(Geom):
    key_glyph: str = "linerange"
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x|y", "ymin|xmin", "ymax|xmax")

    def setup_params(self, data, params):
        """``GeomLinerange$setup_params``: the orientation from the range
        given (``range_is_orthogonal``); x, ymin and ymax, or y, xmin and
        xmax, must be supplied."""
        flipped = has_flipped_aes(data, params, range_is_orthogonal=True)
        have = set(data.columns) | set(params)
        if not (flipped or {"x", "ymin", "ymax"} <= have):
            raise ValueError(
                "Either, x, ymin, and ymax or y, xmin, and xmax must be supplied."
            )
        return {**params, "flipped_aes": flipped}

    def setup_data(self, data, params=None):
        """``GeomLinerange$setup_data``: the orientation in the data."""
        params = params or {}
        return data.with_columns(
            flipped_aes=pl.lit(bool(params.get("flipped_aes", False)))
        )

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``lineend``, orientation and ``na_rm``."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            flipped_aes=bool(params.get("flipped_aes", False)),
            na_rm=bool(params.get("na_rm", False)),
        )

    def draw_panel(
        self, data, ax, lineend="butt", flipped_aes=False, na_rm=False
    ) -> None:
        """``GeomLinerange$draw_panel``: each row's range as the segment
        from ``(x, ymin)`` to ``(x, ymax)`` (along y when flipped), drawn by
        ``GeomSegment$draw_panel``."""
        if len(data) == 0:
            return
        data, swapped = before_coord(data, ax)
        data = flip_data(data, flipped_aes)
        data = data.with_columns(
            xend=pl.col("x"), y=pl.col("ymin"), yend=pl.col("ymax")
        )
        segment_draw_panel(
            after_coord(flip_data(data, flipped_aes), swapped),
            ax,
            lineend=lineend,
            na_rm=na_rm,
        )


@dataclass
class GeomErrorbar(GeomLinerange):
    key_glyph: str = "path"
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "width": 0.9,
            "alpha": None,
        }
    )
    required_aes: tuple = ("x|y", "ymin|xmin", "ymax|xmax")

    def setup_params(self, data, params):
        """``GeomErrorbar$setup_params``: GeomLinerange's, with a flipped
        bar's ``height`` taken as its ``width``."""
        params = super().setup_params(data, params)
        if params["flipped_aes"] and "height" in params and "width" not in params:
            params = dict(params)
            params["width"] = params.pop("height")
            message("`height` was translated to `width`.")
        return params

    def setup_data(self, data, params=None):
        """``GeomErrorbar$setup_data`` (geom-errorbar.R): in the bars'
        orientation, the caps' ``xmin``/``xmax`` at x ∓ width / 2, the width
        the data's, the layer's, else 0.9 of x's resolution without 0
        (1 on a discrete axis); ``width`` itself is dropped."""
        params = params or {}
        flipped = bool(params.get("flipped_aes", False))
        data = data.with_columns(flipped_aes=pl.lit(flipped))
        data = flip_data(data, flipped)
        if "x" not in data.columns:
            return flip_data(data, flipped)
        data = compute_data_size(
            data,
            params.get("width"),
            default=0.9,
            zero=False,
            discrete=True,
            mapped=is_mapped_discrete(
                flip_data(data, flipped),
                params,
                switch_orientation("x") if flipped else "x",
            ),
            panel_ids=params.get("panel_ids"),
        )
        data = data.with_columns(
            xmin=pl.col("x") - pl.col("width") / 2,
            xmax=pl.col("x") + pl.col("width") / 2,
        ).drop("width")
        return flip_data(data, flipped)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``lineend`` and orientation (GeomErrorbar's takes no ``na.rm``)."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            flipped_aes=bool(params.get("flipped_aes", False)),
        )

    def draw_panel(self, data, ax, lineend="butt", flipped_aes=False) -> None:
        """``GeomErrorbar$draw_panel``: each bar as one path of eight points
        broken twice by NA, the cap at ymax from xmin to xmax, the bar from
        ymax to ymin at x and the cap at ymin (along y when flipped), drawn
        as GeomPath draws it."""
        from .path import GeomPath, draw_path

        if len(data) == 0:
            return
        data, swapped = before_coord(data, ax)
        data = flip_data(data, flipped_aes)
        n = len(data)
        x, xmin, xmax, ymin, ymax = (
            data[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
            for c in ("x", "xmin", "xmax", "ymin", "ymax")
        )
        na = np.full(n, np.nan)
        frame = pl.DataFrame(
            {
                "x": np.stack([xmin, xmax, na, x, x, na, xmin, xmax], 1).ravel(),
                "y": np.stack([ymax, ymax, na, ymax, ymin, na, ymin, ymin], 1).ravel(),
                **{
                    c: pl.Series(_rep_each(column_list(data, c, d), 8))
                    for c, d in (
                        ("colour", None),
                        ("alpha", None),
                        ("linewidth", 0.5),
                        ("linetype", 1),
                    )
                },
                "group": np.repeat(np.arange(1, n + 1), 8),
            }
        )
        frame = after_coord(flip_data(frame, flipped_aes), swapped)
        draw_path(GeomPath(lineend=lineend), frame, ax)


_ERRORBARH_DEPRECATED = (
    "`geom_errorbarh()` was deprecated in ggplot2 4.0.0.\n"
    "ℹ Please use the `orientation` argument of `geom_errorbar()` instead."
)


@dataclass
class GeomErrorbarh(GeomErrorbar):
    """ggplot2's ``GeomErrorbarh``, deprecated in 4.0.0: GeomErrorbar's
    data and drawing with GeomLinerange's ``setup_params``."""

    key_glyph: str = "path"

    def setup_params(self, data, params):
        """``GeomErrorbarh$setup_params``: the deprecation, then
        GeomLinerange's."""
        deprecate_warn(_ERRORBARH_DEPRECATED)
        return GeomLinerange.setup_params(self, data, params)


@dataclass
class GeomPointrange(GeomLinerange):
    key_glyph: str = "pointrange"
    # a Geom of its own in ggplot2, which keeps ``size`` for the point
    rename_size: ClassVar[bool] = False
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "size": FromTheme("pointsize / 3"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "shape": FromTheme("pointshape"),
            "fill": FromTheme("fill %||% NA"),
            "alpha": None,
            "stroke": FromTheme("borderwidth * 2"),
        }
    )
    required_aes: tuple = ("x", "y", "ymin|xmin", "ymax|xmax")

    def setup_params(self, data, params):
        """``GeomPointrange$setup_params``: a given ``fatten`` deprecated,
        else 4; then GeomLinerange's."""
        if params.get("fatten") is not None:
            deprecate_warn(
                "The `fatten` argument of `geom_pointrange()` is deprecated as of "
                "ggplot2 4.0.0.\nℹ Please use the `size` aesthetic instead."
            )
        else:
            params = {**params, "fatten": 4}
        return super().setup_params(data, params)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``lineend``, ``fatten``, orientation and ``na_rm``."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            fatten=params.get("fatten", 4),
            flipped_aes=bool(params.get("flipped_aes", False)),
            na_rm=bool(params.get("na_rm", False)),
        )

    def draw_panel(
        self, data, ax, lineend="butt", fatten=4, flipped_aes=False, na_rm=False
    ) -> None:
        """``GeomPointrange$draw_panel``: GeomLinerange's line, then, when
        the data has its ``y`` (``x`` when flipped), GeomPoint's points at
        ``size * fatten``."""
        from .point import GeomPoint

        if len(data) == 0:
            return
        GeomLinerange.draw_panel(
            self, data, ax, lineend=lineend, flipped_aes=flipped_aes, na_rm=na_rm
        )
        pre, swapped = before_coord(data, ax)
        if ("x" if flipped_aes else "y") not in pre.columns:
            return
        points = pre.with_columns(size=pl.col("size").cast(pl.Float64) * fatten)
        GeomPoint().draw_panel(after_coord(points, swapped), ax)


@dataclass
class GeomCrossbar(GeomErrorbar):
    """Rectangular outline ``[xmin, xmax] × [ymin, ymax]`` with a thicker
    horizontal bar at ``y`` (the middle line, 2.5 times the line width).
    ggplot2 default: no fill."""

    key_glyph: str = "crossbar"

    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "fill": FromTheme("fill %||% NA"),
            "linewidth": FromTheme("borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x", "y", "ymin|xmin", "ymax|xmax")

    def setup_params(self, data, params):
        """``GeomCrossbar$setup_params``: a given ``fatten`` deprecated,
        else 2.5; then GeomErrorbar's."""
        if params.get("fatten") is not None:
            deprecate_warn(
                "The `fatten` argument of `geom_crossbar()` is deprecated as of "
                "ggplot2 4.0.0.\nℹ Please use the `middle.linewidth` argument "
                "instead."
            )
        else:
            params = {**params, "fatten": 2.5}
        return super().setup_params(data, params)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        parameters."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            linejoin=params.get("linejoin", "mitre"),
            fatten=params.get("fatten", 2.5),
            flipped_aes=bool(params.get("flipped_aes", False)),
            middle_gp=params.get("middle_gp"),
            box_gp=params.get("box_gp"),
        )

    def draw_panel(
        self,
        data,
        ax,
        lineend="butt",
        linejoin="mitre",
        fatten=2.5,
        flipped_aes=False,
        middle_gp=None,
        box_gp=None,
    ) -> None:
        """``GeomCrossbar$draw_panel``."""
        if len(data) == 0:
            return
        data, swapped = before_coord(data, ax)
        draw_crossbar(
            ax, data, swapped, lineend, linejoin, fatten, flipped_aes, middle_gp, box_gp
        )


def draw_crossbar(
    ax,
    data,
    swapped,
    lineend="butt",
    linejoin="mitre",
    fatten=2.5,
    flipped_aes=False,
    middle_gp=None,
    box_gp=None,
) -> None:
    """``GeomCrossbar$draw_panel`` on rows before the coord: each row's box
    from ``xmin`` to ``xmax`` and ``ymin`` to ``ymax`` (notched in to
    ``notchwidth`` between ``ynotchlower`` and ``ynotchupper`` when the rows
    have them) drawn as GeomPolygon draws it, and the middle line at ``y``
    ``fatten`` times as wide with no alpha, drawn as GeomSegment draws it;
    ``middle_gp`` and ``box_gp`` replace their colour, linetype and
    linewidth when given."""
    from .polygon import GeomPolygon

    data = flip_data(data, flipped_aes)
    n = len(data)

    def num(c):
        return data[c].cast(pl.Float64).fill_null(np.nan).to_numpy()

    x_min, x_max, y, y_min, y_max = (
        num(c) for c in ("xmin", "xmax", "y", "ymin", "ymax")
    )
    middle = data.with_columns(
        x=pl.Series(x_min),
        xend=pl.Series(x_max),
        yend=pl.Series(y),
        linewidth=pl.col("linewidth").cast(pl.Float64) * fatten,
        alpha=pl.lit(None, dtype=pl.Float64),
    )
    middle = _defaults(middle_gp, middle)
    has_notch = (
        "ynotchlower" in data.columns
        and "ynotchupper" in data.columns
        and not np.isnan(num("ynotchlower")[0])
        and not np.isnan(num("ynotchupper")[0])
    )
    if has_notch:
        lo, hi = num("ynotchlower"), num("ynotchupper")
        if lo[0] < y_min[0] or hi[0] > y_max[0]:
            message("Notch went outside hinges\nℹ Do you want `notch = FALSE`?")
        indent = (1 - num("notchwidth")) * (x_max - x_min) / 2
        middle = middle.with_columns(
            x=pl.col("x") + pl.Series(indent), xend=pl.col("xend") - pl.Series(indent)
        )
        xs = [
            x_min,
            x_min,
            x_min + indent,
            x_min,
            x_min,
            x_max,
            x_max,
            x_max - indent,
            x_max,
            x_max,
            x_min,
        ]
        ys = [y_max, hi, y, lo, y_min, y_min, lo, y, hi, y_max, y_max]
    else:
        xs = [x_min, x_min, x_max, x_max, x_min]
        ys = [y_max, y_min, y_min, y_max, y_max]
    k = len(xs)
    box = pl.DataFrame(
        {
            "x": np.concatenate(xs),
            "y": np.concatenate(ys),
            **{
                c: pl.Series(column_list(data, c, d) * k)
                for c, d in (
                    ("alpha", None),
                    ("colour", None),
                    ("linewidth", 0.5),
                    ("linetype", 1),
                    ("fill", None),
                )
            },
            "group": np.tile(np.arange(1, n + 1), k),
        }
    )
    box = _defaults(box_gp, box)
    GeomPolygon().draw_panel(
        after_coord(flip_data(box, flipped_aes), swapped),
        ax,
        lineend=lineend,
        linejoin=linejoin,
    )
    segment_draw_panel(
        after_coord(flip_data(middle, flipped_aes), swapped),
        ax,
        lineend=lineend,
        linejoin=linejoin,
    )


def geom_errorbar(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    orientation=None,
    lineend="butt",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_errorbar``: a line from ``ymin`` to ``ymax`` at each
    x with caps ``width`` wide (horizontal for the y orientation)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomErrorbar(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "lineend": lineend,
            **kwargs,
        },
    )


def geom_errorbarh(mapping=None, data=None, *, orientation="y", **kwargs):
    """ggplot2's ``geom_errorbarh``, deprecated in 4.0.0: a
    ``geom_errorbar(orientation = "y")`` layer."""
    deprecate_warn(_ERRORBARH_DEPRECATED, stacklevel=2)
    return geom_errorbar(mapping, data, orientation=orientation, **kwargs)


def geom_linerange(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    orientation=None,
    lineend="butt",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_linerange``: a line from ``ymin`` to ``ymax`` at
    each x."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomLinerange(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "lineend": lineend,
            **kwargs,
        },
    )


def geom_pointrange(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    orientation=None,
    fatten=None,
    lineend="butt",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_pointrange``: a line from ``ymin`` to ``ymax`` and a
    point at ``(x, y)``; ``fatten``, deprecated, scales the point."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomPointrange(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "fatten": fatten,
            "lineend": lineend,
            **kwargs,
        },
    )


def geom_crossbar(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    middle_colour=None,
    middle_color=None,
    middle_linetype=None,
    middle_linewidth=None,
    box_colour=None,
    box_color=None,
    box_linetype=None,
    box_linewidth=None,
    fatten=None,
    na_rm=False,
    orientation=None,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_crossbar``: a box from ``xmin`` to ``xmax`` and
    ``ymin`` to ``ymax`` with a line at ``y``; ``middle_*`` and ``box_*``
    are the middle line's and the box's own colour, linetype and
    linewidth (None takes the data's), and ``fatten``, deprecated, the
    middle line's width relative to the box's."""
    from ..layer import layer

    middle_gp = {
        "colour": middle_color if middle_color is not None else middle_colour,
        "linetype": middle_linetype,
        "linewidth": middle_linewidth,
    }
    box_gp = {
        "colour": box_color if box_color is not None else box_colour,
        "linetype": box_linetype,
        "linewidth": box_linewidth,
    }
    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomCrossbar(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "middle_gp": middle_gp,
            "box_gp": box_gp,
            "fatten": fatten,
            "na_rm": na_rm,
            "orientation": orientation,
            **kwargs,
        },
    )

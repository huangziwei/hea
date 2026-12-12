"""``geom_bar()``, ``geom_col()`` — bar charts.

* ``geom_bar()`` — counts per discrete x via :class:`StatCount`.
* ``geom_col()`` — uses y as supplied (``stat_identity``).

``geom_histogram`` lives in ``histogram.py`` and reuses :class:`GeomBar`.

:class:`GeomBar` gives each bar its extents before the position
(``setup_data``): ``ymin``/``ymax`` from 0 to y and ``xmin``/``xmax`` from x
and the width, which stacking and dodging then move and the bars are drawn
over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import (
    border_gp,
    column_list,
    compute_data_size,
    fill_rgba,
    flip_data,
    has_flipped_aes,
)
from ..aes import FromTheme
from .geom import Geom


@dataclass
class GeomBar(Geom):
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% NA"),
            "fill": FromTheme("fill %||% col_mix(ink, paper, 0.35)"),
            "linewidth": FromTheme("borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
            "width": 0.9,
        }
    )
    required_aes: tuple = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("xmin", "xmax", "ymin", "ymax")
    key_glyph: str = "polygon"

    def setup_params(self, data, params):
        """``GeomBar$setup_params``: the bars' orientation."""
        return {**params, "flipped_aes": has_flipped_aes(data, params)}

    def setup_data(self, data, params=None):
        """``GeomBar$setup_data`` (geom-bar.R): in the bars' orientation,
        ``ymin``/``ymax`` from 0 to y (``pmin``/``pmax``, so NA stays NA) and
        ``xmin``/``xmax`` from x by ``width`` (the data's, the layer's, else
        0.9 of x's resolution without 0 over the panels) and ``just``;
        ``width`` itself is dropped."""
        params = params or {}
        flipped = bool(params.get("flipped_aes", False))
        data = data.with_columns(flipped_aes=pl.lit(flipped))
        data = flip_data(data, flipped)
        if "x" not in data.columns or "y" not in data.columns:
            return flip_data(data, flipped)
        data = compute_data_size(
            data,
            params.get("width"),
            default=self.default_aes["width"],
            zero=False,
            panel_ids=params.get("panel_ids"),
        )
        just = float(params.get("just", 0.5))
        y = data["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        x = pl.col("x").cast(pl.Float64)
        width = pl.col("width")
        data = data.with_columns(
            ymin=pl.Series(np.where(0.0 < y, 0.0, y)),
            ymax=pl.Series(np.where(0.0 > y, 0.0, y)),
            xmin=x - width * just,
            xmax=x + width * (1 - just),
        ).drop("width")
        return flip_data(data, flipped)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``lineend`` and ``linejoin``."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            linejoin=params.get("linejoin", "mitre"),
        )

    def draw_panel(self, data, ax, lineend="butt", linejoin="mitre") -> None:
        """``GeomRect$draw_panel`` (GeomBar's): each bar over its extents,
        filled with ``fill_alpha(fill, alpha)`` and edged in its ``colour``,
        ``linewidth`` and ``linetype``; drawn as matplotlib bars lying
        across the axes when exactly one of ``flipped_aes`` and coord_flip
        (which swaps the paired x/y columns) applies, so the base is a
        sticky edge on the value axis."""
        if len(data) == 0:
            return
        xmin, xmax, ymin, ymax = (
            data[c].cast(pl.Float64).to_numpy()
            for c in ("xmin", "xmax", "ymin", "ymax")
        )
        edge, widths, styles = border_gp(
            column_list(data, "colour", None),
            column_list(data, "linewidth", 0.5),
            column_list(data, "linetype", 1),
            lineend,
        )
        style = {
            "color": fill_rgba(
                column_list(data, "fill", None), column_list(data, "alpha", None)
            ),
            "edgecolor": edge,
            "linewidth": widths,
            "align": "edge",
        }
        flipped = "flipped_aes" in data.columns and bool(
            data["flipped_aes"].fill_null(False).any()
        )
        if flipped != bool(getattr(ax, "_hea_coord_flipped", False)):
            bars = ax.barh(ymin, xmax - xmin, height=ymax - ymin, left=xmin, **style)
        else:
            bars = ax.bar(xmin, ymax - ymin, width=xmax - xmin, bottom=ymin, **style)
        for patch, linestyle in zip(bars.patches, styles):
            patch.set_linestyle(linestyle)
            patch.set_capstyle(CAPSTYLE[lineend])
            patch.set_joinstyle(JOINSTYLE[linejoin])


@dataclass
class GeomCol(GeomBar):
    """ggplot2's ``GeomCol``, the bars of ``geom_col()``."""


def geom_bar(
    mapping=None,
    data=None,
    *,
    stat="count",
    position="stack",
    just=0.5,
    lineend="butt",
    linejoin="mitre",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_bar``: bars as high as the count (``stat_count``) at
    each x, stacked."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomBar(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "just": just,
            "lineend": lineend,
            "linejoin": linejoin,
            **kwargs,
        },
    )


def geom_col(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="stack",
    just=0.5,
    lineend="butt",
    linejoin="mitre",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_col``: bars as high as ``y``, stacked."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomCol(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "just": just,
            "lineend": lineend,
            "linejoin": linejoin,
            **kwargs,
        },
    )

"""``geom_bin2d()`` and ``geom_hex()`` — 2D bin counts as rectangular tiles
or hexagonal cells.

Both go through the standard build pipeline: a :class:`StatBin2d` /
:class:`StatBinhex` computes per-bin counts, the result flows through the
``fill`` scale (default: continuous gradient mapped from ``count``), and
the geom renders one polygon per non-empty bin.

Override the default count-driven fill via
``aes(fill=after_stat("density"))`` or any explicit fill mapping. A
constant ``geom_bin2d(fill="red")`` still wins, applied after the scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import PolyCollection

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import (
    border_gp,
    column_list,
    deprecate_warn,
    fill_rgba,
    is_mapped_discrete,
    resolution,
)
from ..aes import FromTheme
from .geom import Geom


@dataclass
class GeomHex(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% NA"),
            "fill": FromTheme("fill %||% col_mix(ink, paper)"),
            "linewidth": FromTheme("borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x", "y")
    key_glyph: str = "polygon"

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``lineend``, ``linejoin`` and ``linemitre``."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            linejoin=params.get("linejoin", "mitre"),
            linemitre=params.get("linemitre", 10),
            scales=params.get("scales"),
        )

    def draw_panel(self, data, ax, **params) -> None:
        """``Geom$draw_panel``: :meth:`draw_group` for each group, in order
        of the groups."""
        if len(data) == 0:
            return
        if "group" not in data.columns:
            self.draw_group(data, ax, **params)
            return
        for g in data["group"].unique().sort(nulls_last=True):
            self.draw_group(data.filter(pl.col("group") == g), ax, **params)

    def draw_group(
        self, data, ax, lineend="butt", linejoin="mitre", linemitre=10, scales=None
    ) -> None:
        """``GeomHex$draw_group`` (geom-hex.R): a hexagon around each row
        (``hexbin::hexcoords``), half the first row's ``width`` across and
        ``height / sqrt(3) / 2`` from its centre to a side's corner (from
        the data's resolution when absent), drawn as grid's
        ``polygonGrob`` in each row's ``fill_alpha(fill, alpha)``,
        ``colour``, ``linewidth`` and ``linetype``."""
        from .._hexbin import hexcoords

        if "linewidth" not in data.columns and "size" in data.columns:
            deprecate_warn(
                f"Using the `size` aesthetic with {self.snake_class()} was "
                "deprecated in ggplot2 3.4.0.\nℹ Please use the `linewidth` "
                "aesthetic instead.",
                stacklevel=4,
            )
            data = data.with_columns(linewidth=pl.col("size"))
        if len(data) == 0:
            return
        params = {"scales": scales}
        if "width" in data.columns:
            dx = float(data["width"][0]) / 2
        else:
            mapped = is_mapped_discrete(data, params, "x")
            dx = resolution(data["x"], False, True, mapped=mapped)
        if "height" in data.columns:
            dy = float(data["height"][0]) / math.sqrt(3) / 2
        else:
            mapped = is_mapped_discrete(data, params, "y")
            dy = (
                resolution(data["y"], False, True, mapped=mapped)
                / math.sqrt(3)
                / 2
                * 1.15
            )
        hx, hy = hexcoords(dx, dy)
        x = data["x"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        y = data["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        verts = np.stack([hx[None, :] + x[:, None], hy[None, :] + y[:, None]], axis=-1)
        edge, widths, styles = border_gp(
            column_list(data, "colour", None),
            column_list(data, "linewidth", 0.5),
            column_list(data, "linetype", 1),
            lineend,
        )
        coll = PolyCollection(
            verts,
            closed=True,
            facecolors=fill_rgba(
                column_list(data, "fill", None), column_list(data, "alpha", None)
            ),
            edgecolors=edge,
            linewidths=widths,
            linestyles=styles,
            capstyle=CAPSTYLE[lineend],
            joinstyle=JOINSTYLE[linejoin],
        )
        ax.add_collection(coll)
        finite = verts[np.isfinite(verts).all(axis=-1)]
        if finite.size:
            ax.update_datalim(finite)
            ax.autoscale_view()


def geom_hex(
    mapping=None,
    data=None,
    *,
    stat="binhex",
    position="identity",
    lineend="butt",
    linejoin="mitre",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_hex``: hexagons filled by the count in each
    hexagonal bin (``stat_bin_hex``)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomHex(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )


def geom_bin_2d(
    mapping=None,
    data=None,
    *,
    stat="bin2d",
    position="identity",
    lineend="butt",
    linejoin="mitre",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_bin_2d``: tiles filled by the count in each
    rectangular bin (``stat_bin_2d``)."""
    from ..layer import layer
    from .rect import GeomBin2d

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomBin2d(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"na_rm": na_rm, "lineend": lineend, "linejoin": linejoin, **kwargs},
    )


geom_bin2d = geom_bin_2d

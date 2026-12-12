"""``geom_rect``, ``geom_tile``, ``geom_raster`` — rectangular geoms.

Each geom's ``setup_data`` (ggplot2's) gives every row its extent
``xmin``/``xmax``/``ymin``/``ymax``, which the draw reads:

* :class:`GeomRect` takes them as given, or resolves a missing pair from
  the centre and the size (``resolve_rect``).
* :class:`GeomTile` centres a ``width`` × ``height`` cell (the data's, the
  layer's, else 1 resolution of each axis per panel) on ``(x, y)``.
* :class:`GeomRaster` sizes the cells by the grid's spacing, placed by
  ``hjust``/``vjust``, and draws them as one image.

Every rectangle is filled with ``fill_alpha(fill, alpha)`` and edged in
its own ``colour``, ``linewidth`` and ``linetype``, as ``GeomRect``'s
``rectGrob`` draws them.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import (
    border_gp,
    cli_collapse,
    column_list,
    compute_data_size,
    fill_rgba,
    is_mapped_discrete,
    resolution,
)
from ..aes import FromTheme
from .geom import Geom


def resolve_rect(lo=None, hi=None, center=None, length=None, *, fun: str, type: str):
    """ggplot2's ``resolve_rect`` (geom-rect.R): an interval's two ends
    from any two of its ends, centre and length."""
    absent = [lo is None, hi is None, center is None, length is None]
    if sum(absent) > 2:
        names = (
            ["xmin", "xmax", "x", "width"]
            if type == "x"
            else ["ymin", "ymax", "y", "height"]
        )
        present = [n for n, a in zip(names, absent) if not a]
        raise ValueError(
            f"`{fun}()` requires two of the following aesthetics: "
            f"{cli_collapse(names, last='or')}.\nℹ Currently, {cli_collapse(present)} is present."
        )
    if absent[0] and absent[1]:
        return center - 0.5 * length, center + 0.5 * length
    if absent[0]:
        lo = hi - length if center is None else hi - 2 * (hi - center)
    if absent[1]:
        hi = lo + length if center is None else lo + 2 * (center - lo)
    return lo, hi


@dataclass
class GeomRect(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% NA"),
            "fill": FromTheme("fill %||% col_mix(ink, paper, 0.35)"),
            "linewidth": FromTheme("borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x|width|xmin|xmax", "y|height|ymin|ymax")
    key_glyph: str = "polygon"

    def setup_data(self, data, params=None):
        """``GeomRect$setup_data``: a required aesthetic missing from the
        data taken from the layer's parameters, then each missing pair of
        ends resolved from the centre and size (``resolve_rect``); as in
        R, a resolved end is kept only for more than one row."""
        params = params or {}
        if all(c in data.columns for c in ("xmin", "xmax", "ymin", "ymax")):
            return data
        required = [a for r in self.required_aes for a in r.split("|")]
        missing = [a for a in required if a not in data.columns]
        for a in missing:
            if a in params:
                data = data.with_columns(pl.lit(params[a]).alias(a))
        fun = self.snake_class()
        for lo_n, hi_n, c_n, len_n, kind in (
            ("xmin", "xmax", "x", "width", "x"),
            ("ymin", "ymax", "y", "height", "y"),
        ):
            if lo_n in data.columns and hi_n in data.columns:
                continue
            cols = [
                data[n].cast(pl.Float64) if n in data.columns else None
                for n in (lo_n, hi_n, c_n, len_n)
            ]
            lo, hi = resolve_rect(*cols, fun=fun, type=kind)
            for name, v in ((lo_n, lo), (hi_n, hi)):
                if v is not None and len(v) > 1:
                    data = data.with_columns(v.alias(name))
        return data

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
        """``GeomRect$draw_panel``: a rectangle per row, filled with
        ``fill_alpha(fill, alpha)`` (the alpha is the fill's alone) and
        edged in its ``colour``, ``linewidth`` and ``linetype``; on a
        non-linear coord, each row's four corners (top left, top right,
        bottom right, bottom left) as a polygon of its own group drawn by
        GeomPolygon."""
        if len(data) == 0:
            return
        if not getattr(ax, "_hea_coord_linear", True):
            from .polygon import GeomPolygon

            corners = ("xmin", "xmax", "ymin", "ymax")
            keep = [c for c in data.columns if c not in ("x", "y", *corners)]
            n = len(data)
            index = np.repeat(np.arange(n), 4)
            xmin, xmax, ymin, ymax = (
                data[c].cast(pl.Float64).to_numpy() for c in corners
            )
            new = data.select(keep)[index].with_columns(
                x=pl.Series(np.column_stack([xmin, xmax, xmax, xmin]).ravel()),
                y=pl.Series(np.column_stack([ymax, ymax, ymin, ymin]).ravel()),
                group=pl.Series(index + 1),
            )
            GeomPolygon().draw_panel(new, ax, lineend=lineend, linejoin=linejoin)
            return

        xmin, xmax, ymin, ymax = (
            data[c].cast(pl.Float64).to_numpy()
            for c in ("xmin", "xmax", "ymin", "ymax")
        )
        patches = [
            Rectangle((x0, y0), w, h)
            for x0, y0, w, h in zip(xmin, ymin, xmax - xmin, ymax - ymin)
        ]
        edge, widths, styles = border_gp(
            column_list(data, "colour", None),
            column_list(data, "linewidth", 0.5),
            column_list(data, "linetype", 1),
            lineend,
        )
        coll = PatchCollection(
            patches,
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
        ax.update_datalim(
            [
                (float(xmin.min()), float(ymin.min())),
                (float(xmax.max()), float(ymax.max())),
            ]
        )
        ax.autoscale_view()


@dataclass
class GeomTile(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "fill": FromTheme("fill %||% col_mix(ink, paper, 0.2)"),
            "colour": FromTheme("colour %||% NA"),
            "linewidth": FromTheme("0.4 * borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
            "width": 1.0,
            "height": 1.0,
        }
    )
    required_aes: tuple = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("xmin", "xmax", "ymin", "ymax")
    key_glyph: str = "polygon"

    def setup_data(self, data, params=None):
        """``GeomTile$setup_data`` (geom-tile.R): ``width`` and ``height``
        (the data's, the layer's, else the default 1 times each panel's
        resolution, 1 on a discrete axis), the cell's extent about (x, y),
        and ``width``/``height`` dropped."""
        params = params or {}
        if "x" not in data.columns or "y" not in data.columns:
            return data
        for target, axis in (("width", "x"), ("height", "y")):
            data = compute_data_size(
                data,
                params.get(target),
                default=self.default_aes[target],
                target=target,
                panels="by",
                zero=False,
                discrete=True,
                mapped=is_mapped_discrete(data, params, axis),
            )
        x, y = pl.col("x").cast(pl.Float64), pl.col("y").cast(pl.Float64)
        return data.with_columns(
            xmin=x - pl.col("width") / 2,
            xmax=x + pl.col("width") / 2,
            ymin=y - pl.col("height") / 2,
            ymax=y + pl.col("height") / 2,
        ).drop("width", "height")

    draw_layer = GeomRect.draw_layer
    draw_panel = GeomRect.draw_panel


@dataclass
class GeomBin2d(GeomTile):
    """ggplot2's ``GeomBin2d``, the tiles of ``geom_bin_2d()``."""


@dataclass
class GeomRaster(Geom):
    extra_params: ClassVar[tuple[str, ...]] = ("hjust", "vjust")
    """``geom_raster()``: one image of equal cells over a regular grid
    (ggplot2's ``GeomRaster``)."""

    default_aes: dict = field(
        default_factory=lambda: {
            "fill": FromTheme("fill %||% col_mix(ink, paper, 0.2)"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = (
        "fill",
        "xmin",
        "xmax",
        "ymin",
        "ymax",
    )
    key_glyph: str = "polygon"

    def setup_data(self, data, params=None):
        """``GeomRaster$setup_data`` (geom-raster.R): each cell the grid's
        spacing in x and y (the smallest gap, with a warning, when the
        gaps differ by more than √ε), its extent placed by ``hjust`` and
        ``vjust``."""
        params = params or {}
        if "x" not in data.columns or "y" not in data.columns:
            return data
        precision = float(np.sqrt(np.finfo(float).eps))
        hjust = float(params.get("hjust", 0.5))
        vjust = float(params.get("vjust", 0.5))
        size = []
        for axis in ("x", "y"):
            v = data[axis].cast(pl.Float64).fill_null(np.nan).to_numpy()
            gaps = np.diff(np.unique(v[~np.isnan(v)]))
            if len(gaps) == 0:
                size.append(1.0)
            elif np.any(np.abs(np.diff(gaps)) > precision):
                warnings.warn(
                    "Raster pixels are placed at uneven horizontal intervals and "
                    "will be shifted\nℹ Consider using `geom_tile()` instead.",
                    UserWarning,
                    stacklevel=4,
                )
                size.append(float(gaps.min()))
            else:
                size.append(float(gaps[0]))
        w, h = size
        x, y = pl.col("x").cast(pl.Float64), pl.col("y").cast(pl.Float64)
        return data.with_columns(
            xmin=x - w * (1 - hjust),
            xmax=x + w * hjust,
            ymin=y - h * (1 - vjust),
            ymax=y + h * vjust,
        )

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``interpolate``."""
        self.draw_panel(data, ax, interpolate=bool(params.get("interpolate", False)))

    def draw_panel(self, data, ax, interpolate=False) -> None:
        """``GeomRaster$draw_panel``: each row's cell at its grid index
        ``(x - min(x)) / resolution(x)`` (truncated) in ``alpha(fill,
        alpha)``, an empty cell or an NA fill transparent, the image
        spanning the cells' extents, interpolated linearly when
        ``interpolate``. On a non-linear coord, ggplot2's message and the
        cells drawn as GeomRect, edged in their fill 0.3 wide."""
        if len(data) == 0:
            return
        if not getattr(ax, "_hea_coord_linear", True):
            from ..._rmessage import message
            from .._util import snakeize

            coord = getattr(ax, "_hea_coord", None)
            message(
                f"`{self.snake_class()}()` only works with linear coordinate "
                f"systems, not `{snakeize(type(coord).__name__)}()`.\n"
                "ℹ Falling back to drawing as `geom_rect()`."
            )
            data = data.with_columns(linewidth=pl.lit(0.3), colour=data["fill"])
            GeomRect().draw_panel(data, ax)
            return
        x = data["x"].cast(pl.Float64).to_numpy()
        y = data["y"].cast(pl.Float64).to_numpy()
        x_pos = np.trunc((x - x.min()) / resolution(x, zero=False)).astype(int)
        y_pos = np.trunc((y - y.min()) / resolution(y, zero=False)).astype(int)
        nrow, ncol = int(y_pos.max()) + 1, int(x_pos.max()) + 1
        grid = np.zeros((nrow, ncol, 4))
        grid[nrow - 1 - y_pos, x_pos] = fill_rgba(
            column_list(data, "fill", None), column_list(data, "alpha", None)
        )
        extent = (
            float(np.nanmin(data["xmin"].cast(pl.Float64).to_numpy())),
            float(np.nanmax(data["xmax"].cast(pl.Float64).to_numpy())),
            float(np.nanmin(data["ymin"].cast(pl.Float64).to_numpy())),
            float(np.nanmax(data["ymax"].cast(pl.Float64).to_numpy())),
        )
        ax.imshow(
            grid,
            extent=extent,
            origin="upper",
            aspect="auto",
            interpolation="bilinear" if interpolate else "nearest",
        )


def geom_rect(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    lineend="butt",
    linejoin="mitre",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_rect``: rectangles from ``xmin``, ``xmax``, ``ymin``
    and ``ymax``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomRect(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"na_rm": na_rm, "lineend": lineend, "linejoin": linejoin, **kwargs},
    )


def geom_tile(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    lineend="butt",
    linejoin="mitre",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_tile``: rectangles centred at ``(x, y)`` of
    ``width`` and ``height``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomTile(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"na_rm": na_rm, "lineend": lineend, "linejoin": linejoin, **kwargs},
    )


def geom_raster(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    interpolate=False,
    hjust=0.5,
    vjust=0.5,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_raster``: tiles of equal size drawn as one image,
    placed by ``hjust`` and ``vjust``."""
    from .._util import check_number_decimal
    from ..layer import layer

    check_number_decimal(hjust, "hjust")
    check_number_decimal(vjust, "vjust")
    return layer(
        mapping=mapping,
        data=data,
        geom=GeomRaster(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "interpolate": interpolate,
            "hjust": hjust,
            "vjust": vjust,
            **kwargs,
        },
    )

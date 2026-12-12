"""``geom_violin()`` — symmetric KDE polygon per group.

Reads ``y`` (KDE eval points) + ``violinwidth`` (per-group normalised
density) from :class:`StatYdensity`; ``setup_data`` bounds each group by
``xmin``/``xmax`` at ``x ∓ width / 2``, and ``draw_group`` draws the
outline at ``x ∓ violinwidth · width / 2`` as GeomPolygon draws it, and the
quantile lines as GeomPath draws them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import (
    DEPRECATED,
    arg_match0,
    check_numeric,
    compute_data_size,
    deprecate_warn,
    flip_data,
    has_flipped_aes,
    to_series,
)
from ..aes import FromTheme
from .geom import Geom


@dataclass
class GeomViolin(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "weight": 1.0,
            "colour": FromTheme("colour %||% col_mix(ink, paper, 0.2)"),
            "fill": FromTheme("fill %||% paper"),
            "linewidth": FromTheme("borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
            "width": 0.9,
        }
    )
    required_aes: tuple = ("x", "y")
    key_glyph: str = "polygon"

    def setup_params(self, data, params):
        """``GeomViolin$setup_params``: the orientation (``ambiguous``)."""
        return {
            **params,
            "flipped_aes": has_flipped_aes(data, params, ambiguous=True),
        }

    def setup_data(self, data, params=None):
        """``GeomViolin$setup_data`` (geom-violin.R): in the violins'
        orientation, ``width`` (the data's, the layer's, else 0.9 of x's
        resolution) and each group's bounding ``xmin``/``xmax`` at x ∓
        width / 2, the rows in group order (``dapply`` by group)."""
        params = params or {}
        flipped = bool(params.get("flipped_aes", False))
        data = data.with_columns(flipped_aes=pl.lit(flipped))
        data = flip_data(data, flipped)
        if "x" not in data.columns:
            return flip_data(data, flipped)
        data = compute_data_size(
            data, params.get("width"), default=0.9, panel_ids=params.get("panel_ids")
        )
        if "group" in data.columns:
            data = data.sort("group", maintain_order=True, nulls_last=True)
        data = data.with_columns(
            xmin=pl.col("x") - pl.col("width") / 2,
            xmax=pl.col("x") + pl.col("width") / 2,
        )
        return flip_data(data, flipped)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer`` and ``Geom$draw_panel``: :meth:`draw_group`
        for each group, in order of the groups, with the layer's
        ``quantile_gp`` and orientation, the only parameters of GeomViolin's
        ``Geom$parameters()`` keeps (a ``lineend`` or ``linejoin`` given to
        the layer is accepted and not used)."""
        if len(data) == 0:
            return
        for g in data["group"].unique().sort(nulls_last=True):
            self.draw_group(
                data.filter(pl.col("group") == g),
                ax,
                quantile_gp=params.get("quantile_gp"),
                flipped_aes=bool(params.get("flipped_aes", False)),
            )

    def draw_group(self, data, ax, quantile_gp=None, flipped_aes=False) -> None:
        """``GeomViolin$draw_group`` (geom-violin.R): the outline, up the
        left edge at ``x - violinwidth * (x - xmin)`` in order of ``y`` and
        back down the right edge at ``x + violinwidth * (xmax - x)``, closed
        on its first point, drawn as GeomPolygon draws it; then, unless
        ``quantile_gp``'s linetype is 0 or blank, each quantile's rows as a
        line across the violin, drawn as GeomPath draws it with
        ``quantile_gp``'s colour, linetype and linewidth over the rows'
        own."""
        from ..coords.flip import after_coord, before_coord
        from .path import GeomPath, draw_path
        from .polygon import GeomPolygon

        if quantile_gp is None:
            quantile_gp = {"linetype": 0}
        data, swapped = before_coord(data, ax)
        data = flip_data(data, flipped_aes)
        x, xmin, xmax, y, vw = (
            data[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
            for c in ("x", "xmin", "xmax", "y", "violinwidth")
        )
        data = data.with_columns(
            xminv=pl.Series(x - vw * (x - xmin)), xmaxv=pl.Series(x + vw * (xmax - x))
        )
        up = np.argsort(y, kind="stable")
        down = np.argsort(-y, kind="stable")
        newdata = pl.concat(
            [
                data.with_columns(x=pl.col("xminv"))[up],
                data.with_columns(x=pl.col("xmaxv"))[down],
            ]
        )
        newdata = flip_data(pl.concat([newdata, newdata[:1]]), flipped_aes)
        GeomPolygon().draw_panel(after_coord(newdata, swapped), ax)

        if "quantile" not in newdata.columns or _no_lines(quantile_gp.get("linetype")):
            return
        q = newdata["quantile"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        quantiles = newdata.filter(pl.Series(~np.isnan(q)))
        if len(quantiles) == 0:
            return
        values = quantiles["quantile"].to_list()
        first = list(dict.fromkeys(values))
        quantiles = quantiles.with_columns(
            group=pl.Series([first.index(v) + 1 for v in values])
        )
        for name in ("linetype", "linewidth", "colour"):
            if quantile_gp.get(name) is not None:
                quantiles = quantiles.with_columns(
                    to_series(quantile_gp[name], len(quantiles), name=name).alias(name)
                )
        draw_path(GeomPath(), after_coord(quantiles, swapped), ax)


def _no_lines(linetype) -> bool:
    """``all(linetype == 0) || all(linetype == "blank")``, a missing
    linetype (R's NULL) none at all."""
    values = list(linetype) if isinstance(linetype, (list, tuple)) else [linetype]
    if linetype is None:
        values = []
    zero = all(v == "0" if isinstance(v, str) else v == 0 for v in values)
    return zero or all(v == "blank" for v in values)


def geom_violin(
    mapping=None,
    data=None,
    *,
    stat="ydensity",
    position="dodge",
    trim=True,
    bounds=(-math.inf, math.inf),
    quantile_colour=None,
    quantile_color=None,
    quantile_linetype=0,
    quantile_linewidth=None,
    draw_quantiles=DEPRECATED,
    scale="area",
    na_rm=False,
    orientation=None,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_violin``: ``stat_ydensity``'s densities drawn as
    violins, with quantile lines drawn when ``quantile_linetype`` is not
    0. ``draw_quantiles`` (deprecated in ggplot2 4.0) is the stat's
    ``quantiles`` when the stat takes them, and turns the lines on.
    ``scale`` must be ``"area"``, ``"count"`` or ``"width"``."""
    from ..layer import layer, validate_subclass

    extra = {}
    if draw_quantiles is not DEPRECATED:
        deprecate_warn(
            "The `draw_quantiles` argument of `geom_violin()` is deprecated as of "
            "ggplot2 4.0.0.\nℹ Please use the `quantiles.linetype` argument instead.",
            stacklevel=2,
        )
        check_numeric(draw_quantiles, "draw_quantiles")
        stat = validate_subclass(stat, "Stat")
        if "quantiles" in stat.layer_parameters():
            extra["quantiles"] = draw_quantiles
        if quantile_linetype is not None:
            # base's max() of a string and 1 compares them as strings
            quantile_linetype = (
                max(quantile_linetype, "1")
                if isinstance(quantile_linetype, str)
                else max(quantile_linetype, 1)
            )
    scale = arg_match0(scale, ("area", "count", "width"), "scale")
    quantile_gp = {
        "colour": quantile_color if quantile_color is not None else quantile_colour,
        "linetype": quantile_linetype,
        "linewidth": quantile_linewidth,
    }
    params = {
        "trim": trim,
        "scale": scale,
        "na_rm": na_rm,
        "orientation": orientation,
        "bounds": bounds,
        "quantile_gp": quantile_gp,
        **extra,
    }
    for k, v in kwargs.items():
        params.setdefault(k, v)
    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomViolin(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )

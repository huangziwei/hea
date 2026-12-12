"""``geom_smooth()`` — smoothed conditional means, with optional CI ribbon.

ggplot2's ``GeomSmooth$draw_group`` draws, for each group, GeomRibbon's
band (the confidence interval) and then GeomLine's path (the fitted
curve), so a group's line sits on its band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import has_flipped_aes
from ..aes import FromTheme
from .geom import Geom
from .path import GeomLine, draw_path
from .ribbon import GeomRibbon


@dataclass
class GeomSmooth(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% accent"),
            "fill": FromTheme("fill %||% col_mix(ink, paper, 0.6)"),
            "linewidth": FromTheme("2 * linewidth"),
            "linetype": FromTheme("linetype"),
            "weight": 1.0,
            "alpha": 0.4,
        }
    )
    required_aes: tuple = ("x", "y")
    optional_aes: ClassVar[tuple[str, ...]] = ("ymin", "ymax")
    key_glyph: str = "smooth"

    se: bool | None = None
    lineend: str = "butt"
    linejoin: str = "round"
    linemitre: float = 10.0

    def setup_params(self, data, params):
        """``GeomSmooth$setup_params``: the orientation (an orthogonal
        range, ``ambiguous``) and ``se`` when not given, true when the data
        has the range."""
        flipped = has_flipped_aes(
            data, params, range_is_orthogonal=True, ambiguous=True
        )
        se = params.get("se", self.se)
        if se is None:
            names = ("xmin", "xmax") if flipped else ("ymin", "ymax")
            se = all(c in data.columns for c in names)
        return {**params, "flipped_aes": flipped, "se": se}

    def setup_data(self, data, params=None):
        """``GeomSmooth$setup_data``: GeomLine's."""
        return GeomLine().setup_data(data, params)

    def draw_layer(self, data, ax, params) -> None:
        """``GeomSmooth$draw_group`` for each group: GeomRibbon's band with
        no outline (``colour = NA``) when ``se`` and the data has the range,
        then GeomLine's path with the colour's own alpha (``alpha = NA``)."""
        if len(data) == 0:
            return
        params = params or {}
        flipped = bool(params.get("flipped_aes", False))
        se = bool(params.get("se", False))
        ymin, ymax = ("xmin", "xmax") if flipped else ("ymin", "ymax")
        has_ribbon = se and ymin in data.columns and ymax in data.columns
        line = GeomLine(
            lineend=self.lineend, linejoin=self.linejoin, linemitre=self.linemitre
        )
        if "group" in data.columns:
            gids = np.unique(data["group"].to_numpy())
            parts = [data.filter(pl.col("group") == gid) for gid in gids]
        else:
            parts = [data]
        for part in parts:
            if has_ribbon:
                GeomRibbon().draw_group(
                    part.with_columns(pl.lit(None, dtype=pl.Utf8).alias("colour")),
                    ax,
                    flipped_aes=flipped,
                )
            draw_path(
                line,
                part.with_columns(pl.lit(None, dtype=pl.Float64).alias("alpha")),
                ax,
            )


def geom_smooth(
    mapping=None,
    data=None,
    *,
    stat="smooth",
    position="identity",
    method=None,
    formula=None,
    se=True,
    na_rm=False,
    orientation=None,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_smooth``: the layer of :class:`GeomSmooth`, its
    ``method`` and ``formula`` given to the stat only when it is
    ``"smooth"``."""
    from ..layer import Layer

    params = {"orientation": orientation, "se": se, **kwargs}
    if isinstance(stat, str) and stat == "smooth":
        if method is not None:
            params["method"] = method
        if formula is not None:
            params["formula"] = formula
    return Layer(
        geom=GeomSmooth(),
        stat=stat,
        position=position,
        mapping=mapping,
        data=data,
        geom_params=params,
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )

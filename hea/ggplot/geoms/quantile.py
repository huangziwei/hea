"""ggplot2's ``GeomQuantile`` (geom-quantile.R): ``GeomPath`` drawing
:class:`hea.ggplot.stats.quantile.StatQuantile`'s lines."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..aes import FromTheme
from .path import GeomPath


@dataclass
class GeomQuantile(GeomPath):
    """ggplot2's ``GeomQuantile``: GeomPath with a ``weight`` of 1 and the
    accent colour by default."""

    default_aes: dict = field(
        default_factory=lambda: {
            "weight": 1.0,
            "colour": FromTheme("colour %||% accent"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )


def geom_quantile(
    mapping=None,
    data=None,
    *,
    stat="quantile",
    position="identity",
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_quantile``: quantile regression lines
    (:func:`hea.ggplot.stats.quantile.stat_quantile`)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        stat=stat,
        geom=GeomQuantile(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )

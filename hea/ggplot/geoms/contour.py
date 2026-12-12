"""ggplot2's contour geoms (geom-contour.R): ``GeomContour``, a
``GeomPath`` drawing ``stat_contour``'s lines, and ``GeomContourFilled``,
a ``GeomPolygon`` drawing ``stat_contour_filled``'s bands, each band one
group whose rings are its subgroups."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..aes import FromTheme
from .path import GeomPath
from .polygon import GeomPolygon


@dataclass
class GeomContour(GeomPath):
    """ggplot2's ``GeomContour``: a ``GeomPath`` in the theme's accent
    colour."""

    default_aes: dict = field(
        default_factory=lambda: {
            "weight": 1.0,
            "colour": FromTheme("colour %||% accent"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )


@dataclass
class GeomContourFilled(GeomPolygon):
    """ggplot2's ``GeomContourFilled``: a ``GeomPolygon``."""


def geom_contour(
    mapping=None,
    data=None,
    *,
    stat="contour",
    position="identity",
    bins=None,
    binwidth=None,
    breaks=None,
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
    """ggplot2's ``geom_contour``: the lines where ``z`` on an ``(x, y)``
    grid crosses each contour break (``stat_contour``)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomContour(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "bins": bins,
            "binwidth": binwidth,
            "breaks": breaks,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )


def geom_contour_filled(
    mapping=None,
    data=None,
    *,
    stat="contour_filled",
    position="identity",
    bins=None,
    binwidth=None,
    breaks=None,
    rule="evenodd",
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_contour_filled``: the bands of ``z`` on an ``(x,
    y)`` grid between successive contour breaks (``stat_contour_filled``),
    filled by band."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomContourFilled(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "bins": bins,
            "binwidth": binwidth,
            "breaks": breaks,
            "rule": rule,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )

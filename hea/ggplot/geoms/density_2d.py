"""ggplot2's 2-D density geoms (geom-density2d.R): ``GeomDensity2d``, a
``GeomPath`` drawing ``stat_density_2d``'s contour lines, and
``GeomDensity2dFilled``, a ``GeomPolygon`` drawing
``stat_density_2d_filled``'s bands."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..aes import FromTheme
from .path import GeomPath
from .polygon import GeomPolygon


@dataclass
class GeomDensity2d(GeomPath):
    """ggplot2's ``GeomDensity2d``: a ``GeomPath`` in the theme's accent
    colour."""

    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% accent"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )


@dataclass
class GeomDensity2dFilled(GeomPolygon):
    """ggplot2's ``GeomDensity2dFilled``: a ``GeomPolygon``."""


def geom_density_2d(
    mapping=None,
    data=None,
    *,
    stat="density_2d",
    position="identity",
    contour_var="density",
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_density_2d``: the contour lines of the 2-D kernel
    density of ``(x, y)`` (``stat_density_2d``)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        stat=stat,
        geom=GeomDensity2d(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            "contour": True,
            "contour_var": contour_var,
            "na_rm": na_rm,
            **kwargs,
        },
    )


geom_density2d = geom_density_2d


def geom_density_2d_filled(
    mapping=None,
    data=None,
    *,
    stat="density_2d_filled",
    position="identity",
    contour_var="density",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_density_2d_filled``: the bands between the contour
    lines of the 2-D kernel density of ``(x, y)``
    (``stat_density_2d_filled``)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        stat=stat,
        geom=GeomDensity2dFilled(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "contour": True,
            "contour_var": contour_var,
            **kwargs,
        },
    )


geom_density2d_filled = geom_density_2d_filled

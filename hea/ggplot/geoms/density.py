"""``geom_density()`` — ggplot2's ``GeomDensity``: a ``GeomArea`` (the
band from 0 to the density after ``setup_data``, stacked by a stacking
position) drawn with a black outline and no fill by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..aes import FromTheme
from .ribbon import GeomArea, _outline_type


@dataclass
class GeomDensity(GeomArea):
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "fill": FromTheme("fill %||% NA"),
            "weight": 1.0,
            "alpha": None,
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
        }
    )
    key_glyph: str = "polygon"


def geom_density(
    mapping=None,
    data=None,
    *,
    stat="density",
    position="identity",
    outline_type="upper",
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_density``: the kernel density estimate
    (``stat_density``) drawn as an area, its outline by ``outline_type``."""
    from ..layer import layer

    outline_type = _outline_type(outline_type)
    return layer(
        mapping=mapping,
        data=data,
        geom=GeomDensity(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "outline_type": outline_type,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )

"""``stat_unique()`` — drop duplicate rows. Used to overlay an unduplicated
scatter on top of a coloured one, or to ensure each ``(x, y)`` pair shows
only once when the same combination repeats in the data.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..aes import split_layer_kwargs
from .stat import Stat


@dataclass
class StatUnique(Stat):
    def compute_panel(self, data, params):
        if len(data) == 0:
            return data
        return data.unique(maintain_order=True)


def stat_unique(
    mapping=None, data=None, *, geom="point", position="identity", **kwargs
):
    """ggplot2's ``stat_unique``: a layer of ``geom`` (a geom or a geom's
    name) whose data are the distinct rows."""
    from ..layer import Layer

    aes_params, geom_params = split_layer_kwargs(kwargs)

    return Layer(
        geom=geom,
        stat=StatUnique(),
        position=position,
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
    )

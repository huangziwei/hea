"""ggplot2's ``GeomSpoke`` (geom-spoke.R): a ``GeomSegment`` from each
``(x, y)`` in the direction ``angle`` (radians) for ``radius``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from ..._rmath1 import r_cos, r_sin
from .segment import GeomSegment


@dataclass
class GeomSpoke(GeomSegment):
    """ggplot2's ``GeomSpoke``: GeomSegment with ``xend`` and ``yend`` from
    ``angle`` and ``radius``."""

    required_aes: tuple = ("x", "y", "angle", "radius")

    def setup_data(self, data, params=None):
        """``GeomSpoke$setup_data``: ``radius`` and ``angle`` from the data,
        else the parameters, then ``xend = x + cos(angle) * radius`` and
        ``yend = y + sin(angle) * radius``."""
        params = params or {}
        for name in ("radius", "angle"):
            if name not in data.columns and params.get(name) is not None:
                v = np.resize(np.asarray(params[name], dtype=float).ravel(), len(data))
                data = data.with_columns(pl.Series(name, v))
        x = data["x"].cast(pl.Float64).to_numpy()
        y = data["y"].cast(pl.Float64).to_numpy()
        angle = data["angle"].cast(pl.Float64).to_numpy()
        radius = data["radius"].cast(pl.Float64).to_numpy()
        return data.with_columns(
            xend=pl.Series(x + r_cos(angle) * radius),
            yend=pl.Series(y + r_sin(angle) * radius),
        )


def geom_spoke(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_spoke``: a line segment from each ``(x, y)`` at
    ``angle`` (in radians) of length ``radius``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        stat=stat,
        geom=GeomSpoke(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            **kwargs,
        },
    )


def stat_spoke(*args, **kwargs):
    """ggplot2's ``stat_spoke``: defunct since ggplot2 2.0.0, lifecycle's
    ``deprecate_stop``; :func:`geom_spoke` draws spokes."""
    raise RuntimeError(
        "`stat_spoke()` was deprecated in ggplot2 2.0.0 and is now defunct.\n"
        "ℹ Please use `geom_spoke()` instead."
    )

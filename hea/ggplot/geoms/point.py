"""``geom_point()`` — scatter plot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from ..aes import FromTheme, split_layer_kwargs
from .geom import Geom


@dataclass
class GeomPoint(Geom):
    default_aes: dict = field(
        default_factory=lambda: {
            "shape": FromTheme("pointshape"),
            "colour": FromTheme("colour %||% ink"),
            "fill": FromTheme("fill %||% NA"),
            "size": FromTheme("pointsize"),
            "alpha": None,
            "stroke": FromTheme("borderwidth"),
        }
    )
    required_aes: tuple = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("size", "shape", "colour")

    def draw_panel(self, data, ax) -> None:
        """``GeomPoint$draw_panel``: the points as ``pointsGrob`` draws
        them (:func:`.._glyph.draw_points`)."""
        from .._glyph import draw_points

        if len(data) == 0:
            return
        n = len(data)

        def col(name):
            if name in data.columns:
                return data[name].to_list()
            return [self.default_value(name)] * n

        draw_points(
            ax,
            data["x"].to_numpy(),
            data["y"].to_numpy(),
            col("shape"),
            col("colour"),
            col("fill"),
            col("alpha"),
            np.asarray(col("size"), dtype=float),
            np.asarray(
                [np.nan if v is None else v for v in col("stroke")], dtype=float
            ),
        )


def geom_point(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    from ..layer import Layer, validate_subclass

    aes_params, geom_params = split_layer_kwargs(kwargs)

    return Layer(
        geom=GeomPoint(),
        stat=validate_subclass(stat, "Stat"),
        position=validate_subclass(position, "Position"),
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
        inherit_aes=inherit_aes,
        show_legend=show_legend,
        na_rm=na_rm,
    )


_MISSING = object()


def geom_jitter(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position=_MISSING,
    width=_MISSING,
    height=_MISSING,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_jitter``: GeomPoint with ``position_jitter``, whose
    ``width`` and ``height`` may be given here instead of a ``position``
    (not both)."""
    from ..layer import layer
    from ..positions.jitter import position_jitter

    if width is not _MISSING or height is not _MISSING:
        if position is not _MISSING:
            raise ValueError(
                "Both `position` and `width`/`height` were supplied.\n"
                "ℹ Choose a single approach to alter the position."
            )
        position = position_jitter(
            width=None if width is _MISSING else width,
            height=None if height is _MISSING else height,
        )
    elif position is _MISSING:
        position = "jitter"
    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomPoint(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"na_rm": na_rm, **kwargs},
    )

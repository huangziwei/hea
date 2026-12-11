"""Base :class:`Geom` — visual primitive that paints a layer's drawable data.

Geoms see a polars DataFrame whose columns are *canonical aesthetic names*
(``x``, ``y``, ``colour``, ``size``, …) after the build pipeline has run
mappings, stat, position, and coord transform. A geom only needs to know
how to take that frame and render it into a matplotlib ``Axes``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import ClassVar

import polars as pl

from .._util import remove_missing, snakeize


@functools.cache
def mix(amount: float) -> str:
    """``from_theme(col_mix(ink, paper, amount))`` for theme_grey's ``ink``
    (black) and ``paper`` (white): a default colour as ggplot2 writes it."""
    from ..scales._palettes import col_mix

    return col_mix("black", "white", amount)[0]


@dataclass
class Geom:
    """Base geom. Subclasses fill in ``default_aes``, ggplot2's
    ``required_aes`` (``"x|y"`` for either) and ``non_missing_aes``, and
    override :meth:`draw_panel`."""

    default_aes: dict = field(default_factory=dict)
    required_aes: tuple = ()
    key_glyph: str = "point"

    non_missing_aes: ClassVar[tuple[str, ...]] = ()
    # ggplot2's ``rename_size``: a line geom that takes a ``size`` given
    # without a ``linewidth`` as its ``linewidth``, with the deprecation
    rename_size: ClassVar[bool] = False
    # ggplot2's ``check_constant_aes``: warn when every mapped aesthetic is
    # a single value repeated over the layer's rows
    check_constant_aes: ClassVar[bool] = True
    # the geom's parameters (``Geom$parameters(TRUE)``) named like an
    # aesthetic it does not have, kept as parameters by ``layer()``
    extra_params: ClassVar[tuple[str, ...]] = ()

    def aesthetics(self) -> list[str]:
        """``Geom$aesthetics``: the required aesthetics (each side of an
        ``"x|y"``), the defaults, the optional ones and ``group``."""
        out: list[str] = []
        for a in self.required_aes:
            for part in a.split("|"):
                if part not in out:
                    out.append(part)
        for a in self.default_aes:
            if a not in out:
                out.append(a)
        out.extend(getattr(self, "optional_aes", ()))
        out.append("group")
        return out

    def layer_parameters(self) -> tuple[str, ...]:
        """``Geom$parameters(TRUE)``: ggplot2's list for the nearest class
        of the geom's that R has, else ``extra_params``."""
        from .._parameters import PARAMETERS

        for cls in type(self).__mro__:
            if cls.__name__ in PARAMETERS:
                return PARAMETERS[cls.__name__]
        return tuple(self.extra_params)

    def snake_class(self) -> str:
        return snakeize(type(self).__name__)

    def handle_na(self, data: pl.DataFrame, na_rm: bool) -> pl.DataFrame:
        """ggplot2's ``Geom$handle_na`` (geom-.R:307-312), once per layer
        before drawing: ``remove_missing`` on the required and non-missing
        aesthetics; a ``"x|y"`` alternative names no column, so it removes
        nothing."""
        return remove_missing(
            data, na_rm, [*self.required_aes, *self.non_missing_aes], self.snake_class()
        )

    def setup_params(self, data: pl.DataFrame, params: dict) -> dict:
        """``Geom$setup_params`` (``Layer$compute_geom_1``): the layer's
        geom and aesthetic parameters, with the first panel's scales in
        ``params["scales"]``. Default: as they are."""
        return params

    def setup_data(
        self, data: pl.DataFrame, params: dict | None = None
    ) -> pl.DataFrame:
        """``Geom$setup_data`` (``Layer$compute_geom_1``, after the stat and
        before the position): the geom's own columns, such as a bar's
        extents, which the position and the scales then see. Default: the
        data as it is."""
        return data

    def draw_layer(self, data: pl.DataFrame, ax, params: dict) -> None:
        """``Geom$draw_layer``: draw one panel's rows with the layer's
        ``setup_params`` result. Default: :meth:`draw_panel`."""
        self.draw_panel(data, ax)

    def draw_panel(self, data: pl.DataFrame, ax) -> None:
        """Render ``data`` onto ``ax``. Override in subclasses."""
        raise NotImplementedError(f"{type(self).__name__}.draw_panel not implemented")

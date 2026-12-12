"""Base :class:`Geom` — visual primitive that paints a layer's drawable data.

Geoms see a polars DataFrame whose columns are *canonical aesthetic names*
(``x``, ``y``, ``colour``, ``size``, …) after the build pipeline has run
mappings, stat, position, and coord transform. A geom only needs to know
how to take that frame and render it into a matplotlib ``Axes``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import ClassVar

import polars as pl

from .._util import remove_missing, snakeize


def _dot_case(name: str) -> str:
    """ggplot2's class name in dot case (``GeomPoint`` → ``geom.point``)."""
    name = re.sub(r"([A-Za-z])([A-Z])([a-z])", r"\1.\2\3", name)
    name = re.sub(r"([a-z])([A-Z])", r"\1.\2", name)
    return name.lower()


def eval_from_theme(aesthetics: dict, theme=None, geom=None) -> dict:
    """ggplot2's ``eval_from_theme`` (geom-.R): the ``from_theme()``
    values of ``aesthetics`` evaluated on the theme's ``geom`` element
    (``.default_geom_element`` without one), combined with the elements the
    theme sets for ``geom``'s classes in dot case, the class's over its
    parents'; ``aesthetics`` itself when none is themed. A colour left
    ``NA`` is ``None``."""
    from ..aes import FromTheme
    from ..theme import DEFAULT_GEOM_ELEMENT, calc_element, combine_elements

    themed = [a for a, v in aesthetics.items() if isinstance(v, FromTheme)]
    if not themed:
        return aesthetics
    el = calc_element("geom", theme) if theme is not None else None
    if el is None:
        el = DEFAULT_GEOM_ELEMENT
    if geom is not None and theme is not None:
        names = [
            _dot_case(c.__name__)
            for c in type(geom).__mro__
            if c.__name__ not in ("Geom", "object")
        ]
        for name in reversed([c for c in names if c in theme.elements]):
            el = combine_elements(theme.elements[name], el)
    props = el.props()
    out = {}
    for a in themed:
        value = aesthetics[a].evaluate(props)
        out[a] = None if isinstance(value, float) and math.isnan(value) else value
    return out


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

    def default_value(self, name: str, theme=None):
        """The default of aesthetic ``name``: a ``from_theme()`` one
        evaluated on ``theme`` (:func:`eval_from_theme`)."""
        value = self.default_aes.get(name)
        return eval_from_theme({name: value}, theme, self).get(name, value)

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

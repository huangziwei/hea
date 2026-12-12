"""``ScalesList`` — registry of scales by aesthetic.

A single :class:`Scale` may cover multiple aesthetics (e.g. one
``scale_color_*`` covers both ``"colour"`` and ``"fill"`` when the same
mapping drives both). The dict is keyed by aesthetic for fast lookup;
identity is preserved so a shared scale isn't double-counted.
"""

from __future__ import annotations

import copy as _copy

from .scale import Scale


class ScalesList:
    def __init__(self):
        self._by_aes: dict[str, Scale] = {}

    def add(self, scale: Scale) -> None:
        for aes in scale.aesthetics:
            self._by_aes[aes] = scale

    def get(self, aesthetic: str) -> Scale | None:
        return self._by_aes.get(aesthetic)

    def has(self, aesthetic: str) -> bool:
        return aesthetic in self._by_aes

    def set_palettes(self, theme) -> None:
        """``ScalesList$set_palettes``: a scale without a palette takes the
        theme's ``palette.<aesthetic>.discrete`` or ``.continuous`` (by
        ``is_discrete()``; the first of its aesthetics' that is set), else
        its fallback palette, as ``as_discrete_pal`` or
        ``as_continuous_pal``. A position scale always has its palette."""
        import warnings

        from ..theme import calc_element
        from ._palettes import as_continuous_pal, as_discrete_pal

        seen: set[int] = set()
        for scale in self._by_aes.values():
            if id(scale) in seen:
                continue
            seen.add(id(scale))
            if getattr(scale, "palette", True) is not None:
                continue
            kind = "discrete" if scale.is_discrete() else "continuous"
            elem = None
            for a in scale.aesthetics:
                elem = calc_element(f"palette.{a}.{kind}", theme)
                if elem is not None:
                    break
            if elem is None:
                elem = scale.fallback_palette
            if kind == "discrete":
                palette = as_discrete_pal(elem)
            else:
                palette = as_continuous_pal(elem)
            if not callable(palette):
                warnings.warn(
                    f"Failed to find palette for {scale.aesthetics[0]} scale.",
                    UserWarning,
                    stacklevel=2,
                )
            scale.palette = palette

    def get_or_default(self, aesthetic: str, data=None) -> Scale | None:
        """Return the registered scale for ``aesthetic``, auto-creating a
        positional scale for ``"x"`` / ``"y"`` if missing.

        Dtype-driven choice mirrors ggplot2's ``scale_*_discrete`` /
        ``scale_*_date`` / ``scale_*_datetime`` auto-defaults:

        * ``Utf8`` / ``Categorical`` / ``Enum`` / ``Boolean`` →
          :class:`ScaleOrdinal`
        * ``Date`` → :class:`ScaleDate`
        * ``Datetime`` → :class:`ScaleDatetime`
        * ``Time`` → :class:`ScaleTime`
        * everything else (numeric, etc.) → :class:`ScaleContinuous`
        """
        sc = self._by_aes.get(aesthetic)
        if sc is not None:
            return sc
        if aesthetic in ("x", "y"):
            import polars as pl

            # ``scale_x_continuous()``'s position, ``scale_y_continuous()``'s
            _side = "bottom" if aesthetic == "x" else "left"
            dtype = (
                data.dtype
                if (data is not None and isinstance(data, pl.Series))
                else None
            )
            if dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean):
                from .ordinal import ScaleOrdinal

                sc = ScaleOrdinal(aesthetics=(aesthetic,), position=_side)
            elif dtype == pl.Date:
                from .temporal import ScaleDate

                sc = ScaleDate(aesthetics=(aesthetic,), position=_side)
            elif isinstance(dtype, pl.Datetime):
                from .temporal import ScaleDatetime

                sc = ScaleDatetime(aesthetics=(aesthetic,), position=_side)
            elif isinstance(dtype, pl.Time) or dtype == pl.Time:
                from .temporal import ScaleTime

                sc = ScaleTime(aesthetics=(aesthetic,), position=_side)
            else:
                from .continuous import ScaleContinuous

                sc = ScaleContinuous(aesthetics=(aesthetic,), position=_side)
            self._by_aes[aesthetic] = sc
            return sc
        return None

    def get_or_default_for_data(
        self, aesthetic: str, data, ordered: bool = False
    ) -> Scale | None:
        """ggplot2's ``find_scale`` for a non-position aesthetic: the
        ``scale_<aes>_<type>`` of ``scale_type(x)``, continuous for numbers,
        ``ordinal`` then ``discrete`` for an ``ordered`` factor and
        ``discrete`` for any other factor, string or logical."""
        sc = self._by_aes.get(aesthetic)
        if sc is not None:
            return sc
        if aesthetic in ("x", "y"):
            return self.get_or_default(aesthetic, data=data)

        import polars as pl

        if not isinstance(data, pl.Series):
            return None
        dtype = data.dtype
        if dtype == pl.Date or isinstance(dtype, pl.Datetime):
            sc = _default_temporal_scale(
                aesthetic, "date" if dtype == pl.Date else "datetime"
            )
            if sc is not None:
                self._by_aes[aesthetic] = sc
            return sc
        is_discrete = dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Boolean)
        is_numeric = dtype.is_numeric()
        if not (is_discrete or is_numeric):
            return None
        ordered = ordered and is_discrete
        sc = _default_scale(aesthetic, is_numeric, ordered)
        if sc is not None:
            self._by_aes[aesthetic] = sc
        return sc

    def copy(self) -> ScalesList:
        """Independent copy — each ``draw()`` builds fresh scales so repeated
        builds don't accumulate state."""
        new = ScalesList()
        seen: dict[int, Scale] = {}
        for aes, sc in self._by_aes.items():
            if id(sc) in seen:
                new._by_aes[aes] = seen[id(sc)]
            else:
                clone = _copy.copy(sc)
                seen[id(sc)] = clone
                new._by_aes[aes] = clone
        return new

    def items(self):
        return self._by_aes.items()


def _default_temporal_scale(aesthetic: str, kind: str):
    """``find_scale``'s candidates for dates (``scale_type`` ``"date"``,
    then ``"continuous"``) or date-times (``"datetime"``, then
    ``"continuous"``): ``scale_<aes>_date``/``_datetime`` where ggplot2 has
    one, else ``scale_<aes>_continuous``."""
    from . import temporal

    made = getattr(temporal, f"scale_{aesthetic}_{kind}", None)
    if made is not None:
        return made()
    return _default_scale(aesthetic, True, False)


def _default_scale(aesthetic: str, is_numeric: bool, ordered: bool):
    """``find_scale``'s candidates ``scale_<aes>_continuous``, or
    ``scale_<aes>_ordinal`` (when it exists) then ``scale_<aes>_discrete``."""
    from .._util import with_call
    from . import non_color as nc

    if aesthetic in ("colour", "fill"):
        from .color_continuous import scale_colour_continuous, scale_fill_continuous
        from .discrete import (
            scale_colour_discrete,
            scale_colour_ordinal,
            scale_fill_discrete,
            scale_fill_ordinal,
        )

        if is_numeric:
            if aesthetic == "colour":
                return scale_colour_continuous()
            return scale_fill_continuous()
        if ordered:
            if aesthetic == "colour":
                return scale_colour_ordinal()
            return scale_fill_ordinal()
        if aesthetic == "colour":
            return scale_colour_discrete()
        return scale_fill_discrete()
    if aesthetic == "size":
        if is_numeric:
            return nc.scale_size_continuous()
        return nc.scale_size_ordinal() if ordered else nc.scale_size_discrete()
    if aesthetic == "linewidth":
        if is_numeric:
            return nc.scale_linewidth_continuous()
        if ordered:
            return nc.scale_linewidth_ordinal()
        return nc.scale_linewidth_discrete()
    if aesthetic == "alpha":
        if is_numeric:
            return nc.scale_alpha_continuous()
        return nc.scale_alpha_ordinal() if ordered else nc.scale_alpha_discrete()
    if aesthetic in ("shape", "linetype") and is_numeric:
        # scales_add_defaults calls the found constructor as `scale_f()`
        scale_f = (
            nc.scale_shape_continuous
            if aesthetic == "shape"
            else nc.scale_linetype_continuous
        )
        try:
            return scale_f()
        except ValueError as e:
            raise with_call(e, "scale_f") from None
    if aesthetic == "shape":
        return nc.scale_shape_ordinal() if ordered else nc.scale_shape()
    if aesthetic == "linetype":
        return nc.scale_linetype()
    return None

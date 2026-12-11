"""Base :class:`Coord` — coordinate system. Cartesian is the no-op default."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass
class Coord:
    is_linear: bool = True
    # the plot's own coord, which a coord added replaces without
    # ``update_ggplot``'s message
    default: bool = False

    def transform(self, data: pl.DataFrame) -> pl.DataFrame:
        return data

    def is_free(self) -> bool:
        """``Coord$is_free``: whether free scales may size the panels."""
        return False

    def aspect(self, ranges: dict) -> float | None:
        """``Coord$aspect``: the panels' height over their width given the
        first panel's ``ranges`` (``{"x": (lo, hi), "y": (lo, hi)}``), None
        when the coord fixes none."""
        return None

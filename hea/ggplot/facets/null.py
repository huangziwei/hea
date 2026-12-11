"""``FacetNull`` — single-panel default. No real splitting."""

from __future__ import annotations

from dataclasses import dataclass

from .facet import Facet


@dataclass
class FacetNull(Facet):
    shrink: bool = True


def facet_null(shrink: bool = True):
    """ggplot2's ``facet_null``: one panel. ``shrink``: whether the position
    scales fit what the stats return (``True``) or keep the range of the
    data before them too."""
    return FacetNull(shrink=shrink)

"""``coord_cartesian()``, ``coord_fixed()``, ``coord_quickmap()`` —
Cartesian coordinate systems.

* :func:`coord_cartesian` is the default identity coord. Optional ``xlim``/
  ``ylim`` *zoom* the view, where ``scale_*(limits=)`` and ``xlim()``/
  ``ylim()`` censor the data outside them.
* :func:`coord_fixed` enforces a fixed aspect ratio. ``ratio=1`` matches one
  unit of x to one unit of y.
* :func:`coord_quickmap` approximates a Mercator-style map projection by
  setting the aspect ratio to ``1 / cos(mean_lat · π/180)`` — good enough
  for small/regional maps where the curvature of the earth doesn't matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..._rmath1 import r_asin, r_cos, r_sin
from .coord import Coord


@dataclass
class CoordCartesian(Coord):
    xlim: tuple | None = None
    ylim: tuple | None = None
    expand: bool = True
    # the panel's viewport ``clip``: "on" clips the panel's background,
    # layers and border to it; "off" and "inherit" do not
    clip: str = "on"
    # the directions drawn reversed: "none", "x", "y" or "xy"
    reverse: str = "none"
    # the panels' aspect, y units over x units; None leaves it free
    ratio: float | None = None

    def is_free(self) -> bool:
        """``CoordCartesian$is_free``: free unless ``ratio`` fixes the
        aspect."""
        return self.ratio is None

    def aspect(self, ranges: dict) -> float | None:
        """``CoordCartesian$aspect``: ``diff(y.range) / diff(x.range) *
        ratio``, None without a ratio."""
        if self.ratio is None:
            return None
        (x0, x1), (y0, y1) = ranges["x"], ranges["y"]
        return (y1 - y0) / (x1 - x0) * self.ratio

    def apply_to_axes(self, ax) -> None:
        """Hook run after the scales: ``xlim`` / ``ylim`` zoom through the
        scales themselves (expanded by the scale's ``expand`` when
        ``expand``, as ggplot2's ``view_scales_from_scale`` does); a
        reversed direction runs from its range's upper end, as
        ``CoordCartesian$transform`` rescales by the view scale's
        ``reverse``."""
        reverse = self.reverse if isinstance(self.reverse, str) else "none"
        if reverse in ("x", "xy"):
            ax.set_xlim(sorted(ax.get_xlim(), reverse=True))
        if reverse in ("y", "xy"):
            ax.set_ylim(sorted(ax.get_ylim(), reverse=True))


@dataclass
class CoordFixed(CoordCartesian):
    """``CoordFixed``: never free, its aspect ``ratio`` (1 by default);
    :func:`coord_fixed` makes a :class:`CoordCartesian` with a ratio, as
    ggplot2's does."""

    ratio: float | None = 1.0

    def is_free(self) -> bool:
        return False

    def aspect(self, ranges: dict) -> float | None:
        (x0, x1), (y0, y1) = ranges["x"], ranges["y"]
        return (y1 - y0) / (x1 - x0) * self.ratio


def dist_central_angle(lon, lat) -> list[float]:
    """coord-munch.R's ``dist_central_angle``: the central angles (radians)
    between consecutive points of longitudes ``lon`` and latitudes ``lat``
    in degrees, by the haversine."""
    lat = [v * math.pi / 180 for v in lat]
    lon = [v * math.pi / 180 for v in lon]

    def hav(x):
        return r_sin(x / 2) ** 2

    return [
        2
        * r_asin(
            math.sqrt(
                hav(lat[i + 1] - lat[i])
                + r_cos(lat[i]) * r_cos(lat[i + 1]) * hav(lon[i + 1] - lon[i])
            )
        )
        for i in range(len(lat) - 1)
    ]


@dataclass
class CoordQuickmap(CoordCartesian):
    """``coord_quickmap()`` — quick approximation of a Mercator projection:
    the panels' aspect makes a degree of longitude and one of latitude at
    the centre of the ranges the same length (``CoordQuickmap$aspect``).
    Good for small/regional maps; for global or high-latitude maps you
    want a real projection (``coord_map`` in ggplot2 — not yet ported)."""

    def aspect(self, ranges: dict) -> float | None:
        """``diff(y.range) / diff(x.range)`` times the central angle of a
        degree of latitude over that of a degree of longitude, both about
        the ranges' centre."""
        (x0, x1), (y0, y1) = ranges["x"], ranges["y"]
        x_center = (x0 + x1) / 2
        y_center = (y0 + y1) / 2
        (x_dist,) = dist_central_angle(
            [x_center - 0.5, x_center + 0.5], [y_center, y_center]
        )
        (y_dist,) = dist_central_angle(
            [x_center, x_center], [y_center - 0.5, y_center + 0.5]
        )
        return (y1 - y0) / (x1 - x0) * (y_dist / x_dist)


def check_coord_limits(limits, arg: str) -> None:
    """coord-.R's ``check_coord_limits``: None, or a vector of length 2."""
    from .._util import check_length

    if limits is None:
        return
    check_length(limits, 2, arg)


def coord_cartesian(
    *,
    xlim=None,
    ylim=None,
    expand=True,
    default=False,
    clip="on",
    reverse="none",
    ratio=None,
):
    """Cartesian coords with optional zoom limits; ``clip`` whether the
    panel clips what is drawn in it ("on", "off" or "inherit"), ``reverse``
    the directions drawn reversed ("none", "x", "y" or "xy"), ``ratio`` a
    fixed aspect (y units over x units), ``default`` whether a coord added
    to the plot replaces it without a message."""
    from .._util import check_number_decimal

    check_coord_limits(xlim, "xlim")
    check_coord_limits(ylim, "ylim")
    check_number_decimal(ratio, "ratio", allow_infinite=False, allow_null=True)
    return CoordCartesian(
        xlim=xlim,
        ylim=ylim,
        expand=expand,
        default=default,
        clip=clip,
        reverse=reverse,
        ratio=None if ratio is None else float(ratio),
    )


def coord_fixed(ratio=1, **kwargs):
    """Cartesian coords with a fixed aspect ratio (``ratio = y unit / x
    unit``): ``coord_cartesian(ratio = ratio, ...)``."""
    return coord_cartesian(ratio=ratio, **kwargs)


# coord-fixed.R: `coord_equal <- coord_fixed`
coord_equal = coord_fixed


def coord_quickmap(*, xlim=None, ylim=None, expand=True, clip="on"):
    """Quick Mercator-ish map projection: panels as tall as a degree of
    latitude is long relative to one of longitude at the centre of the
    ranges (:class:`CoordQuickmap`). For small regional maps
    (``map_data("nz")``, US states, etc.) it gets shapes roughly right
    without the cost of a real projection.
    """
    check_coord_limits(xlim, "xlim")
    check_coord_limits(ylim, "ylim")
    return CoordQuickmap(xlim=xlim, ylim=ylim, expand=expand, clip=clip)

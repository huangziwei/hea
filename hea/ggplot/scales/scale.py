"""Base :class:`Scale` — abstract enough for both continuous and discrete scales.

A scale is the contract between *data values* and *axis appearance*. For
positional scales (x, y) on a Cartesian coord, the contract is mostly about
ticks: matplotlib autoscales the limits from artist extents, and the scale
contributes break positions + tick labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._rformat import r_format_num
from .._util import _WAIVER


@dataclass
class Scale:
    aesthetics: tuple[str, ...] = ()
    name: Any = _WAIVER
    breaks: Any = _WAIVER
    labels: Any = _WAIVER
    limits: tuple | None = None
    expand: tuple = (0.05, 0.0)
    # R's ``guide``: None is ``waiver()``, the default guide for the scale
    guide: Any = None

    def is_discrete(self) -> bool:
        return False

    def train(self, data) -> None:
        """Update internal state from a column of values. Default: no-op.

        Subclasses override to track ranges (continuous), levels (discrete),
        or whatever else they need at map-time."""

    def map(self, data):
        """Translate raw data values into drawable values. Default: identity.

        Override in non-positional scales (colour, fill, shape, size) where
        the value the geom draws differs from the value in the data."""
        return data

    def setup_axis(self, ax, axis: str) -> None:
        """Pre-render hook: applied to ``ax`` *before* any geom draws.

        Used by discrete scales to register their level order with
        matplotlib's category unit so geoms place data at the right
        positions. Continuous scales don't need this — matplotlib
        positions numeric data without registration. Default: no-op.
        """

    def apply_to_axis(self, ax, axis: str, view_limits=None, expand=True) -> None:
        """Push limits/breaks/labels onto ``ax``. Default: no-op.

        ``view_limits`` — when the coord has been zoomed (e.g.
        ``coord_cartesian(ylim=(0, 50))``), the renderer passes the
        coord's view extent so the scale can compute breaks for the
        visible window rather than the trained data range. Without
        this, ticks would be picked from the full data range and only
        the few that fall inside the zoom would be visible.

        Only positional scales (``ScaleContinuous`` for now) override this."""


def format_breaks(breaks) -> list:
    """scales' ``format_format()``, a continuous scale's default labels:
    R's ``format(x, trim = TRUE, justify = "left")`` of the breaks, one
    ``formatReal`` over the whole vector (7 significant digits, the same
    decimals or the same mantissa digits for every element, fixed notation
    unless scientific is narrower), with ``None`` (R's NA) for a missing
    break."""
    xs = np.array([np.nan if b is None else float(b) for b in breaks], dtype=float)
    labels = r_format_num(xs, trim=True)
    return [None if math.isnan(v) else lab for v, lab in zip(xs.tolist(), labels)]

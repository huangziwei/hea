"""viridisLite's ``viridis`` (viridisLite 0.4.3, R/viridis.R): ``n``
colours from one of the eight maps of :data:`hea._viridis_map.VIRIDIS_MAP`,
ramped through CIE Lab by fmm splines (grDevices ``colorRamp(space =
"Lab", interpolate = "spline")``) and written by grDevices ``rgb`` as
``#RRGGBBAA``."""

from __future__ import annotations

import functools
import warnings

import numpy as np

# switch(EXPR = option, ...)'s alternatives in order; the last is the default
_OPTIONS = (
    ("A", "A"),
    ("magma", "A"),
    ("B", "B"),
    ("inferno", "B"),
    ("C", "C"),
    ("plasma", "C"),
    ("D", "D"),
    ("viridis", "D"),
    ("E", "E"),
    ("cividis", "E"),
    ("F", "F"),
    ("rocket", "F"),
    ("G", "G"),
    ("mako", "G"),
    ("H", "H"),
    ("turbo", "H"),
)


def _option(option) -> str:
    """``switch(EXPR = option, A = "A", magma = "A", ...)``: a name or its
    letter; a number picks the alternative at that position."""
    if isinstance(option, str):
        for name, letter in _OPTIONS:
            if option == name:
                return letter
    elif isinstance(option, (int, float, np.integer, np.floating)):
        k = int(option)
        if 1 <= k <= len(_OPTIONS):
            return _OPTIONS[k - 1][1]
        if k != len(_OPTIONS) + 1:
            # switch() gives NULL: an empty map, which splinefun rejects
            raise ValueError("zero non-NA points")
    warnings.warn(
        f"Option '{option}' does not exist. Defaulting to 'viridis'.",
        UserWarning,
        stacklevel=3,
    )
    return "D"


@functools.cache
def _ramp(letter: str):
    """``colorRamp(rgb(map$R, map$G, map$B), space = "Lab", interpolate =
    "spline")`` of one map."""
    from ._colorramp import color_ramp
    from ._rcolor import rgb
    from ._viridis_map import VIRIDIS_MAP

    m = np.array(VIRIDIS_MAP[letter])
    return color_ramp(rgb(m[:, 0], m[:, 1], m[:, 2]), space="Lab", interpolate="spline")


def viridis(n, alpha=1.0, begin=0.0, end=1.0, direction=1, option="D") -> list[str]:
    """viridisLite ``viridis(n, alpha, begin, end, direction, option)``:
    ``n`` colours evenly spaced from ``begin`` to ``end`` of the map
    ``option`` (``"A"``/``"magma"`` to ``"H"``/``"turbo"``, an unknown
    one ``"viridis"`` with a warning), reversed with ``direction = -1``,
    with ``alpha`` (recycled, as ``rgb`` does)."""
    from ._rcolor import rgb

    if begin < 0 or begin > 1 or end < 0 or end > 1:
        raise ValueError("begin and end must be in [0,1]")
    if abs(direction) != 1:
        raise ValueError("direction must be 1 or -1")
    if n == 0:
        return []
    if direction == -1:
        begin, end = end, begin
    from .R.vector import _seq_default_length_out

    letter = _option(option)
    cols = (
        _ramp(letter)(
            _seq_default_length_out(float(begin), float(end), int(np.ceil(n)))
        )
        / 255
    )
    return rgb(cols[:, 0], cols[:, 1], cols[:, 2], alpha=alpha)

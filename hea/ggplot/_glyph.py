"""R's plotting symbols as matplotlib markers.

``GESymbol`` (R's engine.c) draws ``pch`` 0–25 from a symbol size, which
for ggplot2's points is the font size grid's ``pointsGrob`` gets from
``gg_par``: ``size * .pt + stroke * .stroke / 2``; ``pch`` 32–127 (and a
one-character shape) is that character, ``"."`` a small square.
:func:`pch_glyph` gives a symbol's outline at a symbol size of 1 and how it
is painted; :func:`marker_size` the matplotlib marker size that draws the
outline at a font size; :func:`shape_pch` ggplot2's
``translate_shape_string``.
"""

from __future__ import annotations

import math
import warnings
from functools import cache

import numpy as np
from matplotlib.path import Path

from ._util import PT, STROKE, lwd_points

SMALL = 0.25
RADIUS = 0.375
SQRC = 0.88622692545275801364  # sqrt(pi / 4)
DMDC = 1.25331413731550025119  # sqrt(pi / 4) * sqrt(2)
TRC0 = 1.55512030155621416073  # sqrt(4 * pi/(3 * sqrt(3)))
TRC1 = 1.34677368708859836060  # TRC0 * sqrt(3) / 2
TRC2 = 0.77756015077810708036  # TRC0 / 2
M_SQRT2 = math.sqrt(2.0)

# ggplot2's translate_shape_string table (geom-point.R)
PCH_TABLE: dict[str, int] = {
    "square open": 0,
    "circle open": 1,
    "triangle open": 2,
    "plus": 3,
    "cross": 4,
    "diamond open": 5,
    "triangle down open": 6,
    "square cross": 7,
    "asterisk": 8,
    "diamond plus": 9,
    "circle plus": 10,
    "star": 11,
    "square plus": 12,
    "circle cross": 13,
    "square triangle": 14,
    "triangle square": 14,
    "square": 15,
    "circle small": 16,
    "triangle": 17,
    "diamond": 18,
    "circle": 19,
    "bullet": 20,
    "circle filled": 21,
    "square filled": 22,
    "diamond filled": 23,
    "triangle filled": 24,
    "triangle down filled": 25,
}


def _charmatch(x: str, table: list[str]) -> int | None:
    """``charmatch``: the index of an exact match, else of the one entry
    ``x`` begins, ``-1`` when several do (ambiguous), ``None`` when none."""
    if x in table:
        return table.index(x)
    hits = [i for i, t in enumerate(table) if t.startswith(x)]
    if not hits:
        return None
    return hits[0] if len(hits) == 1 else -1


def shape_pch(shapes: list) -> list:
    """ggplot2's ``translate_shape_string``: shape names (unique prefixes
    allowed) to their ``pch``; numbers, missing values and one-character
    strings as they are. Raises R's errors for unknown or ambiguous
    names."""
    strings = [s for s in shapes if isinstance(s, str)]
    if not strings or len(strings[0]) <= 1:
        return list(shapes)
    names = list(PCH_TABLE)
    out, bad, ambiguous = [], [], []
    for s in shapes:
        if not isinstance(s, str):
            out.append(s)
            continue
        i = _charmatch(s, names)
        if i is None:
            bad.append(s)
        elif i < 0:
            ambiguous.append(s)
        else:
            out.append(PCH_TABLE[names[i]])
    if bad:
        bad = list(dict.fromkeys(bad))
        vals = ", ".join(f'"{b}"' for b in bad)
        plural = "s" if len(bad) > 1 else ""
        raise ValueError(f"Shape aesthetic contains invalid value{plural}: {vals}.")
    if ambiguous:
        vals = ", ".join(f'"{b}"' for b in dict.fromkeys(ambiguous))
        raise ValueError(f"Shape names must be given unambiguously.\nℹ Fix {vals}.")
    return out


def _rect(xc, yc):
    """``GERect`` centred at 0."""
    return Path([(-xc, -yc), (xc, -yc), (xc, yc), (-xc, yc), (-xc, -yc)], closed=True)


def _poly(pts):
    """``GEPolygon``."""
    return Path([*pts, pts[0]], closed=True)


def _line(x0, y0, x1, y1):
    """``GELine``."""
    return Path([(x0, y0), (x1, y1)])


def _triangle(up: bool, xc: float):
    """GESymbol's triangle from ``xc = RADIUS * size``: the apex ``TRC0 *
    xc`` from the centre, the base ``TRC2 * xc`` the other side and
    ``TRC1 * xc`` either way."""
    r, yc, xc = TRC0 * xc, TRC2 * xc, TRC1 * xc
    if up:
        return _poly([(0, r), (xc, -yc), (-xc, -yc)])
    return _poly([(0, -r), (xc, yc), (-xc, yc)])


def _both(*paths):
    return Path.make_compound_path(*paths)


@cache
def pch_glyph(pch: int) -> tuple[Path, str]:
    """``GESymbol``'s outline of ``pch`` 0–25 at a symbol size of 1 (y up)
    and its paint: ``"open"`` (stroked in colour, unfilled), ``"solid"``
    (filled in colour, no border), ``"both"`` (filled and stroked in
    colour) or ``"fill"`` (filled with the fill, stroked in colour)."""
    R = RADIUS
    s2 = M_SQRT2 * RADIUS
    plus = (_line(-s2, 0, s2, 0), _line(0, -s2, 0, s2))
    times = (_line(-R, -R, R, R), _line(-R, R, R, -R))
    diamond = _poly([(-s2, 0), (0, s2), (s2, 0), (0, -s2)])
    glyphs = {
        0: (_rect(R, R), "open"),
        1: (Path.circle((0, 0), R), "open"),
        2: (_triangle(True, R), "open"),
        3: (_both(*plus), "open"),
        4: (_both(*times), "open"),
        5: (diamond, "open"),
        6: (_triangle(False, R), "open"),
        7: (_both(_rect(R, R), *times), "open"),
        8: (_both(*times, *plus), "open"),
        9: (_both(*plus, diamond), "open"),
        10: (
            _both(Path.circle((0, 0), R), _line(-R, 0, R, 0), _line(0, -R, 0, R)),
            "open",
        ),
        12: (_both(_line(-R, 0, R, 0), _line(0, -R, 0, R), _rect(R, R)), "open"),
        13: (_both(Path.circle((0, 0), R), *times), "open"),
        14: (_both(_poly([(0, R), (R, -R), (-R, -R)]), _rect(R, R)), "open"),
        15: (_rect(R, R), "solid"),
        16: (Path.circle((0, 0), R), "solid"),
        17: (_triangle(True, R), "solid"),
        18: (_poly([(-R, 0), (0, R), (R, 0), (0, -R)]), "solid"),
        19: (Path.circle((0, 0), R), "both"),
        20: (Path.circle((0, 0), SMALL), "both"),
        21: (Path.circle((0, 0), R), "fill"),
        22: (_rect(R * SQRC, R * SQRC), "fill"),
        23: (
            _poly([(0, -R * DMDC), (R * DMDC, 0), (0, R * DMDC), (-R * DMDC, 0)]),
            "fill",
        ),
        24: (_triangle(True, R), "fill"),
        25: (_triangle(False, R), "fill"),
    }
    if pch == 11:
        r, yc, xc = TRC0 * R, TRC2 * R, TRC1 * R
        yc = 0.5 * (yc + r)
        return (
            _both(
                _poly([(0, -r), (xc, yc), (-xc, yc)]),
                _poly([(0, r), (xc, -yc), (-xc, -yc)]),
            ),
            "open",
        )
    return glyphs[pch]


def marker_size(path: Path, fontsize) -> np.ndarray:
    """The matplotlib marker size (points) that draws ``path`` (an outline
    at symbol size 1) at the symbol size ``fontsize`` (points): matplotlib
    scales a custom marker so its largest coordinate is half the marker
    size."""
    return 2.0 * float(np.max(np.abs(path.vertices))) * np.asarray(fontsize, float)


def point_fontsize(size, stroke) -> np.ndarray:
    """``gg_par(pointsize = size, stroke = stroke)``'s font size: ``size *
    .pt + stroke * .stroke / 2``, a missing stroke as 0."""
    stroke = np.nan_to_num(np.asarray(stroke, float), nan=0.0)
    return np.asarray(size, float) * PT + stroke * STROKE / 2


def point_linewidth(stroke) -> np.ndarray:
    """The matplotlib width of ``gg_par(stroke = stroke)``'s ``lwd =
    stroke * .stroke / 2``."""
    stroke = np.nan_to_num(np.asarray(stroke, float), nan=0.0)
    return lwd_points(stroke * STROKE / 2)


def pch_kind(pch) -> str:
    """How ``GESymbol`` draws ``pch``: ``"symbol"`` (0–25), ``"dot"``
    (``"."`` or 46), ``"char"`` (another character: a negative code point,
    or 32 to ``maxchar``, 127 in R's UTF-8 locale), ``"none"`` (missing,
    with R's warning for 26–31 and above ``maxchar``)."""
    if pch is None or (isinstance(pch, float) and math.isnan(pch)):
        return "none"
    if isinstance(pch, str):
        return "dot" if pch == "." else ("char" if len(pch) == 1 else "none")
    p = int(pch)
    if 0 <= p <= 25:
        return "symbol"
    if p == 46:
        return "dot"
    if p < 0 or 32 <= p <= 127:
        return "char"
    warnings.warn(
        f"unimplemented pch value '{p}'"
        if p <= 31
        else f"pch value '{p}' is invalid in this locale",
        UserWarning,
        stacklevel=3,
    )
    return "none"


def pch_char(pch) -> str:
    """The character a ``"char"`` ``pch`` draws: a string itself, a code
    point for a negative number, else the byte."""
    if isinstance(pch, str):
        return pch
    p = int(pch)
    return chr(-p) if p < 0 else chr(p)


def _rgba(colours, alphas) -> np.ndarray:
    """``alpha(colour, alpha)`` as RGBA rows: a missing colour transparent,
    a missing ``alpha`` keeping the colour's own."""
    from matplotlib.colors import to_rgba

    from ._util import r_color

    out = np.zeros((len(colours), 4))
    cache: dict = {}
    for i, (c, a) in enumerate(zip(colours, alphas)):
        if c is None or (isinstance(c, float) and math.isnan(c)):
            continue
        key = (c, a)
        if key not in cache:
            keep = a is None or (isinstance(a, float) and math.isnan(a))
            cache[key] = to_rgba(r_color(c)) if keep else to_rgba(r_color(c), a)
        out[i] = cache[key]
    return out


def draw_points(ax, x, y, shape, colour, fill, alpha, size, stroke, zorder=None):
    """ggplot2's ``pointsGrob`` of GeomPoint's ``draw_panel``: every point
    drawn, in order, as ``GESymbol`` draws its ``pch`` at the font size
    ``size * .pt + stroke * .stroke / 2``, the border ``lwd = stroke *
    .stroke / 2`` in ``alpha(colour, alpha)`` and the fill in
    ``alpha(fill, alpha)``; character shapes as text at that size."""
    from matplotlib.collections import PathCollection
    from matplotlib.transforms import Affine2D, IdentityTransform

    n = len(x)
    if n == 0:
        return None
    # matplotlib's unit conversion, as ``scatter`` applies it (dates)
    ax.xaxis.update_units(x)
    ax.yaxis.update_units(y)
    x = np.asarray(ax.xaxis.convert_units(x), dtype=float)
    y = np.asarray(ax.yaxis.convert_units(y), dtype=float)
    pchs = shape_pch(list(shape))
    fontsize = point_fontsize(size, stroke) * np.ones(n)
    lw = point_linewidth(stroke) * np.ones(n)
    col = _rgba(list(colour), list(alpha))
    fil = _rgba(list(fill), list(alpha))
    none = np.zeros(4)

    paths, sizes, face, edge, widths, keep = [], [], [], [], [], []
    chars = []
    unit: dict = {}
    for i in range(n):
        kind = pch_kind(pchs[i])
        if kind == "char":
            chars.append(i)
            continue
        if kind == "none":
            continue
        if kind == "dot":
            # a 0.01-inch square, at least one device unit
            paint, ms = "solid", 1.0
            paths.append(_rect(0.5, 0.5))
        else:
            p = int(pchs[i])
            path, paint = pch_glyph(p)
            if p not in unit:
                rescale = float(np.max(np.abs(path.vertices)))
                unit[p] = path.transformed(Affine2D().scale(0.5 / rescale))
            paths.append(unit[p])
            ms = float(marker_size(path, fontsize[i]))
        sizes.append(ms * ms)
        if paint == "open":
            face.append(none)
            edge.append(col[i])
            widths.append(lw[i])
        elif paint == "solid":
            face.append(col[i])
            edge.append(none)
            widths.append(0.0)
        elif paint == "both":
            face.append(col[i])
            edge.append(col[i])
            widths.append(lw[i])
        else:
            face.append(fil[i])
            edge.append(col[i])
            widths.append(lw[i])
        keep.append(i)

    coll = None
    if keep:
        offsets = np.column_stack([x[keep], y[keep]])
        coll = PathCollection(
            paths,
            sizes=np.asarray(sizes),
            offsets=offsets,
            offset_transform=ax.transData,
            facecolors=np.asarray(face),
            edgecolors=np.asarray(edge),
            linewidths=np.asarray(widths),
        )
        # the glyphs in points about each offset, as ``scatter`` sets them
        coll.set_transform(IdentityTransform())
        if zorder is not None:
            coll.set_zorder(zorder)
        ax.add_collection(coll, autolim=True)
        ax.update_datalim(offsets)
        ax.autoscale_view()
    for i in chars:
        ax.text(
            x[i],
            y[i],
            pch_char(pchs[i]),
            fontsize=float(fontsize[i]),
            color=tuple(col[i]),
            ha="center",
            va="center",
        )
    return coll


def point_style(shape, colour, fill, alpha, size, stroke) -> dict:
    """``draw_key_point``'s point as ``Line2D`` marker keywords: ``shape``
    19, ``size`` 1.5 and ``stroke`` 0.5 when not given (``None``), a
    missing colour or fill (``None`` or NaN) transparent."""
    pch = shape_pch([19 if shape is None else shape])[0]
    kind = pch_kind(pch)
    stroke = 0.5 if stroke is None else stroke
    size = 1.5 if size is None else size
    fs = float(point_fontsize(size, stroke))
    lw = float(point_linewidth(stroke))
    col = tuple(_rgba([colour], [alpha])[0])
    fil = tuple(_rgba([fill], [alpha])[0])
    none = (0.0, 0.0, 0.0, 0.0)
    if kind == "none":
        return {"marker": ""}
    if kind == "char":
        return {
            "marker": f"${pch_char(pch)}$",
            "markersize": fs,
            "color": col,
            "markerfacecolor": col,
            "markeredgecolor": col,
            "markeredgewidth": 0.0,
        }
    if kind == "dot":
        path, paint, ms = _rect(0.5, 0.5), "solid", 1.0
    else:
        path, paint = pch_glyph(int(pch))
        ms = float(marker_size(path, fs))
    face, edge, width = {
        "open": (none, col, lw),
        "solid": (col, none, 0.0),
        "both": (col, col, lw),
        "fill": (fil, col, lw),
    }[paint]
    return {
        "marker": path,
        "markersize": ms,
        "color": col,
        "markerfacecolor": face,
        "markeredgecolor": edge,
        "markeredgewidth": width,
    }

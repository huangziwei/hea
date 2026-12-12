"""grid's ``textGrob`` as a matplotlib artist.

The layout is R's: grid.c ``gridText`` draws the labels in order, skipping
one whose bounding rectangle (util.c ``textRect``) crosses an earlier drawn
one's when checking overlap (util.c ``intersect``); engine.c ``GEText``
places each line of a label on its own, its baseline ``(1 - vjust)(n - 1) -
i`` line spacings of ``lineheight * 1.2 * fontsize`` from the anchor, moved
left by ``hjust`` of its width and down by ``vjust`` of the ascent of "M"
(``GEStrHeight``), then rotated about the anchor. Text is measured with the
renderer when drawn, so the justification of ggplot2's ``compute_just``,
which needs the panel's coordinates, is resolved then too.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.artist import Artist
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from ..._rmath1 import r_cos, r_sin

# grid's fontface codes and names as matplotlib's (weight, style)
_FACES = {
    1: ("normal", "normal"),
    2: ("bold", "normal"),
    3: ("normal", "italic"),
    4: ("bold", "italic"),
    "plain": ("normal", "normal"),
    "bold": ("bold", "normal"),
    "italic": ("normal", "italic"),
    "oblique": ("normal", "oblique"),
    "bold.italic": ("bold", "italic"),
}

# R's device-independent family names as matplotlib's generic families
_FAMILIES = {"sans": "sans-serif", "serif": "serif", "mono": "monospace"}

# ``compute_just``'s names of justifications
_JUST = {
    "left": 0.0,
    "center": 0.5,
    "right": 1.0,
    "bottom": 0.0,
    "middle": 0.5,
    "top": 1.0,
}


def font_properties(family, fontface, fontsize: float) -> FontProperties:
    """The font of a ``gpar(fontfamily, fontface, fontsize)``."""
    if isinstance(fontface, float) and fontface.is_integer():
        fontface = int(fontface)
    if fontface not in _FACES:
        raise ValueError(f"invalid fontface {fontface!r}")
    weight, style = _FACES[fontface]
    fam = None if family in (None, "") else _FAMILIES.get(family, family)
    return FontProperties(family=fam, weight=weight, style=style, size=fontsize)


def _just_dir(x: np.ndarray, tol: float = 0.001) -> np.ndarray:
    """ggplot2's ``just_dir``: 1, 2 or 3 as ``x`` is below, at or above
    0.5."""
    out = np.full(len(x), 2)
    out[x < 0.5 - tol] = 1
    out[x > 0.5 + tol] = 3
    return out


def compute_just(just, a, b, angle) -> np.ndarray:
    """ggplot2's ``compute_just`` (geom-text.R): numeric justifications as
    they are; names as 0, 0.5 or 1 (an unknown one NA), ``"inward"`` and
    ``"outward"`` first resolved by where the text is in the panel along
    its own direction (``a``, or ``b`` when the angle turns it upright)."""
    values = list(just)
    if not any(isinstance(v, str) for v in values):
        return np.array(
            [np.nan if v is None else float(v) for v in values], dtype=float
        )
    just = np.array([str(v) for v in values], dtype=object)
    a = np.broadcast_to(np.asarray(a, dtype=float), len(just))
    b = np.broadcast_to(np.asarray(b, dtype=float), len(just))
    io = np.array([v in ("inward", "outward") for v in just])
    if io.any():
        ang = np.broadcast_to(np.asarray(angle, dtype=float), len(just)) % 360
        ang = np.where(ang > 180, ang - 360, ang)
        ang = np.where(ang < -180, ang + 360, ang)
        forward = io & (ang > 45) & (ang < 135)
        backwards = io & (ang < -45) & (ang > -135)
        ab = np.where(forward | backwards, b, a)
        swap = backwards | (np.abs(ang) > 135)
        inward = ((just == "inward") & ~swap) | ((just == "outward") & swap)
        outward = ((just == "outward") & ~swap) | ((just == "inward") & swap)
        names_in = np.array(["left", "middle", "right"], dtype=object)
        names_out = np.array(["right", "middle", "left"], dtype=object)
        just = just.copy()
        just[inward] = names_in[_just_dir(ab[inward]) - 1]
        just[outward] = names_out[_just_dir(ab[outward]) - 1]
    return np.array([_JUST.get(v, np.nan) for v in just], dtype=float)


def _lines_intersect(x1, x2, x3, x4, y1, y2, y3, y4) -> bool:
    """grid's ``linesIntersect`` (util.c)."""
    denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    ua = (x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)
    if denom == 0:
        if ua == 0:
            if x1 == x2:
                return not (
                    (y1 < y3 and max(y1, y2) < min(y3, y4))
                    or (y3 < y1 and max(y3, y4) < min(y1, y2))
                )
            return not (
                (x1 < x3 and max(x1, x2) < min(x3, x4))
                or (x3 < x1 and max(x3, x4) < min(x1, x2))
            )
        return False
    ub = (x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)
    ua /= denom
    ub /= denom
    return 0 < ua < 1 and 0 < ub < 1


def _edges_intersect(x1, x2, y1, y2, r) -> bool:
    """grid's ``edgesIntersect``: the edge against each edge of ``r``."""
    (rx1, rx2, rx3, rx4), (ry1, ry2, ry3, ry4) = r
    return (
        _lines_intersect(x1, x2, rx1, rx2, y1, y2, ry1, ry2)
        or _lines_intersect(x1, x2, rx2, rx3, y1, y2, ry2, ry3)
        or _lines_intersect(x1, x2, rx3, rx4, y1, y2, ry3, ry4)
        or _lines_intersect(x1, x2, rx4, rx1, y1, y2, ry4, ry1)
    )


def rects_intersect(r1, r2) -> bool:
    """grid's ``intersect``: whether an edge of ``r1`` crosses one of
    ``r2`` (a rectangle inside another does not)."""
    (x1, x2, x3, x4), (y1, y2, y3, y4) = r1
    return (
        _edges_intersect(x1, x2, y1, y2, r2)
        or _edges_intersect(x2, x3, y2, y3, r2)
        or _edges_intersect(x3, x4, y3, y4, r2)
        or _edges_intersect(x4, x1, y4, y1, r2)
    )


def text_rect(x, y, w, h, xadj, yadj, rot):
    """grid's ``textRect``: the corners of the ``w`` by ``h`` box justified
    by ``(xadj, yadj)`` at ``(x, y)``, rotated by ``rot`` degrees about it,
    anticlockwise from the bottom left."""
    if w >= 0:
        base = (
            [(0, 0), (w, 0), (w, h), (0, h)]
            if h >= 0
            else [(0, h), (w, h), (w, 0), (0, 0)]
        )
    else:
        base = (
            [(w, 0), (0, 0), (0, h), (w, h)]
            if h >= 0
            else [(w, h), (0, h), (0, 0), (w, 0)]
        )
    th = math.radians(rot)
    c, s = math.cos(th), math.sin(th)
    xs, ys = [], []
    for px, py in base:
        px, py = px - xadj * w, py - yadj * h
        xs.append(x + px * c - py * s)
        ys.append(y + px * s + py * c)
    return xs, ys


def _measure(renderer, label: str, prop, lineheight: float):
    """A label's lines, each line's width (``GEStrWidth``), the ascent of
    "M" and the line spacing, in pixels."""
    lines = label.split("\n")
    widths = [
        renderer.get_text_width_height_descent(t, prop, ismath=False)[0] for t in lines
    ]
    _, mh, md = renderer.get_text_width_height_descent("M", prop, ismath=False)
    spacing = renderer.points_to_pixels(lineheight * 1.2 * prop.get_size_in_points())
    return lines, widths, mh - md, spacing


def _draw_line(artist, renderer, text, x, y, rot, colour, prop) -> None:
    """One line of text with the left of its baseline at display ``(x, y)``,
    rotated about it, clipped as ``artist`` is."""
    t = Text(
        x,
        y,
        text,
        color=colour,
        fontproperties=prop,
        ha="left",
        va="baseline",
        rotation=rot,
        rotation_mode="anchor",
        transform=IdentityTransform(),
        parse_math=False,
    )
    t.set_figure(artist.get_figure(root=False))
    t.set_clip_on(artist.get_clip_on())
    t.set_clip_box(artist.get_clip_box())
    t.set_clip_path(artist.get_clip_path())
    t.draw(renderer)


def ge_text(artist, renderer, measured, px, py, xc, yc, rot, colour, prop) -> None:
    """``GEText`` (engine.c): each line of a measured label placed by its
    own width and the ascent of "M" about the display anchor ``(px, py)``;
    an NA ``xc`` is 0.5, an NA ``yc`` is 0.5 with several lines and centres
    one line's glyphs."""
    lines, widths, ascent, spacing = measured
    n = len(lines)
    th = math.radians(rot)
    c, s = math.cos(th), math.sin(th)
    for j, (line, width) in enumerate(zip(lines, widths)):
        if n > 1:
            if not np.isfinite(xc):
                xc = 0.5
            if not np.isfinite(yc):
                yc = 0.5
            off = ((1 - yc) * (n - 1) - j) * spacing
            xoff, yoff = px - off * s, py + off * c
        else:
            xoff, yoff = px, py
        xj, yj = xc, yc
        if xj != 0.0 or yj != 0.0:
            if not np.isfinite(xj):
                xj = 0.5
            if not np.isfinite(yj):
                hs, ds = [], []
                for ch in line:
                    _, h, d = renderer.get_text_width_height_descent(
                        ch, prop, ismath=False
                    )
                    hs.append(h - d)
                    ds.append(d)
                height = (max(hs) - max(ds)) if hs else 0.0
                yj = 0.5
            else:
                height = ascent
            xleft = xoff - xj * width * c + yj * height * s
            ybottom = yoff - xj * width * s - yj * height * c
        else:
            xleft, ybottom = xoff, yoff
        _draw_line(artist, renderer, line, xleft, ybottom, rot, colour, prop)


class _PanelGrob(Artist):
    """Labels at ``(x, y)`` in the artist's coordinates (the axes' data
    unless set) whose justification ggplot2's ``compute_just`` resolves
    from their place in the panel (in the figure, for one drawn on the
    figure)."""

    def __init__(self, labels, x, y, hjust, vjust, rot):
        super().__init__()
        self.labels = list(labels)
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.hjust = list(hjust)
        self.vjust = list(vjust)
        self.rot = np.asarray(rot, dtype=float)

    def _just(self):
        """The labels' display positions, and ``compute_just`` of the
        horizontal and vertical justification at their places in the
        panel."""
        ax = self.axes
        xy = self.get_transform().transform(np.column_stack([self.x, self.y]))
        frame = ax.transAxes if ax is not None else self.figure.transFigure
        npc = frame.inverted().transform(xy)
        vjust = compute_just(self.vjust, npc[:, 1], npc[:, 0], self.rot)
        hjust = compute_just(self.hjust, npc[:, 0], npc[:, 1], self.rot)
        return xy, hjust, vjust


class TextGrob(_PanelGrob):
    """``textGrob`` of one panel: ``labels`` at data ``(x, y)``, each with
    its ``hjust``, ``vjust`` (numbers or ``compute_just`` names), ``rot``,
    colour, font and ``lineheight``, skipping overlaps when
    ``check_overlap``. After a draw, ``drawn`` holds the indices of the
    labels drawn."""

    def __init__(
        self,
        labels,
        x,
        y,
        *,
        hjust,
        vjust,
        rot,
        colours,
        fontprops,
        lineheights,
        check_overlap: bool = False,
    ):
        super().__init__(labels, x, y, hjust, vjust, rot)
        self.colours = list(colours)
        self.fontprops = list(fontprops)
        self.lineheights = np.asarray(lineheights, dtype=float)
        self.check_overlap = check_overlap

    def draw(self, renderer):
        if not self.get_visible() or not self.labels:
            return
        xy, hjust, vjust = self._just()
        bounds = []
        self.drawn = []
        for i, label in enumerate(self.labels):
            prop = self.fontprops[i]
            measured = _measure(renderer, label, prop, self.lineheights[i])
            lines, widths, ascent, spacing = measured
            px, py = xy[i]
            xc, yc, rot = float(hjust[i]), float(vjust[i]), float(self.rot[i])
            if self.check_overlap:
                h = (len(lines) - 1) * spacing + ascent
                rect = text_rect(px, py, max(widths), h, xc, yc, rot)
                if any(rects_intersect(rect, b) for b in bounds):
                    continue
                bounds.append(rect)
            if np.isfinite(px) and np.isfinite(py):
                ge_text(
                    self, renderer, measured, px, py, xc, yc, rot, self.colours[i], prop
                )
                self.drawn.append(i)
        self.stale = False


def _round_corner(num: int, x: float, y: float, r: float):
    """grid's ``roundCorner``: one corner's arc of the 40-point circle of
    radius ``r``."""
    n = 40
    t = np.linspace(0.0, 2 * math.pi, n)
    if num == 1:
        xc, yc, sub = x + r, y + r, np.arange(n // 2, 3 * n // 4 + 1)
    elif num == 2:
        xc, yc, sub = x + r, y - r, np.arange(n // 4, n // 2 + 1)
    elif num == 3:
        xc, yc, sub = x - r, y - r, np.arange(1, n // 4 + 1)
    else:
        xc, yc, sub = x - r, y + r, np.arange(3 * n // 4, n + 1)
    sub = sub - 1
    return xc + (r_cos(t) * r)[sub], yc + (r_sin(t) * r)[sub]


def round_rect(width: float, height: float, r: float):
    """grid's ``rrpoints``: the outline of a ``width`` by ``height``
    rectangle with corners rounded by ``r``, from its bottom left."""
    left, bottom, right, top = 0.0, 0.0, width, height
    c1 = _round_corner(1, left, bottom, r)
    c2 = _round_corner(2, left, top, r)
    c3 = _round_corner(3, right, top, r)
    c4 = _round_corner(4, right, bottom, r)
    xs = np.concatenate(
        [
            [left + r, right - r],
            c4[0],
            [right, right],
            c3[0],
            [right - r, left + r],
            c2[0],
            [left, left],
            c1[0],
        ]
    )
    ys = np.concatenate(
        [
            [bottom, bottom],
            c4[1],
            [bottom + r, top - r],
            c3[1],
            [top, top],
            c2[1],
            [top - r, bottom + r],
            c1[1],
        ]
    )
    return xs, ys


def _pads(renderer, padding, fontsize: float, lineheight: float, descent: float):
    """``labelGrob``'s padding (top, right, bottom, left) in pixels: lines
    of ``fontsize * lineheight`` points, the top at least the descent and
    the bottom less it, not below 0."""
    t, r, b, left = (
        renderer.points_to_pixels(p * fontsize * lineheight) for p in padding
    )
    return max(t, descent), r, max(b - descent, 0.0), left


class LabelGrob(_PanelGrob):
    """ggplot2's ``labelGrob`` for each row of one panel: the label in a
    rounded box, both rotated by ``rot`` about the label's place. The text
    is ``titleGrob``'s: padded by ``padding`` lines (the top at least the
    font's descent, which the bottom gives up), its height that of the
    text and the descent; the box ``labelGrob``'s ``roundrectGrob`` around
    it, with corners of ``r`` lines."""

    def __init__(
        self,
        labels,
        x,
        y,
        *,
        hjust,
        vjust,
        rot,
        text_colours,
        fontprops,
        lineheights,
        padding,
        r,
        border_colours,
        fills,
        linewidths,
        linestyles,
    ):
        super().__init__(labels, x, y, hjust, vjust, rot)
        self.text_colours = list(text_colours)
        self.fontprops = list(fontprops)
        self.lineheights = np.asarray(lineheights, dtype=float)
        self.padding = tuple(float(p) for p in padding)
        self.r = float(r)
        self.border_colours = list(border_colours)
        self.fills = list(fills)
        self.linewidths = list(linewidths)
        self.linestyles = list(linestyles)

    def draw(self, renderer):
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path

        if not self.get_visible() or not self.labels:
            return
        xy, hjust, vjust = self._just()
        for i, label in enumerate(self.labels):
            px, py = xy[i]
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            prop = self.fontprops[i]
            fs = prop.get_size_in_points()
            measured = _measure(renderer, label, prop, self.lineheights[i])
            lines, widths, ascent, spacing = measured
            _, _, descent = renderer.get_text_width_height_descent(
                "gjpqyQ", prop, ismath=False
            )
            xc, yc, rot = float(hjust[i]), float(vjust[i]), float(self.rot[i])
            th = math.radians(rot)
            c, s = math.cos(th), math.sin(th)

            w = max(widths)
            h = (len(lines) - 1) * spacing + ascent
            t_b, r_b, b_b, l_b = _pads(renderer, self.padding, fs, 1.2, descent)
            box_w = l_b + w + r_b
            box_h = t_b + h + descent + b_b
            radius = renderer.points_to_pixels(self.r * fs * 1.2)
            bx, by = round_rect(box_w, box_h, radius)
            bx, by = bx - xc * box_w, by - yc * box_h
            verts = np.column_stack([px + bx * c - by * s, py + bx * s + by * c])
            box = PathPatch(
                Path(np.vstack([verts, verts[:1]]), closed=True),
                facecolor=self.fills[i],
                edgecolor=self.border_colours[i],
                linewidth=self.linewidths[i],
                linestyle=self.linestyles[i],
                transform=IdentityTransform(),
            )
            box.set_figure(self.get_figure(root=False))
            box.set_clip_on(self.get_clip_on())
            box.set_clip_box(self.get_clip_box())
            box.set_clip_path(self.get_clip_path())
            box.draw(renderer)

            t_t, r_t, b_t, l_t = _pads(
                renderer, self.padding, fs, self.lineheights[i], descent
            )
            tx = -r_t * xc + l_t * (1 - xc)
            ty = (1 - yc) * descent - t_t * yc + b_t * (1 - yc)
            ge_text(
                self,
                renderer,
                measured,
                px + tx * c - ty * s,
                py + tx * s + ty * c,
                xc,
                yc,
                rot,
                self.text_colours[i],
                prop,
            )
        self.stale = False

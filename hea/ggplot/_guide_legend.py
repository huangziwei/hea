"""ggplot2's ``GuideLegend`` (guide-legend.R) drawn as R draws it: its
elements, the key glyphs of legend-draw.R and ggridges, the table of keys,
labels and title, and the drawing of that table into an axes whose data
coordinates are inches. Lengths are in inches unless named ``_cm``."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._util import PT, linewidth_points, lwd_points, rotate_just

_CM = 1 / 2.54
_ABSENT = object()
_TRBL = ("top", "right", "bottom", "left")


def _get(data: dict, name: str, default=None):
    """``data$name %||% default``: the key's column, ``default`` only when the
    key has none (an ``NA`` value is kept)."""
    value = data.get(name, _ABSENT)
    return default if value is _ABSENT else value


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _num(v, default=None):
    """A number, NaN for ``NA``."""
    if v is _ABSENT:
        return default
    return float("nan") if _isna(v) else float(v)


def _alpha(colour, alpha) -> tuple:
    """scales' ``alpha(colour, alpha)`` (and ``fill_alpha``): ``NA`` colour
    transparent, an ``NA`` alpha keeping the colour's own."""
    from ._glyph import _rgba

    return tuple(_rgba([colour], [None if _isna(alpha) else alpha])[0])


def _colour(colour) -> tuple:
    return _alpha(colour, None)


# -- elements ---------------------------------------------------------------


@dataclass
class LegendElements:
    """A legend's elements as ``GuideLegend$setup_elements`` and
    ``override_elements`` resolve them: the key size, its justification
    (None for the whole cell) and background (``legend.key``, None when
    blank), the gaps between keys, the labels' and title's text and
    positions, ``legend.byrow``, the padding (``legend.margin``: top,
    right, bottom, left) and the background (None when blank)."""

    key_width: float
    key_height: float
    key_just: tuple | None
    key: Any
    spacing_x: float
    spacing_y: float
    text: Any
    title: Any
    text_position: str
    title_position: str
    byrow: bool
    padding: tuple
    background: Any
    # a bins guide's axis along its keys (``legend.axis.line``), its ticks
    # (``legend.ticks``; None when blank) and their lengths in inches
    axis_line: Any = None
    ticks: Any = None
    ticks_length: tuple = ()


def legend_text_elements(th, direction: str):
    """``GuideLegend$setup_elements``' text: the labels' and title's
    positions (``legend.text.position``, else right; ``legend.title.
    position``, else top for a vertical legend and left for a horizontal
    one), the gap ``legend.key.spacing``, the title's ``legend.title``
    over a left-justified, vertically centred ``text`` with the gap on the
    side facing the keys, and the labels' ``legend.text`` justified and
    spaced by their position. Returns the theme with the positions and
    the vertical spacing set (none for a vertical legend unless given),
    the positions, the title and the text."""
    from ._util import arg_match0
    from .guides import _position_margin
    from .theme import Theme, add_theme, calc_element, element_text
    from .theme import theme as theme_fn

    text_position = th.elements.get("legend.text.position") or "right"
    title_position = th.elements.get("legend.title.position") or (
        "top" if direction == "vertical" else "left"
    )
    text_position = arg_match0(text_position, list(_TRBL), "legend.text.position")
    title_position = arg_match0(title_position, list(_TRBL), "legend.title.position")
    el = dict(th.elements)
    el["legend.text.position"] = text_position
    el["legend.title.position"] = title_position
    gap = calc_element("legend.key.spacing", th)
    el["legend.key.spacing"] = gap
    if direction == "vertical" and el.get("legend.key.spacing.y") is None:
        from ._unit import unit

        el["legend.key.spacing.y"] = unit(0, "pt")
    th = Theme(el, complete=th.complete, validate=False)
    text_margin = calc_element("text", th).margin
    title = calc_element(
        "legend.title",
        add_theme(
            th,
            theme_fn(
                text=element_text(
                    hjust=0,
                    vjust=0.5,
                    margin=_position_margin(title_position, text_margin, gap),
                )
            ),
        ),
    )
    hjust, vjust = {
        "top": (0.5, 0.0),
        "bottom": (0.5, 1.0),
        "left": (1.0, 0.5),
        "right": (0.0, 0.5),
    }[text_position]
    text = calc_element(
        "legend.text",
        add_theme(
            th,
            theme_fn(
                text=element_text(
                    hjust=hjust,
                    vjust=vjust,
                    margin=_position_margin(text_position, text_margin, gap),
                )
            ),
        ),
    )
    return th, text_position, title_position, title, text


def legend_elements(guide, theme_, direction: str) -> LegendElements:
    """``GuideLegend$setup_elements`` (the guide's theme added, then
    :func:`legend_text_elements`), ``Guide$setup_elements`` (the rest
    from the theme) and ``override_elements`` (sizes in inches, the key
    justification by ``valid.just``)."""
    from ._block import _legend_just
    from .guides import GuideBins, _label_angle_heuristic
    from .theme import Theme, add_theme, calc_element, is_theme_element

    bins = isinstance(guide, GuideBins)
    elements = dict(theme_.elements)
    if bins:
        valid = ("bottom", "top") if direction == "horizontal" else ("right", "left")
        for name, value in (
            ("legend.text.position", valid[0]),
            ("legend.axis.line", guide.default_axis),
            ("legend.ticks", guide.default_ticks),
        ):
            if elements.get(name) is None:
                elements[name] = value
    th = add_theme(
        Theme(elements, complete=theme_.complete, validate=False), guide.theme
    )
    th, text_position, title_position, title, text = legend_text_elements(th, direction)
    if bins and text_position not in valid:
        raise ValueError(
            f'When `direction` is "{direction}", `legend.text.position` must be '
            f'one of "{valid[0]}" or "{valid[1]}", not "{text_position}".'
        )
    text = _label_angle_heuristic(text, text_position, getattr(guide, "angle", None))

    def drawn(element, kind):
        return element if is_theme_element(element, kind) else None

    key_just = calc_element("legend.key.justification", th)
    padding = calc_element("legend.margin", th)
    return LegendElements(
        key_width=calc_element("legend.key.width", th).inches(0),
        key_height=calc_element("legend.key.height", th).inches(0),
        key_just=None if key_just is None else _legend_just(key_just),
        key=drawn(calc_element("legend.key", th), "rect"),
        spacing_x=calc_element("legend.key.spacing.x", th).inches(0),
        spacing_y=calc_element("legend.key.spacing.y", th).inches(0),
        text=text,
        title=drawn(title, "text"),
        text_position=text_position,
        title_position=title_position,
        byrow=bool(calc_element("legend.byrow", th) or False),
        padding=tuple(padding.inches(i) for i in range(4)),
        background=drawn(calc_element("legend.background", th), "rect"),
        axis_line=drawn(calc_element("legend.axis.line", th), "line") if bins else None,
        ticks=drawn(calc_element("legend.ticks", th), "line") if bins else None,
        ticks_length=_lengths(calc_element("legend.ticks.length", th)) if bins else (),
    )


def _lengths(value) -> tuple:
    """A unit's values in inches, each of them."""
    if value is None:
        return ()
    return tuple(value.inches(i) for i in range(len(value)))


def legend_dims(n_breaks: int, nrow, ncol, direction: str) -> tuple[int, int]:
    """``GuideLegend$setup_params``' ``nrow`` and ``ncol``: neither given,
    a horizontal legend's rows of five and a vertical one's columns of
    twenty; one given, the other to fit; too few for the breaks is
    ggplot2's error."""
    if nrow is not None and ncol is not None and nrow * ncol < n_breaks:
        raise ValueError(
            "`nrow` * `ncol` needs to be larger than the number of breaks "
            f"({n_breaks})."
        )
    if nrow is None and ncol is None:
        if direction == "horizontal":
            nrow = math.ceil(n_breaks / 5)
        else:
            ncol = math.ceil(n_breaks / 20)
    if nrow is None:
        nrow = math.ceil(n_breaks / ncol)
    if ncol is None:
        ncol = math.ceil(n_breaks / nrow)
    return int(nrow), int(ncol)


# -- text -------------------------------------------------------------------


def text_font(element):
    """The font of an ``element_text``."""
    from .geoms._textgrob import font_properties

    face = element.face or "plain"
    return font_properties(element.family or "", face, float(element.size))


def text_metrics(prop, label: str, lineheight: float):
    """A label's width (``GEStrWidth``, its widest line), height
    (``GEStrHeight``: the lines' spacing of ``lineheight * 1.2`` times the
    font size, then the ascent of "M") and the font's descent (of
    "gjpqyQ", ``font_descent``), in inches."""
    from . import _measure as M

    renderer = M._figure().canvas.get_renderer()
    px = renderer.points_to_pixels(72.0)
    lines = str(label).split("\n")
    width = max(
        renderer.get_text_width_height_descent(t, prop, ismath=False)[0] for t in lines
    )
    _, mh, md = renderer.get_text_width_height_descent("M", prop, ismath=False)
    _, _, descent = renderer.get_text_width_height_descent("gjpqyQ", prop, ismath=False)
    size = prop.get_size_in_points()
    height = (len(lines) - 1) * lineheight * 1.2 * size / 72 + (mh - md) / px
    return width / px, height, descent / px


def title_extent(
    element, label, *, margin_x: bool = True, margin_y: bool = True
) -> tuple[float, float]:
    """``titleGrob``'s width and height: the extent of its text (one
    label, or several at one place across the margins' direction, of which
    the widest and the highest count) rotated by its angle, with the
    font's descent, then the margins it has, ``margin_x`` left and right
    and ``margin_y`` above and below; with one of them only, the other
    dimension is a null unit (0)."""
    if element is None or label is None:
        return (0.0, 0.0)
    labels = [label] if isinstance(label, str) else list(label)
    if not labels:
        return (0.0, 0.0)
    prop = text_font(element)
    lineheight = float(element.lineheight or 0.9)
    rad = math.radians(float(element.angle or 0.0) % 360)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    width = height = descent = 0.0
    for lab in labels:
        w, h, descent = text_metrics(prop, str(lab), lineheight)
        width = max(width, w * c + h * s)
        height = max(height, w * s + h * c)
    width += s * descent
    height += c * descent
    m = [_margin(element, i) for i in range(4)]
    if margin_x:
        width = m[3] + width + m[1]
    if margin_y:
        height = m[0] + height + m[2]
    if margin_x != margin_y:
        return (width, 0.0) if margin_x else (0.0, height)
    return (width, height)


def add_title(widths: list, heights: list, element, label, position: str):
    """``Guide$add_title``: the title's row (``position`` top or bottom) or
    column (left or right) added to the table's ``widths`` and ``heights``
    (inches), the title spanning the table along it, then any width (or
    height) the title lacks added at both ends, split by the title's
    justification (``rotate_just``). Returns the widths, the heights, the
    title's columns and rows (half-open; None without a title) and the
    number of columns and rows added before the table's own."""
    if element is None or label is None:
        return widths, heights, None, None, 0, 0
    tw, th = title_extent(element, label)
    jh, jv = rotate_just(
        float(element.angle or 0.0),
        0.5 if element.hjust is None else float(element.hjust),
        0.5 if element.vjust is None else float(element.vjust),
    )
    top = left = 0
    if position == "top":
        heights = [th, *heights]
        top = 1
    elif position == "bottom":
        heights = [*heights, th]
    elif position == "left":
        widths = [tw, *widths]
        left = 1
    else:
        widths = [*widths, tw]
    if position in ("top", "bottom"):
        rows = (0, 1) if position == "top" else (len(heights) - 1, len(heights))
        cols = (0, len(widths))
        extra = max(tw - sum(widths), 0.0)
        if extra > 0:
            widths = [jh * extra, *widths, (1 - jh) * extra]
            left += 1
            cols = (1, len(widths) - 1)
    else:
        cols = (0, 1) if position == "left" else (len(widths) - 1, len(widths))
        rows = (0, len(heights))
        extra = max(th - sum(heights), 0.0)
        if extra > 0:
            heights = [(1 - jv) * extra, *heights, jv * extra]
            top += 1
            rows = (1, len(heights) - 1)
    return widths, heights, cols, rows, top, left


def _margin(element, i: int) -> float:
    margin_ = getattr(element, "margin", None)
    if margin_ is None:
        return 0.0
    value = margin_.inches(i)
    return 0.0 if math.isnan(value) else value


# -- key glyphs -------------------------------------------------------------


@dataclass
class KeyGlyph:
    """A ``draw_key_*`` grob: ``draw(ax, x0, y0, w, h, zorder)`` adds its
    artists over a key's viewport (inches in ``ax``'s data coordinates),
    and the ``width`` and ``height`` attributes R gives it, in cm (None
    where it sets none)."""

    draw: Callable
    width: float | None = None
    height: float | None = None


def _line(ax, xs, ys, colour, lwd_pt, lty, lineend, zorder, linejoin="round"):
    from matplotlib.lines import Line2D

    from ..plot._util import CAPSTYLE, JOINSTYLE, lty_style

    if _isna(lty):
        return
    style = lty_style(lty, lwd_pt, lineend)
    ax.add_line(
        Line2D(
            xs,
            ys,
            color=colour,
            linewidth=lwd_pt,
            linestyle=style,
            solid_capstyle=CAPSTYLE[lineend],
            dash_capstyle=CAPSTYLE[lineend],
            solid_joinstyle=JOINSTYLE[linejoin],
            dash_joinstyle=JOINSTYLE[linejoin],
            clip_on=False,
            zorder=zorder,
        )
    )


def _rect(
    ax,
    x0,
    y0,
    w,
    h,
    fill,
    edge,
    lwd_pt,
    lty,
    zorder,
    linejoin="mitre",
    lineend="butt",
):
    from matplotlib.patches import Rectangle

    from ..plot._util import CAPSTYLE, JOINSTYLE, lty_style

    if _isna(lty):
        edge = (0.0, 0.0, 0.0, 0.0)
        lty = 1
    ax.add_patch(
        Rectangle(
            (x0, y0),
            w,
            h,
            facecolor=fill,
            edgecolor=edge,
            linewidth=lwd_pt,
            linestyle=lty_style(lty, lwd_pt, lineend),
            joinstyle=JOINSTYLE[linejoin],
            capstyle=CAPSTYLE[lineend],
            clip_on=False,
            zorder=zorder,
        )
    )


def _arrow_size(params, horizontal_factor, vertical_factor):
    """A key's ``width`` and ``height`` for the layer's ``arrow``: the
    head's sides' extents (cm) across and along the line times the
    factors."""
    arrow = params.get("arrow")
    if arrow is None:
        return None, None
    angle = math.radians(arrow.angle[0])
    length = arrow.length.inches(0) / _CM
    return (
        horizontal_factor(angle) * length,
        vertical_factor(angle) * length,
    )


def _arrows(ax, xy, params, colour, fill, lwd_pt, lty, lineend, zorder):
    """``arrow``'s heads on the key's line through ``xy``."""
    from .geoms._curvegrob import LineGp
    from .geoms.segment import add_arrows

    arrow = params.get("arrow")
    if arrow is None:
        return
    from ..plot._util import lty_style

    gp = LineGp(
        np.array([colour]),
        np.array([fill]),
        [lwd_pt],
        [lty_style(lty, lwd_pt, lineend)],
        lineend,
        "mitre",
    )
    before = len(ax.artists)
    add_arrows(ax, [(0, np.asarray(xy, dtype=float), True, True)], arrow, gp)
    for artist in ax.artists[before:]:
        artist.set_zorder(zorder)


def _path_gp(data, params, *, blank_linetype: bool):
    """``draw_key_path``'s ``gg_par``: the colour (else the fill, else
    black) at the key's alpha, the arrow's fill, ``linewidth`` 0.5,
    ``linetype`` 1 (0 when the key has none and ``blank_linetype``) and
    the layer's ``lineend``."""
    colour = _get(data, "colour", _ABSENT)
    if colour is _ABSENT:
        colour = _get(data, "fill", "black")
    alpha = _get(data, "alpha")
    fill = params.get("arrow.fill", params.get("arrow_fill"))
    if fill is None:
        fill = colour
    linetype = _get(data, "linetype", 0 if blank_linetype else 1)
    return {
        "colour": _alpha(colour, alpha),
        "fill": _alpha(fill, alpha),
        "lwd": linewidth_points(_num(_get(data, "linewidth", 0.5))),
        "lty": linetype,
        "lineend": params.get("lineend") or "butt",
    }


def draw_key_point(data, params, size) -> KeyGlyph:
    """The key's point at its centre: ``shape`` 19, ``colour`` and
    ``fill`` black, ``size`` 1.5 and ``stroke`` 0.5 when it has none."""
    from matplotlib.lines import Line2D

    from ._glyph import point_style

    alpha = _get(data, "alpha")
    style = point_style(
        _get(data, "shape", 19),
        _get(data, "colour", "black"),
        _get(data, "fill", "black"),
        None if _isna(alpha) else alpha,
        _num(_get(data, "size", 1.5)),
        _num(_get(data, "stroke", 0.5)),
    )

    def draw(ax, x0, y0, w, h, zorder):
        if not style.get("marker"):
            return
        ax.add_line(
            Line2D(
                [x0 + w / 2],
                [y0 + h / 2],
                linestyle="",
                clip_on=False,
                zorder=zorder,
                **style,
            )
        )

    return KeyGlyph(draw)


def _segment_key(data, params, x, y, *, blank_linetype, attrs):
    gp = _path_gp(data, params, blank_linetype=blank_linetype)

    def draw(ax, x0, y0, w, h, zorder):
        xs = [x0 + v * w for v in x]
        ys = [y0 + v * h for v in y]
        _line(ax, xs, ys, gp["colour"], gp["lwd"], gp["lty"], gp["lineend"], zorder)
        _arrows(
            ax,
            list(zip(xs, ys)),
            params,
            gp["colour"],
            gp["fill"],
            gp["lwd"],
            gp["lty"],
            gp["lineend"],
            zorder,
        )

    width, height = _arrow_size(params, *attrs)
    return KeyGlyph(draw, width, height)


def draw_key_path(data, params, size) -> KeyGlyph:
    """A horizontal line from 0.1 to 0.9 of the key (blank without a
    ``linetype``); with an arrow, as wide and high as its head."""
    return _segment_key(
        data,
        params,
        (0.1, 0.9),
        (0.5, 0.5),
        blank_linetype=True,
        attrs=(lambda a: math.cos(a) * 1.25, lambda a: math.sin(a) * 2),
    )


def draw_key_vpath(data, params, size) -> KeyGlyph:
    """A vertical line from 0.1 to 0.9 of the key."""
    return _segment_key(
        data,
        params,
        (0.5, 0.5),
        (0.1, 0.9),
        blank_linetype=False,
        attrs=(lambda a: math.sin(a) * 2, lambda a: math.cos(a) * 1.25),
    )


def draw_key_vline(data, params, size) -> KeyGlyph:
    """A vertical line across the whole key."""
    return _segment_key(
        data,
        params,
        (0.5, 0.5),
        (0.0, 1.0),
        blank_linetype=False,
        attrs=(lambda a: math.sin(a) * 2, lambda a: math.cos(a)),
    )


def draw_key_abline(data, params, size) -> KeyGlyph:
    """A line from the key's lower left corner to its upper right."""
    gp = _path_gp(data, params, blank_linetype=False)

    def draw(ax, x0, y0, w, h, zorder):
        xs, ys = [x0, x0 + w], [y0, y0 + h]
        _line(ax, xs, ys, gp["colour"], gp["lwd"], gp["lty"], gp["lineend"], zorder)
        _arrows(
            ax,
            list(zip(xs, ys)),
            params,
            gp["colour"],
            gp["fill"],
            gp["lwd"],
            gp["lty"],
            gp["lineend"],
            zorder,
        )

    return KeyGlyph(draw)


def draw_key_timeseries(data, params, size) -> KeyGlyph:
    """A zigzag through (0, 0.1), (0.4, 0.6), (0.6, 0.4) and (1, 0.9),
    round joined unless the layer says otherwise."""
    gp = _path_gp(data, params, blank_linetype=True)
    linejoin = params.get("linejoin") or "round"

    def draw(ax, x0, y0, w, h, zorder):
        xs = [x0 + v * w for v in (0.0, 0.4, 0.6, 1.0)]
        ys = [y0 + v * h for v in (0.1, 0.6, 0.4, 0.9)]
        _line(
            ax,
            xs,
            ys,
            gp["colour"],
            gp["lwd"],
            gp["lty"],
            gp["lineend"],
            zorder,
            linejoin=linejoin,
        )
        _arrows(
            ax,
            list(zip(xs, ys)),
            params,
            gp["colour"],
            gp["fill"],
            gp["lwd"],
            gp["lty"],
            gp["lineend"],
            zorder,
        )

    return KeyGlyph(draw)


def draw_key_rect(data, params, size) -> KeyGlyph:
    """The whole key filled with its fill (its colour when the fill is
    ``NA``), grey20 without either, unbordered."""
    fill = _get(data, "fill", None)
    colour = _get(data, "colour", None) if _isna(fill) else fill
    face = _alpha("grey20" if colour is None else colour, _get(data, "alpha"))

    def draw(ax, x0, y0, w, h, zorder):
        _rect(ax, x0, y0, w, h, face, (0, 0, 0, 0), 0.0, 1, zorder)

    return KeyGlyph(draw)


def draw_key_polygon(data, params, size) -> KeyGlyph:
    """The key less its ``linewidth`` (mm) each way, filled with its fill
    (grey20 without one) at its alpha and bordered in its colour; as wide
    and high as two linewidths."""
    lwd = _num(_get(data, "linewidth", 0.0))
    face = _alpha(_get(data, "fill", "grey20"), _get(data, "alpha"))
    edge = _colour(_get(data, "colour", None))
    lty = _get(data, "linetype", 1)
    linejoin = params.get("linejoin") or "mitre"
    lineend = params.get("lineend") or "butt"
    lw = linewidth_points(lwd)
    inset = lwd / 25.4

    def draw(ax, x0, y0, w, h, zorder):
        rw, rh = max(w - inset, 0.0), max(h - inset, 0.0)
        _rect(
            ax,
            x0 + (w - rw) / 2,
            y0 + (h - rh) / 2,
            rw,
            rh,
            face,
            edge,
            lw,
            lty,
            zorder,
            linejoin=linejoin,
            lineend=lineend,
        )

    return KeyGlyph(draw, lwd / 5, lwd / 5)


def draw_key_blank(data, params, size) -> KeyGlyph:
    """Nothing."""
    return KeyGlyph(lambda *args: None)


def _box_gp(data, params):
    """``draw_key_boxplot``'s and ``draw_key_crossbar``'s ``gg_par``:
    colour grey20, fill white at the key's alpha, ``linewidth`` 0.5,
    ``linetype`` 1, the layer's line end (butt) and join (mitre)."""
    return {
        "colour": _colour(_get(data, "colour", "grey20")),
        "fill": _alpha(_get(data, "fill", "white"), _get(data, "alpha")),
        "lwd": linewidth_points(_num(_get(data, "linewidth", 0.5))),
        "lty": _get(data, "linetype", 1),
        "lineend": params.get("lineend") or "butt",
        "linejoin": params.get("linejoin") or "mitre",
    }


def _child_gp(gp, child) -> dict:
    """A child's ``gg_par(col, lty, lwd)`` from a ``*_gp`` parameter, the
    tree's ``gp`` where it sets none."""
    out = dict(gp)
    if child:
        if child.get("colour") is not None:
            out["colour"] = _colour(child["colour"])
        if child.get("linetype") is not None:
            out["lty"] = child["linetype"]
        if child.get("linewidth") is not None:
            out["lwd"] = linewidth_points(float(child["linewidth"]))
    return out


def _gp_line(ax, gp, xs, ys, zorder):
    _line(
        ax,
        xs,
        ys,
        gp["colour"],
        gp["lwd"],
        gp["lty"],
        gp["lineend"],
        zorder,
        linejoin=gp["linejoin"],
    )


def _gp_rect(ax, gp, x0, y0, w, h, zorder):
    _rect(
        ax,
        x0,
        y0,
        w,
        h,
        gp["fill"],
        gp["colour"],
        gp["lwd"],
        gp["lty"],
        zorder,
        linejoin=gp["linejoin"],
        lineend=gp["lineend"],
    )


def draw_key_boxplot(data, params, size) -> KeyGlyph:
    """A box half the key high and three quarters wide, its median, the
    whiskers from 0.1 to 0.25 and 0.75 to 0.9, and the staples (as wide as
    ``staplewidth``); turned with ``flipped_aes``. ``whisker_gp``,
    ``median_gp``, ``box_gp`` and ``staple_gp`` restyle their parts."""
    gp = _box_gp(data, params)
    whisker = _child_gp(gp, params.get("whisker_gp"))
    median = _child_gp(gp, params.get("median_gp"))
    box = _child_gp(gp, params.get("box_gp"))
    staple = _child_gp(gp, params.get("staple_gp"))
    sw = float(params.get("staplewidth") or 0.0)
    staple_size = (0.5 + 0.375 * sw, 0.5 - 0.375 * sw)
    flipped = bool(params.get("flipped_aes"))

    def draw(ax, x0, y0, w, h, zorder):
        def pt(u, v):
            return (u, v) if not flipped else (v, u)

        def line(child, us, vs):
            pts = [pt(u, v) for u, v in zip(us, vs)]
            xs = [x0 + p[0] * w for p in pts]
            ys = [y0 + p[1] * h for p in pts]
            _gp_line(ax, child, xs, ys, zorder)

        line(whisker, (0.5, 0.5), (0.1, 0.25))
        line(whisker, (0.5, 0.5), (0.75, 0.9))
        bw, bh = (0.75, 0.5) if not flipped else (0.5, 0.75)
        _gp_rect(
            ax,
            box,
            x0 + (1 - bw) / 2 * w,
            y0 + (1 - bh) / 2 * h,
            bw * w,
            bh * h,
            zorder,
        )
        line(median, (0.125, 0.875), (0.5, 0.5))
        line(staple, staple_size, (0.1, 0.1))
        line(staple, staple_size, (0.9, 0.9))

    return KeyGlyph(draw)


def draw_key_crossbar(data, params, size) -> KeyGlyph:
    """A box half the key high and three quarters wide, and its middle
    line; turned with ``flipped_aes``. ``middle_gp`` and ``box_gp``
    restyle their parts."""
    gp = _box_gp(data, params)
    middle = _child_gp(gp, params.get("middle_gp"))
    box = _child_gp(gp, params.get("box_gp"))
    flipped = bool(params.get("flipped_aes"))

    def draw(ax, x0, y0, w, h, zorder):
        bw, bh = (0.75, 0.5) if not flipped else (0.5, 0.75)
        _gp_rect(
            ax,
            box,
            x0 + (1 - bw) / 2 * w,
            y0 + (1 - bh) / 2 * h,
            bw * w,
            bh * h,
            zorder,
        )
        if flipped:
            xs, ys = [x0 + 0.5 * w] * 2, [y0 + 0.125 * h, y0 + 0.875 * h]
        else:
            xs, ys = [x0 + 0.125 * w, x0 + 0.875 * w], [y0 + 0.5 * h] * 2
        _gp_line(ax, middle, xs, ys, zorder)

    return KeyGlyph(draw)


def draw_key_dotplot(data, params, size) -> KeyGlyph:
    """A filled circle (pch 21) half the key wide, in its colour and fill
    (black without them) at its alpha, its border the device's default
    width."""
    from matplotlib.lines import Line2D

    from ._glyph import marker_size, pch_glyph

    alpha = _get(data, "alpha")
    colour = _alpha(_get(data, "colour", "black"), alpha)
    fill = _alpha(_get(data, "fill", "black"), alpha)
    path, _ = pch_glyph(21)

    def draw(ax, x0, y0, w, h, zorder):
        fs = 0.5 * w * 72
        ax.add_line(
            Line2D(
                [x0 + w / 2],
                [y0 + h / 2],
                linestyle="",
                marker=path,
                markersize=float(marker_size(path, fs)),
                markerfacecolor=fill,
                markeredgecolor=colour,
                markeredgewidth=lwd_points(1.0),
                clip_on=False,
                zorder=zorder,
            )
        )

    return KeyGlyph(draw)


def draw_key_linerange(data, params, size) -> KeyGlyph:
    """:func:`draw_key_vpath`, :func:`draw_key_path` with ``flipped_aes``."""
    if params.get("flipped_aes"):
        return draw_key_path(data, params, size)
    return draw_key_vpath(data, params, size)


def draw_key_pointrange(data, params, size) -> KeyGlyph:
    """:func:`draw_key_linerange` under the key's point four times its
    ``size`` (1.5 without one); the line range's size."""
    line = draw_key_linerange(data, params, size)
    point = draw_key_point(
        {**data, "size": _num(_get(data, "size", 1.5)) * 4}, params, size
    )

    def draw(ax, x0, y0, w, h, zorder):
        line.draw(ax, x0, y0, w, h, zorder)
        point.draw(ax, x0, y0, w, h, zorder)

    return KeyGlyph(draw, line.width, line.height)


def draw_key_smooth(data, params, size) -> KeyGlyph:
    """:func:`draw_key_path` at full opacity over, with ``se``, the key
    filled with its fill (grey60 without one) at its alpha."""
    fill = _alpha(_get(data, "fill", "grey60"), _get(data, "alpha"))
    path = draw_key_path({**data, "alpha": 1.0}, params, size)
    se = params.get("se") is True

    def draw(ax, x0, y0, w, h, zorder):
        if se:
            _rect(ax, x0, y0, w, h, fill, (0, 0, 0, 0), 0.0, 1, zorder)
        path.draw(ax, x0, y0, w, h, zorder)

    return KeyGlyph(draw, path.width, path.height)


def _text_gp(data):
    from .geoms._textgrob import font_properties

    colour = _get(data, "colour", _ABSENT)
    if colour is _ABSENT:
        colour = _get(data, "fill", "black")
    prop = font_properties(
        _get(data, "family", "") or "",
        _get(data, "fontface", 1),
        _num(_get(data, "size", 3.88)) * PT,
    )
    return colour, prop


def _just_value(just) -> float:
    from .geoms._textgrob import compute_just

    return float(
        compute_just([just], np.array([0.5]), np.array([0.5]), np.array([0.0]))[0]
    )


def draw_key_text(data, params, size) -> KeyGlyph:
    """The key's ``label`` ("a" without one) at its centre in its colour
    (else its fill, else black), font, ``size`` (3.88 mm) and ``angle``,
    justified by ``hjust`` and ``vjust``; as wide and high as the text
    with 0.1 lines around it."""
    from .geoms._textgrob import TextGrob

    label = str(_get(data, "label", "a"))
    angle = _num(_get(data, "angle", 0.0))
    hjust = _just_value(_get(data, "hjust", 0.5))
    vjust = _just_value(_get(data, "vjust", 0.5))
    jh, jv = rotate_just(angle, hjust, vjust)
    colour, prop = _text_gp(data)
    rgba = _alpha(colour, _get(data, "alpha"))
    pad = 0.1 * 12 * 1.2 / 72
    w, h, descent = text_metrics(prop, label, 1.2)
    rad = math.radians(angle % 360)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    width = w * c + h * s + s * descent
    height = w * s + h * c + c * descent

    def draw(ax, x0, y0, w_, h_, zorder):
        x = x0 + jh * w_ - pad * jh + pad * (1 - jh)
        y = y0 + jv * h_ - pad * jv + pad * (1 - jv)
        artist = TextGrob(
            [label],
            [x],
            [y],
            hjust=[hjust],
            vjust=[vjust],
            rot=[angle],
            colours=[rgba],
            fontprops=[prop],
            lineheights=[1.2],
        )
        artist.set_clip_on(False)
        artist.set_zorder(zorder)
        ax.add_artist(artist)

    return KeyGlyph(draw, (2 * pad + width) / _CM, (2 * pad + height) / _CM)


def draw_key_label(data, params, size) -> KeyGlyph:
    """The key's ``label`` ("a" without one) in its rounded box, as
    ``GeomLabel`` draws it (``label.padding`` 0.25 lines, ``label.r``
    0.15 lines, the border in ``border.colour`` else its colour, none at
    ``linewidth`` 0); as wide and high as the text with its padding,
    rotated by its ``angle``."""
    from .geoms._textgrob import LabelGrob

    label = str(_get(data, "label", "a"))
    angle = _num(_get(data, "angle", 0.0))
    hjust = _just_value(_get(data, "hjust", 0.5))
    vjust = _just_value(_get(data, "vjust", 0.5))
    jh, jv = rotate_just(angle, hjust, vjust)
    colour, prop = _text_gp(data)
    text_colour = params.get("text.colour", params.get("text_colour"))
    border_colour = params.get("border.colour", params.get("border_colour"))
    padding = params.get("label.padding", params.get("label_padding")) or 0.25
    padding = (
        list(padding) * (4 // len(padding))
        if isinstance(padding, (list, tuple))
        else [float(padding)] * 4
    )
    radius = params.get("label.r", params.get("label_r")) or 0.15
    lwd = _num(_get(data, "linewidth", 0.25))
    border = (
        (0.0, 0.0, 0.0, 0.0)
        if lwd == 0
        else _colour(border_colour or _get(data, "colour", "black"))
    )
    fill = _alpha(_get(data, "fill", "white"), _get(data, "alpha"))
    lw = linewidth_points(lwd)
    lty = _get(data, "linetype", 1)
    w, h, descent = text_metrics(prop, label, 1.2)
    line = 12 * 1.2 / 72
    top = max(padding[0] * line, descent)
    bottom = max(padding[2] * line - descent, 0.0)
    tw = padding[3] * line + w + padding[1] * line
    th = top + h + descent + bottom
    rad = math.radians(angle)
    xs = np.array([0.0, 0.0, tw, tw])
    ys = np.array([0.0, th, th, 0.0])
    width = float(np.ptp(xs * math.cos(rad) - ys * math.sin(rad)))
    height = float(np.ptp(xs * math.sin(rad) + ys * math.cos(rad)))

    def draw(ax, x0, y0, w_, h_, zorder):
        from ..plot._util import lty_style

        artist = LabelGrob(
            [label],
            [x0 + jh * w_],
            [y0 + jv * h_],
            hjust=[hjust],
            vjust=[vjust],
            rot=[angle],
            text_colours=[_colour(text_colour or colour)],
            fontprops=[prop],
            lineheights=[1.2],
            padding=padding,
            r=radius,
            border_colours=[border],
            fills=[fill],
            linewidths=[lw],
            linestyles=[lty_style(lty, lw)],
        )
        artist.set_clip_on(False)
        artist.set_zorder(zorder)
        ax.add_artist(artist)

    return KeyGlyph(draw, width / _CM, height / _CM)


def draw_key_ridgeline(data, params, size) -> KeyGlyph:
    """ggridges' ``GeomRidgeline$draw_key``: the key less ``lwd = min(
    linewidth, min(size) / 4)`` mm each way, filled at its alpha, bordered
    in its colour and linetype, mitre joined; with ``quantile_lines`` a
    vertical line from 0.1 to 0.9 in the ``vline_`` aesthetics (else the
    key's), with ``jittered_points`` the ``point_`` aesthetics' point."""
    from matplotlib.lines import Line2D

    from ._glyph import point_style

    lwd = min(_num(_get(data, "linewidth", 0.5)), min(size) / 4)
    face = _alpha(_get(data, "fill"), _get(data, "alpha"))
    edge = _colour(_get(data, "colour"))
    lty = _get(data, "linetype", 1)
    lw = linewidth_points(lwd)
    inset = lwd / 25.4
    vline = None
    if params.get("quantile_lines"):
        vcolour = _get(data, "vline_colour", _ABSENT)
        if vcolour is _ABSENT:
            vcolour = _get(data, "vline_color", _get(data, "colour"))
        vwidth = _get(data, "vline_width", _get(data, "linewidth"))
        vline = (
            _colour(vcolour),
            linewidth_points(_num(vwidth)),
            _get(data, "vline_linetype", _get(data, "linetype")),
        )
    point = None
    if params.get("jittered_points"):
        pcolour = _get(data, "point_colour", _ABSENT)
        if pcolour is _ABSENT:
            pcolour = _get(data, "point_color", _get(data, "colour"))
        palpha = _get(data, "point_alpha", _get(data, "alpha"))
        point = point_style(
            _get(data, "point_shape"),
            pcolour,
            _get(data, "point_fill", _get(data, "fill")),
            None if _isna(palpha) else palpha,
            _num(_get(data, "point_size")),
            _num(_get(data, "point_stroke")),
        )

    def draw(ax, x0, y0, w, h, zorder):
        rw, rh = max(w - inset, 0.0), max(h - inset, 0.0)
        _rect(
            ax,
            x0 + (w - rw) / 2,
            y0 + (h - rh) / 2,
            rw,
            rh,
            face,
            edge,
            lw,
            lty,
            zorder,
        )
        if vline is not None:
            _line(
                ax,
                [x0 + w / 2] * 2,
                [y0 + 0.1 * h, y0 + 0.9 * h],
                vline[0],
                vline[1],
                vline[2],
                "butt",
                zorder,
            )
        if point is not None and point.get("marker"):
            ax.add_line(
                Line2D(
                    [x0 + w / 2],
                    [y0 + h / 2],
                    linestyle="",
                    clip_on=False,
                    zorder=zorder,
                    **point,
                )
            )

    return KeyGlyph(draw)


DRAW_KEYS: dict[str, Callable] = {
    "point": draw_key_point,
    "abline": draw_key_abline,
    "rect": draw_key_rect,
    "polygon": draw_key_polygon,
    "blank": draw_key_blank,
    "boxplot": draw_key_boxplot,
    "crossbar": draw_key_crossbar,
    "path": draw_key_path,
    "vpath": draw_key_vpath,
    "dotplot": draw_key_dotplot,
    "linerange": draw_key_linerange,
    "pointrange": draw_key_pointrange,
    "smooth": draw_key_smooth,
    "text": draw_key_text,
    "label": draw_key_label,
    "vline": draw_key_vline,
    "timeseries": draw_key_timeseries,
    "ridgeline": draw_key_ridgeline,
}


def set_key_size(key: KeyGlyph, linewidth, size, default) -> KeyGlyph:
    """ggplot2's ``set_key_size``: a glyph without both sizes takes ``(size
    + linewidth) / 10`` cm (a missing one 0) when the key has either,
    else ``default``."""
    if key.width is not None and key.height is not None:
        return key
    if size is not _ABSENT or linewidth is not _ABSENT:
        s = 0.0 if size is _ABSENT or _isna(size) else float(size)
        lw = 0.0 if linewidth is _ABSENT or _isna(linewidth) else float(linewidth)
        value = (s + lw) / 10
    else:
        value = None
    return KeyGlyph(
        key.draw,
        key.width
        if key.width is not None
        else (value if value is not None else default[0]),
        key.height
        if key.height is not None
        else (value if value is not None else default[1]),
    )


# -- the table --------------------------------------------------------------


@dataclass
class LegendTable:
    """A legend's gtable: ``widths`` left to right and ``heights`` top to
    bottom (the padding included), each key's cell and glyphs (``keys``:
    ``(row, col, glyphs, width, height, name)``, the key's own size for
    ``legend.key.justification``), each label's cell (``labels``: ``(row,
    col, text, name)``) and the title's columns and rows (half-open, None
    without a title). A key's and a label's ``name`` is its grob's in
    ``assemble_drawing``, ``key-<row>-<col>-bg`` (the key's ``legend.key``
    and the layers' glyphs) and ``label-<row>-<col>``, counted in the table
    before the title and the padding."""

    widths: list
    heights: list
    keys: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    title_cols: tuple | None = None
    title_rows: tuple | None = None

    @property
    def width(self) -> float:
        return float(sum(self.widths))

    @property
    def height(self) -> float:
        return float(sum(self.heights))

    def cell(self, cols, rows) -> tuple[float, float, float, float]:
        """Columns ``cols`` and rows ``rows`` (half-open) as ``(x0, y0, x1,
        y1)`` from the table's lower left corner, y up."""
        x0 = sum(self.widths[: cols[0]])
        x1 = sum(self.widths[: cols[1]])
        y1 = self.height - sum(self.heights[: rows[0]])
        y0 = self.height - sum(self.heights[: rows[1]])
        return (x0, y0, x1, y1)


def _key_glyphs(group, el, n: int | None = None) -> list:
    """``GuideLegend$build_decor``'s glyphs: for each of the first ``n``
    breaks (all of them by default), each layer's ``draw_key`` of its row
    of the key data (nothing where ``.draw`` says not) with
    ``set_key_size``, and the key's size, the largest of its glyphs' and
    the key size, in inches."""
    key_size = (el.key_width / _CM, el.key_height / _CM)
    out = []
    for i in range(len(group.levels) if n is None else n):
        glyphs = []
        for dec in group.decor:
            draw = dec.draw
            if isinstance(draw, bool):
                drawn = draw
            else:
                drawn = True if draw is None else bool(draw[i])
            if not drawn:
                glyphs.append(KeyGlyph(lambda *a: None, 0.0, 0.0))
                continue
            data = {k: v[i] for k, v in dec.data.items()}
            draw_key = dec.draw_key
            if not callable(draw_key):
                draw_key = DRAW_KEYS[draw_key]
            key = draw_key(data, dec.params, (key_size[0] * 10, key_size[1] * 10))
            glyphs.append(
                set_key_size(
                    key,
                    _get(data, "linewidth", _ABSENT),
                    _get(data, "size", _ABSENT),
                    key_size,
                )
            )
        width = max([g.width or 0.0 for g in glyphs] + [0.0, key_size[0]])
        height = max([g.height or 0.0 for g in glyphs] + [0.0, key_size[1]])
        out.append((glyphs, width * _CM, height * _CM))
    return out


def _matrix(values, nrow, ncol, byrow):
    """R's ``matrix(values, nrow, ncol, byrow)`` as rows of columns."""
    m = [[0.0] * ncol for _ in range(nrow)]
    for k, v in enumerate(values):
        if byrow:
            m[k // ncol][k % ncol] = v
        else:
            m[k % nrow][k // nrow] = v
    return m


def legend_table(group) -> LegendTable:
    """``GuideLegend$measure_grobs`` (each column as wide as its widest
    key and label, each row as high as its highest, the gaps between
    them), ``arrange_layout`` (each break's key and label cells, down the
    columns or ``legend.byrow`` along the rows), ``add_title`` (its row or
    column, and any width or height it lacks split by its justification)
    and ``gtable_add_padding`` (``legend.margin``)."""

    if group.kind == "bins":
        return bins_table(group)
    el = group.elements
    nrow, ncol = group.dims
    n = len(group.levels)
    keys = _key_glyphs(group, el)
    kw = _matrix([k[1] for k in keys] + [0.0] * (nrow * ncol - n), nrow, ncol, el.byrow)
    kh = _matrix([k[2] for k in keys] + [0.0] * (nrow * ncol - n), nrow, ncol, el.byrow)
    key_widths = [
        max(el.key_width, max(kw[r][c] for r in range(nrow))) for c in range(ncol)
    ]
    key_heights = [max(el.key_height, max(kh[r])) for r in range(nrow)]
    sizes = [title_extent(el.text, lab) for lab in group.labels]
    lw = _matrix(
        [s[0] for s in sizes] + [0.0] * (nrow * ncol - n), nrow, ncol, el.byrow
    )
    lh = _matrix(
        [s[1] for s in sizes] + [0.0] * (nrow * ncol - n), nrow, ncol, el.byrow
    )
    label_widths = [max(lw[r][c] for r in range(nrow)) for c in range(ncol)]
    label_heights = [max(lh[r]) for r in range(nrow)]

    pos = el.text_position
    widths: list = []
    for c in range(ncol):
        if pos == "left":
            widths += [label_widths[c], key_widths[c]]
        elif pos == "right":
            widths += [key_widths[c], label_widths[c]]
        else:
            widths += [max(label_widths[c], key_widths[c])]
        widths.append(el.spacing_x)
    widths = widths[:-1]
    heights: list = []
    for r in range(nrow):
        if pos == "top":
            heights += [label_heights[r], key_heights[r]]
        elif pos == "bottom":
            heights += [key_heights[r], label_heights[r]]
        else:
            heights += [max(label_heights[r], key_heights[r])]
        heights.append(el.spacing_y)
    heights = heights[:-1]

    cells = []
    for i in range(1, n + 1):
        if el.byrow:
            row, col = math.ceil(i / ncol), (i - 1) % ncol + 1
        else:
            row, col = (i - 1) % nrow + 1, math.ceil(i / nrow)
        key_row = row * 2 - 1 + {"top": row, "bottom": row - 1}.get(pos, 0)
        lab_row = key_row + {"top": -1, "bottom": 1}.get(pos, 0)
        key_col = col * 2 - 1 + {"left": col, "right": col - 1}.get(pos, 0)
        lab_col = key_col + {"left": -1, "right": 1}.get(pos, 0)
        cells.append((key_row - 1, key_col - 1, lab_row - 1, lab_col - 1))

    widths, heights, title_cols, title_rows, top, left = add_title(
        widths, heights, el.title, group.title, el.title_position
    )
    pt, pr, pb, pl = el.padding
    widths = [pl, *widths, pr]
    heights = [pt, *heights, pb]
    top += 1
    left += 1
    if title_cols is not None:
        title_cols = (title_cols[0] + 1, title_cols[1] + 1)
        title_rows = (title_rows[0] + 1, title_rows[1] + 1)
    table = LegendTable(widths, heights, title_cols=title_cols, title_rows=title_rows)
    for (glyphs, w, h), (kr, kc, lr, lc), label in zip(keys, cells, group.labels):
        table.keys.append(
            (kr + top, kc + left, glyphs, w, h, f"key-{kr + 1}-{kc + 1}-bg")
        )
        table.labels.append((lr + top, lc + left, label, f"label-{lr + 1}-{lc + 1}"))
    return table


# -- drawing ----------------------------------------------------------------


def _element_rect(ax, element, x0, y0, w, h, zorder):
    """``element_grob`` of an ``element_rect`` over ``(x0, y0, w, h)``."""
    from matplotlib.patches import Rectangle

    from ._util import element_rect_gp

    gp = element_rect_gp(element)
    if gp["facecolor"][3] == 0 and gp["edgecolor"][3] == 0:
        return
    ax.add_patch(Rectangle((x0, y0), w, h, **gp, clip_on=False, zorder=zorder))


def element_text_grob(
    ax,
    element,
    label,
    x0,
    y0,
    x1,
    y1,
    zorder,
    *,
    x=None,
    y=None,
    margin_x: bool = True,
    margin_y: bool = True,
    transform=None,
):
    """``element_grob`` of an ``element_text`` (:func:`text_grob`) added
    to ``ax`` unclipped at ``zorder``. Coordinates are inches in ``ax``'s
    data, or in ``transform``'s when given."""
    artist = text_grob(
        element, label, x0, y0, x1, y1, x=x, y=y, margin_x=margin_x, margin_y=margin_y
    )
    if artist is None:
        return None
    artist.set_clip_on(False)
    artist.set_zorder(zorder)
    if transform is not None:
        artist.set_transform(transform)
    ax.add_artist(artist)
    return artist


def text_grob(
    element,
    label,
    x0,
    y0,
    x1,
    y1,
    *,
    x=None,
    y=None,
    margin_x: bool = True,
    margin_y: bool = True,
    check_overlap: bool = False,
):
    """``element_grob`` of an ``element_text`` (``titleGrob``) over the
    cell ``(x0, y0, x1, y1)`` in inches: the label (or labels) at ``x``
    and ``y``, by default the cell's ``hjust`` and ``vjust`` turned by the
    angle (``rotate_just``), moved off the margins it has (``margin_x``,
    ``margin_y``), in its colour, font and angle, skipping overlaps with
    ``check_overlap``; None for no element or label."""
    from .geoms._textgrob import TextGrob

    if element is None or label is None:
        return None
    labels = [str(label)] if isinstance(label, str) else [str(v) for v in label]
    n = len(labels)
    if n == 0:
        return None
    angle = float(element.angle or 0.0)
    hjust = 0.5 if element.hjust is None else float(element.hjust)
    vjust = 0.5 if element.vjust is None else float(element.vjust)
    jh, jv = rotate_just(angle, hjust, vjust)
    m = [_margin(element, i) for i in range(4)]
    xs = np.full(n, x0 + jh * (x1 - x0)) if x is None else np.asarray(x, float)
    ys = np.full(n, y0 + jv * (y1 - y0)) if y is None else np.asarray(y, float)
    if margin_x:
        xs = xs - m[1] * jh + m[3] * (1 - jh)
    if margin_y:
        ys = ys - m[0] * jv + m[2] * (1 - jv)
    artist = TextGrob(
        labels,
        xs,
        ys,
        hjust=[hjust] * n,
        vjust=[vjust] * n,
        rot=[angle] * n,
        colours=[_colour(element.colour)] * n,
        fontprops=[text_font(element)] * n,
        lineheights=[float(element.lineheight or 0.9)] * n,
        check_overlap=check_overlap,
    )
    return artist


def draw_legend(ax, group, table: LegendTable | None = None) -> None:
    """Draw ``group``'s legend into ``ax``, whose extent is the table's:
    ``legend.background`` over the whole, the title in its cells, then
    each key (``legend.key`` and the layers' glyphs over the key's
    viewport, the cell or with ``legend.key.justification`` the key's own
    size justified in it) and each label. Each artist's gid is the name of
    the grob R draws it as (``background``, ``title``, ``label-<row>-<col>``,
    and in the key ``key-<row>-<col>-bg`` its ``legend.key``,
    ``.../key``, and its layers' glyphs, ``.../1``, ``.../2``...)."""
    if table is None:
        table = legend_table(group)
    if group.kind == "bins":
        draw_bins(ax, group, table)
        return
    el = group.elements
    ax.set_xlim(0, table.width)
    ax.set_ylim(0, table.height)
    ax.set_axis_off()
    ax.set_navigate(False)
    z = 1.0
    if el.background is not None:
        with _named(ax, "background"):
            _element_rect(ax, el.background, 0.0, 0.0, table.width, table.height, z)
    if table.title_cols is not None:
        x0, y0, x1, y1 = table.cell(table.title_cols, table.title_rows)
        with _named(ax, "title"):
            element_text_grob(ax, el.title, group.title, x0, y0, x1, y1, z)
    for row, col, glyphs, w, h, name in table.keys:
        x0, y0, x1, y1 = table.cell((col, col + 1), (row, row + 1))
        if el.key_just is not None:
            hj, vj = el.key_just
            kx0 = x0 + hj * ((x1 - x0) - w)
            ky0 = y0 + vj * ((y1 - y0) - h)
            x0, y0, x1, y1 = kx0, ky0, kx0 + w, ky0 + h
        if el.key is not None:
            with _named(ax, f"{name}/key"):
                _element_rect(ax, el.key, x0, y0, x1 - x0, y1 - y0, z)
        for j, glyph in enumerate(glyphs, start=1):
            with _named(ax, f"{name}/{j}"):
                glyph.draw(ax, x0, y0, x1 - x0, y1 - y0, z)
    for row, col, label, name in table.labels:
        x0, y0, x1, y1 = table.cell((col, col + 1), (row, row + 1))
        with _named(ax, name):
            element_text_grob(ax, el.text, label, x0, y0, x1, y1, z)


@dataclass
class BinsTable:
    """A bins guide's gtable (``GuideBins``): ``widths`` left to right and
    ``heights`` top to bottom (the padding included); the cell of its keys
    (``key_col``, ``key_row``), the axis and the ticks, and the cell of its
    labels (``label_col``, ``label_row``; the grob named ``label_name``);
    each key's glyphs and own size (``keys``: ``(glyphs, width, height)``)
    and the size every key's cell has (``key_width``, ``key_height``, the
    largest key's); the labels as drawn (an unshown limit's blank); the
    title's columns and rows (half-open, None without a title)."""

    widths: list
    heights: list
    key_col: int
    key_row: int
    label_col: int
    label_row: int
    keys: list
    key_width: float
    key_height: float
    labels: list
    title_cols: tuple | None = None
    title_rows: tuple | None = None
    label_name: str = ""

    @property
    def width(self) -> float:
        return float(sum(self.widths))

    @property
    def height(self) -> float:
        return float(sum(self.heights))

    def cell(self, cols, rows) -> tuple[float, float, float, float]:
        """Columns ``cols`` and rows ``rows`` (half-open) as ``(x0, y0, x1,
        y1)`` from the table's lower left corner, y up."""
        x0 = sum(self.widths[: cols[0]])
        x1 = sum(self.widths[: cols[1]])
        y1 = self.height - sum(self.heights[: rows[0]])
        y0 = self.height - sum(self.heights[: rows[1]])
        return (x0, y0, x1, y1)


def bins_table(group) -> BinsTable:
    """``GuideBins$build_decor`` (a key per bin, each cell as large as the
    largest key, down one column or along one row) and ``measure_grobs``
    (the keys' extent as the one key of ``GuideLegend$measure_grobs``,
    the labels' ``titleGrob`` beside or below them, with margins across
    the keys and its extent along them a null unit), then
    ``arrange_layout``, ``add_title`` and ``gtable_add_padding``. The
    labels are ``build_labels``': the first and last blank unless their
    limit is shown."""
    el = group.elements
    vertical = group.direction == "vertical"
    nkeys = len(group.levels) - 1
    keys = _key_glyphs(group, el, nkeys)
    kw = max([k[1] for k in keys] + [el.key_width])
    kh = max([k[2] for k in keys] + [el.key_height])
    keys_w = kw if vertical else nkeys * kw
    keys_h = nkeys * kh if vertical else kh
    labels = list(group.labels)
    if labels:
        for i, shown in zip((0, len(labels) - 1), group.show_limits, strict=True):
            if not shown:
                labels[i] = ""
    label_w, label_h = title_extent(
        el.text, labels or None, margin_x=vertical, margin_y=not vertical
    )
    tp = el.text_position
    if tp == "left":
        widths, key_col = [label_w, keys_w], 1
    elif tp == "right":
        widths, key_col = [keys_w, label_w], 0
    else:
        widths, key_col = [max(label_w, keys_w)], 0
    if tp == "top":
        heights, key_row = [label_h, keys_h], 1
    elif tp == "bottom":
        heights, key_row = [keys_h, label_h], 0
    else:
        heights, key_row = [max(label_h, keys_h)], 0
    label_col = key_col + {"left": -1, "right": 1}.get(tp, 0)
    label_row = key_row + {"top": -1, "bottom": 1}.get(tp, 0)
    widths, heights, title_cols, title_rows, top, left = add_title(
        widths, heights, el.title, group.title, el.title_position
    )
    pt, pr, pb, pl = el.padding
    widths = [pl, *widths, pr]
    heights = [pt, *heights, pb]
    if title_cols is not None:
        title_cols = (title_cols[0] + 1, title_cols[1] + 1)
        title_rows = (title_rows[0] + 1, title_rows[1] + 1)
    return BinsTable(
        widths=widths,
        heights=heights,
        key_col=key_col + left + 1,
        key_row=key_row + top + 1,
        label_col=label_col + left + 1,
        label_row=label_row + top + 1,
        keys=keys,
        key_width=kw,
        key_height=kh,
        labels=labels,
        title_cols=title_cols,
        title_rows=title_rows,
        label_name=f"label-{label_row + 1}-{label_col + 1}",
    )


def draw_bins(ax, group, table: BinsTable) -> None:
    """Draw a bins guide into ``ax``, whose extent is its table's, as
    ``GuideLegend$assemble_drawing`` stacks ``GuideBins``' grobs:
    ``legend.background`` over the whole; in the keys' cell each key
    (``legend.key`` and the layers' glyphs over its own size, justified
    by ``legend.key.justification`` in its cell), the first bin at the top
    or left; the axis (``legend.axis.line``) along the side of the labels;
    the ticks (``legend.ticks``) at the bins' edges, inward from that side
    by ``legend.ticks.length``, an unshown limit's left out; the labels at
    the edges (``legend.text``, its margin facing the keys); the title."""
    el = group.elements
    vertical = group.direction == "vertical"
    ax.set_xlim(0, table.width)
    ax.set_ylim(0, table.height)
    ax.set_axis_off()
    ax.set_navigate(False)
    z = 1.0
    if el.background is not None:
        with _named(ax, "background"):
            _element_rect(ax, el.background, 0.0, 0.0, table.width, table.height, z)
    cx0, cy0, cx1, cy1 = table.cell(
        (table.key_col, table.key_col + 1), (table.key_row, table.key_row + 1)
    )
    kw, kh = table.key_width, table.key_height
    for i, (glyphs, w, h) in enumerate(table.keys):
        if vertical:
            x0, y1 = cx0, cy1 - i * kh
            x1, y0 = x0 + kw, y1 - kh
        else:
            x0, y0 = cx0 + i * kw, cy0
            x1, y1 = x0 + kw, y0 + kh
        if el.key_just is not None:
            hj, vj = el.key_just
            x0, y0 = x0 + hj * ((x1 - x0) - w), y0 + vj * ((y1 - y0) - h)
            x1, y1 = x0 + w, y0 + h
        name = f"keys/key {i + 1} bg"
        if el.key is not None:
            with _named(ax, f"{name}/key"):
                _element_rect(ax, el.key, x0, y0, x1 - x0, y1 - y0, z)
        for j, glyph in enumerate(glyphs, start=1):
            with _named(ax, f"{name}/{j}"):
                glyph.draw(ax, x0, y0, x1 - x0, y1 - y0, z)
    tp = el.text_position
    side_x = {"left": cx0, "right": cx1}.get(tp)
    side_y = {"bottom": cy0, "top": cy1}.get(tp)
    if el.axis_line is not None:
        if side_x is not None:
            xs, ys = [side_x, side_x], [cy0, cy1]
        else:
            xs, ys = [cx0, cx1], [side_y, side_y]
        with _named(ax, "axis_line"):
            _axis_polyline(ax, el.axis_line, [(xs, ys)], z)
    values = [1 - v for v in group.values] if vertical else list(group.values)
    n = len(values)
    if el.ticks is not None and n:
        hidden = {0: not group.show_limits[0], n - 1: not group.show_limits[1]}
        lengths = el.ticks_length or (
            0.2 * ((cx1 - cx0) if side_x is not None else (cy1 - cy0)),
        )
        segments = []
        for k, v in enumerate(values):
            if hidden.get(k):
                continue
            length = lengths[k % len(lengths)]
            if side_x is not None:
                inward = -1.0 if tp == "right" else 1.0
                y = cy0 + v * (cy1 - cy0)
                segments.append(([side_x + inward * length, side_x], [y, y]))
            else:
                inward = -1.0 if tp == "top" else 1.0
                x = cx0 + v * (cx1 - cx0)
                segments.append(([x, x], [side_y + inward * length, side_y]))
        with _named(ax, "ticks"):
            _axis_polyline(ax, el.ticks, segments, z)
    x0, y0, x1, y1 = table.cell(
        (table.label_col, table.label_col + 1), (table.label_row, table.label_row + 1)
    )
    if table.labels:
        if vertical:
            places = {"y": [y0 + v * (y1 - y0) for v in values]}
        else:
            places = {"x": [x0 + v * (x1 - x0) for v in values]}
        with _named(ax, table.label_name):
            element_text_grob(
                ax,
                el.text,
                table.labels,
                x0,
                y0,
                x1,
                y1,
                z,
                margin_x=vertical,
                margin_y=not vertical,
                **places,
            )
    if table.title_cols is not None:
        x0, y0, x1, y1 = table.cell(table.title_cols, table.title_rows)
        with _named(ax, "title"):
            element_text_grob(ax, el.title, group.title, x0, y0, x1, y1, z)


def _axis_polyline(ax, element, segments, zorder) -> None:
    """``element_grob`` of an ``element_line`` as a polyline per segment
    (``(xs, ys)`` in inches), with the element's arrow."""
    from matplotlib.collections import LineCollection

    from ._util import element_line_gp

    gp = element_line_gp(element)
    ax.add_collection(
        LineCollection(
            [list(zip(xs, ys, strict=True)) for xs, ys in segments],
            colors=[gp["color"]],
            linewidths=[gp["linewidth"]],
            linestyles=[gp["linestyle"]],
            capstyle=gp["capstyle"],
            joinstyle=gp["joinstyle"],
            clip_on=False,
            zorder=zorder,
        )
    )


@contextmanager
def _named(ax, name: str):
    """The artists added to ``ax`` within get ``name`` as their gid."""
    before = {id(a) for a in ax.get_children()}
    yield
    for artist in ax.get_children():
        if id(artist) not in before:
            artist.set_gid(name)

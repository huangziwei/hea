"""``PlotBlock`` — a single ggplot's margin-aware layout container.

Each leaf ``ggplot`` produces a block that knows the inch-size of its
four margins (left/right/top/bottom). The panel area is whatever's left
after the margins. Composition (``PlotGrid``) takes max margins per side
across siblings sharing a row or column so panels align.

This file owns the rendering pipeline for the block:

* ``measure_block`` — pure measurement; returns size info, no axes.
* ``render_block`` — given a measured block and a target gridspec cell,
  allocate axes, render the data, apply scales/theme/coords/guides.

The block uses a 3×3 inner gridspec — left margin, panel, right margin
across; top margin, panel row, bottom margin down. The panel cell
contains a single ``Axes`` (or a facet sub-gridspec). Margins are
absolute inches; ``width_ratios``/``height_ratios`` carry those numbers
so matplotlib allocates space proportionally even when the parent
``subplotspec`` allocation differs from the sum.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from . import _measure as M
from .build import drawable_data

# matplotlib's polar axes draw their own ticks and labels; their room is
# estimated from matplotlib's tick length and pads (3.5 pt) and label pad
# (4 pt)
_POLAR_TICK_PAD_IN = 0.05 + 0.05 + 0.02
_POLAR_PANEL_PAD_IN = 0.05
_POLAR_LABEL_PAD_IN = 0.06
_POLAR_XTICK_IN = (
    M.text_size_in("0", fontsize=M.AXIS_TEXT_SIZE_PT)[1] + _POLAR_TICK_PAD_IN
)


@dataclass
class PlotBlock:
    """Measured + (after render) realized layout for one leaf plot.

    The four ``margin_*_in`` fields are the OUTER margins around the panel
    cell — anything outside the data area that the plot needs (tick text,
    axis labels, title, caption, colorbar, legend). Composition takes
    ``max(siblings.margin_X)`` per side so panels align. The panel itself
    is flexible: it consumes whatever's left of the cell allocation.
    """

    plot: object
    build_output: object

    margin_left_in: float = 0.0
    margin_right_in: float = 0.0
    margin_top_in: float = 0.0
    margin_bottom_in: float = 0.0

    # by side: the guide box and ``legend.box.spacing``
    guides_in: dict = field(default_factory=dict)
    # by side: what lies between the panels and the guide box (the axes,
    # the strips and the axis title)
    inner_in: dict = field(default_factory=dict)
    # by side: the outer axes' band (each the widest of the panels' axes
    # on that edge) and the strips outside the panels
    axis_in: dict = field(default_factory=dict)
    strips_in: dict = field(default_factory=dict)
    # ``plot.margin``, by side
    plot_margin_in: dict = field(default_factory=dict)
    # the tag's row and column inside ``plot.margin`` (``table_add_tag``),
    # by side
    tag_in: dict = field(default_factory=dict)

    panel_grid_rows: int = 1
    panel_grid_cols: int = 1
    # a facet_wrap/facet_grid table of panels with strips, even of one panel
    faceted: bool = False
    # the panels' height over width (:func:`panel_aspect`), None when free
    aspect: float | None = None

    panel_axes: list = field(default_factory=list)

    figure: object | None = None
    # the table's extent in figure fraction (left, bottom, right, top):
    # the whole figure, or less when the panels' aspect is fixed
    table_bbox: tuple = (0.0, 0.0, 1.0, 1.0)

    @property
    def n_panels(self) -> int:
        return self.panel_grid_rows * self.panel_grid_cols

    @property
    def outer_margin_top_in(self) -> float:
        return self.margin_top_in

    @property
    def outer_margin_bottom_in(self) -> float:
        return self.margin_bottom_in

    @property
    def outer_margin_left_in(self) -> float:
        return self.margin_left_in

    @property
    def outer_margin_right_in(self) -> float:
        return self.margin_right_in


def measure_block(plot, build_output) -> PlotBlock:
    """The plot's table about its panels, by side in inches, as
    ``ggplot_gtable`` builds it outward from the panel table: the axes
    (:func:`axis_bands`) and the strips outside the panels, the axis titles
    (``Facet$draw_labels``), the guide box with ``legend.box.spacing``, the
    title and subtitle rows above and the caption row below, the tag's
    row and column (``table_add_tag``), and ``plot.margin`` round it all.
    Pure: no matplotlib state."""
    from .render import _is_coord_polar, tag_margins, title_row_height

    theme = plot.theme
    labels = plot.labels or {}
    layout = build_output.layout
    faceted = is_faceted(plot)
    strips = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    if faceted:
        from .facets.facet import layout_dims
        from .render import strip_extents

        nrow, ncol = layout_dims(layout)
        strips.update(strip_extents(theme, plot.facet, layout))
    else:
        nrow, ncol = 1, 1
    if _is_coord_polar(plot.coordinates):
        axes, titles = _polar_bands(plot, build_output)
    else:
        axes = axis_bands(plot, build_output)
        titles = axis_title_bands(plot, build_output)
    inner = {side: axes[side] + strips[side] + titles[side] for side in strips}
    guide_ext = _measure_guide_extents(plot, build_output)
    margin = plot_margin_in(theme)
    top_titles = title_row_height(
        theme, "plot.title", labels.get("title")
    ) + title_row_height(theme, "plot.subtitle", labels.get("subtitle"))
    caption = title_row_height(theme, "plot.caption", labels.get("caption"))
    tag = tag_margins(plot)

    return PlotBlock(
        plot=plot,
        build_output=build_output,
        margin_left_in=margin["left"] + tag["left"] + guide_ext["left"] + inner["left"],
        margin_right_in=margin["right"]
        + tag["right"]
        + guide_ext["right"]
        + inner["right"],
        margin_top_in=margin["top"]
        + tag["top"]
        + top_titles
        + guide_ext["top"]
        + inner["top"],
        margin_bottom_in=margin["bottom"]
        + tag["bottom"]
        + caption
        + guide_ext["bottom"]
        + inner["bottom"],
        guides_in=guide_ext,
        inner_in=inner,
        axis_in=axes,
        strips_in=strips,
        plot_margin_in=margin,
        tag_in=tag,
        panel_grid_rows=nrow,
        panel_grid_cols=ncol,
        faceted=faceted,
        aspect=panel_aspect(plot, build_output),
    )


def plot_margin_in(theme) -> dict:
    """``plot.margin`` by side in inches (``gtable_add_padding``)."""
    margin = theme.get("plot.margin")
    sides = ("top", "right", "bottom", "left")
    if margin is None:
        return dict.fromkeys(sides, 0.0)
    return {side: float(margin.inches(i)) for i, side in enumerate(sides)}


def axis_bands(plot, build_output) -> dict:
    """By side, the band of the panel table's outer axes: the widest of
    the axes on that edge of the table (``measure_axes`` of the edge
    panels: the lowest row's bottom axes, the first column's left ones,
    ...), each as :func:`panel_axis_extents` measures it."""
    layout = build_output.layout
    out = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    if layout is None or not is_faceted(plot):
        sizes = panel_axis_extents(plot, build_output, 1, dict.fromkeys(out, True))
        return {side: sizes[side] for side in out}
    rows = list(layout.iter_rows(named=True))
    edge = {
        "top": min(r["ROW"] for r in rows),
        "bottom": max(r["ROW"] for r in rows),
        "left": min(r["COL"] for r in rows),
        "right": max(r["COL"] for r in rows),
    }
    for row in rows:
        sides = [
            side
            for side in out
            if row["ROW" if side in ("top", "bottom") else "COL"] == edge[side]
        ]
        if not sides:
            continue
        sizes = panel_axis_extents(
            plot, build_output, row["PANEL"], dict.fromkeys(out, True)
        )
        for side in sides:
            out[side] = max(out[side], sizes[side])
    return out


def axis_title_bands(plot, build_output) -> dict:
    """By side, the axis title's row or column
    (:func:`~._guide_axis.axis_title_size` of ``axis.title.<axis>.<side>``)."""
    from ._guide_axis import axis_title_size
    from .render import axis_guides, axis_title_texts

    out = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    guides = axis_guides(plot, build_output)
    for side, (axis, label) in axis_title_texts(plot, build_output, guides).items():
        element = plot.theme.get(f"axis.title.{axis}.{side}")
        out[side] = axis_title_size(element, axis, label)
    return out


def _polar_bands(plot, build_output) -> tuple[dict, dict]:
    """The room matplotlib's polar axes take below and beside the panel:
    the bottom axis's labels at one line of ``axis.text`` size, the left
    one's at its widest label (:func:`_polar_labels_width`), each with
    matplotlib's tick pads; the titles at their text sizes with
    matplotlib's label pad."""
    from .render import _default_labels

    axes = {"top": 0.0, "bottom": _POLAR_XTICK_IN + _POLAR_PANEL_PAD_IN}
    axes["left"] = _polar_labels_width(build_output) + _POLAR_PANEL_PAD_IN
    axes["right"] = 0.0
    titles = {"top": 0.0, "right": 0.0}
    xlabel, ylabel = _default_labels(plot, build_output)
    height = M.text_size_in(xlabel, fontsize=M.AXIS_TITLE_SIZE_PT)[1]
    width = M.text_size_in(ylabel, fontsize=M.AXIS_TITLE_SIZE_PT, rotation=90.0)[0]
    titles["bottom"] = height + _POLAR_LABEL_PAD_IN if height > 0 else 0.0
    titles["left"] = width + _POLAR_LABEL_PAD_IN if width > 0 else 0.0
    return axes, titles


def _polar_labels_width(build_output) -> float:
    """The widest of the polar r axis's labels, with matplotlib's tick
    pads."""
    scales = getattr(build_output, "scales", None)
    labels = _scale_tick_labels(scales.get("y")) if scales is not None else None
    if not labels:
        labels = ["00000"]
    return M.max_label_width_in(labels, fontsize=M.AXIS_TEXT_SIZE_PT) + (
        _POLAR_TICK_PAD_IN
    )


def _scale_tick_labels(scale) -> list[str] | None:
    """The tick labels ``scale``'s axis draws: an ordinal scale's labels,
    a continuous scale's at its breaks in its view range; None when it
    has none to give."""
    from .scales.continuous import ScaleContinuous
    from .scales.ordinal import ScaleOrdinal

    if scale is None:
        return None

    if isinstance(scale, ScaleOrdinal):
        if scale.is_empty():
            return None
        return scale.axis_labels()

    if isinstance(scale, ScaleContinuous):
        if scale.range_ is None:
            return None
        if scale.breaks is None:
            return []
        try:
            _, labels = scale._view_breaks(scale.view_range())
        except Exception:  # noqa: BLE001
            return None
        return labels or None

    return None


def _measure_guide_extents(plot, build_output) -> dict:
    """By side, the room the guide box placed there takes from the panels
    outward: ``legend.box.spacing``, then the box (:func:`_guide_boxes`)."""
    out = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    for side, box in _guide_boxes(plot, build_output).items():
        if side == "inside":
            continue
        out[side] = box["spacing"] + (
            box["width"] if side in ("left", "right") else box["height"]
        )
    return out


def _guide_boxes(plot, build_output) -> dict:
    """The plot's guides by position (a side, or ``"inside"`` the panels),
    each position's packed by :func:`package_box`, in their
    ``{order}_{hash}`` order."""
    from .theme import plot_theme

    if build_output.guide_boxes is not None:
        return build_output.guide_boxes
    theme_ = plot_theme(plot._theme)
    by_side: dict = {}
    if theme_.elements.get("legend.position") != "none":
        for entry in guide_entries(plot, build_output):
            obj = entry[2]
            side = obj.position if obj.position in _POSITIONS else "right"
            by_side.setdefault(side, []).append(entry)
    build_output.guide_boxes = {
        side: package_box(entries, side, theme_) for side, entries in by_side.items()
    }
    return build_output.guide_boxes


def guide_entries(plot, build_output) -> list:
    """The plot's colourbars (:func:`~.guides.colourbar_table`) and legends
    (:func:`~._guide_legend.legend_table`) as ``(kind, index, guide,
    table)``, in ``Guides$merge``'s order of their ``{order}_{hash}``
    keys."""
    from ._guide_legend import legend_table
    from .guides import (
        build_colorbar_specs,
        build_legend_groups,
        colourbar_table,
        guide_sort_key,
    )

    entries = [
        (
            guide_sort_key(spec.order, spec.hash),
            "colourbar",
            i,
            spec,
            colourbar_table(spec),
        )
        for i, spec in enumerate(build_colorbar_specs(plot, build_output))
    ]
    entries += [
        (guide_sort_key(gr.order, gr.hash), "legend", i, gr, legend_table(gr))
        for i, gr in enumerate(build_legend_groups(plot, build_output))
    ]
    entries.sort(key=lambda e: e[0])
    return [e[1:] for e in entries]


_POSITIONS = ("top", "right", "bottom", "left", "inside")


def package_box(entries, side: str, theme_) -> dict:
    """``Guides$package_box``: the guides one above another
    ``legend.spacing.y`` apart and justified by ``legend.box.just`` (left),
    or with ``legend.box = "horizontal"`` (the default at the top and
    bottom) side by side ``legend.spacing.x`` apart (top-justified);
    ``legend.box.margin`` around them. The box has its guides (``(kind,
    index, guide, table)``), their ``offsets`` (inches right and down from
    its upper left corner), its gtable's ``widths`` and ``heights`` (the
    margin, the guides' and the spacing between them) and their sums
    ``width`` and ``height``, ``legend.box.spacing``, its justification
    ``legend.justification.<side>`` (``just``) and the point of its area
    it is justified at (``anchor``: the justification, or inside the
    panels ``legend.position.inside`` when set), and
    ``legend.box.background`` (None when blank)."""
    from .theme import calc_element, is_theme_element

    default = "horizontal" if side in ("top", "bottom") else "vertical"
    layout = theme_.elements.get("legend.box") or default
    just = theme_.elements.get("legend.box.just") or (
        ("left", "top") if layout == "vertical" else ("center", "top")
    )
    box_xjust, box_yjust = _legend_just(just)
    margin = calc_element("legend.box.margin", theme_)
    mt, mr, mb, ml = (
        (margin.inches(k) for k in range(4)) if margin is not None else (0.0,) * 4
    )
    tables = [t for _, _, _, t in entries]
    offsets = []
    if layout == "horizontal":
        gap = calc_element("legend.spacing.x", theme_).inches(0)
        total = max(t.height for t in tables)
        x = 0.0
        for t in tables:
            offsets.append((ml + x, mt + (1 - box_yjust) * (total - t.height)))
            x += t.width + gap
        inner = [w for t in tables for w in (t.width, gap)][:-1]
        widths, heights = [ml, *inner, mr], [mt, total, mb]
    else:
        gap = calc_element("legend.spacing.y", theme_).inches(0)
        total = max(t.width for t in tables)
        y = 0.0
        for t in tables:
            offsets.append((ml + box_xjust * (total - t.width), mt + y))
            y += t.height + gap
        inner = [h for t in tables for h in (t.height, gap)][:-1]
        widths, heights = [ml, total, mr], [mt, *inner, mb]
    background = calc_element("legend.box.background", theme_)
    just = _legend_just(calc_element(f"legend.justification.{side}", theme_))
    anchor = just
    inside = theme_.elements.get("legend.position.inside")
    if side == "inside" and inside is not None:
        anchor = (float(inside[0]), float(inside[1]))
    return {
        "guides": list(entries),
        "offsets": offsets,
        "widths": widths,
        "heights": heights,
        "width": sum(widths),
        "height": sum(heights),
        "spacing": calc_element("legend.box.spacing", theme_).inches(0),
        "just": just,
        "anchor": anchor,
        "background": background if is_theme_element(background, "rect") else None,
    }


def _legend_just(just) -> tuple[float, float]:
    """grid's ``valid.just``: a justification as ``(hjust, vjust)``."""
    names = {
        "left": 0.0,
        "right": 1.0,
        "bottom": 0.0,
        "top": 1.0,
        "centre": 0.5,
        "center": 0.5,
    }
    if just is None:
        return (0.5, 0.5)
    if isinstance(just, str):
        just = [just]
    just = list(just)
    if len(just) == 1:
        j = just[0]
        if isinstance(j, str):
            if j in ("left", "right"):
                return (names[j], 0.5)
            if j in ("top", "bottom"):
                return (0.5, names[j])
            return (0.5, 0.5)
        return (float(j), 0.5)
    h, v = just[0], just[1]
    return (
        names.get(h, 0.5) if isinstance(h, str) else float(h),
        names.get(v, 0.5) if isinstance(v, str) else float(v),
    )


def panel_aspect(plot, build_output) -> float | None:
    """The panels' height over width as the facet's ``draw_panels`` gives
    ``init_gtable`` its ``aspect_ratio``: the theme's ``aspect.ratio``,
    else the coord's ``aspect`` of the first panel's ranges; None leaves
    them free. Under a facet, the theme's ratio with a free space is
    ggplot2's error, and a coord that is not free gives its ``ratio`` to
    panels free in both spaces and is an error with free scales."""
    from ._util import snakeize
    from .facets.null import FacetNull
    from .render import _panel_ranges

    coord, facet = plot.coordinates, plot.facet
    aspect = plot.theme.get("aspect.ratio")
    if not isinstance(facet, FacetNull):
        free = getattr(facet, "free", None) or {"x": False, "y": False}
        space = getattr(facet, "space_free", None) or {"x": False, "y": False}
        if aspect is not None and (space["x"] or space["y"]):
            raise ValueError("Free scales cannot be mixed with a fixed aspect ratio.")
        if not coord.is_free():
            ratio = getattr(coord, "ratio", None)
            if space["x"] and space["y"]:
                aspect = aspect if aspect is not None else ratio
            elif free["x"] or free["y"]:
                msg = (
                    f"`{snakeize(type(facet).__name__)}()` can't use free scales "
                    f"with `{snakeize(type(coord).__name__)}()`"
                )
                if ratio is not None:
                    msg += " with a fixed `ratio` argument"
                raise ValueError(msg + ".")
    if aspect is None:
        aspect = coord.aspect(_panel_ranges(plot, build_output, 1))
    return None if aspect is None else abs(float(aspect))


def _theme_inches(theme, name: str) -> float:
    """A theme length (a unit, or a bare number of points) in inches."""
    from ._unit import is_unit

    value = theme.get(name)
    if value is None:
        return 0.0
    if is_unit(value):
        return value.inches(0)
    return float(value) / 72.27


def panel_axis_extents(plot, build_output, panel_id, draw_labels: dict) -> dict:
    """By side, the size across it of panel ``panel_id``'s axis there
    (``GuideAxis$measure_grobs``, :func:`~._guide_axis.axis_extent`): the
    primary axis of each direction on its side and a secondary axis on
    its own, each with its guide, its labels (the scale's in the panel's
    range, the secondary axis's own) and the theme's elements for its
    side; nothing where no guide is drawn. ``draw_labels`` says, by side,
    whether the axis there keeps its labels (``censor_labels``)."""
    from ._guide_axis import axis_extent, axis_spec
    from .guides import resolve_guide
    from .render import _is_coord_flip, _panel_scale, axis_guides

    flipped = _is_coord_flip(plot.coordinates)
    guides = axis_guides(plot, build_output, panel_id)
    scales = getattr(plot, "scales", None)
    out = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    for axis in ("x", "y"):
        side, drawn = guides[axis]
        aes = ("y" if axis == "x" else "x") if flipped else axis
        if drawn:
            guide = resolve_guide(
                plot, axis, scales.get(aes) if scales is not None else None
            )
            spec = axis_spec(plot.theme, axis, side, guide)
            labels = _scale_tick_labels(_panel_scale(build_output, panel_id, aes))
            out[side] = axis_extent(spec, labels, draw_labels=draw_labels[side])
        sec = guides.get(f"{axis}.sec")
        if sec is not None and sec.drawn:
            spec = axis_spec(plot.theme, axis, sec.side, sec.guide)
            out[sec.side] = axis_extent(
                spec, sec.labels, draw_labels=draw_labels[sec.side]
            )
    return out


def _censored_labels(layout, axis_labels: dict) -> dict:
    """``censor_labels``: by panel, whether the axis on each side keeps
    its labels: all do, except that without ``axis_labels`` ``x`` only
    the lowest panel of each column labels its bottom axis and the
    highest its top one, and without ``y`` only the rightmost panel of
    each row its right axis and the leftmost its left one."""
    rows = list(layout.iter_rows(named=True))
    out = {
        row["PANEL"]: {"top": True, "bottom": True, "left": True, "right": True}
        for row in rows
    }
    for flag, across, along, low, high in (
        ("x", "COL", "ROW", "top", "bottom"),
        ("y", "ROW", "COL", "left", "right"),
    ):
        if axis_labels.get(flag, True):
            continue
        for row in rows:
            peers = [o[along] for o in rows if o[across] == row[across]]
            if row[along] != max(peers):
                out[row["PANEL"]][high] = False
            if row[along] != min(peers):
                out[row["PANEL"]][low] = False
    return out


def facet_gaps(plot, build_output) -> tuple[list, list]:
    """The facet table's widths between its panel columns and heights
    between its panel rows, in inches, as ``Facet$init_gtable``,
    ``attach_axes`` and ``attach_strips`` weave them: ``panel.spacing.x``
    (``.y``); the axes of the panels on either side, where the facet
    draws interior axes (``weave_axes``: facet_wrap's with free scales or
    ``axes``, facet_grid's with ``axes``), each column's the widest and
    each row's the tallest of its panels', an axis facing an empty cell
    not counted (``measure_axes``); and facet_wrap's strips on the
    panels' sides facing the gap, the thickest of the row's (column's),
    with ``strip.switch.pad.wrap`` beside a strip placed outside the
    axes in a row (column) that draws axes on that side."""
    from .facets.facet import layout_dims
    from .facets.grid import FacetGrid
    from .facets.wrap import FacetWrap

    facet, layout, theme = plot.facet, build_output.layout, plot.theme
    nrow, ncol = layout_dims(layout)
    gap_w = [_theme_inches(theme, "panel.spacing.x")] * (ncol - 1)
    gap_h = [_theme_inches(theme, "panel.spacing.y")] * (nrow - 1)
    if layout is None or not isinstance(facet, (FacetWrap, FacetGrid)):
        return gap_w, gap_h

    rows = list(layout.iter_rows(named=True))
    cells = {(row["ROW"] - 1, row["COL"] - 1): row for row in rows}
    draw_axes = getattr(facet, "draw_axes", None) or {"x": False, "y": False}
    wrap = isinstance(facet, FacetWrap)
    if wrap:
        interior = {k: facet.free[k] or draw_axes[k] for k in ("x", "y")}
    else:
        interior = {k: bool(draw_axes[k]) for k in ("x", "y")}

    axes, axis_size = _interior_axes(plot, build_output, cells, interior)

    def has_axes(side: str, r: int, c: int) -> bool:
        return (r, c) in cells and axes.get((r, c), {}).get(side, 0.0) > 0

    strip_side = facet.strip_position if wrap else None
    strip: dict = {}
    if wrap:
        from .render import strip_layer_sizes

        size = strip_layer_sizes(theme, facet, layout).get(strip_side, 0.0)
        for cell, row in cells.items():
            strip[cell] = size * len(
                facet.panel_labels(row, layout).get(strip_side, [])
            )
    placement = theme.get(
        "strip.placement.x" if strip_side in ("top", "bottom") else "strip.placement.y"
    )
    outside = (placement or "inside") != "inside"
    pad = _theme_inches(theme, "strip.switch.pad.wrap")

    def strip_extent(side: str, index: int, along_rows: bool) -> float:
        if side != strip_side:
            return 0.0
        span = range(ncol) if along_rows else range(nrow)
        keys = [(index, k) if along_rows else (k, index) for k in span]
        size = max((strip.get(key, 0.0) for key in keys), default=0.0)
        if outside and any(has_axes(side, *key) for key in keys):
            size += pad
        return size

    for r in range(nrow - 1):
        gap_h[r] += max((axis_size("bottom", r, c) for c in range(ncol)), default=0.0)
        gap_h[r] += max((axis_size("top", r + 1, c) for c in range(ncol)), default=0.0)
        gap_h[r] += strip_extent("bottom", r, True) + strip_extent("top", r + 1, True)
    for c in range(ncol - 1):
        gap_w[c] += max((axis_size("right", r, c) for r in range(nrow)), default=0.0)
        gap_w[c] += max((axis_size("left", r, c + 1) for r in range(nrow)), default=0.0)
        gap_w[c] += strip_extent("right", c, False) + strip_extent("left", c + 1, False)
    return gap_w, gap_h


def _interior_axes(plot, build_output, cells: dict, interior: dict):
    """The facet's panels' axis sizes by cell (:func:`panel_axis_extents`,
    labels censored), where it draws interior axes, and ``axis_size(side,
    r, c)``: the size ``measure_axes`` counts for the axis of cell ``(r,
    c)`` on ``side``, none for an empty cell, a direction without interior
    axes or an axis facing an empty cell."""
    from .facets.facet import layout_dims

    layout = build_output.layout
    nrow, ncol = layout_dims(layout)
    axes: dict = {}
    if interior["x"] or interior["y"]:
        facet = plot.facet
        labels = _censored_labels(layout, getattr(facet, "axis_labels", None) or {})
        for cell, row in cells.items():
            axes[cell] = panel_axis_extents(
                plot, build_output, row["PANEL"], labels[row["PANEL"]]
            )

    def axis_size(side: str, r: int, c: int) -> float:
        if (r, c) not in cells or not interior[
            "x" if side in ("top", "bottom") else "y"
        ]:
            return 0.0
        dr, dc = _STEP[side]
        nr, nc = r + dr, c + dc
        if 0 <= nr < nrow and 0 <= nc < ncol and (nr, nc) not in cells:
            return 0.0
        return axes[(r, c)][side]

    return axes, axis_size


_STEP = {"top": (-1, 0), "bottom": (1, 0), "left": (0, -1), "right": (0, 1)}


def facet_axis_cells(plot, build_output) -> dict:
    """By panel cell ``(row, col)`` (0-based) and side, the room the facet
    table gives that panel's axis there: the panel table's interior row
    (column) of axes it sits in, the tallest (widest) axis counted there
    (:func:`_interior_axes`); 0 for an axis facing an empty cell, which
    is not counted and keeps its own size; None on the table's edge,
    where the axis is in the plot's outer band."""
    from .facets.facet import layout_dims
    from .facets.grid import FacetGrid
    from .facets.wrap import FacetWrap

    facet, layout = plot.facet, build_output.layout
    if layout is None or not isinstance(facet, (FacetWrap, FacetGrid)):
        return {}
    nrow, ncol = layout_dims(layout)
    cells = {
        (row["ROW"] - 1, row["COL"] - 1): row for row in layout.iter_rows(named=True)
    }
    draw_axes = getattr(facet, "draw_axes", None) or {"x": False, "y": False}
    if isinstance(facet, FacetWrap):
        interior = {k: facet.free[k] or draw_axes[k] for k in ("x", "y")}
    else:
        interior = {k: bool(draw_axes[k]) for k in ("x", "y")}
    _, axis_size = _interior_axes(plot, build_output, cells, interior)
    out: dict = {}
    for r, c in cells:
        out[(r, c)] = {}
        for side, (dr, dc) in _STEP.items():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < nrow and 0 <= nc < ncol):
                out[(r, c)][side] = None
            elif (nr, nc) not in cells:
                out[(r, c)][side] = 0.0
            elif side in ("top", "bottom"):
                out[(r, c)][side] = max(axis_size(side, r, k) for k in range(ncol))
            else:
                out[(r, c)][side] = max(axis_size(side, k, c) for k in range(nrow))
    return out


def finish_axes(plot, build_output, block) -> None:
    """A rendered block's axes laid into the plot's table: each panel's
    axis on the table's edge in its outer band (:attr:`PlotBlock.axis_in`),
    each interior one in its row or column of the facet table
    (:func:`facet_axis_cells`); and the axis titles
    (:func:`~.render.add_axis_titles`) out past the bands and the strips.
    matplotlib's polar axes keep their own titles unless faceted."""
    from .render import _is_coord_polar, add_axis_titles

    sides = ("top", "bottom", "left", "right")
    bands = {
        side: block.axis_in.get(side, 0.0) + block.strips_in.get(side, 0.0)
        for side in sides
    }
    if _is_coord_polar(plot.coordinates):
        if block.faceted:
            add_axis_titles(plot, build_output, block.panel_axes, bands)
        return
    cells = facet_axis_cells(plot, build_output) if block.faceted else {}
    for ax in block.panel_axes:
        if not ax.get_visible():
            continue
        spec = ax.get_subplotspec()
        at = (
            (spec.rowspan.start // 2, spec.colspan.start // 2)
            if block.faceted
            else None
        )
        for side, grob in getattr(ax, "_hea_axis_grobs", {}).items():
            cell = cells.get(at, {}).get(side) if at is not None else None
            grob.cell = block.axis_in.get(side, 0.0) if cell is None else cell
    add_axis_titles(plot, build_output, block.panel_axes, bands)


def panel_table_sizes(blk, avail_w: float, avail_h: float) -> tuple[list, list]:
    """The column widths and row heights, in inches, of a plot's panel
    table laid out by grid in ``avail_w`` by ``avail_h`` inches: the
    panels' null widths and heights (``Facet$init_gtable``'s, each row
    ``aspect`` times taller under an aspect ratio) alternating with the
    absolute gaps of :func:`facet_gaps`. With an aspect ratio the table
    has ``respect``, so the panels' widths and heights take one scale,
    the largest that fits; without, the panels share what the gaps leave
    in proportion."""
    from ._grid_layout import layout_sizes
    from .render import facet_panel_ratios

    if blk.faceted:
        widths, heights = facet_panel_ratios(blk.plot, blk.build_output)
        gap_w, gap_h = facet_gaps(blk.plot, blk.build_output)
    else:
        widths, heights, gap_w, gap_h = [1.0], [1.0], [], []
    aspect = blk.aspect
    if aspect is not None:
        heights = [h * aspect for h in heights]

    def units(panels, gaps):
        out = []
        for i, v in enumerate(panels):
            if i:
                out.append((gaps[i - 1], False))
            out.append((v, True))
        return out

    return layout_sizes(
        units(widths, gap_w),
        units(heights, gap_h),
        aspect is not None,
        avail_w,
        avail_h,
    )


def render_block(
    plot,
    build_output,
    block: PlotBlock,
    *,
    fig,
) -> None:
    """Render the block into ``fig``: the block's margin sizes (in inches)
    and the panel table become a 3×3 gridspec whose middle cell hosts the
    panel ``Axes`` (or a facet sub-gridspec of the panels and the gaps
    between them, :func:`panel_table_sizes`). The table fills what the
    margins leave, unless the panels have an aspect ratio
    (:func:`panel_aspect`): then, as grid lays out a gtable with
    ``respect``, the panels' null widths and heights share one scale, the
    largest that fits, and the table is centred in the figure."""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    margin_w = block.margin_left_in + block.margin_right_in
    margin_h = block.margin_top_in + block.margin_bottom_in
    col_w, row_h = panel_table_sizes(
        block, max(fig_w - margin_w, 0.5), max(fig_h - margin_h, 0.5)
    )
    panel_w, panel_h = sum(col_w), sum(row_h)
    left = max(fig_w - margin_w - panel_w, 0.0) / 2 / fig_w
    bottom = max(fig_h - margin_h - panel_h, 0.0) / 2 / fig_h
    right, top = 1.0 - left, 1.0 - bottom

    width_ratios = [block.margin_left_in, panel_w, block.margin_right_in]
    height_ratios = [block.margin_top_in, panel_h, block.margin_bottom_in]

    gs = GridSpec(
        3,
        3,
        figure=fig,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        wspace=0.0,
        hspace=0.0,
    )
    block.table_bbox = (left, bottom, right, top)

    panel_cell = gs[1, 1]
    block.figure = fig

    from .render import _is_coord_polar

    is_polar = _is_coord_polar(plot.coordinates)
    polar_kw = {"projection": "polar"} if is_polar else {}

    if not block.faceted:
        ax = fig.add_subplot(panel_cell, **polar_kw)
        block.panel_axes = [ax]
        cb_caxes, leg_hosts = _allocate_guide_axes(
            fig, gs, 1, 2, plot, build_output, block=block
        )
        _render_single_into(
            plot, build_output, ax, colorbar_caxes=cb_caxes, legend_host_axes=leg_hosts
        )
    else:
        nrow, ncol = block.panel_grid_rows, block.panel_grid_cols
        sharex, sharey = plot.facet.share_axes()
        sub_gs = GridSpecFromSubplotSpec(
            len(row_h),
            len(col_w),
            subplot_spec=panel_cell,
            wspace=0.0,
            hspace=0.0,
            width_ratios=col_w,
            height_ratios=row_h,
        )
        axes = []
        for r in range(nrow):
            row_axes = []
            for c in range(ncol):
                share_x_with = _share_anchor(sharex, r, c, axes, row_axes, axis="x")
                share_y_with = _share_anchor(sharey, r, c, axes, row_axes, axis="y")
                share_kw = (
                    {} if is_polar else {"sharex": share_x_with, "sharey": share_y_with}
                )
                ax = fig.add_subplot(
                    sub_gs[2 * r, 2 * c],
                    **share_kw,
                    **polar_kw,
                )
                row_axes.append(ax)
            axes.append(row_axes)
        block.panel_axes = [ax for row in axes for ax in row]
        cb_caxes, leg_hosts = _allocate_guide_axes(
            fig, gs, 1, 2, plot, build_output, block=block
        )
        _render_facets_into(
            plot,
            build_output,
            axes,
            colorbar_caxes=cb_caxes,
            legend_host_axes=leg_hosts,
        )

    finish_axes(plot, build_output, block)
    margin = block.plot_margin_in
    _draw_tag_and_titles(
        plot,
        block,
        fig,
        (
            left + margin.get("left", 0.0) / fig_w,
            bottom + margin.get("bottom", 0.0) / fig_h,
            right - margin.get("right", 0.0) / fig_w,
            top - margin.get("top", 0.0) / fig_h,
        ),
    )


def _draw_tag_and_titles(plot, block, fig, table_bbox) -> None:
    """The plot's tag (:func:`~.render.draw_plot_tag`) in its table,
    ``table_bbox`` (figure fraction, inside ``plot.margin``), and its
    title, subtitle and caption (:func:`~.render.draw_plot_titles`)
    inside the tag's row and column."""
    from .render import draw_plot_tag, draw_plot_titles

    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    tag = block.tag_in or {}
    x0, y0, x1, y1 = table_bbox
    draw_plot_tag(plot, fig, block.panel_axes, table_bbox)
    draw_plot_titles(
        plot,
        fig,
        block.panel_axes,
        (
            x0 + tag.get("left", 0.0) / fig_w,
            y0 + tag.get("bottom", 0.0) / fig_h,
            x1 - tag.get("right", 0.0) / fig_w,
            y1 - tag.get("top", 0.0) / fig_h,
        ),
    )


def _render_single_into(
    plot,
    build_output,
    ax,
    *,
    colorbar_caxes: list | None = None,
    legend_host_axes: list | None = None,
) -> None:
    """Run the single-panel rendering pipeline against ``ax``."""
    from .render import (
        _apply_axis_view,
        _apply_theme,
        _coord_view_limits,
        _default_labels,
        _is_coord_flip,
        _is_coord_polar,
        _panel_scale,
        _polar_apply_scales,
        _polar_x_range,
        axis_guides,
        draw_panel_layers,
        place_axes,
    )

    is_flipped = _is_coord_flip(plot.coordinates)
    is_polar = _is_coord_polar(plot.coordinates)

    if not is_polar:
        for axis in ("x", "y"):
            scale_aes = ("y" if axis == "x" else "x") if is_flipped else axis
            sc = _panel_scale(build_output, 1, scale_aes)
            if sc is not None:
                sc.setup_axis(ax, axis)

    if is_polar:
        x_scale = _panel_scale(build_output, 1, "x")
        x_range = _polar_x_range(x_scale)
    else:
        x_scale = None
        x_range = None

    draw_panel_layers(plot, build_output, ax, drawable_data(plot, build_output))

    if is_polar:
        _polar_apply_scales(
            ax,
            x_scale,
            _panel_scale(build_output, 1, "y"),
            x_range,
        )
    else:
        for axis in ("x", "y"):
            scale_aes = ("y" if axis == "x" else "x") if is_flipped else axis
            sc = _panel_scale(build_output, 1, scale_aes)
            _apply_axis_view(
                ax,
                axis,
                sc,
                plot.coordinates,
                _coord_view_limits(plot.coordinates, axis),
            )
        place_axes(ax, axis_guides(plot, build_output))

    if is_polar:
        xlabel, ylabel = _default_labels(plot, build_output)
        if xlabel is not None:
            ax.set_xlabel(xlabel)
        if ylabel is not None:
            ax.set_ylabel(ylabel)

    _apply_theme(plot.theme, ax.figure, [ax], owns_fig=False)

    apply = getattr(plot.coordinates, "apply_to_axes", None)
    if apply is not None:
        apply(ax)

    from .guides import apply_axis_guides, apply_legends

    apply_axis_guides([ax], plot)
    apply_legends(
        ax.figure,
        [ax],
        plot,
        build_output,
        colorbar_caxes=colorbar_caxes,
        legend_host_axes=legend_host_axes,
    )


def _render_facets_into(
    plot,
    build_output,
    axes_grid,
    *,
    composing: bool = False,
    colorbar_caxes: list | None = None,
    legend_host_axes: list | None = None,
) -> None:
    """Render each facet panel into its allocated axes."""
    from .render import (
        _apply_axis_view,
        _apply_theme,
        _coord_view_limits,
        _is_coord_flip,
        _panel_scale,
        axis_guides,
        draw_panel_layers,
        draw_panel_strips,
        place_axes,
        strip_layer_sizes,
    )

    facet = plot.facet
    layout = build_output.layout
    is_flipped = _is_coord_flip(plot.coordinates)

    drawable = drawable_data(plot, build_output)
    strip_sizes = strip_layer_sizes(plot.theme, facet, layout)
    panel_axes = []
    occupied = set()
    for panel_row in layout.iter_rows(named=True):
        r, c = panel_row["ROW"] - 1, panel_row["COL"] - 1
        occupied.add((r, c))
        panel_ax = axes_grid[r][c]
        panel_axes.append(panel_ax)

        for axis in ("x", "y"):
            scale_aes = ("y" if axis == "x" else "x") if is_flipped else axis
            sc = _panel_scale(build_output, panel_row["PANEL"], scale_aes)
            if sc is not None:
                sc.setup_axis(panel_ax, axis)

        draw_panel_layers(plot, build_output, panel_ax, drawable, panel_row["PANEL"])

        for axis in ("x", "y"):
            scale_aes = ("y" if axis == "x" else "x") if is_flipped else axis
            sc = _panel_scale(build_output, panel_row["PANEL"], scale_aes)
            _apply_axis_view(
                panel_ax,
                axis,
                sc,
                plot.coordinates,
                _coord_view_limits(plot.coordinates, axis),
            )
        place_axes(panel_ax, axis_guides(plot, build_output, panel_row["PANEL"]))

        draw_panel_strips(
            plot.theme, panel_ax, facet.panel_labels(panel_row, layout), strip_sizes
        )

    for r, row in enumerate(axes_grid):
        for c, ax in enumerate(row):
            if (r, c) not in occupied:
                ax.set_visible(False)

    fig = panel_axes[0].figure
    _apply_theme(
        plot.theme,
        fig,
        list(panel_axes),
        owns_fig=False,
    )

    apply = getattr(plot.coordinates, "apply_to_axes", None)
    if apply is not None:
        for panel_ax in panel_axes:
            apply(panel_ax)

    from .guides import apply_axis_guides, apply_legends

    apply_axis_guides(list(panel_axes), plot)
    sharex, sharey = facet.share_axes()
    _hide_redundant_facet_ticks(
        axes_grid,
        sharex,
        sharey,
        len(panel_axes),
        draw_axes=getattr(facet, "draw_axes", None),
        axis_labels=getattr(facet, "axis_labels", None),
    )
    apply_legends(
        fig,
        list(panel_axes),
        plot,
        build_output,
        colorbar_caxes=colorbar_caxes,
        legend_host_axes=legend_host_axes,
    )


def _hide_redundant_facet_ticks(
    axes_grid, sharex, sharey, n_panels: int, *, draw_axes=None, axis_labels=None
) -> None:
    """The interior axes of a facet table whose panels share a scale
    (``attach_axes``): only the outermost panel of each column keeps its x
    axes (the lowest for an axis below, the highest for one on top) and
    of each row its y axes (the leftmost for an axis on the left, the
    rightmost for one on the right), a panel above or beside an empty
    cell being outermost there; unless the facet draws every axis
    (``axes``), in which case the interior ones lose only their labels
    when ``axis.labels`` is ``"margins"`` (``censor_labels``). A hidden
    axis loses its line too. A polar panel's only axis is its r axis on
    the left (``CoordPolar$render_axis_v``; the theta labels are drawn in
    every panel), matplotlib's ticks and labels there."""
    nrow = len(axes_grid)
    ncol = len(axes_grid[0]) if nrow else 0
    if nrow == 0 or ncol == 0:
        return
    draw_axes = draw_axes or {"x": False, "y": False}
    axis_labels = axis_labels or {"x": True, "y": True}

    visible = [[ax.get_visible() for ax in row] for row in axes_grid]

    def outermost(axis: str, side: str, r: int, c: int) -> bool:
        if axis == "x":
            rows = range(nrow) if side == "top" else range(nrow - 1, -1, -1)
            return next((i for i in rows if visible[i][c]), None) == r
        cols = range(ncol - 1, -1, -1) if side == "right" else range(ncol)
        return next((j for j in cols if visible[r][j]), None) == c

    shared = {"x": sharex in (True, "col"), "y": sharey in (True, "row")}
    for r in range(nrow):
        for c in range(ncol):
            if not visible[r][c]:
                continue
            ax = axes_grid[r][c]
            if getattr(ax, "name", None) == "polar":
                if shared["y"] and not outermost("y", "left", r, c):
                    if not draw_axes["y"]:
                        ax.tick_params(axis="y", which="both", left=False)
                    if not (draw_axes["y"] and axis_labels["y"]):
                        ax.tick_params(axis="y", which="both", labelleft=False)
                continue
            for side, grob in getattr(ax, "_hea_axis_grobs", {}).items():
                axis = grob.spec.aes
                if not shared[axis] or outermost(axis, side, r, c):
                    continue
                if not draw_axes[axis]:
                    grob.set_visible(False)
                    ax.spines[side].set_visible(False)
                elif not axis_labels[axis]:
                    grob.draw_labels = False


def is_faceted(plot) -> bool:
    """Whether the plot draws a facet table (``facet_wrap``/``facet_grid``,
    strips even on a single panel) rather than one panel."""
    from .facets.grid import FacetGrid
    from .facets.wrap import FacetWrap

    return isinstance(getattr(plot, "facet", None), (FacetWrap, FacetGrid))


def _share_anchor(spec, r: int, c: int, axes_grid, row_axes, *, axis: str):
    """Pick the anchor axes for matplotlib ``sharex=`` / ``sharey=``."""
    if not spec:
        return None
    if r == 0 and c == 0:
        return None
    if spec is True:
        return row_axes[0] if r == 0 else axes_grid[0][0]
    if spec == "col":
        if r == 0:
            return None
        return axes_grid[0][c]
    if spec == "row":
        if c == 0:
            return None
        return row_axes[0]
    return None


DEFAULT_PANEL_W_IN = 3.5
DEFAULT_PANEL_H_IN = 3.0


def _has_right_guide(blk) -> bool:
    """Whether the block (leaf or nested) hosts a colorbar/legend on its
    right side. Used to skip lift_right — collapsing a column containing
    a guide would zero out its cax / host axes and the guide would
    render at zero width."""
    if isinstance(blk, PlotBlock):
        plot = blk.plot
        bo = blk.build_output
        pos = plot.theme.get("legend.position") if plot.theme else None
        if pos not in (None, "right"):
            return False
        from .guides import build_colorbar_specs, build_legend_groups

        if build_colorbar_specs(plot, bo):
            return True
        return bool(build_legend_groups(plot, bo))
    if isinstance(blk, SuperBlock):
        for r in range(blk.nrow):
            cell = blk.cells[r][blk.ncol - 1]
            if cell is None:
                continue
            _, child_blk = cell
            if _has_right_guide(child_blk):
                return True
        return False
    return False


def _has_left_guide(blk) -> bool:
    """Whether the block hosts a colorbar/legend on its LEFT side."""
    if isinstance(blk, PlotBlock):
        plot = blk.plot
        bo = blk.build_output
        pos = plot.theme.get("legend.position") if plot.theme else None
        if pos != "left":
            return False
        from .guides import build_colorbar_specs, build_legend_groups

        if build_colorbar_specs(plot, bo):
            return True
        return bool(build_legend_groups(plot, bo))
    if isinstance(blk, SuperBlock):
        for r in range(blk.nrow):
            cell = blk.cells[r][0]
            if cell is None:
                continue
            _, child_blk = cell
            if _has_left_guide(child_blk):
                return True
        return False
    return False


def _has_top_guide(blk) -> bool:
    """Whether the block hosts a colorbar/legend on its TOP side
    (``theme(legend.position="top")``)."""
    if isinstance(blk, PlotBlock):
        plot = blk.plot
        bo = blk.build_output
        pos = plot.theme.get("legend.position") if plot.theme else None
        if pos != "top":
            return False
        from .guides import build_colorbar_specs, build_legend_groups

        if build_colorbar_specs(plot, bo):
            return True
        return bool(build_legend_groups(plot, bo))
    if isinstance(blk, SuperBlock):
        for c in range(blk.ncol):
            cell = blk.cells[0][c]
            if cell is None:
                continue
            _, child_blk = cell
            if _has_top_guide(child_blk):
                return True
        return False
    return False


def _has_bottom_guide(blk) -> bool:
    """Whether the block hosts a colorbar/legend on its BOTTOM side
    (``theme(legend.position="bottom")``)."""
    if isinstance(blk, PlotBlock):
        plot = blk.plot
        bo = blk.build_output
        pos = plot.theme.get("legend.position") if plot.theme else None
        if pos != "bottom":
            return False
        from .guides import build_colorbar_specs, build_legend_groups

        if build_colorbar_specs(plot, bo):
            return True
        return bool(build_legend_groups(plot, bo))
    if isinstance(blk, SuperBlock):
        for c in range(blk.ncol):
            cell = blk.cells[blk.nrow - 1][c]
            if cell is None:
                continue
            _, child_blk = cell
            if _has_bottom_guide(child_blk):
                return True
        return False
    return False


@dataclass
class GuideAreaBlock:
    """Placeholder block for a :func:`guide_area` cell.

    Sized to the guide box of the guides ``plot_layout(guides="collect")``
    collects (``entries``, packed into ``box`` by :func:`package_box`).
    With zero outer margins the box draws inside the cell, justified by
    ``legend.justification``.
    """

    legend_w_in: float = 0.0
    legend_h_in: float = 0.0
    # the side the guides are attached on (:class:`~.patchwork.GuideArea`)
    attached: str | None = None
    entries: list = field(default_factory=list)
    box: dict | None = None
    legend_theme: object | None = None
    panel_axes: list = field(default_factory=list)
    figure: object | None = None

    @property
    def n_panels(self) -> int:
        return 0

    @property
    def outer_margin_top_in(self) -> float:
        return 0.0

    @property
    def outer_margin_bottom_in(self) -> float:
        return 0.0

    @property
    def outer_margin_left_in(self) -> float:
        return 0.0

    @property
    def outer_margin_right_in(self) -> float:
        return 0.0


@dataclass
class SuperBlock:
    """Recursively composed block representing a (possibly nested) ``PlotGrid``.

    Exposes the same ``outer_margin_*`` interface as :class:`PlotBlock` so a
    parent grid can compose nested grids and leaf plots uniformly. The
    internal layout is stored as a 2D table of child blocks (each itself a
    PlotBlock or SuperBlock), with super-margins computed per side.
    """

    grid: object  # PlotGrid
    nrow: int
    ncol: int
    cells: list  # list[list[tuple | None]]
    row_super_top_in: list
    row_super_bottom_in: list
    col_super_left_in: list
    col_super_right_in: list
    panel_h_in: list
    panel_w_in: list
    # ``annotate_table``'s rows above and below the patchwork and its
    # columns either side, in inches: the annotation theme's
    # ``plot.margin`` round it, the title's and subtitle's rows below the
    # top margin, the caption's above the bottom one (only the outermost
    # patchwork is annotated)
    annot_top_in: tuple = ()
    annot_bottom_in: tuple = ()
    annot_left_in: float = 0.0
    annot_right_in: float = 0.0
    # the panel columns' and rows' null units and the cells ``(row, col)``
    # whose aspect the layout respects (:func:`_panel_dimensions`)
    null_w: list = field(default_factory=list)
    null_h: list = field(default_factory=list)
    respect: frozenset = frozenset()
    # the panel columns and rows of attached guides, by index: their
    # inches, the guide box's and ``legend.box.spacing``
    abs_w: dict = field(default_factory=dict)
    abs_h: dict = field(default_factory=dict)

    @property
    def outer_margin_top_in(self) -> float:
        if self.nrow == 0:
            return 0.0
        return self.row_super_top_in[0] + sum(self.annot_top_in)

    @property
    def outer_margin_bottom_in(self) -> float:
        if self.nrow == 0:
            return 0.0
        return self.row_super_bottom_in[-1] + sum(self.annot_bottom_in)

    @property
    def outer_margin_left_in(self) -> float:
        if self.ncol == 0:
            return 0.0
        return self.col_super_left_in[0] + self.annot_left_in

    @property
    def outer_margin_right_in(self) -> float:
        if self.ncol == 0:
            return 0.0
        return self.col_super_right_in[-1] + self.annot_right_in

    @property
    def total_inner_w_in(self) -> float:
        """Width of the ``panel area`` of this super-block (between outer_left
        and outer_right). Sums per-col panel + per-col inner left/right
        margins (the latter excluded for outer cols)."""
        w = 0.0
        for c in range(self.ncol):
            w += self.panel_w_in[c]
            if c > 0:
                w += self.col_super_left_in[c]
            if c < self.ncol - 1:
                w += self.col_super_right_in[c]
        return w

    @property
    def total_inner_h_in(self) -> float:
        h = 0.0
        for r in range(self.nrow):
            h += self.panel_h_in[r]
            if r > 0:
                h += self.row_super_top_in[r]
            if r < self.nrow - 1:
                h += self.row_super_bottom_in[r]
        return h

    @property
    def total_w_in(self) -> float:
        return (
            self.outer_margin_left_in
            + self.total_inner_w_in
            + self.outer_margin_right_in
        )

    @property
    def total_h_in(self) -> float:
        return (
            self.outer_margin_top_in
            + self.total_inner_h_in
            + self.outer_margin_bottom_in
        )


def compute_block(thing, *, collect_state=None):
    """Return a block for ``thing`` (a ``ggplot`` leaf, a ``PlotGrid``, or a
    :class:`GuideArea` placeholder).

    Recurses into nested grids. ``collect_state`` carries the merged-legend
    payload from :func:`_prepare_collect` when ``guides="collect"`` is in
    effect at the outermost grid; nested calls forward it so a
    ``guide_area()`` placeholder inside a sub-grid still gets sized.
    """
    from .build import build
    from .core import ggplot
    from .patchwork import GuideArea, PlotGrid

    if isinstance(thing, GuideArea):
        if collect_state is None:
            return GuideAreaBlock(attached=thing.attached)
        entries, legend_theme = collect_state
        return dataclasses.replace(
            _measure_guide_area_block(entries, legend_theme), attached=thing.attached
        )
    if isinstance(thing, ggplot):
        bo = build(thing)
        blk = measure_block(thing, bo)
        return blk
    if isinstance(thing, PlotGrid):
        return compose_super_block(thing, collect_state=collect_state, top=False)
    raise TypeError(f"compute_block: unsupported child type {type(thing).__name__}")


def compose_super_block(grid, *, collect_state=None, top=True) -> SuperBlock:
    """Recursively measure a :class:`PlotGrid` → :class:`SuperBlock`.

    Each child is a leaf ``PlotBlock``, a nested ``SuperBlock``, or a
    :class:`GuideAreaBlock` placeholder. Super margins per row/col are
    taken as the max of children's ``outer_margin_*`` along that axis
    (except the outermost rows/cols which contribute to *this*
    SuperBlock's outer margins instead). The ``top`` (outermost) one
    has ``annotate_table``'s rows and columns round it
    (:func:`annotation_table`); a nested patchwork's annotation is not
    drawn, as ``plot_table.patchwork`` builds it without one.

    When ``grid.guides == "collect"`` and we're at the outermost call
    (``collect_state`` is ``None``), the collection runs once: leaves are
    built, their legends de-duplicated, and a fresh tree with per-leaf
    legends suppressed is composed instead. ``collect_state`` then flows
    down so any ``guide_area()`` inside a nested sub-grid receives the
    merged groups too.
    """
    if grid.guides == "collect" and collect_state is None:
        grid, collect_state = _prepare_collect(grid)

    nrow, ncol = grid._dims()

    cells: list = [[None] * ncol for _ in range(nrow)]
    for i, child in enumerate(grid.children):
        r, c = grid._cell_for(i)
        cells[r][c] = (child, compute_block(child, collect_state=collect_state))

    row_super_top = [0.0] * nrow
    row_super_bottom = [0.0] * nrow
    col_super_left = [0.0] * ncol
    col_super_right = [0.0] * ncol
    for r in range(nrow):
        for c in range(ncol):
            cell = cells[r][c]
            if cell is None:
                continue
            _, blk = cell
            row_super_top[r] = max(row_super_top[r], blk.outer_margin_top_in)
            row_super_bottom[r] = max(row_super_bottom[r], blk.outer_margin_bottom_in)
            col_super_left[c] = max(col_super_left[c], blk.outer_margin_left_in)
            col_super_right[c] = max(col_super_right[c], blk.outer_margin_right_in)

    panel_h = [DEFAULT_PANEL_H_IN] * nrow
    panel_w = [DEFAULT_PANEL_W_IN] * ncol
    guide_area_natural_h = [0.0] * nrow
    for r in range(nrow):
        for c in range(ncol):
            cell = cells[r][c]
            if cell is None:
                continue
            _, blk = cell
            if isinstance(blk, SuperBlock):
                inner_h = blk.total_inner_h_in
                inner_w = blk.total_inner_w_in
                if _has_top_guide(blk):
                    inner_h += blk.outer_margin_top_in
                if _has_bottom_guide(blk):
                    inner_h += blk.outer_margin_bottom_in
                if _has_left_guide(blk):
                    inner_w += blk.outer_margin_left_in
                if _has_right_guide(blk):
                    inner_w += blk.outer_margin_right_in
                panel_h[r] = max(panel_h[r], inner_h)
                panel_w[c] = max(panel_w[c], inner_w)
            elif isinstance(blk, GuideAreaBlock):
                guide_area_natural_h[r] = max(
                    guide_area_natural_h[r],
                    blk.legend_h_in,
                )

    if grid.widths is not None:
        widths = _recycled(grid.widths, ncol)
        total = sum(widths)
        avg = DEFAULT_PANEL_W_IN * ncol / total if total > 0 else DEFAULT_PANEL_W_IN
        panel_w = [w * avg for w in widths]
    if grid.heights is not None:
        heights = _recycled(grid.heights, nrow)
        total = sum(heights)
        avg = DEFAULT_PANEL_H_IN * nrow / total if total > 0 else DEFAULT_PANEL_H_IN
        panel_h = [h * avg for h in heights]
    else:
        for r in range(nrow):
            row_has_only_guide_area = guide_area_natural_h[r] > 0 and all(
                cells[r][c] is None or isinstance(cells[r][c][1], GuideAreaBlock)
                for c in range(ncol)
            )
            if row_has_only_guide_area:
                panel_h[r] = guide_area_natural_h[r]

    annot_top, annot_bottom, annot_left, annot_right = (
        annotation_table(grid) if top else ((), (), 0.0, 0.0)
    )
    null_w, null_h, respect = _panel_dimensions(grid, cells, nrow, ncol)
    abs_w, abs_h = {}, {}
    for r in range(nrow):
        for c in range(ncol):
            blk = cells[r][c][1] if cells[r][c] is not None else None
            if not isinstance(blk, GuideAreaBlock) or blk.box is None:
                continue
            if blk.attached in ("left", "right"):
                abs_w[c] = blk.legend_w_in + blk.box["spacing"]
            elif blk.attached in ("top", "bottom"):
                abs_h[r] = blk.legend_h_in + blk.box["spacing"]

    return SuperBlock(
        grid=grid,
        nrow=nrow,
        ncol=ncol,
        cells=cells,
        row_super_top_in=row_super_top,
        row_super_bottom_in=row_super_bottom,
        col_super_left_in=col_super_left,
        col_super_right_in=col_super_right,
        panel_h_in=panel_h,
        panel_w_in=panel_w,
        annot_top_in=annot_top,
        annot_bottom_in=annot_bottom,
        annot_left_in=annot_left,
        annot_right_in=annot_right,
        null_w=null_w,
        null_h=null_h,
        respect=respect,
        abs_w=abs_w,
        abs_h=abs_h,
    )


def _panel_nulls(blk) -> tuple[float, float] | None:
    """The null width and height ``init_gtable`` gives a plot's panel,
    None when it has more than one."""
    if blk.panel_grid_rows != 1 or blk.panel_grid_cols != 1:
        return None
    if not blk.faceted:
        return 1.0, blk.aspect
    from .render import facet_panel_ratios

    widths, heights = facet_panel_ratios(blk.plot, blk.build_output)
    return widths[0], heights[0] * blk.aspect


def _recycled(values, n) -> list:
    """``rep(values, length.out = n)`` of the layout's widths or heights,
    None (``NA``, unset) throughout when there are none."""
    if values is None:
        return [None] * n
    values = [float(v) for v in values]
    return [values[k % len(values)] for k in range(n)]


def _panel_dimensions(grid, cells, nrow, ncol):
    """patchwork's ``set_panel_dimensions``: the null units of the panel
    columns and rows, the layout's ``widths`` and ``heights`` or 1 where
    they are unset, and the cells whose aspect the layout respects.

    Unless every column's width or every row's height is set, each plot
    of fixed aspect with one panel, those that share neither their row
    nor their column with another first, gives its panel's null width and
    height to its column and row where neither is set yet, or the unset
    one from the other in its panel's proportion; its cell is then
    respected. Returns ``(widths, heights, respect)``."""
    from collections import Counter

    widths = _recycled(grid.widths, ncol)
    heights = _recycled(grid.heights, nrow)
    respect = set()
    if any(w is None for w in widths) and any(h is None for h in heights):
        fixed = []
        for i in range(len(grid.children)):
            r, c = grid._cell_for(i)
            cell = cells[r][c]
            if cell is None:
                continue
            blk = cell[1]
            if isinstance(blk, PlotBlock) and blk.aspect is not None:
                fixed.append((r, c, _panel_nulls(blk)))
        in_row = Counter(r for r, _, _ in fixed)
        in_col = Counter(c for _, c, _ in fixed)
        controls = [in_row[r] == 1 or in_col[c] == 1 for r, c, _ in fixed]
        unset_w = [w is None for w in widths]
        unset_h = [h is None for h in heights]
        for k in sorted(range(len(fixed)), key=controls.__getitem__):
            r, c, nulls = fixed[k]
            can_w = unset_w[c] and nulls is not None
            can_h = unset_h[r] and nulls is not None
            if can_w and can_h:
                widths[c], heights[r] = nulls
                unset_w[c] = unset_h[r] = False
            elif can_w:
                widths[c] = heights[r] * (nulls[0] / nulls[1])
                unset_w[c] = False
            elif can_h:
                heights[r] = widths[c] * (nulls[1] / nulls[0])
                unset_h[r] = False
            else:
                continue
            respect.add((r, c))
    widths = [1.0 if w is None else w for w in widths]
    heights = [1.0 if h is None else h for h in heights]
    return widths, heights, frozenset(respect)


def annotation_theme(grid):
    """The theme ``annotate_table`` builds the annotation with: its
    ``theme``, completed with the current theme (``ggplotGrob`` of an
    empty plot with it)."""
    from .theme import plot_theme

    a = grid.annotation
    return plot_theme(a.theme if a is not None else None)


def annotation_table(grid) -> tuple[tuple, tuple, float, float]:
    """``annotate_table``'s rows and columns round the patchwork, in
    inches: above it the annotation theme's top ``plot.margin``, then,
    when there is a title or subtitle, their rows (:func:`~.render.
    title_row_height`, nothing for no label); below it the caption's row
    when there is a caption, then the bottom margin; the left and right
    margins either side."""
    from .render import title_row_height

    a = grid.annotation
    theme = annotation_theme(grid)
    pm = plot_margin_in(theme)
    title = getattr(a, "title", None)
    subtitle = getattr(a, "subtitle", None)
    caption = getattr(a, "caption", None)
    top = (pm["top"],)
    if title is not None or subtitle is not None:
        top = (
            pm["top"],
            title_row_height(theme, "plot.title", title),
            title_row_height(theme, "plot.subtitle", subtitle),
        )
    bottom = (pm["bottom"],)
    if caption is not None:
        bottom = (title_row_height(theme, "plot.caption", caption), pm["bottom"])
    return top, bottom, pm["left"], pm["right"]


def _prepare_collect(grid):
    """Implement ``plot_layout(guides="collect")``."""
    from .core import ggplot
    from .patchwork import GuideArea, PlotGrid
    from .theme import plot_theme
    from .theme import theme as theme_fn

    leaves = grid.leaves()
    if not leaves:
        return grid, ([], None)

    entries = _collect_guides(leaves)
    # the patchwork's annotation theme, completed with the current theme
    annotation = grid.annotation
    legend_theme = plot_theme(annotation.theme if annotation is not None else None)

    suppress = theme_fn(legend_position="none")

    def _broadcast(g):
        new_children = []
        for child in g.children:
            if isinstance(child, GuideArea):
                new_children.append(child)
            elif isinstance(child, PlotGrid):
                new_children.append(_broadcast(child))
            elif isinstance(child, ggplot):
                new_children.append(child + suppress)
            else:
                raise TypeError(
                    f"unexpected child type {type(child).__name__} "
                    "in PlotGrid under guides='collect'"
                )
        return dataclasses.replace(g, children=new_children)

    new_grid = _broadcast(grid)

    # ``attach_guides``: the guide area, else a side; ``"inside"`` attaches
    # them nowhere
    position = _collected_position(legend_theme)
    if (
        entries
        and new_grid.find_guide_area() is None
        and position in ("top", "right", "bottom", "left")
    ):
        new_grid = _wrap_with_guide_area(new_grid, position)

    return new_grid, (entries, legend_theme)


def _wrap_with_guide_area(grid, pos: str):
    """``grid`` with the collected guides attached on side ``pos``
    (``attach_guides``): an outer row (or column) of the grid, its
    annotation and ``guides`` flag kept outside, and a :class:`GuideArea`
    attached there, which takes the guide box's own width (height) and
    ``legend.box.spacing``."""
    from .patchwork import GuideArea

    ga = GuideArea(attached=pos)
    inner = dataclasses.replace(grid, annotation=None, guides=None)
    children = [ga, inner] if pos in ("top", "left") else [inner, ga]
    across = pos in ("left", "right")
    return dataclasses.replace(
        grid,
        children=children,
        nrow=1 if across else None,
        ncol=None if across else 1,
        byrow=True,
        widths=None,
        heights=None,
    )


def _collect_guides(leaves) -> list:
    """patchwork's ``add_guides`` and ``collapse_guides``: each leaf's
    guides, its boxes' in the order of their places in its gtable (right,
    left, bottom, top), then each guide that draws as an earlier one
    dropped: ``(kind, index, guide, table)``."""
    from .build import build

    collected = []
    for leaf in leaves:
        boxes = _guide_boxes(leaf, build(leaf))
        for side in ("right", "left", "bottom", "top"):
            if side in boxes:
                collected += boxes[side]["guides"]
    out: list = []
    seen: list = []
    for kind, _i, obj, table in collected:
        key = _guide_identity(kind, obj, table)
        if key in seen:
            continue
        seen.append(key)
        out.append((kind, len(out), obj, table))
    return out


def _guide_identity(kind, obj, table) -> tuple:
    """What a guide draws: its table's sizes, its title and labels and
    elements, and a legend's keys (each layer's glyph, data and
    ``.draw``) or a colourbar's colours and their places."""
    common = (
        kind,
        tuple(table.widths),
        tuple(table.heights),
        repr(obj.title),
        tuple(obj.labels),
        repr(obj.elements),
    )
    if kind == "legend":
        decor = tuple(
            (
                k.draw_key if isinstance(k.draw_key, str) else id(k.draw_key),
                repr(sorted(k.data.items())),
                repr(k.draw),
            )
            for k in obj.decor
        )
        return (*common, decor)
    return (
        *common,
        obj.display,
        tuple(obj.colours),
        repr(obj.ticks),
        repr(obj.tick_pos),
        repr(obj.stops),
        repr(obj.bins),
    )


def _collected_position(theme_) -> str:
    """The side the collected guides go: the theme's ``legend.position``,
    ``"right"`` when it is unset or a pair of numbers (which patchwork
    warns of)."""
    import warnings

    pos = theme_.get("legend.position") if theme_ is not None else None
    if pos is None:
        return "right"
    if not isinstance(pos, str):
        warnings.warn(
            "Manual legend position not possible for collected guides. "
            "Defaulting to 'right'",
            UserWarning,
            stacklevel=2,
        )
        return "right"
    return pos


def _measure_guide_area_block(entries, legend_theme) -> GuideAreaBlock:
    """The collected guides packed into the box of the side
    ``legend.position`` names (:func:`package_box`)."""
    if not entries:
        return GuideAreaBlock()
    pos = _collected_position(legend_theme)
    side = pos if pos in _POSITIONS else "right"
    box = package_box(entries, side, legend_theme)
    return GuideAreaBlock(
        legend_w_in=box["width"],
        legend_h_in=box["height"],
        entries=entries,
        box=box,
        legend_theme=legend_theme,
    )


def _render_guide_area_cell(blk: GuideAreaBlock, fig, panel_cell) -> None:
    """Draw the guides ``plot_layout(guides="collect")`` collects into the
    :func:`guide_area` cell: their box justified in it by
    ``legend.justification.<side>``, each guide in its axes
    (:func:`box_axes`), a legend's labelled ``<merged-legend>``."""
    from ._guide_legend import draw_legend
    from .guides import _render_colorbar

    if not blk.entries:
        return
    box = blk.box
    cell = panel_cell.get_position(fig)
    fig_w, fig_h = fig.get_size_inches()
    x0, y0 = cell.x0 * fig_w, cell.y0 * fig_h
    x1, y1 = cell.x1 * fig_w, cell.y1 * fig_h
    # attached guides lie past ``legend.box.spacing`` from the plots
    if blk.attached == "right":
        x0 += box["spacing"]
    elif blk.attached == "left":
        x1 -= box["spacing"]
    elif blk.attached == "bottom":
        y1 -= box["spacing"]
    elif blk.attached == "top":
        y0 += box["spacing"]
    bx0, by0 = _justified(box, x0, y0, x1, y1)
    for (kind, _i, obj, table), (_, _, axes) in zip(
        box["guides"], box_axes(fig, box, bx0, by0)
    ):
        if kind == "colourbar":
            _render_colorbar(fig, obj, cax=axes)
        else:
            axes.set_label("<merged-legend>")
            draw_legend(axes, obj, table)
        blk.panel_axes.append(axes)
    blk.figure = fig


def _allocate_super_layout(
    sb, width_ratios, height_ratios, panel_w_idx, panel_h_idx, avail_w, avail_h
) -> tuple[float, float]:
    """Size the patchwork table's columns and rows in place as grid lays
    it out in ``avail_w`` by ``avail_h`` inches (:func:`layout_sizes`):
    the decorations keep their inches, the panel columns and rows take
    their null units (``sb.null_w``, ``sb.null_h``) under the respect of
    ``sb.respect``. Where the decorations leave no room in a direction,
    its entries keep their nominal proportions instead, without respect.
    Returns the slack on either side of the table across and down, which
    grid splits evenly (the layout's centre justification)."""
    from ._grid_layout import layout_sizes

    widths = [(v, False) for v in width_ratios]
    heights = [(v, False) for v in height_ratios]
    for c, idx in enumerate(panel_w_idx):
        widths[idx] = (sb.abs_w[c], False) if c in sb.abs_w else (sb.null_w[c], True)
    for r, idx in enumerate(panel_h_idx):
        heights[idx] = (sb.abs_h[r], False) if r in sb.abs_h else (sb.null_h[r], True)
    room_w = avail_w - sum(v for v, null in widths if not null) > 0
    room_h = avail_h - sum(v for v, null in heights if not null) > 0
    respect = (
        {(panel_h_idx[r], panel_w_idx[c]) for r, c in sb.respect}
        if room_w and room_h
        else False
    )
    col_sizes, row_sizes = layout_sizes(widths, heights, respect, avail_w, avail_h)
    pad_w = pad_h = 0.0
    if room_w:
        width_ratios[:] = col_sizes
        pad_w = max(avail_w - sum(col_sizes), 0.0) / 2
    if room_h:
        height_ratios[:] = row_sizes
        pad_h = max(avail_h - sum(row_sizes), 0.0) / 2
    return pad_w, pad_h


def render_super_block(
    sb: SuperBlock,
    fig,
    parent_subspec=None,
    outer_top_y: float | None = None,
    lift_top: bool = False,
    lift_bottom: bool = False,
    lift_left: bool = False,
    lift_right: bool = False,
) -> None:
    """Render a :class:`SuperBlock` into ``fig`` at ``parent_subspec``
    (or the whole figure if ``None``).

    Each cell of the grid hosts either a leaf ``PlotBlock`` (rendered via
    the standard panel pipeline) or a nested ``SuperBlock`` (rendered
    recursively into a sub-gridspec).

    ``outer_top_y``: figure-relative y at which titles of *topmost-row*
    children should anchor. When set, leaves in row 0 lift their title
    from the inner top-margin cell up to the outer's top-margin row;
    nested ``SuperBlock`` children in row 0 forward this y to their
    own topmost-row children. Mirrors R/patchwork's ``simplify_gt``
    behaviour where every title row, regardless of nesting depth, lands
    in the super-gtable's row 3.

    ``lift_top`` / ``lift_bottom``: when True, this SuperBlock's first
    super-top row / last super-bottom row is collapsed to ~0 height
    because the parent has reserved that space in its OWN top/bottom
    margin. This makes the inner panel area extend flush to the cell
    edges so panels align with sibling leaves' panels at the parent
    level (e.g. ``p1 | (p2 / p3)`` — p2 and p3 panels share top/bottom
    bounds with p1 because the nested's inner margins are zeroed).
    """
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    height_ratios: list[float] = list(sb.annot_top_in)
    panel_h_idx: list[int] = []  # indices into height_ratios
    for r in range(sb.nrow):
        super_top = sb.row_super_top_in[r]
        super_bottom = sb.row_super_bottom_in[r]
        if r == 0 and lift_top:
            super_top = 0.0
        if r == sb.nrow - 1 and lift_bottom:
            super_bottom = 0.0
        height_ratios.append(super_top)
        panel_h_idx.append(len(height_ratios))
        height_ratios.append(sb.panel_h_in[r])
        height_ratios.append(super_bottom)
    height_ratios.extend(sb.annot_bottom_in)

    annotated = bool(sb.annot_top_in)
    width_ratios: list[float] = [sb.annot_left_in] if annotated else []
    panel_w_idx: list[int] = []
    for c in range(sb.ncol):
        super_left = sb.col_super_left_in[c]
        super_right = sb.col_super_right_in[c]
        if c == 0 and lift_left:
            super_left = 0.0
        if c == sb.ncol - 1 and lift_right:
            super_right = 0.0
        width_ratios.append(super_left)
        panel_w_idx.append(len(width_ratios))
        width_ratios.append(sb.panel_w_in[c])
        width_ratios.append(super_right)
    if annotated:
        width_ratios.append(sb.annot_right_in)

    if parent_subspec is None:
        avail_h_in = fig.get_figheight()
        avail_w_in = fig.get_figwidth()
    else:
        bbox = parent_subspec.get_position(fig)
        avail_h_in = bbox.height * fig.get_figheight()
        avail_w_in = bbox.width * fig.get_figwidth()
    pad_w, pad_h = _allocate_super_layout(
        sb,
        width_ratios,
        height_ratios,
        panel_w_idx,
        panel_h_idx,
        avail_w_in,
        avail_h_in,
    )

    gs_h, gs_w = height_ratios, width_ratios
    title_row_offset = len(sb.annot_top_in)
    col_offset = 1 if annotated else 0

    if parent_subspec is None:
        gs = GridSpec(
            len(gs_h),
            len(gs_w),
            figure=fig,
            height_ratios=gs_h,
            width_ratios=gs_w,
            left=pad_w / avail_w_in,
            right=1.0 - pad_w / avail_w_in,
            top=1.0 - pad_h / avail_h_in,
            bottom=pad_h / avail_h_in,
            wspace=0.0,
            hspace=0.0,
        )
    else:
        if pad_w > 0 or pad_h > 0:
            parent_subspec = GridSpecFromSubplotSpec(
                3,
                3,
                subplot_spec=parent_subspec,
                width_ratios=[pad_w, avail_w_in - 2 * pad_w, pad_w],
                height_ratios=[pad_h, avail_h_in - 2 * pad_h, pad_h],
                wspace=0.0,
                hspace=0.0,
            )[1, 1]
        gs = GridSpecFromSubplotSpec(
            len(gs_h),
            len(gs_w),
            subplot_spec=parent_subspec,
            height_ratios=gs_h,
            width_ratios=gs_w,
            wspace=0.0,
            hspace=0.0,
        )

    if annotated:
        _draw_annotation(sb, fig, gs)

    for r in range(sb.nrow):
        for c in range(sb.ncol):
            cell = sb.cells[r][c]
            if cell is None:
                continue
            child, blk = cell
            panel_cell = gs[title_row_offset + 3 * r + 1, col_offset + 3 * c + 1]
            right_cell_row = title_row_offset + 3 * r + 1
            right_cell_col = col_offset + 3 * c + 2

            top_cell_row = title_row_offset + 3 * r
            panel_col = col_offset + 3 * c + 1
            if r == 0 and outer_top_y is not None:
                child_top_y = outer_top_y
            else:
                child_top_y = gs[top_cell_row, panel_col].get_position(fig).y1

            if isinstance(blk, GuideAreaBlock):
                _render_guide_area_cell(blk, fig, panel_cell)
                continue
            if isinstance(blk, SuperBlock):
                child_lift_top = not _has_top_guide(blk)
                child_lift_bottom = not _has_bottom_guide(blk)
                child_lift_left = not _has_left_guide(blk)
                child_lift_right = not _has_right_guide(blk)
                render_super_block(
                    blk,
                    fig,
                    parent_subspec=panel_cell,
                    outer_top_y=child_top_y,
                    lift_top=child_lift_top,
                    lift_bottom=child_lift_bottom,
                    lift_left=child_lift_left,
                    lift_right=child_lift_right,
                )
            else:
                _render_leaf_cell(
                    child,
                    blk,
                    fig,
                    gs,
                    panel_cell,
                    right_cell_row,
                    right_cell_col,
                    top_cell_row,
                    panel_col,
                    title_y_override=outer_top_y
                    if r == 0 and outer_top_y is not None
                    else None,
                )


def _render_leaf_titles(leaf, blk, fig, region, top: float | None) -> None:
    """A patchwork plot's tag, title, subtitle and caption
    (:func:`_draw_tag_and_titles`) in its table, ``region`` (a subplot
    spec over its cells) inside its ``plot.margin``, its top at ``top``
    (figure fraction) when given."""
    box = region.get_position(fig)
    y1 = box.y1 if top is None else top
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    margin = blk.plot_margin_in
    _draw_tag_and_titles(
        leaf,
        blk,
        fig,
        (
            box.x0 + margin.get("left", 0.0) / fig_w,
            box.y0 + margin.get("bottom", 0.0) / fig_h,
            box.x1 - margin.get("right", 0.0) / fig_w,
            y1 - margin.get("top", 0.0) / fig_h,
        ),
    )


def _leaf_background(leaf, fig, cell) -> None:
    """A patchwork plot's ``plot.background``, the "background" of its
    gtable that ``build_patchwork`` keeps at z = -Inf, over its cell
    (``cell``, a subplot spec): over the patchwork's background, under the
    plot's panels, strips and guides."""
    from matplotlib.patches import Rectangle

    from ._util import element_rect_gp
    from .theme import element_rect

    bg = leaf.theme.get("plot.background")
    if not isinstance(bg, element_rect):
        return
    # named as ``build_patchwork`` names it, "background-<i>" for the i-th
    # plot drawn
    i = 1 + sum(1 for a in fig.artists if (a.get_gid() or "").startswith("background-"))
    bbox = cell.get_position(fig)
    fig.add_artist(
        Rectangle(
            (bbox.x0, bbox.y0),
            bbox.width,
            bbox.height,
            transform=fig.transFigure,
            **element_rect_gp(bg),
            clip_on=False,
            zorder=-2,
            gid=f"background-{i}",
        )
    )


def _render_leaf_cell(
    leaf,
    blk: PlotBlock,
    fig,
    gs,
    panel_cell,
    right_cell_row,
    right_cell_col,
    top_cell_row,
    panel_col,
    *,
    title_y_override: float | None = None,
) -> None:
    """Render a single ggplot leaf into its assigned cell, with cax for
    colorbars allocated in the right-margin column.
    """
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    from .render import _is_coord_polar

    bo = blk.build_output
    is_polar = _is_coord_polar(leaf.coordinates)
    polar_kw = {"projection": "polar"} if is_polar else {}
    panel_cell, col_w, row_h = _panel_table_cell(fig, panel_cell, blk)

    if not blk.faceted:
        ax = fig.add_subplot(panel_cell, **polar_kw)
        blk.panel_axes = [ax]
        blk.figure = fig
        cb_caxes, leg_hosts = _allocate_guide_axes(
            fig,
            gs,
            right_cell_row,
            right_cell_col,
            leaf,
            bo,
            block=blk,
        )
        _render_single_into(
            leaf, bo, ax, colorbar_caxes=cb_caxes, legend_host_axes=leg_hosts
        )
    else:
        sub_nrow = blk.panel_grid_rows
        sub_ncol = blk.panel_grid_cols
        sharex, sharey = leaf.facet.share_axes()
        sub_gs = GridSpecFromSubplotSpec(
            len(row_h),
            len(col_w),
            subplot_spec=panel_cell,
            wspace=0.0,
            hspace=0.0,
            width_ratios=col_w,
            height_ratios=row_h,
        )
        axes = []
        for sr in range(sub_nrow):
            row_axes = []
            for sc in range(sub_ncol):
                share_x = _share_anchor(sharex, sr, sc, axes, row_axes, axis="x")
                share_y = _share_anchor(sharey, sr, sc, axes, row_axes, axis="y")
                share_kw = {} if is_polar else {"sharex": share_x, "sharey": share_y}
                ax = fig.add_subplot(
                    sub_gs[2 * sr, 2 * sc],
                    **share_kw,
                    **polar_kw,
                )
                row_axes.append(ax)
            axes.append(row_axes)
        blk.panel_axes = [a for row in axes for a in row]
        blk.figure = fig
        cb_caxes, leg_hosts = _allocate_guide_axes(
            fig,
            gs,
            right_cell_row,
            right_cell_col,
            leaf,
            bo,
            block=blk,
        )
        _render_facets_into(
            leaf,
            bo,
            axes,
            composing=True,
            colorbar_caxes=cb_caxes,
            legend_host_axes=leg_hosts,
        )

    finish_axes(leaf, bo, blk)
    region = gs[top_cell_row : top_cell_row + 3, panel_col - 1 : panel_col + 2]
    _render_leaf_titles(leaf, blk, fig, region, title_y_override)
    _leaf_background(leaf, fig, region)


def _panel_table_cell(fig, cell, blk):
    """The part of ``cell`` a plot draws its panel table in, with the
    table's column widths and row heights (:func:`panel_table_sizes` in
    the cell): the whole cell, or, when the table has ``respect`` and does
    not fill it, the table's size centred in it."""
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    box = cell.get_position(fig)
    avail_w = box.width * fig.get_figwidth()
    avail_h = box.height * fig.get_figheight()
    col_w, row_h = panel_table_sizes(blk, avail_w, avail_h)
    if blk.aspect is None:
        return cell, col_w, row_h
    w, h = sum(col_w), sum(row_h)
    pad_w, pad_h = max(avail_w - w, 0.0) / 2, max(avail_h - h, 0.0) / 2
    inner = GridSpecFromSubplotSpec(
        3,
        3,
        subplot_spec=cell,
        width_ratios=[pad_w, w, pad_w],
        height_ratios=[pad_h, h, pad_h],
        wspace=0.0,
        hspace=0.0,
    )[1, 1]
    return inner, col_w, row_h


def _allocate_guide_axes(
    fig, gs, panel_row_idx, right_col_idx, leaf, bo, block=None
) -> tuple[list, list]:
    """The axes of ``leaf``'s guides, placed as ggplot2's
    ``table_add_legends`` places each position's guide box
    (:func:`_guide_boxes`): ``legend.box.spacing`` out from what lies
    between the panels and it on its side (:attr:`PlotBlock.inner_in`),
    justified along the side within the panels' extent, each guide at its
    place in the box. A colourbar's axes is its bar's cell of
    :func:`~.guides.colourbar_table`, keeping its guide's extent in figure
    fractions (``_hea_guide_box``) for the background; a legend's spans
    its whole :func:`~._guide_legend.legend_table`. Returns the
    colourbars' axes and the legends' axes, in the orders of
    :func:`~.guides.build_colorbar_specs` and
    :func:`~.guides.build_legend_groups`."""
    panel = gs[panel_row_idx, right_col_idx - 1].get_position(fig)
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    extent = (panel.x0 * fig_w, panel.y0 * fig_h, panel.x1 * fig_w, panel.y1 * fig_h)
    inner = block.inner_in if block is not None else {}
    return place_guides(fig, extent, inner, leaf, bo)


def place_guides(fig, extent, inner, plot, bo, boxes=None) -> tuple[list, list]:
    """:func:`_allocate_guide_axes` about the panels' ``extent`` (``x0,
    y0, x1, y1`` in figure inches) with ``inner`` the room by side
    between them and the guide boxes (``boxes``, the plot's
    :func:`_guide_boxes` when None)."""
    from .guides import build_colorbar_specs, build_legend_groups

    caxes: list = [None] * len(build_colorbar_specs(plot, bo))
    hosts: list = [None] * len(build_legend_groups(plot, bo))
    px0, py0, px1, py1 = extent
    if boxes is None:
        boxes = _guide_boxes(plot, bo)
    for side, box in boxes.items():
        off = inner.get(side, 0.0) + box["spacing"]
        bx0, by0 = _justified(box, px0, py0, px1, py1)
        if side == "right":
            bx0 = px1 + off
        elif side == "left":
            bx0 = px0 - off - box["width"]
        elif side == "top":
            by0 = py1 + off
        elif side == "bottom":
            by0 = py0 - off - box["height"]
        for kind, i, axes in box_axes(fig, box, bx0, by0):
            (caxes if kind == "colourbar" else hosts)[i] = axes
    return caxes, hosts


def _justified(box, x0, y0, x1, y1) -> tuple[float, float]:
    """The lower left corner of ``box`` justified at its anchor of the
    area ``(x0, y0, x1, y1)``."""
    (ax, ay), (hjust, vjust) = box["anchor"], box["just"]
    return (
        x0 + ax * (x1 - x0) - hjust * box["width"],
        y0 + ay * (y1 - y0) - vjust * box["height"],
    )


def box_axes(fig, box, bx0, by0) -> list:
    """The axes of a guide box's guides with the box's lower left corner at
    figure inches ``(bx0, by0)``, over ``legend.box.background``:
    ``(kind, index, axes)``, a colourbar's at its bar's cell (keeping its
    guide's extent in figure fractions, ``_hea_guide_box``), a legend's
    over its table (``_hea_legend_table``)."""
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    by1 = by0 + box["height"]
    _box_background(fig, box, bx0, by0)
    out = []
    for (kind, i, _obj, table), (dx, dy) in zip(box["guides"], box["offsets"]):
        gx0 = bx0 + dx
        gy1 = by1 - dy
        extent = (
            gx0 / fig_w,
            (gy1 - table.height) / fig_h,
            table.width / fig_w,
            table.height / fig_h,
        )
        if kind == "colourbar":
            x0 = gx0 + sum(table.widths[: table.bar_col])
            y1 = gy1 - sum(table.heights[: table.bar_row])
            w = table.widths[table.bar_col]
            h = table.heights[table.bar_row]
            axes = fig.add_axes((x0 / fig_w, (y1 - h) / fig_h, w / fig_w, h / fig_h))
            axes.set_label("<colorbar>")
            axes._hea_guide_box = extent
        else:
            axes = fig.add_axes(extent)
            axes.set_label("<legend>")
            axes._hea_legend_table = table
        out.append((kind, i, axes))
    return out


def _box_background(fig, box, bx0, by0) -> None:
    """``legend.box.background`` over the guide box."""
    from matplotlib.patches import Rectangle

    from ._util import element_rect_gp

    bg = box.get("background")
    if bg is None:
        return
    gp = element_rect_gp(bg)
    if gp["facecolor"][3] == 0 and gp["edgecolor"][3] == 0:
        return
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    fig.add_artist(
        Rectangle(
            (bx0 / fig_w, by0 / fig_h),
            box["width"] / fig_w,
            box["height"] / fig_h,
            transform=fig.transFigure,
            **gp,
            clip_on=False,
            zorder=-1,
            label="<legend-box-background>",
        )
    )


def _edge_plot_margin(sb: SuperBlock, side: str) -> float:
    """The patchwork table's outermost column (``"left"``, ``"right"``)
    or row on ``side``: the widest ``plot.margin`` on that side of the
    plots along that edge, those of a nested patchwork there included
    (``table_dims`` maxes each column of the plots' tables)."""
    if side in ("left", "right"):
        k = 0 if side == "left" else sb.ncol - 1
        cells = [sb.cells[r][k] for r in range(sb.nrow)]
    else:
        k = 0 if side == "top" else sb.nrow - 1
        cells = [sb.cells[k][c] for c in range(sb.ncol)]
    out = 0.0
    for cell in cells:
        if cell is None:
            continue
        blk = cell[1]
        if isinstance(blk, SuperBlock):
            out = max(out, _edge_plot_margin(blk, side))
        elif isinstance(blk, PlotBlock):
            out = max(out, blk.plot_margin_in[side])
    return out


def _draw_annotation(sb: SuperBlock, fig, gs) -> None:
    """``annotate_table``'s title, subtitle and caption: the annotation
    theme's ``titleGrob``s (gids ``title``, ``subtitle``, ``caption``) in
    their rows, across the patchwork inside its outermost plots'
    ``plot.margin``s (the table's second to last but one columns), drawn
    in figure inches above the plots."""
    from ._guide_legend import text_grob
    from .theme import element_text

    a = sb.grid.annotation
    if a is None:
        return
    theme = annotation_theme(sb.grid)
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    first = gs[0, 1].get_position(fig)
    last = gs[0, gs.ncols - 2].get_position(fig)
    x0 = first.x0 * fig_w + _edge_plot_margin(sb, "left")
    x1 = last.x1 * fig_w - _edge_plot_margin(sb, "right")
    rows = []
    if len(sb.annot_top_in) == 3:
        rows += [(1, "title", "plot.title"), (2, "subtitle", "plot.subtitle")]
    if len(sb.annot_bottom_in) == 2:
        rows.append((gs.nrows - 2, "caption", "plot.caption"))
    for row, key, name in rows:
        label = getattr(a, key)
        element = theme.get(name)
        if label is None or not isinstance(element, element_text):
            continue
        cell = gs[row, 1].get_position(fig)
        artist = text_grob(
            element, str(label), x0, cell.y0 * fig_h, x1, cell.y1 * fig_h
        )
        if artist is None:
            continue
        artist.set_transform(fig.dpi_scale_trans)
        artist.set_clip_on(False)
        artist.set_zorder(3.0)
        artist.set_gid(key)
        fig.add_artist(artist)


def default_figsize_for(block: PlotBlock) -> tuple[float, float]:
    """Default standalone figure size for a measured block.

    Per-panel default of 3.5×3.0 inches. R's effective default depends
    on the rendering context (``dev.new()`` is 7×7, Quarto chunks are
    7×5, Jupyter is 7×4.32, …), so there's no single "R default" to
    match — we pick a per-panel size that's reasonable in notebook
    layouts and let users pass ``figsize=`` for exact parity. Faceted
    plots scale the panel cell by the grid dims.
    """
    panel_w = 3.5 * block.panel_grid_cols
    panel_h = 3.0 * block.panel_grid_rows
    fig_w = block.margin_left_in + panel_w + block.margin_right_in
    fig_h = block.margin_top_in + panel_h + block.margin_bottom_in
    return (fig_w, fig_h)

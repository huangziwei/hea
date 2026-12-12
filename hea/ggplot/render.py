"""Render — walk per-layer drawable data into a matplotlib :class:`Figure`.

Single-panel and faceted modes share the per-axes drawing logic; faceted
mode adds a subplot grid plus per-panel data filtering. ``scales="free*"``
modes mean each panel autoscales independently (matplotlib's
``sharex``/``sharey``).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.patches import Rectangle

from ._util import by_layer, linewidth_points, r_color
from .build import drawable_data
from .theme import element_blank, element_line, element_rect, element_text


def render(plot, build_output, ax=None, subplotspec=None) -> plt.Figure:
    """Render into a user-supplied ``ax`` or ``subplotspec``.

    For standalone plotting and patchwork composition use
    :func:`hea.ggplot._block.render_block` /
    :func:`hea.ggplot._block.render_super_block` — those own figure
    sizing and the gridspec layout. This entry point exists for users
    integrating ggplot output into a custom matplotlib layout.
    """
    from ._block import is_faceted

    layout = build_output.layout
    if layout is None or not is_faceted(plot):
        return _render_single(plot, build_output, ax=ax, subplotspec=subplotspec)
    if ax is not None:
        return _render_single(plot, build_output, ax=ax, subplotspec=None)
    return _render_facets(plot, build_output, layout, subplotspec=subplotspec)


def _is_coord_flip(coord) -> bool:
    """``coord_flip()`` swaps x↔y at render time. Detect it without
    importing the class at module load (avoids a circular import)."""
    return type(coord).__name__ == "CoordFlip"


def _is_coord_polar(coord) -> bool:
    """``coord_polar()`` switches to matplotlib's polar projection."""
    return type(coord).__name__ == "CoordPolar"


def _polar_x_range(x_scale):
    """The theta scale's range for the polar rescale to ``[0, 2π]``:
    ``CoordPolar$setup_panel_params``' ``expand_limits_scale`` with
    ``default_expansion(scale, c(0, 0.5), c(0, 0))``, the scale's own
    ``expand`` when it sets one."""
    from .scales.continuous import ScaleContinuous
    from .scales.ordinal import ScaleOrdinal

    if isinstance(x_scale, ScaleOrdinal):
        if x_scale.is_empty():
            return None
        return tuple(
            x_scale.dimension(x_scale.default_expansion(True, discrete=(0.0, 0.5)))
        )
    if isinstance(x_scale, ScaleContinuous):
        if x_scale._is_empty():
            return None
        return tuple(
            x_scale.dimension(x_scale.default_expansion(True, continuous=(0.0, 0.0)))
        )
    return None


def _polar_apply_scales(ax, x_scale, y_scale, x_range):
    """Apply scale ticks/limits on a polar axes."""

    from .scales.continuous import ScaleContinuous
    from .scales.ordinal import ScaleOrdinal

    if y_scale is not None:
        with contextlib.suppress(Exception):
            y_scale.apply_to_axis(ax, "y", view_limits=None)

    rmin, rmax = ax.get_ylim()
    if rmin > 0:
        ax.set_ylim(0.0, rmax)

    if x_scale is None or x_range is None:
        ax.set_xlim(0.0, 2 * math.pi)
        return
    lo, hi = x_range
    span = hi - lo
    if span <= 0:
        return
    factor = (2 * math.pi) / span

    def _rescale(v):
        return (v - lo) * factor

    if isinstance(x_scale, ScaleOrdinal):
        breaks, pos = x_scale.get_breaks()
        if breaks:
            positions = x_scale.map(pl.Series(breaks, dtype=pl.Utf8)).to_list()
            ax.set_xticks([_rescale(v) for v in positions])
            ax.set_xticklabels(x_scale.get_labels(breaks, pos))
        else:
            ax.set_xticks([])
        ax.set_xlim(0.0, 2 * math.pi)
        return

    if isinstance(x_scale, ScaleContinuous):
        if x_scale.breaks is None:
            ax.set_xticks([])
            ax.set_xticklabels([])
            ax.set_xlim(0.0, 2 * math.pi)
            return
        if x_scale.range_ is None:
            return
        breaks_arr, labels = x_scale._view_breaks(x_scale.view_range())
        if breaks_arr.size == 0:
            return
        tick_pos = [_rescale(b) for b in breaks_arr]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(labels)
        ax.set_xlim(0.0, 2 * math.pi)


def _apply_axis_view(ax, axis: str, scale, coord, view_limits) -> None:
    """Put ``scale`` on ``axis`` under the coord's zoom ``view_limits`` and
    ``expand`` flag; an axis without a scale takes the zoom as it is."""
    if scale is not None:
        scale.apply_to_axis(
            ax, axis, view_limits=view_limits, expand=getattr(coord, "expand", True)
        )
    elif view_limits is not None:
        (ax.set_xlim if axis == "x" else ax.set_ylim)(view_limits)


# CoordFlip's ``scale_flip_position``
_FLIP_POSITION = {"top": "right", "bottom": "left", "left": "bottom", "right": "top"}
_OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
_DEFAULT_AXIS_GUIDES = {"x": ("bottom", True), "y": ("left", True)}


@dataclass
class SecondaryAxisView:
    """A secondary axis as drawn: its side, its guide and whether that
    draws an axis, its ticks (positions in the panel's data space) and
    labels, and its title (None for none)."""

    side: str
    guide: object
    drawn: bool
    positions: list
    labels: list
    title: str | None


def _axis_side(axis: str, position: str) -> str:
    """The side of the panel a ``position`` puts the ``axis`` on."""
    if axis == "x":
        return "top" if position == "top" else "bottom"
    return "right" if position == "right" else "left"


def axis_guides(plot, build_output, panel_id=1) -> dict:
    """``CoordCartesian$setup_panel_guides`` for each matplotlib axis:
    ``(side, drawn)``, the side being the guide's ``position``, else the
    scale's (``scale_flip_position``'d under ``coord_flip``), and drawn
    unless the guide (``guides()``'s for the panel's axis, else the
    scale's) is ``"none"``; and under ``"x.sec"``/``"y.sec"`` the
    secondary axis (:class:`SecondaryAxisView`, None when it draws
    nothing), on the side opposite the primary unless its guide says."""
    from .guides import GuideAxis, _is_guide_none, resolve_guide

    flipped = _is_coord_flip(plot.coordinates)
    titles = dict(zip(("x", "y"), _default_labels(plot, build_output), strict=True))
    labels = getattr(build_output, "labels", None) or {}
    out: dict = {}
    for axis in ("x", "y"):
        aes = ("y" if axis == "x" else "x") if flipped else axis
        sc = _panel_scale(build_output, panel_id, aes)
        pos = getattr(sc, "position", None) or ("bottom" if aes == "x" else "left")
        if flipped:
            pos = _FLIP_POSITION.get(pos, pos)
        guide = resolve_guide(plot, axis, sc)
        if isinstance(guide, GuideAxis) and guide.position is not None:
            pos = guide.position
        out[axis] = (_axis_side(axis, pos), not _is_guide_none(guide))
        out[f"{axis}.sec"] = _secondary_view(
            plot, sc, axis, pos, titles.get(aes), labels.get("sec. aes")
        )
    return out


def _secondary_view(plot, sc, axis, primary_pos, primary_title, sec_label):
    """``view_scale_secondary`` and its guide for the scale ``sc`` on the
    matplotlib ``axis``: with a secondary axis, its breaks and labels over
    the panel's range and its title (``make_sec_title`` of the guide's
    title, the axis's name and the ``"sec. aes"`` label; a derived one the
    primary's); without one, the primary's ticks under the guide
    ``guides()`` gives ``"<axis>.sec"`` (none by default)."""
    from ._util import _WAIVER
    from .guides import GuideAxis, _is_guide_none
    from .scales.axis_secondary import is_derived

    overrides = getattr(plot, "guide_overrides", {}) or {}
    sec = getattr(sc, "secondary_axis", None)
    has_sec = sec is not None and not sec.empty()
    if has_sec:
        sec.init(sc)
    guide = overrides.get(f"{axis}.sec")
    if guide is None:
        guide = sec.guide if has_sec else "none"
    if guide is False:
        guide = "none"
    drawn = not _is_guide_none(guide)
    guide_title = guide.title if isinstance(guide, GuideAxis) else _WAIVER
    if has_sec:
        title = sc.make_sec_title(guide_title, sec.name, sec_label)
        if is_derived(title):
            title = primary_title
    else:
        title = None if guide_title is _WAIVER else guide_title
    positions: list = []
    tick_labels: list = []
    if drawn and sc is not None:
        view_limits = _coord_view_limits(plot.coordinates, axis)
        expand = getattr(plot.coordinates, "expand", True)
        if has_sec:
            view = sc.secondary_view(view_limits, expand)
            if view is None:
                drawn = False
            else:
                positions, tick_labels = view
        elif hasattr(sc, "view_axis"):
            positions, tick_labels = sc.view_axis(view_limits, expand)
    if not drawn and title is None:
        return None
    pos = (
        guide.position
        if isinstance(guide, GuideAxis) and guide.position is not None
        else _OPPOSITE.get(primary_pos, primary_pos)
    )
    return SecondaryAxisView(
        side=_axis_side(axis, pos),
        guide=guide,
        drawn=drawn,
        positions=[float(v) for v in positions],
        labels=[str(v) for v in tick_labels],
        title=None if title is None else str(title),
    )


def place_axes(ax, guides) -> None:
    """Record on ``ax`` each axis's side and whether its guide draws it
    (``guides``: :func:`axis_guides`), the secondary axes' views among
    them. A Cartesian panel draws neither matplotlib's ticks nor its tick
    labels: :func:`~.guides.apply_axis_guides` draws ggplot2's axes. A
    polar panel keeps matplotlib's, without those of an axis whose guide
    is ``"none"``."""
    ax._hea_axis_guides = guides
    ax._hea_secondary_views = {
        axis: guides[f"{axis}.sec"]
        for axis in ("x", "y")
        if guides.get(f"{axis}.sec") is not None
    }
    if getattr(ax, "name", None) == "polar":
        return
    ax.tick_params(
        axis="both",
        which="both",
        length=0,
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labeltop=False,
        labelleft=False,
        labelright=False,
    )


def axis_bands(panel_axes) -> dict:
    """By side, the room between the panels and their axis titles where
    no table sizes it: the widest of the panels' drawn axes there at
    their own size (:func:`~._guide_axis.axis_extent`), past the strips
    on that side."""
    from ._guide_axis import axis_extent

    out = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    for ax in panel_axes:
        if not ax.get_visible():
            continue
        offsets = getattr(ax, "_hea_strip_offsets", {})
        for side, widest in out.items():
            grob = getattr(ax, "_hea_axis_grobs", {}).get(side)
            size = offsets.get(side, 0.0)
            if grob is not None and grob.get_visible():
                labels = grob.key()[1]
                size += axis_extent(grob.spec, labels, draw_labels=grob.draw_labels)
            out[side] = max(widest, size)
    return out


def axis_title_texts(plot, build_output, guides) -> dict:
    """``Layout$resolve_label``'s axis titles by side: each panel axis's
    primary title on its axis's side, its secondary axis's title on that
    one's; ``(axis, label)``, none for no title."""
    xlabel, ylabel = _default_labels(plot, build_output)
    if _is_coord_flip(plot.coordinates):
        xlabel, ylabel = ylabel, xlabel
    out = {}
    for axis, title in (("x", xlabel), ("y", ylabel)):
        side, _ = guides[axis]
        if title is not None:
            out[side] = (axis, title)
        sec = guides.get(f"{axis}.sec")
        if sec is not None and sec.title is not None:
            out[sec.side] = (axis, sec.title)
    return out


def add_axis_titles(plot, build_output, panel_axes, bands: dict) -> list:
    """The plot's axis titles (:func:`axis_title_texts`) as
    :class:`~._guide_axis.AxisTitleGrob`s about ``panel_axes``, each
    ``bands[side]`` inches out from the panels, its element
    ``axis.title.<axis>.<side>``; none where that is blank."""
    from ._guide_axis import AxisTitleGrob

    if not panel_axes:
        return []
    guides = getattr(panel_axes[0], "_hea_axis_guides", None) or axis_guides(
        plot, build_output
    )
    out = []
    for side, (axis, label) in axis_title_texts(plot, build_output, guides).items():
        element = plot.theme.get(f"axis.title.{axis}.{side}")
        if not isinstance(element, element_text):
            continue
        grob = AxisTitleGrob(
            panel_axes, side, axis, element, label, bands.get(side, 0.0)
        )
        panel_axes[0].add_artist(grob)
        grob.set_clip_on(False)
        out.append(grob)
    return out


def _coord_view_limits(coord, axis: str):
    """Coord's ``xlim`` / ``ylim`` zoom for ``axis`` (visible axis name)."""
    if coord is None:
        return None
    if _is_coord_flip(coord):
        attr = "ylim" if axis == "x" else "xlim"
    else:
        attr = "xlim" if axis == "x" else "ylim"
    return getattr(coord, attr, None)


def _panel_ranges(plot, build_output, panel_id) -> dict:
    """``coord$backtransform_range(panel_params)`` of a Cartesian panel:
    each position scale's continuous range under the coord's zoom and
    ``expand`` (:meth:`view_range`), keyed by aesthetic, so in the data's
    orientation under coord_flip too."""
    coord = plot.coordinates
    out = {}
    for aes in ("x", "y"):
        sc = _panel_scale(build_output, panel_id, aes)
        if sc is not None and hasattr(sc, "view_range"):
            lo, hi = sc.view_range(
                getattr(coord, f"{aes}lim", None), getattr(coord, "expand", True)
            )
            out[aes] = (float(lo), float(hi))
    return out


def facet_panel_ratios(plot, build_output) -> tuple[list, list]:
    """``Facet$init_gtable``'s panel widths and heights: equal, or with the
    facet's free ``space`` each column as wide as the horizontal range of
    the first row's panels (each row as tall as the vertical range of the
    first column's), in the layout's panel order."""
    from .facets.facet import layout_dims

    layout = build_output.layout
    nrow, ncol = layout_dims(layout)
    widths, heights = [1.0] * ncol, [1.0] * nrow
    space = getattr(plot.facet, "space_free", None) or {"x": False, "y": False}
    across, down = ("y", "x") if _is_coord_flip(plot.coordinates) else ("x", "y")
    for free, axis, index, out in (
        (space["x"], across, "ROW", widths),
        (space["y"], down, "COL", heights),
    ):
        if not free:
            continue
        panels = layout.filter(pl.col(index) == 1)["PANEL"].to_list()
        sizes = []
        for pid in panels:
            r = _panel_ranges(plot, build_output, pid).get(axis)
            sizes.append(abs(r[1] - r[0]) if r is not None else 1.0)
        if len(sizes) == len(out):
            out[:] = sizes
    return widths, heights


def _squish_infinite(df: pl.DataFrame, ranges: dict) -> pl.DataFrame:
    """The coord's ``squish_infinite`` of every x and y aesthetic: ``-Inf``
    and ``Inf`` at the ends of the panel's range on that axis, where every
    coord's ``transform`` (and ``coord_munch``, before it munches) puts
    them."""
    from ._util import X_AES, Y_AES

    exprs = []
    for axis, names in (("x", X_AES), ("y", Y_AES)):
        if axis not in ranges:
            continue
        lo, hi = ranges[axis]
        for c in names:
            if c in df.columns and df[c].dtype.is_float():
                col = pl.col(c)
                exprs.append(
                    pl.when(col == -math.inf)
                    .then(lo)
                    .when(col == math.inf)
                    .then(hi)
                    .otherwise(col)
                    .alias(c)
                )
    return df.with_columns(exprs) if exprs else df


def _polar_panel_ranges(y_scale) -> dict:
    """A polar panel's ranges in the frame its layers are drawn in: theta
    over the whole circle, r over the radial axis :func:`_polar_apply_scales`
    sets (from 0 when the scale's range is positive)."""
    out = {"x": (0.0, 2 * math.pi)}
    if y_scale is not None and hasattr(y_scale, "view_range"):
        lo, hi = y_scale.view_range()
        out["y"] = (0.0 if lo > 0 else float(lo), float(hi))
    return out


def _panel_scale(build_output, panel_id, axis: str):
    """Return the scale that governs ``axis`` on panel ``panel_id``."""
    panel = (
        build_output.panel_scales.get(panel_id) if build_output.panel_scales else None
    )
    if panel is not None:
        sc = panel.get(axis)
        if sc is not None:
            return sc
    if build_output.scales is None:
        return None
    return build_output.scales.get(axis)


def draw_panel_layers(plot, build_output, ax, drawable, panel_id=None) -> None:
    """Draw each layer's rows of panel ``panel_id`` (every row when
    ``None``) on ``ax``, as ``Geom$draw_layer`` draws a layer's panels:
    the axes first records the coord, its orientation and linearity, the
    panel's x and y scales and its ranges (:func:`_panel_ranges`, or the
    polar frame's), then
    each non-empty frame goes through :func:`coord_frame` before its geom
    draws it."""
    coord = plot.coordinates
    pid = 1 if panel_id is None else panel_id
    is_polar = getattr(ax, "name", None) == "polar"
    ax._hea_coord = coord
    # ``Coord$draw_panel``'s ``viewport(clip = )``, made before the layers
    ax._hea_panel_clip = panel_clip(coord)
    ax._hea_coord_flipped = _is_coord_flip(coord)
    ax._hea_coord_linear = bool(getattr(coord, "is_linear", True))
    ax._hea_panel_scales = {a: _panel_scale(build_output, pid, a) for a in ("x", "y")}
    ax._hea_theta_range = None
    if is_polar:
        ax._hea_theta_range = _polar_x_range(_panel_scale(build_output, pid, "x"))
        ax._hea_panel_ranges = _polar_panel_ranges(_panel_scale(build_output, pid, "y"))
    else:
        ax._hea_panel_ranges = _panel_ranges(plot, build_output, pid)
    for i, (layer, df) in enumerate(zip(plot.layers, drawable)):
        if panel_id is not None and "PANEL" in df.columns:
            df = df.filter(pl.col("PANEL") == panel_id)
        if len(df) == 0:
            continue
        df = coord_frame(df, ax)
        with by_layer(i, "converting geom to grob"):
            draw_layer(layer, df, ax, build_output, i)


def coord_frame(df: pl.DataFrame, ax) -> pl.DataFrame:
    """A frame of x and y positions as the panel's coord hands it to a
    geom (what ``coord_munch`` and ``coord$transform`` do before they
    draw): on polar axes theta rescaled to radians, under coord_flip the
    x and y columns swapped, then the coord's ``squish_infinite``."""
    from .coords.flip import flip_columns

    if getattr(ax, "name", None) == "polar":
        theta = getattr(ax, "_hea_theta_range", None)
        if theta is not None:
            df = ax._hea_coord.rescale_theta(df, theta)
    elif getattr(ax, "_hea_coord_flipped", False):
        df = flip_columns(df)
    return _squish_infinite(df, _frame_ranges(ax))


def _frame_ranges(ax) -> dict:
    """The panel's ranges keyed by the columns of the frame a geom gets:
    swapped under coord_flip."""
    ranges = ax._hea_panel_ranges
    if (
        getattr(ax, "_hea_coord_flipped", False)
        and getattr(ax, "name", None) != "polar"
    ):
        return {
            k: v
            for k, v in (("x", ranges.get("y")), ("y", ranges.get("x")))
            if v is not None
        }
    return ranges


def _render_single(plot, build_output, ax, subplotspec=None):
    is_polar = _is_coord_polar(plot.coordinates)
    subplot_kw = {"projection": "polar"} if is_polar else None

    if subplotspec is not None:
        fig = subplotspec.get_gridspec().figure
        ax = fig.add_subplot(
            subplotspec,
            projection="polar" if is_polar else None,
        )
        owns_fig = False
    elif ax is None:
        fig, ax = plt.subplots(subplot_kw=subplot_kw)
        owns_fig = True
    else:
        if is_polar and getattr(ax, "name", None) != "polar":
            raise ValueError(
                "coord_polar() requires a polar axes; got a Cartesian ax. "
                "Pass subplot_kw={'projection': 'polar'} when creating the axes.",
            )
        fig = ax.figure
        owns_fig = False

    is_flipped = _is_coord_flip(plot.coordinates)

    if not is_polar:
        for axis in ("x", "y"):
            scale_aes = ("y" if axis == "x" else "x") if is_flipped else axis
            sc = _panel_scale(build_output, 1, scale_aes)
            if sc is not None:
                sc.setup_axis(ax, axis)

    if is_polar:
        x_scale = _panel_scale(build_output, 1, "x")
        x_range = _polar_x_range(x_scale)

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

    if owns_fig:
        draw_plot_titles(plot, fig, [ax])

    _apply_theme(plot.theme, fig, [ax], owns_fig=owns_fig)

    apply = getattr(plot.coordinates, "apply_to_axes", None)
    if apply is not None:
        apply(ax)

    from .guides import apply_axis_guides, apply_legends

    apply_axis_guides([ax], plot)
    if not is_polar:
        add_axis_titles(plot, build_output, [ax], axis_bands([ax]))
    apply_legends(fig, [ax], plot, build_output)

    if owns_fig:
        fig.tight_layout()
    return fig


def _render_facets(plot, build_output, layout, subplotspec=None):
    from ._block import _hide_redundant_facet_ticks
    from .facets.facet import layout_dims

    facet = plot.facet
    nrow, ncol = layout_dims(layout)

    sharex, sharey = facet.share_axes()
    is_flipped = _is_coord_flip(plot.coordinates)

    widths, heights = facet_panel_ratios(plot, build_output)
    if subplotspec is not None:
        fig = subplotspec.get_gridspec().figure
        sub_gs = subplotspec.subgridspec(
            nrow, ncol, width_ratios=widths, height_ratios=heights
        )
        axes = sub_gs.subplots(sharex=sharex, sharey=sharey, squeeze=False)
        owns_fig = False
    else:
        fig, axes = plt.subplots(
            nrow,
            ncol,
            sharex=sharex,
            sharey=sharey,
            figsize=(3.0 * ncol, 2.5 * nrow),
            squeeze=False,
            gridspec_kw={"width_ratios": widths, "height_ratios": heights},
        )
        owns_fig = True

    drawable = drawable_data(plot, build_output)
    strip_sizes = strip_layer_sizes(plot.theme, facet, layout)
    panel_axes = []
    occupied = set()
    for panel_row in layout.iter_rows(named=True):
        r, c = panel_row["ROW"] - 1, panel_row["COL"] - 1
        occupied.add((r, c))
        panel_ax = axes[r, c]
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

    for r in range(nrow):
        for c in range(ncol):
            if (r, c) not in occupied:
                axes[r, c].set_visible(False)

    is_polar = _is_coord_polar(plot.coordinates)
    if is_polar:
        xlabel, ylabel = _default_labels(plot, build_output)
        if xlabel is not None:
            fig.supxlabel(xlabel)
        if ylabel is not None:
            fig.supylabel(ylabel)

    if owns_fig:
        draw_plot_titles(plot, fig, panel_axes)
    _apply_theme(plot.theme, fig, panel_axes, owns_fig=owns_fig)

    apply = getattr(plot.coordinates, "apply_to_axes", None)
    if apply is not None:
        for panel_ax in panel_axes:
            apply(panel_ax)

    from .guides import apply_axis_guides, apply_legends

    apply_axis_guides(panel_axes, plot)
    _hide_redundant_facet_ticks(
        [list(row) for row in axes],
        sharex,
        sharey,
        len(panel_axes),
        draw_axes=getattr(facet, "draw_axes", None),
        axis_labels=getattr(facet, "axis_labels", None),
    )
    if not is_polar:
        add_axis_titles(plot, build_output, panel_axes, axis_bands(panel_axes))
    apply_legends(fig, panel_axes, plot, build_output)

    if owns_fig:
        fig.tight_layout()
    return fig


def _apply_theme(theme, fig, axes_list, *, owns_fig: bool) -> None:
    if theme is None or not theme.elements:
        return

    if owns_fig:
        _apply_plot_background(theme, fig)

    for ax in axes_list:
        ax.set_axisbelow(True)
        _apply_panel_background(theme, ax)
        _apply_grid(theme, ax)
        _apply_spines(theme, ax)
        if getattr(ax, "name", None) == "polar":
            _apply_ticks_and_text(theme, ax)
            _apply_axis_titles(theme, ax)


def _style_rect(patch, element, **given) -> None:
    """``patch`` drawn as ``element_grob`` draws the ``element_rect``
    (``given`` its arguments), nothing when the element is blank."""
    from ._util import element_rect_gp

    if not isinstance(element, element_rect):
        patch.set(facecolor="none", edgecolor="none", linewidth=0.0)
        return
    patch.set(**element_rect_gp(element, **given))


def _apply_plot_background(theme, fig, bbox=(0.0, 0.0, 1.0, 1.0)) -> None:
    """``plot.background`` over the plot's table (``ggplot_gtable``'s
    ``"background"`` at z = -Inf): ``bbox`` (left, bottom, right, top) in
    figure fraction, the whole figure unless the panels' aspect centres a
    smaller table in it; under everything else, over the figure's own
    patch, which is the device's background."""
    from ._util import element_rect_gp

    element = theme.get("plot.background")
    if not isinstance(element, element_rect):
        return
    x0, y0, x1, y1 = bbox
    fig.add_artist(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            transform=fig.transFigure,
            **element_rect_gp(element),
            clip_on=False,
            zorder=-3,
            gid="background",
        )
    )


def _apply_panel_background(theme, ax) -> None:
    """``panel.background``, the first of the panel's grobs
    (``Coord$render_bg``), as the axes' patch, clipped to the panel when
    the panel is (:func:`panel_clip`)."""
    _style_rect(ax.patch, theme.get("panel.background"))
    ax.patch.set_clip_box(
        ax.bbox if panel_clip(getattr(ax, "_hea_coord", None)) else None
    )


def panel_clip(coord) -> bool:
    """Whether the panel's viewport, ``viewport(clip = coord$clip)``,
    clips: "on" (``TRUE``) does; "off" and "inherit" (``FALSE``) do not,
    the panel's cell clipping nothing; anything else is grid's error."""
    clip = getattr(coord, "clip", "on")
    if clip is True or clip == "on":
        return True
    if clip is False or clip in ("off", "inherit"):
        return False
    raise ValueError("invalid 'clip' value")


def strip_clip(theme) -> bool:
    """Whether a strip clips its background and text: ``strip.clip``
    partially matched to "on", "off" or "inherit" (``assemble_strips``),
    unmatched "inherit"; only "on" clips, a strip's cell clipping
    nothing."""
    from ._util import _pmatch

    clip = theme.get("strip.clip")
    if isinstance(clip, (list, tuple)):
        clip = clip[0]
    return _pmatch(str(clip), ["on", "off", "inherit"]) == 0


def draw_layer(layer, data, ax, build_output, i: int) -> None:
    """Layer ``i``'s ``Geom$draw_layer`` on ``ax`` with its computed geom
    parameters. The layer's artists share one z-order above every earlier
    layer's and below the panel border, so matplotlib, which sorts by
    z-order and keeps insertion order within one, draws them in the order
    grid draws the layers' grobs."""
    params = build_output.geom_params or []
    before = {id(a) for a in ax.get_children()}
    layer.geom.draw_layer(data, ax, params[i] if i < len(params) else {})
    z = 1 + i / 1000
    clip = getattr(ax, "_hea_panel_clip", True)
    for artist in ax.get_children():
        if id(artist) in before:
            continue
        if artist.get_zorder() <= 3:
            artist.set_zorder(z)
        if not clip:
            artist.set_clip_on(False)


def _lineend(elem) -> str:
    """An ``element_line``'s ``lineend``, ``"butt"`` by default."""
    return getattr(elem, "lineend", None) or "butt"


def _apply_grid(theme, ax) -> None:
    """ggplot2's ``guide_grid``: each axis's major and minor grid lines
    (at the axis's major and minor ticks) drawn with
    ``panel.grid.{major,minor}.{x,y}``, none where that is blank."""
    from ..plot._util import CAPSTYLE, lty_style

    for axis_name, mpl_axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        for which in ("major", "minor"):
            elem = theme.get(f"panel.grid.{which}.{axis_name}")
            if not isinstance(elem, element_line):
                mpl_axis.grid(False, which=which)
                continue
            lw = linewidth_points(elem.linewidth)
            mpl_axis.grid(
                True,
                which=which,
                color=r_color(elem.colour),
                linewidth=lw,
                linestyle=lty_style(elem.linetype, lw, _lineend(elem)),
                solid_capstyle=CAPSTYLE[_lineend(elem)],
                dash_capstyle=CAPSTYLE[_lineend(elem)],
                zorder=0,
            )


def _apply_spines(theme, ax) -> None:
    """``panel.border``, a rectangle along the panel's edges above its
    layers (``CoordCartesian$render_fg``), and each drawn axis's line
    (``axis.line.x.bottom``, ``axis.line.y.right``, ... by the axis's
    side) as the spine on its side, which strips there move out with the
    axis; a blank one draws nothing."""
    border = theme.get("panel.border")
    if getattr(ax, "name", None) == "polar":
        polar_spine = ax.spines["polar"]
        if isinstance(border, element_rect):
            polar_spine.set_visible(True)
            polar_spine.set_color(r_color(border.colour))
            polar_spine.set_linewidth(linewidth_points(border.linewidth))
        else:
            polar_spine.set_visible(False)
        return

    old = getattr(ax, "_hea_panel_border", None)
    if old is not None:
        old.remove()
        ax._hea_panel_border = None
    if isinstance(border, element_rect):
        from ._util import element_rect_gp

        rect = Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=ax.transAxes,
            **element_rect_gp(border, fill=float("nan")),
            # the spines' z-order: above every layer
            zorder=2.5,
        )
        ax.add_artist(rect)
        rect.set_clip_on(panel_clip(getattr(ax, "_hea_coord", None)))
        ax._hea_panel_border = rect

    lines = axis_line_sides(ax)
    for side in ("bottom", "left", "top", "right"):
        if side in lines:
            _style_axis_line(theme, ax.spines[side], lines[side], side)
        else:
            ax.spines[side].set_visible(False)


def axis_line_sides(ax) -> dict:
    """The sides of ``ax`` an axis is drawn on, each with its panel axis:
    the drawn primary axes', then the drawn secondary axes'."""
    guides = getattr(ax, "_hea_axis_guides", _DEFAULT_AXIS_GUIDES)
    lines = {}
    for axis_name in ("x", "y"):
        side, drawn = guides[axis_name]
        if drawn:
            lines[side] = axis_name
    for axis_name, view in getattr(ax, "_hea_secondary_views", {}).items():
        if view.drawn:
            lines[view.side] = axis_name
    return lines


def _style_axis_line(theme, spine, axis_name: str, side: str) -> None:
    """An axis's line, ``axis.line.<axis>.<side>``, as the spine on its
    side; a blank one hides it."""
    elem = theme.get(f"axis.line.{axis_name}.{side}")
    if not isinstance(elem, element_line):
        spine.set_visible(False)
        return
    spine.set_visible(True)
    spine.set_color(r_color(elem.colour))
    spine.set_linewidth(linewidth_points(elem.linewidth))
    spine.set_capstyle(_lineend(elem) if _lineend(elem) != "square" else "projecting")


def cap_axis_line(ax, spec, cap: str, key) -> None:
    """``GuideAxis$extract_decor``: the line of the axis ``spec`` cut back
    to its last break (``"upper"``), its first (``"lower"``) or both,
    ``key`` the breaks it draws ticks at (the minor ones with
    ``minor.ticks``); the whole side without any."""
    lims = ax.get_xlim() if spec.aes == "x" else ax.get_ylim()
    lo, hi = min(lims), max(lims)
    if key and cap in ("both", "lower"):
        lo = min(key)
    if key and cap in ("both", "upper"):
        hi = max(key)
    ax.spines[spec.position].set_bounds(lo, hi)


def _apply_ticks_and_text(theme, ax) -> None:
    """The ticks (``axis.ticks.x.bottom``, ``axis.ticks.y.right``, ...,
    by the axis's side, their length ``axis.ticks.length.*``) and the
    tick labels (``axis.text.*``) of each drawn axis."""
    guides = getattr(ax, "_hea_axis_guides", _DEFAULT_AXIS_GUIDES)
    for axis_name in ("x", "y"):
        side, drawn = guides[axis_name]
        if drawn:
            _style_axis_ticks(theme, ax, axis_name, side)


def _style_axis_ticks(theme, ax, axis_name: str, side: str) -> None:
    """The ticks (``axis.ticks.<axis>.<side>``, their length
    ``axis.ticks.length.<axis>.<side>``) and tick labels
    (``axis.text.<axis>.<side>``) of one axis of ``ax``."""
    ticks = theme.get(f"axis.ticks.{axis_name}.{side}")
    kw: dict = {"axis": axis_name, "which": "major"}
    if isinstance(ticks, element_line):
        kw["color"] = r_color(ticks.colour)
        kw["width"] = linewidth_points(ticks.linewidth)
        length = theme.get(f"axis.ticks.length.{axis_name}.{side}")
        kw["length"] = _length_points(length)
    else:
        kw["length"] = 0
    ax.tick_params(**kw)
    ax.tick_params(axis=axis_name, which="minor", length=0)

    text = theme.get(f"axis.text.{axis_name}.{side}")
    kw = {"axis": axis_name, "which": "both"}
    if isinstance(text, element_text):
        kw["labelcolor"] = r_color(text.colour)
        kw["labelsize"] = text.size
    elif axis_name == "x":
        kw.update(labelbottom=False, labeltop=False)
    else:
        kw.update(labelleft=False, labelright=False)
    ax.tick_params(**kw)


def _length_points(length) -> float:
    """A theme length (a unit, or a bare number of points) in matplotlib
    points."""
    from ._unit import is_unit

    if length is None:
        return 0.0
    if is_unit(length):
        return length.inches(0) * 72
    return float(length) * 72 / 72.27


def _apply_axis_titles(theme, ax) -> None:
    """``axis.title.x.bottom`` (``.top``) and ``axis.title.y.left``
    (``.right``), by the axis's side, on the axis labels."""
    guides = getattr(ax, "_hea_axis_guides", _DEFAULT_AXIS_GUIDES)
    x_side, y_side = guides["x"][0], guides["y"][0]
    _apply_label_element(
        ax.xaxis.label, theme.get(f"axis.title.x.{x_side}"), ax, axis="x"
    )
    _apply_label_element(
        ax.yaxis.label, theme.get(f"axis.title.y.{y_side}"), ax, axis="y"
    )


def _apply_text_element(text_artist, elem) -> None:
    """Apply :class:`element_text` styling to a matplotlib ``Text`` artist."""
    if not isinstance(elem, element_text):
        return
    if elem.colour:
        text_artist.set_color(r_color(elem.colour))
    if elem.size:
        text_artist.set_size(elem.size)
    if elem.angle is not None:
        text_artist.set_rotation(elem.angle)
    if elem.family:
        text_artist.set_family(elem.family)
    if elem.face:
        if "bold" in elem.face:
            text_artist.set_weight("bold")
        if "italic" in elem.face:
            text_artist.set_style("italic")


def _apply_label_element(text_artist, elem, ax, *, axis):
    if isinstance(elem, element_blank):
        if axis == "x":
            ax.set_xlabel("")
        else:
            ax.set_ylabel("")
        return
    _apply_text_element(text_artist, elem)


def _strip_rect(theme, fig, ax, name, xy, wh) -> None:
    """A strip's background, ``element_render`` of ``name``
    (``strip.background.x`` or ``.y``) over the strip's cell (``xy``,
    ``wh`` in ``ax``'s axes fraction), clipped to that cell when the strip
    clips (:func:`strip_clip`); behind the axes' content; nothing when the
    element is blank."""
    from matplotlib.transforms import Bbox, TransformedBbox

    from ._util import element_rect_gp

    element = theme.get(name)
    if not isinstance(element, element_rect):
        return
    rect = Rectangle(
        xy, wh[0], wh[1], transform=ax.transAxes, **element_rect_gp(element), zorder=-1
    )
    rect.set_gid(name)
    if strip_clip(theme):
        rect.set_clip_box(TransformedBbox(Bbox.from_bounds(*xy, *wh), ax.transAxes))
    else:
        rect.set_clip_on(False)
    fig.add_artist(rect)


def strip_layer_sizes(theme, facet, layout) -> dict:
    """``assemble_strips``' size of one strip across each side the facet
    has strips on (its height on top or below, its width beside): the
    largest ``titleGrob`` extent, margins included, of every label there,
    set in ``strip.text.x.top``, ``.x.bottom``, ``.y.left`` or
    ``.y.right``; 0 where that element is blank."""
    from ._guide_legend import title_extent

    labels: dict = {}
    for row in layout.iter_rows(named=True):
        for side, lines in facet.panel_labels(row, layout).items():
            labels.setdefault(side, []).extend(lines)
    out = {}
    for side, texts in labels.items():
        xy = "x" if side in ("top", "bottom") else "y"
        element = theme.get(f"strip.text.{xy}.{side}")
        if not isinstance(element, element_text) or not texts:
            out[side] = 0.0
            continue
        k = 1 if xy == "x" else 0
        out[side] = max(title_extent(element, str(t))[k] for t in texts)
    return out


def strip_extents(theme, facet, layout) -> dict:
    """By side, the room the facet's strips take there: the most strips
    a panel stacks on that side times :func:`strip_layer_sizes`'s size."""
    sizes = strip_layer_sizes(theme, facet, layout)
    out: dict = {}
    for row in layout.iter_rows(named=True):
        for side, lines in facet.panel_labels(row, layout).items():
            out[side] = max(out.get(side, 0.0), len(lines) * sizes.get(side, 0.0))
    return out


def draw_panel_strips(theme, ax, strips: dict, sizes: dict) -> None:
    """A facet panel's strips (``Facet.panel_labels``): on each side a
    strip per line, each ``sizes[side]`` across
    (:func:`strip_layer_sizes`), stacked out from the panel as
    ``assemble_strips``' gtable stacks them (the first line outermost on
    top and beside, nearest the panel below), each its
    ``strip.background.*`` with its ``strip.text.*`` in it, both clipped
    to the strip when it clips (:func:`strip_clip`); the axes on a
    strip's side sit past them (``strip.placement = "inside"``)."""
    from matplotlib.transforms import Bbox, TransformedBbox

    from ._guide_legend import element_text_grob

    fig = ax.figure
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    pos = ax.get_position()
    x0, x1, y0, y1 = pos.x0 * fig_w, pos.x1 * fig_w, pos.y0 * fig_h, pos.y1 * fig_h
    if x1 <= x0 or y1 <= y0:
        return
    clip = strip_clip(theme)
    for side, lines in strips.items():
        size, n = sizes.get(side, 0.0), len(lines)
        if not n or size <= 0:
            continue
        xy = "x" if side in ("top", "bottom") else "y"
        element = theme.get(f"strip.text.{xy}.{side}")
        for i, line in enumerate(lines):
            k = i if side == "bottom" else n - 1 - i
            cell = {
                "top": (x0, y1 + k * size, x1, y1 + (k + 1) * size),
                "bottom": (x0, y0 - (k + 1) * size, x1, y0 - k * size),
                "left": (x0 - (k + 1) * size, y0, x0 - k * size, y1),
                "right": (x1 + k * size, y0, x1 + (k + 1) * size, y1),
            }[side]
            cx0, cy0, cx1, cy1 = cell
            _strip_rect(
                theme,
                fig,
                ax,
                f"strip.background.{xy}",
                ((cx0 - x0) / (x1 - x0), (cy0 - y0) / (y1 - y0)),
                ((cx1 - cx0) / (x1 - x0), (cy1 - cy0) / (y1 - y0)),
            )
            if not isinstance(element, element_text):
                continue
            text = element_text_grob(
                ax, element, line, *cell, 2.0, transform=fig.dpi_scale_trans
            )
            text.set_gid(f"strip.text.{xy}.{side}")
            if clip:
                box = TransformedBbox(Bbox.from_extents(*cell), fig.dpi_scale_trans)
                text.set_clip_box(box)
                text.set_clip_on(True)
        _move_axes_past_strip(ax, side, n * size)


def _move_axes_past_strip(ax, side: str, thick_in: float) -> None:
    """The axis on a strip's ``side`` of ``ax`` moved out by the strip's
    thickness: its line (the spine) and its ticks and labels, which
    :class:`~._guide_axis.AxisGrob` starts past ``_hea_strip_offsets``."""
    offsets = dict(getattr(ax, "_hea_strip_offsets", {}))
    offsets[side] = thick_in
    ax._hea_strip_offsets = offsets
    if side in axis_line_sides(ax):
        ax.spines[side].set_position(("outward", thick_in * 72.0))


def _default_labels(plot, build_output=None):
    """The x and y titles ``Layout$resolve_label`` draws: ``make_title`` of
    the axis guide's title, the scale's name and the plot's label
    (``setup_plot_labels``'s, the ``labs()`` first); None for no title.
    Polar axes take only a ``labs()`` title."""
    from ._util import _WAIVER
    from .guides import GuideAxis, resolve_guide
    from .labels import make_title, scale_title

    labels = getattr(build_output, "labels", None) or {}
    scales = getattr(build_output, "scales", None) or {}
    is_polar = type(getattr(plot, "coordinates", None)).__name__ == "CoordPolar"
    flipped = _is_coord_flip(getattr(plot, "coordinates", None))
    out = []
    for axis in ("x", "y"):
        if is_polar:
            title = plot.labels.get(axis) if axis in plot.labels else None
        else:
            sc = scales.get(axis)
            name = scale_title(sc) if sc is not None else _WAIVER
            panel_axis = ("y" if axis == "x" else "x") if flipped else axis
            guide = resolve_guide(plot, panel_axis, sc)
            guide_title = guide.title if isinstance(guide, GuideAxis) else _WAIVER
            title = make_title(guide_title, name, labels.get(axis))
        out.append(None if title is None else str(title))
    return out[0], out[1]


def title_row_height(theme, name: str, label) -> float:
    """The height, in inches, of the row ``ggplot_gtable`` gives a plot's
    title, subtitle or caption: ``element_render`` of the element
    ``name`` (``plot.title``, ...) with ``label``, a ``titleGrob`` with
    its margins on all sides; nothing without a label or for a blank
    element."""
    from ._guide_legend import title_extent

    element = theme.get(name)
    if label is None or not isinstance(element, element_text):
        return 0.0
    return title_extent(element, str(label))[1]


_TAG_POSITIONS = [
    "topleft",
    "top",
    "topright",
    "left",
    "right",
    "bottomleft",
    "bottom",
    "bottomright",
]


@dataclass
class PlotTag:
    """``table_add_tag``'s resolved tag: its element and label, its
    position (a string, or two numbers in npc), its location, the sides a
    string position touches, and the grob's width and height in inches."""

    element: object
    label: str
    position: object
    location: str
    top: bool
    left: bool
    right: bool
    bottom: bool
    width: float
    height: float


def plot_tag(plot) -> PlotTag | None:
    """``table_add_tag``'s tag of ``plot``: None without a ``tag`` label
    or for a blank ``plot.tag``. The position is ``plot.tag.position``
    (``"topleft"``), the location ``plot.tag.location``, by default
    ``"plot"`` for a numeric position and ``"margin"`` for a string. A
    numeric position in the margin, one of other than two numbers and an
    unknown string are R's errors, called ``theme()``."""
    from ._guide_legend import title_extent
    from ._util import AsIs, arg_match0, check_length, with_call

    label = (plot.labels or {}).get("tag")
    if label is None or (not isinstance(label, str) and len(label) < 1):
        return None
    theme = plot.theme
    element = theme.get("plot.tag")
    if not isinstance(element, element_text):
        return None
    position = theme.get("plot.tag.position")
    if position is None:
        position = "topleft"
    numeric = not isinstance(position, str)
    location = theme.get("plot.tag.location")
    if location is None:
        location = "plot" if numeric else "margin"
    try:
        if numeric:
            if location == "margin":
                raise ValueError(
                    "A <numeric> `plot.tag.position` cannot be used with "
                    '`"margin"` as `plot.tag.location`.'
                )
            check_length(position, 2, arg=AsIs("A <numeric> `plot.tag.position`"))
            position = (float(position[0]), float(position[1]))
            top = left = right = bottom = False
        else:
            position = arg_match0(position, _TAG_POSITIONS, "plot.tag.position")
            top = position in ("topleft", "top", "topright")
            left = position in ("topleft", "left", "bottomleft")
            right = position in ("topright", "right", "bottomright")
            bottom = position in ("bottomleft", "bottom", "bottomright")
    except ValueError as e:
        raise with_call(e, "theme") from None
    if isinstance(label, str):
        text = label
    else:
        text = "\n".join(str(v) for v in label)
    width, height = title_extent(element, text)
    return PlotTag(
        element, text, position, location, top, left, right, bottom, width, height
    )


def tag_margins(plot) -> dict:
    """The inches ``table_add_tag`` gives the tag in the plot's table by
    side: in the margin location, its height above or below the table
    and its width left or right of it, by the sides its position
    touches; nothing elsewhere."""
    out = {"top": 0.0, "left": 0.0, "right": 0.0, "bottom": 0.0}
    tag = plot_tag(plot)
    if tag is None or tag.location in ("plot", "panel"):
        return out
    if tag.top:
        out["top"] = tag.height
    if tag.left:
        out["left"] = tag.width
    if tag.right:
        out["right"] = tag.width
    if tag.bottom:
        out["bottom"] = tag.height
    return out


def draw_plot_tag(plot, fig, panel_axes, table_bbox) -> None:
    """``table_add_tag``'s tag drawn in the plot's table, ``table_bbox``
    (left, bottom, right, top in figure fraction, inside ``plot.margin``):
    in the margin location in the cell its sides give (the corner, or the
    row or column along the table), justified there; in the plot (or the
    panels) location at its own place in the table (or in the panels' top
    or bottom row and left or right column), ``hjust`` and ``vjust`` of
    its size in from the sides it touches. Drawn with gid ``tag``."""
    from ._guide_legend import element_text_grob
    from ._util import with_call

    tag = plot_tag(plot)
    if tag is None or not panel_axes:
        return
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    x0, y0, x1, y1 = table_bbox
    x0, x1, y0, y1 = x0 * fig_w, x1 * fig_w, y0 * fig_h, y1 * fig_h
    x = y = None
    if tag.location in ("plot", "panel"):
        if tag.location == "panel":
            boxes = [ax.get_position() for ax in panel_axes]
            x0 = min(b.x0 for b in boxes) * fig_w
            x1 = max(b.x1 for b in boxes) * fig_w
            y0 = min(b.y0 for b in boxes) * fig_h
            y1 = max(b.y1 for b in boxes) * fig_h
            # the panels' top (bottom) row and left (right) column
            if tag.top:
                y0 = min(b.y0 for b in boxes if b.y1 * fig_h >= y1 - 1e-9) * fig_h
            if tag.bottom:
                y1 = max(b.y1 for b in boxes if b.y0 * fig_h <= y0 + 1e-9) * fig_h
            if tag.left:
                x1 = max(b.x1 for b in boxes if b.x0 * fig_w <= x0 + 1e-9) * fig_w
            if tag.right:
                x0 = min(b.x0 for b in boxes if b.x1 * fig_w >= x1 - 1e-9) * fig_w
        if isinstance(tag.position, tuple):
            x = x0 + tag.position[0] * (x1 - x0)
            y = y0 + tag.position[1] * (y1 - y0)
        else:
            hjust = 0.5 if tag.element.hjust is None else float(tag.element.hjust)
            if tag.right or tag.left:
                x = (
                    x1 - (1 - hjust) * tag.width
                    if tag.right
                    else x0 + (1 - hjust) * tag.width
                )
            else:
                x = x0 + hjust * (x1 - x0)
            if not (tag.top or tag.bottom):
                # R's `unit(vjust, "npc")` reads a `vjust` its branch never
                # set
                raise with_call(ValueError("object 'vjust' not found"), "table_add_tag")
            vjust = 0.5 if tag.element.vjust is None else float(tag.element.vjust)
            y = (
                y1 - (1 - vjust) * tag.height
                if tag.top
                else y0 + (1 - vjust) * tag.height
            )
    else:
        if tag.top:
            y0 = y1 - tag.height
        if tag.bottom:
            y1 = y0 + tag.height
        if tag.left:
            x1 = x0 + tag.width
        if tag.right:
            x0 = x1 - tag.width
    artist = element_text_grob(
        panel_axes[0],
        tag.element,
        tag.label,
        x0,
        y0,
        x1,
        y1,
        3.0,
        x=None if x is None else [x],
        y=None if y is None else [y],
        transform=fig.dpi_scale_trans,
    )
    if artist is not None:
        artist.set_gid("tag")


def draw_plot_titles(plot, fig, panel_axes, table_bbox=(0.0, 0.0, 1.0, 1.0)) -> None:
    """``ggplot_gtable``'s title, subtitle and caption in the plot's
    table, ``table_bbox`` (left, bottom, right, top in figure fraction):
    the title's row at its top, the subtitle's below it and the caption's
    at its foot, each :func:`title_row_height` tall, spanning the panels'
    columns (``plot.title.position``, ``plot.caption.position``
    ``"panel"``) or the whole table (``"plot"``), and the ``titleGrob``
    justified in that cell. They are drawn on the first panel's axes in
    figure inches, with gids ``title``, ``subtitle`` and ``caption``."""
    from ._guide_legend import element_text_grob

    labels = plot.labels or {}
    theme = plot.theme
    if not panel_axes:
        return
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    left, bottom, right, top = table_bbox
    left, right, bottom, top = left * fig_w, right * fig_w, bottom * fig_h, top * fig_h
    boxes = [ax.get_position() for ax in panel_axes]
    panels = (min(b.x0 for b in boxes) * fig_w, max(b.x1 for b in boxes) * fig_w)

    def span(position: str):
        return (left, right) if theme.get(position) == "plot" else panels

    rows = []
    for key, name in (("title", "plot.title"), ("subtitle", "plot.subtitle")):
        h = title_row_height(theme, name, labels.get(key))
        if h > 0:
            rows.append((key, name, top - h, top, span("plot.title.position")))
            top -= h
    h = title_row_height(theme, "plot.caption", labels.get("caption"))
    if h > 0:
        rows.append(
            (
                "caption",
                "plot.caption",
                bottom,
                bottom + h,
                span("plot.caption.position"),
            )
        )
    for key, name, y0, y1, (x0, x1) in rows:
        artist = element_text_grob(
            panel_axes[0],
            theme.get(name),
            str(labels[key]),
            x0,
            y0,
            x1,
            y1,
            3.0,
            transform=fig.dpi_scale_trans,
        )
        if artist is not None:
            artist.set_gid(key)

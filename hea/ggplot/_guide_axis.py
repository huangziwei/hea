"""ggplot2's ``GuideAxis`` (guide-axis.R) for a Cartesian panel's axis.

An axis is drawn as ggplot2 draws it, not as matplotlib's tick marks and
labels: ``setup_elements`` and ``override_elements`` resolve its elements
for its aesthetic and side (the guide's own theme added to the plot's,
``label_angle_heuristic`` for an ``angle``, no length for blank ticks);
``measure_grobs`` sizes it across its side (the longer tick, a spacer, each
row of labels as its ``titleGrob`` measures, and no title); and
``assemble_drawing`` lays it out from the panel's edge outward, the ticks
(``Guide$build_ticks``' polylines from their tips to the edge) and then
each row of labels (``draw_axis_labels``, ``n.dodge`` rows, in
``axis_label_priority`` order with ``check.overlap``), with any room the
axis's cell has beyond its own size shared by the null units around the
labels by the text's justification.

The breaks are the panel axis's own: matplotlib's axis keeps the positions
and labels the scale gave it, and draws neither.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.transforms import Bbox

_OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
# along each side, the outward direction from the panel's edge
_OUTWARD = {"top": 1.0, "bottom": -1.0, "left": -1.0, "right": 1.0}


@dataclass(frozen=True)
class AxisSpec:
    """One axis guide's parameters and elements: the panel axis it runs
    along (``aes``, "x" horizontal), its side, the line, ticks and minor
    ticks (None when blank), their lengths in inches, the labels' text
    element (None when blank) and the guide's ``n.dodge``,
    ``check.overlap`` and ``minor.ticks``."""

    aes: str
    position: str
    line: object
    ticks: object
    minor: object
    major_length: float
    minor_length: float
    text: object
    n_dodge: int = 1
    check_overlap: bool = False
    minor_ticks: bool = False

    @property
    def vertical(self) -> bool:
        return self.position in ("left", "right")


def _length_in(value) -> float:
    """A theme length (a unit, or a bare number of points) in inches."""
    from ._unit import is_unit

    if value is None:
        return 0.0
    if is_unit(value):
        return float(value.inches(0))
    return float(value) / 72.27


def axis_spec(theme, aes: str, position: str, guide=None) -> AxisSpec:
    """``GuideAxis$setup_elements`` and ``override_elements``: the
    ``axis.line``, ``axis.text``, ``axis.ticks``, ``axis.minor.ticks``,
    ``axis.ticks.length`` and ``axis.minor.ticks.length`` elements suffixed
    ``.<aes>.<position>`` from the plot's ``theme`` with the guide's own
    added; the text turned by the guide's ``angle``
    (``label_angle_heuristic``); no major length when the ticks are blank
    and no minor length when the minor ticks are blank or not drawn."""
    from .guides import GuideAxis, _label_angle_heuristic
    from .theme import element_line, element_text

    if not isinstance(guide, GuideAxis):
        guide = GuideAxis()
    if guide.theme is not None:
        theme = theme + guide.theme
    suffix = f"{aes}.{position}"

    def get(name):
        return theme.get(f"{name}.{suffix}")

    line, ticks, minor, text = (
        get("axis.line"),
        get("axis.ticks"),
        get("axis.minor.ticks"),
        get("axis.text"),
    )
    text = _label_angle_heuristic(text, position, guide.angle)
    major_length = _length_in(get("axis.ticks.length"))
    minor_length = _length_in(get("axis.minor.ticks.length"))
    if not isinstance(ticks, element_line):
        ticks, major_length = None, 0.0
    if not isinstance(minor, element_line) or not guide.minor_ticks:
        minor_length = 0.0
    if not isinstance(minor, element_line):
        minor = None
    return AxisSpec(
        aes=aes,
        position=position,
        line=line if isinstance(line, element_line) else None,
        ticks=ticks,
        minor=minor,
        major_length=major_length,
        minor_length=minor_length,
        text=text if isinstance(text, element_text) else None,
        n_dodge=int(guide.n_dodge or 1),
        check_overlap=bool(guide.check_overlap),
        minor_ticks=bool(guide.minor_ticks),
    )


def dodge_rows(n: int, n_dodge: int) -> list:
    """``build_labels``' rows: label ``i`` (0-based) in row ``i %
    n_dodge``, each row's indices in order, only the rows with a label
    (``split(seq_len(n), rep(seq_len(n.dodge), length.out = n))``)."""
    n_dodge = max(int(n_dodge), 1)
    return [list(range(i, n, n_dodge)) for i in range(min(n_dodge, n))]


def axis_label_priority(n: int) -> list:
    """``axis_label_priority``: the first, the last, then the middle of
    each interval recursively (0-based indices)."""
    if n <= 0:
        return []

    def between(x: int, y: int) -> list:
        m = y - x + 1
        if m <= 2:
            return []
        mid = x - 1 + (m + 1) // 2
        return [mid, *between(x, mid), *between(mid, y)]

    return [i - 1 for i in (1, n, *between(1, n))]


def axis_sizes(spec: AxisSpec, labels, *, draw_labels: bool = True) -> list:
    """``GuideAxis$measure_grobs`` in inches, from the panel outward: the
    longest tick (``max(0, major, minor)``), the spacer (``max(0,
    -diff(range))``), each row of labels (its ``titleGrob``'s height
    across a horizontal axis, width beside a vertical one, margins
    included; one empty row without labels) and the title (none)."""
    from ._guide_legend import title_extent

    ticks = [0.0, spec.major_length]
    if spec.minor_ticks and spec.minor is not None:
        ticks.append(spec.minor_length)
    length = max(ticks)
    spacer = max(0.0, -(max(ticks) - min(ticks)))
    labels = list(labels or [])
    rows = (
        [[labels[i] for i in row] for row in dodge_rows(len(labels), spec.n_dodge)]
        if draw_labels and spec.text is not None and labels
        else [[]]
    )
    sizes = []
    for row in rows:
        width, height = title_extent(
            spec.text, row, margin_x=spec.vertical, margin_y=not spec.vertical
        )
        sizes.append(width if spec.vertical else height)
    return [length, spacer, *sizes, 0.0]


def axis_extent(spec: AxisSpec, labels, *, draw_labels: bool = True) -> float:
    """The axis's size across its side: ``gtable_width`` (``_height``) of
    its table, the sum of :func:`axis_sizes`."""
    return float(sum(axis_sizes(spec, labels, draw_labels=draw_labels)))


def _near_null(spec: AxisSpec) -> float:
    """The weight of the null unit between the ticks and the labels
    (``assemble_drawing``'s padding by the text's rotated justification);
    the one beyond the labels has the rest."""
    from ._guide_legend import rotate_just

    if spec.text is None:
        return 0.0
    element = spec.text
    hjust = 0.5 if element.hjust is None else float(element.hjust)
    vjust = 0.5 if element.vjust is None else float(element.vjust)
    jh, jv = rotate_just(float(element.angle or 0.0), hjust, vjust)
    return {"bottom": 1 - jv, "top": jv, "left": 1 - jh, "right": jh}[spec.position]


class AxisGrob(Artist):
    """One axis of a panel, laid out when drawn as ggplot2's axis guide
    lays it out in its cell: ``cell`` the room across the side the plot's
    table gives it (inches; None for its own size), ``draw_labels``
    whether it keeps its labels (``censor_labels``). The breaks are the
    panel axis's, or ``breaks`` — ``(positions, labels)`` in the panel's
    data — for a secondary axis; those outside the panel's range are
    dropped when ``censor`` (``Guide$extract_key`` censors a continuous
    scale's breaks, not a discrete one's). After a draw, ``ticks`` holds
    the drawn ticks ``(kind, [(tip, edge)])`` in display units and
    ``texts`` the label rows' text grobs."""

    def __init__(
        self, spec: AxisSpec, *, breaks=None, cell=None, draw_labels=True, censor=True
    ):
        super().__init__()
        self.spec = spec
        self.breaks = breaks
        self.cell = cell
        self.draw_labels = draw_labels
        self.censor = censor
        self.ticks: list = []
        self.texts: list = []
        self.set_zorder(2.6)

    def _mpl_axis(self):
        return self.axes.xaxis if self.spec.aes == "x" else self.axes.yaxis

    def key(self) -> tuple[list, list, list]:
        """The major breaks' positions and labels and the minor breaks'
        positions in the panel's data, within its range: the secondary
        axis's given ones, else what the scale put on the panel's axis
        (the minor ones without those at a major break)."""
        if self.breaks is not None:
            positions, labels = self.breaks
            major = [(float(p), str(lab)) for p, lab in zip(positions, labels)]
            minor: list = []
        else:
            axis = self._mpl_axis()
            locs = [float(v) for v in axis.get_majorticklocs()]
            texts = axis.major.formatter.format_ticks(locs) if locs else []
            major = list(zip(locs, (str(t) for t in texts)))
            minor = (
                [float(v) for v in axis.get_minorticklocs()]
                if self.spec.minor_ticks
                else []
            )
        inside = (
            self._inside([p for p, _ in major] + minor)
            if self.censor
            else [True] * (len(major) + len(minor))
        )
        kept = [m for m, ok in zip(major, inside[: len(major)]) if ok]
        minor = [v for v, ok in zip(minor, inside[len(major) :]) if ok]
        majors = {p for p, _ in kept}
        minor = [v for v in minor if v not in majors]
        return [p for p, _ in kept], [lab for _, lab in kept], minor

    def _along(self, positions) -> np.ndarray:
        """Data positions along the axis in display units."""
        ax = self.axes
        values = np.asarray(positions, dtype=float)
        if values.size == 0:
            return values
        if self.spec.aes == "x":
            other = np.full(values.size, ax.get_ylim()[0])
            return ax.transData.transform(np.column_stack([values, other]))[:, 0]
        other = np.full(values.size, ax.get_xlim()[0])
        return ax.transData.transform(np.column_stack([other, values]))[:, 1]

    def _inside(self, positions) -> list:
        if not positions:
            return []
        bbox = self.axes.bbox
        lo, hi = (bbox.x0, bbox.x1) if self.spec.aes == "x" else (bbox.y0, bbox.y1)
        span = hi - lo
        tol = 1e-9 * max(abs(span), 1.0)
        along = self._along(positions)
        return [bool(np.isfinite(v) and lo - tol <= v <= hi + tol) for v in along]

    def _layout(self, renderer):
        """The ticks and label rows in display units: ``(ticks, rows,
        extent)``, ``ticks`` each kind's segments from tip to edge, ``rows``
        each label row's ``(indices, (x0, y0, x1, y1))`` cell, ``extent``
        the axis's bounding box."""
        spec = self.spec
        ax = self.axes
        px = renderer.points_to_pixels(72.0)
        positions, labels, minor = self.key()
        sizes = axis_sizes(spec, labels, draw_labels=self.draw_labels)
        own = sum(sizes)
        extra = max(0.0, (self.cell or 0.0) - own)
        bbox = ax.bbox
        side = spec.position
        out = _OUTWARD[side]
        edge = {"top": bbox.y1, "bottom": bbox.y0, "left": bbox.x0, "right": bbox.x1}[
            side
        ]
        # past the strips on its side (``strip.placement = "inside"``)
        edge += out * getattr(ax, "_hea_strip_offsets", {}).get(side, 0.0) * px

        def segments(along, length):
            tip = edge + out * length * px
            if spec.vertical:
                return [[(tip, a), (edge, a)] for a in along]
            return [[(a, tip), (a, edge)] for a in along]

        ticks = []
        if spec.ticks is not None and positions:
            ticks.append(("major", segments(self._along(positions), spec.major_length)))
        if spec.minor_ticks and spec.minor is not None and minor:
            ticks.append(("minor", segments(self._along(minor), spec.minor_length)))

        rows = []
        offset = sizes[0] + sizes[1] + extra * _near_null(spec)
        label_rows = (
            dodge_rows(len(labels), spec.n_dodge)
            if self.draw_labels and spec.text is not None and labels
            else []
        )
        for k, row in enumerate(label_rows):
            size = sizes[2 + k]
            a, b = edge + out * offset * px, edge + out * (offset + size) * px
            lo, hi = min(a, b), max(a, b)
            if spec.vertical:
                cell = (lo, bbox.y0, hi, bbox.y1)
            else:
                cell = (bbox.x0, lo, bbox.x1, hi)
            rows.append((row, cell))
            offset += size
        reach = edge + out * max(own, self.cell or 0.0) * px
        lo, hi = min(edge, reach), max(edge, reach)
        extent = (
            Bbox.from_extents(lo, bbox.y0, hi, bbox.y1)
            if spec.vertical
            else Bbox.from_extents(bbox.x0, lo, bbox.x1, hi)
        )
        return ticks, rows, extent, positions, labels

    def get_window_extent(self, renderer=None):
        if renderer is None:
            renderer = self.get_figure(root=True)._get_renderer()
        if not self.get_visible():
            return Bbox.null()
        return self._layout(renderer)[2]

    def draw(self, renderer):
        if not self.get_visible():
            return
        from ._glyph import _rgba
        from ._guide_legend import text_grob
        from ._util import element_line_gp
        from .geoms._curvegrob import (
            LineGp,
            _draw_heads,
            _draw_lines,
            arrow_heads,
            figure_device,
        )

        spec = self.spec
        fig = self.get_figure(root=True)
        ticks, rows, _, positions, labels = self._layout(renderer)
        self.ticks = ticks
        self.texts = []
        for kind, segs in ticks:
            element = spec.ticks if kind == "major" else spec.minor
            gp = element_line_gp(element)
            fill = getattr(element, "arrow_fill", None)
            line_gp = LineGp(
                np.array([gp["color"]]),
                _rgba([element.colour if fill is None else fill], [None]),
                [gp["linewidth"]],
                [gp["linestyle"]],
                element.lineend or "round",
                element.linejoin or "round",
            )
            _draw_lines(self, renderer, list(enumerate(segs)), line_gp)
            arrow = getattr(element, "arrow", None)
            if arrow is not None and arrow is not False:
                dev = figure_device(fig)
                px = renderer.points_to_pixels(72.0)
                length = spec.major_length if kind == "major" else spec.minor_length
                bbox = self.axes.bbox
                long_ = bbox.height if spec.vertical else bbox.width
                vp = (long_ / px * 2.54, abs(length) * 2.54)
                if spec.vertical:
                    vp = vp[::-1]
                heads = []
                for i, seg in enumerate(segs):
                    xs = [p[0] for p in seg]
                    ys = [p[1] for p in seg]
                    for verts, head in arrow_heads(
                        xs, ys, arrow, i, True, True, dev, vp
                    ):
                        heads.append((i, verts, head))
                _draw_heads(self, renderer, heads, line_gp)
        if rows:
            # the labels in figure inches, where their margins are
            per_in = renderer.points_to_pixels(72.0)
            along = self._along(positions) / per_in
            for row, (x0, y0, x1, y1) in rows:
                order = axis_label_priority(len(row)) if spec.check_overlap else None
                idx = [row[i] for i in order] if order is not None else row
                cx0, cy0, cx1, cy1 = (v / per_in for v in (x0, y0, x1, y1))
                at = along[idx]
                kwargs = {"y": at} if spec.vertical else {"x": at}
                text = text_grob(
                    spec.text,
                    [labels[i] for i in idx],
                    cx0,
                    cy0,
                    cx1,
                    cy1,
                    margin_x=spec.vertical,
                    margin_y=not spec.vertical,
                    check_overlap=spec.check_overlap,
                    **kwargs,
                )
                text.set_transform(fig.dpi_scale_trans)
                text.set_figure(self.get_figure(root=False))
                text.axes = self.axes
                text.set_clip_on(False)
                text.draw(renderer)
                self.texts.append(text)
        self.stale = False


def axis_grobs(ax) -> dict:
    """The axis grobs drawn on panel ``ax``, by side."""
    return getattr(ax, "_hea_axis_grobs", {})


_TITLE_GIDS = {"bottom": "xlab-b", "top": "xlab-t", "left": "ylab-l", "right": "ylab-r"}


def axis_title_size(element, axis: str, label) -> float:
    """An axis title's size across its side: its ``titleGrob``'s height
    for an x title (margins above and below), width for a y title
    (margins beside); none for no label or a blank element."""
    from ._guide_legend import title_extent
    from .theme import element_text

    if label is None or not isinstance(element, element_text):
        return 0.0
    width, height = title_extent(
        element, str(label), margin_x=axis == "y", margin_y=axis == "x"
    )
    return width if axis == "y" else height


class AxisTitleGrob(Artist):
    """An axis title as ``Facet$draw_labels`` places it: the
    ``titleGrob`` ``Layout$render_labels`` makes of ``element`` in its own
    row (``xlab-t``, ``xlab-b``) across the panels' columns, or column
    (``ylab-l``, ``ylab-r``) along their rows, ``band`` inches out from the
    panels (the axes and strips between), laid out when drawn about the
    panels' extent. After a draw, ``text`` holds its text grob."""

    def __init__(self, panel_axes, side: str, axis: str, element, label, band: float):
        super().__init__()
        self.panel_axes = list(panel_axes)
        self.side = side
        self.axis = axis
        self.element = element
        self.label = str(label)
        self.band = band
        self.size = axis_title_size(element, axis, label)
        self.text = None
        self.set_gid(_TITLE_GIDS[side])
        self.set_zorder(3.0)

    def _cell(self, renderer):
        """The title's cell in display units."""
        px = renderer.points_to_pixels(72.0)
        boxes = [a.bbox for a in self.panel_axes if a.get_visible()] or [self.axes.bbox]
        x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
        y0, y1 = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
        band, size = self.band * px, self.size * px
        return {
            "bottom": (x0, y0 - band - size, x1, y0 - band),
            "top": (x0, y1 + band, x1, y1 + band + size),
            "left": (x0 - band - size, y0, x0 - band, y1),
            "right": (x1 + band, y0, x1 + band + size, y1),
        }[self.side]

    def get_window_extent(self, renderer=None):
        if renderer is None:
            renderer = self.get_figure(root=True)._get_renderer()
        if not self.get_visible() or self.size <= 0:
            return Bbox.null()
        return Bbox.from_extents(*self._cell(renderer))

    def draw(self, renderer):
        if not self.get_visible() or self.size <= 0:
            return
        from ._guide_legend import text_grob

        fig = self.get_figure(root=True)
        px = renderer.points_to_pixels(72.0)
        x0, y0, x1, y1 = (v / px for v in self._cell(renderer))
        text = text_grob(
            self.element,
            self.label,
            x0,
            y0,
            x1,
            y1,
            margin_x=self.axis == "y",
            margin_y=self.axis == "x",
        )
        if text is None:
            return
        text.set_transform(fig.dpi_scale_trans)
        text.set_figure(self.get_figure(root=False))
        text.axes = self.axes
        text.set_clip_on(False)
        text.draw(renderer)
        self.text = text
        self.stale = False

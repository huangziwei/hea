"""Off-screen measurement of decoration sizes (in inches).

The patchwork-gtable layout engine needs to know cell sizes BEFORE it
allocates the figure's gridspec. matplotlib gives text extents only via
a renderer, so we keep a lazy off-screen Agg figure as a measurement
surface — every leaf plot, every composition pass queries through it.

All public sizes are returned in inches (matplotlib uses pixels with a
``dpi`` divisor; we hide that here). Dpi-independence matters because
the final figure may render at a different dpi than our measurement
surface — physical inches are the invariant.
"""

from __future__ import annotations

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

_MEASURE_DPI = 100.0
_measure_fig: Figure | None = None


def _figure() -> Figure:
    global _measure_fig
    if _measure_fig is None:
        fig = Figure(figsize=(1.0, 1.0), dpi=_MEASURE_DPI)
        FigureCanvasAgg(fig)
        _measure_fig = fig
    return _measure_fig


BASE_SIZE_PT = 11.0
TITLE_SIZE_PT = BASE_SIZE_PT * 1.2  # plot.title — bold, 1.2× base
SUBTITLE_SIZE_PT = BASE_SIZE_PT  # plot.subtitle — base size, regular weight
AXIS_TITLE_SIZE_PT = BASE_SIZE_PT  # axis.title
AXIS_TEXT_SIZE_PT = BASE_SIZE_PT * 0.8  # axis.text
CAPTION_SIZE_PT = BASE_SIZE_PT * 0.8  # plot.caption


def text_size_in(
    text: str | None,
    *,
    fontsize: float = BASE_SIZE_PT,
    family: str | None = None,
    weight: str | None = None,
    rotation: float = 0.0,
) -> tuple[float, float]:
    """Return ``(width_in, height_in)`` for ``text`` rendered with the given font.

    Empty/None text returns ``(0.0, 0.0)`` — callers can use this as a
    sentinel for "no decoration on this side". Rotation is in degrees;
    the returned bbox is the axis-aligned bounding box AFTER rotation.
    """
    if not text:
        return (0.0, 0.0)
    fig = _figure()
    renderer = fig.canvas.get_renderer()
    artist = Text(
        x=0,
        y=0,
        text=text,
        fontsize=fontsize,
        family=family,
        weight=weight,
        rotation=rotation,
        figure=fig,
    )
    bbox = artist.get_window_extent(renderer=renderer)
    return (bbox.width / fig.dpi, bbox.height / fig.dpi)


def text_block_size_in(
    lines: list[str] | tuple[str, ...],
    *,
    fontsize: float = BASE_SIZE_PT,
    family: str | None = None,
    weight: str | None = None,
    line_spacing: float = 1.2,
) -> tuple[float, float]:
    """Multi-line text. Width = max line width; height = N * lh * line_spacing.

    Used for title+subtitle stacks and any wrapped axis label.
    """
    lines = [s for s in lines if s]
    if not lines:
        return (0.0, 0.0)
    sizes = [
        text_size_in(s, fontsize=fontsize, family=family, weight=weight) for s in lines
    ]
    width = max(w for w, _ in sizes)
    line_h = max(h for _, h in sizes)
    height = line_h * line_spacing * len(lines)
    return (width, height)


def max_label_width_in(
    labels: list[str],
    *,
    fontsize: float = AXIS_TEXT_SIZE_PT,
    family: str | None = None,
    rotation: float = 0.0,
) -> float:
    """Widest tick/strip/legend label in the list (inches)."""
    if not labels:
        return 0.0
    return max(
        text_size_in(s, fontsize=fontsize, family=family, rotation=rotation)[0]
        for s in labels
    )


def max_label_height_in(
    labels: list[str],
    *,
    fontsize: float = AXIS_TEXT_SIZE_PT,
    family: str | None = None,
    rotation: float = 0.0,
) -> float:
    """Tallest tick/strip/legend label in the list (inches)."""
    if not labels:
        return 0.0
    return max(
        text_size_in(s, fontsize=fontsize, family=family, rotation=rotation)[1]
        for s in labels
    )

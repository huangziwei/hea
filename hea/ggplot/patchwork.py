"""Patchwork-style plot composition — `p1 + p2`, `p1 | p2`, `p1 / p2`,
``wrap_plots()``.

A :class:`PlotGrid` is patchwork's patches: its plots, each a ggplot, a
:class:`GuideArea` or a nested :class:`PlotGrid`, with their layout and
annotation. The operators are patchwork's arithmetic:

* ``a + b`` — ``ggplot_add.ggplot``: ``a``'s plots (a composition's own,
  under its layout and annotation) and then ``b`` whole, so a
  composition added nests. ``+`` is also the ggplot2 layer-add operator;
  we resolve by rhs type (ggplot/PlotGrid → composition, everything else
  → the last plot).
* ``a | b`` — ``a + b + plot_layout(nrow = 1)``; ``a + b`` when ``a`` is
  already a composition of one row; otherwise ``a`` and ``b`` each whole
  in a new row.
* ``a / b`` — likewise stacked, with ``ncol = 1``.
* ``wrap_plots([p1, p2, p3, p4], nrow=2, ncol=2)`` for explicit grids.

So ``p1 | p2 | p3`` is one row of three, while ``p1 | (p2 | p3)`` is a
row of ``p1`` and the nested ``p2 | p3``. The grid's dimensions are
``wrap_dims``' of its layout's ``nrow`` and ``ncol`` (``widths`` and
``heights`` of more than one give them when unset).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from ._util import _WAIVER, is_waiver


@dataclass(eq=False)
class GuideArea:
    """Patchwork placeholder slot for the legend collected by
    ``plot_layout(guides="collect")``.

    Insert in a composition to mark *where* the merged legend renders::

        ((guide_area() / (p1 + p2) / p3)
            + plot_layout(guides="collect", heights=[1, 3, 4]))

    Without ``guides="collect"`` the slot stays empty (matches patchwork:
    the cell exists in the layout but renders no content).
    """

    # the side ``attach_guides`` puts collected guides on when the
    # patchwork has no guide area: they take their own width (height)
    # and ``legend.box.spacing`` there; None for a ``guide_area()``
    attached: str | None = None

    def __or__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, PlotGrid, GuideArea)):
            return _h_combine(self, other)
        return NotImplemented

    def __truediv__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, PlotGrid, GuideArea)):
            return _v_combine(self, other)
        return NotImplemented

    def __add__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, PlotGrid, GuideArea)):
            return _grid_combine(self, other)
        return NotImplemented


def guide_area() -> GuideArea:
    """Create a :class:`GuideArea` placeholder. See :class:`GuideArea`."""
    return GuideArea()


@dataclass
class PlotGrid:
    children: list = field(default_factory=list)
    nrow: int | None = None
    ncol: int | None = None
    byrow: bool = True
    widths: list | None = None
    heights: list | None = None
    annotation: PlotAnnotation | None = None
    guides: str | None = None

    def __or__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, PlotGrid, GuideArea)):
            return _h_combine(self, other)
        return NotImplemented

    def __ror__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, GuideArea)):
            return _h_combine(other, self)
        return NotImplemented

    def __truediv__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, PlotGrid, GuideArea)):
            return _v_combine(self, other)
        return NotImplemented

    def __rtruediv__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, GuideArea)):
            return _v_combine(other, self)
        return NotImplemented

    def __add__(self, other):
        from .core import ggplot

        if isinstance(other, (ggplot, PlotGrid, GuideArea)):
            return _grid_combine(self, other)
        if isinstance(other, PlotLayout):
            return self._with_layout(other)
        if isinstance(other, PlotAnnotation):
            return self._with_annotation(other)
        try:
            return self._apply_to_last_plot(other)
        except TypeError:
            raise TypeError(
                f"can't add {type(other).__name__} to a PlotGrid — "
                "PlotGrid only accepts other plots, plot_layout(), "
                "plot_annotation(), or anything addable to a ggplot"
            ) from None

    def __and__(self, other):
        """Patchwork's ``&`` — broadcast ``other`` to every leaf plot.

        Used for theme/scale/coord overrides that should apply uniformly
        across all subplots, e.g. ``(p1 / p2) & theme(legend_position="top")``.
        ``GuideArea`` placeholders skip the broadcast. A theme is added to
        the patchwork's annotation theme as well.
        """
        from .core import ggplot
        from .theme import Theme

        annotation = self.annotation
        if isinstance(other, Theme):
            annotation = self._with_annotation(
                _waived_annotation(theme=other)
            ).annotation

        new_children = []
        for child in self.children:
            if isinstance(child, GuideArea):
                new_children.append(child)
            elif isinstance(child, PlotGrid):
                new_children.append(child & other)
            elif isinstance(child, ggplot):
                new_children.append(child + other)
            else:
                raise TypeError(
                    f"unexpected child type {type(child).__name__} in PlotGrid"
                )
        return dataclasses.replace(self, children=new_children, annotation=annotation)

    def _with_layout(self, layout: PlotLayout) -> PlotGrid:
        """Return a copy with layout fields overridden by ``layout`` (only
        non-None fields take effect)."""
        return PlotGrid(
            children=list(self.children),
            nrow=layout.nrow if layout.nrow is not None else self.nrow,
            ncol=layout.ncol if layout.ncol is not None else self.ncol,
            byrow=layout.byrow if layout.byrow is not None else self.byrow,
            widths=layout.widths if layout.widths is not None else self.widths,
            heights=layout.heights if layout.heights is not None else self.heights,
            annotation=self.annotation,
            guides=layout.guides if layout.guides is not None else self.guides,
        )

    def _with_annotation(self, annotation: PlotAnnotation) -> PlotGrid:
        """``ggplot_add.plot_annotation``: a copy whose annotation takes
        each of ``annotation``'s fields that is not a waiver, its theme
        added to the annotation's."""
        old = self.annotation if self.annotation is not None else PlotAnnotation()
        changes = {}
        for f in dataclasses.fields(PlotAnnotation):
            value = getattr(annotation, f.name)
            if is_waiver(value):
                continue
            if f.name == "theme" and old.theme is not None:
                value = old.theme + value
            changes[f.name] = value
        annotation = dataclasses.replace(old, **changes)
        return dataclasses.replace(self, annotation=annotation)

    def _apply_to_last_plot(self, thing) -> PlotGrid:
        """Apply ``thing`` (a Theme/Layer/Scale/Labels/...) to the rightmost
        leaf plot in the tree — patchwork's `+`-on-grid behaviour. Skips
        :class:`GuideArea` placeholders so a trailing ``guide_area()``
        doesn't swallow the override."""
        from .core import ggplot

        if not self.children:
            raise TypeError("can't apply to last plot of an empty PlotGrid")
        idx = len(self.children) - 1
        while idx >= 0 and isinstance(self.children[idx], GuideArea):
            idx -= 1
        if idx < 0:
            raise TypeError(
                "can't apply to last plot of a PlotGrid that "
                "contains only guide_area() placeholders"
            )
        last = self.children[idx]
        if isinstance(last, PlotGrid):
            new_last = last._apply_to_last_plot(thing)
        elif isinstance(last, ggplot):
            new_last = last + thing  # may itself raise — let it propagate
        else:
            raise TypeError(f"unexpected child type {type(last).__name__} in PlotGrid")
        new_children = list(self.children)
        new_children[idx] = new_last
        return dataclasses.replace(self, children=new_children)

    def _dims(self) -> tuple[int, int]:
        """``build_patchwork``'s dimensions: ``wrap_dims`` of the plots
        under the layout's ``nrow`` and ``ncol``, each taken from the
        length of ``heights`` and ``widths`` when unset and those hold more
        than one."""
        from .facets.wrap import wrap_dims

        nrow, ncol = self.nrow, self.ncol
        if ncol is None and self.widths is not None and len(self.widths) > 1:
            ncol = len(self.widths)
        if nrow is None and self.heights is not None and len(self.heights) > 1:
            nrow = len(self.heights)
        return wrap_dims(len(self.children), nrow, ncol)

    def _cell_for(self, idx: int) -> tuple[int, int]:
        """``create_design``: the ``idx``-th plot's cell, filling the rows
        first unless ``byrow`` is False."""
        nrow, ncol = self._dims()
        if self.byrow is not False:
            return (idx // ncol, idx % ncol)
        return (idx % nrow, idx // nrow)

    def draw(self, *, width=None, height=None, units="in", figsize=None):
        """Build the figure and render the whole tree into it.

        Uses the gtable-style block engine: each ggplot child contributes a
        :class:`~hea.ggplot._block.PlotBlock`; nested :class:`PlotGrid`
        children become :class:`~hea.ggplot._block.SuperBlock`s. The
        outer super-gridspec takes max margins per side across siblings
        sharing a row or column so panels align by construction.
        """
        import matplotlib.pyplot as plt

        from ._block import compose_super_block, render_super_block
        from .core import _resolve_figsize

        sb = compose_super_block(self)
        target = _resolve_figsize(
            width=width, height=height, units=units, figsize=figsize
        )

        fig_w = target[0] if target is not None else sb.total_w_in
        fig_h = target[1] if target is not None else sb.total_h_in
        fig = plt.figure(figsize=(fig_w, fig_h))

        tag_iter = self._make_tag_iter()
        render_super_block(sb, fig, parent_subspec=None, tag_iter=tag_iter)
        from .render import _apply_plot_background
        from .theme import plot_theme

        # ``annotate_table``'s "background" under the whole patchwork: the
        # annotation theme's, completed with the current theme
        a = self.annotation
        _apply_plot_background(plot_theme(a.theme if a is not None else None), fig)
        return fig

    def _make_tag_iter(self):
        """If ``annotation.tag_levels`` is set, generate tags up front for
        every leaf and return an iterator. Otherwise return ``None``."""
        a = self.annotation
        if a is None or a.tag_levels is None:
            return None
        n = len(self.leaves())
        tags = _generate_tags(a.tag_levels, n)
        prefix = a.tag_prefix or ""
        suffix = a.tag_suffix or ""
        return iter(f"{prefix}{t}{suffix}" for t in tags)

    def leaves(self) -> list:
        """Return the depth-first list of leaf plots (reading order).
        Skips :class:`GuideArea` placeholders — they're not real plots, so
        consumers like the tag generator and legend collector ignore them."""
        out = []
        for c in self.children:
            if isinstance(c, GuideArea):
                continue
            if isinstance(c, PlotGrid):
                out.extend(c.leaves())
            else:
                out.append(c)
        return out

    def find_guide_area(self) -> GuideArea | None:
        """First :class:`GuideArea` in depth-first order, or ``None``.
        Used by the renderer to pick the slot for the merged legend when
        ``guides="collect"``."""
        for c in self.children:
            if isinstance(c, GuideArea):
                return c
            if isinstance(c, PlotGrid):
                inner = c.find_guide_area()
                if inner is not None:
                    return inner
        return None

    def show(self, *, width=None, height=None, units="in", figsize=None) -> None:
        import matplotlib.pyplot as plt

        self.draw(width=width, height=height, units=units, figsize=figsize)
        plt.show()

    def plot_layout(self, **kwargs) -> PlotGrid:
        """Fluent equivalent of ``grid + plot_layout(...)``."""
        return self + plot_layout(**kwargs)

    def plot_annotation(self, **kwargs) -> PlotGrid:
        """Fluent equivalent of ``grid + plot_annotation(...)``."""
        return self + plot_annotation(**kwargs)

    def save(
        self,
        filename: str,
        *,
        width=None,
        height=None,
        dpi=300,
        units="in",
        figsize=None,
    ) -> None:
        """The composition drawn at ``width`` by ``height`` in ``units`` (a
        pixel ``1 / dpi`` inches) or at ``figsize`` inches, its natural
        size without either, and written to ``filename`` at ``dpi``."""
        import matplotlib.pyplot as plt

        from .core import _resolve_figsize

        target = _resolve_figsize(
            width=width, height=height, units=units, figsize=figsize, dpi=dpi
        )
        fig = self.draw() if target is None else self.draw(figsize=target)
        try:
            fig.savefig(filename, dpi=dpi)
        finally:
            plt.close(fig)

    def _repr_png_(self):
        import io

        import matplotlib.pyplot as plt

        fig = self.draw()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()


def _grid_combine(a, b):
    """``ggplot_add.ggplot``: ``b`` added to ``a``'s patches — ``a``'s
    plots, a composition's own under its layout and annotation, then
    ``b`` whole."""
    if isinstance(a, PlotGrid):
        return dataclasses.replace(a, children=[*a.children, b])
    return PlotGrid(children=[a, b])


def _h_combine(a, b):
    """``|.ggplot``: ``a + b + plot_layout(nrow = 1)``, ``a + b`` when
    ``a`` is a composition of one row, else ``a - b`` (each whole) in one
    row."""
    if not isinstance(a, PlotGrid):
        return _grid_combine(a, b)._with_layout(PlotLayout(nrow=1))
    if a.nrow == 1:
        return _grid_combine(a, b)
    return PlotGrid(children=[a, b], nrow=1)


def _v_combine(a, b):
    """``/.ggplot``: as :func:`_h_combine` with ``ncol = 1``."""
    if not isinstance(a, PlotGrid):
        return _grid_combine(a, b)._with_layout(PlotLayout(ncol=1))
    if a.ncol == 1:
        return _grid_combine(a, b)
    return PlotGrid(children=[a, b], ncol=1)


def wrap_plots(
    plots: list,
    *,
    nrow: int | None = None,
    ncol: int | None = None,
    byrow: bool = True,
    widths: list | None = None,
    heights: list | None = None,
) -> PlotGrid:
    """Programmatic grid layout. Without ``nrow`` and ``ncol`` the grid is
    ``wrap_dims``', as ``facet_wrap()``'s; pass either or both to
    constrain the shape. ``byrow=True`` (default) fills row-major;
    ``byrow=False`` fills column-major.

    ``widths`` / ``heights`` are length-``ncol`` / length-``nrow`` lists of
    relative cell sizes (e.g. ``widths=[1, 2]`` makes column 1 twice as wide
    as column 0).
    """
    return PlotGrid(
        children=list(plots),
        nrow=nrow,
        ncol=ncol,
        byrow=byrow,
        widths=widths,
        heights=heights,
    )


@dataclass
class PlotLayout:
    """Layout overrides for a :class:`PlotGrid`. Added via ``+`` on a
    composition: ``(p1 + p2) + plot_layout(widths=[1, 2])``. Only non-None
    fields take effect; everything else inherits from the grid.
    """

    widths: list | None = None
    heights: list | None = None
    nrow: int | None = None
    ncol: int | None = None
    byrow: bool | None = None
    guides: str | None = None


def plot_layout(
    *, widths=None, heights=None, nrow=None, ncol=None, byrow=None, guides=None
) -> PlotLayout:
    """Patchwork-style layout config. Combine with a :class:`PlotGrid` via
    ``+``::

        (p1 + p2) + plot_layout(widths=[1, 2])
        wrap_plots([p1, p2, p3, p4]) + plot_layout(heights=[2, 1])
        ((guide_area() / (p1 + p2))
            + plot_layout(guides="collect", heights=[1, 4]))
    """
    if guides is not None and guides not in ("collect", "keep"):
        raise ValueError(
            f"plot_layout: guides must be 'collect', 'keep', or None — got {guides!r}"
        )
    return PlotLayout(
        widths=widths,
        heights=heights,
        nrow=nrow,
        ncol=ncol,
        byrow=byrow,
        guides=guides,
    )


@dataclass
class PlotAnnotation:
    """Top-level annotation for a :class:`PlotGrid`.

    * ``title`` / ``subtitle`` / ``caption`` — figure-level text.
    * ``tag_levels`` — labels every leaf plot in reading order. Accepts:
      ``"a"``/``"A"``/``"1"`` for sequential letters/numbers,
      ``"i"``/``"I"`` for Roman numerals, or an explicit list.
    * ``tag_prefix``/``tag_suffix``/``tag_sep`` — surround/format the
      generated tag (e.g. ``tag_prefix="("``, ``tag_suffix=")"``).
    """

    title: str | None = None
    subtitle: str | None = None
    caption: str | None = None
    tag_levels: Any = None
    tag_prefix: str | None = None
    tag_suffix: str | None = None
    tag_sep: str | None = None
    # the patchwork's theme, to which ``&`` adds a theme too: completed
    # with the current theme, it places and lays out the guides
    # ``guides = "collect"`` gathers (None: an empty theme)
    theme: Any = None


def plot_annotation(
    *,
    title=_WAIVER,
    subtitle=_WAIVER,
    caption=_WAIVER,
    tag_levels=_WAIVER,
    tag_prefix=_WAIVER,
    tag_suffix=_WAIVER,
    tag_sep=_WAIVER,
    theme=_WAIVER,
) -> PlotAnnotation:
    """patchwork's ``plot_annotation``, added to a :class:`PlotGrid` with
    ``+``::

        (p1 | p2 | p3) + plot_annotation(title="Overview")
        (p1 + p2 + p3) + plot_annotation(tag_levels="A")  # → A, B, C

    Each argument given replaces the patchwork's (None removes it), one
    left out keeps it; ``theme`` is added to the patchwork's theme."""
    from .theme import theme as theme_fn

    return PlotAnnotation(
        title=title,
        subtitle=subtitle,
        caption=caption,
        tag_levels=tag_levels,
        tag_prefix=tag_prefix,
        tag_suffix=tag_suffix,
        tag_sep=tag_sep,
        theme=theme_fn() if theme is None else theme,
    )


def _waived_annotation(**given) -> PlotAnnotation:
    """A :class:`PlotAnnotation` of waivers but for ``given``."""
    fields = {f.name: _WAIVER for f in dataclasses.fields(PlotAnnotation)}
    return PlotAnnotation(**{**fields, **given})


def _attach_tag_to_axes(ax, tag: str) -> None:
    """Block-engine path: tag at upper-left of the panel axes, rendered as
    a Text artist outside the data area (above the panel's top edge)."""
    ax.text(
        0.0,
        1.0,
        tag,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize="large",
        fontweight="bold",
    )


def _to_roman(n: int) -> str:
    if n <= 0:
        raise ValueError(f"can't render {n} as a Roman numeral")
    vals = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
    syms = ["M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"]
    out = []
    for v, s in zip(vals, syms):
        while n >= v:
            out.append(s)
            n -= v
    return "".join(out)


def _generate_tags(spec, n: int) -> list[str]:
    """Map a ``tag_levels`` spec onto ``n`` leaves."""
    if isinstance(spec, (list, tuple)):
        if len(spec) < n:
            raise ValueError(
                f"plot_annotation: tag_levels list has {len(spec)} entries "
                f"but the grid has {n} leaves"
            )
        return [str(s) for s in spec[:n]]
    if not isinstance(spec, str):
        raise TypeError(
            f"tag_levels must be a string or list, got {type(spec).__name__}"
        )
    if spec == "a":
        return [chr(ord("a") + i) for i in range(n)]
    if spec == "A":
        return [chr(ord("A") + i) for i in range(n)]
    if spec == "1":
        return [str(i + 1) for i in range(n)]
    if spec == "I":
        return [_to_roman(i + 1) for i in range(n)]
    if spec == "i":
        return [_to_roman(i + 1).lower() for i in range(n)]
    raise ValueError(
        f"unknown tag_levels {spec!r}; expected 'a'/'A'/'1'/'i'/'I' or a list"
    )


def _register_ggplot_add() -> None:
    """``ggplot_add.plot_annotation`` and ``ggplot_add.plot_layout``: a
    plot they are added to becomes a patchwork of itself (``as_patchwork``)
    which takes them."""
    from .core import ggplot_add

    @ggplot_add.register
    def _(thing: PlotAnnotation, plot):
        return PlotGrid(children=[plot]) + thing

    @ggplot_add.register
    def _(thing: PlotLayout, plot):
        return PlotGrid(children=[plot]) + thing


_register_ggplot_add()

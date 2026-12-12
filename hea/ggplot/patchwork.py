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
    # ``plot_layout(tag_level =)``: "keep" (None) continues the parent's
    # tags in a nested patchwork, "new" starts the next level
    tag_level: str | None = None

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
        """``ggplot_add.plot_layout``: a copy whose layout takes each of
        ``layout``'s fields that is not a waiver (None restores the
        default)."""
        changes = {}
        for f in ("nrow", "ncol", "byrow", "widths", "heights", "guides", "tag_level"):
            value = getattr(layout, f)
            if not is_waiver(value):
                changes[f] = value
        if changes.get("byrow", True) is None:
            changes["byrow"] = True
        if changes.get("guides") == "auto":
            changes["guides"] = None
        return dataclasses.replace(self, children=list(self.children), **changes)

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

        sb = compose_super_block(self._tagged())
        target = _resolve_figsize(
            width=width, height=height, units=units, figsize=figsize
        )

        fig_w = target[0] if target is not None else sb.total_w_in
        fig_h = target[1] if target is not None else sb.total_h_in
        fig = plt.figure(figsize=(fig_w, fig_h))

        render_super_block(sb, fig, parent_subspec=None)
        from .render import _apply_plot_background
        from .theme import plot_theme

        # ``annotate_table``'s "background" under the whole patchwork: the
        # annotation theme's, completed with the current theme
        a = self.annotation
        _apply_plot_background(plot_theme(a.theme if a is not None else None), fig)
        return fig

    def _tagged(self) -> PlotGrid:
        """``print.patchwork``'s ``recurse_tags`` under the annotation's
        ``tag_levels``, ``tag_prefix``, ``tag_suffix`` and ``tag_sep``
        (``default_annotation``'s where unset)."""
        a = self.annotation

        def given(name, default):
            value = None if a is None else getattr(a, name)
            return default if value is None or is_waiver(value) else value

        levels = given("tag_levels", [])
        if isinstance(levels, (str, int, float)):
            levels = [levels]
        return recurse_tags(
            self,
            list(levels),
            given("tag_prefix", ""),
            given("tag_suffix", ""),
            given("tag_sep", ""),
        )[0]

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
    """patchwork's ``plot_layout``: layout settings added to a
    :class:`PlotGrid` with ``+``. A waiver keeps the patchwork's setting,
    None restores the default."""

    ncol: Any = _WAIVER
    nrow: Any = _WAIVER
    byrow: Any = _WAIVER
    widths: Any = _WAIVER
    heights: Any = _WAIVER
    guides: Any = _WAIVER
    tag_level: Any = _WAIVER
    design: Any = _WAIVER
    axes: Any = _WAIVER
    axis_titles: Any = _WAIVER


def plot_layout(
    ncol=_WAIVER,
    nrow=_WAIVER,
    byrow=_WAIVER,
    widths=_WAIVER,
    heights=_WAIVER,
    guides=_WAIVER,
    tag_level=_WAIVER,
    design=_WAIVER,
    axes=_WAIVER,
    axis_titles=None,
) -> PlotLayout:
    """patchwork's ``plot_layout``, added to a composition with ``+``::

        (p1 + p2) + plot_layout(widths=[1, 2])
        wrap_plots([p1, p2, p3, p4]) + plot_layout(heights=[2, 1])
        ((guide_area() / (p1 + p2))
            + plot_layout(guides="collect", heights=[1, 4]))

    ``guides`` is one of "auto", "collect" and "keep", ``tag_level`` one
    of "keep" and "new", ``axes`` and ``axis_titles`` (by default
    ``axes``) one of "keep", "collect", "collect_x" and "collect_y".
    ``design`` and collected axes are not drawn: they raise
    NotImplementedError."""
    from ._util import arg_match0

    if axis_titles is None:
        axis_titles = axes
    if guides is not None and not is_waiver(guides):
        guides = arg_match0(guides, ["auto", "collect", "keep"], "guides")
    if tag_level is not None and not is_waiver(tag_level):
        tag_level = arg_match0(tag_level, ["keep", "new"], "tag_level")
    collect = ["keep", "collect", "collect_x", "collect_y"]
    if axes is not None and not is_waiver(axes):
        axes = arg_match0(axes, collect, "axes")
    if axis_titles is not None and not is_waiver(axis_titles):
        arg_match0(axis_titles, collect, "axis_titles")
    if design is not None and not is_waiver(design):
        raise NotImplementedError("plot_layout(design =) is not supported")
    for name, value in (("axes", axes), ("axis_titles", axis_titles)):
        if value not in (None, "keep") and not is_waiver(value):
            raise NotImplementedError(
                f"plot_layout({name} = {value!r}) is not supported"
            )
    return PlotLayout(
        ncol=ncol,
        nrow=nrow,
        byrow=byrow,
        widths=widths,
        heights=heights,
        guides=guides,
        tag_level=tag_level,
        design=design,
        axes=axes,
        axis_titles=axis_titles,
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


def _as_roman(n: int) -> str:
    """utils' ``.numeric2roman`` of a positive whole number."""
    vals = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
    syms = ["M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"]
    out = []
    for v, s in zip(vals, syms):
        while n >= v:
            out.append(s)
            n -= v
    return "".join(out)


def get_level(x) -> list[str]:
    """patchwork's ``get_level``: the tags of one level. A list's first
    element when it is not one of the codes below, else that code;
    ``"a"``/``"A"`` the letters, ``"1"`` the numbers 1 to 100, ``"i"``/
    ``"I"`` the Roman numerals 1 to 100."""
    from ._util import with_call

    if isinstance(x, list):
        first = x[0]
        one = [first] if isinstance(first, (str, int, float)) else list(first)
        if len(one) == 1 and _as_character(one[0]) in ("a", "A", "1", "i", "I"):
            x = one[0]
        else:
            return [_as_character(v) for v in one]
    code = _as_character(x)
    if code == "a":
        return [chr(ord("a") + i) for i in range(26)]
    if code == "A":
        return [chr(ord("A") + i) for i in range(26)]
    if code == "1":
        return [str(i) for i in range(1, 101)]
    if code == "i":
        return [_as_roman(i).lower() for i in range(1, 101)]
    if code == "I":
        return [_as_roman(i) for i in range(1, 101)]
    raise with_call(ValueError(f'Unknown tag type: "{code}"'), "get_level")


def _as_character(v) -> str:
    """``as.character`` of one tag code or tag."""
    from hea.R.coerce import as_character

    return v if isinstance(v, str) else str(as_character(v))


def _has_tag(x) -> bool:
    """patchwork's ``has_tag``: a plot takes a tag, a guide area does
    not."""
    return not isinstance(x, GuideArea)


def recurse_tags(x, levels: list, prefix: str, suffix: str, sep: str, offset: int = 1):
    """patchwork's ``recurse_tags``: each plot of the patchwork ``x`` in
    turn gets the next tag of the first level as its ``labs(tag =)``, with
    ``prefix`` and ``suffix``; a nested patchwork continues the sequence
    (``tag_level = "keep"``) or, given more levels, takes the next tag as
    the prefix of its own (``"new"``), ``sep`` between. Returns the tagged
    patchwork and the next tag's index."""
    from .labels import labs

    if not levels:
        return x, offset
    # R's `levels[1]`: a custom sequence stays inside its list
    first = levels[0]
    level = get_level(levels[:1] if isinstance(first, (list, tuple)) else first)
    tag_ind = offset
    children = list(x.children)
    for i, child in enumerate(children):
        this_level = "" if len(level) < tag_ind else level[tag_ind - 1]
        if isinstance(child, PlotGrid):
            tag_level = child.tag_level or "keep"
            if tag_level == "keep":
                children[i], tag_ind = recurse_tags(
                    child, levels, prefix, suffix, sep, tag_ind
                )
            elif len(levels) > 1:
                children[i] = recurse_tags(
                    child, levels[1:], f"{prefix}{this_level}{sep}", suffix, sep
                )[0]
                tag_ind += 1
        elif _has_tag(child):
            children[i] = child + labs(tag=f"{prefix}{this_level}{suffix}")
            tag_ind += 1
    return dataclasses.replace(x, children=children), tag_ind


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

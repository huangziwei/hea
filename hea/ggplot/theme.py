"""ggplot2's themes: the elements (theme-elements.R, margins.R), the theme
and how themes add and resolve (theme.R), and the complete themes
(theme-defaults.R).

A theme maps element names to an element (``element_line``,
``element_rect``, ``element_text``, ... or ``element_blank``), a unit, a
``rel()`` or a plain setting. Adding a partial theme merges each element
into the one it replaces (``merge_element``: the new element's unset
properties taken from the old); adding a complete theme replaces the
whole. :func:`calc_element` resolves an element through the element tree
(``axis.text.x.bottom`` from ``axis.text.x``, ``axis.text``, ``text``):
unset properties from the parents, relative sizes multiplied in, and an
``element_blank`` parent inherited by the elements with ``inherit_blank``
(those of a complete theme).

An element property left out is R's ``NULL`` (inherited). A colour or
fill given as ``None`` is R's ``NA``, which draws nothing: R code's
``colour = NA`` translates to ``colour=None``.
"""

from __future__ import annotations

import math
from typing import Any

from ._unit import Unit, is_unit
from ._unit import unit as grid_unit

_UNSET: Any = object()


def _na_colour(value):
    """A colour argument: left out is NULL (``None``), given as ``None``
    is R's ``NA``, kept as NaN (which draws as transparent)."""
    if value is _UNSET:
        return None
    if value is None:
        return math.nan
    return value


def _deprecated_size(fun: str) -> None:
    from ._util import deprecate_warn, user_stacklevel

    deprecate_warn(
        f"The `size` argument of `{fun}()` is deprecated as of ggplot2 3.4.0.\n"
        "ℹ Please use the `linewidth` argument instead.",
        stacklevel=user_stacklevel(),
    )


class rel(float):
    """ggplot2's ``rel()``: a size relative to the parent element's."""

    def __repr__(self) -> str:
        return f"{float(self)!r} *"


def is_rel(x) -> bool:
    return isinstance(x, rel)


class Margin(Unit):
    """ggplot2's ``margin``: a length-4 unit, top, right, bottom, left."""

    def __repr__(self) -> str:
        return f"margin({Unit.__repr__(self)})"


def margin(t=0, r=0, b=0, l=0, unit="pt") -> Margin:
    """ggplot2's ``margin()``: the four margins (an end may be NA, NaN or
    ``None``, to be inherited) in ``unit``."""
    vals = [math.nan if v is None else float(v) for v in (t, r, b, l)]
    u = grid_unit(vals, unit)
    return Margin(u.values, u.units)


def margin_part(t=None, r=None, b=None, l=None, unit="pt") -> Margin:
    """ggplot2's ``margin_part()``: margins whose missing ends inherit."""
    return margin(t, r, b, l, unit)


def margin_auto(t=0, r=None, b=None, l=None, unit="pt") -> Margin:
    """ggplot2's ``margin_auto()``: ``r`` defaults to ``t``, ``b`` to
    ``t``, ``l`` to ``r``."""
    r = t if r is None else r
    b = t if b is None else b
    l = r if l is None else l
    return margin(t, r, b, l, unit)


def is_margin(x) -> bool:
    return isinstance(x, Margin)


def as_margin(x, x_arg: str = "x") -> Margin:
    """ggplot2's ``as_margin``: a unit recycled to four ends."""
    if is_margin(x):
        return x
    if not is_unit(x):
        raise TypeError(f"`{x_arg}` must be a <margin> class, not {type(x).__name__}.")
    vals = [x.values[i % len(x)] for i in range(4)]
    units = [x.units[i % len(x)] for i in range(4)]
    return Margin(tuple(vals), tuple(units))


class _Element:
    """ggplot2's ``element``: an S7 object whose properties are ``_PROPS``."""

    _PROPS: tuple[str, ...] = ()

    def __init__(self, **props):
        for name in self._PROPS:
            object.__setattr__(self, name, props.get(name))

    def props(self) -> dict:
        return {name: getattr(self, name) for name in self._PROPS}

    def replace(self, **changes):
        """A copy with ``changes`` set."""
        out = object.__new__(type(self))
        for name in self._PROPS:
            object.__setattr__(out, name, changes.get(name, getattr(self, name)))
        return out

    def __eq__(self, other) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return all(_same(getattr(self, n), getattr(other, n)) for n in self._PROPS)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        body = ", ".join(f"{n}={getattr(self, n)!r}" for n in self._PROPS)
        return f"{type(self).__name__}({body})"


def _same(a, b) -> bool:
    if (
        isinstance(a, float)
        and isinstance(b, float)
        and math.isnan(a)
        and math.isnan(b)
    ):
        return True
    return a == b


class element_blank(_Element):
    """Draws nothing, and its children with ``inherit_blank`` neither."""

    def __bool__(self) -> bool:
        return True


class element_rect(_Element):
    """Borders and backgrounds."""

    _PROPS = ("fill", "colour", "linewidth", "linetype", "linejoin", "inherit_blank")

    def __init__(
        self,
        fill=_UNSET,
        colour=_UNSET,
        linewidth=None,
        linetype=None,
        color=_UNSET,
        linejoin=None,
        inherit_blank: bool = False,
        size=_UNSET,
    ):
        if size is not _UNSET:
            _deprecated_size("element_rect")
            linewidth = size
        super().__init__(
            fill=_na_colour(fill),
            colour=_na_colour(color if color is not _UNSET else colour),
            linewidth=linewidth,
            linetype=linetype,
            linejoin=linejoin,
            inherit_blank=inherit_blank,
        )


class element_line(_Element):
    """Lines."""

    _PROPS = (
        "colour",
        "linewidth",
        "linetype",
        "lineend",
        "linejoin",
        "arrow",
        "arrow_fill",
        "inherit_blank",
    )

    def __init__(
        self,
        colour=_UNSET,
        linewidth=None,
        linetype=None,
        lineend=None,
        color=_UNSET,
        linejoin=None,
        arrow=None,
        arrow_fill=_UNSET,
        inherit_blank: bool = False,
        size=_UNSET,
    ):
        if size is not _UNSET:
            _deprecated_size("element_line")
            linewidth = size
        colour = _na_colour(color if color is not _UNSET else colour)
        arrow_fill = _na_colour(arrow_fill)
        super().__init__(
            colour=colour,
            linewidth=linewidth,
            linetype=linetype,
            lineend=lineend,
            linejoin=linejoin,
            arrow=False if arrow is None else arrow,
            arrow_fill=colour if arrow_fill is None else arrow_fill,
            inherit_blank=inherit_blank,
        )


class element_text(_Element):
    """Text."""

    _PROPS = (
        "family",
        "face",
        "colour",
        "size",
        "hjust",
        "vjust",
        "angle",
        "lineheight",
        "margin",
        "debug",
        "inherit_blank",
    )

    def __init__(
        self,
        family=None,
        face=None,
        colour=_UNSET,
        size=None,
        hjust=None,
        vjust=None,
        angle=None,
        lineheight=None,
        color=_UNSET,
        margin=None,
        debug=None,
        inherit_blank: bool = False,
    ):
        if margin is not None and not is_margin(margin):
            import warnings

            from ._util import user_stacklevel

            margin = as_margin(margin, "margin")
            warnings.warn(
                "The `margin` argument should be constructed using the "
                "`margin()` function.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        super().__init__(
            family=family,
            face=face,
            colour=_na_colour(color if color is not _UNSET else colour),
            size=size,
            hjust=hjust,
            vjust=vjust,
            angle=angle,
            lineheight=lineheight,
            margin=margin,
            debug=debug,
            inherit_blank=inherit_blank,
        )


class element_polygon(_Element):
    """Polygons."""

    _PROPS = ("fill", "colour", "linewidth", "linetype", "linejoin", "inherit_blank")

    def __init__(
        self,
        fill=_UNSET,
        colour=_UNSET,
        linewidth=None,
        linetype=None,
        color=_UNSET,
        linejoin=None,
        inherit_blank: bool = False,
    ):
        super().__init__(
            fill=_na_colour(fill),
            colour=_na_colour(color if color is not _UNSET else colour),
            linewidth=linewidth,
            linetype=linetype,
            linejoin=linejoin,
            inherit_blank=inherit_blank,
        )


class element_point(_Element):
    """Points."""

    _PROPS = ("colour", "shape", "size", "fill", "stroke", "inherit_blank")

    def __init__(
        self,
        colour=_UNSET,
        shape=None,
        size=None,
        fill=_UNSET,
        stroke=None,
        color=_UNSET,
        inherit_blank: bool = False,
    ):
        super().__init__(
            colour=_na_colour(color if color is not _UNSET else colour),
            shape=shape,
            size=size,
            fill=_na_colour(fill),
            stroke=stroke,
            inherit_blank=inherit_blank,
        )


class element_geom(_Element):
    """The geoms' defaults: ``fontsize`` given in points is kept in mm."""

    _PROPS = (
        "ink",
        "paper",
        "accent",
        "linewidth",
        "borderwidth",
        "linetype",
        "bordertype",
        "family",
        "fontsize",
        "pointsize",
        "pointshape",
        "colour",
        "fill",
    )

    def __init__(
        self,
        ink=None,
        paper=None,
        accent=None,
        linewidth=None,
        borderwidth=None,
        linetype=None,
        bordertype=None,
        family=None,
        fontsize=None,
        pointsize=None,
        pointshape=None,
        colour=_UNSET,
        color=_UNSET,
        fill=_UNSET,
    ):
        from ._util import PT

        super().__init__(
            ink=ink,
            paper=paper,
            accent=accent,
            linewidth=linewidth,
            borderwidth=borderwidth,
            linetype=linetype,
            bordertype=bordertype,
            family=family,
            fontsize=None if fontsize is None else fontsize / PT,
            pointsize=pointsize,
            pointshape=pointshape,
            colour=_na_colour(color if color is not _UNSET else colour),
            fill=_na_colour(fill),
        )


# ggplot2's ``.default_geom_element``: the geoms' defaults without a theme
DEFAULT_GEOM_ELEMENT = element_geom(
    ink="black",
    paper="white",
    accent="#3366FF",
    linewidth=0.5,
    borderwidth=0.5,
    linetype=1,
    bordertype=1,
    family="",
    fontsize=11,
    pointsize=1.5,
    pointshape=19,
)


_ELEMENT_CLASSES = {
    "element_blank": element_blank,
    "element_rect": element_rect,
    "element_line": element_line,
    "element_text": element_text,
    "element_polygon": element_polygon,
    "element_point": element_point,
    "element_geom": element_geom,
}


def is_theme_element(x, type: str = "any") -> bool:
    if type == "any":
        return isinstance(x, _Element)
    cls = _ELEMENT_CLASSES.get(f"element_{type}")
    return cls is not None and isinstance(x, cls)


# theme-elements.R's ``.element_tree``: each element's class (an element
# class, or the R classes a setting may have) and the elements it inherits
# from.
_U = ("unit", "rel")
_M = ("margin", "unit", "rel")
_J = ("character", "numeric", "integer")
_P = ("character", "numeric", "integer", "function")
ELEMENT_TREE: dict[str, tuple[Any, tuple[str, ...]]] = {
    "line": (element_line, ()),
    "rect": (element_rect, ()),
    "text": (element_text, ()),
    "point": (element_point, ()),
    "polygon": (element_polygon, ()),
    "geom": (element_geom, ()),
    "title": (element_text, ("text",)),
    "spacing": (("unit",), ()),
    "margins": (("margin", "unit"), ()),
    "axis.line": (element_line, ("line",)),
    "axis.text": (element_text, ("text",)),
    "axis.title": (element_text, ("title",)),
    "axis.ticks": (element_line, ("line",)),
    "legend.key.size": (_U, ("spacing",)),
    "panel.grid": (element_line, ("line",)),
    "panel.grid.major": (element_line, ("panel.grid",)),
    "panel.grid.minor": (element_line, ("panel.grid",)),
    "strip.text": (element_text, ("text",)),
    "axis.line.x": (element_line, ("axis.line",)),
    "axis.line.x.top": (element_line, ("axis.line.x",)),
    "axis.line.x.bottom": (element_line, ("axis.line.x",)),
    "axis.line.y": (element_line, ("axis.line",)),
    "axis.line.y.left": (element_line, ("axis.line.y",)),
    "axis.line.y.right": (element_line, ("axis.line.y",)),
    "axis.line.theta": (element_line, ("axis.line.x",)),
    "axis.line.r": (element_line, ("axis.line.y",)),
    "axis.text.x": (element_text, ("axis.text",)),
    "axis.text.x.top": (element_text, ("axis.text.x",)),
    "axis.text.x.bottom": (element_text, ("axis.text.x",)),
    "axis.text.y": (element_text, ("axis.text",)),
    "axis.text.y.left": (element_text, ("axis.text.y",)),
    "axis.text.y.right": (element_text, ("axis.text.y",)),
    "axis.text.theta": (element_text, ("axis.text.x",)),
    "axis.text.r": (element_text, ("axis.text.y",)),
    "axis.ticks.length": (_U, ("spacing",)),
    "axis.ticks.length.x": (_U, ("axis.ticks.length",)),
    "axis.ticks.length.x.top": (_U, ("axis.ticks.length.x",)),
    "axis.ticks.length.x.bottom": (_U, ("axis.ticks.length.x",)),
    "axis.ticks.length.y": (_U, ("axis.ticks.length",)),
    "axis.ticks.length.y.left": (_U, ("axis.ticks.length.y",)),
    "axis.ticks.length.y.right": (_U, ("axis.ticks.length.y",)),
    "axis.ticks.length.theta": (_U, ("axis.ticks.length.x",)),
    "axis.ticks.length.r": (_U, ("axis.ticks.length.y",)),
    "axis.ticks.x": (element_line, ("axis.ticks",)),
    "axis.ticks.x.top": (element_line, ("axis.ticks.x",)),
    "axis.ticks.x.bottom": (element_line, ("axis.ticks.x",)),
    "axis.ticks.y": (element_line, ("axis.ticks",)),
    "axis.ticks.y.left": (element_line, ("axis.ticks.y",)),
    "axis.ticks.y.right": (element_line, ("axis.ticks.y",)),
    "axis.ticks.theta": (element_line, ("axis.ticks.x",)),
    "axis.ticks.r": (element_line, ("axis.ticks.y",)),
    "axis.title.x": (element_text, ("axis.title",)),
    "axis.title.x.top": (element_text, ("axis.title.x",)),
    "axis.title.x.bottom": (element_text, ("axis.title.x",)),
    "axis.title.y": (element_text, ("axis.title",)),
    "axis.title.y.left": (element_text, ("axis.title.y",)),
    "axis.title.y.right": (element_text, ("axis.title.y",)),
    "axis.minor.ticks.x.top": (element_line, ("axis.ticks.x.top",)),
    "axis.minor.ticks.x.bottom": (element_line, ("axis.ticks.x.bottom",)),
    "axis.minor.ticks.y.left": (element_line, ("axis.ticks.y.left",)),
    "axis.minor.ticks.y.right": (element_line, ("axis.ticks.y.right",)),
    "axis.minor.ticks.theta": (element_line, ("axis.ticks.theta",)),
    "axis.minor.ticks.r": (element_line, ("axis.ticks.r",)),
    "axis.minor.ticks.length": (_U, ()),
    "axis.minor.ticks.length.x": (_U, ("axis.minor.ticks.length",)),
    "axis.minor.ticks.length.x.top": (
        _U,
        ("axis.minor.ticks.length.x", "axis.ticks.length.x.top"),
    ),
    "axis.minor.ticks.length.x.bottom": (
        _U,
        ("axis.minor.ticks.length.x", "axis.ticks.length.x.bottom"),
    ),
    "axis.minor.ticks.length.y": (_U, ("axis.minor.ticks.length",)),
    "axis.minor.ticks.length.y.left": (
        _U,
        ("axis.minor.ticks.length.y", "axis.ticks.length.y.left"),
    ),
    "axis.minor.ticks.length.y.right": (
        _U,
        ("axis.minor.ticks.length.y", "axis.ticks.length.y.right"),
    ),
    "axis.minor.ticks.length.theta": (
        _U,
        ("axis.minor.ticks.length.x", "axis.ticks.length.theta"),
    ),
    "axis.minor.ticks.length.r": (
        _U,
        ("axis.minor.ticks.length.y", "axis.ticks.length.r"),
    ),
    "legend.background": (element_rect, ("rect",)),
    "legend.margin": (_M, ("margins",)),
    "legend.spacing": (_U, ("spacing",)),
    "legend.spacing.x": (_U, ("legend.spacing",)),
    "legend.spacing.y": (_U, ("legend.spacing",)),
    "legend.key": (element_rect, ("panel.background",)),
    "legend.key.height": (_U, ("legend.key.size",)),
    "legend.key.width": (_U, ("legend.key.size",)),
    "legend.key.spacing": (_U, ("spacing",)),
    "legend.key.spacing.x": (_U, ("legend.key.spacing",)),
    "legend.key.spacing.y": (_U, ("legend.key.spacing",)),
    "legend.key.justification": (_J, ()),
    "legend.frame": (element_rect, ("rect",)),
    "legend.axis.line": (element_line, ("line",)),
    "legend.ticks": (element_line, ("legend.axis.line",)),
    "legend.ticks.length": (("rel", "unit"), ("legend.key.size",)),
    "legend.text": (element_text, ("text",)),
    "legend.text.position": (("character",), ()),
    "legend.title": (element_text, ("title",)),
    "legend.title.position": (("character",), ()),
    "legend.byrow": (("logical",), ()),
    "legend.position": (("character",), ()),
    "legend.position.inside": (("numeric", "integer"), ()),
    "legend.direction": (("character",), ()),
    "legend.justification": (_J, ()),
    "legend.justification.top": (_J, ("legend.justification",)),
    "legend.justification.bottom": (_J, ("legend.justification",)),
    "legend.justification.left": (_J, ("legend.justification",)),
    "legend.justification.right": (_J, ("legend.justification",)),
    "legend.justification.inside": (_J, ("legend.justification",)),
    "legend.location": (("character",), ()),
    "legend.box": (("character",), ()),
    "legend.box.just": (("character",), ()),
    "legend.box.margin": (_M, ("margins",)),
    "legend.box.background": (element_rect, ("rect",)),
    "legend.box.spacing": (_U, ("spacing",)),
    "panel.background": (element_rect, ("rect",)),
    "panel.border": (element_rect, ("rect",)),
    "panel.spacing": (_U, ("spacing",)),
    "panel.spacing.x": (_U, ("panel.spacing",)),
    "panel.spacing.y": (_U, ("panel.spacing",)),
    "panel.grid.major.x": (element_line, ("panel.grid.major",)),
    "panel.grid.major.y": (element_line, ("panel.grid.major",)),
    "panel.grid.minor.x": (element_line, ("panel.grid.minor",)),
    "panel.grid.minor.y": (element_line, ("panel.grid.minor",)),
    "panel.ontop": (("logical",), ()),
    "panel.widths": (("unit",), ()),
    "panel.heights": (("unit",), ()),
    "strip.background": (element_rect, ("rect",)),
    "strip.background.x": (element_rect, ("strip.background",)),
    "strip.background.y": (element_rect, ("strip.background",)),
    "strip.clip": (("character",), ()),
    "strip.text.x": (element_text, ("strip.text",)),
    "strip.text.x.top": (element_text, ("strip.text.x",)),
    "strip.text.x.bottom": (element_text, ("strip.text.x",)),
    "strip.text.y": (element_text, ("strip.text",)),
    "strip.text.y.left": (element_text, ("strip.text.y",)),
    "strip.text.y.right": (element_text, ("strip.text.y",)),
    "strip.placement": (("character",), ()),
    "strip.placement.x": (("character",), ("strip.placement",)),
    "strip.placement.y": (("character",), ("strip.placement",)),
    "strip.switch.pad.grid": (_U, ("spacing",)),
    "strip.switch.pad.wrap": (_U, ("spacing",)),
    "plot.background": (element_rect, ("rect",)),
    "plot.title": (element_text, ("title",)),
    "plot.title.position": (("character",), ()),
    "plot.subtitle": (element_text, ("text",)),
    "plot.caption": (element_text, ("text",)),
    "plot.caption.position": (("character",), ()),
    "plot.tag": (element_text, ("text",)),
    "plot.tag.position": (_J, ()),
    "plot.tag.location": (("character",), ()),
    "plot.margin": (_M, ("margins",)),
    "palette.colour.discrete": (("character", "function"), ()),
    "palette.colour.continuous": (("character", "function"), ()),
    "palette.fill.discrete": (
        ("character", "function"),
        ("palette.colour.discrete",),
    ),
    "palette.fill.continuous": (
        ("character", "function"),
        ("palette.colour.continuous",),
    ),
    "palette.alpha.discrete": (_P, ()),
    "palette.alpha.continuous": (_P, ()),
    "palette.linewidth.discrete": (_P, ()),
    "palette.linewidth.continuous": (_P, ()),
    "palette.size.discrete": (_P, ()),
    "palette.size.continuous": (_P, ()),
    "palette.shape.discrete": (_P, ()),
    "palette.shape.continuous": (_P, ()),
    "palette.linetype.discrete": (_P, ()),
    "palette.linetype.continuous": (_P, ()),
    "aspect.ratio": (("numeric", "integer"), ()),
}


def _inherits(x, classes) -> bool:
    """R's ``inherits(x, classes)`` for a setting's classes."""
    for c in classes:
        if c == "unit" and is_unit(x):
            return True
        if c == "margin" and is_margin(x):
            return True
        if c == "rel" and is_rel(x):
            return True
        if c == "logical" and _all_of(x, bool):
            return True
        if c in ("numeric", "integer") and _all_of(x, (int, float)):
            return True
        if c == "character" and _all_of(x, str):
            return True
        if c == "function" and callable(x) and not isinstance(x, type):
            return True
    return False


def _all_of(x, types) -> bool:
    if isinstance(x, (list, tuple)):
        return len(x) > 0 and all(isinstance(v, types) for v in x)
    return isinstance(x, types) and not (types is not bool and is_rel(x))


def _class_name(cls) -> str:
    return cls.__name__ if isinstance(cls, type) else cls[0]


class Theme:
    """A theme: its elements, whether it is complete, and whether it is
    validated when a plot uses it."""

    def __init__(self, elements=None, complete: bool = False, validate: bool = True):
        self.elements = dict(elements or {})
        self.complete = complete
        self.validate = validate

    def __add__(self, other):
        if other is None:
            return self
        if not isinstance(other, Theme):
            return NotImplemented
        return add_theme(self, other)

    def replace(self, other: Theme) -> Theme:
        """ggplot2's ``%+replace%``: ``other``'s elements in place of this
        theme's, unmerged."""
        if not isinstance(other, Theme):
            raise TypeError("`%+replace%` requires two theme objects")
        elements = dict(self.elements)
        elements.update(other.elements)
        return Theme(elements, complete=self.complete, validate=self.validate)

    def get(self, name, default=None):
        """The element ``name`` resolved by :func:`calc_element` (a setting
        outside the element tree as it is)."""
        if name in ELEMENT_TREE:
            out = calc_element(name, self)
        else:
            out = self.elements.get(name)
        return default if out is None else out

    def __eq__(self, other) -> bool:
        if not isinstance(other, Theme):
            return NotImplemented
        return (
            self.elements == other.elements
            and self.complete == other.complete
            and self.validate == other.validate
        )

    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"Theme(elements={self.elements!r}, complete={self.complete})"


def theme(*args, complete: bool = False, validate: bool = True, **kwargs) -> Theme:
    """ggplot2's ``theme()``: elements by their names, dots written as
    underscores (``panel_grid_major_x``) or given in one dict with the
    dotted names. A complete theme's elements inherit blank."""
    elements: dict = {}
    if len(args) == 1 and isinstance(args[0], dict):
        elements.update(args[0])
    elif args:
        raise TypeError("theme() takes optional kwargs and at most one positional dict")
    for key, value in kwargs.items():
        elements[key.replace("_", ".")] = value
    elements = _fix_theme_deprecations(elements)
    elements = _validate_theme_palettes(elements)
    if complete:
        elements = {
            k: (
                v.replace(inherit_blank=True)
                if is_theme_element(v) and "inherit_blank" in v._PROPS
                else v
            )
            for k, v in elements.items()
        }
    return Theme(elements, complete=complete, validate=validate)


def _fix_theme_deprecations(elements: dict) -> dict:
    """theme.R's ``fix_theme_deprecations``."""
    from ._util import deprecate_warn, user_stacklevel

    lm = elements.get("legend.margin")
    if is_unit(lm) and not is_margin(lm):
        import warnings

        warnings.warn(
            "`legend.margin` must be specified using `margin()`\n"
            "ℹ For the old behavior use `legend.spacing`",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
        elements["legend.spacing"] = lm
        elements["legend.margin"] = margin()
    for which in ("title", "text"):
        key = f"legend.{which}.align"
        if elements.get(key) is None:
            elements.pop(key, None)
            continue
        deprecate_warn(
            f"The `legend.{which}.align` argument of `theme()` is deprecated as "
            f"of ggplot2 3.5.0.\nℹ Please use theme(legend.{which} = "
            "element_text(hjust)) instead.",
            stacklevel=user_stacklevel(),
        )
        align = elements.pop(key)
        el = elements.get(f"legend.{which}")
        if el is None:
            elements[f"legend.{which}"] = element_text(hjust=align)
        elif not is_theme_element(el, "blank") and el.hjust is None:
            elements[f"legend.{which}"] = el.replace(hjust=align)
    pos = elements.get("legend.position")
    if not isinstance(pos, bool) and _all_of(pos, (int, float)):
        deprecate_warn(
            "A numeric `legend.position` argument in `theme()` was deprecated "
            "in ggplot2 3.5.0.\nℹ Please use the `legend.position.inside` "
            "argument of `theme()` instead.",
            stacklevel=user_stacklevel(),
        )
        elements["legend.position.inside"] = pos
        elements["legend.position"] = "inside"
    return elements


def _validate_theme_palettes(elements: dict) -> dict:
    """theme.R's ``validate_theme_palettes``: ``palette.color.*`` spelled
    ``palette.colour.*``."""
    for kind in ("continuous", "discrete"):
        key = f"palette.color.{kind}"
        if key in elements:
            elements[f"palette.colour.{kind}"] = elements.pop(key)
    return elements


def merge_element(new, old):
    """ggplot2's ``merge_element``: ``new`` with its unset properties
    taken from ``old``."""
    if old is None or is_theme_element(old, "blank"):
        return new
    if (
        new is None
        or isinstance(new, (str, int, float, bool, list, tuple))
        or (is_unit(new) and not is_margin(new))
    ):
        return new
    if callable(new) and not is_theme_element(new):
        return new
    if is_theme_element(new, "blank"):
        return new
    if is_margin(new):
        if is_margin(old) and any(math.isnan(v) for v in new.values):
            vals = tuple(
                o if math.isnan(n) else n for n, o in zip(new.values, old.values)
            )
            units = tuple(
                ou if math.isnan(n) else nu
                for n, nu, ou in zip(new.values, new.units, old.units)
            )
            return Margin(vals, units)
        return new
    if is_theme_element(new):
        if not isinstance(new, type(old)):
            raise TypeError("Only elements of the same class can be merged.")
        return new.replace(
            **{k: v for k, v in old.props().items() if getattr(new, k) is None}
        )
    raise TypeError(
        f"No method for merging <{type(new).__name__}> into <{type(old).__name__}>."
    )


def add_theme(t1: Theme, t2: Theme | None) -> Theme:
    """ggplot2's ``add_theme``: a complete ``t2`` replaces ``t1``; otherwise
    each of ``t2``'s elements merged into ``t1``'s."""
    if t2 is None:
        return t1
    if t2.complete or t1 is None:
        return t2
    elements = dict(t1.elements)
    for item, value in t2.elements.items():
        try:
            elements[item] = merge_element(value, elements.get(item))
        except TypeError as err:
            raise ValueError(f"Can't merge the `{item}` theme element.") from err
    return Theme(elements, complete=t1.complete, validate=t1.validate and t2.validate)


def _scale(r: float, x):
    """``unclass(rel) * x`` for a number or a unit."""
    if is_unit(x):
        cls = Margin if is_margin(x) else Unit
        return cls(tuple(r * v for v in x.values), x.units)
    return r * x


def combine_elements(e1, e2):
    """ggplot2's ``combine_elements``: ``e1`` inheriting from its parent
    ``e2``."""
    if e2 is None or is_theme_element(e1, "blank"):
        return e1
    if e1 is None:
        return e2
    if is_rel(e1):
        if is_rel(e2):
            return rel(float(e1) * float(e2))
        if isinstance(e2, (int, float)) or is_unit(e2):
            return _scale(float(e1), e2)
        return e1
    if is_margin(e1) and is_margin(e2):
        if any(math.isnan(v) for v in e2.values):
            e2 = Margin(
                tuple(0.0 if math.isnan(v) else v for v in e2.values),
                tuple(
                    "points" if math.isnan(v) else u
                    for v, u in zip(e2.values, e2.units)
                ),
            )
        if any(math.isnan(v) for v in e1.values):
            e1 = Margin(
                tuple(b if math.isnan(a) else a for a, b in zip(e1.values, e2.values)),
                tuple(
                    bu if math.isnan(a) else au
                    for a, au, bu in zip(e1.values, e1.units, e2.units)
                ),
            )
    if not is_theme_element(e1) and not is_theme_element(e2):
        return e1
    if is_theme_element(e2, "blank"):
        return e2 if e1.inherit_blank is True else e1
    if not is_theme_element(e1):
        return e1
    parent = e2.props() if is_theme_element(e2) else {}
    changes = {
        k: parent.get(k) for k in e1._PROPS if getattr(e1, k) is None and k in parent
    }
    out = e1.replace(**changes)
    if "size" in out._PROPS and is_rel(out.size):
        out = out.replace(size=_rel_times(parent.get("size"), out.size))
    if "linewidth" in out._PROPS and is_rel(out.linewidth):
        out = out.replace(linewidth=_rel_times(parent.get("linewidth"), out.linewidth))
    if is_theme_element(out, "text"):
        out = out.replace(margin=combine_elements(out.margin, parent.get("margin")))
    return out


def _rel_times(parent, r):
    """``parent_props$size * unclass(e1@size)``: NULL when the parent has
    none."""
    if parent is None:
        return None
    if is_rel(parent):
        return rel(float(parent) * float(r))
    return parent * float(r)


def calc_element(element: str, theme: Theme, skip_blank: bool = False):
    """ggplot2's ``calc_element``: ``element`` of ``theme`` with its unset
    properties inherited through the element tree."""
    el_out = theme.elements.get(element)
    if is_theme_element(el_out, "blank"):
        if skip_blank:
            el_out = None
        else:
            return el_out
    if element not in ELEMENT_TREE:
        return el_out
    cls, pnames = ELEMENT_TREE[element]
    if el_out is not None:
        ok = (
            isinstance(el_out, cls) if isinstance(cls, type) else _inherits(el_out, cls)
        )
        if not ok:
            raise TypeError(
                f"Theme element `{element}` must have class <{_class_name(cls)}>."
            )
    if not pnames:
        if not is_theme_element(el_out):
            return el_out
        nullprops = [k for k, v in el_out.props().items() if v is None]
        if not nullprops:
            return el_out
        el_out = combine_elements(el_out, _theme_default().elements.get(element))
        nullprops = [k for k, v in el_out.props().items() if v is None]
        if is_theme_element(el_out, "geom"):
            nullprops = [k for k in nullprops if k not in ("colour", "fill")]
        if not nullprops:
            return el_out
        raise ValueError(
            f"Theme element `{element}` has `NULL` property without default: "
            + ", ".join(nullprops)
            + "."
        )
    skip_blank = skip_blank or (
        el_out is not None and getattr(el_out, "inherit_blank", None) is not True
    )
    parents = [calc_element(p, theme, skip_blank) for p in pnames]
    out = el_out
    for parent in parents:
        out = combine_elements(out, parent)
    return out


def check_theme(theme: Theme) -> None:
    """theme.R's ``check_theme``: each element of a validated theme of its
    class in the element tree, a name outside it warned about."""
    if not theme.validate:
        return
    import warnings

    from ._util import user_stacklevel

    for name, el in theme.elements.items():
        elname = "geom" if name.startswith("geom.") else name
        if elname not in ELEMENT_TREE:
            warnings.warn(
                f"The `{elname}` theme element is not defined in the element "
                "hierarchy.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
            continue
        if el is None:
            continue
        cls = ELEMENT_TREE[elname][0]
        if not isinstance(cls, type) and "margin" in cls:
            if ("rel" in cls and is_rel(el)) or (is_unit(el) and len(el) == 4):
                continue
            raise TypeError(
                f"The `{elname}` theme element must be a <unit> vector of length 4"
            )
        ok = isinstance(el, cls) if isinstance(cls, type) else _inherits(el, cls)
        if ok or is_theme_element(el, "blank"):
            continue
        raise TypeError(
            f"The `{elname}` theme element must be a <{_class_name(cls)}> object."
        )


def plot_theme(plot_theme_: Theme | None, default: Theme | None = None) -> Theme:
    """theme.R's ``plot_theme``: a complete theme given the elements it
    lacks from ``default`` (the current theme, :func:`get_theme`), a
    partial one added to it; then the elements of ``theme_grey()`` still
    missing, the check, and the elements outside the tree (``geom.*``
    kept) dropped."""
    default = get_theme() if default is None else default
    theme_ = plot_theme_
    if theme_ is not None and theme_.complete:
        elements = dict(theme_.elements)
        for k, v in default.elements.items():
            elements.setdefault(k, v)
        theme_ = Theme(elements, complete=True, validate=theme_.validate)
    else:
        theme_ = default + theme_ if theme_ is not None else default
    fallback = _theme_default()
    elements = dict(theme_.elements)
    for k, v in fallback.elements.items():
        elements.setdefault(k, v)
    theme_ = Theme(elements, complete=theme_.complete, validate=theme_.validate)
    check_theme(theme_)
    theme_.elements = {
        k: v
        for k, v in theme_.elements.items()
        if k in ELEMENT_TREE or k.startswith("geom.")
    }
    return theme_


def theme_all_null() -> Theme:
    """Every element of the tree, unset, as a complete theme."""
    return theme({name: None for name in ELEMENT_TREE}, complete=True)


def _col_mix(a: str, b: str, amount: float) -> str:
    from .scales._palettes import col_mix

    return col_mix(a, b, amount)[0]


def theme_grey(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """ggplot2's default theme: a grey panel with white grid lines."""
    base_line_size = base_size / 22 if base_line_size is None else base_line_size
    base_rect_size = base_size / 22 if base_rect_size is None else base_rect_size
    half_line = base_size / 2
    t = theme(
        {
            "line": element_line(
                colour=ink,
                linewidth=base_line_size,
                linetype=1,
                lineend="butt",
                linejoin="round",
            ),
            "rect": element_rect(
                fill=paper,
                colour=ink,
                linewidth=base_rect_size,
                linetype=1,
                linejoin="round",
            ),
            "text": element_text(
                family=base_family,
                face="plain",
                colour=ink,
                size=base_size,
                lineheight=0.9,
                hjust=0.5,
                vjust=0.5,
                angle=0,
                margin=margin(),
                debug=False,
            ),
            "title": element_text(family=header_family),
            "spacing": grid_unit(half_line, "pt"),
            "margins": margin_auto(half_line),
            "point": element_point(
                colour=ink,
                shape=19,
                fill=paper,
                size=(base_size / 11) * 1.5,
                stroke=base_line_size,
            ),
            "polygon": element_polygon(
                fill=paper,
                colour=ink,
                linewidth=base_rect_size,
                linetype=1,
                linejoin="round",
            ),
            "geom": element_geom(
                ink=ink,
                paper=paper,
                accent=accent,
                linewidth=base_line_size,
                borderwidth=base_line_size,
                linetype=1,
                bordertype=1,
                family=base_family,
                fontsize=base_size,
                pointsize=(base_size / 11) * 1.5,
                pointshape=19,
            ),
            "axis.line": element_blank(),
            "axis.line.x": None,
            "axis.line.y": None,
            "axis.text": element_text(
                size=rel(0.8), colour=_col_mix(ink, paper, 0.302)
            ),
            "axis.text.x": element_text(margin=margin(t=0.8 * half_line / 2), vjust=1),
            "axis.text.x.top": element_text(
                margin=margin(b=0.8 * half_line / 2), vjust=0
            ),
            "axis.text.y": element_text(margin=margin(r=0.8 * half_line / 2), hjust=1),
            "axis.text.y.right": element_text(
                margin=margin(l=0.8 * half_line / 2), hjust=0
            ),
            "axis.text.r": element_text(
                margin=margin(l=0.8 * half_line / 2, r=0.8 * half_line / 2),
                hjust=0.5,
            ),
            "axis.ticks": element_line(colour=_col_mix(ink, paper, 0.2)),
            "axis.ticks.length": rel(0.5),
            "axis.ticks.length.x": None,
            "axis.ticks.length.x.top": None,
            "axis.ticks.length.x.bottom": None,
            "axis.ticks.length.y": None,
            "axis.ticks.length.y.left": None,
            "axis.ticks.length.y.right": None,
            "axis.minor.ticks.length": rel(0.75),
            "axis.title.x": element_text(margin=margin(t=half_line / 2), vjust=1),
            "axis.title.x.top": element_text(margin=margin(b=half_line / 2), vjust=0),
            "axis.title.y": element_text(
                angle=90, margin=margin(r=half_line / 2), vjust=1
            ),
            "axis.title.y.right": element_text(
                angle=-90, margin=margin(l=half_line / 2), vjust=1
            ),
            "legend.background": element_rect(colour=None),
            "legend.spacing": rel(2),
            "legend.spacing.x": None,
            "legend.spacing.y": None,
            "legend.margin": None,
            "legend.key": None,
            "legend.key.size": grid_unit(1.2, "lines"),
            "legend.key.height": None,
            "legend.key.width": None,
            "legend.key.spacing": None,
            "legend.text": element_text(size=rel(0.8)),
            "legend.title": element_text(hjust=0),
            "legend.ticks.length": rel(0.2),
            "legend.position": "right",
            "legend.direction": None,
            "legend.justification": "center",
            "legend.box": None,
            "legend.box.margin": margin_auto(0),
            "legend.box.background": element_blank(),
            "legend.box.spacing": rel(2),
            "panel.background": element_rect(
                fill=_col_mix(ink, paper, 0.92), colour=None
            ),
            "panel.border": element_blank(),
            "panel.grid": element_line(colour=paper),
            "panel.grid.minor": element_line(linewidth=rel(0.5)),
            "panel.spacing": None,
            "panel.spacing.x": None,
            "panel.spacing.y": None,
            "panel.ontop": False,
            "strip.background": element_rect(
                fill=_col_mix(ink, paper, 0.85), colour=None
            ),
            "strip.clip": "on",
            "strip.text": element_text(
                colour=_col_mix(ink, paper, 0.1),
                size=rel(0.8),
                margin=margin_auto(0.8 * half_line),
            ),
            "strip.text.x": None,
            "strip.text.y": element_text(angle=-90),
            "strip.text.y.left": element_text(angle=90),
            "strip.placement": "inside",
            "strip.placement.x": None,
            "strip.placement.y": None,
            "strip.switch.pad.grid": grid_unit(half_line / 2, "pt"),
            "strip.switch.pad.wrap": grid_unit(half_line / 2, "pt"),
            "plot.background": element_rect(colour=paper),
            "plot.title": element_text(
                size=rel(1.2), hjust=0, vjust=1, margin=margin(b=half_line)
            ),
            "plot.title.position": "panel",
            "plot.subtitle": element_text(hjust=0, vjust=1, margin=margin(b=half_line)),
            "plot.caption": element_text(
                size=rel(0.8), hjust=1, vjust=1, margin=margin(t=half_line)
            ),
            "plot.caption.position": "panel",
            "plot.tag": element_text(size=rel(1.2), hjust=0.5, vjust=0.5),
            "plot.tag.position": "topleft",
            "plot.margin": None,
        },
        complete=True,
    )
    return theme_all_null().replace(t)


theme_gray = theme_grey


def _base(
    fun,
    base_size,
    base_family,
    header_family,
    base_line_size,
    base_rect_size,
    ink,
    paper,
    accent,
):
    return fun(
        base_size=base_size,
        base_family=base_family,
        header_family=header_family,
        base_line_size=base_line_size,
        base_rect_size=base_rect_size,
        ink=ink,
        paper=paper,
        accent=accent,
    )


def theme_bw(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """A white panel with a dark border and grey grid lines."""
    return _base(
        theme_grey,
        base_size,
        base_family,
        header_family,
        base_line_size,
        base_rect_size,
        ink,
        paper,
        accent,
    ).replace(
        theme(
            {
                "panel.background": element_rect(fill=paper, colour=None),
                "panel.border": element_rect(colour=_col_mix(ink, paper, 0.2)),
                "panel.grid": element_line(colour=_col_mix(ink, paper, 0.92)),
                "panel.grid.minor": element_line(linewidth=rel(0.5)),
                "strip.background": element_rect(
                    fill=_col_mix(ink, paper, 0.851),
                    colour=_col_mix(ink, paper, 0.2),
                ),
            },
            complete=True,
        )
    )


def theme_linedraw(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """Black lines of several widths on white."""
    half_line = base_size / 2
    return _base(
        theme_bw,
        base_size,
        base_family,
        header_family,
        base_line_size,
        base_rect_size,
        ink,
        paper,
        accent,
    ).replace(
        theme(
            {
                "axis.text": element_text(colour=ink, size=rel(0.8)),
                "axis.ticks": element_line(colour=ink, linewidth=rel(0.5)),
                "panel.border": element_rect(colour=ink, linewidth=rel(1)),
                "panel.grid": element_line(colour=ink),
                "panel.grid.major": element_line(linewidth=rel(0.1)),
                "panel.grid.minor": element_line(linewidth=rel(0.05)),
                "strip.background": element_rect(fill=ink),
                "strip.text": element_text(
                    colour=paper, size=rel(0.8), margin=margin_auto(0.8 * half_line)
                ),
            },
            complete=True,
        )
    )


def theme_light(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """Light grey lines and axes on white."""
    half_line = base_size / 2
    return _base(
        theme_grey,
        base_size,
        base_family,
        header_family,
        base_line_size,
        base_rect_size,
        ink,
        paper,
        accent,
    ).replace(
        theme(
            {
                "panel.background": element_rect(fill=paper, colour=None),
                "panel.border": element_rect(
                    colour=_col_mix(ink, paper, 0.702), linewidth=rel(1)
                ),
                "panel.grid": element_line(colour=_col_mix(ink, paper, 0.871)),
                "panel.grid.major": element_line(linewidth=rel(0.5)),
                "panel.grid.minor": element_line(linewidth=rel(0.25)),
                "axis.ticks": element_line(
                    colour=_col_mix(ink, paper, 0.702), linewidth=rel(0.5)
                ),
                "strip.background": element_rect(
                    fill=_col_mix(ink, paper, 0.702), colour=None
                ),
                "strip.text": element_text(
                    colour=paper, size=rel(0.8), margin=margin_auto(0.8 * half_line)
                ),
            },
            complete=True,
        )
    )


def theme_dark(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """A dark panel with thin light grid lines."""
    half_line = base_size / 2
    return _base(
        theme_grey,
        base_size,
        base_family,
        header_family,
        base_line_size,
        base_rect_size,
        ink,
        paper,
        accent,
    ).replace(
        theme(
            {
                "panel.background": element_rect(
                    fill=_col_mix(ink, paper, 0.499), colour=None
                ),
                "panel.grid": element_line(colour=_col_mix(ink, paper, 0.42)),
                "panel.grid.major": element_line(linewidth=rel(0.5)),
                "panel.grid.minor": element_line(linewidth=rel(0.25)),
                "axis.ticks": element_line(
                    colour=_col_mix(ink, paper, 0.2), linewidth=rel(0.5)
                ),
                "strip.background": element_rect(
                    fill=_col_mix(ink, paper, 0.15), colour=None
                ),
                "strip.text": element_text(
                    colour=_col_mix(ink, paper, 0.899),
                    size=rel(0.8),
                    margin=margin_auto(0.8 * half_line),
                ),
            },
            complete=True,
        )
    )


def theme_minimal(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """Grid lines only: no background, border or ticks."""
    return _base(
        theme_bw,
        base_size,
        base_family,
        header_family,
        base_line_size,
        base_rect_size,
        ink,
        paper,
        accent,
    ).replace(
        theme(
            {
                "axis.ticks": element_blank(),
                "axis.text.x.bottom": element_text(margin=margin(t=0.45 * base_size)),
                "axis.text.x.top": element_text(margin=margin(b=0.45 * base_size)),
                "axis.text.y.left": element_text(margin=margin(r=0.45 * base_size)),
                "axis.text.y.right": element_text(margin=margin(l=0.45 * base_size)),
                "legend.background": element_blank(),
                "legend.key": element_blank(),
                "panel.background": element_blank(),
                "panel.border": element_blank(),
                "strip.background": element_blank(),
                "plot.background": element_rect(fill=paper, colour=None),
            },
            complete=True,
        )
    )


def theme_classic(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """Axis lines and no grid."""
    return _base(
        theme_bw,
        base_size,
        base_family,
        header_family,
        base_line_size,
        base_rect_size,
        ink,
        paper,
        accent,
    ).replace(
        theme(
            {
                "panel.border": element_blank(),
                "panel.grid": element_blank(),
                "axis.text": element_text(size=rel(0.8)),
                "axis.line": element_line(lineend="square"),
                "axis.ticks": element_line(),
                "strip.background": element_rect(linewidth=rel(2)),
            },
            complete=True,
        )
    )


def _alpha_hex(colour: str, alpha: float) -> str:
    """scales' ``alpha(colour, alpha)`` as a hex string."""
    from .._farver import decode_rgb, encode_rgb

    rgba = decode_rgb([colour])
    return encode_rgb(rgba[:, :3], alpha=[alpha])[0]


def theme_void(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper=None,
    accent: str = "#3366FF",
) -> Theme:
    """Nothing but the data, the legend and the titles."""
    base_line_size = base_size / 22 if base_line_size is None else base_line_size
    paper = _alpha_hex(ink, 0) if paper is None else paper
    half_line = base_size / 2
    t = theme(
        {
            "line": element_blank(),
            "rect": element_rect(
                fill=paper,
                colour=None,
                linewidth=0,
                linetype=1,
                inherit_blank=False,
                linejoin="round",
            ),
            "polygon": element_blank(),
            "point": element_blank(),
            "text": element_text(
                family=base_family,
                face="plain",
                colour=ink,
                size=base_size,
                lineheight=0.9,
                hjust=0.5,
                vjust=0.5,
                angle=0,
                margin=margin(),
                debug=False,
            ),
            "title": element_text(family=header_family),
            "spacing": grid_unit(half_line, "pt"),
            "margins": margin_auto(half_line),
            "geom": element_geom(
                ink=ink,
                paper=paper,
                accent=accent,
                linewidth=base_line_size,
                borderwidth=base_line_size,
                linetype=1,
                bordertype=1,
                family=base_family,
                fontsize=base_size,
                pointsize=(base_size / 11) * 1.5,
                pointshape=19,
            ),
            "axis.text": element_blank(),
            "axis.title": element_blank(),
            "axis.ticks.length": rel(0),
            "axis.ticks.length.x": None,
            "axis.ticks.length.x.top": None,
            "axis.ticks.length.x.bottom": None,
            "axis.ticks.length.y": None,
            "axis.ticks.length.y.left": None,
            "axis.ticks.length.y.right": None,
            "axis.minor.ticks.length": None,
            "legend.box": None,
            "legend.key.size": grid_unit(1.2, "lines"),
            "legend.position": "right",
            "legend.text": element_text(size=rel(0.8)),
            "legend.title": element_text(hjust=0),
            "legend.key.spacing": rel(1),
            "legend.margin": margin_auto(0),
            "legend.box.margin": margin_auto(0),
            "legend.box.spacing": grid_unit(0.2, "cm"),
            "legend.ticks.length": rel(0.2),
            "legend.background": element_blank(),
            "legend.frame": element_blank(),
            "legend.box.background": element_blank(),
            "strip.clip": "on",
            "strip.text": element_text(size=rel(0.8)),
            "strip.switch.pad.grid": rel(0.5),
            "strip.switch.pad.wrap": rel(0.5),
            "strip.background": element_blank(),
            "panel.ontop": False,
            "panel.spacing": None,
            "panel.background": element_blank(),
            "panel.border": element_blank(),
            "plot.margin": margin_auto(0),
            "plot.title": element_text(
                size=rel(1.2), hjust=0, vjust=1, margin=margin(t=half_line)
            ),
            "plot.title.position": "panel",
            "plot.subtitle": element_text(hjust=0, vjust=1, margin=margin(t=half_line)),
            "plot.caption": element_text(
                size=rel(0.8), hjust=1, vjust=1, margin=margin(t=half_line)
            ),
            "plot.caption.position": "panel",
            "plot.tag": element_text(size=rel(1.2), hjust=0.5, vjust=0.5),
            "plot.tag.position": "topleft",
            "plot.background": element_rect(),
        },
        complete=True,
    )
    return theme_all_null().replace(t)


def theme_test(
    base_size: float = 11,
    base_family: str = "",
    header_family=None,
    base_line_size=None,
    base_rect_size=None,
    ink: str = "black",
    paper: str = "white",
    accent: str = "#3366FF",
) -> Theme:
    """theme_grey's layout without its grid, for visual tests."""
    base_line_size = base_size / 22 if base_line_size is None else base_line_size
    base_rect_size = base_size / 22 if base_rect_size is None else base_rect_size
    half_line = base_size / 2
    t = theme(
        {
            "line": element_line(
                colour=ink,
                linewidth=base_line_size,
                linetype=1,
                lineend="butt",
                linejoin="round",
            ),
            "rect": element_rect(
                fill=paper,
                colour=ink,
                linewidth=base_rect_size,
                linetype=1,
                linejoin="round",
            ),
            "text": element_text(
                family=base_family,
                face="plain",
                colour=ink,
                size=base_size,
                lineheight=0.9,
                hjust=0.5,
                vjust=0.5,
                angle=0,
                margin=margin(),
                debug=False,
            ),
            "point": element_point(
                colour=ink,
                shape=19,
                fill=paper,
                size=(base_size / 11) * 1.5,
                stroke=base_line_size,
            ),
            "polygon": element_polygon(
                fill=paper,
                colour=ink,
                linewidth=base_rect_size,
                linetype=1,
                linejoin="round",
            ),
            "title": element_text(family=header_family),
            "spacing": grid_unit(half_line, "pt"),
            "margins": margin_auto(half_line),
            "geom": element_geom(
                ink=ink,
                paper=paper,
                accent=accent,
                linewidth=base_line_size,
                borderwidth=base_line_size,
                family=base_family,
                fontsize=base_size,
                linetype=1,
                pointsize=(base_size / 11) * 1.5,
                pointshape=19,
            ),
            "axis.line": element_blank(),
            "axis.line.x": None,
            "axis.line.y": None,
            "axis.text": element_text(
                size=rel(0.8), colour=_col_mix(ink, paper, 0.302)
            ),
            "axis.text.x": element_text(margin=margin(t=0.8 * half_line / 2), vjust=1),
            "axis.text.x.top": element_text(
                margin=margin(b=0.8 * half_line / 2), vjust=0
            ),
            "axis.text.y": element_text(margin=margin(r=0.8 * half_line / 2), hjust=1),
            "axis.text.y.right": element_text(
                margin=margin(l=0.8 * half_line / 2), hjust=0
            ),
            "axis.ticks": element_line(colour=_col_mix(ink, paper, 0.2)),
            "axis.ticks.length": rel(0.5),
            "axis.ticks.length.x": None,
            "axis.ticks.length.x.top": None,
            "axis.ticks.length.x.bottom": None,
            "axis.ticks.length.y": None,
            "axis.ticks.length.y.left": None,
            "axis.ticks.length.y.right": None,
            "axis.minor.ticks.length": rel(0.75),
            "axis.title.x": element_text(margin=margin(t=half_line / 2), vjust=1),
            "axis.title.x.top": element_text(margin=margin(b=half_line / 2), vjust=0),
            "axis.title.y": element_text(
                angle=90, margin=margin(r=half_line / 2), vjust=1
            ),
            "axis.title.y.right": element_text(
                angle=-90, margin=margin(l=half_line / 2), vjust=1
            ),
            "legend.background": element_rect(colour=None),
            "legend.spacing": rel(2),
            "legend.spacing.x": None,
            "legend.spacing.y": None,
            "legend.margin": margin_auto(0, unit="cm"),
            "legend.key": None,
            "legend.key.size": grid_unit(1.2, "lines"),
            "legend.key.height": None,
            "legend.key.width": None,
            "legend.key.spacing": None,
            "legend.key.spacing.x": None,
            "legend.key.spacing.y": None,
            "legend.text": element_text(size=rel(0.8)),
            "legend.title": element_text(hjust=0),
            "legend.ticks.length": rel(0.2),
            "legend.position": "right",
            "legend.direction": None,
            "legend.justification": "center",
            "legend.box": None,
            "legend.box.margin": margin_auto(0, unit="cm"),
            "legend.box.background": element_blank(),
            "legend.box.spacing": rel(2),
            "panel.background": element_rect(fill=paper, colour=None),
            "panel.border": element_rect(colour=_col_mix(ink, paper, 0.2)),
            "panel.grid.major": element_blank(),
            "panel.grid.minor": element_blank(),
            "panel.spacing": None,
            "panel.spacing.x": None,
            "panel.spacing.y": None,
            "panel.ontop": False,
            "strip.background": element_rect(
                fill=_col_mix(ink, paper, 0.85), colour=_col_mix(ink, paper, 0.2)
            ),
            "strip.clip": "on",
            "strip.text": element_text(
                colour=_col_mix(ink, paper, 0.1),
                size=rel(0.8),
                margin=margin_auto(0.8 * half_line),
            ),
            "strip.text.x": None,
            "strip.text.y": element_text(angle=-90),
            "strip.text.y.left": element_text(angle=90),
            "strip.placement": "inside",
            "strip.placement.x": None,
            "strip.placement.y": None,
            "strip.switch.pad.grid": rel(0.5),
            "strip.switch.pad.wrap": rel(0.5),
            "plot.background": element_rect(colour=paper),
            "plot.title": element_text(
                size=rel(1.2), hjust=0, vjust=1, margin=margin(b=half_line)
            ),
            "plot.title.position": "panel",
            "plot.subtitle": element_text(hjust=0, vjust=1, margin=margin(b=half_line)),
            "plot.caption": element_text(
                size=rel(0.8), hjust=1, vjust=1, margin=margin(t=half_line)
            ),
            "plot.caption.position": "panel",
            "plot.tag": element_text(size=rel(1.2), hjust=0.5, vjust=0.5),
            "plot.tag.position": "topleft",
            "plot.margin": None,
        },
        complete=True,
    )
    return theme_all_null().replace(t)


_THEME_DEFAULT: list[Theme] = []


def _theme_default() -> Theme:
    """``ggplot_global$theme_default``: ``theme_grey()``, built once."""
    if not _THEME_DEFAULT:
        _THEME_DEFAULT.append(theme_grey())
    return _THEME_DEFAULT[0]


_THEME_CURRENT: list[Theme] = []


def is_theme(x) -> bool:
    """ggplot2's ``is_theme``."""
    return isinstance(x, Theme)


def get_theme() -> Theme:
    """ggplot2's ``get_theme``: ``ggplot_global$theme_current``, the theme
    every plot's own is completed with when it is drawn (``theme_grey()``
    until :func:`set_theme`)."""
    return _THEME_CURRENT[0] if _THEME_CURRENT else _theme_default()


theme_get = get_theme


def set_theme(new=None) -> Theme:
    """ggplot2's ``set_theme``: ``new`` (``theme_grey()`` when None) the
    current theme; the one it replaces returned."""
    from ._util import stop_input_type

    new = _theme_default() if new is None else new
    if not is_theme(new):
        stop_input_type(new, "a <theme> object", "new")
    old = get_theme()
    _THEME_CURRENT[:] = [new]
    return old


theme_set = set_theme


def update_theme(**kwargs) -> Theme:
    """ggplot2's ``update_theme``: the current theme plus ``theme(...)``
    set as the current one, returning the theme it replaces."""
    return set_theme(get_theme() + theme(**kwargs))


theme_update = update_theme


def replace_theme(**kwargs) -> Theme:
    """ggplot2's ``replace_theme``: the current theme ``%+replace%``
    ``theme(...)`` set as the current one, returning the theme it
    replaces."""
    return set_theme(get_theme().replace(theme(**kwargs)))


theme_replace = replace_theme


def reset_theme_settings(reset_current=True) -> None:
    """ggplot2's ``reset_theme_settings``: the current theme back to
    ``theme_grey()`` when ``reset_current`` (the element tree is fixed in
    hea)."""
    if reset_current is True:
        _THEME_CURRENT[:] = [_theme_default()]

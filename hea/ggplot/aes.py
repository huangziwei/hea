"""``aes()`` — aesthetic mapping.

An ``Aes`` is a dict from canonical aesthetic name (``"x"``, ``"y"``,
``"colour"``, …) to a *mapping value*. The mapping value can be:

* a column name (bare string that exists in the layer's data frame);
* an expression string parseable by :func:`hea.formula.parse` (e.g.
  ``"log(price)"``); the expression is evaluated against the data
  frame plus the caller's frame at ggplot construction;
* a Python callable ``data -> Series-like`` for the rare cases where
  the expression form is awkward (e.g. column names that contain
  parentheses).

Disambiguation between "bare column name" and "expression" is delegated
to the formula parser: it produces a typed AST. A single :class:`Name`
node whose identifier matches a column means column lookup; any other
AST shape is evaluated as an expression.
"""

from __future__ import annotations

# ggplot2's ``ggplot_global$base_to_ggplot``: base graphics' names
_BASE_TO_GGPLOT = {
    "col": "colour",
    "color": "colour",
    "pch": "shape",
    "cex": "size",
    "lty": "linetype",
    "lwd": "linewidth",
    "srt": "angle",
    "adj": "hjust",
    "bg": "fill",
    "fg": "colour",
    "min": "ymin",
    "max": "ymax",
}

_POSITIONAL_AES = ("x", "y")

_ALL_AES_NAMES = frozenset(
    {
        "x",
        "y",
        "z",
        "xmin",
        "xmax",
        "ymin",
        "ymax",
        "xend",
        "yend",
        "xintercept",
        "yintercept",
        "slope",
        "intercept",
        "colour",
        "color",
        "fill",
        "alpha",
        "size",
        "shape",
        "linetype",
        "linewidth",
        "stroke",
        "label",
        "family",
        "fontface",
        "hjust",
        "vjust",
        "angle",
        "lineheight",
        "group",
        "weight",
        "lower",
        "middle",
        "upper",
        "ymin_final",
        "ymax_final",
        "outlier_colour",
        "outlier_color",
        "outlier_fill",
        "outlier_shape",
        "outlier_size",
        "outlier_stroke",
        "outlier_alpha",
        "width",
        "height",
        "curvature",
    }
)


def _canon(name: str) -> str:
    """ggplot2's ``standardise_aes_names``: the first ``color`` in the name
    spelled ``colour`` (``point_color`` is ``point_colour``), then a base
    graphics name (``pch``, ``lty``, ...) as ggplot2's."""
    name = name.replace("color", "colour", 1)
    return _BASE_TO_GGPLOT.get(name, name)


def split_layer_kwargs(kwargs: dict) -> tuple[dict, dict]:
    """A geom factory's ``**kwargs`` as ``(aes_params, geom_params)``: all
    of them geom parameters, in the order given, which ``Layer`` splits
    as ggplot2's ``layer()`` does (an aesthetic's name makes an
    aesthetic parameter) and checks in that order."""
    return {}, dict(kwargs)


class Aes(dict):
    """Aesthetic mapping. ``dict`` subclass so ``aes(...) + aes(...)`` merges
    by right-side override — a hea convenience. (ggplot2 does not merge
    bare aes objects this way; you'd write ``ggplot(d, aes(x=a)) + aes(y=b)``,
    which the plot's ``+`` dispatch then merges into the layer mapping.)"""

    def __add__(self, other: Aes) -> Aes:
        return Aes({**self, **other})

    def __repr__(self) -> str:
        body = ", ".join(f"{k}={v!r}" for k, v in self.items())
        return f"aes({body})"


class AfterStat:
    """Marker: resolve this aes value *after* the stat has run.

    ggplot2's ``after_stat()`` lets aes mappings reference computed stat
    columns (``count``, ``density``, ``prop``, …). In R the bare-name form
    works via NSE; in Python pass a string (``after_stat("count")``) or a
    callable (``after_stat(lambda d: d["count"] / d["count"].sum())``).
    """

    __slots__ = ("expr",)

    def __init__(self, expr):
        self.expr = expr

    def __repr__(self) -> str:
        return f"after_stat({self.expr!r})"


def defaults_aes(x, y) -> Aes:
    """ggplot2's ``defaults(x, y)`` of two mappings: ``x``'s aesthetics,
    then those of ``y`` that ``x`` lacks."""
    x = x if x is not None else {}
    y = y if y is not None else {}
    return Aes({**x, **{k: v for k, v in y.items() if k not in x}})


def after_stat(expr) -> AfterStat:
    return AfterStat(expr)


class AfterScale:
    """Marker: resolve this aes value *after* the non-positional scale has
    mapped (e.g. when you want to tweak a scale-output colour value)."""

    __slots__ = ("expr",)

    def __init__(self, expr):
        self.expr = expr

    def __repr__(self) -> str:
        return f"after_scale({self.expr!r})"


def after_scale(expr) -> AfterScale:
    return AfterScale(expr)


class Unlabelled(Aes):
    """ggplot2's ``unlabelled`` mapping (``aes_all()``'s): a layer that maps
    with it and does not inherit the plot's mapping gives the plot no
    labels (``setup_plot_labels``)."""


def aes_all(names) -> Aes:
    """ggplot2's ``aes_all(vars)``: each name mapped to the column of that
    name, the aesthetics' names standardised (``rename_aes``), in the
    order given (``aes()`` puts ``x`` and ``y`` first); ``unlabelled``."""
    out = Unlabelled()
    for name in names:
        out[_canon(name)] = name
    return out


def aes(*args, **kwargs) -> Aes:
    """Build an :class:`Aes` mapping (variable → aesthetic).

    Positional args fill ``x`` then ``y``: ``aes("wt", "mpg")`` ≡
    ``aes(x="wt", y="mpg")``. Keyword args set any aes by name; American
    spellings (``color``, ``gray``) canonicalise to British (``colour``,
    ``grey``).

    **When you don't need ``aes()``** — direct kwargs are syntactic sugar:

    * Plot-level: ``df.ggplot(x="wt", y="mpg", color="cyl")`` is
      equivalent to ``df.ggplot(aes(x="wt", y="mpg", color="cyl"))``.
    * Layer-level: ``geom_point(color="species", x="bill_length_mm")``
      works too — string values that match a data column become
      mappings, others (``color="red"``, ``color="#FF0000"``) stay as
      constants. The "matches a column" rule is the disambiguation.

    **When you DO need ``aes()``** — three cases that kwargs can't
    cleanly express:

    1. **``after_stat()`` / ``after_scale()`` markers**::

           geom_histogram(aes(y=after_stat("density")))

       The marker wraps the aesthetic value (= reference a stat-output
       column, not a data column).

    2. **Composing or sharing a mapping** across plots / layers::

           common = aes(x="mpg", y="disp", color="species")
           p1 = ggplot(df1) + geom_point(common)
           p2 = ggplot(df2) + geom_point(common)

       A reusable, named mapping object is cleaner than spreading
       a dict.

    3. **Forcing MAP semantics when the column name collides with a
       constant**, e.g. a column literally named ``"red"``::

           geom_point(aes(color="red"))   # MAP — column "red"
           geom_point(color="red")         # SET — the constant

       Inside ``aes()``, every value is unconditionally a column
       reference / expression — no SET ambiguity.

    For everything else, kwargs are usually clearer.

    As ggplot2's ``aes(x, y, ...)``, the mapping has ``x`` and ``y`` first
    (positional or named), then the other aesthetics in the order given.
    """
    if len(args) > len(_POSITIONAL_AES):
        raise TypeError(
            f"aes() takes at most {len(_POSITIONAL_AES)} positional args "
            f"({_POSITIONAL_AES}); got {len(args)}"
        )
    formals = dict(zip(_POSITIONAL_AES, args))
    for name in _POSITIONAL_AES:
        if name in kwargs:
            if name in formals:
                raise TypeError(
                    f'formal argument "{name}" matched by multiple actual arguments'
                )
            formals[name] = kwargs[name]
    out = Aes()
    for name in _POSITIONAL_AES:
        if name in formals:
            out[name] = formals[name]
    for k, v in kwargs.items():
        if k not in _POSITIONAL_AES:
            out[_canon(k)] = v
    return out

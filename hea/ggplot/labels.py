"""``labs`` / ``xlab`` / ``ylab`` / ``ggtitle`` — set axis, title, and guide
labels — and ggplot2's labels.R behind them: ``setup_plot_labels``, which
``ggplot_build`` runs to take a default label for each aesthetic from the
layers' mappings, ``make_labels``, ``Scale$make_title`` and ``get_labs``.

``labs(...)`` returns a :class:`Labels` whose ``+`` into a ggplot merges into
``plot.labels`` (handled in ``core.py:ggplot_add``). Passing ``None``
explicitly **suppresses** the label (ggplot2's ``labs(x = NULL)``); a
``waiver()``, the default, leaves the plot's own label in place.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from ._util import _WAIVER, is_waiver


@dataclass
class Labels:
    labels: dict = field(default_factory=dict)


def labs(
    *,
    title=_WAIVER,
    subtitle=_WAIVER,
    caption=_WAIVER,
    tag=_WAIVER,
    dictionary=_WAIVER,
    alt=_WAIVER,
    alt_insight=_WAIVER,
    **kwargs,
):
    """ggplot2's ``labs()``: labels for aesthetics (``x``, ``colour``, ...)
    and the plot's ``title``, ``subtitle``, ``caption``, ``tag``, ``alt``
    text (a formula is a function of the plot), ``alt_insight`` and a
    ``dictionary`` naming variables. A waiver, the default, keeps the label
    the plot works out; ``None`` removes it (``labs(x = NULL)``). Names are
    standardised as ``rename_aes`` does (``color`` is ``colour``, ``pch``
    is ``shape``); two that become one warn and are an error, as the labels
    class validates them."""
    from ._util import allow_lambda, oxford_comma
    from .aes import _canon

    args = {
        **kwargs,
        "title": title,
        "subtitle": subtitle,
        "caption": caption,
        "tag": tag,
        "alt": allow_lambda(alt),
        "alt_insight": alt_insight,
        "dictionary": dictionary,
    }
    kept = [(_canon(k), v) for k, v in args.items() if not is_waiver(v)]
    names = [k for k, _ in kept]
    dups = list(dict.fromkeys(k for i, k in enumerate(names) if k in names[:i]))
    if dups:
        from ._util import cli_collapse

        warnings.warn(
            f"Duplicated aesthetics after name standardisation: {cli_collapse(dups)}",
            UserWarning,
            stacklevel=2,
        )
        raise ValueError(
            "<ggplot2::labels> object is invalid:\n- labels cannot contain "
            f"duplicate names ({oxford_comma(dups, final='and')})."
        )
    return Labels(labels=dict(kept))


def xlab(label):
    """Sugar for ``labs(x=label)``. Pass ``None`` to suppress."""
    return labs(x=label)


def ylab(label):
    """Sugar for ``labs(y=label)``. Pass ``None`` to suppress."""
    return labs(y=label)


def ggtitle(label, subtitle=_WAIVER):
    """Sugar for ``labs(title=label, subtitle=subtitle)``."""
    return labs(title=label, subtitle=subtitle)


# ``fn_fmls_names(labs)``: labels that need no layer to mean something
_LABS_FORMALS = frozenset(
    {"title", "subtitle", "caption", "tag", "dictionary", "alt", "alt_insight"}
)


class _Fallback(str):
    """A label with R's ``fallback`` attribute: an aesthetic's own name for
    a constant mapping, or a label from a stat's ``default_aes``, which a
    later layer's own label replaces."""

    __slots__ = ()


def _text_label(text: str, columns=()) -> str:
    """``make_labels``' label of a mapping given as text: a column's or a
    symbol's name as it is (``as_string``), else rlang's ``quo_text`` (base
    ``deparse`` at a width of 60) cut at the end of its first line with
    ``...``."""
    from ..formula import Name, ParseError, deparse_lines, parse

    if text in columns:
        return text
    try:
        node = parse(f"~ {text}").rhs
    except (ParseError, NotImplementedError):
        return text
    if isinstance(node, Name):
        return node.ident
    lines = deparse_lines(node, 60)
    return lines[0] + "..." if len(lines) > 1 else lines[0]


def _is_atomic(value) -> bool:
    """R's ``is.atomic`` of an aesthetic's value: a constant or a vector of
    them, which ``aes()`` keeps as the value rather than an expression."""
    import numpy as np
    import polars as pl

    return isinstance(
        value,
        (bool, int, float, complex, np.generic, list, tuple, np.ndarray, pl.Series),
    )


def _default_label(aesthetic: str, value, columns=()) -> str:
    """``make_labels``' ``default_label``: a missing or constant mapping
    labelled by the aesthetic's name (a fallback); otherwise the mapping
    out of ``after_stat()``/``after_scale()`` (``strip_stage``), a text one
    by :func:`_text_label`, a callable by its ``__hea_label__``, a polars
    expression by its output name, and any other by the aesthetic's name
    (a fallback)."""
    import polars as pl

    from ..formula import _deparse_num
    from .aes import AfterScale, AfterStat

    if value is None or _is_atomic(value):
        return _Fallback(aesthetic)
    if isinstance(value, (AfterStat, AfterScale)):
        value = value.expr
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _deparse_num(value)
    if isinstance(value, str):
        return _text_label(value, columns)
    label = getattr(value, "__hea_label__", None)
    if isinstance(label, str):
        return label
    if isinstance(value, pl.Expr):
        try:
            return value.meta.output_name()
        except pl.exceptions.ComputeError:
            pass
    return _Fallback(aesthetic)


def make_labels(mapping, columns=()) -> dict:
    """ggplot2's ``make_labels(mapping)``: each aesthetic's default label
    (:func:`_default_label`); ``columns`` are the data's, whose names are
    symbols."""
    return {k: _default_label(k, v, columns) for k, v in (mapping or {}).items()}


def _defaults(x: dict, y: dict) -> dict:
    """ggplot2's ``defaults(x, y)``: ``x``, then the entries of ``y`` that
    ``x`` lacks."""
    return {**x, **{k: v for k, v in y.items() if k not in x}}


def _stat_default_aes(stat) -> dict:
    """The stat's ``default_aes`` as ``make_labels`` reads it: its
    ``after_stat()`` and ``after_scale()`` expressions and its constants."""
    from .aes import AfterScale, AfterStat

    out: dict = {
        k: AfterStat(v) for k, v in getattr(stat, "default_aes_after_stat", {}).items()
    }
    for k, v in getattr(stat, "default_aes_after_scale", {}).items():
        out.setdefault(k, AfterScale(v))
    for k in getattr(stat, "default_aes_constant", ()):
        out.setdefault(k, None)
    return out


def _cli_val(value) -> str:
    """The value as ``setup_plot_labels`` lists it in its message: a
    function as ``<function>``, else ``as.character`` of the value
    (a vector deparsed) quoted as cli's ``.val`` quotes a string."""
    from .._rformat import r_encode_string
    from ..formula import _deparse_num

    if callable(value):
        return "<function>"

    def text(v) -> str:
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if v is None:
            return "NA"
        if isinstance(v, (int, float)):
            return _deparse_num(v)
        return str(v)

    if isinstance(value, (list, tuple)):
        inner = [
            r_encode_string(v, '"') if isinstance(v, str) else text(v) for v in value
        ]
        body = f"c({', '.join(inner)})"
    else:
        body = text(value)
    return r_encode_string(body, '"')


def setup_plot_labels(plot, layers, mappings, aes_params, data) -> dict:
    """ggplot2's ``setup_plot_labels``, which ``ggplot_build`` runs: each
    layer's labels (none from a layer whose mapping is ``unlabelled`` and
    not inherited) from its computed mapping less the aesthetics it sets as
    parameters, then its stat's ``default_aes`` as fallbacks; a layer's
    labels replace the fallbacks of the layers before it, but no other
    label. The plot's ``labs()`` then take precedence: those no layer maps
    (other than ``x``, ``y`` and ``labs()``'s own) are named in the message
    "Ignoring unknown labels" but kept, a function is applied to the
    default label, and a ``dictionary`` renames the labels it names."""
    from .._rmessage import message
    from .aes import Unlabelled

    labels: dict = {}
    for i, layer in enumerate(layers):
        if isinstance(layer.mapping, Unlabelled) and not layer.inherit_aes:
            continue
        exclude = set(aes_params[i] or {})
        mapping = {k: v for k, v in (mappings[i] or {}).items() if k not in exclude}
        columns = data[i].columns if data[i] is not None else ()
        mapping_default = make_labels(mapping, columns)
        stat_default = {
            k: _Fallback(v)
            for k, v in make_labels(_stat_default_aes(layer.stat)).items()
        }
        layer_labels = _defaults(mapping_default, stat_default)
        current = labels
        kept = {k: v for k, v in current.items() if not isinstance(v, _Fallback)}
        labels = _defaults(kept, layer_labels)
        if len(kept) < len(current):
            labels = _defaults(labels, current)

    plot_labels = dict(getattr(plot, "labels", None) or {})
    known = {*labels, *_LABS_FORMALS, "x", "y"}
    extra = [k for k, v in plot_labels.items() if v is not None and k not in known]
    if extra:
        lines = ["Ignoring unknown labels:"]
        lines += [f"\u2022 {k} : {_cli_val(plot_labels[k])}" for k in extra]
        message("\n".join(lines))
    plot_labels = {
        k: (v(labels.get(k) or "") if callable(v) else v)
        for k, v in plot_labels.items()
    }
    dictionary = plot_labels.get("dictionary")
    if dictionary:
        labels = {
            k: (dictionary[v] if isinstance(v, str) and v in dictionary else v)
            for k, v in labels.items()
        }
    return _defaults(plot_labels, labels)


def make_title(guide_title=_WAIVER, scale_title=_WAIVER, label_title=None):
    """ggplot2's ``Scale$make_title``: the label, replaced by the scale's
    name and then by the guide's title, each unless a waiver (here
    missing), and each a function of the title before it if callable or a
    formula (``allow_lambda``)."""
    from ._util import allow_lambda

    title = label_title
    for given in (scale_title, guide_title):
        given = allow_lambda(given)
        if callable(given):
            title = given(title)
        elif given is not _WAIVER:
            title = given
    return title


def scale_title(scale):
    """A scale's ``name`` as ``make_title`` takes it: missing when the scale
    has none set."""
    return getattr(scale, "name", _WAIVER)


def get_labs(plot) -> dict:
    """ggplot2's ``get_labs(plot)``: the built plot's labels with the x and
    y titles the layout resolves (``x.sec`` and ``y.sec`` none without a
    secondary axis) and each legend's title, as they are drawn."""
    from .build import build
    from .guides import legend_titles

    out = build(plot)
    labs = dict(out.labels)
    xy: dict = {}
    for axis in ("x", "y"):
        panel = (out.panel_scales or {}).get(1) or {}
        scale = panel.get(axis) or (out.scales.get(axis) if out.scales else None)
        name = scale_title(scale) if scale is not None else _WAIVER
        xy[axis] = make_title(_WAIVER, name, labs.get(axis))
        xy[f"{axis}.sec"] = None
    labs = _defaults(xy, labs)
    return _defaults(legend_titles(plot, out), labs)

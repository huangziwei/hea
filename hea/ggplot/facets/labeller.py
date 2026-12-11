"""ggplot2's facet labellers (labeller.R).

A labeller takes the facet values of the strips to label, a ``polars``
DataFrame with a column per facet (``attrs`` naming the facet type and the
strip side, as R's ``attr(labels, "facet")`` and ``"type"``), and returns
the strips' text: a list with one list of strings per strip line, a label
per panel. ``multi_line`` labellers give a line per facet;
``collapse_labels_lines`` joins them with ``", "`` into one.
"""

from __future__ import annotations

import inspect

import polars as pl


class Labels:
    """The facet values a labeller is given: a column per facet, with R's
    ``facet`` (``"wrap"``/``"grid"``) and ``type`` (``"rows"``/``"cols"``)
    attributes."""

    def __init__(self, df: pl.DataFrame, facet: str = "wrap", type: str = "cols"):
        self.df = df
        self.facet = facet
        self.type = type


def _as_character(s) -> list:
    """``as.character`` of a facet's values, ``None`` for ``NA``."""
    from ..._rformat import r_as_character_double

    if isinstance(s, list):
        return [None if v is None else str(v) for v in s]
    if s.dtype.is_float():
        return [None if v is None else r_as_character_double(v) for v in s.to_list()]
    if s.dtype == pl.Boolean:
        return [None if v is None else ("TRUE" if v else "FALSE") for v in s.to_list()]
    from .facet import NA_LEVEL

    return [None if v == NA_LEVEL else v for v in s.cast(pl.Utf8).to_list()]


def _paste(*parts, sep: str = "") -> list[str]:
    """``paste(..., sep)`` of equal-length vectors, ``NA`` as ``"NA"``."""
    return [sep.join("NA" if p is None else str(p) for p in row) for row in zip(*parts)]


def _columns(labels) -> list[tuple[str, list]]:
    if isinstance(labels, Labels):
        labels = labels.df
    if isinstance(labels, pl.DataFrame):
        return [(c, _as_character(labels[c])) for c in labels.columns]
    return [(k, _as_character(v)) for k, v in labels.items()]


def collapse_labels_lines(labels: list[list]) -> list[list[str]]:
    """ggplot2's ``collapse_labels_lines``: the lines of each strip as one,
    joined by ``", "``."""
    return [_paste(*labels, sep=", ")]


def label_value(labels, multi_line: bool = True) -> list[list]:
    """ggplot2's ``label_value``: the facet values as text."""
    out = [v for _, v in _columns(labels)]
    return out if multi_line else collapse_labels_lines(out)


def label_both(labels, multi_line: bool = True, sep: str = ": ") -> list[list]:
    """ggplot2's ``label_both``: each value after its facet's name."""
    cols = _columns(labels)
    value = label_value(labels, multi_line=multi_line)
    n = len(cols[0][1]) if cols else 0
    if multi_line:
        variable = [[name] * n for name, _ in cols]
        return [_paste(variable[i], value[i], sep=sep) for i in range(len(value))]
    variable = [", ".join(name for name, _ in cols)] * n
    values = _paste(*[v for _, v in cols], sep=", ")
    return [_paste(variable, values, sep=sep)]


def label_context(labels, multi_line: bool = True, sep: str = ": ") -> list[list]:
    """ggplot2's ``label_context``: ``label_value`` for one facet,
    ``label_both`` for several."""
    if len(_columns(labels)) == 1:
        return label_value(labels, multi_line)
    return label_both(labels, multi_line)


def label_parsed(labels, multi_line: bool = True):
    """ggplot2's ``label_parsed``: plotmath expressions, which hea does not
    draw."""
    raise NotImplementedError(
        "label_parsed() needs R's plotmath, which hea does not port"
    )


def label_bquote(rows=None, cols=None, default=None):
    """ggplot2's ``label_bquote``: plotmath expressions, which hea does not
    draw."""
    raise NotImplementedError(
        "label_bquote() needs R's plotmath, which hea does not port"
    )


def _labeller(fun):
    fun.__hea_labeller__ = True
    return fun


for _f in (label_value, label_both, label_context):
    _labeller(_f)


def label_wrap_gen(width: int = 25, multi_line: bool = True):
    """ggplot2's ``label_wrap_gen``: ``label_value``'s text wrapped by
    ``strwrap`` to ``width``, its lines joined by newlines."""
    from ..._rformat import r_strwrap

    def fun(labels):
        out = label_value(labels, multi_line=multi_line)
        return [
            [None if x is None else "\n".join(r_strwrap(x, width)) for x in line]
            for line in out
        ]

    return _labeller(fun)


def is_labeller(x) -> bool:
    return getattr(x, "__hea_labeller__", False)


def _dispatch_args(f, **kwargs):
    """ggplot2's ``dispatch_args``: ``f`` with the arguments it takes of
    ``kwargs`` set."""
    try:
        params = inspect.signature(f).parameters
    except (TypeError, ValueError):
        return f
    given = {
        k: v
        for k, v in kwargs.items()
        if k in params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    }
    if not given:
        return f

    def wrapped(labels):
        return f(labels, **given)

    return wrapped


def as_labeller(x, default=label_value, multi_line: bool = True):
    """ggplot2's ``as_labeller``: a labeller as itself; a function of the
    values, or a lookup (a ``dict``, R's named character vector, an absent
    name ``NA``), applied to each label before ``default``."""

    def fun(labels):
        cols = _columns(labels)
        as_chr = pl.DataFrame({k: pl.Series(k, v, dtype=pl.Utf8) for k, v in cols})
        dflt = _dispatch_args(default, multi_line=multi_line)
        if is_labeller(x):
            return _dispatch_args(x, multi_line=multi_line)(as_chr)
        if callable(x):
            return dflt({k: _call_on(x, v) for k, v in cols})
        if isinstance(x, dict):
            return dflt({k: [x.get(v) for v in vals] for k, vals in cols})
        return dflt(as_chr)

    return _labeller(fun)


def _call_on(f, values: list) -> list:
    """``lapply(labels, f)``'s element: ``f`` of each of a facet's labels
    (R's functions there are vectorised over them)."""
    out = [None if v is None else f(v) for v in values]
    return [None if v is None else str(v) for v in out]


def labeller(
    *,
    _rows=None,
    _cols=None,
    _multi_line: bool = True,
    _default=label_value,
    **dots,
):
    """ggplot2's ``labeller()``: a labeller per facet (``dots``, each
    through :func:`as_labeller`, missing labels from ``_default``), or one
    for the rows or the columns of a grid (``_rows``, ``_cols``; R's
    ``.rows``, ``.cols``)."""
    default = as_labeller(_default)

    def fun(labels):
        cols = _columns(labels)
        if _rows is not None or _cols is not None:
            margin = _resolve_labeller(_rows, _cols, labels)
        else:
            margin = None
        if margin is None:
            labellers = {k: as_labeller(v, default=default) for k, v in dots.items()}
        else:
            margin = as_labeller(margin, default=default, multi_line=_multi_line)
            names = [k for k, _ in cols]
            if any(k in names for k in dots):
                kind = getattr(labels, "type", "cols")
                raise ValueError(
                    f"Conflict between `.{kind}` and "
                    + ", ".join(f"`{k}`" for k in dots)
                    + "."
                )
            return margin(labels)
        out = []
        for name, values in cols:
            one = {name: values}
            if name in labellers:
                lbls = list(labellers[name](one)[0])
                fallback = default(one)[0]
                lbls = [fb if v is None else v for v, fb in zip(lbls, fallback)]
            else:
                lbls = default(one)[0]
            out.append(lbls)
        return out if _multi_line else collapse_labels_lines(out)

    return _labeller(fun)


def _resolve_labeller(rows, cols, labels):
    """ggplot2's ``resolve_labeller``: the labeller of the strips' side."""
    if cols is None and rows is None:
        raise ValueError("Supply one of `rows` or `cols`.")
    if getattr(labels, "facet", "wrap") == "wrap":
        if cols is not None and rows is not None:
            raise ValueError("Cannot supply both `rows` and `cols` to `facet_wrap()`.")
        return cols if cols is not None else rows
    return rows if getattr(labels, "type", "cols") == "rows" else cols


_BY_NAME = {
    "label_value": label_value,
    "label_both": label_both,
    "label_context": label_context,
    "label_parsed": label_parsed,
}


def validate_labeller(x):
    """ggplot2's ``validate_labeller``: ``match.fun`` of a name, and the
    error for a labeller of the defunct ``variable``/``value`` form."""
    if isinstance(x, str):
        if x not in _BY_NAME:
            raise ValueError(f"object '{x}' of mode 'function' was not found")
        x = _BY_NAME[x]
    if not callable(x):
        raise TypeError(f"'{x}' is not a function, character or symbol")
    try:
        params = inspect.signature(x).parameters
    except (TypeError, ValueError):
        return x
    if "variable" in params and "value" in params:
        raise RuntimeError(
            "Providing a labeller with `variable` and `value` arguments was "
            "deprecated in ggplot2 2.0.0 and is now defunct."
        )
    return x

"""ggplot2's facet machinery (facet-.R).

A facet specification is a ``dict`` of facet name → expression (a node of
``hea.formula``'s R grammar), as ``as_facets_list``/``compact_facets`` make
it from a formula or a list of expressions, each named by rlang's
``as_label``. ``combine_vars`` evaluates the facets in every layer's data
for the panels a layout has; ``map_facet_data`` places each row of a layer
in its panel, repeating a layer that lacks some facet once per panel value
of it. ``plyr_id`` is compat-plyr's ``id(drop = TRUE)``, which numbers the
panels.

Concrete subclasses override :meth:`Facet.compute_layout` (one row per
panel: ``PANEL``, ``ROW``, ``COL``, the facet values, ``SCALE_X``,
``SCALE_Y``) and :meth:`Facet.map_data`; the renderer asks
:meth:`Facet.share_axes` and :meth:`Facet.panel_strips`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import polars as pl

# facet-.R's NO_PANEL, the PANEL of a layer no panel takes
NO_PANEL = -1

# the level ``addNA`` gives a margin variable's missing values: a level of
# its own, before ``(all)``, that reads back as ``NA``
NA_LEVEL = "\x00NA"


class _MissingFacetVar(Exception):
    """A facet's expression read a column another layer has and this one
    lacks (``eval_facet``'s ``ggplot2_missing_facet_var``)."""


class _FacetEnv(dict):
    """``eval_facet``'s data mask: the columns of other layers bound to an
    error, so an expression reading one is no facet value for this
    layer."""

    def __init__(self, base: dict, missing):
        super().__init__(base)
        for name in missing:
            dict.__setitem__(self, name, _MissingFacetVar)

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if value is _MissingFacetVar:
            raise _MissingFacetVar(key)
        return value


def as_label(node) -> str:
    """rlang's ``as_label`` (deparse.R) of a facet's expression: a symbol's
    name; ``.data$x`` as ``x``; otherwise ``deparse_one``, base ``deparse``
    at 60 columns, where a call that does not fit one line is its function
    over ``...``, and a constant's text cut at its first line with
    ``...``."""
    from ...formula import (
        BinOp,
        Call,
        Literal,
        Name,
        Paren,
        Subscript,
        UnaryOp,
        deparse_lines,
    )

    if isinstance(node, Name):
        return node.ident
    if (
        isinstance(node, BinOp)
        and node.op == "$"
        and isinstance(node.left, Name)
        and node.left.ident == ".data"
        and isinstance(node.right, Name)
    ):
        return node.right.ident
    lines = deparse_lines(node, 60)
    if len(lines) == 1:
        return lines[0]
    if isinstance(node, (BinOp, Subscript)):
        raise NotImplementedError(
            "rlang's as_label_infix (an infix facet expression wider than 60 "
            "columns) is not ported"
        )
    if isinstance(node, Literal):
        return lines[0] + "..."
    if isinstance(node, Call):
        return deparse_lines(Call(node.fn, [Name("...")], ns=node.ns), 60)[0]
    if isinstance(node, UnaryOp):
        return node.op + "..."
    if isinstance(node, Paren):
        return "(...)"
    return lines[0] + "..."


def _simplify(node) -> list:
    """compat-plyr's ``simplify`` (``as_quoted`` of a formula): the terms of
    ``+``, ``*`` and ``~``, the right side of a ``-`` negated."""
    from ...formula import BinOp, Call, UnaryOp

    if isinstance(node, BinOp) and node.op in ("+", "*", "~"):
        return _simplify(node.left) + _simplify(node.right)
    if isinstance(node, BinOp) and node.op == "-":
        return [
            *_simplify(node.left),
            UnaryOp("-", Call("list", _simplify(node.right))),
        ]
    return [node]


def _named(nodes) -> dict:
    """``as_quosures(named = TRUE)`` without the ``.`` of a formula side
    (``discard_dots``)."""
    from ...formula import Dot, Name

    return {
        as_label(n): n
        for n in nodes
        if not isinstance(n, Dot) and not (isinstance(n, Name) and n.ident == ".")
    }


def _parse_facets(text: str):
    """``parse_expr`` of a facet specification: ``(lhs, rhs, is_formula)``."""
    from ...formula import parse

    f = parse(text)
    return f.lhs, f.rhs, f.lhs is not None or text.lstrip().startswith("~")


def _check_vars(x) -> None:
    from .._util import InputTypeError
    from ..aes import Aes

    if isinstance(x, Aes):
        raise InputTypeError("Please use `vars()` to supply facet variables.")


def as_facets_list(x) -> list[dict]:
    """ggplot2's ``as_facets_list``: a formula's sides, each a set of facets
    (a one-sided formula's left side empty); any other expression one set
    of one facet; a list of expressions one set per element (a formula
    element flattened over both its sides). A ``dict`` is a ``vars()``
    list already."""
    _check_vars(x)
    if x is None:
        return []
    if isinstance(x, dict):
        return [_vars_dict(x)]
    if isinstance(x, str):
        lhs, rhs, is_formula = _parse_facets(x)
        if is_formula:
            rows = {} if lhs is None else _named(_simplify(lhs))
            return [rows, _named(_simplify(rhs))]
        return [_named([rhs])]
    if isinstance(x, (list, tuple)):
        out = []
        for element in x:
            lhs, rhs, is_formula = _parse_facets(str(element))
            if is_formula:
                nodes = ([] if lhs is None else _simplify(lhs)) + _simplify(rhs)
            else:
                nodes = [rhs]
            out.append(_named(nodes))
        return out
    return [_named([_parse_facets(str(x))[1]])]


def _vars_dict(x: dict) -> dict:
    """A ``vars()`` list given as a dict of facet name → expression (R text
    or a parsed node)."""
    from ...formula import parse

    return {k: parse(v).rhs if isinstance(v, str) else v for k, v in x.items()}


def compact_facets(x) -> dict:
    """ggplot2's ``compact_facets``: the facets of ``as_facets_list`` in one
    specification."""
    out: dict = {}
    for facets in as_facets_list(x):
        out.update(facets)
    return out


def _vars_spec(x) -> dict:
    """A ``rows``/``cols`` keyword of ``facet_grid``, hea's ``vars()``: a
    string's ``+``-separated terms, or one facet per element of a list."""
    if x is None:
        return {}
    if isinstance(x, dict):
        return _vars_dict(x)
    if isinstance(x, str):
        _, rhs, _ = _parse_facets(x)
        return _named(_simplify(rhs))
    return compact_facets(list(x))


def eval_facet(node, data: pl.DataFrame, possible_columns, env: dict):
    """ggplot2's ``eval_facet``: a symbol is the column of that name or
    none; another expression is evaluated on the data, and is none when it
    reads a column only another layer has."""
    from ...formula import Name
    from ...plot.formula_eval import DEFAULT_ENV, eval_node

    if isinstance(node, Name):
        return data[node.ident] if node.ident in data.columns else None
    missing = [c for c in possible_columns if c not in data.columns]
    mask = _FacetEnv({**DEFAULT_ENV, **(env or {})}, missing)
    try:
        return eval_node(node, data, mask)
    except _MissingFacetVar:
        return None


def eval_facets(facets: dict, data, possible_columns, env: dict) -> pl.DataFrame:
    """ggplot2's ``eval_facets``: the values of the facets ``data`` has, a
    column each."""
    from .._util import to_series

    if data is None:
        data = pl.DataFrame()
    values = {}
    for name, node in facets.items():
        v = eval_facet(node, data, possible_columns, env)
        if v is not None:
            values[name] = v
    if not values:
        return pl.DataFrame()
    n = len(data) if len(data.columns) else 0
    sizes = [
        len(v) if isinstance(v, (pl.Series, np.ndarray, list)) else 1
        for v in values.values()
    ]
    if n == 0:
        n = max(sizes)
    return pl.DataFrame([to_series(v, n, name=k) for k, v in values.items()])


def _rbind(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """``vec_rbind0`` of facet values: the common type of each column, text
    when the types have none."""
    frames = [f for f in frames if len(f.columns)]
    if not frames:
        return pl.DataFrame()
    try:
        return pl.concat(frames, how="diagonal_relaxed")
    except (pl.exceptions.SchemaError, pl.exceptions.InvalidOperationError):
        return pl.concat(
            [f.with_columns(pl.all().cast(pl.Utf8)) for f in frames],
            how="diagonal_relaxed",
        )


def ulevels(s: pl.Series) -> pl.Series:
    """ggplot2's ``ulevels`` (facet-grid-.R): a factor's levels with ``NA``
    when it has one, else the sorted unique values, ``NA`` last."""
    from ..scales.ordinal import _sort_chr, chr_series

    if s.dtype == pl.Enum:
        levels = list(s.dtype.categories)
        if s.null_count():
            levels.append(None)
        return pl.Series(s.name, levels, dtype=s.dtype)
    if s.dtype in (pl.Utf8, pl.Categorical):
        u = _sort_chr(chr_series(s).unique().to_list(), na_rm=False)
        return pl.Series(s.name, u, dtype=pl.Utf8).cast(s.dtype)
    u = s.unique()
    return u.sort(nulls_last=True)


def unique_combs(df: pl.DataFrame) -> pl.DataFrame:
    """ggplot2's ``unique_combs``: every combination of each column's
    ``ulevels``, the first column slowest."""
    if len(df.columns) == 0:
        return df
    levels = [ulevels(df[c]) for c in df.columns]
    rows = list(itertools.product(*(lv.to_list() for lv in levels)))
    return pl.DataFrame(
        [
            pl.Series(c, [r[i] for r in rows], dtype=levels[i].dtype)
            for i, c in enumerate(df.columns)
        ]
    )


def df_grid(a: pl.DataFrame | None, b: pl.DataFrame | None) -> pl.DataFrame:
    """ggplot2's ``df.grid``: every row of ``a`` with every row of ``b``,
    ``a`` fastest."""
    if a is None or len(a) == 0:
        return b
    if b is None or len(b) == 0:
        return a
    ia = np.tile(np.arange(len(a)), len(b))
    ib = np.repeat(np.arange(len(b)), len(a))
    return pl.concat([a[ia.tolist()], b[ib.tolist()]], how="horizontal")


def combine_vars(data: list, env: dict, vars_: dict, drop: bool = True) -> pl.DataFrame:
    """ggplot2's ``combine_vars``: the combinations of the facet values the
    layers that have every facet take (every combination of their levels
    without ``drop``), with those of each other layer crossed with the
    values of the facets it lacks."""
    from .._util import cli_collapse

    possible = []
    for d in data:
        for c in [] if d is None else d.columns:
            if c not in possible:
                possible.append(c)
    if not vars_:
        return pl.DataFrame()
    values = [eval_facets(vars_, d, possible, env) for d in data]
    has_all = [len(v.columns) == len(vars_) for v in values]
    if not any(has_all):
        names = list(vars_)
        bullets = []
        for i, v in enumerate(values):
            miss = [n for n in names if n not in v.columns]
            what = "Plot" if i == 0 else f"Layer {i}"
            shown = (
                miss[0]
                if len(miss) == 1
                else "c(" + ", ".join(f'"{m}"' for m in miss) + ")"
            )
            bullets.append(f"✖ {what} is missing `{shown}`")
        raise ValueError(
            "At least one layer must contain all faceting variables: "
            + cli_collapse([f"`{n}`" for n in names])
            + "\n"
            + "\n".join(bullets)
        )
    base = _rbind([v.select(list(vars_)) for v, h in zip(values, has_all) if h])
    base = base.unique(maintain_order=True)
    if not drop:
        base = unique_combs(base)
    for value, h in zip(values, has_all):
        if h or len(value) == 0 or len(value.columns) == 0:
            continue
        old = base.select([c for c in base.columns if c not in value.columns])
        new = value.select([c for c in base.columns if c in value.columns]).unique(
            maintain_order=True
        )
        if drop:
            new = unique_combs(new)
        base = _rbind([base, df_grid(old, new).select(base.columns)]).unique(
            maintain_order=True
        )
    if len(base) == 0:
        raise ValueError("Faceting variables must have at least one value.")
    return base


def plyr_id(df: pl.DataFrame) -> np.ndarray:
    """compat-plyr's ``id(df, drop = TRUE)``: each row's rank among the
    distinct rows, ordered by the columns' values (each by its ``id_var``),
    the first column slowest."""
    from ..build import _id_var

    if len(df.columns) == 0:
        return np.arange(1, len(df) + 1)
    keys = np.stack([_id_var(df[c]) for c in df.columns], axis=1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    return inv.reshape(-1) + 1


def check_facet_vars(*names) -> None:
    """ggplot2's ``check_facet_vars``: no facet may take a layout column's
    name."""
    from .._util import cli_collapse

    reserved = ["PANEL", "ROW", "COL", "SCALE_X", "SCALE_Y"]
    problems = [n for n in reserved if n in names]
    if problems:
        many = len(problems) > 1
        quoted = cli_collapse([f'"{p}"' for p in problems])
        raise ValueError(
            f"{quoted} {'are' if many else 'is'} not {'' if many else 'an '}allowed "
            f"name{'s' if many else ''} for faceting variables.\n"
            "ℹ Change the name of your data columns to not be "
            + cli_collapse([f'"{r}"' for r in reserved], last="or")
            + "."
        )


def layout_null() -> pl.DataFrame:
    """facet-.R's ``layout_null``: one panel."""
    return pl.DataFrame(
        {"PANEL": [1], "ROW": [1], "COL": [1], "SCALE_X": [1], "SCALE_Y": [1]},
        schema={k: pl.Int64 for k in ("PANEL", "ROW", "COL", "SCALE_X", "SCALE_Y")},
    )


def check_layout(layout: pl.DataFrame) -> None:
    """layout.R's ``check_layout``."""
    if all(c in layout.columns for c in ("PANEL", "SCALE_X", "SCALE_Y")):
        return
    raise ValueError(
        "Facet layout has a bad format. It must contain columns `PANEL`, "
        "`SCALE_X`, and `SCALE_Y`."
    )


def _match_key(s: pl.Series) -> list:
    """A facet value as ``as_unordered_factor`` labels it, ``NA`` as
    ``None``: what ``map_facet_data`` matches a row to its panel by."""
    from ..._rformat import r_as_character_double

    if s.dtype.is_float():
        return [None if v is None else r_as_character_double(v) for v in s.to_list()]
    if s.dtype == pl.Boolean:
        return [None if v is None else ("TRUE" if v else "FALSE") for v in s.to_list()]
    return [None if v == NA_LEVEL else v for v in s.cast(pl.Utf8).to_list()]


def reshape_margins(vars_: list[list[str]], margins) -> list[list[str]]:
    """reshape-add-margins.R's ``reshape_margins``: the sets of variables
    set to ``(all)`` for each margin, the empty set (the data itself)
    first; a margin of a dimension's variable includes those after it."""
    if margins is None or margins is False:
        return []
    all_vars = [v for side in vars_ for v in side]
    if margins is True:
        margins = all_vars
    elif isinstance(margins, str):
        margins = [margins]
    dims = []
    for side in vars_:
        chosen = [v for v in side if v in margins]
        dims.append([side[side.index(m) :] for m in chosen])
    choices = [range(len(d) + 1) for d in dims]
    out = []
    # expand.grid: the first dimension fastest
    for idx in itertools.product(*reversed(choices)):
        idx = idx[::-1]
        sel: list[str] = []
        for d, i in zip(dims, idx):
            if i > 0:
                sel.extend(d[i - 1])
        out.append(sel)
    return out


def reshape_add_margins(
    df: pl.DataFrame, vars_: list[list[str]], margins
) -> pl.DataFrame:
    """reshape-add-margins.R's ``reshape_add_margins``: the data once for
    each set of ``reshape_margins``, those variables set to ``"(all)"``;
    each margin variable a factor with ``(all)`` its last level."""
    margin_vars = reshape_margins(vars_, margins)
    if not margin_vars:
        return df
    mvars = []
    for s in margin_vars:
        for v in s:
            if v not in mvars:
                mvars.append(v)
    cols = {}
    for v in mvars:
        levels = [lv for lv in _factor_levels(df[v]) if lv is not None]
        if df[v].null_count():
            levels.append(None)
        cols[v] = (levels, _match_key(df[v]))
    enum_levels = {
        v: [(NA_LEVEL if lv is None else lv) for lv in cols[v][0]] + ["(all)"]
        for v in mvars
    }
    frames = []
    for sel in margin_vars:
        part = df
        for v in mvars:
            labels = (
                ["(all)"] * len(df)
                if v in sel
                else [(NA_LEVEL if x is None else x) for x in cols[v][1]]
            )
            dtype = pl.Enum(_dedupe(enum_levels[v]))
            part = part.with_columns(pl.Series(v, labels, dtype=dtype))
        frames.append(part)
    return pl.concat(frames, how="vertical")


def _dedupe(values: list) -> list:
    seen: list = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen


def _factor_levels(s: pl.Series) -> list:
    """``levels(factor(x))``: a factor's levels, else the sorted unique
    labels."""
    from ..scales.ordinal import _sort_chr

    if s.dtype == pl.Enum:
        return list(s.dtype.categories)
    if s.dtype.is_numeric():
        u = s.drop_nulls().unique().sort()
        return _match_key(u)
    return _sort_chr(_dedupe([v for v in _match_key(s) if v is not None]), na_rm=True)


def map_facet_data(
    data: pl.DataFrame, layout: pl.DataFrame, vars_, params: dict | None = None
) -> pl.DataFrame:
    """ggplot2's ``map_facet_data`` (facet-.R): each row's ``PANEL``, the
    layout's panel with its facet values. A grid with ``margins`` repeats
    the rows into the margin panels first; a layer missing some of the
    facets is repeated once per combination of them in the layout (in
    layout order, the whole data each time), so that it appears in every
    panel those combinations make. Values match as factor labels, a
    missing value the panel of missing values."""
    params = params or {}
    if isinstance(vars_, (list, tuple)):
        from ...formula import Name

        vars_ = {v: Name(v) for v in vars_}
    if data is None or len(data) == 0 or len(data.columns) == 0:
        base = pl.DataFrame() if data is None else data
        return base.with_columns(PANEL=pl.Series([], dtype=pl.Int64))
    if not vars_:
        return data.with_columns(PANEL=pl.lit(layout["PANEL"][0], dtype=pl.Int64))
    possible = params.get(".possible_columns", list(data.columns))
    env = params.get("plot_env") or {}
    facet_vals = eval_facets(vars_, data, possible, env)

    rows, cols = params.get("rows"), params.get("cols")
    margins = params.get("margins", False)
    grid_layout = rows is not None and cols is not None
    if (
        margins is not False
        and margins is not None
        and len(facet_vals) == len(data)
        and grid_layout
    ):
        indexed = facet_vals.with_columns(
            pl.Series(".index", np.arange(len(facet_vals)), dtype=pl.Int64)
        )
        indexed = reshape_add_margins(
            indexed,
            [
                [v for v in rows if v in facet_vals.columns],
                [v for v in cols if v in facet_vals.columns],
            ],
            margins,
        )
        data = data[indexed[".index"].to_list()]
        facet_vals = indexed.drop(".index")

    missing = [v for v in vars_ if v not in facet_vals.columns]
    if missing:
        to_add = layout.select(missing).unique(maintain_order=True)
        n, k = len(data), len(to_add)
        data_rep = np.tile(np.arange(n), k).tolist()
        facet_rep = np.repeat(np.arange(k), n).tolist()
        data = data[data_rep]
        added = to_add[facet_rep]
        facet_vals = (
            pl.concat([facet_vals[data_rep], added], how="horizontal")
            if len(facet_vals.columns)
            else added
        )

    if len(facet_vals) < 1:
        return data.with_columns(PANEL=pl.lit(NO_PANEL, dtype=pl.Int64))

    names = list(vars_)
    keys = list(zip(*(_match_key(facet_vals[v]) for v in names)))
    lay = list(zip(*(_match_key(layout[v]) for v in names)))
    first: dict = {}
    for key, panel in zip(lay, layout["PANEL"].to_list()):
        first.setdefault(key, panel)
    panels = [first.get(k) for k in keys]
    return data.with_columns(PANEL=pl.Series("PANEL", panels, dtype=pl.Int64))


@dataclass
class Facet:
    scales: str = "fixed"  # "fixed" | "free" | "free_x" | "free_y"
    # whether the position scales are reset after the stats, to the range of
    # what is drawn (facet-.R's `shrink`, FALSE for a bare Facet)
    shrink: bool = False

    def setup_params(self, data: list) -> dict:
        """``Facet$setup_params``: the columns any layer has."""
        cols: list = []
        for d in data:
            for c in [] if d is None else d.columns:
                if c not in cols:
                    cols.append(c)
        return {".possible_columns": cols}

    def compute_layout(self, data: list, params: dict) -> pl.DataFrame:
        return layout_null()

    def map_data(
        self, data: pl.DataFrame, layout: pl.DataFrame, params: dict
    ) -> pl.DataFrame:
        """``FacetNull$map_data``: every row on panel 1."""
        if data is None:
            return pl.DataFrame({"PANEL": pl.Series([], dtype=pl.Int64)})
        if len(data) == 0 or len(data.columns) == 0:
            return data.with_columns(PANEL=pl.Series([], dtype=pl.Int64))
        return data.with_columns(PANEL=pl.lit(1, dtype=pl.Int64))

    def facet_vars(self) -> list[str]:
        return []

    def share_axes(self) -> tuple:
        """Return ``(sharex, sharey)`` for ``plt.subplots``.

        Default follows facet_wrap: ``free_x`` → no x sharing,
        ``free_y`` → no y sharing. Subclasses (e.g. :class:`FacetGrid`)
        may override with ``'col'`` / ``'row'`` for axis-sharing within
        a column or row.
        """
        sharex = self.scales in ("fixed", "free_y")
        sharey = self.scales in ("fixed", "free_x")
        return (sharex, sharey)

    def panel_labels(self, panel_row: dict, layout: pl.DataFrame) -> dict:
        """The strips of one panel: ``{position: [line, ...]}``, a strip
        per line, outermost first."""
        return {}


def layout_dims(layout: pl.DataFrame | None) -> tuple[int, int]:
    """The panel table's rows and columns (``Facet$init_gtable``'s
    ``max(ROW)``, ``max(COL)``)."""
    if layout is None or len(layout) == 0:
        return (1, 1)
    return (int(layout["ROW"].max()), int(layout["COL"].max()))

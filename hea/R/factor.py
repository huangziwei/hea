"""R's ``factor`` / ``ordered`` / ``interaction`` family.

Covers the categorical primitives: ``factor`` (and ``forcats::fct``),
``ordered``, ``levels`` / ``nlevels``, ``is.factor``, and ``interaction``.
All eager forms route through :class:`pl.Enum`; the deferred ``factor("col")``
form is resolved by ``hea.DataFrame.mutate`` / ``select`` via the private
:class:`_LazyFactor` placeholder.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .._polars_compat import cat_pool
from ..formula import set_ordered_cols


def _label_key_to_str(k):
    if isinstance(k, bool):
        return "true" if k else "false"
    return str(k)


def _factor_levels(x: pl.Series, used: bool = True) -> list[str]:
    """A factor's levels in level order: an Enum's categories (with
    ``used``, only those the values take); a Categorical's used
    categories in code order, its pool being process-global."""
    if x.dtype == pl.Enum and not used:
        return x.dtype.categories.to_list()
    full = cat_pool(x).to_list()
    codes = np.unique(x.drop_nulls().to_physical().to_numpy().astype(np.int64))
    return [full[int(c)] for c in codes]


def _default_levels(x: pl.Series) -> list[str]:
    """base's ``factor``'s levels when none are given: ``unique(y[order(y)])``
    of ``y <- unique(x)``, as character, NA left out (``exclude = NA``). A
    factor's are its used levels in level order, strings are in R's
    collation, numbers and logicals increasing; doubles are compared as
    numbers and then written by ``as.character`` (``NaN`` included), so
    two that print alike share a level."""
    from ..formula import _factor_sort_key
    from .coerce import as_character

    if isinstance(x.dtype, (pl.Enum, pl.Categorical)):
        return _factor_levels(x)
    if x.dtype == pl.Null:
        return []
    if x.dtype.is_numeric() or x.dtype == pl.Boolean:
        y = x.drop_nulls().unique().sort()
        return list(dict.fromkeys(as_character(y).to_list()))
    return sorted(as_character(x).drop_nulls().unique().to_list(), key=_factor_sort_key)


def _as_level(v) -> str:
    """``as.character`` of one given level."""
    from .coerce import as_character

    return v if isinstance(v, str) else as_character(v)


class _LazyFactor:
    """Deferred ``factor()`` placeholder, resolved by ``mutate``/``select``.

    Returned by ``factor("colname")`` or ``factor(pl.col(...))`` so the
    tidyverse-style ``df.mutate(species=hea.factor("species"))`` works.
    Polars expressions can't ``.to_list()`` mid-pipeline, so auto level
    detection has to peek at the source frame — the verb that owns the
    frame calls ``_resolve(self)`` to materialize a real ``pl.Expr``.
    """

    __slots__ = ("col_ref", "labels", "levels", "ordered", "strict")

    def __init__(self, col_ref, levels, labels, ordered, strict):
        self.col_ref = col_ref  # str column name or pl.Expr
        self.levels = levels
        self.labels = labels
        self.ordered = ordered
        self.strict = strict

    def _column_name(self) -> str | None:
        if isinstance(self.col_ref, str):
            return self.col_ref
        try:
            return self.col_ref.meta.output_name()
        except Exception:  # noqa: BLE001
            return None

    def _resolve(self, df: pl.DataFrame, fallback_name: str | None = None) -> pl.Expr:
        from .coerce import as_character

        col_name = self._column_name() or fallback_name
        base = pl.col(self.col_ref) if isinstance(self.col_ref, str) else self.col_ref

        if self.labels is not None:
            old = [_label_key_to_str(k) for k in self.labels]
            new = [str(v) for v in self.labels.values()]
            out_expr = base.cast(pl.Utf8).replace_strict(
                old, new, return_dtype=pl.Enum(new)
            )
        else:
            if self.levels is None:
                if col_name is None or col_name not in df.columns:
                    raise ValueError(
                        "factor(): can't auto-detect levels — column "
                        f"{col_name!r} not in the frame. Pass levels= "
                        "explicitly, or use the eager Series form "
                        "factor(df['col'])."
                    )
                levels_list = _default_levels(df[col_name])
            else:
                levels_list = [_as_level(v) for v in self.levels]
            out_expr = as_character(base).cast(pl.Enum(levels_list), strict=self.strict)

        if self.ordered and col_name:
            from ..formula import _ORDERED_COLS_CV

            set_ordered_cols(_ORDERED_COLS_CV.get() | frozenset({col_name}))
        return out_expr


def factor(
    series,
    levels=None,
    labels: dict | None = None,
    ordered: bool = False,
    strict: bool = False,
):
    """Polars equivalent of R's ``factor()`` — cast a column to ``pl.Enum``.

    Two call forms:

    * **Eager** — ``factor(df["col"])`` takes a ``pl.Series`` and returns
      a ``pl.Series``. Use with ``df.with_columns(factor(df["col"]))``;
      the returned Series keeps its input name, so ``with_columns``
      replaces the original column.
    * **Deferred** — ``factor("col")`` or ``factor(pl.col("col"))``
      returns a placeholder that ``DataFrame.mutate`` / ``select``
      resolves against the receiver, enabling tidyverse-style
      ``df.mutate(species=hea.factor("species"))``. The placeholder
      isn't a ``pl.Expr`` and won't work inside polars-native verbs
      (``with_columns``, ``filter``, etc.); pass a Series there.

    Parameters
    ----------
    series : pl.Series | list | np.ndarray | str | pl.Expr
        Column to convert. ``pl.Series`` (and bare lists / numpy
        arrays, which get wrapped) trigger the eager path; ``str``
        (column name) or ``pl.Expr`` trigger the deferred path.
        Values are matched to the levels as R's ``as.character`` writes
        them (``1`` for the double 1, ``TRUE``); values not in
        ``levels=`` become null, R's ``NA``.
    levels : list | None, optional
        Level order, no relabel. If None, R's default: the distinct
        values in order (strings in R's collation, numbers and logicals
        increasing, a factor's used levels in their order), NA left
        out. For poly contrasts on ordered factors, pass levels
        explicitly to control the order. Mutually exclusive with
        ``labels``.
    labels : dict | None, optional
        ``{level: label}`` mapping that combines R's ``factor(x, levels=,
        labels=)`` into one argument: keys are the expected raw values
        (insertion order = level order), values are the displayed labels.
        Errors if the column contains a value not in ``labels.keys()``
        (via ``replace_strict``). Use this for coded integer columns —
        e.g. ``factor(s, labels={0: "no", 1: "yes"})`` collapses cast +
        rename into one pass. Mutually exclusive with ``levels``.
    ordered : bool, optional
        If True, also register the series's name in hea's ordered-cols
        contextvar so subsequent ``gam``/``lm``/``gmm`` calls in this
        session apply poly contrasts. Process-global; pair with
        ``hea.formula.with_ordered_cols`` if you need scoped use.
        ``ordered=False`` does NOT remove an already-registered name —
        call ``set_ordered_cols(frozenset())`` to clear.
    strict : bool, optional
        If False (default), values not in ``levels=`` become null —
        R's ``factor()`` semantics. If True, raise on unknown values
        — forcats's ``fct()`` semantics, useful for catching typos in
        coded data. Only affects the ``levels=`` / auto-detect path;
        the ``labels=`` path always errors on unknown values.
    """
    if levels is not None and labels is not None:
        raise ValueError(
            "factor(): pass either `levels=` (list, reorder only) or "
            "`labels=` (dict {level: label}, reorder + rename), not both."
        )
    if isinstance(levels, dict):
        raise TypeError(
            "factor(): `levels=` expects a list/sequence, not a dict. "
            "For {level: label} mapping, pass it as `labels=` instead."
        )

    if isinstance(series, (str, pl.Expr)):
        return _LazyFactor(
            series, levels=levels, labels=labels, ordered=ordered, strict=strict
        )

    if not isinstance(series, pl.Series):
        series = pl.Series(series)

    if labels is not None:
        old = [_label_key_to_str(k) for k in labels]
        new = [str(v) for v in labels.values()]
        out = series.cast(pl.Utf8).replace_strict(old, new, return_dtype=pl.Enum(new))
    else:
        from .coerce import as_character

        if levels is None:
            levels_list = _default_levels(series)
        else:
            levels_list = [_as_level(v) for v in levels]
        out = as_character(series).cast(pl.Enum(levels_list), strict=strict)

    if ordered and series.name:
        from ..formula import _ORDERED_COLS_CV

        set_ordered_cols(_ORDERED_COLS_CV.get() | frozenset({series.name}))

    from ..tidy import Series as _HeaSeries

    result = _HeaSeries._from_pyseries(out._s)
    if ordered:
        result._hea_ordered = True
    return result


def fct(x, levels=None, na=None):
    """forcats: ``fct(x, levels=NULL, na=NA)`` — thin alias around
    :func:`factor`.

    Differs from ``factor()`` only in spelling — forcats' ``fct``
    documents itself as "factor with stricter handling" but the polars
    Enum already errors on unknown levels (we cast through Utf8 and
    nulls land where R's NA would). ``na=`` is accepted for R-side
    surface compatibility but ignored.
    """
    return factor(x, levels=levels)


def ordered(series, levels=None, labels: dict | None = None):
    """R's ``ordered(x, ...)`` — shortcut for ``factor(x, ordered=True)``.

    Returns an Enum series with the ordered-factor flag set: the
    series's name (if any) is registered in hea's ordered-cols
    contextvar so subsequent model fitting (``gam`` / ``lm`` / ``gmm``)
    applies polynomial contrasts, and ``print(s)`` shows
    ``Levels: a < b < c`` (with ``<`` separators) to match R's display.
    Polars ``Enum`` already provides ``<`` / ``>`` / sort semantics from
    the declared level order, so comparison and ordering "just work".
    """
    return factor(series, levels=levels, labels=labels, ordered=True)


def is_factor(x):
    """R: ``is.factor()`` — True for ``pl.Enum`` / ``pl.Categorical`` columns."""
    if isinstance(x, pl.Series):
        return isinstance(x.dtype, (pl.Enum, pl.Categorical))
    return False


def levels(x):
    """R: ``levels()`` — the categories of an Enum in their declared order;
    of a Categorical, whose category pool is shared by every Categorical in
    the process, the categories its values use, in code order."""
    if isinstance(x, pl.Series):
        if isinstance(x.dtype, pl.Enum):
            return x.dtype.categories.to_list()
        if isinstance(x.dtype, pl.Categorical):
            pool = cat_pool(x).to_list()
            codes = np.unique(x.drop_nulls().to_physical().to_numpy())
            return [pool[int(c)] for c in codes]
    return None


def nlevels(x):
    """R: ``nlevels()`` — number of factor categories."""
    lv = levels(x)
    return len(lv) if lv is not None else 0


def _as_factor(x, drop: bool) -> tuple[list[str], np.ndarray]:
    """``as.factor(x)[, drop = drop]``: the levels and each value's 0-based
    code (NaN for NA). A factor keeps its levels (the used ones with
    ``drop``); anything else is ``factor(x)``."""
    from .coerce import as_character

    s = x if isinstance(x, pl.Series) else pl.Series(list(x), strict=False)
    if isinstance(s.dtype, (pl.Enum, pl.Categorical)):
        levels = _factor_levels(s, used=drop)
    else:
        levels = _default_levels(s)
    index = {lv: i for i, lv in enumerate(levels)}
    codes = np.array(
        [
            np.nan if v is None else index.get(v, np.nan)
            for v in as_character(s).to_list()
        ],
        dtype=float,
    )
    return levels, codes


def _recycled(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R's arithmetic recycling of two vectors to the longer one's length,
    with its warning when that is not a multiple of the shorter."""
    n = max(a.size, b.size)
    if a.size == n and b.size == n:
        return a, b
    if min(a.size, b.size) == 0:
        return a[:0], b[:0]
    if n % min(a.size, b.size):
        import warnings

        warnings.warn(
            "longer object length is not a multiple of shorter object length",
            RuntimeWarning,
            stacklevel=3,
        )
    return np.resize(a, n), np.resize(b, n)


def _interaction(args, drop: bool, sep: str, lex_order: bool) -> pl.Series:
    """base's ``interaction`` over materialised vectors."""
    narg = len(args)
    if narg < 1:
        raise ValueError("No factors specified")
    if narg == 1 and isinstance(args[0], pl.DataFrame):
        args = list(args[0].get_columns())
        narg = len(args)
    elif (
        narg == 1
        and isinstance(args[0], (list, tuple))
        and len(args[0]) > 0
        and all(isinstance(a, (pl.Series, list, tuple, np.ndarray)) for a in args[0])
    ):
        args = list(args[0])
        narg = len(args)
    for i in range(narg - 1, -1, -1):
        lx, ax = _as_factor(args[i], drop)
        if i == narg - 1:
            ay, ly = ax, lx
            continue
        nx, ny = len(lx), len(ly)
        if lex_order:
            ay, ax = _recycled(ay, ax)
            ay = ay + float(ny) * ax
            if drop:
                az = np.unique(ay[~np.isnan(ay)])
                ly = [f"{lx[int(z // ny)]}{sep}{ly[int(z % ny)]}" for z in az]
                ay = _match0(ay, az)
            else:
                ly = [f"{a}{sep}{b}" for a in lx for b in ly]
        else:
            ay, ax = _recycled(ay, ax)
            ay = ay * float(nx) + ax
            if drop:
                az = np.unique(ay[~np.isnan(ay)])
                ly = [f"{lx[int(z % nx)]}{sep}{ly[int(z // nx)]}" for z in az]
                ay = _match0(ay, az)
            else:
                ly = [f"{a}{sep}{b}" for b in ly for a in lx]
        while j := _any_duplicated(ly):
            first = ly.index(ly[j - 1]) + 1
            del ly[j - 1]
            j -= 1
            ay[ay == j] = first - 1
            ay[ay > j] -= 1
    values = [None if np.isnan(c) else ly[int(c)] for c in ay]
    return pl.Series(values, dtype=pl.Enum(ly))


def _match0(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """``match(x, table) - 1L`` of codes, NaN kept."""
    pos = {float(v): i for i, v in enumerate(table)}
    return np.array([np.nan if np.isnan(v) else pos[float(v)] for v in x], dtype=float)


def _any_duplicated(values: list) -> int:
    """``anyDuplicated``: the 1-based index of the first value seen before,
    0 for none."""
    seen: set = set()
    for k, v in enumerate(values):
        if v in seen:
            return k + 1
        seen.add(v)
    return 0


def interaction(*args, drop=False, sep=".", lex_order=False):
    """base's ``interaction``: the factor of every combination of the
    arguments' levels, labelled ``"<level><sep><level>..."``.

    Each argument is ``as.factor``'d (a factor keeps its levels, other
    vectors get ``factor()``'s sorted ones). Without ``lex_order`` the
    first argument's levels vary fastest (``a.x, b.x, a.y, b.y``), with
    it the last's (``a.x, a.y, b.x, b.y``). ``drop=True`` keeps only the
    combinations that occur, in that same order. Labels that come out
    alike are merged into one level, and a value missing in any argument
    is missing. A single list of vectors (or a data frame) stands for its
    elements; shorter vectors are recycled as R's arithmetic does.

    Strings and ``pl.Expr`` arguments are columns, so
    ``df.ggplot(group=interaction("day", "month"))`` works: the result
    is then a ``pl.Expr`` giving the same values as a ``pl.Categorical``.
    polars fixes an expression's dtype before it sees the data, and an
    Enum's dtype is its levels, so only the eager form carries them.

    Returns
    -------
    ``pl.Series`` with ``pl.Enum`` dtype holding the levels, or a
    ``pl.Expr`` of a ``pl.Categorical`` when any argument is a string or
    expression.
    """
    if any(isinstance(a, (str, pl.Expr)) for a in args):
        exprs = []
        for a in args:
            if isinstance(a, str):
                exprs.append(pl.col(a))
            elif isinstance(a, pl.Expr):
                exprs.append(a)
            else:
                exprs.append(
                    pl.lit(a if isinstance(a, pl.Series) else pl.Series(list(a)))
                )
        return pl.map_batches(
            exprs,
            lambda cols: _interaction(list(cols), drop, sep, lex_order).cast(
                pl.Categorical
            ),
            return_dtype=pl.Categorical,
        )
    return _interaction(list(args), drop, sep, lex_order)

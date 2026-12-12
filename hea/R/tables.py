"""R's contingency-table family: ``table`` (1- and 2-way frequency),
``xtabs`` (formula form), ``prop_table`` (counts → proportions),
``addmargins`` (append Sum rows / columns).

Returns polars DataFrames rather than R's "table" S3 object — the first
column carries the row labels, with one count column per ``y`` level.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def table(x, y=None, *, dnn=None):
    """R: ``table()`` — 1- or 2-way frequency table.

    Each argument is a factor as ``table`` makes it: a factor keeps its
    levels, unused ones included; anything else is ``factor(a, exclude =
    c(NA, NaN))``, its distinct values in R's order (numbers increasing,
    strings in R's collation, ``FALSE`` before ``TRUE``). Every level is
    counted, zeros included; NA and NaN are not (R's ``useNA = "no"``).

    1-way: a 2-column DataFrame ``(value, n)`` in level order. 2-way: a
    wide DataFrame whose first column is the row level (named ``""`` by
    default; pass ``dnn=("row", "col")`` for R-style dimension names) and
    whose remaining columns are the levels of ``y``.
    """
    from .htest import _as_series, _r_factor

    cx, lx = _r_factor(_as_series(x), keep_unused=True)
    lx = [_level_text(v) for v in lx]
    if y is None:
        n = np.bincount(cx[cx >= 0], minlength=len(lx))
        name = "value" if dnn is None else str(dnn[0])
        return pl.DataFrame(
            {name: pl.Series(lx, dtype=pl.Utf8), "n": pl.Series(n, dtype=pl.UInt32)}
        )
    cy, ly = _r_factor(_as_series(y), keep_unused=True)
    if len(cy) != len(cx):
        raise ValueError("all arguments must have the same length")
    ly = [_level_text(v) for v in ly]
    ok = (cx >= 0) & (cy >= 0)
    counts = np.zeros((len(lx), len(ly)), dtype=np.int64)
    np.add.at(counts, (cx[ok], cy[ok]), 1)
    label = "" if dnn is None else str(dnn[0])
    cols = {label: pl.Series(lx, dtype=pl.Utf8)}
    for j, lv in enumerate(ly):
        cols[lv] = pl.Series(counts[:, j], dtype=pl.UInt32)
    return pl.DataFrame(cols)


def _level_text(v) -> str:
    """A level as ``as.character`` writes it."""
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    return str(v)


def xtabs(formula: str, data: pl.DataFrame):
    """R: ``xtabs()`` — formula-based contingency table.

    Count form (``~ a`` / ``~ a + b``) returns level counts. Weighted
    form (``w ~ a`` / ``w ~ a + b``) sums ``w`` per cell — the same
    layout, just aggregating a numeric column instead of counting rows.
    """
    if "~" not in formula:
        raise ValueError("xtabs(): formula must contain '~'")
    lhs, rhs = formula.split("~", 1)
    lhs = lhs.strip()
    cols = [p.strip() for p in rhs.split("+")]
    if lhs == "":
        if len(cols) == 1:
            return table(data[cols[0]])
        if len(cols) == 2:
            return table(data[cols[0]], data[cols[1]], dnn=(cols[0], cols[1]))
        raise NotImplementedError("xtabs(): 3+ way tables not supported")
    if len(cols) > 2:
        raise NotImplementedError("xtabs(): 3+ way weighted tables not supported")
    return _xtabs_weighted(data[lhs], [data[c] for c in cols], cols)


def _xtabs_weighted(w: pl.Series, by: list, names: list[str]) -> pl.DataFrame:
    """xtabs.R's ``tapply(y, by, sum, default = 0L)``: each cell of the
    factors ``by`` (as :func:`table` makes them) sums its weights in the
    order they come, an empty cell is 0, an NA weight makes its cell NA,
    and a row whose factor is NA is in no cell. An integer weight sums as
    an integer."""
    from .._rsum import r_sum
    from .htest import _as_series, _r_factor

    parts = [_r_factor(_as_series(b), keep_unused=True) for b in by]
    levels = [[_level_text(v) for v in lv] for _, lv in parts]
    shape = tuple(len(lv) for lv in levels)
    if w.dtype.is_integer() and w.null_count() == 0:
        wv = w.to_numpy().astype(np.int64)
    else:
        wv = w.cast(pl.Float64).to_numpy()
    ok = np.logical_and.reduce([codes >= 0 for codes, _ in parts])
    cell = np.ravel_multi_index(tuple(codes[ok] for codes, _ in parts), shape)
    vals = wv[ok]
    sums = np.zeros(int(np.prod(shape)), dtype=wv.dtype)
    order = np.argsort(cell, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(cell[order])) + 1):
        if idx.size:
            v = vals[idx]
            sums[cell[idx[0]]] = v.sum() if v.dtype.kind == "i" else r_sum(v)
    sums = sums.reshape(shape)
    if len(by) == 1:
        return pl.DataFrame({names[0]: pl.Series(levels[0], dtype=pl.Utf8), "n": sums})
    out = {names[0]: pl.Series(levels[0], dtype=pl.Utf8)}
    for j, lv in enumerate(levels[1]):
        out[lv] = sums[:, j]
    return pl.DataFrame(out)


def prop_table(tbl, margin=None):
    """R: ``prop.table()`` — convert counts to proportions.

    ``margin=None`` divides by the grand total (default).
    ``margin=1`` divides each row by its sum (row-conditional).
    ``margin=2`` divides each column by its sum (column-conditional).

    Accepts the polars DataFrame produced by :func:`table` /
    :func:`xtabs`, or a plain numpy 2-D array.
    """
    if isinstance(tbl, pl.DataFrame):
        if tbl.columns == ["value", "n"]:
            n = tbl["n"].cast(pl.Float64).to_numpy()
            return tbl.with_columns(pl.Series("n", n / n.sum()))
        label_col = tbl.columns[0]
        count_cols = tbl.columns[1:]
        mat = tbl.select(count_cols).to_numpy().astype(float)
        mat = _apply_margin_proportion(mat, margin)
        return pl.DataFrame(
            {
                label_col: tbl[label_col],
                **{c: mat[:, i] for i, c in enumerate(count_cols)},
            }
        )
    arr = np.asarray(tbl, dtype=float)
    return _apply_margin_proportion(arr, margin)


def _apply_margin_proportion(mat: np.ndarray, margin) -> np.ndarray:
    if margin is None:
        total = mat.sum()
        if total == 0:
            return mat.copy()
        return mat / total
    if margin == 1:
        rs = mat.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(rs > 0, mat / rs, 0.0)
    if margin == 2:
        cs = mat.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(cs > 0, mat / cs, 0.0)
    raise ValueError("prop_table(): margin must be None, 1, or 2")


def addmargins(tbl, margin=None):
    """R: ``addmargins()`` — append ``Sum`` rows / columns to a table.

    ``margin=None``: add both a column-of-row-sums and a row-of-column-sums
    (plus the grand total at the corner). ``margin=1``: only the column-sum
    row. ``margin=2``: only the row-sum column.
    """
    if not isinstance(tbl, pl.DataFrame):
        raise NotImplementedError(
            "addmargins(): only polars DataFrame inputs supported"
        )
    if tbl.columns == ["value", "n"]:
        n_total = float(tbl["n"].sum())
        n_cast = tbl["n"].cast(pl.Float64)
        return pl.concat(
            [
                tbl.with_columns(n_cast),
                pl.DataFrame({"value": ["Sum"], "n": [n_total]}),
            ]
        )
    label_col = tbl.columns[0]
    count_cols = tbl.columns[1:]
    mat = tbl.select(count_cols).to_numpy().astype(float)
    margins = (1, 2) if margin is None else (margin,)
    new_tbl = tbl.with_columns(*(pl.col(c).cast(pl.Float64) for c in count_cols))
    if 2 in margins:
        new_tbl = new_tbl.with_columns(pl.Series("Sum", mat.sum(axis=1)))
    if 1 in margins:
        sum_row: dict = {label_col: "Sum"}
        col_sums = mat.sum(axis=0)
        for i, c in enumerate(count_cols):
            sum_row[c] = float(col_sums[i])
        if 2 in margins:
            sum_row["Sum"] = float(mat.sum())
        new_tbl = pl.concat([new_tbl, pl.DataFrame([sum_row])])
    return new_tbl

"""``summary(df)``: base R's ``summary.data.frame``.

Each column is summarised as ``summary.data.frame`` summarises it, by
``summary(column, maxsum, digits = 12)``, and formatted at ``digits``:

* a number by ``summary.default``: ``quantile`` type 7 and ``mean``, each
  ``signif`` to 12 digits, then ``format.summaryDefault``'s ``zapsmall``
  to ``digits + 4`` digits and ``format`` at ``digits``;
* a logical by its ``table``; a string by its length, distinct values,
  blank values and shortest and longest ``nchar``;
* a factor by ``summary.factor``, the levels beyond ``maxsum`` pooled into
  ``(Other)``;
* a Date or Datetime by ``summary.Date`` / ``summary.POSIXct`` and
  ``format.Date`` / ``format.POSIXct``.

Missing values (and NaN, which R's ``is.na`` counts too) are counted in a
final ``NAs`` row. :class:`Summary` holds a :class:`_SummaryBlock` per
column; its ``repr`` is ``print.table`` of the character matrix
``summary.data.frame`` builds. :func:`summary_default` is ``summary`` of
one number vector, printed by ``print.summaryDefault``.
"""

from __future__ import annotations

import datetime as _dt
import math
import re
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .._polars_compat import cat_pool
from .._rformat import (
    r_as_character_double,
    r_format_chr,
    r_format_num,
    r_print_named_vector,
    r_zapsmall,
)
from .._rquantile import r_quantile
from .._rsum import r_mean, r_mean_int


@dataclass(slots=True)
class _SummaryBlock:
    """One column of ``summary.data.frame``: its name and the ``(label,
    value)`` pairs of its formatted summary, the values as ``format``
    gives them (padded to a common width)."""

    name: str
    entries: list[tuple[str, str]] = field(default_factory=list)


class Summary:
    """``summary.data.frame``'s result: one :class:`_SummaryBlock` per
    column. ``repr`` prints it as ``print.table`` does, the columns wrapped
    at ``width`` (R's ``getOption("width")``, 80 by default)."""

    __slots__ = ("blocks", "width")

    def __init__(self, blocks: list[_SummaryBlock], width: int | None = None):
        self.blocks = blocks
        self.width = width

    def __repr__(self) -> str:
        return _render_summary(self.blocks, 80 if self.width is None else self.width)


class SummaryDefault:
    """``summary.default`` of a number vector: the named statistics as
    ``format.summaryDefault`` gives them. ``repr`` is
    ``print.summaryDefault``: a named vector, names and values
    right-justified to one width, wrapped at ``width`` (80 when ``None``)."""

    __slots__ = ("entries", "width")

    def __init__(self, entries: list[tuple[str, str]], width: int | None = None):
        self.entries = entries
        self.width = width

    def __repr__(self) -> str:
        return r_print_named_vector(
            [v for _, v in self.entries],
            [k for k, _ in self.entries],
            width=80 if self.width is None else self.width,
        ).rstrip("\n")


def summary_default(x, *, digits: int = 4, width: int | None = None) -> SummaryDefault:
    """``summary(x)`` of a number vector (``summary.default`` and
    ``print.summaryDefault``): ``quantile`` type 7 and ``mean`` of the
    values not NA, unrounded, formatted together at ``digits`` after
    ``zapsmall`` to ``digits + 4``, and the NA count."""
    if isinstance(x, pl.Series):
        integer = x.dtype.is_integer()
        arr = x.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    else:
        a = np.asarray(x)
        integer = a.dtype.kind in "iu"
        arr = a.astype(float).ravel()
    vals, n_na = _summary_numbers(arr, integer=integer, digits=None)
    return SummaryDefault(_format_summary_numbers(vals, n_na, digits), width)


def _summary_matrix(blocks: list[_SummaryBlock]) -> tuple[list[str], list[list[str]]]:
    """``summary.data.frame``'s character matrix: each cell ``label:value``
    plus two spaces, the labels padded to the column's widest display width
    (``format``, which pads by ``Rstrlen`` and does not escape), short columns
    padded with NA (printed blank); each column name moved right to centre
    on the label part, by display width (``ncw``)."""
    from .._rlocale import rstrwid, wcswidth

    nr = max((len(b.entries) for b in blocks), default=0)
    cols, lw = [], []
    for b in blocks:
        labels = [lbl for lbl, _ in b.entries]
        w = max(map(rstrwid, labels)) if labels else 0
        lbs = [lbl + " " * max(w - rstrwid(lbl), 0) for lbl in labels]
        cells = [f"{lbl}:{val}  " for lbl, (_, val) in zip(lbs, b.entries, strict=True)]
        cols.append(cells + [""] * (nr - len(cells)))
        lw.append(wcswidth(lbs[0]) if lbs else 2)
    blanks = " " * (max(lw, default=0) + 1)
    names = [
        blanks[: max(0, math.floor(w - wcswidth(b.name) / 2))] + b.name
        for b, w in zip(blocks, lw, strict=True)
    ]
    return names, cols


def _render_summary(blocks: list[_SummaryBlock], width: int) -> str:
    """``print.table`` of the summary matrix: ``print.default``'s
    ``printMatrix`` of strings, left-justified, each column ``gap = 1``
    space from the last and as wide as its widest cell or name, the
    columns split into blocks that fit ``width``."""
    from .._rformat import _encode_string, _label_text, _label_width, _string_width

    names, cols = _summary_matrix(blocks)
    nv = len(cols)
    nr = len(cols[0]) if cols else 0
    if nv == 0 or nr == 0:
        return f"< table of extent {nr} x {nv} >"
    w = [
        max(_label_width(n), *(_string_width(t, False) for t in c))
        for n, c in zip(names, cols, strict=True)
    ]
    gap = 1
    out: list[str] = []
    jmin = 0
    while jmin < nv:
        tot = 0
        jmax = jmin
        while True:
            tot += w[jmax] + gap
            jmax += 1
            if not (jmax < nv and tot + w[jmax] + gap < width):
                break
        span = range(jmin, jmax)
        out.append(
            "".join(
                " " * gap
                + _label_text(names[j])
                + " " * (w[j] - _label_width(names[j]))
                for j in span
            )
        )
        out.extend(
            "".join(
                " " * gap + _encode_string(cols[j][i], w[j], False, False) for j in span
            )
            for i in range(nr)
        )
        jmin = jmax
    return "\n".join(out)


def _summary_block(
    name: str,
    s: pl.Series,
    *,
    maxsum: int,
    digits: int,
) -> _SummaryBlock:
    """The block of one column, by its R class."""
    dtype = s.dtype
    if dtype == pl.Boolean or dtype == pl.Null:
        entries = _logical_entries(s)
    elif dtype.is_numeric():
        x = s.cast(pl.Float64).fill_null(float("nan")).to_numpy()
        vals, n_na = _summary_numbers(x, integer=dtype.is_integer(), digits=12)
        entries = _format_summary_numbers(vals, n_na, digits)
    elif isinstance(dtype, (pl.Enum, pl.Categorical)):
        entries = _factor_entries(s, maxsum=maxsum)
    elif dtype == pl.String:
        entries = _string_entries(s)
    elif dtype == pl.Date:
        entries = _date_entries(s)
    elif isinstance(dtype, pl.Datetime):
        entries = _datetime_entries(s)
    elif dtype == pl.Time:
        entries = _time_entries(s)
    else:
        entries = list(
            zip(
                ("Length", "Class", "Mode"),
                r_format_chr([str(s.len()), str(dtype), str(dtype)]),
                strict=True,
            )
        )
    return _SummaryBlock(name, entries)


_NUMERIC_LABELS = ("Min.", "1st Qu.", "Median", "Mean", "3rd Qu.", "Max.")


def _summary_numbers(
    x: np.ndarray, *, integer: bool, digits: int
) -> tuple[np.ndarray, int]:
    """``summary.default`` of a number vector: the NA (and NaN) count, and
    of the rest ``quantile`` type 7 at 0, 1/4, 1/2, 3/4, 1 with ``mean``
    after the median, each ``signif(, digits)``. An integer vector's mean
    is R's one-pass ``integer_mean``."""
    from ..R.nmath import fprec

    nas = np.isnan(x)
    obj = x[~nas]
    qq = r_quantile(obj, (0.0, 0.25, 0.5, 0.75, 1.0), type=7)
    mean = r_mean_int(obj) if integer else r_mean(obj)
    vals = np.array([qq[0], qq[1], qq[2], mean, qq[3], qq[4]], dtype=float)
    if digits is not None:
        vals = np.array([fprec(float(v), digits) for v in vals])
    return vals, int(nas.sum())


def _format_summary_numbers(
    vals: np.ndarray, n_na: int, digits: int, zdigits: int = 4
) -> list[tuple[str, str]]:
    """``format.summaryDefault`` of a number summary: the finite values
    ``zapsmall``'d to ``digits + zdigits`` digits, all six formatted
    together at ``digits``, and the NA count, if any, ``as.character``'d."""
    x = np.array(vals, dtype=float)
    finite = np.isfinite(x)
    x[finite] = r_zapsmall(x[finite], digits + zdigits)
    entries = list(zip(_NUMERIC_LABELS, r_format_num(x, digits=digits), strict=True))
    if n_na:
        entries.append(("NAs", r_as_character_double(float(n_na))))
    return entries


def _format_int(vals: list[int | None]) -> list[str]:
    """``format`` of an integer vector: right-justified to the widest, NA
    as ``NA``."""
    strs = ["NA" if v is None else str(int(v)) for v in vals]
    w = max(map(len, strs), default=0)
    return [t.rjust(w) for t in strs]


def _logical_entries(s: pl.Series) -> list[tuple[str, str]]:
    """``summary.default`` of a logical: ``Mode`` ``logical`` and the
    ``table`` of the values present, NA as ``NAs``, all formatted as one
    character vector (left-justified)."""
    vals = s.to_list()
    counts = [
        (lbl, n)
        for lbl, n in (
            ("FALSE", sum(v is False for v in vals)),
            ("TRUE", sum(v is True for v in vals)),
            ("NAs", sum(v is None for v in vals)),
        )
        if n
    ]
    labels = ["Mode", *(lbl for lbl, _ in counts)]
    values = r_format_chr(["logical", *(str(n) for _, n in counts)])
    return list(zip(labels, values, strict=True))


_BLANK = re.compile(r"[ \t\r\n]*")


def _string_entries(s: pl.Series) -> list[tuple[str, str]]:
    """``summary.default`` of a character vector: ``Length``, the distinct
    and the blank (whitespace-only) values and the shortest and longest
    ``nchar`` of those not NA, and the NA count when there are any."""
    vals = s.to_list()
    obj = [v for v in vals if v is not None]
    ncs = [len(v) for v in obj]
    items = [
        ("Length", len(vals)),
        ("N.unique", len(set(obj))),
        ("N.blank", sum(_BLANK.fullmatch(v) is not None for v in obj)),
        ("Min.nchar", min(ncs) if ncs else None),
        ("Max.nchar", max(ncs) if ncs else None),
    ]
    if len(vals) > len(obj):
        items.append(("NAs", len(vals) - len(obj)))
    return list(
        zip((k for k, _ in items), _format_int([v for _, v in items]), strict=True)
    )


def _factor_entries(s: pl.Series, *, maxsum: int) -> list[tuple[str, str]]:
    """``summary.factor``: the count of each level; with more levels than
    ``maxsum`` (one fewer when there are NAs), the ``maxsum - 1`` largest
    in decreasing order (ties in level order) and the rest summed as
    ``(Other)``; then the NA count. The levels are an Enum's categories,
    or the categories a Categorical's values use, in code order."""
    phys = s.drop_nulls().to_physical().to_numpy().astype(np.int64)
    if isinstance(s.dtype, pl.Enum):
        lv = s.dtype.categories.to_list()
    else:
        pool = cat_pool(s).to_list()
        used, phys = np.unique(phys, return_inverse=True)
        lv = [pool[int(c)] for c in used]
    counts = np.bincount(phys, minlength=len(lv)).tolist()
    n_na = s.null_count()
    if n_na:
        maxsum -= 1
    tt = list(zip(lv, counts, strict=True))
    if len(lv) > maxsum:
        o = sorted(range(len(tt)), key=lambda i: -tt[i][1])
        k = max(maxsum - 1, 0)
        tt = [tt[i] for i in o[:k]] + [("(Other)", sum(tt[i][1] for i in o[k:]))]
    if n_na:
        tt.append(("NAs", n_na))
    return list(
        zip((str(k) for k, _ in tt), _format_int([n for _, n in tt]), strict=True)
    )


def _date_text(days: float) -> str:
    """``format.Date`` of a day count: the date of its floor, ``NA`` for
    NA."""
    if not math.isfinite(days):
        return "NA"
    return str(np.datetime64(math.floor(days), "D"))


def _date_entries(s: pl.Series) -> list[tuple[str, str]]:
    """``summary.Date``: ``summary.default`` of the day counts at 12
    digits, each formatted as a date, and the NA count."""
    days = s.to_physical().cast(pl.Float64).fill_null(float("nan")).to_numpy()
    vals, n_na = _summary_numbers(days, integer=False, digits=12)
    entries = list(zip(_NUMERIC_LABELS, (_date_text(v) for v in vals), strict=True))
    if n_na:
        entries.append(("NAs", str(n_na)))
    return entries


_UNIT_PER_SECOND = {"ns": 1e9, "us": 1e6, "ms": 1e3}


def _datetime_entries(s: pl.Series) -> list[tuple[str, str]]:
    """``summary.POSIXct``: ``summary.default`` of the seconds at 15
    digits, formatted by ``format.POSIXct`` in the column's time zone (a
    naive column as UTC): ``%Y-%m-%d`` when every value is at midnight,
    else ``%Y-%m-%d %H:%M:%S``, the seconds truncated; and the NA count."""
    from zoneinfo import ZoneInfo

    dtype = s.dtype
    secs = (
        s.to_physical().cast(pl.Float64).fill_null(float("nan")).to_numpy()
        / _UNIT_PER_SECOND[dtype.time_unit]
    )
    vals, n_na = _summary_numbers(secs, integer=False, digits=15)
    tz = ZoneInfo(dtype.time_zone) if dtype.time_zone else _dt.UTC
    parts = []
    for v in vals.tolist():
        if not math.isfinite(v):
            parts.append(None)
            continue
        whole = math.floor(v)
        t = _dt.datetime.fromtimestamp(whole, tz)
        parts.append((t, t.second + (v - whole)))
    times = [x for p in parts if p is not None for x in (p[1], p[0].minute, p[0].hour)]
    fmt = "%Y-%m-%d" if all(x == 0 for x in times) else "%Y-%m-%d %H:%M:%S"
    text = ["NA" if p is None else p[0].strftime(fmt) for p in parts]
    entries = list(zip(_NUMERIC_LABELS, text, strict=True))
    if n_na:
        entries.append(("NAs", str(n_na)))
    return entries


def _time_entries(s: pl.Series) -> list[tuple[str, str]]:
    """A time of day (no base R class; summarised as hms's ``difftime``
    is): ``summary.default`` of the seconds since midnight at 12 digits,
    each as ``HH:MM:SS`` with any fraction of a second, and the NA
    count."""
    secs = s.to_physical().cast(pl.Float64).fill_null(float("nan")).to_numpy() / 1e9
    vals, n_na = _summary_numbers(secs, integer=False, digits=12)

    def text(v: float) -> str:
        if not math.isfinite(v):
            return "NA"
        whole = math.floor(v)
        h, rem = divmod(whole, 3600)
        m, sec = divmod(rem, 60)
        frac = f"{v - whole:.6f}".rstrip("0").rstrip(".")[1:] if v != whole else ""
        return f"{h:02d}:{m:02d}:{sec:02d}{frac}"

    entries = list(zip(_NUMERIC_LABELS, (text(v) for v in vals), strict=True))
    if n_na:
        entries.append(("NAs", str(n_na)))
    return entries

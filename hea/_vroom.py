"""vroom's double parser, ``bsd_strtod`` (vroom_dbl.cc), which readr's
``read_csv`` reads every double column with.

It is not correctly rounded: it keeps at most 18 mantissa digits, leading
zeros included, and drops the rest; it forms their value as
``fma(frac1, 1e9, frac2)`` (two 9-digit integers, fused as R's arm64 build
compiles it); it clamps the decimal exponent to 307 in magnitude and applies
it as one product or quotient of a product of the powers ``10^(2^i)``. So
``"1.5e400"`` reads as ``1.5e308`` and ``"5e-324"`` as ``5e-307``. The
exponent arithmetic wraps at 32 bits, as the compiled ``int`` does, and its
magnitude is compared to 307 unsigned.

:func:`parse_doubles` is the kernel over fields laid end to end,
``hea._rs.vroom_strtod`` when the extension is built, else the twin below.
:func:`parse_column` takes a polars string column: the extension reads its
fields where they lie, through the column's Arrow C stream
(``hea._rs.vroom_strtod_arrow``); without it the fields are laid end to end
for :func:`parse_doubles`.
"""

from __future__ import annotations

import re

import numpy as np

from ._dispatch import rs_fn
from ._rfma import _rfma

_POW10 = (1e1, 1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e256)
_EXP_CHARS = frozenset(b"EeSsFfDdLl")


def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def bsd_strtod(b: bytes, decimal_mark: int = 0x2E) -> float | None:
    """The double ``b`` spells, or ``None`` where vroom gives ``NA_REAL``
    (an empty field, no digit, or anything left over after the number)."""
    n = len(b)
    if n == 0:
        return None
    sign = False
    p = 0
    if b[0] == 0x2D:
        sign = True
        p = 1
    elif b[0] == 0x2B:
        p = 1
    if n - p == 3:
        t = b[p:].lower()
        if t == b"nan":
            return float("nan")
        if t == b"inf":
            return float("-inf") if sign else float("inf")
    if p == n or not (0x30 <= b[p] <= 0x39 or b[p] == decimal_mark):
        return None
    dec_pt = -1
    mant = 0
    while p < n:
        c = b[p]
        if not 0x30 <= c <= 0x39:
            if c != decimal_mark or dec_pt >= 0:
                break
            dec_pt = mant
        mant += 1
        p += 1
    p_exp = p
    p -= mant
    if dec_pt < 0:
        dec_pt = mant
    else:
        mant -= 1
    mant = min(mant, 18)
    frac_exp = dec_pt - mant
    if mant == 0:
        return None
    frac1 = 0
    while mant > 9 and p < n:
        c = b[p]
        p += 1
        if c == decimal_mark:
            c = b[p]
            p += 1
        frac1 = frac1 * 10 + (c - 0x30)
        mant -= 1
    frac2 = 0
    while mant > 0 and p < n:
        c = b[p]
        p += 1
        if c == decimal_mark:
            c = b[p]
            p += 1
        frac2 = frac2 * 10 + (c - 0x30)
        mant -= 1
    fraction = _rfma(float(frac1), 1e9, float(frac2))
    p = p_exp
    exp = 0
    exp_neg = False
    if p < n and b[p] in _EXP_CHARS:
        p += 1
        if p < n and b[p] == 0x2D:
            exp_neg = True
            p += 1
        elif p < n and b[p] == 0x2B:
            p += 1
        while p < n and 0x30 <= b[p] <= 0x39:
            exp = _i32(exp * 10 + (b[p] - 0x30))
            p += 1
    exp = _i32(frac_exp - exp) if exp_neg else _i32(frac_exp + exp)
    mag = (-exp) & 0xFFFFFFFF if exp < 0 else exp
    mag = min(mag, 307)
    dbl = 1.0
    i = 0
    while mag:
        if mag & 1:
            dbl *= _POW10[i]
        mag >>= 1
        i += 1
    fraction = fraction / dbl if exp < 0 else fraction * dbl
    if p != n:
        return None
    return -fraction if sign else fraction


def _parse_doubles_py(
    buf: bytes, lens: np.ndarray, decimal_mark: int
) -> tuple[np.ndarray, np.ndarray]:
    m = lens.shape[0]
    vals = np.zeros(m)
    ok = np.zeros(m, dtype=bool)
    p = 0
    for k in range(m):
        ln = int(lens[k])
        if ln >= 0:
            v = bsd_strtod(buf[p : p + ln], decimal_mark)
            if v is not None:
                vals[k] = v
                ok[k] = True
            p += ln
    return vals, ok


_vroom_strtod_rs = rs_fn("vroom_strtod")


def parse_doubles(
    buf: bytes, lens: np.ndarray, decimal_mark: int = 0x2E
) -> tuple[np.ndarray, np.ndarray]:
    """``bsd_strtod`` over the fields laid end to end in ``buf``, field ``k``
    being the next ``lens[k]`` bytes, or missing where ``lens[k] < 0``. The
    values, and whether each field read as a number (missing and NA fields
    do not)."""
    lens = np.ascontiguousarray(lens, dtype=np.int64)
    if _vroom_strtod_rs is not None:
        return _vroom_strtod_rs(buf, lens, decimal_mark)
    return _parse_doubles_py(buf, lens, decimal_mark)


_vroom_strtod_arrow_rs = rs_fn("vroom_strtod_arrow")


def parse_column(s, decimal_mark: int = 0x2E) -> tuple[np.ndarray, np.ndarray, int]:
    """``bsd_strtod`` over the polars string Series ``s``: the values, whether
    each field read as a number (null fields do not), and how many non-null
    fields did not."""
    if _vroom_strtod_arrow_rs is not None:
        return _vroom_strtod_arrow_rs(s, decimal_mark)
    import polars as pl

    lens = s.str.len_bytes().cast(pl.Int64).fill_null(-1).to_numpy()
    buf = s.str.join("", ignore_nulls=True).item().encode()
    vals, ok = parse_doubles(buf, lens, decimal_mark)
    return vals, ok, int(np.count_nonzero(lens[~ok] >= 0))


def _needs_fields_pass_py(
    b, delim: int, quote: int, comment: int | None, trim: bool, skip_empty: bool
) -> bool:
    a = np.frombuffer(b, dtype=np.uint8)
    n = a.size
    if n == 0:
        return False

    def ws(v):
        return (v == 0x20) | (v == 0x09) | (v == 0)

    first, last = int(a[0]), int(a[-1])
    if (
        (trim and bool(ws(a[0])))
        or (skip_empty and first in (0x0A, 0x0D, 0x20, 0x09))
        or (trim and bool(ws(a[-1])))
        or last == 0x0D
        or (comment is not None and last == comment)
    ):
        return True
    x, y = a[:-1], a[1:]
    flag = (x == 0x0D) & (y != 0x0A)
    if comment is not None:
        flag |= x == comment
    if trim:
        dx = (x == delim) | (x == 0x0A) | (x == 0x0D) | (x == quote)
        dy = (y == delim) | (y == 0x0A) | (y == 0x0D) | (y == quote)
        flag |= (ws(x) & dy) | (dx & ws(y))
    if skip_empty:
        flag |= (x == 0x0A) & ((y == 0x0A) | (y == 0x0D) | (y == 0x20) | (y == 0x09))
    return bool(flag.any())


class _FieldsPass:
    """vroom 1.7.1's reading of a delimited text, field by field
    (delimited_index.h ``index_region``, delimited_index.cc
    ``get_trimmed_val`` and ``get_escaped_string``, utils.h
    ``find_first_line``), written back out as plain CSV."""

    def __init__(self, b, delim, quote, comment, trim, skip_empty):
        self.b = b
        self.delim = delim
        self.quote = quote
        self.comment = comment
        self.trim = trim
        self.skip_empty = skip_empty

    def rest_of_line(self, pos):
        k = self.b.find(b"\n", min(pos, len(self.b)))
        return len(self.b) if k < 0 else k

    def is_empty_line(self, pos):
        b = self.b
        if not self.skip_empty:
            return False
        p = pos
        while p < len(b) and b[p] in (0x20, 0x09, 0x0D):
            p += 1
        return p < len(b) and b[p] == 0x0A

    def is_comment(self, pos):
        return bool(self.comment) and self.b.startswith(self.comment, pos)

    def blank_or_comment(self, pos):
        b = self.b
        if not self.skip_empty and not self.comment:
            return False, False
        if self.skip_empty and pos < len(b) and b[pos] in (0x0A, 0x0D):
            return True, False
        p = pos
        while p < len(b) and b[p] in (0x20, 0x09):
            p += 1
        if self.skip_empty and p < len(b) and b[p] in (0x0A, 0x0D):
            return True, False
        if p < len(b) and self.is_comment(p):
            return True, True
        return False, False

    def next_newline(self, start, quote):
        b = self.b
        end = len(b) - 1
        if start > end:
            return end
        pos = start
        in_quote = False
        while pos < end:
            while pos < len(b) and not (
                b[pos] in (0x0D, 0x0A) or (quote and b[pos] == quote)
            ):
                pos += 1
            if pos == len(b):
                return end
            c = b[pos]
            if c in (0x0A, 0x0D):
                if in_quote:
                    pos += 1
                    continue
                if c == 0x0A:
                    return pos
                if pos < end and b[pos + 1] == 0x0A:
                    return pos + 1
                return pos
            in_quote = not in_quote
            pos += 1
        return min(pos, end)

    def first_line(self, skip):
        b = self.b
        begin = 3 if b.startswith(b"\xef\xbb\xbf") else 0
        should_skip, is_comment = self.blank_or_comment(begin)
        while begin + 1 < len(b) and (should_skip or skip > 0):
            begin = self.next_newline(begin, 0 if is_comment else self.quote) + 1
            skip = max(skip - 1, 0)
            should_skip, is_comment = self.blank_or_comment(begin)
        return begin

    def field(self, out, lo, hi, is_last):
        b, q = self.b, self.quote
        if is_last and lo < hi and b[hi - 1] == 0x0D:
            hi -= 1
        space = (0x20, 0x09, 0, 0x0D)

        def trim(lo, hi):
            while lo != hi and b[lo] in space:
                lo += 1
            while hi != lo and b[hi - 1] in space:
                hi -= 1
            return lo, hi

        if self.trim:
            lo, hi = trim(lo, hi)
        has_quote = False
        if q and lo < hi:
            has_quote = b[lo] == q
            if has_quote:
                lo += 1
                if hi != lo and b[hi - 1] == q:
                    hi -= 1
            if self.trim:
                lo, hi = trim(lo, hi)
        if hi <= lo:
            v = b""
        elif has_quote:
            parts = []
            cur = prev = lo
            while cur < hi:
                if b[cur] == q:
                    parts.append(b[prev:cur])
                    cur += 1
                    prev = cur
                cur += 1
            parts.append(b[prev : min(cur, len(b))])
            v = b"".join(parts)
        else:
            v = bytes(b[lo:hi])
        qb = bytes((q,)) if q else b""
        if q and (has_quote or qb in v or b"\r" in v or b"\n" in v):
            out.append(qb + v.replace(qb, qb + qb) + qb)
        else:
            out.append(v)

    def run(self, start):
        b, n, q = self.b, len(self.b), self.quote
        sep = bytes((self.delim,))
        out = []
        fields = []

        def emit():
            parts = []
            for i, (lo, hi) in enumerate(fields):
                self.field(parts, lo, hi, i + 1 == len(fields))
            out.append(sep.join(parts) + b"\n")
            fields.clear()

        state = "R"
        lo = pos = start
        while pos < n:
            c = b[pos]
            if state != "Q" and self.is_comment(pos):
                if state != "R":
                    fields.append((lo, pos))
                    emit()
                pos = self.rest_of_line(pos) + 1
                state = "R"
                continue
            if state == "R":
                if self.is_empty_line(pos):
                    pos = self.rest_of_line(pos) + 1
                    continue
                lo = pos
            if state != "Q" and c == self.delim:
                state = "F"
                fields.append((lo, pos))
                lo = pos + 1
            elif c == 0x0A:
                if state == "Q":
                    pos += 1
                    continue
                state = "R"
                fields.append((lo, pos))
                emit()
            elif q and c == q:
                state = {"R": "Q", "F": "Q", "E": "Q", "U": "U", "Q": "E"}[state]
            else:
                state = {"R": "U", "F": "U", "U": "U", "Q": "Q", "E": "E"}[state]
            pos += 1
        if state != "R":
            fields.append((lo, n))
            emit()
        return b"".join(out)


def _fields_pass_py(
    buf, delim, quote, comment, skip_lines, skip, trim_ws, skip_empty_rows
):
    allb = bytes(buf)
    if (
        not _needs_fields_pass_py(
            allb,
            delim,
            quote,
            comment[0] if comment else None,
            trim_ws,
            skip_empty_rows,
        )
        and skip_lines == 0
    ):
        return None
    at = 0
    for _ in range(skip_lines):
        k = allb.find(b"\n", at)
        at = len(allb) if k < 0 else k + 1
    b = allb[at:]
    m = re.search(rb"[\r\n]", b)
    if (
        m is not None
        and b[m.start()] == 0x0D
        and b[m.start() + 1 : m.start() + 2] != b"\n"
    ):
        return None
    if not b:
        return b""
    p = _FieldsPass(b, delim, quote, comment, trim_ws, skip_empty_rows)
    return p.run(p.first_line(skip))


_vroom_fields_rs = rs_fn("vroom_fields")


def fields_pass(
    buf,
    delim: int,
    quote: int,
    comment: bytes = b"",
    skip_lines: int = 0,
    skip: int = 0,
    trim_ws: bool = True,
    skip_empty_rows: bool = True,
) -> bytes | None:
    """vroom's field rules over the delimited text ``buf`` (any contiguous
    byte buffer): fields trimmed of spaces, tabs, NULs and carriage returns
    outside and then inside their quotes (``trim_ws``), lines of only
    whitespace dropped (``skip_empty_rows``), comment lines dropped and a
    record cut at a comment, ``skip`` lines dropped after ``skip_lines`` raw
    ones, then blank and comment lines up to the header. Returned as plain CSV
    for polars to read without skipping rows or comments, or ``None`` where
    polars reads ``buf`` as vroom would, or where its first line ends in a
    lone carriage return, which vroom takes for the line end and polars does
    not. ``quote`` 0 is no quoting."""
    if _vroom_fields_rs is not None:
        return _vroom_fields_rs(
            buf, delim, quote, comment, skip_lines, skip, trim_ws, skip_empty_rows
        )
    return _fields_pass_py(
        buf, delim, quote, comment, skip_lines, skip, trim_ws, skip_empty_rows
    )


_GUESS_DELIMS = (b",", b"\t", b" ", b"|", b":", b";")


def guess_delim(
    buf,
    skip: int = 0,
    comment: bytes = b"",
    quote: int = 0x22,
    skip_empty_rows: bool = True,
) -> str:
    """vroom's delimiter guess for ``read_delim(delim = NULL)`` (r_utils.h
    ``guess_delim`` over at most 20 lines from the first one
    ``find_first_line`` finds; vroom.R ``guess_delim``): with quoted text
    removed, the candidate whose least field count, at least 2, is shared by
    the most lines, ties to the one with more fields."""
    b = bytes(buf)
    p = _FieldsPass(b, 0, quote, comment, False, skip_empty_rows)
    start = p.first_line(skip)
    lines = []
    left = 20
    if b:
        nl = p.next_newline(start, quote)
        while start < nl <= len(b) and left > 0:
            lines.append(b[start:nl])
            start = nl + 1
            nl = p.next_newline(start, quote)
            left -= 1
    if not lines:
        raise ValueError("Could not guess the delimiter.")
    lines = [re.sub(rb'"[^"]*"', b"", ln) for ln in lines]
    num_fields = []
    num_lines = []
    for d in _GUESS_DELIMS:
        counts = {}
        for ln in lines:
            parts = ln.split(d)
            k = len(parts) - (parts[-1] == b"")
            counts[k] = counts.get(k, 0) + 1
        k0 = min(counts)
        num_fields.append(k0)
        num_lines.append(counts[k0])
    top_lines = 0
    top_idx = -1
    for i in range(len(_GUESS_DELIMS)):
        if (num_fields[i] >= 2 and num_lines[i] > top_lines) or (
            top_lines == num_lines[i]
            and (top_idx < 0 or num_fields[top_idx] < num_fields[i])
        ):
            top_lines = num_lines[i]
            top_idx = i
    if top_idx < 0:
        raise ValueError(
            "Could not guess the delimiter.\n"
            "i Use `vroom(delim =)` to explicitly specify the delimiter."
        )
    return _GUESS_DELIMS[top_idx].decode()

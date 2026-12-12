"""R's character representation of a double: ``as.character`` and
``paste``, and ``print`` of a numeric matrix.

``coerceToString`` (coerce.c) formats each element on its own with
``R_print.digits = DBL_DIG`` (15): ``formatReal`` picks fixed or scientific
notation and the number of digits from ``scientific`` (format.c), and
``EncodeRealDrop0`` (printutils.c) prints it with trailing zeros dropped.
``scientific`` is the branch R takes where ``long double`` is no wider than
``double``, as on arm64.

``print.default`` of a double matrix is ``printMatrix`` (printarray.c):
``formatReal`` over each column at ``R_print.digits`` (the ``digits``
argument, else ``getOption("digits")``) gives the column's common width,
decimals and exponent, ``EncodeReal0`` prints each entry right-justified in
it, the column labels are right-aligned over the columns and the row labels
left-aligned, and the columns are split into blocks that fit
``getOption("width")``.
"""

from __future__ import annotations

import math
import re
import struct
import warnings

import numpy as np

_TBL = (
    1e00,
    1e01,
    1e02,
    1e03,
    1e04,
    1e05,
    1e06,
    1e07,
    1e08,
    1e09,
    1e10,
    1e11,
    1e12,
    1e13,
    1e14,
    1e15,
    1e16,
    1e17,
    1e18,
    1e19,
    1e20,
    1e21,
    1e22,
)
_KP_MAX = 22
_DBL_DIG = 15
_R_DEC_MIN_EXPONENT = -308


def _scientific(x: float, digits: int) -> tuple[int, int, int, bool]:
    """format.c ``scientific``: ``(neg, kpower, nsig, roundingwidens)`` with
    ``|x| = alpha * 10^kpower``, ``1 <= alpha < 10`` and ``nsig`` the
    significant digits of ``alpha`` rounded to ``digits``."""
    if x == 0.0:
        return 0, 0, 1, False
    neg = 1 if x < 0.0 else 0
    r = -x if neg else x
    if digits >= _DBL_DIG + 1:
        buff = format(r, f"#.{digits - 1}e")
        kpower = int(buff[digits + 2 :])
        i = digits
        while i >= 2:
            if buff[i] != "0":
                break
            i -= 1
        return neg, kpower, i, False
    kp = math.floor(math.log10(r)) - digits + 1
    r_prec = r
    if abs(kp) <= _KP_MAX:
        if kp >= 0:
            r_prec /= _TBL[kp]
        else:
            r_prec *= _TBL[-kp]
    elif kp <= _R_DEC_MIN_EXPONENT:
        r_prec = (r_prec * 1e303) / math.pow(10.0, kp + 303)
    else:
        r_prec /= math.pow(10.0, kp)
    if r_prec < _TBL[digits - 1]:
        r_prec *= 10.0
        kp -= 1
    alpha = float(round(r_prec))
    nsig = digits
    for _ in range(digits):
        alpha /= 10.0
        if alpha == math.floor(alpha):
            nsig -= 1
        else:
            break
    if nsig == 0 and digits > 0:
        nsig = 1
        kp += 1
    kpower = kp + digits - 1
    rgt = digits - kpower
    rgt = min(max(rgt, 0), _KP_MAX)
    fuzz = 0.5 / _TBL[rgt]
    roundingwidens = 0 < kpower <= _KP_MAX and r < _TBL[kpower] - fuzz
    return neg, kpower, nsig, roundingwidens


def r_as_character_double(x: float) -> str:
    """``as.character(x)`` for one double ``x`` (``"NaN"`` for every NaN)."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    neg, kpower, nsig, roundingwidens = _scientific(x, _DBL_DIG)
    left = kpower + 1
    if roundingwidens:
        left -= 1
    sleft = neg + (1 if left <= 0 else left)
    rgt = nsig - left
    mxsl = 1 + neg if left < 0 else sleft
    rgt = max(rgt, 0)
    w_f = mxsl + rgt + (rgt != 0)
    e = 2 if (left > 100 or left <= -99) else 1
    d = nsig - 1
    w = neg + (d > 0) + d + 4 + e
    if w_f <= w:
        e = 0
        d = rgt
        w = w_f
    if x == 0.0:
        x = 0.0
    if e:
        s = format(x, f"#{w}.{d}e" if d else f"{w}.{d}e")
    else:
        s = format(x, f"{w}.{d}f")
    dot = s.find(".")
    if dot >= 0:
        replace = dot
        p = dot + 1
        while p < len(s) and "0" <= s[p] <= "9":
            p += 1
            if s[p - 1] != "0":
                replace = p
        if replace != p:
            s = s[:replace] + s[p:]
    return s


def r_as_character(x: np.ndarray) -> list[str]:
    """``as.character`` of a double vector, element by element."""
    return [r_as_character_double(v) for v in np.asarray(x, dtype=float).ravel()]


def r_string_from_real(x) -> list[str | None]:
    """printutils.c ``StringFromReal`` of each double of ``x`` (flattened):
    ``as.character``'s text, ``None`` for R's ``NA_real_``. The Rust
    extension's ``r_as_character_f64`` when present."""
    from ._dispatch import rs_fn

    a = np.ascontiguousarray(x, dtype=float).ravel()
    f = rs_fn("r_as_character_f64")
    if f is not None:
        return f(a)
    return [None if r_isna(v) else r_as_character_double(v) for v in a.tolist()]


_INT_MAX = 2**31 - 1
_INT_MIN = -(2**31)
_R_MIN_LBLOFF = 2
_NA_WIDTH = 2
_NA_WIDTH_NOQUOTE = 4

_MISSING = object()
"""An argument the caller did not supply, where R tells ``missing(arg)``
apart from an explicit ``NULL``."""

NA_REAL = struct.unpack("<d", struct.pack("<Q", 0x7FF80000000007A2))[0]
"""R's ``NA_real_`` as R's own arithmetic leaves it: the quiet NaN whose low
word is 1954, which ``R_IsNA`` reads as NA (the stored constant differs only
in the quiet bit, which arithmetic sets)."""


def r_isna(x: float) -> bool:
    """``R_IsNA``: ``x`` is a NaN whose low word is 1954 (``NA_real_``, as
    opposed to any other NaN)."""
    if not math.isnan(x):
        return False
    return (struct.unpack("<Q", struct.pack("<d", x))[0] & 0xFFFFFFFF) == 1954


def r_sprintf_g(x: float) -> str:
    """R's ``sprintf("%g", x)`` for one double (sprintf.c:388-423): C's
    ``%g`` of a finite ``x``; otherwise the conversion becomes ``%s`` of
    ``NA``, ``NaN``, ``Inf`` or ``-Inf``."""
    x = float(x)
    if math.isfinite(x):
        return f"{x:g}"
    if r_isna(x):
        return "NA"
    if math.isnan(x):
        return "NaN"
    return "Inf" if x > 0 else "-Inf"


def format_real(
    x, digits: int = 7, nsmall: int = 0, scipen: int = 0, na_width: int = _NA_WIDTH
) -> tuple[int, int, int]:
    """format.c ``formatReal`` over the vector ``x`` at ``R_print.digits =
    digits``: ``(w, d, e)``, the common width, digits after the point and
    exponent width (0 for fixed notation) that print every element with
    ``digits`` significant digits. Fixed notation wins when it is no wider
    than scientific plus ``scipen``; ``nsmall`` then raises the decimals.
    NA, NaN and the infinities only widen ``w``."""
    naflag = nanflag = posinf = neginf = False
    neg = 0
    mnl = _INT_MAX
    mxl = rgt = mxsl = mxns = _INT_MIN
    for v in np.asarray(x, dtype=float).ravel().tolist():
        if not math.isfinite(v):
            if r_isna(v):
                naflag = True
            elif math.isnan(v):
                nanflag = True
            elif v > 0:
                posinf = True
            else:
                neginf = True
            continue
        neg_i, kpower, nsig, roundingwidens = _scientific(v, digits)
        left = kpower + 1
        if roundingwidens:
            left -= 1
        sleft = neg_i + (1 if left <= 0 else left)
        right = nsig - left
        if neg_i:
            neg = 1
        rgt = max(rgt, right)
        mxl = max(mxl, left)
        mnl = min(mnl, left)
        mxsl = max(mxsl, sleft)
        mxns = max(mxns, nsig)
    if digits == 0:
        rgt = 0
    if mxl < 0:
        mxsl = 1 + neg
    rgt = max(rgt, 0)
    w_f = mxsl + rgt + (rgt != 0)
    e = 2 if (mxl > 100 or mnl <= -99) else 1
    if mxns != _INT_MIN:
        d = mxns - 1
        w = neg + (d > 0) + d + 4 + e
        if w_f <= w + scipen:
            e = 0
            if nsmall > rgt:
                rgt = nsmall
                w_f = mxsl + rgt + (rgt != 0)
            d = rgt
            w = w_f
    else:
        w = d = e = 0
    if naflag and w < na_width:
        w = na_width
    if nanflag and w < 3:
        w = 3
    if posinf and w < 3:
        w = 3
    if neginf and w < 4:
        w = 4
    return w, d, e


def encode_real0(x: float, w: int, d: int, e: int, dec: str = ".") -> str:
    """printutils.c ``EncodeReal0``: ``x`` in ``w`` columns, right-justified,
    with ``d`` digits after the point, in ``%e`` notation when ``e`` (the
    point kept by ``#`` when ``d > 0``), else ``%f``; a negative zero
    prints as zero, NA, NaN and the infinities by name; ``dec`` replaces the
    point."""
    x = float(x)
    if x == 0.0:
        x = 0.0
    if not math.isfinite(x):
        if r_isna(x):
            s = "NA"
        elif math.isnan(x):
            s = "NaN"
        else:
            s = "Inf" if x > 0 else "-Inf"
        return s.rjust(w)
    if e:
        s = format(x, f"#{w}.{d}e" if d else f"{w}.{d}e")
    else:
        s = format(x, f"{w}.{d}f")
    return s if dec == "." else s.replace(".", dec)


def _index_width(n: int) -> int:
    """printutils.c ``IndexWidth``: the decimal digits of ``n``."""
    return int(math.log10(n + 0.5) + 1)


def _label_width(s) -> int:
    """``Rstrlen`` of a label with no quoting, ``<NA>``'s width for NA."""
    from ._rlocale import rstrwid

    return _NA_WIDTH_NOQUOTE if s is None else rstrwid(s)


def _row_title(rn, rlabw: int) -> str:
    """printarray.c's ``Rprintf("%*s", -rlabw, rn)``: the row dimnames name
    as it is, padded on the right to ``rlabw`` bytes (C's ``printf`` counts
    bytes, so a title with wide characters is padded short), or ``rlabw``
    spaces when there is none."""
    if rn is None:
        return " " * rlabw
    return rn + " " * max(rlabw - len(rn.encode("utf-8")), 0)


def _label_text(s) -> str:
    """``EncodeString`` of a label with no quoting, ``<NA>`` for NA."""
    return "<NA>" if s is None else r_encode_string(s, "")


def r_print_matrix(
    x,
    row_labels=None,
    col_labels=None,
    *,
    digits: int = 7,
    gap: int = 1,
    width: int = 80,
    max_print: int = 99999,
    row_title=None,
    col_title=None,
) -> str:
    """What ``print(x, digits = digits)`` writes for a double matrix ``x``
    with ``dimnames(x) = list(row_labels, col_labels)`` (either ``None``)
    and ``names(dimnames(x)) = c(row_title, col_title)``: printarray.c's
    ``printMatrix`` and ``printRealMatrix`` with ``R_print.gap = gap``,
    ``R_print.width = width`` and ``R_print.max = max_print``. Each column
    is formatted over all its rows by :func:`format_real`, widened to its
    label and the gap; columns go in blocks that fit the width, each block
    under the row-label column, rows starting with a newline."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("r_print_matrix needs a matrix")
    r, c = x.shape
    rl = None if row_labels is None else list(row_labels)
    cl = None if col_labels is None else list(col_labels)
    if rl is not None and r > len(rl):
        raise ValueError("too few row labels")
    if cl is not None and c > len(cl):
        raise ValueError("too few column labels")
    if r == 0 and c == 0:
        return "<0 x 0 matrix>\n"
    r_pr = r
    c_pr = min(c, max_print)
    if c > 0 and max_print // c < r:
        r_pr = max_print // c
    if c > c_pr and r_pr < 1 and r > 0:
        r_pr = 1
    out: list[str] = []
    if rl is not None:
        rlabw = max((_label_width(s) for s in rl[:r]), default=0)
    else:
        rlabw = _index_width(r + 1) + 3
    lbloff = 0
    if row_title is not None:
        rnw = _label_width(row_title)
        lbloff = _R_MIN_LBLOFF if rnw < rlabw + _R_MIN_LBLOFF else rnw - rlabw
        rlabw += lbloff
    w = [0] * c_pr
    dd = [0] * c_pr
    ee = [0] * c_pr
    for j in range(c_pr):
        w[j], dd[j], ee[j] = format_real(x[:, j], digits)
        clabw = _label_width(cl[j]) if cl is not None else _index_width(j + 1) + 3
        w[j] = max(w[j], clabw) + gap

    def row_lab_header() -> None:
        if col_title is not None:
            out.append(" " * rlabw + col_title + "\n")
        out.append(_row_title(row_title, rlabw))

    def row_label(i: int) -> None:
        if rl is not None:
            lab = rl[i]
            pad = rlabw - _label_width(lab) - lbloff
            out.append("\n" + " " * lbloff + _label_text(lab) + " " * max(pad, 0))
        else:
            out.append("\n" + " " * (rlabw - 3 - _index_width(i + 1)) + f"[{i + 1},]")

    if c_pr == 0:
        row_lab_header()
        for i in range(r):
            row_label(i)
        out.append("\n")
    else:
        jmin = jmax = 0
        while jmin < c_pr:
            tot = rlabw
            while True:
                tot += w[jmax]
                jmax += 1
                if not (jmax < c_pr and tot + w[jmax] < width):
                    break
            row_lab_header()
            for j in range(jmin, jmax):
                if cl is not None:
                    out.append(" " * (w[j] - _label_width(cl[j])) + _label_text(cl[j]))
                else:
                    out.append(" " * (w[j] - _index_width(j + 1) - 3) + f"[,{j + 1}]")
            for i in range(r_pr):
                row_label(i)
                for j in range(jmin, jmax):
                    out.append(encode_real0(x[i, j], w[j], dd[j], ee[j]))
            out.append("\n")
            jmin = jmax
    if r_pr < r or c_pr < c:
        out.append(" [ reached 'max' / getOption(\"max.print\") -- omitted")
        if r_pr < r:
            k = r - r_pr
            out.append(f" {k} row" if k == 1 else f" {k} rows")
        if c_pr < c:
            if r_pr < r:
                out.append(" and")
            k = c - c_pr
            out.append(f" {k} column" if k == 1 else f" {k} columns")
        out.append(" ]\n")
    return "".join(out)


_R_KEYWORDS = frozenset(
    [
        "NULL",
        "NA",
        "TRUE",
        "FALSE",
        "Inf",
        "NaN",
        "NA_integer_",
        "NA_real_",
        "NA_character_",
        "NA_complex_",
        "function",
        "while",
        "repeat",
        "for",
        "if",
        "in",
        "else",
        "next",
        "break",
    ]
)


def r_is_valid_name(name: str) -> bool:
    """gram.y ``isValidName`` in a UTF-8 locale: a syntactic R name, one
    that starts with an alphabetic character (R's class), or with a dot
    not followed by an ASCII digit, continues with alphanumerics, dots
    and underscores, and is not a reserved word (``...`` is valid)."""
    from ._rlocale import iswalnum, iswalpha

    if not name or not (name[0] == "." or iswalpha(name[0])):
        return False
    if name[0] == "." and len(name) > 1 and "0" <= name[1] <= "9":
        return False
    if not all(iswalnum(ch) or ch in "._" for ch in name):
        return False
    if name == "...":
        return True
    return name not in _R_KEYWORDS


_C_ESCAPES = {
    "\a": "a",
    "\b": "b",
    "\f": "f",
    "\n": "n",
    "\r": "r",
    "\t": "t",
    "\v": "v",
    "\0": "0",
}


def r_encode_string(text: str, quote: str = '"') -> str:
    """printutils.c ``EncodeString`` of a string in a UTF-8 locale, ``quote``
    around it (none when empty): a backslash doubled; the quote character,
    when it is one of ``'``, ``"`` or `````, escaped; other ASCII control
    characters as their C escapes or three octal digits; any other
    character kept when R's ``iswprint`` holds, else as ``\\uxxxx`` or
    ``\\U{xxxxxx}``."""
    from ._rlocale import iswprint

    out = [quote]
    for ch in text:
        k = ord(ch)
        if 0x20 <= k < 0x7F and iswprint(ch):
            if ch == "\\":
                out.append("\\\\")
            elif ch in "'\"`" and ch == quote:
                out.append("\\" + ch)
            else:
                out.append(ch)
        elif k < 0x80:
            esc = _C_ESCAPES.get(ch)
            out.append("\\" + esc if esc is not None else f"\\{k:03o}")
        elif iswprint(ch):
            out.append(ch)
        elif k > 0xFFFF:
            out.append(f"\\U{{{k:06x}}}")
        else:
            out.append(f"\\u{k:04x}")
    out.append(quote)
    return "".join(out)


def r_deparse_scalar(v) -> str:
    """``deparse`` of a length-one constant without deparse options: NULL,
    TRUE/FALSE, a number as R reads it back (15 significant digits, as
    :func:`r_as_character_double`), a string in double quotes with
    ``EncodeString``'s escapes."""
    if v is None:
        return "NULL"
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return r_as_character_double(float(v))
    return r_encode_string(str(v))


def r_dput_call(fname: str, args) -> list[str]:
    """The lines ``dput`` writes for the call ``fname(name = value, ...)``
    (deparse.c's ``deparse1`` at its cutoff of 60): ``args`` are ``(name,
    text)`` pairs, each value already deparsed and ``name`` ``None`` for an
    unnamed argument; a name that is not syntactic is backquoted. After
    each ``", "`` (``args2buff``) the line is written once it is longer
    than the cutoff (``linebreak``), and every line after it starts four
    spaces in."""
    cutoff = 60
    lines: list[str] = []
    buf = ""
    indent = 0
    startline = True

    def put(text: str) -> None:
        nonlocal buf, startline
        if startline:
            startline = False
            buf += "".join("    " if i <= 4 else "  " for i in range(1, indent + 1))
        buf += text

    put((fname if r_is_valid_name(fname) else f"`{fname}`") + "(")
    lbreak = False
    args = list(args)
    for k, (name, text) in enumerate(args):
        if name is not None:
            put((name if r_is_valid_name(name) else f"`{name}`") + " = ")
        put(text)
        if k < len(args) - 1:
            put(", ")
            if len(buf) > cutoff:
                if not lbreak:
                    lbreak = True
                    indent += 1
                lines.append(buf)
                buf = ""
                startline = True
    if lbreak:
        indent -= 1
    put(")")
    lines.append(buf)
    return lines


def r_format_num(
    x,
    digits: int = 7,
    nsmall: int = 0,
    trim: bool = False,
    width: int = 0,
    scipen: int = 0,
) -> list[str]:
    """``format(x, digits, nsmall, trim, width)`` of a double vector
    (``format.default`` into paste.c's ``do_format``): one
    :func:`format_real` over the whole vector, the width dropped when
    ``trim`` and raised to ``width``, every element :func:`encode_real0` at
    that common width."""
    xs = np.asarray(x, dtype=float).ravel()
    if xs.size == 0:
        return []
    w, d, e = format_real(xs, digits, nsmall, scipen)
    if trim:
        w = 0
    w = max(w, width)
    return [encode_real0(v, w, d, e) for v in xs.tolist()]


def r_drop0trailing(xs: list[str]) -> list[str]:
    """``prettyNum(x, drop0trailing = TRUE)`` (format.R) of formatted
    numbers: each splits at its decimal point; when any part after a point
    holds an ``e``, those parts lose only an all-zero exponent (``e+00``)
    and the others their trailing zeros, else every part loses its
    trailing zeros; a point with nothing left after it goes."""
    before: list[str] = []
    after: list[str | None] = []
    for t in xs:
        parts = t.split(".")
        if len(parts) > 2:
            parts = [".".join(parts[:-1]), parts[-1]]
        before.append(parts[0])
        after.append(parts[1] if len(parts) == 2 else None)
    idx = [i for i, a in enumerate(after) if a is not None]
    has_e = {i for i in idx if "e" in after[i]}
    for i in idx:
        if has_e and i in has_e:
            after[i] = re.sub(r"e[+-]0+$", "", after[i])
        else:
            after[i] = re.sub(r"0+$", "", after[i])
    return [b if not a else f"{b}.{a}" for b, a in zip(before, after, strict=True)]


def r_str(
    x,
    mode: str,
    *,
    names: list[str] | None = None,
    attrs=(),
    vec_len: float | None = None,
    nest_lev: int = 0,
    indent_str: str | None = None,
    width: int = 80,
    nchar_max: int = 128,
    digits_d: int = 3,
) -> str:
    """What utils' ``str.default`` (str.R) writes for an atomic vector under
    the default ``strOptions()``. ``mode`` is ``"num"`` (``x`` floats),
    ``"logi"`` (booleans, ``None`` for NA) or ``"chr"`` (strings, ``None``
    for NA); ``names`` makes it ``Named`` and its ``names`` an attribute;
    ``attrs`` are further attributes, ``(name, character vector)`` pairs in
    their order. ``vec_len`` is the argument as passed, ``None`` when
    missing (its default is 4); attributes are shown by the same function
    one level deeper with ``vec_len`` passed. A number shows at
    ``digits_d`` significant digits, trimmed and with trailing zeros
    dropped (``formatNum``); a string as ``encodeString`` quotes it, cut
    at ``nchar_max`` columns of display width (``strtrim``,
    ``maybe_truncate``)."""
    from ._rlocale import strtrim, wcswidth
    from .R.nmath import fprec

    xs = list(x)
    le = len(xs)
    if indent_str is None:
        indent_str = "..".join([" "] * max(0, nest_lev + 1))
    v_len = 4 if vec_len is None else vec_len
    le_str = f"[1:{le}]" if le > 0 else "(0)"
    std_attr = {"names"}
    mod = mode
    if names is not None:
        mod = "Named " + mod
        std_attr = set()
    str1 = " " + mod if le == 1 else " " + mod + (" " if le > 0 else "") + le_str

    def maybe_truncate(vals, quote):
        ch = quote + "| __truncated__"
        lrg = [t is not None and wcswidth(t) > nchar_max for t in vals]
        if not any(lrg):
            return vals
        if nchar_max <= len(ch):
            raise ValueError(f"'nchar.max = {nchar_max}' is too small")
        out = []
        for t, big in zip(vals, lrg, strict=True):
            if big:
                tr = strtrim(t, nchar_max - len(ch))
                if tr != t and tr + quote != t:
                    t = tr + ch
            out.append(t)
        return out

    if mode == "chr":
        max_len = max(100, width // 3 + 1, *(() if vec_len is None else (vec_len,)))
        if le > max_len:
            xs = xs[: int(max_len)]
            le = len(xs)
        enc = [
            None if t is None else r_encode_string(strtrim(t, nchar_max)) for t in xs
        ]
        if le > 0:
            enc = maybe_truncate(enc, '"')
        if vec_len is None:
            lim = width - (4 + 5 * nest_lev + wcswidth(str1))
            total = count = 0
            for t in enc:
                total += 1 + (2 if t is None else wcswidth(t))
                count += total < lim
            v_len = max(1, count)
        else:
            v_len = round(v_len)
        ile = min(le, v_len)
        body = " ".join("NA" if t is None else t for t in enc[:ile])
    else:
        if mode == "logi":
            v_len = 1.5 * v_len
            fmt = ["NA" if v is None else ("TRUE" if v else "FALSE") for v in xs]
        else:
            iv_len = round(2.5 * v_len)
            ob = [v for v in (xs[:iv_len] if le > iv_len else xs) if not math.isnan(v)]
            ao = [abs(v) for v in ob]
            if (
                all(a > 1e-10 or a == 0 for a in ao)
                and all(a < 1e10 or a == 0 for a in ao)
                and all(
                    abs(o - fprec(o, digits_d)) <= 9e-16 * a
                    for o, a in zip(ob, ao, strict=True)
                )
            ):
                v_len = iv_len
            else:
                v_len = round(1.25 * v_len)
            fmt = None
        ile = int(min(v_len, le))
        shown = (
            fmt[:ile]
            if fmt is not None
            else r_drop0trailing(r_format_num(xs[:ile], digits=digits_d, trim=True))
        )
        body = maybe_truncate([" ".join(shown)], "")[0]
    out = [str1, " ", body, " ..." if le > v_len else "", "\n"]
    attr_list = ([("names", names)] if names is not None else []) + list(attrs)
    for nm, val in attr_list:
        if nm not in std_attr:
            out.append(f'{indent_str}- attr(*, "{nm}")=')
            out.append(
                r_str(
                    val,
                    "chr",
                    vec_len=4 if vec_len is None else vec_len,
                    nest_lev=nest_lev + 1,
                    indent_str=indent_str + " ..",
                    width=width,
                    nchar_max=nchar_max,
                    digits_d=digits_d,
                )
            )
    return "".join(out)


def r_zapsmall(x, digits: int = 7) -> np.ndarray:
    """``zapsmall(x, digits)``: ``round(x, max(0, digits - log10(m)))`` with
    ``m`` the largest ``|x|`` over the non-NA entries (``digits`` itself when
    ``m`` is 0); the fractional digit count is rounded inside ``fround``,
    and an infinite ``m`` rounds to whole numbers. All-NA input comes back
    unchanged."""
    from .R.nmath import fround_vec

    x = np.asarray(x, dtype=float)
    ina = np.isnan(x)
    if ina.all():
        return x
    mx = float(np.max(np.abs(x[~ina])))
    if mx > 0:
        d = 0.0 if math.isinf(mx) else max(0.0, digits - math.log10(mx))
    else:
        d = float(digits)
    return fround_vec(x, d)


def _encode_string(s, w: int, quote: bool, right: bool) -> str:
    """printutils.c ``EncodeString`` of a string in ``w`` columns: escaped
    (:func:`r_encode_string`), quoted when ``quote``, NA as ``NA`` quoted and
    ``<NA>`` not, padded by display width on the left when ``right`` and on
    the right otherwise."""
    if s is None:
        t = "NA" if quote else "<NA>"
        i = len(t)
    else:
        t = r_encode_string(s, '"' if quote else "")
        i = _string_width(s, quote)
    pad = " " * max(w - i, 0)
    return pad + t if right else t + pad


def _string_width(s, quote: bool) -> int:
    """formatString's width of one element (``Rstrlen``, plus the quotes)."""
    from ._rlocale import rstrwid

    if s is None:
        return _NA_WIDTH if quote else _NA_WIDTH_NOQUOTE
    return rstrwid(s, '"' if quote else "") + (2 if quote else 0)


def r_print_vector(x, *, digits: int = 7, gap: int = 1, width: int = 80) -> str:
    """What ``print.default`` writes for an unnamed double vector
    (printvector.c's ``printRealVector`` with index labels): each line
    starts with the index of its first value, ``[i]`` right-justified to
    the widest index's width; the values are formatted together by
    :func:`format_real` at ``digits``, each in that width plus ``gap``, and
    a value that would pass ``width`` starts a new line."""
    xs = np.asarray(x, dtype=float).ravel()
    n = xs.size
    if n == 0:
        return "numeric(0)\n"

    def index(i: int, lw: int) -> str:
        return " " * (lw - _index_width(i) - 2) + f"[{i}]"

    labwidth = _index_width(n) + 2
    out = [index(1, labwidth)]
    cur = labwidth
    w, d, e = format_real(xs, digits)
    w += gap
    for i in range(n):
        if i > 0 and cur + w > width:
            out.append("\n" + index(i + 1, labwidth))
            cur = labwidth
        out.append(encode_real0(xs[i], w, d, e))
        cur += w
    out.append("\n")
    return "".join(out)


def r_formatC(
    x, digits=None, width=None, format: str | None = None, flag: str = ""
) -> list[str]:
    """base's ``formatC`` for a double vector (``mode = "double"``): the
    format ``"g"`` unless given (``"f"``, ``"e"``, ``"E"``, ``"g"``,
    ``"G"``), ``digits`` 4 unless given (6 when negative), ``width``
    ``digits + 1`` unless given (``digits`` when 0, 1 when neither is
    given); each finite value through C's ``sprintf("%<flag>*.*<format>",
    width, digits, x)`` (``str_signif``, the digits negated by a ``#``
    flag), each NA, NaN or infinite one as R's name right-justified to the
    width (left with a ``-`` flag)."""
    if format is None:
        format = "g"
    if format not in ("f", "e", "E", "g", "G"):
        raise NotImplementedError(f"formatC(format = {format!r})")
    if any(c not in "0+- #'I" for c in flag):
        raise ValueError("'flag' should contain only characters from [0+- #'I]")
    xs = np.asarray(x, dtype=float).ravel()
    if width is None and digits is None:
        width = 1
    if digits is None:
        digits = 4
    elif digits < 0:
        digits = 6
    elif digits > 50:
        warnings.warn("'digits' reduced to 50", stacklevel=2)
        digits = 50
    if width is None:
        width = digits + 1
    elif width == 0:
        width = digits
    form = "%" + flag + "*.*" + format
    out = []
    special = {}
    for k, v in enumerate(xs.tolist()):
        if math.isfinite(v):
            out.append(form % (width, digits, v))
            continue
        out.append("")
        special[k] = (
            "NA"
            if r_isna(v)
            else "NaN"
            if math.isnan(v)
            else ("Inf" if v > 0 else "-Inf")
        )
    if special:
        # format.char: format.default pads them to one width, at least |width|
        w = max(abs(int(width)), *(len(t) for t in special.values()))
        left = flag == "-" or width < 0
        for k, t in special.items():
            out[k] = t.ljust(w) if left else t.rjust(w)
    return out


def r_print_named_vector(
    values,
    names,
    *,
    digits: int = 7,
    gap: int = 1,
    quote: bool = False,
    width: int = 80,
) -> str:
    """What ``print.default`` writes for a named double or character vector
    (printvector.c's ``printNamedVector``): names and values right-justified
    to one width (the widest name or value, doubles through
    :func:`format_real` at ``digits``), ``width %/% (w + gap)`` per line,
    each name and each value followed by ``gap`` spaces, the name lines over
    their value lines."""
    vals = list(values)
    nms = list(names)
    n = len(vals)
    is_chr = any(isinstance(v, str) for v in vals) or (
        n > 0 and all(v is None or isinstance(v, str) for v in vals)
    )
    if n == 0:
        return "named character(0)\n" if is_chr else "named numeric(0)\n"
    if is_chr:
        w = max(_string_width(v, quote) for v in vals)
        cells = None
    else:
        xs = np.asarray(vals, dtype=float)
        w, d, e = format_real(xs, digits)
        cells = (d, e, xs)
    wn = max(_label_width(s) for s in nms)
    w = max(w, wn)
    nperline = max(1, width // (w + gap))
    nlines = n // nperline + (1 if n % nperline else 0)
    out: list[str] = []
    for i in range(nlines):
        if i:
            out.append("\n")
        ks = range(i * nperline, min(n, (i + 1) * nperline))
        for k in ks:
            out.append(_encode_string(nms[k], w, False, True) + " " * gap)
        out.append("\n")
        for k in ks:
            if cells is None:
                out.append(_encode_string(vals[k], w, quote, True) + " " * gap)
            else:
                out.append(encode_real0(cells[2][k], w, cells[0], cells[1]) + " " * gap)
    out.append("\n")
    return "".join(out)


def r_print_string_matrix(
    cells,
    row_labels=None,
    col_labels=None,
    *,
    quote: bool = False,
    right: bool = False,
    gap: int = 1,
    width: int = 80,
    max_print: int = 99999,
    row_title=None,
    col_title=None,
) -> str:
    """What ``print.default(x, quote, right)`` writes for a character matrix
    (printarray.c's ``printMatrix`` and ``printStringMatrix``): each column
    as wide as its widest cell or label, ``gap`` spaces before every cell and
    column label (not counted in the width), cells and labels left-justified
    unless ``right``, the row labels left-justified in the first column.
    ``cells`` is a list of rows; ``None`` is NA."""
    rows = [list(r) for r in cells]
    r = len(rows)
    c = len(rows[0]) if r else (len(col_labels) if col_labels is not None else 0)
    rl = None if row_labels is None else list(row_labels)
    cl = None if col_labels is None else list(col_labels)
    if r == 0 and c == 0:
        return "<0 x 0 matrix>\n"
    r_pr = r
    c_pr = min(c, max_print)
    if c > 0 and max_print // c < r:
        r_pr = max_print // c
    if c > c_pr and r_pr < 1 and r > 0:
        r_pr = 1
    out: list[str] = []
    rlabw = (
        max((_label_width(s) for s in rl[:r]), default=0)
        if rl is not None
        else _index_width(r + 1) + 3
    )
    lbloff = 0
    if row_title is not None:
        rnw = _label_width(row_title)
        lbloff = _R_MIN_LBLOFF if rnw < rlabw + _R_MIN_LBLOFF else rnw - rlabw
        rlabw += lbloff
    w = []
    for j in range(c_pr):
        wj = max((_string_width(rows[i][j], quote) for i in range(r)), default=0)
        clabw = _label_width(cl[j]) if cl is not None else _index_width(j + 1) + 3
        w.append(max(wj, clabw))

    def row_lab_header() -> None:
        if col_title is not None:
            out.append(" " * rlabw + col_title + "\n")
        out.append(_row_title(row_title, rlabw))

    def row_label(i: int) -> None:
        if rl is not None:
            lab = rl[i]
            pad = rlabw - _label_width(lab) - lbloff
            out.append("\n" + " " * lbloff + _label_text(lab) + " " * max(pad, 0))
        else:
            out.append("\n" + " " * (rlabw - 3 - _index_width(i + 1)) + f"[{i + 1},]")

    def col_label(j: int) -> None:
        if cl is not None:
            lab = _label_text(cl[j])
            l = _label_width(cl[j])
            if right:
                out.append(" " * (gap + w[j] - l) + lab)
            else:
                out.append(" " * gap + lab + " " * (w[j] - l))
        else:
            tag = f"[,{j + 1}]"
            if right:
                out.append(" " * (gap + w[j] - len(tag)) + tag)
            else:
                out.append(" " * gap + tag + " " * (w[j] - len(tag)))

    if c_pr == 0:
        row_lab_header()
        for i in range(r):
            row_label(i)
        out.append("\n")
    else:
        jmin = jmax = 0
        while jmin < c_pr:
            tot = rlabw
            while True:
                tot += w[jmax] + gap
                jmax += 1
                if not (jmax < c_pr and tot + w[jmax] + gap < width):
                    break
            row_lab_header()
            for j in range(jmin, jmax):
                col_label(j)
            for i in range(r_pr):
                row_label(i)
                for j in range(jmin, jmax):
                    out.append(
                        " " * gap + _encode_string(rows[i][j], w[j], quote, right)
                    )
            out.append("\n")
            jmin = jmax
    if r_pr < r or c_pr < c:
        out.append(" [ reached 'max' / getOption(\"max.print\") -- omitted")
        if r_pr < r:
            k = r - r_pr
            out.append(f" {k} row" if k == 1 else f" {k} rows")
        if c_pr < c:
            if r_pr < r:
                out.append(" and")
            k = c - c_pr
            out.append(f" {k} column" if k == 1 else f" {k} columns")
        out.append(" ]\n")
    return "".join(out)


def _cat_encode(v, digits: int) -> str:
    """builtin.c's ``EncodeElement0`` of one element for ``cat``: a double
    through :func:`format_real` alone at ``digits``, integers and strings as
    they are, logicals as ``TRUE``/``FALSE``."""
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    x = float(v)
    w, d, e = format_real(np.array([x]), digits)
    return encode_real0(x, w, d, e)


def r_cat(*objs, sep: str = " ", fill=False, width: int = 80, digits: int = 7) -> str:
    """What ``cat(..., sep, fill)`` writes (builtin.c's ``do_cat``). Each
    argument is ``None`` (R's NULL: skipped, no separator), a scalar, or a
    sequence of elements (empty: only its separator). With ``fill`` (``True``
    is ``width``, a number its own width) a line breaks before an element
    that would pass the width, after the separator already written, and the
    output ends with a newline."""
    pwidth = width if fill is True else (int(fill) if fill else None)
    out: list[str] = []
    col = 0
    ntot = 0
    seps = [sep]
    for iobj, s in enumerate(objs):
        if s is None:
            continue
        items = list(s) if isinstance(s, (list, tuple, np.ndarray)) else [s]
        if iobj != 0:
            out.append(seps[ntot % len(seps)])
            ntot += 1
        if not items:
            continue
        p = _cat_encode(items[0], digits)
        sepw = len(seps[ntot % len(seps)])
        if iobj > 0 and pwidth is not None and col + len(p) + sepw > pwidth:
            out.append("\n")
            col = 0
        for i in range(len(items)):
            out.append(p)
            col += len(p) + sepw
            if i < len(items) - 1:
                out.append(seps[ntot % len(seps)])
                p = _cat_encode(items[i + 1], digits)
                sepw = len(seps[ntot % len(seps)])
                if pwidth is not None and col + len(p) + sepw > pwidth:
                    out.append("\n")
                    col = 0
                ntot += 1
    if pwidth is not None or "\n" in sep:
        out.append("\n")
    return "".join(out)


def r_strwrap(text: str, width: int, indent: int = 0, exdent: int = 0) -> list[str]:
    """``strwrap(text, width, indent, exdent)`` of one paragraph of ASCII
    words: greedy lines whose words and single spaces stay under ``width``
    (``sum(nc + 1) <= width - indent``, then ``- exdent``), at least one word
    per line, the first line indented by ``indent`` and the rest by
    ``exdent``."""
    words = [w for w in text.replace("\t", " ").replace("\n", " ").split(" ") if w]
    if not words:
        return [""]
    lines: list[list[str]] = []
    max_len = width - indent
    k0 = 0
    while k0 < len(words):
        tot = 0
        k = k0
        while k < len(words) and tot + len(words[k]) + 1 <= max_len:
            tot += len(words[k]) + 1
            k += 1
        k = max(k, k0 + 1)
        lines.append(words[k0:k])
        k0 = k
        max_len = width - exdent
    return [
        (" " * (indent if i == 0 else exdent)) + " ".join(ws)
        for i, ws in enumerate(lines)
    ]


def r_format_chr(strs, justify: str = "left") -> list[str]:
    """``format`` of a character vector: every element padded to the widest
    (``NA`` printed as ``NA``), on the right for ``"left"`` and on the left
    for ``"right"``."""
    vals = ["NA" if s is None else s for s in strs]
    w = max((len(s) for s in vals), default=0)
    return [s.ljust(w) if justify == "left" else s.rjust(w) for s in vals]


_DBL_EPSILON = 2.220446049250313e-16


def r_format_pval(
    pv, digits: int, eps: float = _DBL_EPSILON, na_form: str = "NA"
) -> list[str]:
    """``format.pval(pv, digits, eps)``: the values not below ``eps``
    formatted together in two groups (those whose exponent is at least -3,
    or -4 when ``digits > 1``, and the rest), the others as ``< eps`` with
    ``eps`` at fewer digits, NA as ``na_form``."""
    pv = np.asarray(pv, dtype=float).ravel()
    ina = np.isnan(pv)
    p = pv[~ina]
    is0 = p < eps
    r = [""] * p.size
    rr: list[str] = []
    if (~is0).any():
        pnz = p[~is0]
        expo = np.floor(
            np.array([math.log10(v if v > 0 else 1e-50) for v in pnz.tolist()])
        )
        fixp = (expo >= -3) | ((expo == -4) & (digits > 1))
        rr = [""] * pnz.size
        for mask in (fixp, ~fixp):
            if mask.any():
                for i, s in zip(
                    np.flatnonzero(mask), r_format_num(pnz[mask], digits=digits)
                ):
                    rr[i] = s
        for i, s in zip(np.flatnonzero(~is0), rr):
            r[i] = s
    if is0.any():
        dg = max(1, digits - 2)
        if (~is0).any():
            nc = max(len(s) for s in rr)
            if dg > 1 and dg + 6 > nc:
                dg = max(1, nc - 7)
            sep = "" if (dg == 1 and nc <= 6) else " "
        else:
            sep = "" if dg == 1 else " "
        tag = "<" + sep + r_format_num([eps], digits=dg)[0]
        for i in np.flatnonzero(is0):
            r[i] = tag
    out = [na_form] * pv.size
    for i, s in zip(np.flatnonzero(~ina), r):
        out[i] = s
    return out


def _stripchars(inchar: str, minlen: int, usecl: bool) -> str:
    """character.c's ``stripchars`` for an ASCII string: from the end,
    drop lower-case vowels ending a word, then other lower-case vowels not
    starting one, then lower-case letters likewise, then anything not
    starting a word, until ``minlen`` characters besides spaces remain; then
    the spaces go when it is still longer than ``minlen``. The first
    character is never touched."""
    s = list(inchar)
    nspace = 0

    def first(i: int) -> bool:
        return s[i - 1].isspace()

    def last(i: int) -> bool:
        return (not s[i - 1].isspace()) and (i + 1 >= len(s) or s[i + 1].isspace())

    def vowel(i: int) -> bool:
        return s[i] in "aeiou"

    def done() -> bool:
        return len(s) - nspace <= minlen

    if len(s) >= minlen:
        finished = False
        j = 1
        for i in range(len(s) - 1, 0, -1):
            if s[i].isspace():
                if j:
                    del s[i:]
                else:
                    nspace += 1
            else:
                j = 0
            if done():
                finished = True
                break
        passes = []
        if usecl:
            passes = [
                lambda i: vowel(i) and last(i),
                lambda i: vowel(i) and not first(i),
                lambda i: s[i].islower() and last(i),
                lambda i: s[i].islower() and not first(i),
            ]
        passes.append(lambda i: not first(i) and not s[i].isspace())
        for drop in passes:
            if finished:
                break
            for i in range(len(s) - 1, 0, -1):
                if i < len(s) and drop(i):
                    del s[i]
                if done():
                    finished = True
                    break
    if len(s) > minlen:
        for i in range(len(s) - 1, 0, -1):
            if s[i].isspace():
                del s[i]
    return "".join(s)


def r_abbreviate(
    names, minlength: int = 4, use_classes: bool = True, strict: bool = False
) -> list[str]:
    """``abbreviate(names, minlength)`` (method ``"left.kept"``) of ASCII
    names: leading and trailing spaces trimmed, each name shortened by
    ``stripchars``, and while two distinct names collide, the colliding ones
    redone with one more character."""
    if minlength <= 0:
        return ["" for _ in names]
    old = [str(s).strip(" ") for s in names]
    uniq = list(dict.fromkeys(old))
    x = list(uniq)
    if strict:
        x = [_stripchars(s, minlength, use_classes) for s in uniq]
    else:
        dup2 = [True] * len(uniq)
        these = list(uniq)
        while True:
            ans = iter(_stripchars(s, minlength, use_classes) for s in these)
            for k in range(len(x)):
                if dup2[k]:
                    x[k] = next(ans)
            seen: set = set()
            dup2 = []
            for v in x:
                dup2.append(v in seen)
                seen.add(v)
            if not any(dup2):
                break
            minlength += 1
            dupv = {v for v, d in zip(x, dup2) if d}
            dup2 = [d or v in dupv for v, d in zip(x, dup2)]
            these = [s for s, d in zip(uniq, dup2) if d]
    pos = {s: i for i, s in enumerate(uniq)}
    return [x[pos[s]] for s in old]


_SIGNIF_LEGEND = "0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1"


def r_print_coefmat(
    x,
    row_labels,
    col_labels,
    *,
    digits: int,
    signif_stars: bool = True,
    signif_legend=None,
    dig_tst=None,
    has_pvalue=None,
    p_values=None,
    eps_pvalue: float = _DBL_EPSILON,
    na_print: str = "NA",
    width: int = 80,
    cs_ind=_MISSING,
    tst_ind=_MISSING,
    zap_ind=(),
) -> str:
    """What stats' ``printCoefmat(x, digits, signif.stars)`` writes: the
    ``cs_ind`` columns (by default the first ``k``, estimates and standard
    errors) rounded to ``max(1, digits - digmin)`` decimals, ``digmin``
    from the magnitudes of their smallest and largest nonzero entries, and
    formatted together; the ``tst_ind`` test-statistic columns (by default
    the one after them) rounded to ``dig.tst`` and formatted together; any
    other column formatted on its own, after ``zapsmall`` if it is in
    ``zap_ind``; an entry shown as zero but not zero reformatted at
    ``digits - 1``; a last ``Pr(``/``p-v`` column through ``format.pval``
    with significance stars and the legend (R's curly quotes, as a UTF-8
    session prints them) when some p-value is below 0.1. The matrix prints
    right-justified, unquoted. Column indices are 0-based; ``cs_ind=None``
    is R's ``cs.ind = NULL``, no estimate columns."""
    from .R.nmath import fround_vec

    xm = np.array(x, dtype=float)
    nr, nc = xm.shape
    cl = list(col_labels)
    if dig_tst is None:
        dig_tst = max(1, min(5, digits - 1))
    if has_pvalue is None:
        has_pvalue = nc >= 4 and cl[-1][:3] in ("Pr(", "p-v")
    if p_values is None:
        p_values = has_pvalue
    elif p_values and not has_pvalue:
        raise ValueError("'P.values' is TRUE, but 'has.Pvalue' is not")
    if has_pvalue and not p_values:
        xm = xm[:, :-1]
        cl = cl[:-1]
        nc -= 1
        has_pvalue = False
    if signif_legend is None:
        signif_legend = signif_stars
    k = nc - int(has_pvalue) - (1 if tst_ind is _MISSING else len(tst_ind))
    if cs_ind is _MISSING:
        cs_ind = list(range(k))
    else:
        cs_ind = [] if cs_ind is None else list(cs_ind)
        if len(cs_ind) > k:
            raise ValueError("wrong k / cs.ind")
    tst_ind = ([k] if k < nc else []) if tst_ind is _MISSING else list(tst_ind)
    cf = np.full((nr, nc), "", dtype=object)
    ina = np.isnan(xm)
    ok = ~ina
    for i in zap_ind:
        xm[:, i] = r_zapsmall(xm[:, i], digits)
    if cs_ind:
        coef_se = xm[:, cs_ind]
        acs = np.abs(coef_se)
        ia = np.isfinite(acs)
        if ia.any():
            nz = acs[ia & (acs != 0)]
            if nz.size:
                digmin = 1 + np.floor(
                    np.array([math.log10(nz.min()), math.log10(nz.max())])
                )
            else:
                digmin = np.array([1.0])
            rd = max(1.0, *(digits - digmin))
            vals = r_format_num(fround_vec(coef_se.ravel(order="F"), rd), digits=digits)
            cf[:, cs_ind] = np.array(vals, dtype=object).reshape(
                coef_se.shape, order="F"
            )
    if tst_ind:
        t = xm[:, tst_ind]
        vals = r_format_num(fround_vec(t.ravel(order="F"), dig_tst), digits=digits)
        cf[:, tst_ind] = np.array(vals, dtype=object).reshape(t.shape, order="F")
    for i in range(nc):
        if i not in cs_ind and i not in tst_ind and not (has_pvalue and i == nc - 1):
            cf[:, i] = r_format_num(xm[:, i], digits=digits)
    ok[:, tst_ind] = False
    okp = ok[:, :-1] if has_pvalue else ok
    sub = cf[:, : okp.shape[1]]
    xsub = xm[:, : okp.shape[1]]
    idx = np.argwhere(okp.T)[:, ::-1]
    shown0 = np.array([float(sub[i, j]) == 0 for i, j in idx], dtype=bool)
    true0 = np.array([xsub[i, j] == 0 for i, j in idx], dtype=bool)
    fix = idx[true0 != shown0] if idx.size else idx
    if len(fix):
        vals = r_format_num([xsub[i, j] for i, j in fix], digits=max(1, digits - 1))
        for (i, j), s in zip(fix, vals):
            cf[i, j] = s
    cf[ina] = na_print
    inan = ina & ~np.vectorize(r_isna, otypes=[bool])(xm)
    cf[inan] = "NaN"
    stars = False
    if p_values:
        okp_last = ok[:, nc - 1]
        if okp_last.any():
            pv = xm[:, nc - 1]
            for i, s in zip(
                np.flatnonzero(okp_last),
                r_format_pval(pv[okp_last], dig_tst, eps_pvalue),
            ):
                cf[i, nc - 1] = s
            stars = signif_stars and bool((pv[okp_last] < 0.1).any())
            if stars:
                syms = []
                for v in pv.tolist():
                    if math.isnan(v):
                        syms.append("")
                    elif v <= 0.001:
                        syms.append("***")
                    elif v <= 0.01:
                        syms.append("**")
                    elif v <= 0.05:
                        syms.append("*")
                    elif v <= 0.1:
                        syms.append(".")
                    else:
                        syms.append(" ")
                cf = np.column_stack([cf, np.array(r_format_chr(syms), dtype=object)])
                cl = [*cl, ""]
    out = r_print_string_matrix(
        cf.tolist(), row_labels, cl, quote=False, right=True, width=width
    )
    if stars and signif_legend:
        extra = len(_SIGNIF_LEGEND.encode()) - len(_SIGNIF_LEGEND)
        out += r_cat(
            "---\nSignif. codes:  ", _SIGNIF_LEGEND, sep="", fill=width + 4 + extra
        )
    return out


def r_make_unique(names, sep: str = ".") -> list[str]:
    """``make.unique`` (unique.c's ``do_makeunique``): each later duplicate
    becomes ``name + sep + k``, ``k`` counting up from where that name's
    previous duplicate stopped to the first value not already in use."""
    names = list(names)
    ans = list(names)
    n = len(ans)
    if n > 1:
        first: dict[str, int] = {}
        used = set(names)
        cnts = [1] * n
        for i, s in enumerate(names):
            dp = first.setdefault(s, i)
            if dp == i:
                continue
            cnt = cnts[dp]
            cand = f"{s}{sep}{cnt}"
            while cnt < n:
                cand = f"{s}{sep}{cnt}"
                if cand not in used:
                    break
                cnt += 1
            ans[i] = cand
            used.add(cand)
            cnts[dp] = cnt + 1
    return ans


def r_make_names(names, unique: bool = False, allow_: bool = True) -> list[str]:
    """``make.names`` (character.c's ``do_makenames``): an ``X`` prefixed
    where the name does not start with a letter or with a dot not followed by
    a digit, every other character than a letter, digit, dot (or underscore
    when ``allow_``) made a dot, a dot appended to a reserved word; with
    ``unique``, ``make.unique`` over the names left unchanged first."""
    names = [str(s) for s in names]
    out = []
    for s in names:
        if not s:
            need = True
        elif s[0] == ".":
            need = len(s) > 1 and s[1].isdigit()
        else:
            need = not s[0].isalpha()
        tmp = "X" + s if need else s
        tmp = "".join(
            ch if ch == "." or (allow_ and ch == "_") or ch.isalnum() else "."
            for ch in tmp
        )
        if not r_is_valid_name(tmp):
            tmp += "."
        out.append(tmp)
    if unique:
        o = sorted(range(len(out)), key=lambda i: names[i] != out[i])
        made = r_make_unique([out[i] for i in o])
        for i, v in zip(o, made):
            out[i] = v
    return out

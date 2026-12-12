"""R's type coercion functions: ``as.numeric`` / ``as.integer`` /
``as.character`` / ``as.logical`` / ``as.Date``.

``as_numeric``, ``as_integer``, ``as_character`` and ``as_logical`` are
coerce.c's ``coerceVector`` element by element (``RealFromString``,
``IntegerFromReal``, ``StringFromReal``, ``LogicalFromString``, ...), on a
polars Series or expression too. ``as_Date`` is an alias for ``as_date``
(R uses a dot we can't spell in Python).
"""

from __future__ import annotations

import datetime
import math
import warnings

import numpy as np
import polars as pl

from .._rfma import _rfma
from .._rformat import NA_REAL, r_as_character_double, r_isna, r_string_from_real
from .._rlocale import iswspace

_DBL_MAX = 1.7976931348623157e308
_MAX_EXPONENT_PREFIX = 9999
# C's isspace, which R_strtod skips before a number
_ISSPACE = frozenset(" \t\n\v\f\r")


def _is_blank_string(s: str) -> bool:
    """util.c ``isBlankString`` in a UTF-8 locale: every character a wide
    space (R's ``iswspace``)."""
    return all(iswspace(c) for c in s)


def _digit(c: str) -> bool:
    return "0" <= c <= "9"


def _starts_ci(s: str, p: int, word: str) -> bool:
    """``strncasecmp(s + p, word, len(word)) == 0`` for an ASCII ``word``."""
    head = s[p : p + len(word)]
    return head.isascii() and head.lower() == word


def _pow_loop(k: int, base: float, divide: bool = False) -> float:
    """``for (n = k, fac = 1.0; n; n >>= 1, base *= base) if (n & 1) fac
    *= base;`` (``fac /= base`` when ``divide``)."""
    fac = 1.0
    while k:
        if k & 1:
            fac = fac / base if divide else fac * base
        k >>= 1
        base *= base
    return fac


def _exponent(s: str, p: int) -> tuple[int, int, int]:
    """An exponent's optional sign and digits from ``s[p]``: its value,
    the index after it, and its number of digits (R caps the value's
    growth at 9999)."""
    n = len(s)
    expsign = 1
    if p < n and s[p] == "-":
        expsign = -1
        p += 1
    elif p < n and s[p] == "+":
        p += 1
    e = ndig = 0
    while p < n and _digit(s[p]):
        e = e * 10 + (ord(s[p]) - 48) if e < _MAX_EXPONENT_PREFIX else e
        p += 1
        ndig += 1
    return expsign * e, p, ndig


def r_strtod(s: str) -> tuple[float, int]:
    """util.c ``R_strtod`` (``R_strtod5(str, &endp, '.', FALSE, FALSE)``)
    in double arithmetic, which is R's ``LDOUBLE`` on arm64: the number at
    the start of ``s`` (after C spaces; a sign; "NaN", "Inf", "infinity"
    in any case; hexadecimal with a binary exponent; decimal with a
    decimal one) and the index where it ends, 0 with NA where there is
    none."""
    n = len(s)
    p = 0
    while p < n and s[p] in _ISSPACE:
        p += 1
    sign = 1.0
    if p < n and s[p] in "+-":
        sign = -1.0 if s[p] == "-" else 1.0
        p += 1
    if _starts_ci(s, p, "nan"):
        return sign * math.nan, p + 3
    if _starts_ci(s, p, "infinity"):
        return sign * math.inf, p + 8
    if _starts_ci(s, p, "inf"):
        return sign * math.inf, p + 3
    ans = 0.0
    expn = 0
    if n - p > 2 and s[p] == "0" and s[p + 1] in "xX":
        exph = -1
        p += 2
        while p < n:
            c = s[p]
            if _digit(c):
                ans = _rfma(16.0, ans, float(ord(c) - 48))
            elif "a" <= c <= "f":
                ans = _rfma(16.0, ans, float(ord(c) - 87))
            elif "A" <= c <= "F":
                ans = _rfma(16.0, ans, float(ord(c) - 55))
            elif c == ".":
                exph = 0
                p += 1
                continue
            else:
                break
            if exph >= 0:
                exph += 4
            p += 1
        if p < n and s[p] in "pP":
            e, p, ndig = _exponent(s, p + 1)
            if ndig == 0:
                return NA_REAL, 0
            expn += e
        if ans != 0.0:
            if exph > 0:
                if expn - exph < -122:
                    ans /= _pow_loop(exph, 2.0)
                else:
                    expn -= exph
            if expn < 0:
                ans /= _pow_loop(-expn, 2.0)
            else:
                ans *= _pow_loop(expn, 2.0)
        return sign * ans, p
    ndigits = 0
    while p < n and _digit(s[p]):
        ans = _rfma(10.0, ans, float(ord(s[p]) - 48))
        p += 1
        ndigits += 1
    if p < n and s[p] == ".":
        p += 1
        while p < n and _digit(s[p]):
            ans = _rfma(10.0, ans, float(ord(s[p]) - 48))
            p += 1
            ndigits += 1
            expn -= 1
    if ndigits == 0:
        return NA_REAL, 0
    if p < n and s[p] in "eE":
        e, p, ndig = _exponent(s, p + 1)
        if ndig == 0:
            return NA_REAL, 0
        expn += e
    if expn + ndigits < -300:
        for _ in range(ndigits):
            ans /= 10.0
        expn += ndigits
    if expn < -307:
        ans *= _pow_loop(-expn, 10.0, divide=True)
    elif expn < 0:
        ans /= _pow_loop(-expn, 10.0)
    elif ans != 0.0:
        ans *= _pow_loop(expn, 10.0)
    if ans > _DBL_MAX:
        return (math.inf if sign > 0 else -math.inf), p
    return sign * ans, p


def real_from_string(s: str | None) -> tuple[float, bool]:
    """coerce.c ``RealFromString``: the number a whole string spells (blank
    space around it allowed), else NA; and whether the string was not NA,
    not blank and not a number (``WARN_NA``)."""
    if s is None or _is_blank_string(s):
        return NA_REAL, False
    v, end = r_strtod(s)
    if _is_blank_string(s[end:]):
        return v, False
    return NA_REAL, True


def _coercion_warning():
    warnings.warn("NAs introduced by coercion", RuntimeWarning, stacklevel=4)


def _to_reals(values) -> list:
    """Each value as a double: a string by ``real_from_string``, None as
    NA; R's warning once if any string was not a number."""
    out, warn = [], False
    for v in values:
        if isinstance(v, str):
            r, w = real_from_string(v)
            warn |= w
        else:
            r = NA_REAL if v is None else float(v)
        out.append(r)
    if warn:
        _coercion_warning()
    return out


def _as_numeric_series(x: pl.Series) -> pl.Series:
    if x.dtype in (pl.String, pl.Categorical, pl.Enum):
        out = _to_reals(x.cast(pl.String).to_list())
        return pl.Series(
            x.name, [None if r_isna(v) else v for v in out], dtype=pl.Float64
        )
    return x.cast(pl.Float64)


def as_numeric(x):
    """base's ``as.numeric``: ``x`` as doubles; a string read as coerce.c's
    ``RealFromString`` reads it (NA, with "NAs introduced by coercion",
    for one that is not a number)."""
    if isinstance(x, pl.Expr):
        return x.map_batches(_as_numeric_series, return_dtype=pl.Float64)
    if isinstance(x, pl.Series):
        return _as_numeric_series(x)
    a = np.asarray(x)
    if a.dtype.kind in "USO":
        return np.asarray(_to_reals(a.ravel().tolist()), dtype=float).reshape(a.shape)
    return a.astype(float)


_INT_MAX = 2147483647
_INT_MIN = -2147483648
_TRUE_NAMES = frozenset(("T", "True", "TRUE", "true"))
_FALSE_NAMES = frozenset(("F", "False", "FALSE", "false"))


def _c_values(values: list) -> list:
    """``c()``'s coercion of scalars to the highest of their types (logical
    < integer < double < anything else); ``None`` is NA in each."""
    rank = 0
    for v in values:
        if v is None or isinstance(v, (bool, np.bool_)):
            continue
        if isinstance(v, (int, np.integer)):
            rank = max(rank, 1)
        elif isinstance(v, (float, np.floating)):
            rank = max(rank, 2)
        else:
            return list(values)
    if rank == 2:
        return [None if v is None else float(v) for v in values]
    if rank == 1:
        return [None if v is None else int(v) for v in values]
    return list(values)


def _atomic_values(x) -> list | None:
    """The elements of ``x`` as an atomic vector (a list or object array
    combined as ``c()`` combines its elements); ``None`` for a
    ``pl.Series``, which each coercion reads by its dtype."""
    if x is None:
        return []
    if isinstance(x, pl.Series):
        return None
    if isinstance(x, (str, bool, int, float, np.generic, datetime.date)):
        return [x]
    if isinstance(x, (list, tuple)):
        return _c_values(list(x))
    a = np.asarray(x)
    if a.dtype.kind == "O":
        return _c_values(a.ravel().tolist())
    if a.dtype.kind == "M":
        unit = "D" if np.datetime_data(a.dtype)[0] == "D" else "us"
        return [
            None if np.isnat(v) else v.item()
            for v in a.astype(f"datetime64[{unit}]").ravel()
        ]
    return a.ravel().tolist()


def _is_scalar(x) -> bool:
    return isinstance(x, (str, bool, int, float, np.generic, datetime.date))


def _string_from_value(v):
    """One element of coerce.c's ``coerceToString``, ``None`` for NA:
    ``StringFromLogical``'s ``"TRUE"``/``"FALSE"``, ``StringFromInteger``'s
    decimal, printutils.c's ``StringFromReal`` (NA for ``NA_real_``, else
    15 significant digits with trailing zeros dropped, ``"NaN"``,
    ``"Inf"``), a date as ``as.character.Date``'s ``"%Y-%m-%d"``."""
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return None if r_isna(float(v)) else r_as_character_double(float(v))
    if isinstance(v, datetime.date) and not isinstance(v, datetime.datetime):
        return v.isoformat()
    raise TypeError(
        f"cannot coerce type '{type(v).__name__}' to vector of type 'character'"
    )


def _character_values(x) -> list:
    """``as.character(x)``'s elements, ``None`` for NA. A factor is its
    levels' labels; a polars datetime, time or duration is polars' text."""
    if isinstance(x, np.ndarray) and x.dtype.kind == "f":
        return r_string_from_real(x)
    if isinstance(x, pl.Series) and x.dtype.is_float():
        out = r_string_from_real(x.to_numpy())
        for i in np.flatnonzero(x.is_null().to_numpy()):
            out[i] = None
        return out
    vals = _atomic_values(x)
    if vals is not None:
        return [_string_from_value(v) for v in vals]
    dt = x.dtype
    if dt == pl.String:
        return x.to_list()
    if isinstance(dt, (pl.Categorical, pl.Enum)) or not (
        dt == pl.Boolean or dt == pl.Date or dt.is_numeric() or dt == pl.Null
    ):
        return x.cast(pl.String).to_list()
    return [_string_from_value(v) for v in x.to_list()]


def _vector_result(vals: list, dtype):
    """A numpy vector of ``vals``, an object array holding ``None`` where R
    has NA."""
    if any(v is None for v in vals):
        return np.array(vals, dtype=object)
    return np.array(vals, dtype=dtype)


def _as_character_series(x: pl.Series) -> pl.Series:
    return pl.Series(x.name, _character_values(x), dtype=pl.String)


def as_character(x):
    """base's ``as.character``: coerce.c's ``coerceToString`` (each double
    to 15 significant digits, ``"TRUE"``/``"FALSE"``, NA kept as ``None``),
    attributes and dimensions dropped. A scalar gives a string, a numpy
    vector a string array (an object array if any is NA)."""
    if isinstance(x, pl.Expr):
        return x.map_batches(_as_character_series, return_dtype=pl.String)
    if isinstance(x, pl.Series):
        return _as_character_series(x)
    vals = _character_values(x)
    if _is_scalar(x):
        return vals[0]
    return _vector_result(vals, str)


def _logical_from_value(v):
    """coerce.c's ``LogicalFromInteger``/``LogicalFromReal`` (NA for NaN,
    else nonzero) and ``LogicalFromString`` (``T``/``True``/``TRUE``/
    ``true`` and their false forms, else NA)."""
    if v is None or isinstance(v, (bool, np.bool_)):
        return None if v is None else bool(v)
    if isinstance(v, str):
        return True if v in _TRUE_NAMES else False if v in _FALSE_NAMES else None
    f = float(v)
    return None if math.isnan(f) else f != 0


def _logical_values(x) -> list:
    vals = _atomic_values(x)
    if vals is None:
        if isinstance(x.dtype, (pl.Categorical, pl.Enum)):
            x = x.cast(pl.String)
        vals = x.to_list()
    return [_logical_from_value(v) for v in vals]


def _as_logical_series(x: pl.Series) -> pl.Series:
    if x.dtype == pl.Boolean:
        return x
    return pl.Series(x.name, _logical_values(x), dtype=pl.Boolean)


def as_logical(x):
    """base's ``as.logical``: coerce.c's ``coerceToLogical`` (a number NA
    when NaN, else whether it is nonzero; a string ``TRUE`` for ``"T"``,
    ``"True"``, ``"TRUE"``, ``"true"``, ``FALSE`` for their false forms,
    else NA; a factor by its labels). NA is ``None``: a numpy vector holding
    one is an object array."""
    if isinstance(x, pl.Expr):
        return x.map_batches(_as_logical_series, return_dtype=pl.Boolean)
    if isinstance(x, pl.Series):
        return _as_logical_series(x)
    vals = _logical_values(x)
    if _is_scalar(x):
        return vals[0]
    return _vector_result(vals, bool)


def _integer_from_value(v) -> tuple[int | None, int]:
    """coerce.c's ``IntegerFromLogical``, ``IntegerFromReal`` and
    ``IntegerFromString``: the integer (truncated toward zero) and the
    warning bits (1: ``WARN_NA``, 2: ``WARN_INT_NA``)."""
    if v is None:
        return None, 0
    if isinstance(v, str):
        if _is_blank_string(v):
            return None, 0
        f, end = r_strtod(v)
        if not _is_blank_string(v[end:]):
            return None, 1
    else:
        f = float(v)
        if math.isnan(f):
            return None, 0
    if f >= _INT_MAX + 1.0 or f <= _INT_MIN:
        return None, 2
    if math.isnan(f):
        return 0, 0
    return int(f), 0


def _integer_values(x) -> list:
    vals = _atomic_values(x)
    if vals is None:
        if isinstance(x.dtype, (pl.Categorical, pl.Enum)):
            from .factor import levels

            code = {lev: i for i, lev in enumerate(levels(x), start=1)}
            vals = [None if v is None else code[v] for v in x.cast(pl.String).to_list()]
        else:
            vals = x.to_list()
    out, warn = [], 0
    for v in vals:
        r, w = _integer_from_value(v)
        out.append(r)
        warn |= w
    if warn & 1:
        warnings.warn("NAs introduced by coercion", RuntimeWarning, stacklevel=4)
    if warn & 2:
        warnings.warn(
            "NAs introduced by coercion to integer range", RuntimeWarning, stacklevel=4
        )
    return out


def _as_integer_series(x: pl.Series) -> pl.Series:
    return pl.Series(x.name, _integer_values(x), dtype=pl.Int64)


def as_integer(x):
    """base's ``as.integer``: coerce.c's ``coerceToInteger`` (a double
    truncated toward zero, NA for NaN, NA with "NAs introduced by coercion
    to integer range" outside R's 32-bit range; a string read as
    ``R_strtod`` reads it, NA with "NAs introduced by coercion" when it is
    not a number; a factor its level codes). NA is ``None``: a numpy vector
    holding one is an object array."""
    if isinstance(x, pl.Expr):
        return x.map_batches(_as_integer_series, return_dtype=pl.Int64)
    if isinstance(x, pl.Series):
        return _as_integer_series(x)
    vals = _integer_values(x)
    if _is_scalar(x):
        return vals[0]
    return _vector_result(vals, np.int64)


def as_bool2(x) -> bool:
    """coerce.c's ``asBool2``: ``asLogical2(x, checking = 1)`` (the first
    element's ``Logical*``, an error for a vector longer than one) and an
    error for NA."""
    vals = [x] if _is_scalar(x) else _logical_values(x) if x is not None else []
    if len(vals) > 1:
        raise ValueError(f"'length = {len(vals)}' in coercion to 'logical(1)'")
    v = _logical_from_value(vals[0]) if vals else None
    if v is None:
        raise ValueError("NA in coercion to boolean")
    return v


def as_date(x, format=None):
    """R/lubridate's ``as_date()`` — coerce strings to ``Date``.

    Works on polars expressions (typical use inside ``mutate()``) and on
    eager Series; both delegate to ``str.to_date``. Pass ``format=`` for
    a strptime pattern; omit for ISO-8601 auto-detect (matches
    lubridate's default).

    Examples
    --------
    >>> import hea
    >>> from hea import col
    >>> from hea.R import as_date
    >>> hea.DataFrame({"s": ["2024-01-15"]}).mutate(d=as_date(col("s")))  # doctest: +SKIP

    Already-``Date`` inputs pass through (cast to ``pl.Date``).
    Numeric / epoch-day input isn't supported here — use
    ``pl.from_epoch(x, time_unit='d')`` for that.
    """
    if isinstance(x, pl.Expr):
        return x.str.to_date(format=format)
    if isinstance(x, pl.Series):
        if x.dtype == pl.Date:
            return x
        if x.dtype == pl.Datetime:
            return x.dt.date()
        return x.str.to_date(format=format)
    return pl.Series(x).str.to_date(format=format)


as_Date = as_date

"""scales' number labels (label-number.R, label-percent.R,
label-currency.R): ``number()``, the formatter, and the ``label_*``
factories built on it, each returning a function of the breaks that gives
their labels (``None`` for a missing value)."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def _as_double(x) -> np.ndarray:
    """``x`` as doubles, ``None`` as NA (NaN)."""
    if x is None:
        return np.array([], dtype=float)
    if isinstance(x, str) or not isinstance(x, Iterable):
        x = [x]
    return np.array([math.nan if v is None else float(v) for v in x], dtype=float)


def _arg_match(value, values: tuple[str, ...], arg: str) -> str:
    """rlang's ``arg_match``: ``value`` one of ``values``; the whole
    vector of choices is its first."""
    if isinstance(value, (list, tuple)):
        if tuple(value) == values:
            return values[0]
        value = value[0] if len(value) == 1 else value
    if value in values:
        return value
    choices = ", ".join(f'"{v}"' for v in values[:-1]) + f', or "{values[-1]}"'
    raise ValueError(f'`{arg}` must be one of {choices}, not "{value}".')


def _unique(x: np.ndarray) -> np.ndarray:
    """R's ``unique``: first occurrences, in order."""
    out: list[float] = []
    seen_nan = False
    seen: set[float] = set()
    for v in x.tolist():
        if math.isnan(v):
            if not seen_nan:
                seen_nan = True
                out.append(v)
        elif v not in seen:
            seen.add(v)
            out.append(v)
    return np.array(out, dtype=float)


def precision(x) -> float:
    """scales' ``precision``: a power of ten, at most 1, a tenth of the
    smallest gap between the finite values (ten times that when every
    value's final digit at it is 0); 1 for fewer than two values or a gap
    under ``sqrt(.Machine$double.eps)``."""
    from ..._rpow import _r_mod, _r_pow_scalar
    from ...R.nmath import fround_vec

    x = _unique(_as_double(x))
    x = x[np.isfinite(x)]
    if x.size <= 1:
        return 1.0
    smallest_diff = float(np.min(np.diff(np.sort(x))))
    if smallest_diff < math.sqrt(np.finfo(float).eps):
        return 1.0
    prec = _r_pow_scalar(10.0, math.floor(math.log10(smallest_diff)) - 1)
    if np.all(_r_mod(fround_vec(x / prec, 0.0), 10.0) == 0):
        prec = prec * 10
    return min(prec, 1.0)


def _pretty_num(strs: list[str], big_mark: str, decimal_mark: str, trim: bool):
    """base's ``prettyNum`` of ``format``'s strings: ``big_mark`` after
    each three digits of an integer part with four or more (the reversed
    ``gsub("([0-9]{3})\\B", ...)``); without ``trim`` the strings padded
    to a common width when that widened any."""
    import re

    if big_mark == "":
        return strs
    rev_mark = big_mark[::-1]
    out = []
    for s in strs:
        before, sep, after = s.partition(decimal_mark)
        if re.search(r"[0-9]{4,}", before):
            before = re.sub(
                r"([0-9]{3})\B", lambda m: m.group(1) + rev_mark, before[::-1]
            )[::-1]
        out.append(before + sep + after)
    if not trim and any(len(a) != len(b) for a, b in zip(out, strs)):
        width = max(len(v) for v in out)
        out = [v.rjust(width) for v in out]
    return out


def _format(x: np.ndarray, big_mark: str, decimal_mark: str, trim: bool, nsmall: int):
    """``format(x, big.mark, decimal.mark, trim, nsmall, scientific =
    FALSE)``: ``formatReal`` at 7 digits and ``scipen = 100``, then
    ``prettyNum``."""
    from ..._rformat import r_format_num

    strs = r_format_num(x, digits=7, nsmall=int(nsmall), trim=trim, scipen=100)
    if decimal_mark != ".":
        strs = [s.replace(".", decimal_mark, 1) for s in strs]
    return _pretty_num(strs, big_mark, decimal_mark, trim)


def _recycle(v, n: int) -> list:
    vals = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
    return [vals[i % len(vals)] for i in range(n)]


def number(
    x,
    accuracy=None,
    scale=1,
    prefix="",
    suffix="",
    big_mark=None,
    decimal_mark=None,
    style_positive=None,
    style_negative=None,
    scale_cut=None,
    trim: bool = True,
) -> list:
    """scales' ``number``: ``x`` times ``scale``, rounded to ``accuracy``
    (``precision`` of the scaled values by default) and formatted with as
    many decimals, ``big_mark`` between thousands, ``prefix`` and
    ``suffix`` around and the sign styled; ``scale_cut`` (a dict of
    suffix to break) scales each value by the break below it."""
    from ...R.nmath import fround_vec

    x = _as_double(x)
    if x.size == 0:
        return []
    big_mark = " " if big_mark is None else big_mark
    decimal_mark = "." if decimal_mark is None else decimal_mark
    style_positive = _arg_match(
        "none" if style_positive is None else style_positive,
        ("none", "plus", "space"),
        "style_positive",
    )
    style_negative = _arg_match(
        "hyphen" if style_negative is None else style_negative,
        ("hyphen", "minus", "parens"),
        "style_negative",
    )
    if scale_cut is not None:
        scale, suffix, accuracy = _scale_cut(x, scale_cut, scale, accuracy, suffix)
    scale = np.asarray(scale, dtype=float)
    if accuracy is None:
        accuracy = precision(x * scale)
    accuracy = np.asarray(accuracy, dtype=float)
    unit = accuracy / scale
    x = fround_vec(x / unit, 0.0) * unit
    with np.errstate(divide="ignore"):
        nsmalls = -np.floor(np.log10(accuracy))
    nsmalls = np.broadcast_to(np.minimum(np.maximum(nsmalls, 0), 20), x.shape)
    sign = np.sign(x)
    sign[np.isnan(sign)] = 0
    x = np.abs(x)
    x_scaled = np.broadcast_to(scale * x, x.shape)
    ret = [""] * x.size
    for nsmall in _unique(nsmalls.astype(float)).tolist():
        idx = np.flatnonzero(nsmalls == nsmall)
        formatted = _format(x_scaled[idx], big_mark, decimal_mark, trim, nsmall)
        for i, s in zip(idx.tolist(), formatted):
            ret[i] = s
    prefixes = _recycle(prefix, x.size)
    suffixes = _recycle(suffix, x.size)
    ret = [f"{p}{r}{s}" for p, r, s in zip(prefixes, ret, suffixes)]
    for i, v in enumerate(x.tolist()):
        if math.isinf(v):
            ret[i] = "Inf"
    neg = {"hyphen": "-", "minus": "−"}
    for i, sg in enumerate(sign.tolist()):
        if sg < 0:
            ret[i] = (
                f"({ret[i]})"
                if style_negative == "parens"
                else neg[style_negative] + ret[i]
            )
        elif sg > 0 and style_positive != "none":
            ret[i] = ("+" if style_positive == "plus" else " ") + ret[i]
    return [None if math.isnan(v) else r for v, r in zip(x.tolist(), ret)]


def _scale_cut(x, breaks, scale=1, accuracy=None, suffix=""):
    """scales' ``scale_cut``: each value's suffix and scale from the break
    at or below its absolute scaled value (``breaks``: a dict of suffix to
    value, or ``(suffix, value)`` pairs when a suffix repeats, in any
    order; a suffix stands for its first break), a lower break taken when
    it divides the value exactly and is not a power of ten below; the
    accuracy ``precision`` within each scale."""
    from ..._rpow import _r_mod

    if isinstance(breaks, dict):
        items = list(breaks.items())
    elif isinstance(breaks, (list, tuple)) and all(
        isinstance(b, tuple) and len(b) == 2 for b in breaks
    ):
        items = list(breaks)
    else:
        raise ValueError("`scale_cut` must have names")
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for _, v in items):
        raise ValueError("`scale_cut` values must not be missing")
    order = sorted(range(len(items)), key=lambda i: items[i][1])
    names = [items[i][0] for i in order]
    vals = np.array([float(items[i][1]) for i in order])
    lookup = {}
    for nm, v in zip(names, vals.tolist()):
        if nm != "" and nm not in lookup:
            lookup[nm] = v
    scale = float(scale)
    ax = np.abs(x * scale)
    bounds = np.append(vals, math.inf)
    break_suffix = []
    for v in ax.tolist():
        if math.isnan(v):
            break_suffix.append("")
            continue
        k = int(np.searchsorted(bounds, v, side="right")) - 1
        break_suffix.append(names[k] if 0 <= k < len(names) else "")
    with np.errstate(all="ignore"):
        at = np.array([lookup.get(s, math.nan) for s in break_suffix])
        bad = _r_mod(x * scale / at, 1.0) != 0
        bad = bad & ~np.isnan(_r_mod(x * scale / at, 1.0))
    for i in np.flatnonzero(bad).tolist():
        pos = names.index(break_suffix[i]) - 1
        lower_name = names[pos] if pos >= 0 else None
        lower = vals[pos] if pos >= 0 else math.nan
        if lower == 0:
            lower = 1.0
        with np.errstate(all="ignore"):
            improved = float(_r_mod(x[i] * scale / lower, 1.0)) == 0
            power10 = (
                float(_r_mod(math.log10(lookup[break_suffix[i]] / lower), 1.0)) == 0
            )
        if improved and not power10 and lower_name is not None:
            break_suffix[i] = lower_name
    with np.errstate(divide="ignore"):
        break_scale = scale * (
            1 / np.array([lookup.get(s, math.nan) for s in break_suffix])
        )
    break_scale[np.isinf(break_scale) | np.isnan(break_scale)] = scale
    break_scale[(np.abs(x) == 0) | np.isnan(break_scale)] = 1.0
    suffixes = [f"{b}{s}" for b, s in zip(break_suffix, _recycle(suffix, x.size))]
    if accuracy is None:
        acc = np.empty(x.size)
        scaled = x * break_scale
        for g in _unique(break_scale).tolist():
            idx = break_scale == g
            acc[idx] = precision(scaled[idx])
        accuracy = acc
    return break_scale, suffixes, accuracy


def label_number(
    accuracy=None,
    scale=1,
    prefix="",
    suffix="",
    big_mark=None,
    decimal_mark=None,
    style_positive=None,
    style_negative=None,
    scale_cut=None,
    trim: bool = True,
):
    """scales' ``label_number``: :func:`number` with these settings."""

    def fmt(x):
        return number(
            x,
            accuracy=accuracy,
            scale=scale,
            prefix=prefix,
            suffix=suffix,
            big_mark=big_mark,
            decimal_mark=decimal_mark,
            style_positive=style_positive,
            style_negative=style_negative,
            scale_cut=scale_cut,
            trim=trim,
        )

    return fmt


number_format = label_number


def label_comma(
    accuracy=None,
    scale=1,
    prefix="",
    suffix="",
    big_mark=",",
    decimal_mark=".",
    trim: bool = True,
):
    """scales' ``label_comma``: :func:`label_number` with ``,`` between
    thousands."""
    return label_number(
        accuracy=accuracy,
        scale=scale,
        prefix=prefix,
        suffix=suffix,
        big_mark=big_mark,
        decimal_mark=decimal_mark,
        trim=trim,
    )


comma_format = label_comma


def comma(
    x,
    accuracy=None,
    scale=1,
    prefix="",
    suffix="",
    big_mark=",",
    decimal_mark=".",
    trim: bool = True,
) -> list:
    """scales' ``comma``: :func:`number` with ``,`` between thousands."""
    return number(
        x,
        accuracy=accuracy,
        scale=scale,
        prefix=prefix,
        suffix=suffix,
        big_mark=big_mark,
        decimal_mark=decimal_mark,
        trim=trim,
    )


def label_percent(
    accuracy=None,
    scale=100,
    prefix="",
    suffix="%",
    big_mark=None,
    decimal_mark=None,
    trim: bool = True,
):
    """scales' ``label_percent``: proportions as percentages."""
    return label_number(
        accuracy=accuracy,
        scale=scale,
        prefix=prefix,
        suffix=suffix,
        big_mark=big_mark,
        decimal_mark=decimal_mark,
        trim=trim,
    )


percent_format = label_percent


def percent(
    x,
    accuracy=None,
    scale=100,
    prefix="",
    suffix="%",
    big_mark=None,
    decimal_mark=None,
    trim: bool = True,
) -> list:
    """scales' ``percent``: proportions as percentages."""
    return number(
        x,
        accuracy=accuracy,
        scale=scale,
        prefix=prefix,
        suffix=suffix,
        big_mark=big_mark,
        decimal_mark=decimal_mark,
        trim=trim,
    )


def _needs_cents(x: np.ndarray, threshold: float) -> bool:
    """scales' ``needs_cents``: some value is fractional and none is
    above ``threshold``."""
    if np.all(np.isnan(x)):
        return False
    if np.nanmax(np.abs(x)) > threshold:
        return False
    ok = ~np.isnan(x)
    return not bool(np.all(x[ok] == np.floor(x[ok])))


def dollar(
    x,
    accuracy=None,
    scale=1,
    prefix=None,
    suffix=None,
    big_mark=None,
    decimal_mark=None,
    trim: bool = True,
    largest_with_cents=100000,
    style_negative=("hyphen", "minus", "parens"),
    scale_cut=None,
) -> list:
    """scales' ``dollar``: currency, with cents when some amount needs
    them and none is above ``largest_with_cents``."""
    prefix = "$" if prefix is None else prefix
    suffix = "" if suffix is None else suffix
    big_mark = "," if big_mark is None else big_mark
    decimal_mark = "." if decimal_mark is None else decimal_mark
    xs = _as_double(x)
    if xs.size == 0:
        return []
    if accuracy is None and scale_cut is None:
        accuracy = 0.01 if _needs_cents(xs * scale, largest_with_cents) else 1
    if big_mark == "," and decimal_mark == ",":
        big_mark = " "
    return number(
        xs,
        accuracy=accuracy,
        scale=scale,
        prefix=prefix,
        suffix=suffix,
        big_mark=big_mark,
        decimal_mark=decimal_mark,
        trim=trim,
        style_negative=style_negative,
        scale_cut=scale_cut,
    )


def dollar_format(
    accuracy=None,
    scale=1,
    prefix="$",
    suffix="",
    big_mark=",",
    decimal_mark=".",
    trim: bool = True,
    largest_with_cents=100000,
    style_negative=("hyphen", "minus", "parens"),
    scale_cut=None,
):
    """scales' ``dollar_format`` (``label_dollar``): :func:`dollar` with
    these settings."""

    def fmt(x):
        return dollar(
            x,
            accuracy=accuracy,
            scale=scale,
            prefix=prefix,
            suffix=suffix,
            big_mark=big_mark,
            decimal_mark=decimal_mark,
            trim=trim,
            largest_with_cents=largest_with_cents,
            style_negative=style_negative,
            scale_cut=scale_cut,
        )

    return fmt


label_dollar = dollar_format


def label_currency(
    accuracy=None,
    scale=1,
    prefix=None,
    suffix=None,
    big_mark=None,
    decimal_mark=None,
    trim: bool = True,
    largest_with_fractional=100000,
    style_negative=("hyphen", "minus", "parens"),
    scale_cut=None,
):
    """scales' ``label_currency``: :func:`dollar` with these settings, the
    currency's options (``$``, ``,``, ``.``) for those left unset."""

    def fmt(x):
        return dollar(
            x,
            accuracy=accuracy,
            scale=scale,
            prefix=prefix,
            suffix=suffix,
            big_mark=big_mark,
            decimal_mark=decimal_mark,
            trim=trim,
            largest_with_cents=largest_with_fractional,
            style_negative=style_negative,
            scale_cut=scale_cut,
        )

    return fmt


def cut_short_scale(space: bool = False) -> dict:
    """scales' ``cut_short_scale``: K, M, B and T as thousands, millions,
    billions and trillions."""
    out = {"": 0.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
    return {(f" {k}" if space else k): v for k, v in out.items()}


def cut_long_scale(space: bool = False) -> dict:
    """scales' ``cut_long_scale``: B and T as 10^12 and 10^18."""
    out = {"": 0.0, "K": 1e3, "M": 1e6, "B": 1e12, "T": 1e18}
    return {(f" {k}" if space else k): v for k, v in out.items()}


_SI_POWERS = (
    ("y", -24),
    ("z", -21),
    ("a", -18),
    ("f", -15),
    ("p", -12),
    ("n", -9),
    ("µ", -6),
    ("m", -3),
    ("", 0),
    ("k", 3),
    ("M", 6),
    ("G", 9),
    ("T", 12),
    ("P", 15),
    ("E", 18),
    ("Z", 21),
    ("Y", 24),
)


def cut_si(unit: str) -> list[tuple[str, float]]:
    """scales' ``cut_si(unit)``: the SI prefixes of ``unit``, as
    ``(suffix, break)`` pairs (the bare unit names both 0 and 1)."""
    from ..._rpow import _r_pow_scalar

    return [(f" {unit}", 0.0)] + [
        (f" {name}{unit}", _r_pow_scalar(10.0, power)) for name, power in _SI_POWERS
    ]

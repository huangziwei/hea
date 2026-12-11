"""R's colour specifications (grDevices ``colors.c``): a colour name, a
``#RRGGBB[AA]`` or ``#RGB[A]`` string, or an index into the palette, as an
R colour code ``0xAABBGGRR``.

Names are R's X11-derived table, matched ignoring case and blanks; they
differ from matplotlib's CSS names (R's ``"green"`` is ``#00FF00``, its
``"gray"`` ``#BEBEBE``).
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from ._dispatch import rs_fn
from ._rcolor_db import COLOR_DATABASE
from ._rfma import _rfma, _rfma_vec

# fully transparent white: R's NA colour and "transparent"
R_TRANWHITE = 0x00FFFFFF

# colors.c's DefaultPalette, R's palette("R4")
DEFAULT_PALETTE = (
    0xFF000000,
    0xFF6B53DF,
    0xFF4FD061,
    0xFFE69722,
    0xFFE5E228,
    0xFFBC0BCD,
    0xFF10C7F5,
    0xFF9E9E9E,
)


def _squeeze(s: str) -> str:
    """The key ``StrMatch`` compares on: lower case, blanks removed."""
    return s.replace(" ", "").lower()


_NAMES: dict[str, int] = {}
for _name, _code in COLOR_DATABASE:
    _NAMES.setdefault(_squeeze(_name), _code)

# grDevices' ``colors()``: the database's names as written
_COLOR_NAMES = frozenset(name for name, _ in COLOR_DATABASE)


def r_rgb(r: int, g: int, b: int, a: int = 255) -> int:
    """``R_RGBA``."""
    return (a << 24) | (b << 16) | (g << 8) | r


def _hexdigit(ch: str) -> int:
    if ch in "0123456789":
        return ord(ch) - 48
    if ch in "ABCDEF":
        return 10 + ord(ch) - 65
    if ch in "abcdef":
        return 10 + ord(ch) - 97
    raise ValueError("invalid hex digit in 'color' or 'lty'")


def rgb2col(s: str) -> int:
    """``rgb2col``: ``#RRGGBB``, ``#RRGGBBAA``, ``#RGB`` or ``#RGBA``."""
    if not s.startswith("#"):
        raise ValueError("invalid RGB specification")
    n = len(s)
    if n in (7, 9):
        r = 16 * _hexdigit(s[1]) + _hexdigit(s[2])
        g = 16 * _hexdigit(s[3]) + _hexdigit(s[4])
        b = 16 * _hexdigit(s[5]) + _hexdigit(s[6])
        a = 16 * _hexdigit(s[7]) + _hexdigit(s[8]) if n == 9 else 255
    elif n in (4, 5):
        r = 17 * _hexdigit(s[1])
        g = 17 * _hexdigit(s[2])
        b = 17 * _hexdigit(s[3])
        a = 17 * _hexdigit(s[4]) if n == 5 else 255
    else:
        raise ValueError("invalid RGB specification")
    return r_rgb(r, g, b, a)


def name2col(nm: str) -> int:
    """``name2col``: ``"NA"`` and ``"transparent"`` are transparent white,
    other names R's table's."""
    if nm in ("NA", "transparent"):
        return R_TRANWHITE
    code = _NAMES.get(_squeeze(nm))
    if code is None:
        raise ValueError(f"invalid color name '{nm}'")
    return code


def _strtod_int(s: str) -> int:
    """``(int) strtod(s, &ptr)`` for a string that must parse whole."""
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f'invalid color specification "{s}"') from None
    return int(v)


def str2col(s: str, bg: int = R_TRANWHITE) -> int:
    """``str2col``: ``#...`` strings, palette indices written as digits
    (``"0"`` the background), and names."""
    if s.startswith("#"):
        return rgb2col(s)
    if s[:1].isdigit():
        indx = _strtod_int(s)
        if indx == 0:
            return bg
        return DEFAULT_PALETTE[(indx - 1) % len(DEFAULT_PALETTE)]
    return name2col(s)


def col2code(x, bg: int = R_TRANWHITE) -> int:
    """``inRGBpar3`` of one value: a string by ``str2col``; NA (``None``,
    a non-finite number) transparent white; a number the palette entry
    it indexes, 0 the background."""
    if x is None:
        return R_TRANWHITE
    if isinstance(x, str):
        return str2col(x, bg)
    real = isinstance(x, numbers.Real) and not isinstance(x, numbers.Integral)
    if real and not math.isfinite(x):
        return R_TRANWHITE
    indx = int(x)
    if indx < 0:
        raise ValueError(f"numerical color values must be >= 0, found {indx}")
    if indx == 0:
        return bg
    return DEFAULT_PALETTE[(indx - 1) % len(DEFAULT_PALETTE)]


def code2rgba(code: int) -> tuple[int, int, int, int]:
    """A colour code's red, green, blue and alpha, 0 to 255."""
    return code & 255, (code >> 8) & 255, (code >> 16) & 255, (code >> 24) & 255


def code2hex(code: int) -> str:
    """``#RRGGBBAA`` of a colour code."""
    r, g, b, a = code2rgba(code)
    return f"#{r:02X}{g:02X}{b:02X}{a:02X}"


_HEX_BYTES = np.frombuffer(b"0123456789ABCDEF", dtype=np.uint8)


def _as_doubles(v) -> np.ndarray:
    """A component as doubles, ``None`` as NaN (R's NA)."""
    try:
        return np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    except TypeError:
        a = np.atleast_1d(np.asarray(v, dtype=object)).ravel()
        return np.array([np.nan if e is None else float(e) for e in a.tolist()])


def _first_bad(cols: list[np.ndarray], bad: list[np.ndarray]):
    """The component that raises first: the lowest index ``i``, then red,
    green, blue, alpha, as the C loop evaluates them."""
    hits = [np.flatnonzero(b) for b in bad]
    first = min(int(h[0]) for h in hits if h.size)
    k = next(k for k, h in enumerate(hits) if h.size and h[0] == first)
    return k, float(cols[k][first])


def rgb(red, green, blue, alpha=None, max_color_value: float = 1.0) -> list[str]:
    """grDevices ``rgb(red, green, blue, alpha, maxColorValue)`` (colors.c
    ``rgb``): the components recycled to the longest (none when any is
    empty), each in ``[0, maxColorValue]``, written ``#RRGGBB`` or, with
    ``alpha``, ``#RRGGBBAA`` in upper case. With ``maxColorValue = 255``
    the components are truncated to integers (``CheckColor``); otherwise
    they are divided by it (not at 1) and scaled by ``ScaleColor``,
    ``(unsigned int)(255*x + 0.5)`` fused as R's arm64 build contracts
    it."""
    mv = float(max_color_value)
    if not math.isfinite(mv) or mv == 0.0:
        raise ValueError("invalid value of 'maxColorValue'")
    comps = [_as_doubles(v) for v in (red, green, blue)]
    if alpha is not None:
        comps.append(_as_doubles(alpha))
    if min(c.size for c in comps) <= 0:
        return []
    l_max = max(c.size for c in comps)
    idx = np.arange(l_max)
    cols = [c[idx % c.size] for c in comps]
    what = ["color intensity"] * 3 + ["alpha level"]
    if mv == 255.0:
        na = [np.isnan(c) for c in cols]
        with np.errstate(invalid="ignore"):
            ints = [np.trunc(c) for c in cols]
            bad = [m | (v < 0) | (v > 255) for m, v in zip(na, ints)]
        if any(b.any() for b in bad):
            k, v = _first_bad(ints, bad)
            shown = "NA" if math.isnan(v) else str(int(v))
            raise ValueError(f"{what[k]} {shown}, not in 0:255")
        codes = [v.astype(np.intp) for v in ints]
    else:
        if mv != 1.0:
            cols = [c / mv for c in cols]
        with np.errstate(invalid="ignore"):
            bad = [~np.isfinite(c) | (c < 0.0) | (c > 1.0) for c in cols]
        if any(b.any() for b in bad):
            k, v = _first_bad(cols, bad)
            shown = "NA" if math.isnan(v) else f"{v:g}"
            raise ValueError(f"{what[k]} {shown}, not in [0,1]")
        codes = [np.asarray(_rfma_vec(255.0, c, 0.5)).astype(np.intp) for c in cols]
    hex_rs = rs_fn("rgb_hex")
    if hex_rs is not None:
        return hex_rs(*(np.ascontiguousarray(v, dtype=np.int64) for v in codes))
    width = 1 + 2 * len(codes)
    buf = np.empty((l_max, width), dtype=np.uint8)
    buf[:, 0] = ord("#")
    for k, v in enumerate(codes):
        buf[:, 1 + 2 * k] = _HEX_BYTES[(v >> 4) & 15]
        buf[:, 2 + 2 * k] = _HEX_BYTES[v & 15]
    return buf.view(f"S{width}").ravel().astype(f"U{width}").tolist()


def _scale_alpha(x: float) -> int:
    """colors.c ``ScaleAlpha``: ``(unsigned int)(255*x + 0.5)`` of an
    alpha in ``[0, 1]``, fused as R's arm64 build contracts it."""
    if math.isnan(x):
        raise ValueError("alpha level NA, not in [0,1]")
    if not math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError(f"alpha level {x:g}, not in [0,1]")
    return int(_rfma(255.0, x, 0.5))


def gray(level, alpha=None) -> list[str]:
    """grDevices ``gray(level, alpha)`` (colors.c ``gray``): ``#RRGGBB``
    in upper case with each channel ``(int)(255 * level + 0.5)``, fused as
    R's arm64 build contracts it, for each level in ``[0, 1]``; with
    ``alpha`` the levels and alphas recycled to the longer and written
    ``#RRGGBBAA`` (``ScaleAlpha``)."""
    lev = _as_doubles(level)
    if lev.size == 0:
        return []
    al = None if alpha is None else _as_doubles(alpha)
    n = lev.size if al is None else max(lev.size, al.size)
    out = []
    for i in range(n):
        v = float(lev[i % lev.size])
        if math.isnan(v) or v < 0 or v > 1:
            raise ValueError("invalid gray level, must be in [0,1].")
        g = int(_rfma(255.0, v, 0.5))
        if al is None:
            out.append(f"#{g:02X}{g:02X}{g:02X}")
        else:
            a = _scale_alpha(float(al[i % al.size]))
            out.append(f"#{g:02X}{g:02X}{g:02X}{a:02X}")
    return out


grey = gray

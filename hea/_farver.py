"""farver's ``decode_colour(to = "lab")`` and ``encode_colour(from =
"lab")``: R colours to CIELAB and back as farver's C++ (the ColorSpace
library, D65 white) computes them, the sums fused per architecture as the
build contracts them (:func:`hea._rfma._rfma`).
"""

from __future__ import annotations

import math

import numpy as np

from ._rcolor import DEFAULT_PALETTE, code2rgba, col2code
from ._rfma import _rfma, _rfma_vec

# farver's ``as_white_ref("D65")``: chromaticity (0.31271, 0.32902) as XYZ
_TMP = 100 / 0.32902
WHITE_D65 = (_TMP * 0.31271, 100.0, _TMP * (1 - (0.31271 + 0.32902)))

# farver's default palette names "0" to "8": transparent, then R4's
_PALETTE = (0x00FFFFFF,) + DEFAULT_PALETTE


def _lin(c: float) -> float:
    """``XyzConverter::ToColorSpace``'s companding of one channel."""
    c = c / 255.0
    return (math.pow((c + 0.055) / 1.055, 2.4) if c > 0.04045 else c / 12.92) * 100.0


def _lab_f(t: float) -> float:
    return math.cbrt(t) if t > 0.008856 else _rfma(7.787, t, 16.0 / 116.0)


def rgb_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    """``LabConverter::ToColorSpace`` of 0-255 channels."""
    r, g, b = _lin(r), _lin(g), _lin(b)
    x = _rfma(b, 0.1804375, _rfma(r, 0.4124564, g * 0.3575761))
    y = _rfma(b, 0.0721750, _rfma(r, 0.2126729, g * 0.7151522))
    z = _rfma(b, 0.9503041, _rfma(r, 0.0193339, g * 0.1191920))
    fx = _lab_f(x / WHITE_D65[0])
    fy = _lab_f(y / WHITE_D65[1])
    fz = _lab_f(z / WHITE_D65[2])
    return _rfma(116.0, fy, -16.0), 500 * (fx - fy), 200 * (fy - fz)


def _gamma(c: float) -> float:
    if c > 0.0031308:
        c = _rfma(1.055, math.pow(c, 1 / 2.4), -0.055)
    else:
        c = 12.92 * c
    return c * 255.0


def lab_to_rgb(lab_l: float, a: float, b: float) -> tuple[float, float, float]:
    """``Lab::Cap`` then ``LabConverter::ToColor``: 0-255 channels, not
    rounded or capped."""
    lab_l = 0.0 if lab_l < 0.0 else min(lab_l, 100.0)
    y = (lab_l + 16.0) / 116.0
    x = a / 500.0 + y
    z = y - b / 200.0
    x3, y3, z3 = x * x * x, y * y * y, z * z * z
    x = (x3 if x3 > 0.008856 else (x - 16.0 / 116.0) / 7.787) * WHITE_D65[0]
    y = (y3 if y3 > 0.008856 else (y - 16.0 / 116.0) / 7.787) * WHITE_D65[1]
    z = (z3 if z3 > 0.008856 else (z - 16.0 / 116.0) / 7.787) * WHITE_D65[2]
    x, y, z = x / 100.0, y / 100.0, z / 100.0
    r = _rfma(z, -0.4985314, _rfma(x, 3.2404542, y * -1.5371385))
    g = _rfma(z, 0.0415560, _rfma(x, -0.9692660, y * 1.8760108))
    bb = _rfma(z, 1.0572252, _rfma(x, 0.0556434, y * -0.2040259))
    return _gamma(r), _gamma(g), _gamma(bb)


def luv_to_rgb(lum: float, u: float, v: float) -> tuple[float, float, float]:
    """``LuvConverter::ToColor``: 0-255 channels, not rounded or capped."""
    wx, wy, wz = WHITE_D65
    if lum == 0.0:
        x = y = z = 0.0
    else:
        if lum > 8.0:
            y = (lum + 16) / 116
            y = y * (y * y)
        else:
            y = lum / (24389.0 / 27.0)
        tempr = _rfma(wz, 3.0, _rfma(wy, 15.0, wx))
        up = wx * 4 / tempr
        vp = wy * 9 / tempr
        l13 = lum * 13
        a = ((lum * 52) / _rfma(l13, up, u) - 1) * (1.0 / 3.0)
        b = y * -5
        x = _rfma(y, (lum * 39) / _rfma(l13, vp, v) - 5, -b) / (a + 1.0 / 3.0)
        z = _rfma(x, a, b)
        if math.isnan(z):
            x = y = z = 0.0
        else:
            x, y, z = x * 100, y * 100, z * 100
    x, y, z = x / 100.0, y / 100.0, z / 100.0
    r = _rfma(z, -0.4985314, _rfma(x, 3.2404542, y * -1.5371385))
    g = _rfma(z, 0.0415560, _rfma(x, -0.9692660, y * 1.8760108))
    bb = _rfma(z, 1.0572252, _rfma(x, 0.0556434, y * -0.2040259))
    return _gamma(r), _gamma(g), _gamma(bb)


def hcl_to_rgb(h: float, c: float, lum: float) -> tuple[float, float, float]:
    """``Hcl::Cap`` (hue to [0, 360], chroma at least 0, luminance to
    [0, 100]) then ``HclConverter::ToColor``: the polar coordinates as LUV,
    0-255 channels, not rounded or capped."""
    h = 0.0 if h < 0.0 else min(h, 360.0)
    c = max(c, 0.0)
    lum = 0.0 if lum < 0.0 else min(lum, 100.0)
    h = h * math.pi / 180
    return luv_to_rgb(lum, math.cos(h) * c, math.sin(h) * c)


def encode_hcl(hcl, alpha=None) -> list:
    """``encode_colour(hcl, alpha, from = "hcl")``: ``#RRGGBB`` per row of
    hue, chroma and luminance, as :func:`encode_lab` writes them; a row
    with a value that is not finite is ``None``."""
    hcl = np.asarray(hcl, dtype=float).reshape(-1, 3)
    ok = np.isfinite(hcl).all(axis=1)
    rgb = np.zeros(hcl.shape, dtype=float)
    for i in np.flatnonzero(ok):
        rgb[i] = hcl_to_rgb(*(float(v) for v in hcl[i]))
    return _encode(rgb, ok, alpha)


def _hex2int(ch: str) -> int:
    if ch not in "0123456789abcdefABCDEF":
        raise ValueError("Invalid hexadecimal digit")
    x = ord(ch)
    return (x & 0xF) + (x >> 6) + ((x >> 6) << 3)


def _decode_rgba(col: str) -> tuple[int, int, int, float]:
    """``decode_impl``'s parse of one colour string: ``#`` with 3, 4, 6 or
    8 hex digits, else a name looked up as ``prepare_code`` writes it (a
    leading integer is the palette entry it indexes)."""
    if col.startswith("#"):
        n = len(col)
        has_alpha = n in (9, 5)
        short = n < 7
        if not has_alpha and n not in (7, 4):
            raise ValueError(
                f"Malformed colour string `{col}`. Must contain either 3, 4, 6 or "
                "8 hex values"
            )
        h = _hex2int
        if short:
            r, g, b = (h(col[k]) * 16 + h(col[k]) for k in (1, 2, 3))
            a = (h(col[4]) * 16 + h(col[4])) / 255 if has_alpha else 1.0
        else:
            r, g, b = (h(col[k]) * 16 + h(col[k + 1]) for k in (1, 3, 5))
            a = (h(col[7]) * 16 + h(col[8])) / 255 if has_alpha else 1.0
        return r, g, b, a
    if col[:1].isdigit():
        digits = ""
        for ch in col:
            if not ch.isdigit():
                break
            digits += ch
        num = int(digits)
        code = _PALETTE[0] if num == 0 else _PALETTE[(num - 1) % 8 + 1]
    else:
        try:
            code = col2code(col.replace(" ", "").lower())
        except ValueError:
            raise ValueError(f"Unknown colour name: {col}") from None
    r, g, b, a = code2rgba(code)
    return r, g, b, 1.0 if a == 255 else 0.0


def decode_rgb(colours, na_value: str | None = "transparent") -> np.ndarray:
    """``decode_colour(colours, alpha = TRUE, to = "rgb", na_value)``: an
    ``(n, 4)`` array of red, green and blue (0 to 255) and alpha (0 to 1).
    NA (``None`` or ``"NA"``) is ``na_value``, a row of NaN when that is
    NA (``None``)."""
    out = np.empty((len(colours), 4), dtype=float)
    for i, col in enumerate(colours):
        if col is None or col == "NA":
            col = na_value
        out[i] = np.nan if col is None else _decode_rgba(col)
    return out


def decode_lab(colours, na_value: str = "transparent") -> np.ndarray:
    """``decode_colour(colours, alpha = TRUE, to = "lab", na_value)``: an
    ``(n, 4)`` array of L, a, b and alpha. NA (``None`` or ``"NA"``) is
    ``na_value``."""
    out = np.empty((len(colours), 4), dtype=float)
    for i, col in enumerate(colours):
        if col is None or col == "NA":
            col = na_value
        r, g, b, a = _decode_rgba(col)
        out[i, :3] = rgb_to_lab(float(r), float(g), float(b))
        out[i, 3] = a
    return out


def _gamma_vec(c: np.ndarray) -> np.ndarray:
    """:func:`_gamma` elementwise (numpy's ``power`` is libm's ``pow``)."""
    hi = c > 0.0031308
    out = 12.92 * c
    with np.errstate(invalid="ignore"):
        p = np.power(np.where(hi, c, 1.0), 1 / 2.4)
    out[hi] = _rfma_vec(1.055, p[hi], -0.055)
    return out * 255.0


def lab_to_rgb_vec(lab: np.ndarray) -> np.ndarray:
    """:func:`lab_to_rgb` of each row of an ``(n, 3)`` array of finite
    values."""
    lab_l = np.clip(lab[:, 0], 0.0, 100.0)
    y = (lab_l + 16.0) / 116.0
    x = lab[:, 1] / 500.0 + y
    z = y - lab[:, 2] / 200.0
    k = 16.0 / 116.0
    xyz = []
    for t, w in ((x, WHITE_D65[0]), (y, WHITE_D65[1]), (z, WHITE_D65[2])):
        t3 = t * t * t
        xyz.append(np.where(t3 > 0.008856, t3, (t - k) / 7.787) * w / 100.0)
    x, y, z = xyz
    r = _rfma_vec(z, -0.4985314, _rfma_vec(x, 3.2404542, y * -1.5371385))
    g = _rfma_vec(z, 0.0415560, _rfma_vec(x, -0.9692660, y * 1.8760108))
    b = _rfma_vec(z, 1.0572252, _rfma_vec(x, 0.0556434, y * -0.2040259))
    return np.column_stack([_gamma_vec(r), _gamma_vec(g), _gamma_vec(b)])


_HEXCH = np.frombuffer(b"0123456789ABCDEF", dtype=np.uint8)


def _channel(v: np.ndarray) -> np.ndarray:
    """``cap0255(double2int(v))``: ``double2int`` adds 1.5 * 2^52 and reads
    the low 32 bits as an int (farver's little-endian branch), so a value
    rounds half to even and one past 2^31 wraps, then 0 to 255."""
    t = np.asarray(v, dtype=np.float64) + 6755399441055744.0
    low = t.view(np.int64) & 0xFFFFFFFF
    low = np.where(low >= 1 << 31, low - (1 << 32), low)
    return np.clip(low, 0, 255).astype(np.intp)


def encode_lab(lab, alpha=None) -> list:
    """``encode_colour(lab, alpha, from = "lab")``: ``#RRGGBB`` per row,
    with ``AA`` from ``alpha`` (0 to 1) as farver writes it; a row with a
    missing value is ``None``.

    As ``encode_c`` does, a single ``alpha`` is appended to every colour
    (``FF`` too) unless it is NA or 1/255, and per-row alphas drop an
    opaque ``FF``."""
    lab = np.asarray(lab, dtype=float).reshape(-1, 3)
    ok = np.isfinite(lab).all(axis=1)
    rgb = np.zeros(lab.shape, dtype=float)
    rgb[ok] = lab_to_rgb_vec(lab[ok])
    return _encode(rgb, ok, alpha)


def encode_rgb(rgb, alpha=None) -> list:
    """``encode_colour(rgb, alpha, from = "rgb")`` of 0-255 channels, as
    :func:`encode_lab` writes them."""
    rgb = np.asarray(rgb, dtype=float).reshape(-1, 3)
    ok = np.isfinite(rgb).all(axis=1)
    return _encode(np.where(ok[:, None], rgb, 0.0), ok, alpha)


def _encode(rgb: np.ndarray, ok: np.ndarray, alpha) -> list:
    n = rgb.shape[0]
    if n == 0:
        return []
    width = 7
    num = None
    if alpha is not None:
        av = np.atleast_1d(np.asarray(alpha, dtype=float)) * 255
        if av.size == 1 and not (np.isnan(av[0]) or av[0] == 1):
            one = 255 if not np.isfinite(av[0]) else int(_channel(av)[0])
            num = np.full(n, one)
            width = 9
        elif av.size > 1:
            av = np.resize(av, n)
            num = np.where(np.isfinite(av), _channel(np.nan_to_num(av)), 0)
            # a per-row opaque alpha writes no AA
            num = np.where(num == 255, -1, num)
            width = 9
    chan = np.zeros((n, 3), dtype=np.intp)
    chan[ok] = _channel(rgb[ok])
    buf = np.zeros((n, width), dtype=np.uint8)
    buf[:, 0] = ord("#")
    for k in range(3):
        buf[:, 1 + 2 * k] = _HEXCH[chan[:, k] >> 4]
        buf[:, 2 + 2 * k] = _HEXCH[chan[:, k] & 15]
    if num is not None:
        has = num >= 0
        buf[has, 7] = _HEXCH[num[has] >> 4]
        buf[has, 8] = _HEXCH[num[has] & 15]
    out = buf.view(f"S{width}").ravel().astype(f"U{width}").astype(object)
    out[~ok] = None
    return out.tolist()

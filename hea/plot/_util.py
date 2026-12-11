"""Shared low-level helpers for the hea.plot package."""

from __future__ import annotations

import math
import numbers

import numpy as np
import polars as pl

# par("ps"): the point size the devices open with
PS = 12.0
# ``col = 0``: the device's background, opaque white
_DEVICE_BG = 0xFFFFFFFF


_LAST_AX = None


def _remember_ax(ax):
    """Record ``ax`` as the most recently used target. No-op on ``None``."""
    global _LAST_AX
    if ax is not None:
        _LAST_AX = ax


def resolve_ax(ax, *, figsize=None):
    """Return the target ``Axes`` for a single-panel base-graphics call.

    Cases, in order:

    1. ``ax`` was passed explicitly — record + return.
    2. A :func:`hea.plot.par` context is active and ``figsize`` is not
       set — pull the next cell from its grid. (``figsize`` only makes
       sense for a freshly-created figure, so it forces case 3 even
       inside ``par``.)
    3. Neither — create a fresh figure with ``plt.subplots(figsize=)``
       (R's "open a new device" default).

    In every case the returned ``Axes`` is stored as :data:`_LAST_AX` so
    later overlay calls (``abline``, ``points``, …) without an explicit
    ``ax=`` know where to draw.
    """
    if ax is not None:
        _remember_ax(ax)
        return ax
    from .par import _current_par

    p = _current_par()
    if p is not None and figsize is None:
        ax = p.next_cell()
    else:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=figsize)
    _remember_ax(ax)
    return ax


def resolve_overlay_ax(ax, fname: str):
    """Target axes for an overlay (``abline``, ``points``, …).

    Returns ``ax`` if given, otherwise the most recently drawn hea axes
    (set by :func:`resolve_ax`). Raises a clear error if neither — that
    case is "annotate without a plot" which has no sensible default.
    """
    if ax is not None:
        return ax
    if _LAST_AX is not None:
        return _LAST_AX
    raise ValueError(
        f"{fname}(): no ax= and no previous hea plot to attach to. "
        f"Call a primary plotter (plot, hist, …) first or pass ax=."
    )


def to_float(x):
    if isinstance(x, pl.Series):
        return x.cast(pl.Float64).to_numpy()
    return np.asarray(x, dtype=float)


def to_value_series(x, fname: str) -> pl.Series:
    """Coerce a 1-D-ish argument into a ``pl.Series`` for base-graphics
    plotters that expect a single numeric vector.

    Shapes accepted:

    * ``pl.Series`` (incl. ``hea.Series``) — returned as-is.
    * ``pl.DataFrame`` carrying the hea ``_ts_meta`` marker (set by
      :func:`hea.R.ts` or :func:`hea.data` for R-side ``ts`` datasets) —
      return the ``value`` column. Mirrors R's S3 dispatch on the ``ts``
      class.
    * ``pl.DataFrame`` with exactly one column — return that column.
    * 1-D ``ndarray`` / ``list`` / etc. — wrapped in an unnamed
      ``pl.Series``.

    Anything else raises ``TypeError`` — same strictness as R, which
    rejects ``hist(read.csv(...))`` with ``'x' must be numeric``.
    """
    if isinstance(x, pl.Series):
        return x
    if isinstance(x, pl.DataFrame):
        if getattr(x, "_ts_meta", None) is not None:
            return x["value"]
        if x.width == 1:
            return x[x.columns[0]]
        raise TypeError(
            f"{fname}(): cannot histogram a DataFrame with columns "
            f"{x.columns}; pass a Series (e.g. df['x'])."
        )
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise TypeError(f"{fname}(): expected a 1-D vector, got ndim={arr.ndim}.")
    return pl.Series(arr)


# GraphicsEngine.h's LTY_* patterns, a dash length per 4 bits from the
# lowest; engine.c's table of names, ``blank`` the 0th
LTY_BLANK = -1
_LTY_TABLE = (
    ("blank", LTY_BLANK),
    ("solid", 0),
    ("dashed", 4 + (4 << 4)),
    ("dotted", 1 + (3 << 4)),
    ("dotdash", 1 + (3 << 4) + (4 << 8) + (3 << 12)),
    ("longdash", 7 + (3 << 4)),
    ("twodash", 2 + (2 << 4) + (6 << 8) + (2 << 12)),
)
_LTY_NAMES = dict(_LTY_TABLE)


def lty_pattern(lty) -> int:
    """engine.c's ``GE_LTYpar``: a name; else a string of 2, 4, 6 or 8
    nonzero hex digits, the first the lowest 4 bits; else a number, 0
    blank and ``n > 0`` the ``(n - 1) %% 6 + 1``-th name."""
    if isinstance(lty, str):
        if lty in _LTY_NAMES:
            return _LTY_NAMES[lty]
        if len(lty) < 2 or len(lty) > 8 or len(lty) % 2 == 1:
            raise ValueError("invalid line type: must be length 2, 4, 6 or 8")
        code = 0
        for shift, ch in enumerate(lty):
            if ch not in "0123456789ABCDEFabcdef":
                raise ValueError("invalid hex digit in 'color' or 'lty'")
            digit = int(ch, 16)
            if digit == 0:
                raise ValueError("invalid line type: zeroes are not allowed")
            code |= digit << (4 * shift)
        return code
    if isinstance(lty, bool) or lty is None:
        raise ValueError("invalid line type")
    rcode = float(lty)
    if not np.isfinite(rcode) or rcode < 0:
        raise ValueError("invalid line type")
    code = int(rcode)
    if code > 0:
        code = (code - 1) % (len(_LTY_TABLE) - 1) + 1
    return _LTY_TABLE[code][1]


# grid's ``lineend``/``linejoin`` as matplotlib's cap and join styles
CAPSTYLE = {"butt": "butt", "round": "round", "square": "projecting"}
JOINSTYLE = {"round": "round", "mitre": "miter", "bevel": "bevel"}


def lty_style(lty, lw: float, lend: str = "butt"):
    """The matplotlib linestyle that dashes a line ``lw`` points wide as R's
    pdf device dashes ``lty`` (devPS.c ``PDFSetLineTexture``): each hex
    digit ``d`` times ``lw``, an "on" length ``d - 1`` and an "off" length
    ``d + 1`` unless the line end is butt (the caps cover the difference),
    solid when every length is at most 0.01 point. matplotlib scales a
    dash list by the line width (``lines.scale_dashes``), so the lengths
    are given per point of width then."""
    import matplotlib as mpl

    if lty is None:
        return "solid"
    code = lty_pattern(lty)
    if code == LTY_BLANK:
        return "None"
    digits = []
    while len(digits) < 8 and code & 15:
        digits.append(code & 15)
        code >>= 4
    if not digits:
        return "solid"
    a = 0.0 if lend == "butt" else 1.0
    n = len(digits)
    dash = []
    for i, d in enumerate(digits):
        if i % 2:
            v = lw * (d + a)
        else:
            v = lw * (1.0 if (n == 1 and d == 1) else d - a)
        dash.append(max(v, 0.0))
    if all(v <= 0.01 for v in dash):
        return "solid"
    if mpl.rcParams["lines.scale_dashes"] and lw > 0:
        dash = [v / lw for v in dash]
    return (0, tuple(dash))


def r_lty(lty):
    """R lty (1 solid, 2 dashed, 3 dotted, 4 dotdash, 5 longdash, 6 twodash)
    or matplotlib string → matplotlib linestyle."""
    if lty is None:
        return "-"
    if isinstance(lty, str):
        return lty
    return {
        1: "-",
        2: "--",
        3: ":",
        4: "-.",
        5: (0, (10, 3)),
        6: (0, (5, 1, 1, 1)),
    }.get(int(lty), "-")


def _values(v) -> list:
    """An R vector argument as a list of values: a factor its level
    numbers, a Series its values, a scalar one value."""
    if isinstance(v, pl.Series):
        if v.dtype in (pl.Enum, pl.Categorical):
            return [None if c is None else c + 1 for c in v.to_physical().to_list()]
        return v.to_list()
    if v is None or isinstance(v, (str, numbers.Number)):
        return [v]
    return np.asarray(v, dtype=object).ravel().tolist()


def fixup_col(col, dflt: int = 0) -> np.ndarray:
    """``FixupCol`` (plot.c) as RGBA rows on [0, 1]: each value as
    ``inRGBpar3`` reads it (a name, ``#RRGGBB[AA]``, a palette index, 0 the
    device background, NA transparent), a factor by its level number;
    ``dflt`` when there is none."""
    from .._rcolor import code2rgba, col2code

    vals = [] if col is None else _values(col)
    codes = [col2code(v, _DEVICE_BG) for v in vals] if vals else [dflt]
    return np.array([code2rgba(c) for c in codes], dtype=float) / 255.0


def r_col(col) -> tuple:
    """One R colour as an RGBA tuple: ``col[1]`` of ``FixupCol``."""
    return tuple(fixup_col(col, 0)[0])


def _as_character(v) -> str | None:
    """``as.character`` of one value, as far as its first character."""
    if v is None or isinstance(v, str):
        return v
    f = float(v)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    return repr(int(f)) if f == int(f) else repr(f)


def fixup_pch(pch, dflt: int = 1) -> list:
    """``FixupPch`` (plot.c): numbers truncated (NA when not finite), a
    string its first character (``GEstring_to_pch``: negative beyond ASCII,
    NA for ``""`` or NA); a list holding a string is ``c()``'s character
    vector, its numbers their ``as.character``; ``dflt`` when there is
    none. A factor is not a plotting symbol."""
    if isinstance(pch, pl.Series) and pch.dtype in (pl.Enum, pl.Categorical):
        raise ValueError("invalid plotting symbol")
    vals = [] if pch is None else _values(pch)
    if not vals:
        return [dflt]
    if any(isinstance(v, str) for v in vals):
        vals = [_as_character(v) for v in vals]
    out: list = []
    for v in vals:
        if v is None:
            out.append(None)
        elif isinstance(v, str):
            c = ord(v[0]) if v else None
            out.append(None if c is None else (-c if c > 127 else c))
        elif isinstance(v, bool):
            raise ValueError("only NA allowed in logical plotting symbol")
        elif isinstance(v, numbers.Integral):
            out.append(int(v))
        else:
            f = float(v)
            out.append(int(f) if math.isfinite(f) else None)
    return out


def _fixup_num(v, dflt: float) -> np.ndarray:
    """The values as doubles (NA for a missing one), ``dflt`` when there
    are none."""
    vals = [] if v is None else _values(v)
    if not vals:
        return np.array([dflt], dtype=float)
    return np.array([np.nan if u is None else float(u) for u in vals])


def fixup_cex(cex, dflt: float = 1.0) -> np.ndarray:
    """``FixupCex`` (plot.c): NA where a value is not finite or not
    positive."""
    v = _fixup_num(cex, dflt)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(v) & (v > 0), v, np.nan)


def fixup_lwd(lwd, dflt: float = 1.0) -> np.ndarray:
    """``FixupLwd`` (plot.c): NA where a value is negative."""
    v = _fixup_num(lwd, dflt)
    with np.errstate(invalid="ignore"):
        return np.where(v < 0, np.nan, v)


def fixup_lty(lty) -> list:
    """``FixupLty`` (plot.c): the line types, ``par("lty")`` (solid) when
    there are none."""
    vals = [] if lty is None else _values(lty)
    return vals or ["solid"]


def line_kw(col, lty="solid", lwd=1.0) -> dict:
    """matplotlib's ``Line2D`` arguments for a line R draws in one colour
    (RGBA on [0, 1]), ``lty`` and ``lwd``, with ``par()``'s round ends and
    joins: the width ``lwd`` / 96 inch, dashed as the pdf device dashes
    (:func:`lty_style`)."""
    from ..ggplot._util import lwd_points

    width = lwd_points(lwd)
    return {
        "color": tuple(col),
        "linewidth": width,
        "linestyle": lty_style("solid" if lty is None else lty, width, "round"),
        "solid_capstyle": "round",
        "dash_capstyle": "round",
        "solid_joinstyle": "round",
        "dash_joinstyle": "round",
    }


def _collection_kw(kw: dict) -> dict:
    """:func:`line_kw` for a ``LineCollection``."""
    return {
        "colors": [kw["color"]],
        "linewidths": kw["linewidth"],
        "linestyles": kw["linestyle"],
        "capstyle": kw["solid_capstyle"],
        "joinstyle": kw["solid_joinstyle"],
    }


# GConvertYUnits(0.5, CHARS, INCHES): half the device's character height,
# 1.2 * ps points, at par("cex") 1
_GAP_INCHES = 0.5 * 1.2 * PS / 72.0


def _gapped_lines():
    """The ``LineCollection`` of ``type = "b"``/``"c"``, made on first use."""
    from matplotlib.collections import LineCollection

    class GappedLines(LineCollection):
        """``C_plotXY``'s ``"b"``/``"c"`` lines: between consecutive
        finite points, each end pulled in by 0.1 inch, drawn where that
        leaves less than half the segment out; set in device space at each
        draw."""

        def __init__(self, xy, **kw):
            super().__init__([], **kw)
            self._xy = xy

        def draw(self, renderer):
            ax = self.axes
            pts = ax.transData.transform(self._xy)
            d = _GAP_INCHES * self.figure.dpi
            segs = []
            for i in range(1, len(pts)):
                (x0, y0), (x1, y1) = pts[i - 1], pts[i]
                if not np.all(np.isfinite([x0, y0, x1, y1])):
                    continue
                h = math.hypot(x1 - x0, y1 - y0)
                if d < 0.5 * h:
                    f = d / h
                    segs.append(
                        [
                            (x0 + f * (x1 - x0), y0 + f * (y1 - y0)),
                            (x1 + f * (x0 - x1), y1 + f * (y0 - y1)),
                        ]
                    )
            inv = ax.transData.inverted()
            self.set_segments([inv.transform(np.asarray(sg)) for sg in segs])
            super().draw(renderer)

    return GappedLines


_DBL_EPSILON = float(np.finfo(float).eps)
_DBL_MIN = float(np.finfo(float).tiny)
_DBL_MAX = float(np.finfo(float).max)


def gscale(lo: float, hi: float, axis: int, log: bool = False) -> tuple:
    """``GScale`` (graphics.c) for the default axis style ``"r"``: the
    plot region's range (``par("usr")``, data units) for the limits
    ``lo``, ``hi`` of ``axis`` (1 x, 2 y), 4% wider on each side; a zero
    range widened by 40% of its value (to -1, 1 at 0), one within 16
    ulps by 1%; on a log axis in log10 units, kept off 0 and +Inf."""
    import warnings

    min_o, max_o = lo, hi
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = float(np.log10(lo))
            hi = float(np.log10(hi))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        warnings.warn(
            f"nonfinite axis={axis} limits [GScale({lo:g},{hi:g},..); "
            f"log={'TRUE' if log else 'FALSE'}] -- corrected now",
            UserWarning,
            stacklevel=3,
        )
        if not math.isfinite(lo):
            lo = -0.45 * _DBL_MAX
        if not math.isfinite(hi):
            hi = 0.45 * _DBL_MAX
    temp = max(abs(hi), abs(lo))
    if temp == 0:
        lo, hi = -1.0, 1.0
    else:
        tf = temp * 16 * _DBL_EPSILON
        if tf == 0:
            tf = _DBL_MIN
        if abs(hi - lo) < tf:
            temp *= 0.4 if lo == hi else 1e-2
            lo -= temp
            hi += temp
    temp = 0.04 * (hi - lo)
    lo -= temp
    hi += temp
    if not log:
        return lo, hi
    usr0 = 10.0**lo
    if usr0 == 0.0:
        usr0 = min(min_o, 1.01 * _DBL_MIN)
    usr1 = max(max_o, 0.99 * _DBL_MAX) if hi >= 308.25 else 10.0**hi
    return usr0, usr1


def plot_window(ax, xlim, ylim, log: str = "") -> None:
    """``plot.window`` (``C_plot_window``, plot.c): the axes' log scales
    and the ranges :func:`gscale` makes of ``xlim`` and ``ylim``, fixed so
    that overlays do not move them."""
    for i, ch in enumerate(log):
        if ch not in "xy":
            raise ValueError(f'invalid "log={log[i:]}" specification')
    lims = []
    for name, lim in (("xlim", xlim), ("ylim", ylim)):
        v = np.asarray(lim, dtype=float).ravel()
        if v.size != 2:
            raise ValueError(f"invalid '{name}' value")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"need finite '{name}' values")
        lims.append((float(v[0]), float(v[1])))
    xlog, ylog = "x" in log, "y" in log
    if (xlog and min(lims[0]) < 0) or (ylog and min(lims[1]) < 0):
        raise ValueError("Logarithmic axis must have positive limits")
    usr_x = gscale(*lims[0], 1, xlog)
    usr_y = gscale(*lims[1], 2, ylog)
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    ax.set_xlim(*usr_x)
    ax.set_ylim(*usr_y)


def xy_coords_log(x: np.ndarray, y: np.ndarray, log: str) -> tuple:
    """``xy.coords``' log step: the values ``<= 0`` on a log axis made NA,
    with ``warnLogCoords``' warning."""
    import warnings

    out = []
    for coord, v in (("x", x), ("y", y)):
        if coord in log:
            with np.errstate(invalid="ignore"):
                bad = (v <= 0) & ~np.isnan(v)
            n = int(bad.sum())
            if n:
                warnings.warn(
                    f"{n} {coord} value{'' if n == 1 else 's'} <= 0 omitted "
                    "from logarithmic plot",
                    UserWarning,
                    stacklevel=3,
                )
                v = np.where(bad, np.nan, v)
        out.append(v)
    return out[0], out[1]


def finite_range(v: np.ndarray) -> tuple:
    """``range(v[is.finite(v)])``; ``(Inf, -Inf)`` when nothing is finite."""
    f = v[np.isfinite(v)]
    if f.size == 0:
        return math.inf, -math.inf
    return float(f.min()), float(f.max())


def plot_xy(
    ax, x, y, *, type="p", pch=None, lty=None, col=None, bg=None, cex=None, lwd=None
):
    """``plot.xy`` (``C_plotXY``, plot.c) in ``col[1]``, ``lty[1]`` and
    ``lwd[1]``: ``"l"`` and ``"o"`` join the points in their order, broken
    at a non-finite one; ``"b"`` and ``"c"`` the same with a gap at each
    point; ``"s"`` steps across then up, ``"S"`` up then across; ``"h"``
    draws a line from 0 (the bottom of a log axis) to each point in that
    point's ``col``; then
    :func:`draw_points` draws the points of ``"p"``, ``"b"`` and ``"o"``.
    The axes' data limits take in the finite points."""
    if not (isinstance(type, str) and len(type) == 1):
        raise ValueError("invalid plot type")
    if type not in "plbcosShn":
        raise ValueError(f"invalid plot type '{type}'")
    xa = np.atleast_1d(to_float(x))
    ya = np.atleast_1d(to_float(y))
    if len(xa) != len(ya):
        raise ValueError("'x' and 'y' lengths differ in plot.xy()")
    cols = fixup_col("black" if col is None else col, 0)
    lwds = fixup_lwd(lwd, 1.0)
    lw0 = float(lwds[0]) if math.isfinite(lwds[0]) else 1.0
    ltys = fixup_lty(lty)
    lt0 = ltys[0] if ltys[0] is not None else "solid"
    ok = np.isfinite(xa) & np.isfinite(ya)
    xs = np.where(ok, xa, np.nan)
    ys = np.where(ok, ya, np.nan)
    kw = line_kw(cols[0], lt0, lw0)
    if type in "lo":
        ax.plot(xs, ys, **kw)
    elif type in "bc":
        coll = _gapped_lines()(np.column_stack([xs, ys]), **_collection_kw(kw))
        ax.add_collection(coll, autolim=False)
    elif type in "sS":
        ax.plot(xs, ys, drawstyle="steps-post" if type == "s" else "steps-pre", **kw)
    elif type == "h":
        base = min(ax.get_ylim()) if ax.get_yscale() == "log" else 0.0
        for i in np.flatnonzero(ok):
            c = cols[i % len(cols)]
            if c[3] > 0:
                ax.plot([xa[i], xa[i]], [base, ya[i]], **line_kw(c, lt0, lw0))
    if ok.any():
        ax.update_datalim(np.column_stack([xa[ok], ya[ok]]))
        ax.autoscale_view()
    if type in "pbo":
        return draw_points(ax, xa, ya, pch=pch, cex=cex, col=col, bg=bg, lwd=lwd)
    return None


def draw_points(ax, x, y, *, pch=None, cex=None, col=None, bg=None, lwd=None):
    """``plot.xy``'s points (``C_plotXY``): ``pch``, ``cex``, ``col``, ``bg``
    and ``lwd`` recycled over the points (defaults ``par()``'s 1, 1,
    ``"black"``, NA and 1); a point is drawn where x and y are finite, its
    ``cex`` is finite and positive, its ``pch`` is not NA, and its ``col``
    and ``bg`` are not both transparent; a vector ``lwd`` sets the width
    at each drawn point where it is finite and keeps it otherwise. ``GESymbol`` draws it at the symbol size
    ``GSTR_0``, ``0.6 * ps * cex`` points on a device whose character
    height is ``1.2 * ps``, its border ``lwd`` wide; a character ``pch`` is
    text at ``ps * cex``, ``"."`` a square of 0.01 inch times ``cex``, at
    least 1 point. One collection draws the symbols in order."""
    from matplotlib.collections import PathCollection
    from matplotlib.transforms import Affine2D, IdentityTransform

    from ..ggplot._glyph import _rect, marker_size, pch_char, pch_glyph, pch_kind
    from ..ggplot._util import lwd_points

    xa = np.atleast_1d(to_float(x))
    ya = np.atleast_1d(to_float(y))
    n = len(xa)
    pchs = fixup_pch(pch, 1)
    cexs = fixup_cex(cex, 1.0)
    cols = fixup_col("black" if col is None else col, 0)
    bgs = fixup_col(bg, 0x00FFFFFF)
    lwds = fixup_lwd(lwd, 1.0)
    cur_lwd = lwds[0] if math.isfinite(lwds[0]) else 1.0
    none = np.zeros(4)
    paths, sizes, face, edge, widths, keep, chars = [], [], [], [], [], [], []
    unit: dict = {}
    for i in range(n):
        if not (math.isfinite(xa[i]) and math.isfinite(ya[i])):
            continue
        c = float(cexs[i % len(cexs)])
        p = pchs[i % len(pchs)]
        if not math.isfinite(c) or p is None:
            continue
        colr = cols[i % len(cols)]
        bgr = bgs[i % len(bgs)]
        if colr[3] == 0 and bgr[3] == 0:
            continue
        if len(lwds) > 1 and math.isfinite(lwds[i % len(lwds)]):
            cur_lwd = float(lwds[i % len(lwds)])
        kind = pch_kind(p)
        if kind == "none":
            continue
        if kind == "char":
            chars.append((i, pch_char(p), PS * c, colr))
            continue
        if kind == "dot":
            half = max(c * 0.36, 0.5)
            paths.append(_rect(0.5, 0.5))
            sizes.append((2 * half) ** 2)
            face.append(colr)
            edge.append(none)
            widths.append(0.0)
            keep.append(i)
            continue
        path, paint = pch_glyph(p)
        if p not in unit:
            rescale = float(np.max(np.abs(path.vertices)))
            unit[p] = path.transformed(Affine2D().scale(0.5 / rescale))
        paths.append(unit[p])
        ms = float(marker_size(path, 0.6 * PS * c))
        sizes.append(ms * ms)
        w = lwd_points(cur_lwd)
        if paint == "open":
            face.append(none)
            edge.append(colr)
            widths.append(w)
        elif paint == "solid":
            face.append(colr)
            edge.append(none)
            widths.append(0.0)
        elif paint == "both":
            face.append(colr)
            edge.append(colr)
            widths.append(w)
        else:
            face.append(bgr)
            edge.append(colr)
            widths.append(w)
        keep.append(i)
    coll = None
    if keep:
        offsets = np.column_stack([xa[keep], ya[keep]])
        coll = PathCollection(
            paths,
            sizes=np.asarray(sizes),
            offsets=offsets,
            offset_transform=ax.transData,
            facecolors=np.asarray(face),
            edgecolors=np.asarray(edge),
            linewidths=np.asarray(widths),
        )
        coll.set_transform(IdentityTransform())
        ax.add_collection(coll, autolim=True)
        ax.update_datalim(offsets)
        ax.autoscale_view()
    for i, ch, size, colr in chars:
        ax.text(
            xa[i],
            ya[i],
            ch,
            fontsize=size,
            color=tuple(colr),
            ha="center",
            va="center",
        )
    return coll

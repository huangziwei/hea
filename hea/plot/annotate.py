"""Annotation/overlay calls — layered onto an existing ``Axes`` via ``ax=``.

Annotation surface (from the Faraway inventory):
    abline    — straight lines: from a fit, (a, b), or h=/v=
    points    — scatter overlay
    lines     — line overlay; accepts (x, y) or formula + data
    legend    — corner-anchored labels
    segments  — arbitrary line segments
    qqline    — quartile-anchored Q-Q reference (paired with qqnorm)
"""

from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import polars as pl

from .._rquantile import r_quantile
from ..formula import parse
from ..R import nmath as _nmath
from ._util import (
    fixup_col,
    fixup_lty,
    fixup_lwd,
    line_kw,
    plot_xy,
    resolve_overlay_ax,
    to_float,
    to_value_series,
)
from .formula_eval import eval_side


def _is_lm_like(obj) -> bool:
    return hasattr(obj, "_bhat_arr") and hasattr(obj, "column_names")


def _model_ab(model) -> tuple[float, float]:
    """``abline``'s line of a fitted model: its first two coefficients,
    the intercept and the slope (warning when there are more); with no
    intercept, 0 and the first coefficient."""
    coefa = np.asarray(model._bhat_arr, dtype=float).ravel()
    p = len(coefa)
    if p > 2:
        warnings.warn(
            f"only using the first two of {p} regression coefficients",
            UserWarning,
            stacklevel=3,
        )
    if "(Intercept)" not in list(model.column_names):
        return 0.0, float(coefa[0])
    return float(coefa[0]), float(coefa[1]) if p >= 2 else 0.0


def _abline_ab(ax, aa: float, bb: float, untf: bool, kw: dict) -> None:
    """``C_abline``'s ``a + b x`` from the left of the plot region to the
    right (on a log x axis ``a + b log10(x)``, ``10^`` of it on a log y
    axis), or on log axes with ``untf`` the curve ``a + b x`` through 101
    points (equal ratios on a log x axis) where it is positive on them."""
    from .._rfma import _rfma

    xlog = ax.get_xscale() == "log"
    ylog = ax.get_yscale() == "log"
    x = list(ax.get_xlim())
    if untf and (xlog or ylog):
        ns = 100
        xx = np.empty(ns + 1)
        if xlog:
            x_f = x[1] / np.finfo(float).max
            xx[0] = x[0] = max(x[0], 1.01 * x_f)
            x_f = (x[1] / x[0]) ** (1.0 / ns)
            for i in range(1, ns):
                xx[i] = xx[i - 1] * x_f
        else:
            xstep = (x[1] - x[0]) / ns
            for i in range(ns):
                xx[i] = x[0] + i * xstep
        xx[ns] = x[1]
        yy = aa + xx * bb
        lstart, lstop = 0, ns
        if xlog:
            while lstart < ns + 1 and xx[lstart] <= 0:
                lstart += 1
            while lstop > 0 and xx[lstop] <= 0:
                lstop -= 1
        if ylog:
            while lstart < ns + 1 and yy[lstart] <= 0:
                lstart += 1
            while lstop > 0 and yy[lstop] <= 0:
                lstop -= 1
        if lstop - lstart + 1 > 0:
            sl = slice(lstart, lstop + 1)
            ax.plot(xx[sl], yy[sl], scalex=False, scaley=False, **kw)
        return
    y = [_rfma(math.log10(v) if xlog else v, bb, aa) for v in x]
    if ylog:
        y = [10.0**v for v in y]
    ax.plot(x, y, scalex=False, scaley=False, **kw)


def abline(
    a=None,
    b=None,
    h=None,
    v=None,
    reg=None,
    coef=None,
    untf: bool = False,
    *,
    col=None,
    lty=None,
    lwd=None,
    ax=None,
):
    """``abline`` (graphics) and ``C_abline`` (plot.c): the line ``a + b x``
    across the plot region, then a horizontal line at each ``h`` and a
    vertical line at each ``v``, ``col``, ``lty`` and ``lwd`` recycled over
    the lines in that order (``par()``'s black, solid and 1 by default).

    ``a`` (or ``reg``) may be a fitted model, drawn by its first two
    coefficients (its slope alone, through 0, when it has no intercept),
    or ``[intercept, slope]`` when ``b`` is not given; ``coef`` is
    ``[intercept, slope]`` and overrides both. A line with a non-finite
    ``lwd`` is not drawn; a non-finite ``h`` or ``v`` is skipped."""
    ax = resolve_overlay_ax(ax, "abline")
    if reg is not None:
        if a is not None:
            warnings.warn("'a' is overridden by 'reg'", UserWarning, stacklevel=2)
        a = reg
    if _is_lm_like(a):
        a, b = _model_ab(a)
    if coef is not None:
        if a is not None:
            warnings.warn(
                "'a' and 'b' are overridden by 'coef'", UserWarning, stacklevel=2
            )
        c = np.asarray(coef, dtype=float).ravel()
        a, b = float(c[0]), float(c[1])
    cols = fixup_col("black" if col is None else col, 0x00FFFFFF)
    ltys = fixup_lty(lty)
    lwds = fixup_lwd(lwd, 1.0)

    def kw(k: int) -> dict | None:
        w = float(lwds[k % len(lwds)])
        if not math.isfinite(w):
            return None
        lt = ltys[k % len(ltys)]
        return line_kw(cols[k % len(cols)], "solid" if lt is None else lt, w)

    nlines = 0
    if a is not None:
        if b is None:
            av = np.asarray(a, dtype=float).ravel()
            if av.size != 2:
                raise ValueError("invalid a=, b= specification")
            aa, bb = float(av[0]), float(av[1])
        else:
            aa = float(np.asarray(a, dtype=float).ravel()[0])
            bb = float(np.asarray(b, dtype=float).ravel()[0])
        if not (math.isfinite(aa) and math.isfinite(bb)):
            raise ValueError("'a' and 'b' must be finite")
        k = kw(0)
        if k is not None:
            _abline_ab(ax, aa, bb, untf, k)
        nlines += 1
    for vals, draw in ((h, ax.axhline), (v, ax.axvline)):
        if vals is None:
            continue
        for val in np.atleast_1d(np.asarray(vals, dtype=float)).ravel():
            k = kw(nlines)
            if math.isfinite(val) and k is not None:
                draw(float(val), **k)
            nlines += 1
    return ax


def points(x, y, *, ax=None, type="p", pch=None, cex=None, col=None, bg=None, lwd=None):
    """``points.default``: ``plot.xy`` of the points on an existing axes."""
    ax = resolve_overlay_ax(ax, "points")
    plot_xy(ax, x, y, type=type, pch=pch, cex=cex, col=col, bg=bg, lwd=lwd)
    return ax


def lines(
    *args,
    ax=None,
    data: pl.DataFrame | None = None,
    lty=None,
    col="black",
    type: str = "l",
    lwd=None,
    pch=None,
    **_kwargs,
):
    """``lines.default``: ``plot.xy`` of the points, in their order, on an
    existing axes.

    Forms:
        lines(x, y)
        lines(d)                       — ``d.x`` and ``d.y`` (a density)
        lines("y ~ x", data=df)        — formula form, mirrors R
    """
    ax = resolve_overlay_ax(ax, "lines")
    if not args:
        raise TypeError("lines(): need either (x, y) or (formula, data=)")

    a0 = args[0]
    if isinstance(a0, str):
        if data is None and len(args) >= 2 and isinstance(args[1], pl.DataFrame):
            data = args[1]
        if data is None:
            raise ValueError("lines(formula): `data=` is required")
        f = parse(a0)
        if f.lhs is None:
            raise ValueError("lines(formula): need LHS ~ RHS")
        caller = inspect.currentframe().f_back
        env = {**caller.f_globals, **caller.f_locals}
        ya, _ = eval_side(f.lhs, data, env)
        xa, _ = eval_side(f.rhs, data, env)
        x = to_float(xa)
        y = to_float(ya)
    elif len(args) >= 2:
        x = to_float(args[0])
        y = to_float(args[1])
    elif hasattr(a0, "x") and hasattr(a0, "y"):
        x = to_float(a0.x)
        y = to_float(a0.y)
    else:
        raise TypeError("lines(x, y): need both x and y")

    plot_xy(ax, x, y, type=type, pch=pch, lty=lty, col=col, lwd=lwd)
    return ax


_R_LOC = {
    "topright": "upper right",
    "topleft": "upper left",
    "bottomright": "lower right",
    "bottomleft": "lower left",
    "top": "upper center",
    "bottom": "lower center",
    "left": "center left",
    "right": "center right",
    "center": "center",
}


def legend(
    *args,
    ax=None,
    legend=None,
    pch=None,
    lty=None,
    col=None,
    bg=None,
    lwd=None,
    **kwargs,
):
    """Add a legend to ``ax``.

    Forms:
        legend("topright", legend=["a", "b"], pch=[1, 2])
        legend(x, y, legend=["a", "b"], lty=[1, 2])

    Each key is the ``pch`` glyph ``points`` draws (``GESymbol`` at
    ``par("ps")``, painted in ``col`` and ``bg``; a character as text) and
    the ``lty`` line, both recycled over the labels. Numeric ``x, y`` is the
    legend's top-left corner in data coordinates, as R places it;
    matplotlib's location strings ("upper right" etc.) and R's keywords
    ("topright") both work.
    """
    from matplotlib.lines import Line2D

    from ..ggplot._glyph import marker_size, pch_glyph, pch_kind
    from ._util import PS, fixup_pch

    ax = resolve_overlay_ax(ax, "legend")
    if legend is None:
        raise TypeError("legend(): `legend=` (the labels list) is required")
    labels = list(legend)
    n = len(labels)
    pchs = fixup_pch(pch, 1) if pch is not None else [None]
    ltys = list(lty) if isinstance(lty, (list, tuple)) else [lty]
    cols = fixup_col("black" if col is None else col, 0)
    bgs = fixup_col(bg, 0x00FFFFFF)
    lwds = fixup_lwd(lwd, 1.0)

    handles = []
    for i in range(n):
        colr = tuple(cols[i % len(cols)])
        p = pchs[i % len(pchs)]
        lt = ltys[i % len(ltys)]
        w = lwds[i % len(lwds)]
        kw = line_kw(colr, "blank" if lt is None else lt, w if np.isfinite(w) else 1.0)
        kw["marker"] = ""
        kind = None if p is None else pch_kind(p)
        if kind in ("char", "dot"):
            from ..ggplot._glyph import pch_char

            ch = "." if kind == "dot" else pch_char(p)
            kw.update(marker=f"${ch}$", markersize=PS, markeredgewidth=0.0)
        if kind == "symbol":
            path, paint = pch_glyph(p)
            bgr = tuple(bgs[i % len(bgs)])
            face = {"open": "none", "solid": colr, "both": colr, "fill": bgr}[paint]
            kw.update(
                marker=path,
                markersize=float(marker_size(path, 0.6 * PS)),
                markerfacecolor=face,
                markeredgecolor="none" if paint == "solid" else colr,
                markeredgewidth=0.0 if paint == "solid" else kw["linewidth"],
            )
        handles.append(Line2D([0], [0], label=labels[i], **kw))

    loc = None
    if args:
        first = args[0]
        if isinstance(first, str):
            loc = _R_LOC.get(first, first)
        elif len(args) >= 2:
            kwargs.setdefault("bbox_to_anchor", (float(args[0]), float(args[1])))
            kwargs.setdefault("bbox_transform", ax.transData)
            kwargs.setdefault("borderaxespad", 0.0)
            loc = "upper left"
    ax.legend(handles=handles, labels=labels, loc=loc, **kwargs)
    return ax


def segments(x0, y0, x1=None, y1=None, *, col=None, lty=None, lwd=None, ax=None):
    """``segments`` (``C_segments``, plot.c): a line from each ``(x0,
    y0)`` to ``(x1, y1)`` (by default ``x0`` and ``y0``), the four recycled
    to the longest; ``col``, ``lty`` and ``lwd`` recycled over the
    segments (``par()``'s black, solid and 1 by default), a segment with a
    non-finite end or a transparent colour not drawn."""
    ax = resolve_overlay_ax(ax, "segments")
    x0a = np.atleast_1d(to_float(x0))
    y0a = np.atleast_1d(to_float(y0))
    x1a = x0a if x1 is None else np.atleast_1d(to_float(x1))
    y1a = y0a if y1 is None else np.atleast_1d(to_float(y1))
    n = max(x0a.size, y0a.size, x1a.size, y1a.size)
    if min(x0a.size, y0a.size, x1a.size, y1a.size) == 0:
        n = 0
    cols = fixup_col("black" if col is None else col, 0x00FFFFFF)
    ltys = fixup_lty(lty)
    lwds = fixup_lwd(lwd, 1.0)
    for i in range(n):
        xs = (x0a[i % x0a.size], x1a[i % x1a.size])
        ys = (y0a[i % y0a.size], y1a[i % y1a.size])
        if not np.all(np.isfinite(xs + ys)):
            continue
        c = cols[i % len(cols)]
        if c[3] > 0:
            lt = ltys[i % len(ltys)]
            w = float(lwds[i % len(lwds)])
            ax.plot(
                xs,
                ys,
                scalex=False,
                scaley=False,
                **line_kw(c, "solid" if lt is None else lt, w),
            )
    return ax


def rug(
    x,
    *,
    ticksize: float = 0.03,
    side: str | int = 1,
    lwd: float = 0.5,
    col=None,
    quiet: bool = False,
    ax=None,
):
    """``rug`` (graphics): a tick ``ticksize`` of the plot region long,
    pointing in, at each finite ``x`` along ``side`` (1 bottom, 2 left, 3
    top, 4 right; the names also accepted), ``lwd`` wide in ``col``
    (``par("fg")``, black); unless ``quiet``, R's warning when a value
    lies outside the plot region."""
    ax = resolve_overlay_ax(ax, "rug")
    names = {"bottom": 1, "left": 2, "top": 3, "right": 4}
    side = names.get(side, side)
    if side not in (1, 2, 3, 4):
        raise ValueError("invalid axis number")
    s = to_value_series(x, "rug")
    vals = s.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    vals = vals[np.isfinite(vals)]
    lim = ax.get_xlim() if side % 2 == 1 else ax.get_ylim()
    lo, hi = min(lim), max(lim)
    if not quiet and np.any((vals < lo) | (vals > hi)):
        warnings.warn("some values will be clipped", UserWarning, stacklevel=2)
    kw = line_kw(fixup_col("black" if col is None else col, 0)[0], "solid", lwd)
    if side % 2 == 1:
        base = 0.0 if side == 1 else 1.0
        tip = base + ticksize if side == 1 else base - ticksize
        trans = ax.get_xaxis_transform()
        for v in vals:
            ax.plot([v, v], [base, tip], transform=trans, **kw)
    else:
        base = 0.0 if side == 2 else 1.0
        tip = base + ticksize if side == 2 else base - ticksize
        trans = ax.get_yaxis_transform()
        for v in vals:
            ax.plot([base, tip], [v, v], transform=trans, **kw)
    return ax


def qqline(
    y,
    *,
    datax: bool = False,
    distribution=None,
    probs=(0.25, 0.75),
    qtype: int = 7,
    col=None,
    lty=None,
    lwd=None,
    ax=None,
):
    """``qqline`` (stats): the line through the ``probs`` quantiles of
    ``y`` (type ``qtype``, NAs dropped) against ``distribution`` at
    ``probs`` (``qnorm`` by default), ``abline(int, slope, ...)``; with
    ``datax`` the data on the x axis."""
    if len(probs) != 2:
        raise ValueError("length(probs) == 2 is not TRUE")
    if distribution is not None and not callable(distribution):
        raise ValueError("is.function(distribution) is not TRUE")
    vals = to_float(y).ravel()
    vals = vals[~np.isnan(vals)]
    yq = np.asarray(r_quantile(vals, list(probs), type=qtype), dtype=float)
    p = np.asarray(probs, dtype=float)
    xq = np.asarray(
        _nmath.qnorm5_vec(p) if distribution is None else distribution(p), dtype=float
    )
    if datax:
        slope = (xq[1] - xq[0]) / (yq[1] - yq[0])
        intercept = xq[0] - slope * yq[0]
    else:
        slope = (yq[1] - yq[0]) / (xq[1] - xq[0])
        intercept = yq[0] - slope * xq[0]
    return abline(intercept, slope, col=col, lty=lty, lwd=lwd, ax=ax)

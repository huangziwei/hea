"""Scatter renderer — covers ``num ~ num``, ``plot(x, y)``, ``plot(vec)``."""

from __future__ import annotations

import numpy as np

from ._util import (
    finite_range,
    plot_window,
    plot_xy,
    resolve_ax,
    to_float,
    xy_coords_log,
)


def scatter(
    x,
    y,
    *,
    ax=None,
    xlab: str | None = None,
    ylab: str | None = None,
    main: str | None = None,
    pch=None,
    cex: float | None = None,
    type: str = "p",
    xlim=None,
    ylim=None,
    log: str | None = None,
    col=None,
    bg=None,
    lty=None,
    lwd=None,
):
    """``plot.default`` — used by formula ``num~num``, two-vector, and
    single-vec dispatch: ``xy.coords`` (a value ``<= 0`` on a ``log`` axis,
    any of "", "x", "y", "xy", dropped with R's warning), ``plot.window``
    over ``xlim`` and ``ylim`` (the range of the finite values when not
    given), then ``plot.xy`` of the points (``type`` one of R's ``"p"``,
    ``"l"``, ``"b"``, ``"c"``, ``"o"``, ``"h"``, ``"s"``, ``"S"``, ``"n"``).
    ``pch``/``col`` accept a polars Series/Enum (a factor by its level
    numbers) or a scalar/array."""
    ax = resolve_ax(ax)
    log = log or ""

    xa = np.atleast_1d(to_float(x))
    ya = np.atleast_1d(to_float(y))
    if len(xa) != len(ya):
        raise ValueError("'x' and 'y' lengths differ")
    xa, ya = xy_coords_log(xa, ya, log)
    plot_window(
        ax,
        finite_range(xa) if xlim is None else xlim,
        finite_range(ya) if ylim is None else ylim,
        log,
    )
    plot_xy(ax, xa, ya, type=type, pch=pch, lty=lty, col=col, bg=bg, cex=cex, lwd=lwd)

    if xlab is not None:
        ax.set_xlabel(xlab)
    if ylab is not None:
        ax.set_ylabel(ylab)
    if main is not None:
        ax.set_title(main)
    return ax

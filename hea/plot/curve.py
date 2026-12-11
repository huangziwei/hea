"""Function plotter — port of R's ``graphics::curve``."""

from __future__ import annotations

import numpy as np

from . import _util
from ._util import resolve_ax, resolve_overlay_ax


def curve(
    f,
    from_: float | None = None,
    to: float | None = None,
    *,
    n: int = 101,
    add: bool = False,
    type: str = "l",
    xname: str = "x",
    xlab: str | None = None,
    ylab: str | None = None,
    log: str | None = None,
    xlim=None,
    main: str | None = None,
    col=None,
    lty=None,
    lwd=None,
    ax=None,
):
    """``curve`` (graphics): ``f`` at ``n`` points from ``from_`` to ``to``
    (``seq.int``; on a log x axis ``exp`` of ``seq.int`` of the logs),
    drawn by ``plot`` with ``type``, ``xlab`` (``xname`` by default) and
    ``ylab``, or with ``add`` by ``lines`` on the current plot.

    A missing end comes from ``xlim``, else, when adding, from the current
    plot's x range (``par("usr")`` less the 4% margin of ``xaxs = "r"``:
    ``extendrange(usr, f = -1/27)``), else from 0 and 1. ``f`` is a
    callable, R's expression in ``x``; a named function labels the y axis
    ``name(x)`` as R deparses ``curve(sin)``. ``from_`` has a trailing
    underscore because ``from`` is a Python keyword.
    """
    import math
    import warnings

    from .._rmath1 import r_exp
    from .._rpow import _r_pow_scalar
    from ..R.vector import _length_out, _seq_int_length_out
    from .annotate import lines
    from .scatter import scatter

    if add and ax is None and _util._LAST_AX is None:
        warnings.warn(
            "'add' will be ignored as there is no existing plot",
            UserWarning,
            stacklevel=2,
        )
        add = False
    target = resolve_overlay_ax(ax, "curve") if add else None
    if ylab is None:
        name = getattr(f, "__name__", None)
        if name and name != "<lambda>":
            ylab = f"{name}({xname})"
    if from_ is None or to is None:
        if xlim is not None:
            xl = [float(v) for v in xlim]
        elif add:
            xlog = target.get_xscale() == "log"
            pu = [float(v) for v in target.get_xlim()]
            if xlog:
                pu = [math.log10(v) for v in pu]
            lo, hi = min(pu), max(pu)
            d = hi - lo
            xl = [lo + (1 / 27) * d, hi + (-(1 / 27)) * d]
            if xlog:
                xl = [_r_pow_scalar(10.0, v) for v in xl]
        else:
            xl = [0.0, 1.0]
        if from_ is None:
            from_ = xl[0]
        if to is None:
            to = xl[1]
    if log:
        lg = log
    elif add and target.get_xscale() == "log":
        lg = "x"
    else:
        lg = ""
    if "x" in lg:
        if from_ <= 0 or to <= 0:
            raise ValueError("'from' and 'to' must be > 0 with log=\"x\"")
        x = r_exp(_seq_int_length_out(math.log(from_), math.log(to), _length_out(n)))
    else:
        x = _seq_int_length_out(float(from_), float(to), _length_out(n))
    y = np.atleast_1d(np.asarray(f(x), dtype=float))
    if y.size != x.size:
        raise ValueError("'expr' did not evaluate to an object of length 'n'")
    if add:
        return lines(x, y, type=type, col=col, lty=lty, lwd=lwd, ax=target)
    return scatter(
        x,
        y,
        type=type,
        xlab=xname if xlab is None else xlab,
        ylab=ylab,
        xlim=xlim,
        log=lg,
        main=main,
        col=col,
        lty=lty,
        lwd=lwd,
        ax=resolve_ax(ax),
    )

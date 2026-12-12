"""``density`` and ``plot.density`` for base graphics.

:func:`density` is stats' ``density.default``
(:func:`hea.R.kernel_density.density`) of a vector, a one-column frame or
a ``ts`` (its values); the result's ``.plot()``, or ``plot(d)``, is
:func:`plot_density`. Pass the result to :func:`hea.plot.lines` to draw the
curve onto a histogram.
"""

from __future__ import annotations

import re

from .._rformat import r_formatC
from ..R.kernel_density import Density
from ..R.kernel_density import density as _density
from ._util import to_value_series

_Density = Density


def density(x, *args, **kwargs) -> Density:
    """``density(x, ...)``: :func:`hea.R.kernel_density.density` of ``x``
    taken as a vector, ``data_name`` the Series' name. Missing values are
    dropped unless ``na_rm=False``, where they raise as in R."""
    s = to_value_series(x, "density")
    kwargs.setdefault("data_name", s.name or "x")
    return _density(s, *args, **kwargs)


def plot_density(
    d: Density,
    *,
    ax=None,
    main: str | None = None,
    xlab: str | None = None,
    ylab: str = "Density",
    type: str = "l",
    zero_line: bool = True,
    **kwargs,
):
    """``plot.density``: ``plot.default`` of the curve, ``xlab`` ``N = <n>
    Bandwidth = <formatC(bw)>`` and ``main`` the deparsed call without
    ``.default``; then, with ``zero_line``, ``abline(h = 0, lwd = 0.25, col
    = "gray")``. Other keywords go to ``plot.default``."""
    from .annotate import abline
    from .scatter import scatter

    if xlab is None:
        xlab = f"N = {d.n}   Bandwidth = {r_formatC([d.bw])[0]}"
    if main is None:
        main = "\n".join(re.sub(r"[.]default", "", line, count=1) for line in d.call)
    ax = scatter(
        d.x, d.y, ax=ax, main=main or None, xlab=xlab, ylab=ylab, type=type, **kwargs
    )
    if zero_line:
        abline(h=0, lwd=0.25, col="gray", ax=ax)
    return ax

"""``stat_function()`` / ``geom_function()`` — ``fun`` drawn as a curve
(ggplot2's stat-function.R and geom-function.R).

StatFunction evaluates ``fun`` on an evenly spaced grid of ``n`` points
over ``xlim``, else over the x scale's ``dimension()``, per group of the
layer's data; with no data of its own the layer takes the plot's, or one
row when the plot has none (``ensure_nonempty_data``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from .stat import Stat


def seq_length_out(frm: float, to: float, n: int) -> np.ndarray:
    """base's ``seq(from, to, length.out = n)`` of doubles (seq.default):
    the ends as given and ``from + seq_len(n - 2) * ((to - from) / (n -
    1))`` between, R's vector arithmetic (a multiply, then an add);
    ``from`` repeated when the ends are equal; ``from/4`` and ``to/4``
    scaled back by 4 when ``to - from`` overflows."""
    frm, to, n = float(frm), float(to), int(n)
    if not math.isfinite(frm):
        raise ValueError("'from' must be a finite number")
    if not math.isfinite(to):
        raise ValueError("'to' must be a finite number")
    if n < 0:
        raise ValueError("'length.out' must be a non-negative number")
    if n <= 2:
        return np.array([frm, to], dtype=float)[:n]
    if frm == to:
        return np.full(n, frm)
    n1 = n - 1
    i = np.arange(1, n - 1, dtype=float)
    delta = to - frm
    if math.isfinite(delta):
        return np.concatenate([[frm], frm + i * (delta / n1), [to]])
    frm4, to4 = frm / 4, to / 4
    return np.concatenate([[frm4], frm4 + i * ((to4 - frm4) / n1), [to4]]) * 4


def ensure_nonempty_data(data):
    """ggplot2's ``ensure_nonempty_data``: the plot's data, or one row of
    ``group = 1`` when it has none."""
    if data is None or len(data) == 0 or len(data.columns) == 0:
        return pl.DataFrame({"group": [1]})
    return data


def _call(fun, x, args):
    """``inject(fun(x, !!!args))``: a dict's entries as named arguments,
    a sequence's as positional ones; a name is looked up as R's call by
    name would (``match.fun``)."""
    from .._util import match_fun

    fun = match_fun(fun) if isinstance(fun, str) else fun
    if isinstance(args, dict):
        return fun(x, **args)
    return fun(x, *(args or ()))


@dataclass
class StatFunction(Stat):
    """ggplot2's ``StatFunction``: per group, ``fun`` at ``n`` points
    evenly spaced over ``xlim``, else the x scale's ``dimension()`` (a
    continuous scale's in transformed space, ``fun`` given the
    back-transformed values), else (0, 1); a continuous y scale
    transforms the results."""

    default_aes_after_stat: ClassVar[dict[str, str]] = {}
    default_aes_constant: ClassVar[tuple[str, ...]] = ("x",)  # stat-function.R:7
    default_aes_after_scale: ClassVar[dict[str, str]] = {"y": "y"}

    def compute_group(self, data, params):
        from ..scales.ordinal import ScaleOrdinal

        fun = params.get("fun")
        xlim = params.get("xlim")
        n = params.get("n", 101)
        args = params.get("args", ())
        scales = params.get("scales") or {}
        sx, sy = scales.get("x"), scales.get("y")
        if sx is None:
            lo, hi = xlim if xlim is not None else (0.0, 1.0)
            xseq = seq_length_out(lo, hi, n)
            x_trans = xseq
        else:
            lo, hi = xlim if xlim is not None else sx.dimension()
            xseq = seq_length_out(lo, hi, n)
            if isinstance(sx, ScaleOrdinal):
                x_trans = xseq
            else:
                x_trans = np.asarray(sx.transform.inverse(xseq), dtype=float)
        y_out = np.asarray(_call(fun, x_trans, args), dtype=float)
        if sy is not None and not isinstance(sy, ScaleOrdinal):
            y_out = np.asarray(sy.transform.transform(y_out), dtype=float)
        return pl.DataFrame(
            {"x": xseq, "y": np.broadcast_to(y_out, xseq.shape).astype(float)}
        )


def stat_function(
    mapping=None,
    data=None,
    *,
    geom="function",
    position="identity",
    fun,
    xlim=None,
    n=101,
    args=(),
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_function``: ``fun`` over ``xlim`` or the x scale,
    drawn by ``geom``; ``args`` holds the further arguments (a dict's by
    name). With no data the layer has one row of its own."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data if data is not None else ensure_nonempty_data,
        geom=geom,
        stat="function",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "fun": fun,
            "xlim": xlim,
            "n": n,
            "args": args,
            **kwargs,
        },
    )


def geom_function(
    mapping=None,
    data=None,
    *,
    stat="function",
    position="identity",
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_function``: GeomFunction (a path, warning about
    several groups) with ``stat = "function"``, whose ``fun``, ``xlim``,
    ``n`` and ``args`` are given among the other arguments."""
    from ..geoms.path import GeomFunction
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data if data is not None else ensure_nonempty_data,
        geom=GeomFunction(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )

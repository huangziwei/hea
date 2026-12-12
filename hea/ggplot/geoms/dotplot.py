"""``geom_dotplot()`` — Wilkinson-style dot plot (ggplot2's
``GeomDotplot``, geom-dotplot.R, with ``StatBindot``).

The stat bins the values of the bin axis into stacks; ``setup_data``
repeats each stack's row once per dot, numbers the dots of each stack
(``countidx``) and places them (``stackpos``, by ``stackdir``), and bounds
each stack. The draw (``dotstackGrob``) gives the dots a diameter of
``dotsize`` bin widths along the bin axis and stacks them along the other
axis in that same physical length.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import EllipseCollection
from matplotlib.transforms import IdentityTransform

from ..._rmessage import message
from ...plot._util import CAPSTYLE, lty_style
from .._util import (
    PT,
    arg_match0,
    column_list,
    compute_data_size,
    fill_rgba,
    is_mapped_discrete,
    lwd_points,
    user_stacklevel,
)
from ..aes import FromTheme
from .geom import Geom

_STACKDIRS = ("up", "down", "center", "centerwhole")


def _stackdots(stackdir: str, a: np.ndarray) -> np.ndarray:
    """The stacking function of ``GeomDotplot$setup_data``."""
    if stackdir == "down":
        return -a + 0.5
    if stackdir == "center":
        return a - 1 - (a - 1).max() / 2
    if stackdir == "centerwhole":
        return a - 1 - np.floor((a - 1).max() / 2)
    return a - 0.5


def _stack_range(stackdir: str) -> tuple[float, float]:
    return {"down": (-1.0, 0.0), "center": (-0.5, 0.5), "centerwhole": (-0.5, 0.5)}.get(
        stackdir, (0.0, 1.0)
    )


def _dense_rank(s: pl.Series) -> np.ndarray:
    """``id_var``: each value's rank among the sorted distinct values, a
    missing value last."""
    if s.dtype in (pl.Categorical, pl.Enum):
        s = s.to_physical()
    return s.rank("dense").fill_null(s.n_unique() + 1).to_numpy()


class _DotStack(EllipseCollection):
    """``dotstackGrob``: circles of diameter ``dia`` (data units of the bin
    axis) at ``(x, y)``, each moved along the stack axis by ``dia *
    (stackpos * stackratio + stackoffset)`` of the same physical length;
    the offsets are placed at draw time, when the axes' scale is known."""

    def __init__(self, x, y, stackpos, dia, stackaxis, stackratio, stackoffset, **kw):
        n = len(x)
        super().__init__(
            widths=np.full(n, dia),
            heights=np.full(n, dia),
            angles=np.zeros(n),
            units="x" if stackaxis == "y" else "y",
            offsets=np.column_stack([x, y]),
            offset_transform=IdentityTransform(),
            **kw,
        )
        self._xy = np.column_stack([x, y]).astype(float)
        self._shift = dia * (
            np.asarray(stackpos, dtype=float) * stackratio + stackoffset
        )
        self._stackaxis = stackaxis

    def draw(self, renderer):
        trans = self.axes.transData
        base = trans.transform(self._xy)
        origin = trans.transform([[0.0, 0.0]])[0]
        if self._stackaxis == "y":
            per_unit = trans.transform([[1.0, 0.0]])[0][0] - origin[0]
            base[:, 1] += np.abs(per_unit) * self._shift
        else:
            per_unit = trans.transform([[0.0, 1.0]])[0][1] - origin[1]
            base[:, 0] += np.abs(per_unit) * self._shift
        self.set_offsets(base)
        super().draw(renderer)


@dataclass
class GeomDotplot(Geom):
    key_glyph: str = "dotplot"
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "fill": FromTheme("fill %||% ink"),
            "alpha": None,
            "stroke": FromTheme("borderwidth * 2"),
            "linetype": FromTheme("linetype"),
            "weight": 1.0,
            "width": 0.9,
        }
    )
    required_aes: tuple = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("size", "shape")
    binaxis: str = "x"
    stackdir: str = "up"
    stackratio: float = 1.0
    dotsize: float = 1.0
    stackgroups: bool = False

    def setup_data(self, data, params=None):
        """``GeomDotplot$setup_data``: the stack width, one row per dot,
        each stack's dots numbered and placed, and each stack's bounds:
        along x, ``binwidth`` wide from the stack axis' origin (the
        discrete y or 0) over the stacking range; along y, the group's
        values ± half a bin, ``width`` wide."""
        params = params or {}
        if len(data) == 0 or "count" not in data.columns:
            return data
        data = compute_data_size(
            data,
            params.get("width"),
            default=self.default_aes["width"],
            zero=False,
            discrete=True,
            mapped=is_mapped_discrete(data, params, "x"),
            panel_ids=params.get("panel_ids"),
        )
        lo, hi = _stack_range(self.stackdir)
        count = data["count"].cast(pl.Float64).to_numpy()
        data = data[np.repeat(np.arange(len(data)), np.trunc(count).astype(np.int64))]
        binaxis = self.binaxis or "x"
        stackaxis = "y" if binaxis == "x" else "x"
        plyvars = [binaxis, "PANEL"]
        if not self.stackgroups:
            plyvars.append("group")
        if stackaxis == "x":
            plyvars.append("x")
        plyvars = [v for v in plyvars if v in data.columns]
        if plyvars and len(data):
            keys = [_dense_rank(data[v]) for v in plyvars]
            order = np.lexsort(tuple(reversed(keys)))
            data = data[order]
            sorted_keys = np.column_stack([k[order] for k in keys])
            new = np.ones(len(data), dtype=bool)
            new[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
            run = np.cumsum(new)
            start = np.flatnonzero(new)
            countidx = np.arange(len(data)) - start[run - 1] + 1
        else:
            countidx = np.arange(1, len(data) + 1)
            run = np.ones(len(data), dtype=np.int64)
        stackpos = np.empty(len(data))
        for r in np.unique(run):
            rows = run == r
            stackpos[rows] = _stackdots(self.stackdir, countidx[rows].astype(float))
        data = data.with_columns(
            countidx=pl.Series(countidx, dtype=pl.Int32), stackpos=pl.Series(stackpos)
        )
        binwidth = pl.col("binwidth")
        if binaxis == "x":
            yoffset = (
                pl.col("y").cast(pl.Float64)
                if is_mapped_discrete(data, params, "y")
                else pl.lit(0.0)
            )
            x = pl.col("x").cast(pl.Float64)
            data = data.with_columns(
                xmin=x - binwidth / 2,
                xmax=x + binwidth / 2,
                ymin=lo + yoffset,
                ymax=hi + yoffset,
                y=yoffset,
            )
        else:
            keys = [v for v in ("group", "PANEL") if v in data.columns]
            if keys:
                ranks = [_dense_rank(data[v]) for v in keys]
                data = data[np.lexsort(tuple(reversed(ranks)))]
            y = pl.col("y").cast(pl.Float64)
            over = keys or None
            data = data.with_columns(
                ymin=(y.min() - binwidth.first() / 2).over(over)
                if over
                else y.min() - binwidth.first() / 2,
                ymax=(y.max() + binwidth.first() / 2).over(over)
                if over
                else y.max() + binwidth.first() / 2,
            )
            x = pl.col("x").cast(pl.Float64)
            data = data.with_columns(
                xmin=x + pl.col("width") * lo, xmax=x + pl.col("width") * hi
            )
        return data

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``lineend``."""
        self.draw_panel(data, ax, lineend=params.get("lineend", "butt"))

    def draw_panel(self, data, ax, lineend="butt") -> None:
        """``Geom$draw_panel``: ``GeomDotplot$draw_group`` for each group in
        order of the groups (a warning per group on a non-linear coord;
        under coord_flip the bin axis swaps), each dot drawn with its row's
        ``alpha(colour, alpha)``, ``fill_alpha(fill, alpha)``, ``stroke``
        as the line width and ``linetype`` (``gg_par``); the stacks'
        bounds join the axes' data limits."""
        if len(data) == 0:
            return
        binaxis = self.binaxis
        if getattr(ax, "_hea_coord_flipped", False):
            binaxis = "y" if binaxis == "x" else "x"
        stackaxis = "y" if binaxis == "x" else "x"
        if self.stackdir == "up":
            stackoffset = (1 - self.stackratio) / 2
        elif self.stackdir == "down":
            stackoffset = -(1 - self.stackratio) / 2
        else:
            stackoffset = 0.0
        groups = (
            [data.filter(pl.col("group") == g) for g in data["group"].unique().sort()]
            if "group" in data.columns
            else [data]
        )
        linear = bool(getattr(ax, "_hea_coord_linear", True))
        for sub in groups:
            if not linear:
                warnings.warn(
                    "`geom_dotplot()` does not work properly with non-linear "
                    "coordinates.",
                    UserWarning,
                    stacklevel=user_stacklevel(),
                )
            dia = self.dotsize * float(sub["binwidth"][0])
            alphas = column_list(sub, "alpha", None)
            widths = [
                0.0
                if s is None or np.isnan(float(s))
                else lwd_points(float(s) / PT * PT)
                for s in column_list(sub, "stroke", 1.0)
            ]
            styles = [
                lty_style(0 if t is None else t, w, lineend)
                for t, w in zip(column_list(sub, "linetype", 1), widths)
            ]
            coll = _DotStack(
                sub["x"].cast(pl.Float64).to_numpy(),
                sub["y"].cast(pl.Float64).to_numpy(),
                sub["stackpos"].to_numpy(),
                dia,
                stackaxis,
                self.stackratio,
                stackoffset,
                facecolors=fill_rgba(column_list(sub, "fill", None), alphas),
                edgecolors=fill_rgba(column_list(sub, "colour", None), alphas),
                linewidths=widths,
                linestyles=styles,
                capstyle=CAPSTYLE[lineend],
            )
            ax.add_collection(coll)
        corners = [
            (
                float(np.nanmin(data["xmin"].to_numpy())),
                float(np.nanmin(data["ymin"].to_numpy())),
            ),
            (
                float(np.nanmax(data["xmax"].to_numpy())),
                float(np.nanmax(data["ymax"].to_numpy())),
            ),
        ]
        ax.update_datalim(corners)
        ax.autoscale_view()


def geom_dotplot(
    mapping=None,
    data=None,
    *,
    position="identity",
    binwidth=None,
    binaxis="x",
    method="dotdensity",
    binpositions="bygroup",
    stackdir="up",
    stackratio=1,
    dotsize=1,
    stackgroups=False,
    origin=None,
    right=True,
    width=0.9,
    drop=False,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """Wilkinson dot plot (ggplot2's ``geom_dotplot``): the values binned
    along ``binaxis`` by dot density (or histogram bins, ``method =
    "histodot"``), one dot per observation, stacked ``stackdir`` from the
    axis; ``binwidth`` defaults to a 30th of the scale's range."""
    from ..layer import layer
    from ..positions.stack import PositionStack
    from ..stats.bindot import StatBindot

    if position is not None and (
        position == "stack" or isinstance(position, PositionStack)
    ):
        message(
            '`position = "stack"` doesn\'t work properly with `geom_dotplot()`. '
            "Use `stackgroups = TRUE` instead."
        )
    if stackgroups and method == "dotdensity" and binpositions == "bygroup":
        message(
            "`geom_dotplot()` called with `stackgroups = TRUE` and `method = "
            '"dotdensity"`.\nℹ Do you want `binpositions = "all"` instead?'
        )
    stackdir = arg_match0(stackdir, _STACKDIRS, "stackdir")
    return layer(
        data=data,
        mapping=mapping,
        stat=StatBindot(),
        geom=GeomDotplot(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "binaxis": binaxis,
            "binwidth": binwidth,
            "binpositions": binpositions,
            "method": method,
            "origin": origin,
            "right": right,
            "width": width,
            "drop": drop,
            "stackdir": stackdir,
            "stackratio": stackratio,
            "dotsize": dotsize,
            "stackgroups": stackgroups,
            "na_rm": na_rm,
            **kwargs,
        },
    )

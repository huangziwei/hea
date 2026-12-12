"""ggplot2's ``GeomRug`` (geom-rug.R): a short segment at each ``x`` on
the panel's bottom or top edge and at each ``y`` on its left or right
edge, ``length`` long (3% of the panel by default), inside the panel or,
with ``outside``, beyond it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import LineCollection
from matplotlib.transforms import IdentityTransform

from ...plot._util import CAPSTYLE
from .._unit import Unit, unit
from .._util import border_gp, column_list, fill_rgba, remove_missing, stop_input_type
from ..aes import FromTheme
from .geom import Geom


class _RugSegments(LineCollection):
    """One side's ``segmentsGrob``: from each position on the panel's edge
    ``edge`` (0 or 1 npc) along the other axis to ``end``, a length from
    that edge, placed when drawn so a length in absolute units follows the
    panel's final size."""

    def __init__(self, ax, pos, axis: str, edge: int, length: Unit, sign, **kw):
        super().__init__([], transform=IdentityTransform(), **kw)
        self._rug = (ax, np.asarray(pos, dtype=float), axis, edge, length, sign)

    def draw(self, renderer):
        ax, pos, axis, edge, length, sign = self._rug
        bbox = ax.bbox
        dpi = self.figure.dpi
        if axis == "x":
            at = ax.transData.transform(np.c_[pos, np.zeros_like(pos)])[:, 0]
            lo, extent, other = bbox.y0, bbox.height, bbox.width
        else:
            at = ax.transData.transform(np.c_[np.zeros_like(pos), pos])[:, 1]
            lo, extent, other = bbox.x0, bbox.width, bbox.height
        base = lo + edge * extent
        this_cm, other_cm = extent / dpi * 2.54, other / dpi * 2.54
        n = at.size
        reach = np.array(
            [length.inches(i, this_cm, other_cm) * dpi for i in range(n)], dtype=float
        )
        end = base + sign * reach
        b = np.full(n, base)
        if axis == "x":
            segs = np.stack([np.c_[at, b], np.c_[at, end]], axis=1)
        else:
            segs = np.stack([np.c_[b, at], np.c_[end, at]], axis=1)
        self.set_segments(segs)
        super().draw(renderer)


@dataclass
class GeomRug(Geom):
    """ggplot2's ``GeomRug``: rugs of ``x`` on the ``sides`` "b" (bottom)
    and "t" (top) and of ``y`` on "l" (left) and "r" (right)."""

    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    key_glyph: str = "path"
    optional_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    rename_size: ClassVar[bool] = True
    lineend: str = "butt"
    sides: object = "bl"
    outside: bool = False
    length: object = field(default_factory=lambda: unit(0.03, "npc"))

    def setup_params(self, data, params):
        """``GeomRug$setup_params``: ``sides`` "bl" unless given."""
        params = dict(params)
        if params.get("sides") is None:
            params["sides"] = "bl"
        return params

    def handle_na(self, data, na_rm):
        """``GeomRug$handle_na``: the rows missing the ``x`` the sides "b"
        or "t" draw, and those missing the ``y`` of "l" or "r", dropped
        apart (each with its own warning); with both, the rows either
        keeps (``vec_set_union``, which also keeps one of rows alike)."""
        sides = "bl" if self.sides is None else str(self.sides)
        axes = [a for a, s in (("x", "bt"), ("y", "lr")) if any(c in sides for c in s)]
        rest = [*self.required_aes, *self.non_missing_aes]
        if not axes:
            return remove_missing(data, na_rm, rest, self.snake_class())
        kept = [
            remove_missing(data, na_rm, [a, *rest], self.snake_class()) for a in axes
        ]
        if len(kept) == 1:
            return kept[0]
        return pl.concat(kept, how="vertical_relaxed").unique(maintain_order=True)

    def draw_panel(self, data, ax) -> None:
        """``GeomRug$draw_panel``: under coord_flip the sides swapped
        (``chartr("tblr", "rlbt")``); the rugs ``x_b``, ``x_t``, ``y_l``,
        ``y_r`` in turn, each row's segment in ``alpha(colour, alpha)``,
        its ``linetype`` and ``linewidth``, from the edge to ``length``
        inside it (or, with ``outside``, beyond it)."""
        length = self.length
        if not isinstance(length, Unit):
            stop_input_type(length, "a <unit> object", "length")
        if len(data) == 0:
            return
        if "linewidth" not in data.columns and "size" in data.columns:
            data = data.with_columns(linewidth=pl.col("size"))
        sides = "bl" if self.sides is None else str(self.sides)
        if getattr(ax, "_hea_coord_flipped", False):
            sides = sides.translate(str.maketrans("tblr", "rlbt"))
        colours = fill_rgba(
            column_list(data, "colour", None), column_list(data, "alpha", None)
        )
        _, widths, styles = border_gp(
            column_list(data, "colour", None),
            column_list(data, "linewidth", 0.5),
            column_list(data, "linetype", 1),
            self.lineend,
        )
        inward = -1.0 if self.outside else 1.0
        for axis, side, edge in (
            ("x", "b", 0),
            ("x", "t", 1),
            ("y", "l", 0),
            ("y", "r", 1),
        ):
            if axis not in data.columns or side not in sides:
                continue
            pos = data[axis].cast(pl.Float64).to_numpy()
            ax.add_collection(
                _RugSegments(
                    ax,
                    pos,
                    axis,
                    edge,
                    length,
                    inward * (1.0 if edge == 0 else -1.0),
                    colors=colours,
                    linewidths=widths,
                    linestyles=styles,
                    capstyle=CAPSTYLE[self.lineend],
                ),
                autolim=False,
            )


def geom_rug(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    lineend="butt",
    sides="bl",
    outside=False,
    length=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_rug``: a rug of short lines at each ``x`` along the
    panel's bottom (``sides`` "b") or top ("t") and each ``y`` along its
    left ("l") or right ("r"), ``length`` (``unit(0.03, "npc")``) long."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        stat=stat,
        geom=GeomRug(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "lineend": lineend,
            "sides": sides,
            "outside": outside,
            "length": unit(0.03, "npc") if length is None else length,
            **kwargs,
        },
    )

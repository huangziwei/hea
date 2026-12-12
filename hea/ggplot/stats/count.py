"""``stat_count()`` — ggplot2's ``StatCount`` (stat-count.R): the weight
at each distinct value of the discrete-like position, its proportion of
the group's total, and the bars' width."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rsum import r_sum
from .._util import flip_data, has_flipped_aes, is_mapped_discrete, resolution
from .stat import Stat


@dataclass
class StatCount(Stat):
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-count.R
    required_aes: ClassVar[tuple[str, ...]] = ("x|y",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "x": "count",
        "y": "count",
    }  # stat-count.R:10
    default_aes_constant: ClassVar[tuple[str, ...]] = ("weight",)
    width: float | None = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatCount$setup_params``: the orientation (a lone y is
        flipped), exactly one of x and y, and the width, else 0.9 of the
        position's resolution (1 on a discrete axis)."""
        params = dict(params)
        flipped = bool(has_flipped_aes(data, params, main_is_orthogonal=False))
        has_x = "x" in data.columns or params.get("x") is not None
        has_y = "y" in data.columns or params.get("y") is not None
        if not has_x and not has_y:
            raise ValueError("`stat_count()` requires an x or y aesthetic.")
        if has_x and has_y:
            raise ValueError("`stat_count()` must only have an x or y aesthetic.")
        width = params.get("width", self.width)
        if width is None:
            axis = "y" if flipped else "x"
            width = (
                resolution(
                    data[axis],
                    discrete=True,
                    mapped=is_mapped_discrete(data, params, axis),
                )
                * 0.9
            )
        params.update(flipped_aes=flipped, width=width)
        return params

    def compute_group(self, data, params):
        """``StatCount$compute_group``: ``rowsum(weight, x, na.rm = TRUE)``
        over the sorted distinct positions (a missing weight skipped, the
        weights added in row order), ``prop = count / sum(abs(count))``."""
        if "flipped_aes" not in params:
            params = self.setup_params(data, params)
        flipped = bool(params["flipped_aes"])
        data = flip_data(data, flipped)
        x = data["x"]
        if "weight" in data.columns:
            weight = data["weight"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        else:
            weight = np.ones(len(x))
        xs = x.cast(pl.Float64).fill_null(np.nan).to_numpy()
        values, slot = np.unique(xs, return_inverse=True)
        count = np.zeros(len(values))
        keep = ~np.isnan(weight)
        np.add.at(count, slot[keep], weight[keep])
        bars = pl.DataFrame(
            {
                "count": count,
                "prop": count / r_sum(np.abs(count)),
                "x": x.drop_nulls().unique().sort(),
            }
        ).with_columns(
            width=pl.lit(params["width"], dtype=pl.Float64),
            flipped_aes=pl.lit(flipped),
        )
        return flip_data(bars, flipped)


def stat_count(
    mapping=None,
    data=None,
    *,
    geom="bar",
    position="stack",
    orientation=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_count``: the layer of :class:`StatCount`,
    drawn as stacked bars by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="count",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={"orientation": orientation, **kwargs},
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )

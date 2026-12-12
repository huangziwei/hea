"""``stat_sum()`` — ggplot2's ``StatSum`` (stat-sum.R): the rows of a panel
counted, or their ``weight`` summed, per combination of the aesthetics
present (``n``), with each combination's share of its group (``prop``).
Default geom: ``geom_point``, sized by ``n``.

``geom_count()`` is the alias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rsum import r_sum
from ..aes import split_layer_kwargs
from .stat import Stat

# ggplot-global.R's .all_aesthetics
_ALL_AESTHETICS = frozenset(
    (
        "adj", "alpha", "angle", "bg", "cex", "col", "color", "colour", "fg",
        "fill", "group", "hjust", "label", "linetype", "lower", "lty", "lwd",
        "max", "middle", "min", "pch", "radius", "sample", "shape", "size",
        "srt", "upper", "vjust", "weight", "width", "x", "xend", "xmax", "xmin",
        "xintercept", "y", "yend", "ymax", "ymin", "yintercept", "z",
    )
)  # fmt: skip


def _count(df: pl.DataFrame, vars_: list[str], wt_var: str) -> pl.DataFrame:
    """ggplot2's ``count(df, vars, wt_var)`` (compat-plyr.R): one row per
    combination of ``vars`` in the order of their ``id(drop = TRUE)`` (each
    variable's sorted values, the first the slowest), and ``n``, the sum of
    the combination's ``wt_var`` in the order of the rows."""
    from ..build import _id_var

    wt = df[wt_var].cast(pl.Float64).fill_null(np.nan).to_numpy()
    if not vars_:
        ids = np.arange(len(df))
    else:
        keys = np.stack([_id_var(df[c]) for c in vars_], axis=1)
        _, ids = np.unique(keys, axis=0, return_inverse=True)
        ids = ids.reshape(-1)
    first = np.unique(ids, return_index=True)[1]
    labels = df.select(vars_)[first.tolist()]
    order = np.argsort(ids, kind="stable")
    bounds = np.flatnonzero(np.diff(ids[order])) + 1
    freq = [r_sum(chunk) for chunk in np.split(wt[order], bounds)]
    return labels.with_columns(n=pl.Series("n", freq, dtype=pl.Float64))


def _vec_ave_prop_table(x: np.ndarray, by: pl.Series) -> np.ndarray:
    """ggplot2's ``vec_ave(x, by, prop.table)``: each element over the sum
    of those in its ``by`` group."""
    out = np.empty(len(x))
    codes = by.rank("dense").to_numpy() if len(by) else np.array([], dtype=int)
    for code in np.unique(codes):
        idx = np.flatnonzero(codes == code)
        out[idx] = x[idx] / r_sum(x[idx])
    return out


@dataclass
class StatSum(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    default_aes_after_stat: ClassVar[dict[str, str]] = {"size": "n"}  # stat-sum.R:7
    default_aes_constant: ClassVar[tuple[str, ...]] = ("weight",)

    def compute_panel(self, data, params):
        """``StatSum$compute_panel``: ``count`` by the aesthetics present
        other than ``weight`` (1 each when not mapped), then ``prop``, ``n``
        over its group's total."""
        if "weight" not in data.columns:
            data = data.with_columns(weight=pl.lit(1.0))
        group_by = [c for c in data.columns if c in _ALL_AESTHETICS and c != "weight"]
        counts = _count(data, group_by, "weight")
        return counts.with_columns(
            prop=pl.Series(
                "prop",
                _vec_ave_prop_table(counts["n"].to_numpy(), counts["group"]),
                dtype=pl.Float64,
            )
        )


def stat_sum(mapping=None, data=None, *, geom="point", position="identity", **kwargs):
    """ggplot2's ``stat_sum``: rows counted per ``(x, y)``: ``n``, ``prop``
    (of the group's total) and ``size = n``, drawn by ``geom`` (a geom or a
    geom's name)."""
    from ..layer import Layer

    aes_params, geom_params = split_layer_kwargs(kwargs)

    return Layer(
        geom=geom,
        stat=StatSum(),
        position=position,
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
    )


def geom_count(mapping=None, data=None, *, stat="sum", position="identity", **kwargs):
    """ggplot2's ``geom_count``: points of ``stat`` (a stat or a stat's
    name), by default ``stat_sum``'s counts sized by ``n``."""
    from ..geoms.point import GeomPoint
    from ..layer import Layer

    aes_params, geom_params = split_layer_kwargs(kwargs)

    return Layer(
        geom=GeomPoint(),
        stat=stat,
        position=position,
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
    )

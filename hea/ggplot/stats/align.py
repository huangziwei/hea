"""``stat_align()`` — ggplot2's ``StatAlign`` (stat-align.R), the stat of
``geom_area()``: every group's line interpolated at the same x positions
(all the groups' x values and their zero crossings, each with a point a
small ``adjust`` either side), so stacked areas line up, and closed to 0
just outside its ends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ...R.vector import approxfun
from .._util import flip_data, has_flipped_aes
from .stat import Stat


def _runs(keys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``vec_unrep`` of the rows of ``keys``: each run's first row and
    length."""
    n = len(keys[0])
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    new = np.ones(n, dtype=bool)
    for k in keys:
        same = (k[1:] == k[:-1]) | (
            np.isnan(k[1:]) & np.isnan(k[:-1]) if k.dtype.kind == "f" else False
        )
        new[1:] &= same
    new = ~new
    new[0] = True
    starts = np.flatnonzero(new)
    times = np.diff(np.append(starts, n))
    return starts, times


@dataclass
class StatAlign(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")

    def setup_params(self, data, params, panel_vars=()):
        """``StatAlign$setup_params``: the orientation (``ambiguous``)."""
        return {
            **params,
            "flipped_aes": bool(has_flipped_aes(data, params, ambiguous=True)),
        }

    def compute_panel(self, data, params):
        """``StatAlign$compute_panel``: with more than one group, the x
        positions to align at — the panel's x values and each group's zero
        crossings, sorted and unique, each with neighbours ``adjust`` (a
        thousandth of their range, at most a third of their closest gap)
        either side — then Stat's per-group computation."""
        if len(data) == 0 or len(data.columns) == 0:
            return pl.DataFrame()
        if data["group"].n_unique() == 1:
            return data
        flipped = bool(params.get("flipped_aes", False))
        xn, yn = ("y", "x") if flipped else ("x", "y")
        x = data[xn].cast(pl.Float64).fill_null(np.nan).to_numpy()
        y = data[yn].cast(pl.Float64).fill_null(np.nan).to_numpy()
        group = data["group"].cast(pl.Float64).to_numpy()
        with np.errstate(invalid="ignore"):
            below = np.where(np.isnan(y), np.nan, (y < 0).astype(float))
        starts, times = _runs([group, below])
        _, g_times = _runs([group[starts]])
        group_ends = np.cumsum(g_times)
        ends = np.cumsum(times)
        pivot = np.delete(ends, group_ends - 1) - 1
        cross = (
            -y[pivot] * (x[pivot + 1] - x[pivot]) / (y[pivot + 1] - y[pivot]) + x[pivot]
        )
        loc = np.concatenate([x, cross])
        unique_loc = np.unique(loc[~np.isnan(loc)])
        adjust = (unique_loc.max() - unique_loc.min()) * 0.001
        if len(unique_loc) > 1:
            adjust = min(adjust, np.diff(unique_loc).min() / 3)
        unique_loc = np.unique(
            np.concatenate([unique_loc - adjust, unique_loc, unique_loc + adjust])
        )
        return super().compute_panel(
            data, {**params, "unique_loc": unique_loc, "adjust": adjust}
        )

    def compute_group(self, data, params):
        """``StatAlign$compute_group``: nothing for a group at one x; tied
        x reduced to the first and last row, the first moved ``adjust``
        left; the line interpolated (``approxfun``) at the aligned
        positions within its range, closed by a 0 ``adjust`` beyond each
        end (``align_padding``)."""
        flipped = bool(params.get("flipped_aes", False))
        unique_loc = params.get("unique_loc")
        adjust = float(params.get("adjust", 0.0))
        d = flip_data(data, flipped)
        if d["x"].n_unique() == 1:
            return pl.DataFrame()
        if d["x"].is_duplicated().any():
            x = d["x"].cast(pl.Float64).to_numpy()
            pieces = []
            for v in np.unique(x):
                rows = np.flatnonzero(x == v)
                if len(rows) == 1:
                    pieces.append(d[rows])
                    continue
                pair = d[[int(rows[0]), int(rows[-1])]]
                first_x = pair["x"].cast(pl.Float64).to_numpy().copy()
                first_x[0] -= adjust
                pieces.append(pair.with_columns(x=pl.Series(first_x)))
            d = pl.concat(pieces, how="diagonal_relaxed")
        x = d["x"].cast(pl.Float64).to_numpy()
        y = d["y"].cast(pl.Float64).to_numpy()
        if unique_loc is None:
            unique_loc = np.unique(x)
        y_val = approxfun(x, y)(unique_loc)
        keep = ~np.isnan(y_val)
        x_val = unique_loc[keep]
        y_val = y_val[keep]
        x_val = np.concatenate([[x_val.min() - adjust], x_val, [x_val.max() + adjust]])
        y_val = np.concatenate([[0.0], y_val, [0.0]])
        n = len(x_val)
        rest = [c for c in d.columns if c not in ("x", "y")]
        first = d.head(1).select(rest)
        carried = first.select(pl.all().gather(pl.repeat(0, n, dtype=pl.UInt32)))
        out = pl.concat(
            [pl.DataFrame({"x": x_val, "y": y_val}), carried], how="horizontal"
        ).with_columns(
            align_padding=pl.Series([True] + [False] * (n - 2) + [True]),
            flipped_aes=pl.lit(flipped),
        )
        return flip_data(out, flipped)

    def finish_layer(self, data, params):
        """``StatAlign$finish_layer``: padding vertices whose x became
        missing (outside the scale) removed silently."""
        var = "y" if params.get("flipped_aes", False) else "x"
        if var not in data.columns:
            return data
        missing = data[var].cast(pl.Float64).fill_null(np.nan).is_nan()
        padding = (
            data["align_padding"].fill_null(False)
            if "align_padding" in data.columns
            else pl.Series([False] * len(data))
        )
        return data.filter(~(missing & padding))


def stat_align(
    mapping=None,
    data=None,
    *,
    geom="area",
    position="identity",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_align``: the layer of :class:`StatAlign`,
    drawn as areas by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="align",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={**kwargs},
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )

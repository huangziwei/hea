"""``stat_bindot()`` — ggplot2's ``StatBindot`` (stat-bindot.R), the stat
of ``geom_dotplot()``: the values of the bin axis grouped into dot stacks,
either by dot-density binning (each bin opened at the first value past
the last bin's end, centred on the middle of its values) or into the
fixed bins of a histogram (``"histodot"``), with each stack's count."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rmessage import message
from ..._rsum import r_mean, r_sum
from .._util import remove_missing
from .bin import bin_vector, compute_bins
from .stat import Stat


def densitybin(x, weight=None, binwidth=None, range_=None) -> pl.DataFrame:
    """``densitybin`` (stat-bindot.R): the values sorted, each given the
    bin opened at the first value at or past the previous bin's end (a bin
    spans ``binwidth``), the bin's centre the middle of its values; a
    missing weight counts 0. ``binwidth`` defaults to a 30th of
    ``range_`` (the finite range of ``x`` without one)."""
    x = np.asarray(x, dtype=float)
    if np.isnan(x).all():
        return pl.DataFrame()
    weight = np.ones(len(x)) if weight is None else np.asarray(weight, dtype=float)
    weight = np.where(np.isnan(weight), 0.0, weight)
    if range_ is None:
        fin = x[np.isfinite(x)]
        range_ = (fin.min(), fin.max())
    if binwidth is None:
        binwidth = float(range_[1]) - float(range_[0])
        binwidth = binwidth / 30
    order = np.argsort(x, kind="stable")
    weight = weight[order]
    x = x[order]
    bin_id = np.empty(len(x), dtype=np.int64)
    cbin = 0
    binend = -np.inf
    for i, v in enumerate(x):
        if v >= binend:
            binend = v + binwidth
            cbin += 1
        bin_id[i] = cbin
    centre = np.empty(len(x))
    for b in np.unique(bin_id):
        rows = bin_id == b
        centre[rows] = (x[rows].min() + x[rows].max()) / 2
    return pl.DataFrame(
        {
            "x": x,
            "bin": bin_id,
            "binwidth": np.full(len(x), float(binwidth)),
            "weight": weight,
            "bincenter": centre,
        }
    )


@dataclass
class StatBindot(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("x",)
    non_missing_aes: ClassVar[tuple[str, ...]] = ("weight",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {"y": "count"}
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight", "bin", "bincenter")
    binwidth: float | None = None
    binaxis: str = "x"
    method: str = "dotdensity"
    binpositions: str = "bygroup"
    origin: float | None = None
    width: float = 0.9
    drop: bool = False
    right: bool = True

    def setup_params(self, data, params, panel_vars=()):
        """``StatBindot$setup_params``: the message for the default bin
        width."""
        if self.binwidth is None:
            message(
                "Bin width defaults to 1/30 of the range of the data. Pick better "
                "value with `binwidth`."
            )
        return params

    def remove_missing(self, data: pl.DataFrame, na_rm: bool) -> pl.DataFrame:
        """``StatBindot$compute_layer``: a row with a missing value in any
        column dropped first, then Stat's non-finite rows."""
        data = remove_missing(data, na_rm, name=self.snake_class())
        return super().remove_missing(data, na_rm)

    def compute_panel(self, data, params):
        """``StatBindot$compute_panel``: with dot-density binning over all
        groups (``binpositions = "all"``), the bins found on the panel's
        values before Stat's per-group computation."""
        if len(data) and self.method == "dotdensity" and self.binpositions == "all":
            axis = self.binaxis
            weight = data["weight"].to_numpy() if "weight" in data.columns else None
            new = densitybin(
                data[axis].cast(pl.Float64).to_numpy(), weight, self.binwidth
            )
            order = np.argsort(
                data[axis].cast(pl.Float64).fill_null(np.nan).to_numpy(), kind="stable"
            )
            data = data[order].with_columns(
                bin=new["bin"],
                binwidth=new["binwidth"],
                weight=new["weight"],
                bincenter=new["bincenter"],
            )
        return super().compute_panel(data, params)

    def compute_group(self, data, params):
        """``StatBindot$compute_group``: the stacks of one group and their
        counts (``ncount`` scaled to the largest), along x with the stack
        width the bin width, or along y with x the group's midline."""
        if "weight" in data.columns:
            w = data["weight"].cast(pl.Float64).to_numpy()
            if not (
                np.all(np.isnan(w) | (w == np.round(w)))
                and np.all(w[~np.isnan(w)] >= 0)
            ):
                raise TypeError(
                    "`weight` must be nonnegative integers, not a double vector."
                )
        scales = params.get("scales") or {}
        axis = self.binaxis
        scale = scales.get(axis)
        values = data[axis].cast(pl.Float64).fill_null(np.nan).to_numpy()
        rng = tuple(float(v) for v in scale.dimension()) if scale is not None else None
        midline = None
        if axis == "y":
            x = data["x"].cast(pl.Float64).to_numpy()
            midline = r_mean(np.array([x.min(), x.max()]))
        weight = data["weight"].to_numpy() if "weight" in data.columns else None
        if self.method == "histodot":
            bins = compute_bins(
                values,
                scale,
                breaks=None,
                binwidth=self.binwidth,
                bins=30,
                center=None,
                boundary=self.origin,
                closed="right" if self.right else "left",
            )
            out = pl.DataFrame(bin_vector(values, bins, weight=weight, pad=False))
            out = out.rename({"width": "binwidth", "x": "bincenter"})
        else:
            if self.binpositions == "bygroup":
                data = densitybin(values, weight, self.binwidth, rng)
            centres = data["bincenter"].to_numpy()
            binwidths = data["binwidth"].to_numpy()
            weights = data["weight"].cast(pl.Float64).to_numpy()
            uniq = np.unique(centres)
            out = pl.DataFrame(
                {
                    "bincenter": uniq,
                    "binwidth": [binwidths[centres == c][0] for c in uniq],
                    "count": [r_sum(weights[centres == c]) for c in uniq],
                }
            )
            count = out["count"].to_numpy()
            if r_sum(count[~np.isnan(count)]) != 0:
                count = np.where(np.isnan(count), 0.0, count)
                out = out.with_columns(
                    count=pl.Series(count),
                    ncount=pl.Series(count / np.nanmax(np.abs(count))),
                )
                if self.drop:
                    out = out.filter(pl.col("count") > 0)
        if axis == "x":
            out = out.rename({"bincenter": "x"}).with_columns(width=pl.col("binwidth"))
        else:
            out = out.rename({"bincenter": "y"}).with_columns(x=pl.lit(midline))
        return out

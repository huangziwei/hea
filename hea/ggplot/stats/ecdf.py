"""``stat_ecdf()`` — empirical cumulative distribution function, ggplot2's
``StatEcdf``.

The ECDF is evaluated at the distinct values of the input column (or ``n``
evenly spaced points) and at ``-Inf`` and ``Inf`` (``pad``), which are
drawn at the panel edges. The default geom is a step (right-continuous, as
R's ``ecdf``).
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rsum import r_cumsum, r_sum
from .._util import to_numeric_aes
from .stat import Stat


@dataclass
class StatEcdf(Stat):
    """ggplot2's ``StatEcdf`` (stat-ecdf.R): the weighted ECDF of ``x`` (of
    ``y`` when only ``y`` is mapped) at its distinct values in order of
    appearance, or at ``n`` evenly spaced points, padded with ``-Inf`` and
    ``Inf`` unless ``pad`` is false."""

    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-ecdf.R

    required_aes: ClassVar[tuple[str, ...]] = ("x|y",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "x": "ecdf",
        "y": "ecdf",
    }  # stat-ecdf.R:9
    default_aes_constant: ClassVar[tuple[str, ...]] = ("weight",)
    n: int | None = None
    pad: bool = True

    def compute_group(self, data, params):
        flipped = "x" not in data.columns and "y" in data.columns
        main = "y" if flipped else "x"
        if main not in data.columns or len(data) == 0:
            return pl.DataFrame()
        x = to_numeric_aes(data[main])
        if self.n is None:
            _, first = np.unique(x, return_index=True)
            xs = x[np.sort(first)]
        else:
            xs = np.linspace(float(x.min()), float(x.max()), int(self.n))
        if self.pad:
            xs = np.concatenate([[-np.inf], xs, [np.inf]])
        w = to_numeric_aes(data["weight"]) if "weight" in data.columns else None
        ecdf = _wecdf(x, w)(xs)
        out = pl.DataFrame({"x": xs, "y": ecdf, "ecdf": ecdf})
        out = out.with_columns(flipped_aes=pl.lit(flipped))
        if flipped:
            out = out.rename({"x": "y", "y": "x"}).select(
                ["x", "y", "ecdf", "flipped_aes"]
            )
        return out


def _wecdf(x: np.ndarray, weights=None):
    """ggplot2's ``wecdf`` (stat-ecdf.R:117-170): the step function, ``0``
    below the smallest value and ``1`` above the largest, of the cumulated
    weight per distinct value over the total weight."""
    w = np.ones(len(x)) if weights is None else np.broadcast_to(weights, (len(x),))
    order = np.argsort(x, kind="stable")
    order = order[~np.isnan(x[order])]
    x = x[order]
    w = np.asarray(w, dtype=float)[order]
    if not np.all(np.isfinite(w)):
        warnings.warn(
            "The weight aesthetic does not support non-finite or `NA` values.\n"
            "\u2139 These weights were replaced by 0.",
            UserWarning,
            stacklevel=3,
        )
        w = np.where(np.isfinite(w), w, 0.0)
    total = r_sum(w)
    if abs(total) < 1000 * np.finfo(float).eps:
        if total == 0:
            raise ValueError(
                "Cannot compute eCDF when the weight aesthetic sums up to 0."
            )
        warnings.warn(
            "The sum of the weight aesthetic is close to 0.\n"
            "\u2139 Computed eCDF might be unstable.",
            UserWarning,
            stacklevel=3,
        )
    vals, starts = np.unique(x, return_index=True)
    bounds = [*starts.tolist(), len(x)]
    agg = np.array([r_sum(w[a:b]) for a, b in itertools.pairwise(bounds)])
    y = r_cumsum(agg) / total

    def step(v):
        v = np.asarray(v, dtype=float)
        out = np.empty(v.shape)
        lo = v < vals[0]
        hi = v > vals[-1]
        mid = ~(lo | hi)
        out[lo] = 0.0
        out[hi] = 1.0
        out[mid] = y[np.searchsorted(vals, v[mid], side="right") - 1]
        return out

    return step


def stat_ecdf(
    mapping=None,
    data=None,
    *,
    geom="step",
    position="identity",
    n=None,
    pad=True,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_ecdf``: the empirical CDF, at ``n`` evenly spaced x
    when given, drawn by ``geom``; ``pad`` adds -Inf and Inf."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="ecdf",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"na_rm": na_rm, "n": n, "pad": pad, **kwargs},
    )

"""``stat_boxplot()`` — ggplot2's ``StatBoxplot`` (stat-boxplot.R): per
group, the five quantiles of y (R's ``quantile``, ``type =
quantile_type``, or with a ``weight`` the regression quantiles of
quantreg's ``rq(y ~ 1, weights = weight)``), the whiskers pulled in to the
data within ``coef`` IQRs of the hinges, the points beyond as
``outliers``, the notches at the median ± 1.58 IQR / √n (n the summed
weights when weighted), the box's x and width, and ``relvarwidth =
√n``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rquantile import r_quantile
from ..._rsum import r_mean, r_sum
from .._util import (
    flip_data,
    has_flipped_aes,
    is_mapped_discrete,
    remove_missing,
    resolution,
)
from .stat import Stat

_NO_GROUP = -1


@dataclass
class StatBoxplot(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("y|x",)
    non_missing_aes: ClassVar[tuple[str, ...]] = ("weight",)
    dropped_aes: ClassVar[tuple[str, ...]] = ("x", "y", "weight")  # stat-boxplot.R
    coef: float = 1.5
    width: float | None = None
    quantile_type: int = 7

    def setup_params(self, data, params, panel_vars=()):
        """``StatBoxplot$setup_params``: the orientation (a lone x is
        flipped; otherwise the discrete axis, else the axis each group has
        one value of), x or y required, the width (else 0.75 of x's
        resolution, 1 on a discrete axis), and ggplot2's warning for a
        continuous x without groups."""
        params = dict(params)
        flipped = has_flipped_aes(
            data, params, main_is_orthogonal=True, group_has_equal=True, default=None
        )
        if flipped is None and ("x" in data.columns or "y" in data.columns):
            warnings.warn(
                "Orientation is not uniquely specified when both the x and y "
                "aesthetics are continuous. Picking default orientation 'x'.",
                UserWarning,
                stacklevel=3,
            )
            flipped = False
        flipped = bool(flipped)
        params["flipped_aes"] = flipped
        d = flip_data(data, flipped)
        main = "y" if flipped else "x"
        has_x = "x" in d.columns or params.get("x") is not None
        has_y = "y" in d.columns or params.get("y") is not None
        if not has_x and not has_y:
            raise ValueError("`stat_boxplot()` requires an x or y aesthetic.")
        mapped = is_mapped_discrete(data, params, main)
        width = params.get("width", self.width)
        if width is None:
            x = d["x"] if "x" in d.columns else pl.Series([0.0])
            width = resolution(x, discrete=True, mapped=mapped) * 0.75
        params["width"] = width
        if "x" in d.columns and not mapped and d["x"].dtype.is_float():
            grouped = (
                "group" in d.columns
                and len(d)
                and d["group"][0] is not None
                and d["group"][0] != _NO_GROUP
            )
            x = d["x"].to_numpy()
            with np.errstate(invalid="ignore"):
                varies = bool(np.any(x != x[0])) if len(x) else False
            if not grouped and varies:
                warnings.warn(
                    f"Continuous {main} aesthetic\n"
                    "ℹ did you forget `aes(group = ...)`?",
                    UserWarning,
                    stacklevel=3,
                )
        return params

    def setup_data(self, data, params):
        """``StatBoxplot$setup_data``: x 0 when absent, and the rows with a
        missing x dropped (``remove_missing``, warning unless ``na.rm``)."""
        flipped = bool(params.get("flipped_aes", False))
        d = flip_data(data, flipped)
        if "x" not in d.columns:
            d = d.with_columns(x=pl.lit(0.0))
        d = remove_missing(d, bool(params.get("na_rm", False)), ["x"], "stat_boxplot")
        return flip_data(d, flipped)

    def compute_group(self, data, params):
        """``StatBoxplot$compute_group``."""
        if "flipped_aes" not in params:
            params = self.setup_params(data, params)
            data = self.setup_data(data, params)
        flipped = bool(params["flipped_aes"])
        d = flip_data(data, flipped)
        y = d["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        qs = [0.0, 0.25, 0.5, 0.75, 1.0]
        w = None
        if "weight" in d.columns:
            from ...models.rq import rq

            w = d["weight"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            mod = rq("y ~ 1", pl.DataFrame({"y": y}), tau=qs, weights=w)
            stats = np.asarray(mod.coefficients, dtype=float).ravel(order="F")
        else:
            stats = np.asarray(r_quantile(y, qs, type=self.quantile_type), dtype=float)
        iqr = stats[3] - stats[1]
        with np.errstate(invalid="ignore"):
            outliers = (y < (stats[1] - self.coef * iqr)) | (
                y > (stats[3] + self.coef * iqr)
            )
        if outliers.any():
            kept = np.concatenate([stats[1:4], y[~outliers]])
            kept = kept[~np.isnan(kept)]
            stats[0], stats[4] = kept.min(), kept.max()
        x = d["x"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        width = params.get("width")
        if "width" in d.columns and len(d):
            width = d["width"][0]
        elif d["x"].n_unique() > 1:
            width = (x.max() - x.min()) * 0.9
        if w is None:
            n = int((~np.isnan(y)).sum())
        else:
            n = r_sum(w[~np.isnan(y) & ~np.isnan(w)])
        notch = 1.58 * iqr / np.sqrt(n)
        df = pl.DataFrame(
            {
                "ymin": [stats[0]],
                "lower": [stats[1]],
                "middle": [stats[2]],
                "upper": [stats[3]],
                "ymax": [stats[4]],
                "outliers": pl.Series(
                    [y[outliers].tolist()], dtype=pl.List(pl.Float64)
                ),
                "notchupper": [stats[2] + notch],
                "notchlower": [stats[2] - notch],
                "x": [r_mean(np.array([x.min(), x.max()]))],
                "width": pl.Series([width], dtype=pl.Float64),
                "relvarwidth": [float(np.sqrt(n))],
                "flipped_aes": [flipped],
            }
        )
        return flip_data(df, flipped)


def stat_boxplot(
    mapping=None,
    data=None,
    *,
    geom="boxplot",
    position="dodge2",
    orientation=None,
    coef=1.5,
    quantile_type=7,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_boxplot``: the layer of :class:`StatBoxplot`,
    drawn as dodged boxplots by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="boxplot",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={
            "orientation": orientation,
            "coef": coef,
            "quantile_type": quantile_type,
            **kwargs,
        },
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )

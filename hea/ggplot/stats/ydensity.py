"""``stat_ydensity()`` — ggplot2's ``StatYdensity`` (stat-ydensity.R): the
density of each group's y by ``compute_density``, over the group's range
(widened by 3 bandwidths unless ``trim``), for ``geom_violin``.

Each group's rows carry the grid as ``y``, its x (the middle of its x
range, which then sets ``width`` to 0.9 of that range, when the group spans
several), and the density columns of ``compute_density``; the
``quantiles`` (type 7 of the data) are added as rows of their own, the
other columns interpolated there. Across the panel, ``violinwidth`` scales
the densities to a largest of 1 (``scale = "area"``), also by the group's
share of the largest count (``"count"``), or each group to its own largest
(``"width"``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rquantile import r_quantile
from ..._rsum import r_mean
from ...R.kernel_density import bw_bcv, bw_nrd, bw_nrd0, bw_SJ, bw_ucv
from ...R.vector import approx
from .._util import arg_match0, flip_data, has_flipped_aes, to_numeric_aes
from .density import compute_density
from .stat import Stat


@dataclass
class StatYdensity(Stat):
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-ydensity.R
    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("weight",)
    bw: object = "nrd0"
    adjust: float = 1.0
    kernel: str = "gaussian"
    trim: bool = True
    scale: str = "area"
    drop: bool = True
    bounds: tuple[float, float] = (-math.inf, math.inf)
    quantiles: object = field(default_factory=lambda: (0.25, 0.5, 0.75))
    orientation: str | None = None
    width: float | None = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatYdensity$setup_params``: the orientation (y the main axis
        unless x is the one given alone, ``orientation = "y"``, or x has
        one value per group), and the deprecated ``draw_quantiles`` taken
        as ``quantiles``."""
        from .._util import check_numeric, deprecate_warn, user_stacklevel

        params = dict(params)
        params["flipped_aes"] = bool(
            has_flipped_aes(
                data,
                {**params, "orientation": self.orientation},
                main_is_orthogonal=True,
                group_has_equal=True,
            )
        )
        if params.get("draw_quantiles") is not None:
            deprecate_warn(
                "The `draw_quantiles` argument of `stat_ydensity()` is deprecated "
                "as of ggplot2 4.0.0.\nℹ Please use the `quantiles` argument instead.",
                stacklevel=user_stacklevel(),
            )
            params["quantiles"] = params["draw_quantiles"]
            check_numeric(params["quantiles"], "quantiles")
        return params

    def compute_panel(self, data, params):
        """``StatYdensity$compute_panel``: each group's density, along the
        flipped axes when flipped, then ``violinwidth`` by ``scale``."""
        if "flipped_aes" not in params:
            params = self.setup_params(data, params)
        flipped = params["flipped_aes"]
        data = super().compute_panel(flip_data(data, flipped), params)
        if len(data) == 0:
            return data
        n = data["n"].cast(pl.Float64).to_numpy()
        if not self.drop and np.any(n < 2):
            warnings.warn(
                "Cannot compute density for groups with fewer than two datapoints.",
                UserWarning,
                stacklevel=2,
            )
        if "density" in data.columns:
            dens = data["density"].cast(pl.Float64).to_numpy()
        else:
            dens = np.full(len(data), np.nan)
        top = float(np.nanmax(dens)) if np.any(~np.isnan(dens)) else -math.inf
        if self.scale == "area":
            vw = dens / top
        elif self.scale == "count":
            vw = dens / top * n / np.max(n)
        else:
            vw = data["scaled"].cast(pl.Float64).to_numpy()
        data = data.with_columns(violinwidth=pl.Series(vw), flipped_aes=pl.lit(flipped))
        return flip_data(data, flipped)

    def compute_group(self, data, params):
        if len(data) < 2:
            if self.drop:
                warnings.warn(
                    "Groups with fewer than two datapoints have been dropped.\n"
                    "ℹ Set `drop = FALSE` to consider such groups for position "
                    "adjustment purposes.",
                    UserWarning,
                    stacklevel=2,
                )
                return pl.DataFrame()
            return pl.DataFrame(
                {
                    "x": data["x"],
                    "n": pl.Series([len(data)] * len(data), dtype=pl.Int32),
                }
            )
        y = to_numeric_aes(data["y"])
        lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
        modifier = 0 if self.trim else 3
        bw = _calc_bw(y, self.bw)
        w = to_numeric_aes(data["weight"]) if "weight" in data.columns else None
        dens = compute_density(
            y,
            w,
            lo - modifier * bw,
            hi + modifier * bw,
            bw=bw,
            adjust=self.adjust,
            kernel=self.kernel,
            bounds=self.bounds,
        )
        dens = dens.with_columns(y=pl.col("x"))
        x = to_numeric_aes(data["x"])
        width = self.width
        if len(np.unique(x)) > 1:
            mid = r_mean(np.array([x.min(), x.max()]))
            dens = dens.with_columns(x=pl.lit(mid, dtype=pl.Float64))
            width = (x.max() - x.min()) * 0.9
        else:
            dens = dens.with_columns(x=pl.lit(float(x[0]), dtype=pl.Float64))
        if width is not None:
            dens = dens.with_columns(width=pl.lit(float(width), dtype=pl.Float64))
        quantiles = params.get("quantiles", self.quantiles)
        if quantiles is not None:
            dens = self._add_quantiles(dens, y, data, quantiles)
        return dens

    def _add_quantiles(
        self, dens: pl.DataFrame, y: np.ndarray, data, quantiles
    ) -> pl.DataFrame:
        """The ``quantiles`` of ``y`` as rows: ``y`` the quantile, every
        other column ``approx``'d from the density's; the grid points equal
        to one dropped, the quantile rows after the rest."""
        probs = np.atleast_1d(np.asarray(quantiles, dtype=float))
        if not (np.all(probs >= 0) and np.all(probs <= 1)):
            raise ValueError("`quantiles` must be between 0 and 1.")
        if "weight" in data.columns:
            warnings.warn(
                "`quantiles` for weighted data is not implemented.",
                UserWarning,
                stacklevel=3,
            )
        qy = r_quantile(y, probs, type=7)
        grid = dens["y"].to_numpy()
        cols = {"y": qy, "quantile": probs}
        for var in dens.columns:
            if var not in cols:
                vals = dens[var].cast(pl.Float64).to_numpy()
                cols[var] = approx(grid, vals, xout=qy, ties="ordered")["y"]
        dens = dens.filter(~pl.col("y").is_in(qy.tolist())).with_columns(
            pl.col("n").cast(pl.Float64)
        )
        return pl.concat(
            [dens, pl.DataFrame(cols).select([*dens.columns, "quantile"])],
            how="diagonal_relaxed",
        )


def _calc_bw(x: np.ndarray, bw) -> float:
    """``calc_bw``: a rule's bandwidth of ``x`` (case ignored), or ``bw``
    as given."""
    if isinstance(bw, str):
        if len(x) < 2:
            raise ValueError(
                "`x` must contain at least 2 elements to select a bandwidth "
                "automatically."
            )
        rule = bw.lower()
        if rule == "nrd0":
            return bw_nrd0(x)
        if rule == "nrd":
            return bw_nrd(x)
        if rule == "ucv":
            return bw_ucv(x)
        if rule == "bcv":
            return bw_bcv(x)
        if rule in ("sj", "sj-ste"):
            return bw_SJ(x, method="ste")
        if rule == "sj-dpi":
            return bw_SJ(x, method="dpi")
        raise ValueError(f"`{bw}` is not a valid bandwidth rule.")
    return bw


def stat_ydensity(
    mapping=None,
    data=None,
    *,
    geom="violin",
    position="dodge",
    orientation=None,
    bw="nrd0",
    adjust=1,
    kernel="gaussian",
    trim=True,
    scale="area",
    drop=True,
    bounds=(-math.inf, math.inf),
    quantiles=(0.25, 0.5, 0.75),
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_ydensity``: the layer of :class:`StatYdensity`,
    drawn as dodged violins by default."""
    from ..layer import layer

    scale = arg_match0(scale, ("area", "count", "width"), "scale")
    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="ydensity",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "bw": bw,
            "adjust": adjust,
            "kernel": kernel,
            "trim": trim,
            "scale": scale,
            "drop": drop,
            "bounds": bounds,
            "quantiles": quantiles,
            **kwargs,
        },
    )

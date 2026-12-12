"""ggplot2's 2-D density stats (stat-density-2d.R): ``StatDensity2d`` and
``StatDensity2dFilled``, MASS's ``kde2d`` per group on a grid over the
panel's scales, then, unless ``contour = FALSE``, StatContour's lines or
StatContourFilled's bands of the density (or of ``ndensity`` or ``count``)
at breaks over the whole layer's range."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import arg_match0, check_length, check_numeric
from .contour import StatContour, StatContourFilled, _r_range_na_rm
from .stat import Stat


def _r_times(a, b) -> np.ndarray:
    """R's ``a * b`` on double vectors: the shorter recycled, with R's
    warning when the longer is not a multiple of it."""
    import warnings

    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size == 0 or b.size == 0:
        return np.zeros(0)
    n = max(a.size, b.size)
    if n % min(a.size, b.size):
        warnings.warn(
            "longer object length is not a multiple of shorter object length",
            UserWarning,
            stacklevel=3,
        )
    return np.resize(a, n) * np.resize(b, n)


def precompute_2d_bw(x, y, h=None, adjust=1) -> np.ndarray:
    """ggplot2's ``precompute_2d_bw``: unless given, ``h`` is MASS's
    ``bandwidth.nrd`` of ``x`` and of ``y`` (four times stats' ``bw.nrd0``
    where that is 0 and there are two or more points), times ``adjust``;
    it must be numeric, of length 2 and positive."""
    from ...R.kernel_density import bandwidth_nrd, bw_nrd0

    if h is None:
        h = np.array([bandwidth_nrd(x), bandwidth_nrd(y)])
        if h[0] == 0 and len(x) > 1:
            h[0] = bw_nrd0(x) * 4
        if h[1] == 0 and len(y) > 1:
            h[1] = bw_nrd0(y) * 4
        h = _r_times(h, adjust)
    check_numeric(h, "h")
    check_length(h, 2, "h")
    hv = np.asarray(h, dtype=float).ravel()
    if (np.isnan(hv) | (hv <= 0)).any():
        raise ValueError(
            "The bandwidth argument `h` must contain numbers larger than 0.\n"
            "ℹ Please set the `h` argument to stricly positive numbers manually."
        )
    return hv


def _is_true(v) -> bool:
    """R's ``isTRUE``: a single logical TRUE."""
    return isinstance(v, (bool, np.bool_)) and bool(v)


@dataclass
class StatDensity2d(Stat):
    """ggplot2's ``StatDensity2d``: per group, MASS's ``kde2d`` on an ``n``
    by ``n`` grid over the panel's x and y scales, the rows of
    ``expand.grid(x, y)`` with ``density``, ``ndensity`` (over the
    highest), ``count`` (times the group's size), ``n``, and ``level`` and
    ``piece`` 1; with ``contour``, the contours of ``contour_var`` at
    breaks over its range in the whole layer."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    default_aes_constant: ClassVar[tuple[str, ...]] = ("colour", "size")
    dropped_aes: ClassVar[tuple[str, ...]] = ()
    # whether the contours are StatContour's lines or StatContourFilled's
    # bands
    contour_type: ClassVar[str] = "lines"
    contour: object = True
    contour_var: object = "density"
    h: object = None
    adjust: object = (1, 1)
    n: object = 100
    bins: object = None
    binwidth: object = None
    breaks: object = None

    def compute_layer(self, data, params, dapply):
        """``StatDensity2d$compute_layer``: the densities of every panel
        (``Stat$compute_layer``); unless ``contour`` is FALSE, ``z`` is
        ``contour_var``'s column, its finite range over all panels sets
        the breaks, and the contour stat's ``compute_panel``, with the
        densities among its dropped aesthetics, runs on each panel, an
        error the warning "Computation failed in `stat_density2d()`."."""
        data = super().compute_layer(data, params, dapply)
        if len(data) == 0 or data.width == 0:
            return pl.DataFrame()
        if not _is_true(True if self.contour is None else self.contour):
            return data
        contour_var = "density" if self.contour_var is None else self.contour_var
        arg_match0(contour_var, ("density", "ndensity", "count"), "contour_var")
        data = data.with_columns(z=pl.col(contour_var))
        z = data["z"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        z_range = _r_range_na_rm(np.where(np.isfinite(z), z, np.nan))
        cls = StatContourFilled if self.contour_type == "bands" else StatContour
        contour_stat = cls(bins=self.bins, binwidth=self.binwidth, breaks=self.breaks)
        contour_stat.dropped_aes = (
            *cls.dropped_aes,
            "density",
            "ndensity",
            "count",
        )
        return dapply(
            data, {"z_range": z_range}, self.try_fetch(contour_stat.compute_panel)
        )

    def compute_group(self, data, params):
        """``StatDensity2d$compute_group``: the bandwidths
        (``precompute_2d_bw``), ``kde2d`` over the scales' ``dimension()``,
        and the grid's rows with the density's columns."""
        from ...R.kernel_density import kde2d

        x = data["x"].cast(pl.Float64).to_numpy()
        y = data["y"].cast(pl.Float64).to_numpy()
        h = precompute_2d_bw(x, y, h=self.h, adjust=self.adjust)
        scales = params.get("scales") or {}
        lims = (*scales["x"].dimension(), *scales["y"].dimension())
        dens = kde2d(x, y, h=h, n=self.n, lims=lims)
        nx = len(data)
        gx, gy = dens["x"], dens["y"]
        density = dens["z"].ravel(order="F")
        group = data["group"][0] if "group" in data.columns else -1
        rows = gx.size * gy.size
        dtype = data["group"].dtype if "group" in data.columns else pl.Int32
        return pl.DataFrame(
            {
                "x": np.tile(gx, gy.size),
                "y": np.repeat(gy, gx.size),
                "density": density,
                "group": pl.Series([group] * rows, dtype=dtype),
                "ndensity": density / np.nanmax(density),
                "count": nx * density,
                "n": pl.Series([nx] * rows, dtype=pl.Int32),
                "level": np.ones(rows),
                "piece": np.ones(rows),
            }
        )


@dataclass
class StatDensity2dFilled(StatDensity2d):
    """ggplot2's ``StatDensity2dFilled``: StatDensity2d with the contours
    as StatContourFilled's bands, filled by ``level``."""

    default_aes_constant: ClassVar[tuple[str, ...]] = ("colour",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {"fill": "level"}
    ordered_vars: ClassVar[tuple[str, ...]] = ("level",)
    contour_type: ClassVar[str] = "bands"


def stat_density_2d(
    mapping=None,
    data=None,
    *,
    geom="density_2d",
    position="identity",
    contour=True,
    contour_var="density",
    h=None,
    adjust=(1, 1),
    n=100,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_density_2d`` (``make_constructor(StatDensity2d)``):
    the layer of :class:`StatDensity2d`, drawn as its contour lines by
    default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="density2d",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "contour": contour,
            "contour_var": contour_var,
            "h": h,
            "adjust": adjust,
            "n": n,
            **kwargs,
        },
    )


stat_density2d = stat_density_2d


def stat_density_2d_filled(
    mapping=None,
    data=None,
    *,
    geom="density_2d_filled",
    position="identity",
    contour=True,
    contour_var="density",
    h=None,
    adjust=(1, 1),
    n=100,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_density_2d_filled``: the layer of
    :class:`StatDensity2dFilled`, drawn as filled bands by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="density2d_filled",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "contour": contour,
            "contour_var": contour_var,
            "h": h,
            "adjust": adjust,
            "n": n,
            **kwargs,
        },
    )


stat_density2d_filled = stat_density_2d_filled

"""``stat_bin_2d()`` and ``stat_bin_hex()``: 2D binning for ``geom_bin_2d``
and ``geom_hex``.

Both bin ``(x, y)`` into rectangular or hexagonal cells and emit one row
per occupied cell with its ``count``, which the fill maps by default
(ggplot2's ``aes(fill = after_stat(count))``). The hexagons are hexbin's
(:mod:`hea.ggplot._hexbin`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rmessage import message
from ..._rsum import r_sum
from .bin import _bincode, compute_bins
from .stat import Stat


def dual_param(x, default=None):
    """ggplot2's ``dual_param`` (stat-bin2d.R): a parameter for x and y
    from one value for both, a pair, or a mapping with ``x`` and ``y``."""
    if x is None:
        return default
    if isinstance(x, dict):
        return x
    if isinstance(x, (tuple, list, np.ndarray)) and len(x) == 2:
        return {"x": x[0], "y": x[1]}
    return {"x": x, "y": x}


def _part(param, axis: str):
    """``param$x`` of a ``dual_param`` result, ``NULL`` for ``NULL``."""
    return None if param is None else param.get(axis)


def tapply_df(x: np.ndarray, index: tuple[np.ndarray, np.ndarray], fun, drop: bool):
    """ggplot2's ``tapply_df(x, index, fun, drop)`` (stat-summary-2d.R) for
    two 1-based integer codes, 0 for NA: every pair of each code's values
    present (``expand.grid`` order, the first fastest), ``fun`` of each
    pair's ``x`` in the rows' order (``split``), an empty pair's too, and
    with ``drop`` the empty pairs left out; a row with a missing code is
    in no pair. Returns the pairs' codes and the values."""
    xb, yb = index
    lx = np.unique(xb[xb > 0])
    ly = np.unique(yb[yb > 0])
    gx = np.tile(lx, ly.size)
    gy = np.repeat(ly, lx.size)
    if gx.size == 0:
        return gx, gy, np.zeros(0)
    ok = (xb > 0) & (yb > 0)
    key = np.searchsorted(ly, yb[ok]) * lx.size + np.searchsorted(lx, xb[ok])
    sizes = np.bincount(key, minlength=gx.size)
    parts = np.split(
        np.asarray(x)[ok][np.argsort(key, kind="stable")], np.cumsum(sizes)[:-1]
    )
    value = _unlist([fun(part) for part in parts], gx.size)
    if drop:
        keep = sizes > 0
        gx, gy, value = gx[keep], gy[keep], value[keep]
    return gx, gy, value


def _unlist(values: list, nrows: int) -> np.ndarray:
    """``out$value <- unlist(values)`` on a data frame of ``nrows`` rows:
    the values' elements in order (integers stay integer), recycled when
    their number divides ``nrows``, else ``$<-.data.frame``'s error."""
    parts = [np.atleast_1d(np.asarray(v)) for v in values]
    flat = np.concatenate(parts) if parts else np.zeros(0)
    if flat.dtype.kind not in "iu":
        flat = flat.astype(float)
    n = flat.size
    if n != nrows:
        if n == 0 or n > nrows or nrows % n:
            noun = "row" if n == 1 else "rows"
            raise ValueError(f"replacement has {n} {noun}, data has {nrows}")
        flat = np.resize(flat, nrows)
    return flat


def bin_loc(breaks: np.ndarray, code: np.ndarray):
    """``bin_loc`` (bin.R): each bin's midpoint and length by its 1-based
    ``code``."""
    left, right = breaks[:-1], breaks[1:]
    return ((left + right) / 2)[code - 1], np.diff(breaks)[code - 1]


def fix_bin_params(params: dict, fun: str, version: str) -> dict:
    """ggplot2's ``fix_bin_params`` (bin.R) for a version past 3.0.0: the
    deprecated ``origin`` taken as ``boundary`` and ``right`` as
    ``closed``, each with lifecycle's warning, and 30 bins, with its
    message, when none of ``breaks``, ``binwidth`` and ``bins`` is
    given."""
    from .._util import deprecate_warn, user_stacklevel

    params = dict(params)
    for old, new in (("origin", "boundary"), ("right", "closed")):
        if params.get(old) is None:
            continue
        deprecate_warn(
            f"The `{old}` argument of `{fun}()` is deprecated as of ggplot2 "
            f"{version}.\nℹ Please use the `{new}` argument instead.",
            stacklevel=user_stacklevel(),
        )
        if old == "origin":
            params["boundary"] = params.pop("origin")
        else:
            params["closed"] = "right" if params.pop("right") is True else "left"
    if all(params.get(k) is None for k in ("breaks", "binwidth", "bins")):
        message(f"`{fun}()` using `bins = 30`. Pick better value `binwidth`.")
        params["bins"] = 30
    return params


@dataclass
class StatSummary2d(Stat):
    """ggplot2's ``StatSummary2d`` (stat-summary-2d.R): x and y binned by
    bin.R's ``compute_bins``, ``fun`` (a function or its name) of the
    ``z`` in each pair of bins, at each bin's centre and with its size."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y", "z")
    dropped_aes: ClassVar[tuple[str, ...]] = ("z",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {"fill": "value"}
    bins: object = 30
    binwidth: object = None
    breaks: object = None
    drop: object = True
    fun: object = "mean"
    fun_args: object = None
    boundary: object = 0
    closed: object = None
    center: object = None
    origin: object = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatSummary2d$setup_params``: ``drop`` a logical (``"none"``
        is ``False``), :func:`fix_bin_params`, and the binning parameters
        per axis (``dual_param``; ``closed`` ``"right"`` on each by
        default)."""
        params = dict(params)
        if isinstance(params.get("drop"), str):
            params["drop"] = params["drop"] != "none"
        params = fix_bin_params(params, self.snake_class(), "4.0.0")
        for v in ("origin", "binwidth", "breaks", "center", "boundary"):
            params[v] = dual_param(params.get(v))
        params["closed"] = dual_param(
            params.get("closed"), {"x": "right", "y": "right"}
        )
        return params

    def compute_group(self, data, params):
        """``StatSummary2d$compute_group``: each axis's bins
        (``compute_bins`` on its scale), the codes of ``bin_cut``,
        :func:`tapply_df` of ``z`` with ``fun(z, **fun_args)``, and each
        pair's bin centres and sizes."""
        from .._util import match_fun

        if "closed" not in params:
            params = self.setup_params(data, params)
        bins = dual_param(params.get("bins", 30), {"x": 30, "y": 30})
        scales = params.get("scales") or {}
        codes, bin_defs = {}, {}
        for axis in ("x", "y"):
            v = data[axis].cast(pl.Float64).fill_null(np.nan).to_numpy()
            b = compute_bins(
                v,
                scales.get(axis),
                _part(params.get("breaks"), axis),
                _part(params.get("binwidth"), axis),
                _part(bins, axis),
                _part(params.get("center"), axis),
                _part(params.get("boundary"), axis),
                _part(params.get("closed"), axis),
            )
            bin_defs[axis] = b
            codes[axis] = _bincode(v, b["fuzzy"], b["right_closed"]) + 1
        fun = match_fun(params.get("fun", "mean"))
        fun_args = params.get("fun_args") or {}
        z = data["z"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        gx, gy, value = tapply_df(
            z,
            (codes["x"], codes["y"]),
            lambda v: fun(v, **fun_args),
            bool(params.get("drop", True)),
        )
        x, width = bin_loc(bin_defs["x"]["breaks"], gx)
        y, height = bin_loc(bin_defs["y"]["breaks"], gy)
        return pl.DataFrame(
            {
                "xbin": pl.Series(gx, dtype=pl.Int32),
                "ybin": pl.Series(gy, dtype=pl.Int32),
                "value": value,
                "x": x,
                "width": width,
                "y": y,
                "height": height,
            }
        )


@dataclass
class StatBin2d(StatSummary2d):
    """ggplot2's ``StatBin2d`` (stat-bin2d.R) on ``StatSummary2d``: the
    weights summed (``fun = "sum"``) in each pair of bins, the boundary
    at 0 unless a centre is given, with the counts' normalisations."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "fill": "count"
    }  # stat-bin2d.R:8
    default_aes_constant: ClassVar[tuple[str, ...]] = ("weight",)
    bins: object = None
    boundary: object = None

    def compute_group(self, data, params):
        """``StatBin2d$compute_group``: ``z`` the weights (1 without),
        ``StatSummary2d$compute_group`` with ``fun = "sum"``, then
        ``count``, ``ncount``, ``density`` and ``ndensity``."""
        if "closed" not in params:
            params = self.setup_params(data, params)
        z = (
            data["weight"].cast(pl.Float64).fill_null(np.nan)
            if "weight" in data.columns
            else pl.Series(np.ones(len(data)))
        )
        data = data.with_columns(z.alias("z"))
        if "weight" in data.columns:
            data = data.drop("weight")
        boundary = params.get("boundary")
        if boundary is None and params.get("center") is None:
            boundary = {"x": 0, "y": 0}
        out = StatSummary2d.compute_group(
            self, data, {**params, "fun": "sum", "fun_args": {}, "boundary": boundary}
        )
        count = out["value"].to_numpy()
        fin = count[~np.isnan(count)]
        top = fin.max() if fin.size else np.nan
        density = count / r_sum(fin)
        dfin = density[~np.isnan(density)]
        dtop = dfin.max() if dfin.size else np.nan
        return out.with_columns(
            count=count,
            ncount=count / top,
            density=density,
            ndensity=density / dtop,
        )


@dataclass
class StatBinhex(Stat):
    """ggplot2's ``StatBinhex`` (stat-binhex.R): the weights (1 each by
    default) summed in hexbin's hexagons of ``binwidth``, by default
    ``bins`` across each scale's ``dimension()``, with the counts'
    normalisations."""

    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-binhex.R
    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "fill": "count"
    }  # stat-binhex.R:7
    default_aes_constant: ClassVar[tuple[str, ...]] = ("weight",)
    binwidth: object = None
    bins: object = 30

    def compute_group(self, data, params):
        """``StatBinhex$compute_group``: ``hexBinSummarise`` of the
        weights with ``sum``, then ``density`` (the sums over their total),
        ``count`` (the sums) and both scaled to a maximum of 1."""
        from .._hexbin import hex_bin_summarise, hex_binwidth

        if len(data) == 0:
            return pl.DataFrame()
        if self.binwidth is None:
            binwidth = hex_binwidth(self.bins, params.get("scales") or {})
        else:
            bw = dual_param(self.binwidth)
            binwidth = (bw["x"], bw["y"])
        wt = (
            data["weight"].to_numpy()
            if "weight" in data.columns
            else np.ones(len(data), dtype=np.int32)
        )
        out = hex_bin_summarise(
            data["x"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
            data["y"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
            wt,
            binwidth,
        )
        value = out["value"]
        total = int(value.sum()) if value.dtype.kind == "i" else r_sum(value)
        density = value / total
        count = (
            pl.Series(value, dtype=pl.Int32)
            if value.dtype.kind == "i"
            else pl.Series(value, dtype=pl.Float64)
        )
        return pl.DataFrame(
            {
                "x": out["x"],
                "y": out["y"],
                "width": out["width"],
                "height": out["height"],
                "density": density,
                "ndensity": density / _max_na_rm(density),
                "count": count,
                "ncount": value / _max_na_rm(value),
            }
        )


def _max_na_rm(v: np.ndarray) -> float:
    """``max(v, na.rm = TRUE)``, ``-Inf`` when nothing is left."""
    fin = v[~np.isnan(v)] if v.dtype.kind == "f" else v
    return float(fin.max()) if fin.size else -np.inf


def stat_bin_2d(
    mapping=None,
    data=None,
    *,
    geom="tile",
    position="identity",
    binwidth=None,
    bins=30,
    breaks=None,
    drop=True,
    boundary=None,
    closed=None,
    center=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_bin_2d``: the layer of :class:`StatBin2d`,
    drawn as tiles by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="bin2d",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={
            "binwidth": binwidth,
            "bins": bins,
            "breaks": breaks,
            "drop": drop,
            "boundary": boundary,
            "closed": closed,
            "center": center,
            **kwargs,
        },
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )


stat_bin2d = stat_bin_2d


def stat_bin_hex(
    mapping=None,
    data=None,
    *,
    geom="hex",
    position="identity",
    binwidth=None,
    bins=30,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_bin_hex``: the layer of :class:`StatBinhex`,
    drawn as hexagons by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="binhex",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={"binwidth": binwidth, "bins": bins, **kwargs},
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )


stat_binhex = stat_bin_hex


@dataclass
class StatSummaryHex(Stat):
    """ggplot2's ``StatSummaryHex`` (stat-summary-hex.R): ``fun`` (a
    function or its name) of the ``z`` in each of hexbin's hexagons of
    ``binwidth``, by default ``bins`` across each scale's
    ``dimension()``."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y", "z")
    dropped_aes: ClassVar[tuple[str, ...]] = ("z",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {"fill": "value"}
    binwidth: object = None
    bins: object = 30
    drop: object = True
    fun: object = "mean"
    fun_args: object = None

    def compute_group(self, data, params):
        """``StatSummaryHex$compute_group``: ``hexBinSummarise`` of ``z``
        with ``fun(z, **fun_args)``, the hexagons whose value is missing
        left out with ``drop``."""
        from .._hexbin import hex_bin_summarise, hex_binwidth
        from .._util import match_fun

        binwidth = params.get("binwidth")
        if binwidth is None:
            binwidth = hex_binwidth(params.get("bins", 30), params.get("scales") or {})
        else:
            bw = dual_param(binwidth)
            binwidth = (bw["x"], bw["y"])
        fun = match_fun(params.get("fun", "mean"))
        out = hex_bin_summarise(
            data["x"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
            data["y"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
            data["z"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
            binwidth,
            fun=fun,
            fun_args=params.get("fun_args") or {},
            drop=bool(params.get("drop", True)),
        )
        return pl.DataFrame(out)


def stat_summary_2d(
    mapping=None,
    data=None,
    *,
    geom="tile",
    position="identity",
    binwidth=None,
    bins=30,
    breaks=None,
    drop=True,
    fun="mean",
    fun_args=None,
    boundary=0,
    closed=None,
    center=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_summary_2d``: ``fun`` (with ``fun_args``) of ``z``
    in each rectangle of x and y bins, drawn as tiles by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat=StatSummary2d(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "binwidth": binwidth,
            "bins": bins,
            "breaks": breaks,
            "drop": drop,
            "fun": fun,
            "fun_args": fun_args,
            "boundary": boundary,
            "closed": closed,
            "center": center,
            "na_rm": na_rm,
            **kwargs,
        },
    )


def stat_summary2d(*args, **kwargs):
    """ggplot2's ``stat_summary2d``: :func:`stat_summary_2d`, after the
    message to use it instead."""
    message("Please use `stat_summary_2d()` instead")
    return stat_summary_2d(*args, **kwargs)


def stat_summary_hex(
    mapping=None,
    data=None,
    *,
    geom="hex",
    position="identity",
    binwidth=None,
    bins=30,
    drop=True,
    fun="mean",
    fun_args=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_summary_hex``: ``fun`` (with ``fun_args``) of
    ``z`` in each hexagon, drawn as hexagons by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat=StatSummaryHex(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "binwidth": binwidth,
            "bins": bins,
            "drop": drop,
            "fun": fun,
            "fun_args": fun_args,
            "na_rm": na_rm,
            **kwargs,
        },
    )

"""ggridges' ridgeline geoms (geoms.R): ``geom_ridgeline``,
``geom_density_ridges`` and ``geom_density_ridges2``.

A ridgeline runs from its baseline ``ymin = y`` to ``ymax = y + scale *
height`` (``GeomRidgeline``); the density ridges first scale every height
by ``iscale``, the y range over ``(n - 1)`` times the panel's (or, without
``panel_scaling``, the layer's) largest height, ``n`` the number of
baselines, so that ``scale = 1`` makes the tallest ridge reach the next
baseline. A ridgeline is cut where its height is below ``min_height``
(``rel_min_height`` of that largest height for the density ridges).

Each group is drawn as ggridges' ``draw_group`` draws it, the group with
the highest baseline first: the filled area, the ``"vline"`` rows as
segments from baseline to ridge, the ridge's line along the top (the whole
outline for ``geom_density_ridges2``), then the ``"point"`` rows as points.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import linewidth_points, r_alpha, r_color
from .geom import Geom


def _ridge_defaults(**over) -> dict:
    """``GeomRidgeline``'s ``default_aes`` (its ``NULL`` entries left out:
    they inherit at draw time)."""
    return {
        "y": 0.0,
        "colour": "black",
        "fill": "grey70",
        "linewidth": 0.5,
        "linetype": 1,
        "min_height": 0.0,
        "scale": 1.0,
        "alpha": None,
        "datatype": "ridgeline",
        "point_shape": 19,
        "point_size": 1.5,
        "point_stroke": 0.5,
        **over,
    }


@dataclass
class GeomRidgeline(Geom):
    default_aes: dict = field(default_factory=_ridge_defaults)
    required_aes: tuple = ("x", "y", "height")
    key_glyph: str = "ridgeline"
    # the NULL entries of ggridges' default_aes, which aesthetics() lists
    # after the others, then its optional_aes
    _NULL_DEFAULTS: ClassVar[tuple[str, ...]] = (
        "point_colour",
        "point_fill",
        "point_alpha",
        "vline_colour",
        "vline_width",
        "vline_linetype",
        "vline_size",
    )
    optional_aes: ClassVar[tuple[str, ...]] = (
        *_NULL_DEFAULTS,
        "point_color",
        "vline_color",
        "vline_width",
        "vline_size",
    )
    extra_params: ClassVar[tuple[str, ...]] = ("jittered_points",)
    closed: ClassVar[bool] = False

    def handle_na(self, data: pl.DataFrame, na_rm: bool) -> pl.DataFrame:
        """``GeomRidgeline$handle_na`` keeps every row; ``draw_group``
        handles ``na.rm``."""
        return data

    def setup_data(
        self, data: pl.DataFrame, params: dict | None = None
    ) -> pl.DataFrame:
        """``GeomRidgeline$setup_data``: ``scale`` and ``min_height`` from
        the parameters or the defaults when not mapped, then ``ymin = y``
        and ``ymax = y + scale * height``."""
        params = _check_size_param(_check_vline_size_param(dict(params or {})))
        data = self._constant(data, params, "scale")
        data = self._constant(data, params, "min_height")
        return data.with_columns(
            ymin=pl.col("y").cast(pl.Float64),
            ymax=pl.col("y").cast(pl.Float64)
            + pl.col("scale").cast(pl.Float64) * pl.col("height").cast(pl.Float64),
        )

    def _constant(self, data: pl.DataFrame, params: dict, name: str) -> pl.DataFrame:
        """``cbind(data, name = params$name)``, else the default, when the
        data has no such column."""
        if name in data.columns:
            return data
        value = params.get(name, self.default_aes[name])
        return data.with_columns(pl.lit(float(value), dtype=pl.Float64).alias(name))

    def draw_layer(self, data: pl.DataFrame, ax, params: dict) -> None:
        self._draw_panel(data, ax, bool(params.get("na_rm", False)))

    def draw_panel(self, data: pl.DataFrame, ax) -> None:
        self._draw_panel(data, ax, False)

    def _draw_panel(self, data: pl.DataFrame, ax, na_rm: bool) -> None:
        """``GeomRidgeline$draw_panel``: the groups by decreasing first
        ``ymin`` (ties in group order), each by :meth:`_draw_group`."""
        if len(data) == 0:
            return
        if "group" in data.columns:
            groups = [
                sub
                for _, sub in data.sort("group", maintain_order=True).group_by(
                    "group", maintain_order=True
                )
            ]
        else:
            groups = [data]
        first = np.array([float(g["ymin"][0]) for g in groups])
        for i in np.argsort(-first, kind="stable"):
            self._draw_group(groups[i], ax, na_rm)

    def _draw_group(self, data: pl.DataFrame, ax, na_rm: bool) -> None:
        """``GeomRidgeline$draw_group``: with ``na_rm``, the rows missing
        ``x``, ``ymin`` or ``ymax`` dropped first."""
        from .._util import polar_arc_interp

        if na_rm:
            data = data.drop_nulls(["x", "ymin", "ymax"]).filter(
                ~pl.col("x").is_nan()
                & ~pl.col("ymin").is_nan()
                & ~pl.col("ymax").is_nan()
            )
        kind = (
            data["datatype"].cast(pl.Utf8)
            if "datatype" in data.columns
            else pl.Series(["ridgeline"] * len(data))
        )
        points = data.filter(kind == "point")
        vlines = data.filter(kind == "vline")
        ridge = data.filter(kind == "ridgeline")
        if len(ridge) == 0:
            self._draw_vlines(vlines, ax)
            self._draw_points(points, ax)
            return
        ridge = ridge.sort(["group", "x"] if "group" in ridge.columns else ["x"])
        x = ridge["x"].cast(pl.Float64).to_numpy()
        ymin = ridge["ymin"].cast(pl.Float64).to_numpy()
        ymax = ridge["ymax"].cast(pl.Float64).to_numpy().copy()
        height = ridge["height"].cast(pl.Float64).to_numpy()
        min_height = ridge["min_height"].cast(pl.Float64).to_numpy()
        with np.errstate(invalid="ignore"):
            ymax[height < min_height] = np.nan
        look = ridge.select(
            [
                c
                for c in ("colour", "fill", "linewidth", "linetype", "alpha")
                if c in ridge.columns
            ]
        )
        if len(look.unique()) > 1:
            raise ValueError("Aesthetics can not vary along a ridgeline")
        aes = look.row(0, named=True) if len(look) else {}
        missing = np.isnan(x) | np.isnan(ymin) | np.isnan(ymax)
        runs = _runs(missing)

        fill = aes.get("fill")
        colour = aes.get("colour")
        lw = linewidth_points(float(aes.get("linewidth", 0.5)))
        lt = aes.get("linetype", 1)
        alpha = r_alpha(aes.get("alpha"))
        for run in runs:
            px = np.concatenate([x[run], x[run][::-1]])
            py = np.concatenate([ymax[run], ymin[run][::-1]])
            if self.closed:
                poly = ax.fill(
                    px,
                    py,
                    facecolor=_fill_alpha(fill, alpha),
                    edgecolor=r_color(colour) if colour is not None else "none",
                    linewidth=lw,
                    linestyle=_lty(lt, lw),
                )
            else:
                poly = ax.fill(px, py, facecolor=_fill_alpha(fill, alpha), linewidth=0)
            polar_arc_interp(ax, *poly)
        self._draw_vlines(vlines, ax)
        if not self.closed and colour is not None:
            for run in runs:
                lines = ax.plot(
                    x[run],
                    ymax[run],
                    color=r_color(colour),
                    linewidth=lw,
                    linestyle=_lty(lt, lw),
                )
                polar_arc_interp(ax, *lines)
        self._draw_points(points, ax)

    def _draw_points(self, data: pl.DataFrame, ax) -> None:
        """``make_point_grob``: at ``(x, ymin)`` with the ``point_``
        aesthetics, colour and fill falling back to the ridge's and the
        alpha to its alpha."""
        from .._glyph import draw_points

        if len(data) == 0:
            return
        n = len(data)
        colour = _col(data, "point_colour", "colour")
        fill = _col(data, "point_fill", "fill")
        alpha = _col(data, "point_alpha", "alpha")
        draw_points(
            ax,
            data["x"].cast(pl.Float64).to_numpy(),
            data["ymin"].cast(pl.Float64).to_numpy(),
            data["point_shape"].to_list()
            if "point_shape" in data.columns
            else [19] * n,
            colour,
            fill,
            alpha,
            data["point_size"].cast(pl.Float64).to_numpy()
            if "point_size" in data.columns
            else np.full(n, 1.5),
            data["point_stroke"].cast(pl.Float64).to_numpy()
            if "point_stroke" in data.columns
            else np.full(n, 0.5),
        )

    def _draw_vlines(self, data: pl.DataFrame, ax) -> None:
        """``make_vline_grob``: ``GeomSegment`` from ``(x, ymin)`` to
        ``(x, ymax)`` without alpha, with the ``vline_`` colour, linetype
        and width over the ridge's."""
        from .segment import GeomSegment

        if len(data) == 0:
            return
        data = _check_size(_check_vline_size(data))
        seg = pl.DataFrame(
            {
                "x": data["x"].cast(pl.Float64),
                "y": data["ymin"].cast(pl.Float64),
                "xend": data["x"].cast(pl.Float64),
                "yend": data["ymax"].cast(pl.Float64),
                "colour": pl.Series(_col(data, "vline_colour", "colour")),
                "linetype": pl.Series(_col(data, "vline_linetype", "linetype")),
                "linewidth": pl.Series(
                    _col(data, "vline_width", "linewidth"), dtype=pl.Float64
                ),
                "alpha": pl.Series([None] * len(data), dtype=pl.Float64),
            }
        )
        GeomSegment().draw_panel(seg, ax)


def _density_ridge_defaults() -> dict:
    out = _ridge_defaults(rel_min_height=0.0, scale=1.8)
    del out["y"], out["min_height"]
    return {
        k: out[k]
        for k in (
            "colour",
            "fill",
            "linewidth",
            "linetype",
            "rel_min_height",
            "scale",
            "alpha",
            "datatype",
            "point_shape",
            "point_size",
            "point_stroke",
        )
    }


@dataclass
class GeomDensityRidges(GeomRidgeline):
    default_aes: dict = field(default_factory=_density_ridge_defaults)
    optional_aes: ClassVar[tuple[str, ...]] = (
        *GeomRidgeline._NULL_DEFAULTS,
        "point_color",
        "vline_color",
        "vline_size",
        "vline_width",
        "weight",
    )
    extra_params: ClassVar[tuple[str, ...]] = ("panel_scaling",)

    def setup_data(
        self, data: pl.DataFrame, params: dict | None = None
    ) -> pl.DataFrame:
        """``GeomDensityRidges$setup_data``: ``iscale``, the y range over
        ``(n - 1) * hmax`` (``hmax`` the largest height of the row's panel,
        or of the layer without ``panel_scaling``; 1 with fewer than two
        baselines), then ``ymin = y``, ``ymax = y + iscale * scale *
        height`` and ``min_height = hmax * rel_min_height``."""
        params = _check_size(_check_vline_size_param(dict(params or {})))
        panel_scaling = params.get("panel_scaling")
        if panel_scaling is None:
            panel_scaling = True
        y = data["y"].cast(pl.Float64)
        height = data["height"].cast(pl.Float64)
        yrange = _max(y) - _min(y)
        n = y.n_unique()
        if n < 2:
            hmax = np.full(len(data), _max(height.fill_nan(None).drop_nulls()))
            iscale = np.ones(len(data))
        else:
            if panel_scaling and "PANEL" in data.columns:
                tops = data.group_by("PANEL").agg(
                    pl.col("height")
                    .cast(pl.Float64)
                    .fill_nan(None)
                    .max()
                    .alias("_hmax")
                )
                hmax = (
                    data.select("PANEL")
                    .join(tops, on="PANEL", how="left")["_hmax"]
                    .to_numpy()
                )
            else:
                hmax = np.full(len(data), _max(height.fill_nan(None).drop_nulls()))
            hmax = np.asarray(hmax, dtype=float)
            iscale = yrange / ((n - 1) * hmax)
        data = data.with_columns(iscale=pl.Series(np.asarray(iscale, dtype=float)))
        data = self._constant(data, params, "scale")
        data = self._constant(data, params, "rel_min_height")
        data = _check_size(_check_vline_size(data))
        scale = data["scale"].cast(pl.Float64).to_numpy()
        rel = data["rel_min_height"].cast(pl.Float64).to_numpy()
        yv = y.to_numpy()
        return data.with_columns(
            ymin=pl.Series(yv),
            ymax=pl.Series(yv + iscale * scale * height.to_numpy()),
            min_height=pl.Series(hmax * rel),
        )


@dataclass
class GeomDensityRidges2(GeomDensityRidges):
    """``GeomDensityRidges2``: the area drawn with the ridge's outline all
    round, and no separate line."""

    closed: ClassVar[bool] = True


def _max(s: pl.Series) -> float:
    """R's ``max`` without ``na.rm``: NA when any value is missing."""
    v = s.cast(pl.Float64)
    if v.null_count() or v.is_nan().any():
        return float("nan")
    return float(v.max()) if len(v) else float("-inf")


def _min(s: pl.Series) -> float:
    v = s.cast(pl.Float64)
    if v.null_count() or v.is_nan().any():
        return float("nan")
    return float(v.min()) if len(v) else float("inf")


def _runs(missing: np.ndarray) -> list[np.ndarray]:
    """The index runs between missing rows (ggridges' polygon ``id``)."""
    runs, start = [], None
    for i, m in enumerate(missing):
        if not m and start is None:
            start = i
        elif m and start is not None:
            runs.append(np.arange(start, i))
            start = None
    if start is not None:
        runs.append(np.arange(start, len(missing)))
    return runs


def _col(data: pl.DataFrame, own: str, fallback: str) -> list:
    """``data$own %||% data$fallback`` (``point_color`` is ``point_colour``
    once the names are standardised)."""
    if own in data.columns:
        return data[own].to_list()
    if fallback in data.columns:
        return data[fallback].to_list()
    return [None] * len(data)


def _fill_alpha(fill, alpha):
    """``fill_alpha(fill, alpha)``: the fill with the alpha applied, none
    for an NA fill."""
    if fill is None:
        return "none"
    from matplotlib.colors import to_rgba

    rgba = to_rgba(r_color(fill))
    return rgba if alpha is None else (*rgba[:3], alpha)


def _lty(lt, lw):
    from ...plot._util import lty_style

    return lty_style(lt, lw)


_SIZE_MSG = (
    "  Use of the `size` aesthetic is deprecated, please use `linewidth` "
    "instead of `size`"
)


def _check_vline_size_param(params: dict) -> dict:
    """ggridges' ``check_vline_size_param``."""
    if "vline_size" in params:
        warnings.warn(
            "  Use of the `vline_size` or `size` aesthetic are deprecated, please "
            "use `linewidth` instead of `size` and `vline_width` instead of "
            "`vline_size`.",
            UserWarning,
            stacklevel=3,
        )
        params["vline_width"] = params["vline_size"]
    return params


def _check_size_param(params: dict) -> dict:
    """ggridges' ``check_size_param``."""
    if "size" in params:
        warnings.warn(_SIZE_MSG + ".", UserWarning, stacklevel=3)
        params["linewidth"] = params["size"]
    return params


def _check_size(data):
    """ggridges' ``check_size`` of the data or the parameters: a ``size``
    without a ``linewidth`` is the linewidth, with the deprecation."""
    if isinstance(data, dict):
        if data.get("linewidth") is None and data.get("size") is not None:
            warnings.warn(_SIZE_MSG, UserWarning, stacklevel=3)
            data["linewidth"] = data["size"]
        return data
    if "linewidth" not in data.columns and "size" in data.columns:
        warnings.warn(_SIZE_MSG, UserWarning, stacklevel=3)
        data = data.with_columns(pl.col("size").alias("linewidth"))
    return data


def _check_vline_size(data: pl.DataFrame) -> pl.DataFrame:
    """ggridges' ``check_vline_size``."""
    if "vline_width" not in data.columns and "vline_size" in data.columns:
        warnings.warn(
            "  Use of the `vline_size` aesthetics is deprecated, please use "
            "`vline_width` instead of `vline_size`.",
            UserWarning,
            stacklevel=3,
        )
        data = data.with_columns(pl.col("vline_size").alias("vline_width"))
    return data


def ridges_layer(
    geom, stat, position, *, mapping, data, na_rm, show_legend, inherit_aes, kwargs
):
    """``layer()`` for the ridgeline geoms and stat: ``geom``, ``stat`` and
    ``position`` resolved by name (ggridges' too), the parameters the geom
    has as aesthetics set as aesthetics and the rest given to the layer,
    whose stat takes its own."""
    from ..layer import Layer, validate_subclass

    geom = validate_subclass(geom, "Geom")
    stat = validate_subclass(stat, "Stat")
    from ..aes import _canon

    known = set(geom.aesthetics())
    aes_params = {k: v for k, v in kwargs.items() if _canon(k) in known}
    geom_params = {k: v for k, v in kwargs.items() if k not in aes_params}
    return Layer(
        geom=geom,
        stat=stat,
        position=validate_subclass(position, "Position"),
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
        inherit_aes=inherit_aes,
        show_legend=show_legend,
        na_rm=na_rm,
    )


def _geom_layer(
    cls, mapping, data, stat, position, na_rm, show_legend, inherit_aes, kwargs
):
    return ridges_layer(
        cls(),
        stat,
        position,
        mapping=mapping,
        data=data,
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        kwargs=kwargs,
    )


def geom_ridgeline(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggridges' ``geom_ridgeline``: ridgelines of given ``height`` above
    the baselines ``y``."""
    return _geom_layer(
        GeomRidgeline,
        mapping,
        data,
        stat,
        position,
        na_rm,
        show_legend,
        inherit_aes,
        kwargs,
    )


def geom_density_ridges(
    mapping=None,
    data=None,
    *,
    stat="density_ridges",
    position="points_sina",
    panel_scaling=True,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggridges' ``geom_density_ridges``: the densities of
    ``stat_density_ridges`` as ridgelines, filled and with a line along the
    top. The stat's parameters (``bandwidth``, ``from_``, ``to``,
    ``jittered_points``, ``quantile_lines``, ``calc_ecdf``, ``quantiles``,
    ``quantile_fun``, ``n``) are the layer's."""
    kwargs["panel_scaling"] = panel_scaling
    return _geom_layer(
        GeomDensityRidges,
        mapping,
        data,
        stat,
        position,
        na_rm,
        show_legend,
        inherit_aes,
        kwargs,
    )


def geom_density_ridges2(
    mapping=None,
    data=None,
    *,
    stat="density_ridges",
    position="points_sina",
    panel_scaling=True,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggridges' ``geom_density_ridges2``: as ``geom_density_ridges``, the
    ridges outlined all round."""
    kwargs["panel_scaling"] = panel_scaling
    return _geom_layer(
        GeomDensityRidges2,
        mapping,
        data,
        stat,
        position,
        na_rm,
        show_legend,
        inherit_aes,
        kwargs,
    )

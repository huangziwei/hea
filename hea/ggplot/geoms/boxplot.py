"""``geom_boxplot()`` — Tukey-style box-and-whisker plots.

Reads the per-group five-number summary produced by :class:`StatBoxplot`;
``setup_data`` (ggplot2's ``GeomBoxplot$setup_data``) gives each box its
extent ``xmin``/``xmax`` and the whiskers' reach over the outliers
(``ymin_final``/``ymax_final``), and ``draw_group`` draws each box as
ggplot2 composes it from GeomPoint, GeomSegment and GeomCrossbar.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import (
    check_bool,
    check_number_decimal,
    compute_data_size,
    deprecate_warn,
    flip_data,
    has_flipped_aes,
    is_mapped_discrete,
)
from ..aes import FromTheme
from .geom import Geom


@dataclass
class GeomBoxplot(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "weight": 1.0,
            "colour": FromTheme("colour %||% col_mix(ink, paper, 0.2)"),
            "fill": FromTheme("fill %||% paper"),
            "size": FromTheme("pointsize"),
            "alpha": None,
            "shape": FromTheme("pointshape"),
            "linetype": FromTheme("bordertype"),
            "linewidth": FromTheme("borderwidth"),
            "width": 0.9,
        }
    )
    required_aes: tuple = (
        "x|y",
        "lower|xlower",
        "upper|xupper",
        "middle|xmiddle",
        "ymin|xmin",
        "ymax|xmax",
    )
    key_glyph: str = "boxplot"

    def setup_params(self, data, params):
        """``GeomBoxplot$setup_params``: a given ``fatten`` deprecated, else
        2; and the orientation."""
        params = dict(params)
        if "fatten" in params:
            deprecate_warn(
                "The `fatten` argument of `geom_boxplot()` is deprecated as of "
                "ggplot2 4.0.0.\nℹ Please use the `median.linewidth` argument "
                "instead."
            )
        else:
            params["fatten"] = 2
        params["flipped_aes"] = bool(has_flipped_aes(data, params))
        return params

    def setup_data(self, data, params=None):
        """``GeomBoxplot$setup_data`` (geom-boxplot.R): in the boxes'
        orientation, the width (the stat's, the layer's, else 0.9 of x's
        resolution), the whiskers' reach over the outliers, and each box's
        ``xmin``/``xmax`` at x ∓ width / 2 (scaled by ``relvarwidth`` over
        its largest with ``varwidth``); ``width`` and ``relvarwidth`` are
        dropped."""
        params = params or {}
        flipped = bool(params.get("flipped_aes", False))
        data = data.with_columns(flipped_aes=pl.lit(flipped))
        data = flip_data(data, flipped)
        if "x" not in data.columns:
            return flip_data(data, flipped)
        main = "y" if flipped else "x"
        data = compute_data_size(
            data,
            params.get("width"),
            default=self.default_aes["width"],
            zero=False,
            discrete=True,
            mapped=is_mapped_discrete(flip_data(data, flipped), params, main),
            panel_ids=params.get("panel_ids"),
        )
        if params.get("outliers") is False and "outliers" in data.columns:
            data = data.drop("outliers")
        if "outliers" in data.columns:
            out = data["outliers"].to_list()
            out_min = np.array([min(o) if o else np.inf for o in out], dtype=float)
            out_max = np.array([max(o) if o else -np.inf for o in out], dtype=float)
            ymin = data["ymin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            ymax = data["ymax"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            data = data.with_columns(
                ymin_final=pl.Series(np.minimum(out_min, ymin)),
                ymax_final=pl.Series(np.maximum(out_max, ymax)),
            )
        x = pl.col("x").cast(pl.Float64)
        half = pl.col("width") / 2
        if params.get("varwidth") and "relvarwidth" in data.columns:
            rel = data["relvarwidth"] / data["relvarwidth"].max()
            data = data.with_columns(relvarwidth=rel)
            half = pl.col("relvarwidth") * pl.col("width") / 2
        data = data.with_columns(xmin=x - half, xmax=x + half).drop("width")
        if "relvarwidth" in data.columns:
            data = data.drop("relvarwidth")
        return flip_data(data, flipped)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer`` and ``Geom$draw_panel``: :meth:`draw_group`
        for each group, in order of the groups, with the layer's
        parameters."""
        if len(data) == 0:
            return
        keys = (
            "lineend",
            "linejoin",
            "fatten",
            "outlier_gp",
            "whisker_gp",
            "staple_gp",
            "median_gp",
            "box_gp",
            "notch",
            "notchwidth",
            "staplewidth",
            "flipped_aes",
        )
        kw = {k: params[k] for k in keys if k in params}
        for g in data["group"].unique().sort(nulls_last=True):
            self.draw_group(data.filter(pl.col("group") == g), ax, **kw)

    def draw_group(
        self,
        data,
        ax,
        lineend="butt",
        linejoin="mitre",
        fatten=2,
        outlier_gp=None,
        whisker_gp=None,
        staple_gp=None,
        median_gp=None,
        box_gp=None,
        notch=False,
        notchwidth=0.5,
        staplewidth=0,
        flipped_aes=False,
    ) -> None:
        """``GeomBoxplot$draw_group`` (geom-boxplot.R): the outliers drawn
        as GeomPoint draws them (``outlier_gp``'s colour, fill, shape, size,
        stroke and alpha over the box's, shape 19, size 1.5 and stroke 0.5
        when neither has one), the staples (``staplewidth``) and whiskers as
        GeomSegment draws them, then the box and the median as GeomCrossbar
        draws them, notched with ``notch``; the ``*_gp`` entries replace
        each part's colour, linetype and linewidth."""
        from ..coords.flip import after_coord, before_coord
        from .errorbar import draw_crossbar
        from .point import GeomPoint
        from .segment import segment_draw_panel

        data, swapped = before_coord(data, ax)
        data = flip_data(data, flipped_aes)
        if len(data) != 1:
            raise ValueError(
                "Can only draw one boxplot per group.\n"
                "ℹ Did you forget `aes(group = ...)`?"
            )
        row = data.row(0, named=True)

        def pick(gp, name, default=None):
            """``gp$name %||% data$name[1] %||% default``: the row's value,
            NA included, whenever the data has the column."""
            v = (gp or {}).get(name)
            if v is not None:
                return v
            return row.get(name, default)

        whiskers = pl.DataFrame(
            {
                "x": [row["x"], row["x"]],
                "xend": [row["x"], row["x"]],
                "y": [row["upper"], row["lower"]],
                "yend": [row["ymax"], row["ymin"]],
                "colour": [pick(whisker_gp, "colour")] * 2,
                "linetype": [pick(whisker_gp, "linetype")] * 2,
                "linewidth": [pick(whisker_gp, "linewidth")] * 2,
                "alpha": pl.Series([None, None], dtype=pl.Float64),
            },
            strict=False,
        )
        box = data.with_columns(
            y=pl.col("middle"),
            ymax=pl.col("upper"),
            ymin=pl.col("lower"),
            ynotchlower=pl.col("notchlower") if notch else pl.lit(np.nan),
            ynotchupper=pl.col("notchupper") if notch else pl.lit(np.nan),
            notchwidth=pl.lit(float(notchwidth)),
        )
        outliers = row.get("outliers") or []
        if outliers:
            k = len(outliers)
            points = pl.DataFrame(
                {
                    "y": outliers,
                    "x": [row["x"]] * k,
                    "colour": [pick(outlier_gp, "colour")] * k,
                    "fill": [pick(outlier_gp, "fill")] * k,
                    "shape": [pick(outlier_gp, "shape", 19)] * k,
                    "size": [pick(outlier_gp, "size", 1.5)] * k,
                    "stroke": [pick(outlier_gp, "stroke", 0.5)] * k,
                    "alpha": pl.Series(
                        [pick(outlier_gp, "alpha")] * k,
                        dtype=pl.Float64,
                    ),
                },
                strict=False,
            )
            GeomPoint().draw_panel(
                after_coord(flip_data(points, flipped_aes), swapped), ax
            )
        if staplewidth != 0:
            lo = (row["xmin"] - row["x"]) * staplewidth + row["x"]
            hi = (row["xmax"] - row["x"]) * staplewidth + row["x"]
            staples = pl.DataFrame(
                {
                    "x": [lo, lo],
                    "xend": [hi, hi],
                    "y": [row["ymax"], row["ymin"]],
                    "yend": [row["ymax"], row["ymin"]],
                    "linetype": [pick(staple_gp, "linetype")] * 2,
                    "linewidth": [pick(staple_gp, "linewidth")] * 2,
                    "colour": [pick(staple_gp, "colour")] * 2,
                    "alpha": pl.Series([None, None], dtype=pl.Float64),
                },
                strict=False,
            )
            segment_draw_panel(
                after_coord(flip_data(staples, flipped_aes), swapped),
                ax,
                lineend=lineend,
            )
        segment_draw_panel(
            after_coord(flip_data(whiskers, flipped_aes), swapped),
            ax,
            lineend=lineend,
        )
        draw_crossbar(
            ax,
            flip_data(box, flipped_aes),
            swapped,
            lineend=lineend,
            linejoin=linejoin,
            fatten=fatten,
            flipped_aes=flipped_aes,
            middle_gp=median_gp,
            box_gp=box_gp,
        )


def geom_boxplot(
    mapping=None,
    data=None,
    *,
    stat="boxplot",
    position="dodge2",
    outliers=True,
    outlier_colour=None,
    outlier_color=None,
    outlier_fill=None,
    outlier_shape=None,
    outlier_size=None,
    outlier_stroke=0.5,
    outlier_alpha=None,
    whisker_colour=None,
    whisker_color=None,
    whisker_linetype=None,
    whisker_linewidth=None,
    staple_colour=None,
    staple_color=None,
    staple_linetype=None,
    staple_linewidth=None,
    median_colour=None,
    median_color=None,
    median_linetype=None,
    median_linewidth=None,
    box_colour=None,
    box_color=None,
    box_linetype=None,
    box_linewidth=None,
    notch=False,
    notchwidth=0.5,
    staplewidth=0,
    varwidth=False,
    na_rm=False,
    orientation=None,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """``geom_boxplot()``: the outliers' and the whiskers', staples',
    median's and box's own colour, linetype and linewidth (``outlier_*``,
    ``whisker_*``, ``staple_*``, ``median_*``, ``box_*``; None takes the
    box's), ``outliers=False`` to leave the outliers out, notches
    (``notch``, ``notchwidth``), staples ``staplewidth`` of the box wide;
    ``varwidth`` scales each box by √n relative to the largest and needs
    dodging to preserve single widths."""
    from ..layer import layer
    from ..positions.dodge import position_dodge2

    if isinstance(position, str):
        if varwidth:
            position = position_dodge2(preserve="single")
    elif getattr(position, "preserve", None) == "total" and varwidth:
        warnings.warn(
            "Can't preserve total widths when `varwidth = TRUE`.",
            UserWarning,
            stacklevel=2,
        )
        position.preserve = "single"

    gp = {
        "outlier_gp": {
            "colour": outlier_color if outlier_color is not None else outlier_colour,
            "fill": outlier_fill,
            "shape": outlier_shape,
            "size": outlier_size,
            "stroke": outlier_stroke,
            "alpha": outlier_alpha,
        },
    }
    for part, colour, color, linetype, linewidth in (
        ("whisker", whisker_colour, whisker_color, whisker_linetype, whisker_linewidth),
        ("staple", staple_colour, staple_color, staple_linetype, staple_linewidth),
        ("median", median_colour, median_color, median_linetype, median_linewidth),
        ("box", box_colour, box_color, box_linetype, box_linewidth),
    ):
        gp[f"{part}_gp"] = {
            "colour": color if color is not None else colour,
            "linetype": linetype,
            "linewidth": linewidth,
        }
    check_number_decimal(staplewidth, "staplewidth")
    check_bool(outliers, "outliers")
    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomBoxplot(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "outliers": outliers,
            **gp,
            "notch": notch,
            "notchwidth": notchwidth,
            "staplewidth": staplewidth,
            "varwidth": varwidth,
            "na_rm": na_rm,
            "orientation": orientation,
            **kwargs,
        },
    )

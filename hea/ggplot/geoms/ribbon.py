"""``geom_ribbon()`` — filled band between ``ymin`` and ``ymax``.

``geom_area()`` is a thin wrapper that injects ``ymin = 0`` and treats ``y``
as ``ymax`` — the canonical "area under a curve" form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.path import Path

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import (
    _r_max,
    arg_match0,
    border_gp,
    cli_collapse,
    column_list,
    fill_rgba,
    flip_data,
    has_flipped_aes,
    polar_arc_interp,
)
from .._util import switch_orientation as _switch_orientation
from ..aes import FromTheme
from .geom import Geom


def ribbon_handle_na(geom, data, na_rm):
    """ggplot2's ``GeomRibbon$handle_na`` (geom-ribbon.R:38-64): rows
    missing the first alternative of a required aesthetic (switched for a
    flipped ribbon) or a non-missing one are dropped, and the groups split
    into runs (``vec_identify_runs`` of the missing flag and the group) so
    the band breaks there."""
    import warnings

    from .._util import detect_missing

    vars = [r.split("|")[0] for r in geom.required_aes]
    if "flipped_aes" in data.columns and bool(
        data["flipped_aes"].fill_null(False).any()
    ):
        vars = [_switch_orientation(v) for v in vars]
    vars += list(geom.non_missing_aes)
    missing = detect_missing(data, vars)
    if not missing.any():
        return data
    change = np.ones(len(data), dtype=bool)
    change[1:] = missing[1:] != missing[:-1]
    if "group" in data.columns:
        g = data["group"].to_numpy()
        change[1:] |= g[1:] != g[:-1]
    data = data.with_columns(group=pl.Series(np.cumsum(change), dtype=pl.Int64))
    data = data.filter(pl.Series(~missing))
    if not na_rm:
        n = int(missing.sum())
        warnings.warn(
            f"Removed {n} row{'' if n == 1 else 's'} containing missing values "
            f"or values outside the scale range (`{geom.snake_class()}()`).",
            UserWarning,
            stacklevel=3,
        )
    return data


@dataclass
class GeomRibbon(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% NA"),
            "fill": FromTheme("fill %||% col_mix(ink, paper, 0.2)"),
            "linewidth": FromTheme("borderwidth"),
            "linetype": FromTheme("bordertype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x|y", "ymin|xmin", "ymax|xmax")
    key_glyph: str = "polygon"

    def setup_params(self, data, params):
        """``GeomRibbon$setup_params``: the orientation, from which range
        is given (``range_is_orthogonal``)."""
        return {
            **params,
            "flipped_aes": bool(
                has_flipped_aes(data, params, range_is_orthogonal=True)
            ),
        }

    def setup_data(self, data, params=None):
        """``GeomRibbon$setup_data``: ``flipped_aes`` recorded, the rows in
        order of ``PANEL``, ``group`` and x, and ``y`` set to ``ymin``
        (``ymax`` without one), along the flipped axes when flipped."""
        flipped = bool((params or {}).get("flipped_aes", False))
        data = flip_data(data.with_columns(flipped_aes=pl.lit(flipped)), flipped)
        if "ymin" not in data.columns and "ymax" not in data.columns:
            lo, hi = ("xmin", "xmax") if flipped else ("ymin", "ymax")
            raise ValueError(f"Either {lo} or {hi} must be given as an aesthetic.")
        data = _order_panel_group_x(data)
        data = data.with_columns(
            y=pl.col("ymin") if "ymin" in data.columns else pl.col("ymax")
        )
        return flip_data(data, flipped)

    def handle_na(self, data, na_rm):
        return ribbon_handle_na(self, data, na_rm)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        parameters."""
        self.draw_panel(
            data,
            ax,
            lineend=params.get("lineend", "butt"),
            linejoin=params.get("linejoin", "round"),
            flipped_aes=bool(params.get("flipped_aes", False)),
            outline_type=params.get("outline_type", "both"),
        )

    def draw_panel(self, data, ax, **params) -> None:
        """``Geom$draw_panel``: :meth:`draw_group` for each group, in order
        of the groups."""
        if len(data) == 0:
            return
        if "group" not in data.columns:
            self.draw_group(data, ax, **params)
            return
        for g in data["group"].unique().sort(nulls_last=True):
            self.draw_group(data.filter(pl.col("group") == g), ax, **params)

    def draw_group(
        self,
        data,
        ax,
        lineend="butt",
        linejoin="round",
        flipped_aes=False,
        outline_type="both",
    ) -> None:
        """``GeomRibbon$draw_group`` (geom-ribbon.R): the band as one
        polygon per run of complete rows (upper edge forwards, lower edge
        back), filled with ``fill_alpha(fill, alpha)``, then its outline
        (``outline.type``) as lines: the upper edge, the lower, both, or for
        ``"full"`` the polygon's own border. The aesthetics must be
        constant, except fill and alpha on a linear coord, which shade the
        band as a gradient along it."""
        data = flip_data(data, flipped_aes)
        data = (
            data.sort("group", maintain_order=True) if "group" in data.columns else data
        )
        names = [
            c
            for c in data.columns
            if c in ("colour", "fill", "linewidth", "linetype", "alpha")
        ]
        aes = {c: _unique0(data[c].to_list()) for c in names}
        non_constant = [c for c in names if len(aes[c]) > 1]
        linear = bool(getattr(ax, "_hea_coord_linear", True))
        if linear:
            non_constant = [c for c in non_constant if c not in ("fill", "alpha")]
        if non_constant:
            raise ValueError(
                f"Aesthetics can not vary along a ribbon: {cli_collapse(non_constant)}."
            )
        x = data["x"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        ymin = data["ymin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        ymax = data["ymax"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        gradient = None
        if len(aes.get("fill", ())) > 1 or len(aes.get("alpha", ())) > 1:
            keep = np.isfinite(x)
            gradient = (
                x[keep],
                fill_rgba(
                    column_list(data, "fill", None), column_list(data, "alpha", None)
                )[keep],
            )
            aes["alpha"] = [None]
        first = {c: v[0] for c, v in aes.items()}

        missing = ~(np.isfinite(x) & np.isfinite(ymin) & np.isfinite(ymax))
        ids = np.cumsum(missing) + 1.0
        ids[missing] = np.nan
        upper_keep = np.ones(len(x), dtype=bool)
        if "align_padding" in data.columns:
            pad = data["align_padding"].to_list()
            upper_keep = np.array([True if v is None else not v for v in pad])
        upper = (x[upper_keep], ymax[upper_keep], ids[upper_keep])
        lower = (x[::-1], ymin[::-1], ids[::-1])

        def pieces(*runs):
            out = {}
            for px, py, pid in runs:
                for k in np.unique(pid[~np.isnan(pid)]):
                    sel = pid == k
                    xy = (py[sel], px[sel]) if flipped_aes else (px[sel], py[sel])
                    out.setdefault(k, []).append(np.c_[xy])
            return out

        polys = [np.vstack(v) for _, v in sorted(pieces(upper, lower).items())]
        full = outline_type == "full"
        edge, widths, styles = border_gp(
            [first.get("colour") if full else None],
            [first.get("linewidth", 0.5) if full else 0.0],
            [first.get("linetype", 1) if full else 1],
            lineend,
        )
        cap, join = CAPSTYLE[lineend], JOINSTYLE[linejoin]
        paths = [Path(np.r_[p, p[:1]], closed=True) for p in polys if len(p) > 1]
        if paths:
            face = fill_rgba([first.get("fill")], [first.get("alpha")])
            coll = PathCollection(
                paths,
                facecolors="none" if gradient is not None else face,
                edgecolors=edge,
                linewidths=widths,
                linestyles=styles,
                capstyle=cap,
                joinstyle=join,
            )
            if gradient is not None:
                _gradient_fill(ax, paths, *gradient, flipped_aes)
            ax.add_collection(coll)
            polar_arc_interp(ax, coll)
        if full:
            return
        arg_match0(outline_type, ("both", "upper", "lower"), "outline.type")
        top = _r_max(ids, na_rm=True)
        lower_lines = (lower[0], lower[1], lower[2] + top)
        runs = {
            "both": (upper, lower_lines),
            "upper": (upper,),
            "lower": (lower_lines,),
        }
        lines = [np.vstack(v) for _, v in sorted(pieces(*runs[outline_type]).items())]
        lines = [line for line in lines if len(line) > 1]
        if not lines or _is_na(first.get("colour")):
            return
        edge, widths, styles = border_gp(
            [first.get("colour")],
            [first.get("linewidth", 0.5)],
            [first.get("linetype", 1)],
            lineend,
        )
        lc = LineCollection(
            lines,
            colors=edge,
            linewidths=widths,
            linestyles=styles,
            capstyle=cap,
            joinstyle=join,
        )
        ax.add_collection(lc)
        polar_arc_interp(ax, lc)
        ax.autoscale_view()


def _is_na(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _unique0(values: list) -> list:
    """vctrs' ``unique0``: the distinct values in order of appearance, NA
    (None or NaN) one of them."""
    out: dict = {}
    for v in values:
        out.setdefault("NA" if _is_na(v) else ("v", v), None if _is_na(v) else v)
    return list(out.values())


def _gradient_fill(ax, paths, pos, colours, flipped) -> None:
    """grid's ``linearGradient`` over the band's bounding box, as
    ``GeomRibbon$draw_group`` makes it: the colours at their positions
    along the band (x, or y when flipped) rescaled to the box, linearly
    between them; drawn as an image clipped to the band."""
    from matplotlib.image import AxesImage
    from matplotlib.transforms import Bbox

    if len(pos) == 0:
        return
    order = np.argsort(pos, kind="stable")
    pos, colours = pos[order], colours[order]
    lo, hi = float(pos.min()), float(pos.max())
    stops = (pos - lo) / (hi - lo) if hi > lo else np.zeros_like(pos)
    n = 1024
    t = (np.arange(n) + 0.5) / n
    rgba = np.stack([np.interp(t, stops, colours[:, k]) for k in range(4)], axis=-1)
    verts = np.vstack([p.vertices for p in paths])
    box = Bbox.from_extents(*verts.min(axis=0), *verts.max(axis=0))
    image = rgba[:, None, :] if flipped else rgba[None, :, :]
    im = AxesImage(ax, interpolation="bilinear", origin="lower")
    im.set_data(image)
    im.set_extent((box.x0, box.x1, box.y0, box.y1))
    im.set_clip_path(Path.make_compound_path(*paths), ax.transData)
    im.set_clip_box(ax.bbox)
    ax.add_image(im)


def _order_panel_group_x(data: pl.DataFrame) -> pl.DataFrame:
    """``data[order(data$PANEL, data$group, data$x), ]``: a stable sort,
    missing values last."""
    keys = [c for c in ("PANEL", "group", "x") if c in data.columns]
    if not keys or len(data) == 0:
        return data
    return data.sort(keys, maintain_order=True, nulls_last=True)


def _first(df, col, default):
    if col not in df.columns or len(df) == 0:
        return default
    val = df[col][0]
    return default if val is None else val


def geom_ribbon(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    orientation=None,
    lineend="butt",
    linejoin="round",
    linemitre=10,
    outline_type="both",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_ribbon``: the band between ``ymin`` and ``ymax`` (or
    ``xmin`` and ``xmax``), its outline drawn by ``outline_type``
    (``"both"``, ``"upper"``, ``"lower"`` or ``"full"``)."""
    from ..layer import layer

    outline_type = _outline_type(outline_type)
    return layer(
        mapping=mapping,
        data=data,
        geom=GeomRibbon(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            "outline_type": outline_type,
            **kwargs,
        },
    )


def _outline_type(outline_type: str) -> str:
    """The constructors' check of ``outline.type``."""
    return arg_match0(outline_type, ("both", "upper", "lower", "full"), "outline.type")


@dataclass
class GeomArea(GeomRibbon):
    required_aes: tuple = ("x", "y")

    def setup_params(self, data, params):
        """``GeomArea$setup_params``: the orientation, x unless given
        (``ambiguous``)."""
        return {
            **params,
            "flipped_aes": bool(has_flipped_aes(data, params, ambiguous=True)),
        }

    def setup_data(self, data, params=None):
        """``GeomArea$setup_data``: ``flipped_aes`` recorded, the rows in
        order of ``PANEL``, ``group`` and x, and the area between 0
        (``ymin``) and ``y`` (``ymax``), along the flipped axes when
        flipped."""
        flipped = bool((params or {}).get("flipped_aes", False))
        data = flip_data(data.with_columns(flipped_aes=pl.lit(flipped)), flipped)
        data = _order_panel_group_x(data).with_columns(
            ymin=pl.lit(0.0), ymax=pl.col("y")
        )
        return flip_data(data, flipped)


def geom_area(
    mapping=None,
    data=None,
    *,
    stat="align",
    position="stack",
    orientation=None,
    outline_type="upper",
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_area``: the area from 0 to ``y``, stacked, its outline
    drawn by ``outline_type`` (the upper edge by default)."""
    from ..layer import layer

    outline_type = _outline_type(outline_type)
    return layer(
        mapping=mapping,
        data=data,
        geom=GeomArea(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "outline_type": outline_type,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )

"""``geom_polygon`` — filled polygons from ``(x, y)`` vertices.

Each row is one vertex; rows are split into polygons by ``group``, a
polygon's vertices in row order, closed. With ``subgroup`` each group is
one path whose subgroups are its rings (holes by the fill ``rule``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl
from matplotlib.collections import PathCollection
from matplotlib.path import Path

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import border_gp, column_list, fill_rgba, polar_arc_interp
from .geom import Geom, mix


@dataclass
class GeomPolygon(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": None,
            "fill": mix(0.2),
            "linewidth": 0.5,
            "linetype": 1,
            "alpha": None,
        }
    )
    required_aes: tuple = ("x", "y")
    # ggplot2's ``subgroup = NULL`` default: an aesthetic without a column
    optional_aes: ClassVar[tuple[str, ...]] = ("subgroup",)
    key_glyph: str = "polygon"

    def handle_na(self, data, na_rm):
        """ggplot2's ``GeomPolygon$handle_na`` keeps every row."""
        return data

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``rule``, ``lineend`` and ``linejoin``."""
        self.draw_panel(
            data,
            ax,
            rule=params.get("rule", "evenodd"),
            lineend=params.get("lineend", "butt"),
            linejoin=params.get("linejoin", "round"),
        )

    def draw_panel(
        self, data, ax, rule="evenodd", lineend="butt", linejoin="round"
    ) -> None:
        """``GeomPolygon$draw_panel``: the rows in order of ``group`` (and
        ``subgroup``), one polygon per group drawn as grid's
        ``polygonGrob`` (or, with subgroups, one ``pathGrob`` path per
        group whose subgroups are its rings, filled by ``rule``), each in
        its first row's ``fill_alpha(fill, alpha)``, ``colour``,
        ``linewidth`` and ``linetype``."""
        if len(data) <= 1:
            return
        if "group" not in data.columns:
            data = data.with_columns(group=pl.lit(1))
        has_sub = "subgroup" in data.columns
        keys = ["group", "subgroup"] if has_sub else ["group"]
        data = data.sort(keys, maintain_order=True, nulls_last=True)
        x = data["x"].cast(pl.Float64).to_numpy()
        y = data["y"].cast(pl.Float64).to_numpy()
        group = data["group"].to_numpy()
        first = np.r_[True, group[1:] != group[:-1]]
        rows = data.filter(pl.Series(first))
        groups = group[first]
        edge, widths, styles = border_gp(
            column_list(rows, "colour", None),
            column_list(rows, "linewidth", 0.5),
            column_list(rows, "linetype", 1),
            lineend,
        )
        fills = fill_rgba(
            column_list(rows, "fill", None), column_list(rows, "alpha", None)
        )
        paths, gp = [], []
        for i, g in enumerate(groups):
            in_g = group == g
            if has_sub:
                ids = _match_unique(data["subgroup"].filter(pl.Series(in_g)).to_list())
                rings = [
                    np.c_[x[in_g][ids == k], y[in_g][ids == k]] for k in np.unique(ids)
                ]
                for ring in rings:
                    if not np.isfinite(ring).all():
                        raise ValueError("non-finite x or y in graphics path")
                if rule == "evenodd":
                    rings = _evenodd_rings(rings)
                paths.append(_compound_path(rings))
                gp.append(i)
            else:
                for run in _finite_runs(x[in_g], y[in_g]):
                    paths.append(Path(np.r_[run, run[:1]], closed=True))
                    gp.append(i)
        if not paths:
            return
        coll = PathCollection(
            paths,
            facecolors=fills[gp],
            edgecolors=edge[gp],
            linewidths=[widths[i] for i in gp],
            linestyles=[styles[i] for i in gp],
            capstyle=CAPSTYLE[lineend],
            joinstyle=JOINSTYLE[linejoin],
            transform=ax.transData,
        )
        ax.add_collection(coll)
        polar_arc_interp(ax, coll)
        ax.update_datalim(np.c_[x, y][np.isfinite(x) & np.isfinite(y)])
        ax.autoscale_view()


def _match_unique(values: list) -> np.ndarray:
    """``match(values, unique0(values))``: each value's position among the
    distinct values in order of appearance."""
    seen: dict = {}
    return np.array([seen.setdefault(v, len(seen)) for v in values], dtype=np.int64)


def _finite_runs(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """grid's ``L_polygon``: a polygon's vertices split at non-finite ones,
    each run of two or more drawn as its own polygon."""
    ok = np.isfinite(x) & np.isfinite(y)
    runs = []
    start = None
    for j in range(len(x)):
        if ok[j] and start is None:
            start = j
        if start is not None and (not ok[j] or j == len(x) - 1):
            end = j if not ok[j] else j + 1
            if end - start > 1:
                runs.append(np.c_[x[start:end], y[start:end]])
            start = None
    return runs


def _signed_area(ring: np.ndarray) -> float:
    xs, ys = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))


def _evenodd_rings(rings: list[np.ndarray]) -> list[np.ndarray]:
    """The rings oriented so that matplotlib's non-zero winding fill paints
    what the even-odd rule does: a ring inside an even number of the others
    counter-clockwise, inside an odd number clockwise."""
    out = []
    for i, ring in enumerate(rings):
        depth = sum(
            Path(other).contains_point(ring[0])
            for j, other in enumerate(rings)
            if j != i and len(other) > 2
        )
        ccw = _signed_area(ring) >= 0
        out.append(ring if ccw == (depth % 2 == 0) else ring[::-1])
    return out


def _compound_path(rings: list[np.ndarray]) -> Path:
    """The rings as one closed compound path."""
    verts, codes = [], []
    for ring in rings:
        verts.extend([*ring, ring[0]])
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(ring) - 1) + [Path.CLOSEPOLY])
    return Path(np.asarray(verts, dtype=float), codes)


def geom_polygon(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    rule="evenodd",
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_polygon``: a filled polygon per group, its vertices
    in the order of the data."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomPolygon(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "rule": rule,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )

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
from ..aes import FromTheme
from .geom import Geom


@dataclass
class GeomPolygon(Geom):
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
        paths, gp, fill_only, stroke_only = [], [], [], []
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
                fill = _evenodd_fill(rings) if rule == "evenodd" else None
                if fill is not None:
                    # the even-odd region filled, then the rings stroked
                    paths.extend([fill, _compound_path(rings)])
                    gp.extend([i, i])
                    stroke_only.append(len(paths) - 1)
                    fill_only.append(len(paths) - 2)
                    continue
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
        faces, edges = fills[gp].copy(), edge[gp].copy()
        line_widths = [widths[i] for i in gp]
        faces[stroke_only] = 0.0
        edges[fill_only] = 0.0
        for k in fill_only:
            line_widths[k] = 0.0
        coll = PathCollection(
            paths,
            facecolors=faces,
            edgecolors=edges,
            linewidths=line_widths,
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


def _ring_edges(rings: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Each ring's edges, the last back to its first point, as ``(n, 4)``
    rows ``x0, y0, x1, y1``, and for each edge its ring and place in it."""
    rows, where = [], []
    for k, ring in enumerate(rings):
        nxt = np.roll(ring, -1, axis=0)
        rows.append(np.c_[ring, nxt])
        where.append(np.c_[np.full(len(ring), k), np.arange(len(ring))])
    return np.concatenate(rows), np.concatenate(where)


def _crossings(e: np.ndarray, where: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The pairs of edges that cross or touch, a ring's neighbouring edges
    excepted, as ``(k, 2)`` indices: candidates overlapping in x found by
    sorting on the left end, kept when their y ranges overlap and each
    edge's ends are not strictly on one side of the other's line."""
    xmin, xmax = np.minimum(e[:, 0], e[:, 2]), np.maximum(e[:, 0], e[:, 2])
    ymin, ymax = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])
    order = np.argsort(xmin, kind="stable")
    hi = np.searchsorted(xmin[order], xmax[order], side="right")
    count = hi - np.arange(1, len(order) + 1)
    out = []
    step = 1 << 20
    starts = np.r_[0, np.cumsum(count)]
    lo_edge = 0
    while lo_edge < len(order):
        hi_edge = int(np.searchsorted(starts, starts[lo_edge] + step, side="right"))
        hi_edge = min(max(hi_edge, lo_edge + 1), len(order))
        sl = slice(lo_edge, hi_edge)
        n_pairs = count[sl]
        a = np.repeat(np.arange(lo_edge, hi_edge), n_pairs)
        b = (
            a
            + 1
            + (np.arange(len(a)) - np.repeat(np.cumsum(n_pairs) - n_pairs, n_pairs))
        )
        i, j = order[a], order[b]
        keep = (ymin[i] <= ymax[j]) & (ymin[j] <= ymax[i])
        i, j = i[keep], j[keep]
        ri, rj = where[i, 0], where[j, 0]
        pi, pj = where[i, 1], where[j, 1]
        n = sizes[ri]
        neighbours = (ri == rj) & (((pi + 1) % n == pj) | ((pj + 1) % n == pi))
        i, j = i[~neighbours], j[~neighbours]

        def side(p, q, r):
            return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (
                r[:, 0] - p[:, 0]
            )

        p1, p2, p3, p4 = e[i, :2], e[i, 2:], e[j, :2], e[j, 2:]
        hit = (side(p3, p4, p1) * side(p3, p4, p2) <= 0) & (
            side(p1, p2, p3) * side(p1, p2, p4) <= 0
        )
        out.append(np.c_[i[hit], j[hit]])
        lo_edge = hi_edge
    return np.concatenate(out) if out else np.empty((0, 2), dtype=np.int64)


def _evenodd_fill(rings: list[np.ndarray]) -> Path | None:
    """The region the even-odd rule fills for rings that cross (one
    another or themselves), as trapezoids in one compound path for
    matplotlib's non-zero fill; None when no two edges cross or touch,
    where orienting the rings by their nesting gives that region
    (:func:`_evenodd_rings`). Between consecutive heights of the vertices
    and crossings no edge crosses another, so the edges spanning such a
    slab, in order of their x across it, bound the region in pairs."""
    rings = [r for r in rings if len(r) > 0]
    if not rings:
        return None
    e, where = _ring_edges(rings)
    sizes = np.array([len(r) for r in rings])
    pairs = _crossings(e, where, sizes)
    if len(pairs) == 0:
        return None
    # the heights where edges cross
    i, j = pairs[:, 0], pairs[:, 1]
    dx1, dy1 = e[i, 2] - e[i, 0], e[i, 3] - e[i, 1]
    dx2, dy2 = e[j, 2] - e[j, 0], e[j, 3] - e[j, 1]
    den = dx1 * dy2 - dy1 * dx2
    ok = den != 0
    t = ((e[j, 0] - e[i, 0]) * dy2 - (e[j, 1] - e[i, 1]) * dx2)[ok] / den[ok]
    y_cross = e[i, 1][ok] + t * dy1[ok]
    events = np.unique(np.r_[e[:, 1], y_cross])
    # each non-horizontal edge in each slab it spans
    sloped = e[:, 1] != e[:, 3]
    e = e[sloped]
    y0, y1 = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])
    first = np.searchsorted(events, y0)
    last = np.searchsorted(events, y1)
    n_slabs = last - first
    edge = np.repeat(np.arange(len(e)), n_slabs)
    slab = first[edge] + (
        np.arange(len(edge)) - np.repeat(np.cumsum(n_slabs) - n_slabs, n_slabs)
    )
    ya, yb = events[slab], events[slab + 1]

    def x_at(y):
        x0, yy0, x1, yy1 = e[edge, 0], e[edge, 1], e[edge, 2], e[edge, 3]
        return x0 + (y - yy0) * (x1 - x0) / (yy1 - yy0)

    xa, xb = x_at(ya), x_at(yb)
    order = np.lexsort((xa + xb, slab))
    slab, xa, xb, ya, yb = slab[order], xa[order], xb[order], ya[order], yb[order]
    start = np.r_[0, np.flatnonzero(np.diff(slab)) + 1]
    rank = np.arange(len(slab)) - np.repeat(start, np.diff(np.r_[start, len(slab)]))
    left = np.flatnonzero(rank % 2 == 0)
    left = left[
        (left + 1 < len(slab))
        & (slab[np.minimum(left + 1, len(slab) - 1)] == slab[left])
    ]
    right = left + 1
    n = len(left)
    verts = np.empty((n * 5, 2))
    verts[0::5] = np.c_[xa[left], ya[left]]
    verts[1::5] = np.c_[xa[right], ya[left]]
    verts[2::5] = np.c_[xb[right], yb[left]]
    verts[3::5] = np.c_[xb[left], yb[left]]
    verts[4::5] = verts[0::5]
    codes = np.tile(
        np.array([Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]),
        n,
    )
    return Path(verts, codes)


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

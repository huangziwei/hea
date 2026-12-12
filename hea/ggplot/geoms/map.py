"""``geom_map()`` — ggplot2's ``GeomMap`` (geom-map.R): the polygons of a
reference map (``map``, with columns ``x``, ``y`` and ``id``, or ``long``,
``lat`` and ``region``) whose ids the data's ``map_id`` names, each in the
aesthetics of the first row naming it. The map does not train the
position scales; ggplot2 has ``expand_limits()`` cover it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from matplotlib.collections import PathCollection
from matplotlib.path import Path

from ...plot._util import CAPSTYLE, JOINSTYLE
from .._util import border_gp, column_list, fill_rgba, polar_arc_interp, stop_input_type
from .polygon import GeomPolygon, _finite_runs, _match_unique


@dataclass
class GeomMap(GeomPolygon):
    required_aes: tuple = ("map_id",)

    def draw_layer(self, data, ax, params) -> None:
        """``Geom$draw_layer``: :meth:`draw_panel` with the layer's
        ``map``, ``lineend`` and ``linejoin``."""
        self.draw_panel(
            data,
            ax,
            map=params["map"],
            lineend=params.get("lineend", "butt"),
            linejoin=params.get("linejoin", "round"),
        )

    def draw_panel(self, data, ax, map=None, lineend="butt", linejoin="round") -> None:
        """``GeomMap$draw_panel``: the data's and the map's rows of the ids
        both have, one polygon per map ``group`` (``id`` without one) in
        order of appearance, the map through the panel's coord as
        ``coord_munch`` takes it (:func:`coord_frame`), each drawn as grid's
        ``polygonGrob`` (split at non-finite vertices) in the ``colour``,
        ``fill_alpha(fill, alpha)`` and ``linewidth`` of the first data row
        naming its id; the linetype is not passed, so every border is
        solid."""
        from ..render import coord_frame

        ids = map["id"].to_list()
        in_map = set(ids)
        common = {v for v in data["map_id"].to_list() if v in in_map}
        data = data.filter(pl.col("map_id").is_in(list(common)))
        keep = np.array([v in common for v in ids], dtype=bool)
        if not keep.any():
            return
        coords = coord_frame(map.filter(pl.Series(keep)), ax)
        group = coords["group"] if "group" in coords.columns else coords["id"]
        grob_id = _match_unique(group.to_list())
        # `!duplicated(grob_id)`: the ids number the groups as they appear
        first = np.unique(grob_id, return_index=True)[1]
        data_ids = data["map_id"].to_list()
        coord_ids = coords["id"].to_list()
        data = data[[data_ids.index(coord_ids[i]) for i in first]]
        edge, widths, styles = border_gp(
            column_list(data, "colour", None),
            column_list(data, "linewidth", 0.5),
            [1] * len(data),
            lineend,
        )
        fills = fill_rgba(
            column_list(data, "fill", None), column_list(data, "alpha", None)
        )
        x = coords["x"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        y = coords["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        paths, gp = [], []
        for k in range(int(grob_id.max()) + 1):
            in_k = grob_id == k
            for run in _finite_runs(x[in_k], y[in_k]):
                paths.append(Path(np.r_[run, run[:1]], closed=True))
                gp.append(k)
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


def _dollar(df: pl.DataFrame, name: str) -> str | None:
    """The column R's ``df$name`` reads (``$.data.frame``): ``name``, else
    the one column whose name starts with it, else none."""
    if name in df.columns:
        return name
    partial = [c for c in df.columns if c.startswith(name)]
    return partial[0] if len(partial) == 1 else None


def geom_map(
    mapping=None,
    data=None,
    *,
    stat="identity",
    map=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_map``: the polygons of ``map`` (a data frame of
    ``x``, ``y`` and ``id``, or ``long``, ``lat`` and ``region``, which
    take their place; ``group`` splits an id into several polygons) for
    the ids the ``map_id`` aesthetic names."""
    from ..layer import layer

    if not isinstance(map, pl.DataFrame) and type(map).__name__ == "DataFrame":
        map = pl.from_pandas(map)
    if not isinstance(map, pl.DataFrame):
        stop_input_type(map, "a data frame", "map")
    for old, new in (("lat", "y"), ("long", "x"), ("region", "id")):
        col = _dollar(map, old)
        if col is not None:
            map = map.with_columns(map[col].alias(new))
    if not all(c in map.columns for c in ("x", "y", "id")):
        raise ValueError("`map` must have the columns `x`, `y`, and `id`.")
    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomMap(),
        position="identity",
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"map": map, "na_rm": na_rm, **kwargs},
    )

"""``geom_path()``, ``geom_line()``, ``geom_step()`` — connected-line geoms.

* ``geom_path()`` connects points in the order they appear in the data.
* ``geom_line()`` connects points sorted by x — what most people want.
* ``geom_step()`` draws a stair-step line (constant pieces between x's).

All three iterate over groups: each unique value of the ``group``
aesthetic gets its own connected line. Aesthetic constants (``colour``,
``size``, ``linetype``, ``alpha``) apply per-group.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import (
    arg_match0,
    flip_data,
    has_flipped_aes,
    linewidth_points,
    with_call,
)
from ..aes import FromTheme
from .geom import Geom


@dataclass
class GeomPath(Geom):
    rename_size: ClassVar[bool] = True
    default_aes: dict = field(
        default_factory=lambda: {
            "colour": FromTheme("colour %||% ink"),
            "linewidth": FromTheme("linewidth"),
            "linetype": FromTheme("linetype"),
            "alpha": None,
        }
    )
    required_aes: tuple = ("x", "y")
    non_missing_aes: ClassVar[tuple[str, ...]] = ("linewidth", "colour", "linetype")
    key_glyph: str = "path"

    lineend: str = "butt"
    linejoin: str = "round"
    linemitre: float = 10.0
    arrow: object = None
    arrow_fill: object = None

    def handle_na(self, data, na_rm):
        """ggplot2's ``GeomPath$handle_na`` (geom-path.R:17-33): within each
        group of each panel only the incomplete rows before the first
        complete one and after the last are dropped; those between break
        the line."""
        return path_handle_na(self, data, na_rm)

    def draw_panel(self, data, ax) -> None:
        """``GeomPath$draw_panel``: the rows in order of ``group``; groups of
        fewer than two rows dropped; one polyline per group in its first
        row's colour, alpha, linewidth and linetype when those are constant
        along every line, else one segment per pair of rows in the first
        row's (an error unless every line is solid); ``arrow``'s heads at
        the ends of each line, or of each run of segments
        (``repair_segment_arrow``)."""
        draw_path(self, data, ax)


def draw_path(geom, data, ax) -> None:
    """``GeomPath$draw_panel`` (geom-path.R:41-121) for ``geom``'s
    ``lineend`` and ``linejoin``."""
    from matplotlib.collections import LineCollection

    from ..._rmessage import message
    from ...plot._util import CAPSTYLE, JOINSTYLE, lty_style
    from .._glyph import _rgba
    from .._util import polar_arc_interp

    n = len(data)
    if n == 0:
        return
    name = geom.snake_class()
    if "group" not in data.columns:
        group = np.full(n, -1)
    elif isinstance(data["group"].dtype, pl.Enum):
        # a factor orders by its codes
        group = data["group"].to_physical().to_numpy()
    else:
        group = data["group"].to_numpy()
    if len(np.unique(group)) == n:
        message(
            f"`{name}()`: Each group consists of only one observation.\n"
            "ℹ Do you need to adjust the group aesthetic?"
        )
    order = np.argsort(group, kind="stable")
    data = data[order]
    group = group[order]
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    keep = counts[inverse] >= 2
    if not keep.all():
        data = data.filter(pl.Series(keep))
        group = group[keep]
    n = len(data)
    if n < 2:
        return

    def col(name, default):
        if name in data.columns:
            return data[name].to_list()
        return [default] * n

    colour = col("colour", "black")
    alpha = col("alpha", None)
    linewidth = col("linewidth", 0.5)
    linetype = col("linetype", "solid")
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], n]
    solid_lines = True
    constant = True
    for a, b in zip(starts, ends):
        lts = set(map(str, linetype[a:b]))
        solid_lines &= len(lts) == 1 and lts <= {"solid", "1"}
        rows = set(zip(colour[a:b], alpha[a:b], linewidth[a:b], linetype[a:b]))
        constant &= len(rows) == 1
    if not solid_lines and not constant:
        # GeomPath$draw_panel's error
        raise with_call(
            ValueError(
                f"`{name}()` can't have varying colour, linewidth, and/or alpha "
                "along the line when linetype isn't solid."
            ),
            "draw_panel",
        )
    x = data["x"].cast(pl.Float64).to_numpy()
    y = data["y"].cast(pl.Float64).to_numpy()
    rgba = _rgba(colour, alpha)
    cap = CAPSTYLE[geom.lineend]
    join = JOINSTYLE[geom.linejoin]
    _path_arrows(geom, data, ax, x, y, group, starts, ends, constant)
    if not constant:
        end = np.zeros(n, dtype=bool)
        end[ends - 1] = True
        first = np.flatnonzero(~end)
        segments = np.stack(
            [np.c_[x[first], y[first]], np.c_[x[first + 1], y[first + 1]]], axis=1
        )
        ax.add_collection(
            LineCollection(
                segments,
                colors=rgba[first],
                linewidths=[linewidth_points(linewidth[i]) for i in first],
                linestyles=[
                    lty_style(linetype[i], linewidth_points(linewidth[i]), geom.lineend)
                    for i in first
                ],
                capstyle=cap,
                joinstyle=join,
            ),
            autolim=True,
        )
        ax.autoscale_view()
        return
    for a, b in zip(starts, ends):
        lines = ax.plot(
            x[a:b],
            y[a:b],
            color=tuple(rgba[a]),
            linewidth=linewidth_points(linewidth[a]),
            linestyle=lty_style(
                linetype[a], linewidth_points(linewidth[a]), geom.lineend
            ),
            solid_capstyle=cap,
            dash_capstyle=cap,
            solid_joinstyle=join,
            dash_joinstyle=join,
        )
        polar_arc_interp(ax, *lines)


def polyline_runs(x, y):
    """grid.c ``gridLines``' runs of a polyline between non-finite
    points: ``(start, stop, start_ok, end_ok)`` for each run of two or
    more points, a head allowed at its start only when it starts the line
    and at its end only when it ends it."""
    runs = []
    n = len(x)
    start = 0
    old = False
    for i in range(n):
        finite = bool(np.isfinite(x[i]) and np.isfinite(y[i]))
        if finite and not old:
            start = i
        elif old and not finite:
            if i - start > 1:
                runs.append((start, i, start == 0, False))
        elif old and i == n - 1:
            runs.append((start, n, start == 0, True))
        old = finite
    return runs


def repair_segment_arrow(arrow, group):
    """ggplot2's ``repair_segment_arrow``: a path drawn as segments keeps
    its arrow only at the ends of each run of a group's segments; a head
    on both ends becomes the first segment's "first" and the last's
    "last", and the other segments' heads have length 0 (angle and type
    are left to recycle over the segments)."""
    from .._unit import Unit, unit

    if arrow is None:
        return None
    change = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    run_len = np.diff(np.r_[change, len(group)]) - 1
    n_groups = len(run_len)
    run_end = np.cumsum(run_len)
    run_start = run_end - run_len + 1
    ends = np.repeat(np.resize(np.asarray(arrow.ends), n_groups), run_len)
    lengths = [
        arrow.length[g % len(arrow.length)]
        for g, k in zip(range(n_groups), run_len)
        for _ in range(k)
    ]
    starts_only = set(run_start.tolist()) - set(run_end.tolist())
    ends_only = set(run_end.tolist()) - set(run_start.tolist())
    both = {k + 1 for k in np.flatnonzero(ends == 3)}
    for k in starts_only & both:
        ends[k - 1] = 1
    for k in ends_only & both:
        ends[k - 1] = 2
    zero = unit(0, "mm")
    for k in starts_only & {k + 1 for k in np.flatnonzero(ends == 2)}:
        lengths[k - 1] = zero
    for k in ends_only & {k + 1 for k in np.flatnonzero(ends == 1)}:
        lengths[k - 1] = zero
    for k in (
        set(range(1, len(lengths) + 1))
        - set(run_start.tolist())
        - set(run_end.tolist())
    ):
        lengths[k - 1] = zero
    return dataclasses.replace(
        arrow,
        ends=tuple(int(e) for e in ends),
        length=Unit(
            tuple(u.values[0] for u in lengths), tuple(u.units[0] for u in lengths)
        ),
    )


def _path_arrows(geom, data, ax, x, y, group, starts, ends, constant) -> None:
    """``arrow``'s heads on GeomPath's grob: on a polyline per group (in
    its first row's gpar), else on the segments of the repaired arrow."""
    from .segment import add_arrows, line_gp

    arrow = getattr(geom, "arrow", None)
    if arrow is None:
        return
    if constant:
        lines = []
        for j, (a, b) in enumerate(zip(starts, ends)):
            for s, e, start_ok, end_ok in polyline_runs(x[a:b], y[a:b]):
                xy = np.column_stack([x[a:b][s:e], y[a:b][s:e]])
                lines.append((j, xy, start_ok, end_ok))
        first = data[starts.tolist()]
        gp = line_gp(
            first,
            arrow_fill=getattr(geom, "arrow_fill", None),
            lineend=geom.lineend,
            linejoin=geom.linejoin,
        )
        add_arrows(ax, lines, arrow, gp)
        return
    n = len(x)
    last = np.zeros(n, dtype=bool)
    last[ends - 1] = True
    rows = np.flatnonzero(~last)
    seg = data[rows.tolist()]
    gp = line_gp(
        seg,
        arrow_fill=getattr(geom, "arrow_fill", None),
        lineend=geom.lineend,
        linejoin=geom.linejoin,
    )
    pts = np.column_stack([x[rows], y[rows], x[rows + 1], y[rows + 1]])
    lines = [
        (k, pts[k].reshape(2, 2), True, True)
        for k in range(len(rows))
        if np.isfinite(pts[k]).all()
    ]
    add_arrows(ax, lines, repair_segment_arrow(arrow, group), gp)


def stairstep(data: pl.DataFrame, direction: str = "hv") -> pl.DataFrame:
    """ggplot2's ``stairstep`` (geom-path.R:302-336): the rows in order of
    ``x``; ``hv`` and ``vh`` alternate the rows' ``x`` and ``y``, ``mid``
    steps at ``x[i] + (x[i+1] - x[i]) / 2``; the other columns from the
    rows the ``x`` came from. No steps for fewer than two rows."""
    direction = arg_match0(direction, ("hv", "vh", "mid"), "direction")
    data = data[np.argsort(data["x"].to_numpy(), kind="stable")]
    n = len(data)
    if n <= 1:
        return data.clear()
    rep2 = np.repeat(np.arange(n), 2)
    xv = data["x"].cast(pl.Float64).to_numpy()
    yv = data["y"].cast(pl.Float64).to_numpy()
    if direction == "vh":
        xs, ys = rep2[:-1], np.r_[0, np.repeat(np.arange(1, n), 2)]
    elif direction == "hv":
        ys, xs = rep2[:-1], np.r_[0, np.repeat(np.arange(1, n), 2)]
    else:
        xs = np.repeat(np.arange(n - 1), 2)
        ys = rep2
    others = [c for c in data.columns if c not in ("x", "y")]
    if direction == "mid":
        gaps = xv[1:] - xv[:-1]
        mid_x = xv[:-1] + gaps / 2
        x = np.r_[xv[0], mid_x[xs], xv[n - 1]]
        y = yv[ys]
        attr_rows = np.r_[0, xs, n - 1]
    else:
        x = xv[xs]
        y = yv[ys]
        attr_rows = xs
    out = pl.DataFrame({"x": x, "y": y})
    if others:
        out = pl.concat([out, data.select(others)[attr_rows]], how="horizontal")
    return out


def _first(df, col, default):
    if col not in df.columns or len(df) == 0:
        return default
    val = df[col][0]
    return default if val is None else val


@dataclass
class GeomLine(GeomPath):
    """ggplot2's ``GeomLine``: a path through the points in order of x (of
    y when ``flipped_aes``)."""

    def setup_params(self, data, params):
        """``GeomLine$setup_params``: the orientation (``ambiguous``)."""
        return {
            **params,
            "flipped_aes": has_flipped_aes(data, params, ambiguous=True),
        }

    def setup_data(self, data, params=None):
        """``GeomLine$setup_data`` (geom-path.R:131-136): ``flipped_aes``,
        then the rows in order of ``PANEL``, ``group`` and ``x``."""
        flipped = bool((params or {}).get("flipped_aes", False))
        data = data.with_columns(pl.lit(flipped).alias("flipped_aes"))
        data = flip_data(data, flipped)
        keys = [c for c in ("PANEL", "group", "x") if c in data.columns]
        if keys and len(data):
            data = data.sort(keys, maintain_order=True, nulls_last=True)
        return flip_data(data, flipped)


@dataclass
class GeomStep(GeomPath):
    """ggplot2's ``GeomStep``: a stairstep through each group's points in
    order of x (of y when ``flipped_aes``)."""

    direction: str = "hv"

    def setup_params(self, data, params):
        """``GeomStep$setup_params``: the orientation (``ambiguous``)."""
        return {
            **params,
            "flipped_aes": has_flipped_aes(data, params, ambiguous=True),
        }

    def draw_layer(self, data, ax, params) -> None:
        """``GeomStep$draw_panel``: each group's ``stairstep`` (``hv`` and
        ``vh`` swapped when flipped), drawn as GeomPath draws."""
        if len(data) == 0:
            return
        flipped = bool((params or {}).get("flipped_aes", False))
        direction = self.direction
        if flipped:
            direction = {"hv": "vh", "vh": "hv"}.get(direction, direction)
        data = flip_data(data, flipped)
        if "group" in data.columns:
            groups = np.unique(data["group"].to_numpy())
            parts = [
                stairstep(data.filter(pl.col("group") == gid), direction)
                for gid in groups
            ]
            data = pl.concat(parts) if parts else data.clear()
        else:
            data = stairstep(data, direction)
        draw_path(self, flip_data(data, flipped), ax)


@dataclass
class GeomFunction(GeomPath):
    """ggplot2's ``GeomFunction``, the path of ``geom_function()``."""

    def draw_panel(self, data, ax) -> None:
        """``GeomFunction$draw_panel``: GeomPath's, with a warning for more
        than one group."""
        import warnings

        if "group" in data.columns and data["group"].n_unique() > 1:
            warnings.warn(
                f"Multiple drawing groups in `{self.snake_class()}()`\n"
                "ℹ Did you use the correct group, colour, or fill aesthetics?",
                UserWarning,
                stacklevel=2,
            )
        draw_path(self, data, ax)


def keep_mid_true(x: np.ndarray) -> np.ndarray:
    """ggplot2's ``keep_mid_true`` (geom-path.R:284-296): true from the
    first true to the last, false outside."""
    idx = np.flatnonzero(x)
    out = np.zeros(len(x), dtype=bool)
    if idx.size:
        out[idx[0] : idx[-1] + 1] = True
    return out


def path_handle_na(geom, data, na_rm):
    """``GeomPath$handle_na``: ``complete.cases`` of the required and
    non-missing aesthetics, ``keep_mid_true`` within each group and panel
    (``vec_ave`` over ``interaction(group, PANEL, drop = TRUE)``)."""
    import warnings

    from .._util import detect_missing

    if len(data) == 0:
        return data
    complete = ~detect_missing(data, [*geom.required_aes, *geom.non_missing_aes])
    keys = [c for c in ("group", "PANEL") if c in data.columns]
    kept = np.zeros(len(data), dtype=bool)
    if keys:
        ids = (
            data.select(keys).with_row_index("_row").group_by(keys, maintain_order=True)
        )
        for rows in ids.agg(pl.col("_row"))["_row"]:
            rows = rows.to_numpy().astype(np.int64)
            kept[rows] = keep_mid_true(complete[rows])
    else:
        kept = keep_mid_true(complete)
    if kept.all():
        return data
    data = data.filter(pl.Series(kept))
    if not na_rm:
        n = int((~kept).sum())
        warnings.warn(
            f"Removed {n} row{'' if n == 1 else 's'} containing missing values or "
            f"values outside the scale range (`{geom.snake_class()}()`).",
            UserWarning,
            stacklevel=3,
        )
    return data


def geom_path(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_path``: the observations joined in the order of the
    data."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomPath(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )


def geom_line(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    orientation=None,
    arrow=None,
    arrow_fill=None,
    lineend="butt",
    linejoin="round",
    linemitre=10,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_line``: the observations joined in the order of x
    (of y when the orientation is y)."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomLine(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "lineend": lineend,
            "linejoin": linejoin,
            "linemitre": linemitre,
            **kwargs,
        },
    )


def geom_step(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    orientation=None,
    lineend="butt",
    linejoin="round",
    linemitre=10,
    arrow=None,
    arrow_fill=None,
    direction="hv",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_step``: the observations joined by steps, horizontal
    first for ``direction = "hv"``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomStep(),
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
            "arrow": arrow,
            "arrow_fill": arrow_fill,
            "direction": direction,
            **kwargs,
        },
    )

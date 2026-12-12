"""ggplot2's ``StatContour`` and ``StatContourFilled`` (stat-contour.R):
the lines where a gridded ``z`` crosses each of the contour breaks, and the
bands between successive breaks, by isoband's marching squares.

A grid whose points run along a slanted line is rotated straight first
(``estimate_contour_angle``, ``rotate_xy``) and its lines rotated back.
The breaks are ``pretty(range(z), 10)`` unless ``bins``, ``binwidth`` or
``breaks`` are given (``contour_breaks``). Each line is one group,
``"<group>-<level>-<line>"``, and each band one group, ``"<group>-<band>"``,
whose rings are its subgroups; the group is a factor whose level the
``piece`` is.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rmath1 import r_cos, r_sin
from .._util import user_stacklevel
from .stat import Stat


def _r_range_na_rm(v: np.ndarray) -> tuple[float, float]:
    """``range(v, na.rm = TRUE)``, ``c(Inf, -Inf)`` with R's two warnings
    when nothing is left."""
    v = v[~np.isnan(v)]
    if v.size:
        return float(v.min()), float(v.max())
    warnings.warn(
        "no non-missing arguments to min; returning Inf",
        UserWarning,
        stacklevel=user_stacklevel(),
    )
    warnings.warn(
        "no non-missing arguments to max; returning -Inf",
        UserWarning,
        stacklevel=user_stacklevel(),
    )
    return math.inf, -math.inf


def _is_numeric(v) -> bool:
    """``is.numeric``: a number or an array of numbers (not a logical)."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    if isinstance(v, (str, bytes)) or callable(v) or v is None:
        return False
    try:
        arr = np.asarray(v)
    except (TypeError, ValueError):
        return False
    return arr.dtype.kind in "iuf"


def contour_breaks(z_range, bins=None, binwidth=None, breaks=None) -> np.ndarray:
    """stat-contour.R's ``contour_breaks``: numeric ``breaks`` as given;
    else ``breaks`` (a function of the range and a bin width) or
    ``fullseq`` over the range rounded out to a tenth of its leading
    digit, with ``bins - 1`` bins (``bins`` if that comes up one short),
    or bins of ``binwidth`` (a tenth of the range by default); with none of
    the three, ``pretty(z_range, 10)``."""
    from ...R.nmath import fprec
    from ...R.vector import pretty
    from ..scales.breaks import fullseq

    if _is_numeric(breaks):
        return np.asarray(breaks, dtype=float).ravel()
    breaks_fun = fullseq
    if callable(breaks):
        breaks_fun = breaks
    elif bins is None and binwidth is None:
        return pretty(np.asarray(z_range, dtype=float), 10)
    z_range = [float(v) for v in np.asarray(z_range, dtype=float).ravel()]
    if bins is not None:
        bins = float(np.asarray(bins).ravel()[0])
        accuracy = fprec(z_range[1] - z_range[0], 1) / 10
        z_range[0] = math.floor(z_range[0] / accuracy) * accuracy
        z_range[1] = math.ceil(z_range[1] / accuracy) * accuracy
        if bins == 1:
            return np.asarray(z_range)
        binwidth = (z_range[1] - z_range[0]) / (bins - 1)
        out = np.asarray(breaks_fun(np.asarray(z_range), binwidth), dtype=float)
        if out.size < bins + 1:
            binwidth = (z_range[1] - z_range[0]) / bins
            out = np.asarray(breaks_fun(np.asarray(z_range), binwidth), dtype=float)
        return out
    if binwidth is None:
        binwidth = (z_range[1] - z_range[0]) / 10
    return np.asarray(breaks_fun(np.asarray(z_range), binwidth), dtype=float)


def contour_deduplicate(data: pl.DataFrame, check=("x", "y", "group", "PANEL")):
    """stat-contour.R's ``contour_deduplicate``: of rows equal in ``x``,
    ``y``, ``group`` and ``PANEL``, only the last kept, with a warning."""
    check = [c for c in check if c in data.columns]
    if not check or len(data) == 0:
        return data
    keep = (
        data.select(pl.struct(check).reverse().is_first_distinct().reverse())
        .to_series()
        .to_numpy()
    )
    k = int((~keep).sum())
    if not k:
        return data
    warnings.warn(
        "Contour data has duplicated x, y coordinates.\n"
        f"ℹ {k} duplicated row{'' if k == 1 else 's'} have been dropped.",
        UserWarning,
        stacklevel=user_stacklevel(),
    )
    return data.filter(pl.Series(keep))


def _unique_in_order(v: np.ndarray) -> np.ndarray:
    """``unique`` of doubles: first appearances, in order."""
    _, first = np.unique(v, return_index=True)
    return v[np.sort(first)]


def estimate_contour_angle(x: np.ndarray, y: np.ndarray) -> float:
    """stat-contour.R's ``estimate_contour_angle``: the most frequent angle
    between consecutive points among the first 20; when that is under half
    of them (unordered points), the angle of the longest edge of
    ``chull``'s hull; 0 when the angle is a multiple of ``pi/2`` within
    ``sqrt(.Machine$double.eps)``."""
    from ..._chull import chull

    hx, hy = x[:20], y[:20]
    all_angles = np.array(
        [math.atan2(b, a) for a, b in zip(np.diff(hx).tolist(), np.diff(hy).tolist())]
    )
    if not all_angles.size:
        raise ValueError("argument is of length zero")
    uniq = _unique_in_order(all_angles)
    freq = np.array([(all_angles == u).sum() for u in uniq.tolist()])
    i = int(np.argmax(freq))
    if freq[i] / freq.sum() < 0.5:
        hull = chull(x, y) - 1
        hull = np.r_[hull, hull[0]]
        dx = np.diff(x[hull])
        dy = np.diff(y[hull])
        i = int(np.argmax(np.sqrt(dx * dx + dy * dy)))
        angle = math.atan2(dy[i], dx[i])
    else:
        angle = float(all_angles[i])
    straight = np.abs(angle - np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) * math.pi)
    if (straight < math.sqrt(2.220446049250313e-16)).any():
        return 0.0
    return angle


def rotate_xy(x: np.ndarray, y: np.ndarray, angle: float):
    """stat-contour.R's ``rotate_xy``: ``(x, y)`` turned by ``angle``,
    each coordinate ``zapsmall``-ed to 13 digits so that ``unique`` sees
    through the rounding; unchanged for an angle of 0."""
    from ..._rformat import r_zapsmall

    if angle == 0:
        return x, y
    c, s = r_cos(angle), r_sin(angle)
    return r_zapsmall(c * x - s * y, 13), r_zapsmall(s * x + c * y, 13)


def _grid_positions(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The sorted unique values of ``v`` and each value's 1-based position
    among them, as ``as.integer(factor(v, levels = sort(unique0(v))))``
    matches them: by ``as.character``, an error when two levels print
    alike."""
    from ..._rformat import r_as_character_double

    levels = np.sort(_unique_in_order(v))
    labels = [r_as_character_double(u) for u in levels.tolist()]
    seen: dict[str, int] = {}
    for k, lab in enumerate(labels, start=1):
        if lab in seen:
            raise ValueError(f"factor level [{k}] is duplicated")
        seen[lab] = k
    return levels, np.searchsorted(levels, v) + 1


def isoband_z_matrix(x, y, z):
    """stat-contour.R's ``isoband_z_matrix`` with ``xyz_to_isolines``'s
    grid: the sorted unique ``x`` and ``y`` and the ``len(y)`` by
    ``len(x)`` raster of ``z``, NA where no point falls, the last point
    winning a cell."""
    gx, x_pos = _grid_positions(x)
    gy, y_pos = _grid_positions(y)
    raster = np.full((int(y_pos.max()), int(x_pos.max())), np.nan)
    raster[y_pos - 1, x_pos - 1] = z
    return gx, gy, raster


def iso_to_geom(
    iso: list[dict], levels: list[str], group, geom: str = "path"
) -> pl.DataFrame | None:
    """stat-contour.R's ``iso_to_geom``: the points of every line (band
    ring) with their ``level`` name, and as ``group`` the factor
    ``"<group>-<item %03d>"`` (levels sorted) whose code is ``piece``; a
    path's group adds ``"-<id %03d>"``, a polygon's ``id`` is its
    ``subgroup``. None, with R's warning, when no level has a line."""
    from ..scales.ordinal import _sort_chr

    lengths = [len(it["x"]) for it in iso]
    if all(n == 0 for n in lengths):
        warnings.warn(
            "`stat_contour()`: Zero contours were generated",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
        return None
    xs = np.concatenate([it["x"] for it in iso])
    ys = np.concatenate([it["y"] for it in iso])
    ids = np.concatenate([it["id"] for it in iso]).astype(np.int64)
    item = np.repeat(np.arange(1, len(iso) + 1), lengths)
    # a line's (band's) points are consecutive, so each run of one label is
    # one group, labelled once
    new_run = np.r_[True, item[1:] != item[:-1]]
    if geom == "path":
        new_run[1:] |= ids[1:] != ids[:-1]
    starts = np.flatnonzero(new_run)
    run = np.cumsum(new_run) - 1
    prefix = "" if group is None else f"{group}-"
    if geom == "path":
        labels = [
            f"{prefix}{i:03d}-{j:03d}"
            for i, j in zip(item[starts].tolist(), ids[starts].tolist())
        ]
    else:
        labels = [f"{prefix}{i:03d}" for i in item[starts].tolist()]
    lv = _sort_chr(list(dict.fromkeys(labels)), na_rm=True)
    code = {g: k for k, g in enumerate(lv, start=1)}
    run_code = np.array([code[g] for g in labels], dtype=np.int32)
    cols = {
        "level": pl.Series(levels, dtype=pl.Utf8).gather(
            np.repeat(np.arange(len(iso)), lengths)
        ),
        "x": xs,
        "y": ys,
        "piece": pl.Series(run_code[run], dtype=pl.Int32),
        "group": pl.Series(labels, dtype=pl.Enum(lv)).gather(run),
    }
    if geom != "path":
        cols["subgroup"] = pl.Series(ids, dtype=pl.Int32)
    return pl.DataFrame(cols)


def pretty_isoband_levels(isoband_levels: list[str], dig_lab: int = 3) -> list[str]:
    """stat-contour.R's ``pretty_isoband_levels``: ``"<low>:<high>"``
    names as ``cut()``'s ``"(<low>, <high>]"``, each end ``format``-ted to
    ``dig_lab`` significant digits, raised until no two breaks print
    alike."""
    import re

    from ..._rformat import r_format_num
    from ...R.coerce import real_from_string

    low = [real_from_string(re.sub(r":.*$", "", s))[0] for s in isoband_levels]
    high = [real_from_string(re.sub(r"^[^:]*:", "", s))[0] for s in isoband_levels]
    breaks = list(dict.fromkeys(v + 0.0 for v in low + high))
    while True:
        labels = r_format_num(breaks, digits=dig_lab, trim=True)
        if len(set(labels)) == len(labels):
            break
        dig_lab += 1
    label_low = r_format_num(low, digits=dig_lab, trim=True)
    label_high = r_format_num(high, digits=dig_lab, trim=True)
    return [f"({a}, {b}]" for a, b in zip(label_low, label_high)]


@dataclass
class StatContour(Stat):
    """ggplot2's ``StatContour``: per group, isoband's lines of ``z`` on the
    ``(x, y)`` grid at each break, with their ``level``, ``nlevel`` (the
    level over the highest) and ``piece``."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y", "z")
    default_aes_after_stat: ClassVar[dict[str, str]] = {"order": "level"}
    dropped_aes: ClassVar[tuple[str, ...]] = ("z", "weight")
    bins: object = None
    binwidth: object = None
    breaks: object = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatContour$setup_params``: ``z_range``, the range of the
        layer's finite ``z``."""
        params = dict(params)
        z = data["z"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        params["z_range"] = _r_range_na_rm(np.where(np.isfinite(z), z, np.nan))
        return params

    def setup_data(self, data, params):
        """``StatContour$setup_data``: ``contour_deduplicate``."""
        return contour_deduplicate(data)

    def compute_group(self, data, params):
        """``StatContour$compute_group``: the grid rotated straight, the
        breaks, ``isoband::isolines`` and ``iso_to_geom``; ``level`` the
        breaks read back from their names, ``nlevel`` scaled to a maximum
        of 1, and the points rotated back."""
        from ..._rformat import r_as_character_double
        from ...R.coerce import real_from_string
        from .._isoband import isolines

        if "z_range" not in params:
            params = self.setup_params(data, params)
        x = data["x"].cast(pl.Float64).to_numpy()
        y = data["y"].cast(pl.Float64).to_numpy()
        z = data["z"].cast(pl.Float64).to_numpy()
        rotation = estimate_contour_angle(x, y)
        x, y = rotate_xy(x, y, -rotation)
        breaks = contour_breaks(
            params["z_range"], self.bins, self.binwidth, self.breaks
        )
        gx, gy, raster = isoband_z_matrix(x, y, z)
        iso = isolines(gx, gy, raster, breaks)
        names = [r_as_character_double(b) for b in breaks.tolist()]
        group = data["group"][0] if "group" in data.columns else None
        path_df = iso_to_geom(iso, names, group)
        if path_df is None:
            _r_range_na_rm(np.zeros(0))
            return pl.DataFrame()
        values = {n: real_from_string(n)[0] for n in dict.fromkeys(names)}
        level = (
            path_df["level"].replace_strict(values, return_dtype=pl.Float64).to_numpy()
        )
        nlevel = level / _r_range_na_rm(level)[1]
        px, py = rotate_xy(path_df["x"].to_numpy(), path_df["y"].to_numpy(), rotation)
        return path_df.with_columns(
            level=pl.Series(level), x=pl.Series(px), y=pl.Series(py)
        ).with_columns(nlevel=pl.Series(nlevel))


def stat_contour(
    mapping=None,
    data=None,
    *,
    geom="contour",
    position="identity",
    bins=None,
    binwidth=None,
    breaks=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_contour``: the layer of :class:`StatContour`,
    drawn as contour lines by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="contour",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "bins": bins,
            "binwidth": binwidth,
            "breaks": breaks,
            **kwargs,
        },
    )


@dataclass
class StatContourFilled(Stat):
    """ggplot2's ``StatContourFilled``: per group, isoband's polygons of
    ``z`` on the ``(x, y)`` grid between successive breaks, with their
    ``level`` (the ordered factor of the bands' ``"(low, high]"`` names),
    ``level_low``, ``level_high``, ``level_mid``, ``nlevel`` (the band's
    top over the highest) and ``piece``."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y", "z")
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "order": "level",
        "fill": "level",
    }
    dropped_aes: ClassVar[tuple[str, ...]] = ("z", "weight")
    ordered_vars: ClassVar[tuple[str, ...]] = ("level",)
    bins: object = None
    binwidth: object = None
    breaks: object = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatContourFilled$setup_params``: ``z_range``, the range of
        the layer's finite ``z``."""
        return StatContour.setup_params(self, data, params, panel_vars)

    def setup_data(self, data, params):
        """``StatContourFilled$setup_data``: ``contour_deduplicate``."""
        return contour_deduplicate(data)

    def compute_group(self, data, params):
        """``StatContourFilled$compute_group``: the grid rotated straight,
        the breaks, ``isoband::isobands`` between each break and the next,
        the bands named by ``pretty_isoband_levels`` and ``iso_to_geom``'s
        polygons; ``level`` ordered by the bands, its ends and middle from
        the breaks, and the points rotated back."""
        from ..._rformat import r_as_character_double
        from .._isoband import band_levels, isobands

        if "z_range" not in params:
            params = self.setup_params(data, params)
        x = data["x"].cast(pl.Float64).to_numpy()
        y = data["y"].cast(pl.Float64).to_numpy()
        z = data["z"].cast(pl.Float64).to_numpy()
        rotation = estimate_contour_angle(x, y)
        x, y = rotate_xy(x, y, -rotation)
        breaks = contour_breaks(
            params["z_range"], self.bins, self.binwidth, self.breaks
        )
        gx, gy, raster = isoband_z_matrix(x, y, z)
        iso = isobands(gx, gy, raster, breaks[:-1], breaks[1:])
        lo, hi = band_levels(breaks[:-1], breaks[1:])
        names = pretty_isoband_levels(
            [
                f"{r_as_character_double(a)}:{r_as_character_double(b)}"
                for a, b in zip(lo.tolist(), hi.tolist())
            ]
        )
        group = data["group"][0] if "group" in data.columns else None
        path_df = iso_to_geom(iso, names, group, geom="polygon")
        if path_df is None:
            _r_range_na_rm(np.zeros(0))
            return pl.DataFrame()
        seen: set[str] = set()
        for k, name in enumerate(names, start=1):
            if name in seen:
                raise ValueError(f"factor level [{k}] is duplicated")
            seen.add(name)
        level = path_df["level"].cast(pl.Enum(names))
        code = level.to_physical().to_numpy().astype(np.int64)
        level_low = breaks[code]
        level_high = breaks[code + 1]
        px, py = rotate_xy(path_df["x"].to_numpy(), path_df["y"].to_numpy(), rotation)
        return path_df.with_columns(
            level=level,
            x=pl.Series(px),
            y=pl.Series(py),
            level_low=pl.Series(level_low),
            level_high=pl.Series(level_high),
            level_mid=pl.Series(0.5 * (level_low + level_high)),
            nlevel=pl.Series(level_high / _r_range_na_rm(level_high)[1]),
        )


def stat_contour_filled(
    mapping=None,
    data=None,
    *,
    geom="contour_filled",
    position="identity",
    bins=None,
    binwidth=None,
    breaks=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_contour_filled``: the layer of
    :class:`StatContourFilled`, drawn as filled bands by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="contour_filled",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "bins": bins,
            "binwidth": binwidth,
            "breaks": breaks,
            **kwargs,
        },
    )

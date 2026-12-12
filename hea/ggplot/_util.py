"""Small helpers for hea.ggplot — color/shape parsing, group computation."""

from __future__ import annotations

import contextlib
import functools
import math
import re
import warnings
from collections.abc import Mapping

import numpy as np
import polars as pl

from .._rbase import r_max as _r_max
from .._rbase import r_min as _r_min
from .._rbase import r_sum as _r_sum
from .._rcolor import code2hex, col2code


class _Waiver:
    """ggplot2's ``waiver()``: one object, which ``copy``, ``deepcopy`` (a
    panel's scales are deep copies) and pickle give back as itself, so that
    :func:`is_waiver` holds on any copy."""

    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return "_WAIVER"

    def __repr__(self) -> str:
        return "waiver()"


_WAIVER = _Waiver()


def waiver():
    """ggplot2's ``waiver()``: an argument's value that asks for its
    default, which the scale, guide or plot works out (a scale's breaks
    from its transform, a title from the scale's name and the plot's
    labels). ``None`` (R's ``NULL``) is the thing's absence instead."""
    return _WAIVER


def is_waiver(x) -> bool:
    """ggplot2's ``is_waiver``."""
    return x is _WAIVER


# ggplot2's ``.pt``: points per millimetre, which turns a size in mm into a
# font size or (through ``gg_par``) a line width ``lwd``; and ``.stroke``,
# the factor of a point's ``stroke``.
PT = 72.27 / 25.4
STROKE = 96 / 25.4


def lwd_points(lwd):
    """The matplotlib width (points, 1/72 inch) of R's line width ``lwd``:
    R's graphics devices draw ``lwd = 1`` 1/96 inch wide."""
    return lwd * (72 / 96)


def linewidth_points(linewidth):
    """The matplotlib width of a ggplot2 ``linewidth`` in mm, which
    ``gg_par`` gives to the device as ``lwd = linewidth * .pt``."""
    return lwd_points(linewidth * PT)


def r_alpha(alpha):
    """An ``alpha`` aesthetic as a matplotlib ``alpha``: None for NA, so
    the colour keeps its own alpha (scales' ``alpha(colour, NA)``)."""
    if alpha is None:
        return None
    alpha = float(alpha)
    return None if np.isnan(alpha) else alpha


def scales_alpha(colour, alpha):
    """scales' ``alpha(colour, alpha)`` as an RGBA tuple: the colour with
    its alpha replaced by ``alpha`` unless that is NA; an NA colour is
    transparent."""
    from matplotlib.colors import to_rgba

    if colour is None:
        return (0.0, 0.0, 0.0, 0.0)
    rgba = to_rgba(r_color(colour))
    a = r_alpha(alpha)
    return rgba if a is None else (rgba[0], rgba[1], rgba[2], a)


def _vector_list(x) -> list:
    """An R vector argument as a list: a scalar (or NA, ``None``) is one
    element."""
    if x is None or isinstance(x, (str, int, float, np.generic)):
        return [x]
    if isinstance(x, pl.Series):
        return x.to_list()
    return list(np.asarray(x, dtype=object).ravel())


def recycle_common(**args) -> dict:
    """scales' ``recycle_common``: the arguments (lists) recycled to their
    one length other than 1, else "Cannot recycle `a` and `b` to a common
    size."."""
    sizes = {k: len(v) for k, v in args.items()}
    if len(set(sizes.values())) == 1:
        return args
    n = set(sizes.values()) - {1}
    if len(n) != 1:
        bad = [f"`{k}`" for k, v in sizes.items() if v != 1]
        raise ValueError(f"Cannot recycle {cli_collapse(bad)} to a common size.")
    size = n.pop()
    return {k: v * size if len(v) == 1 else v for k, v in args.items()}


def _scales_alpha(colour, alpha_):
    from .._farver import decode_rgb, encode_rgb

    vectors = (list, tuple, np.ndarray, pl.Series)
    scalar = not isinstance(colour, vectors) and not isinstance(alpha_, vectors)
    args = recycle_common(colour=_vector_list(colour), alpha=_vector_list(alpha_))
    cols = [
        None if c is None or (isinstance(c, float) and np.isnan(c)) else c
        for c in args["colour"]
    ]
    rgb = decode_rgb(cols, na_value=None)
    a = np.array(
        [np.nan if v is None else float(v) for v in args["alpha"]], dtype=float
    )
    given = ~np.isnan(a)
    rgb[given, 3] = a[given]
    out = encode_rgb(rgb[:, :3], alpha=rgb[:, 3])
    return out[0] if scalar else out


def alpha(colour, alpha=None):
    """scales' ``alpha(colour, alpha = NA)``: each colour (a name, hex, or
    NA as ``None``) with its alpha replaced by ``alpha`` where that is not
    NA, as farver's ``encode_colour`` writes it (``#RRGGBBAA``; a colour of
    a vector whose alpha is 1 as ``#RRGGBB``; an NA colour NA). ``colour``
    and ``alpha`` recycle to a common length. A list of the results, a
    string when both are scalars."""
    return _scales_alpha(colour, alpha)


def fill_alpha(fill, alpha):
    """ggplot2's ``fill_alpha(fill, alpha)`` for colour fills (hea has no
    grid patterns): scales' :func:`alpha`."""
    return _scales_alpha(fill, alpha)


def column_list(data: pl.DataFrame, name: str, default) -> list:
    """``data[[name]]`` as a list, ``default`` for every row when the
    column is absent."""
    if name in data.columns:
        return data[name].to_list()
    return [default] * len(data)


def fill_rgba(fills, alphas) -> np.ndarray:
    """ggplot2's ``fill_alpha(fill, alpha)`` for colour fills as RGBA rows:
    scales' ``alpha``, the fill's alpha replaced unless ``alpha`` is NA, an
    NA fill transparent."""
    from ._glyph import _rgba

    return _rgba(list(fills), list(alphas))


def border_gp(colours, linewidths, linetypes, lineend: str = "butt"):
    """``gg_par(col = colour, lwd = linewidth, lty = linetype)`` as
    matplotlib's edge colours (RGBA rows: the colour's own alpha, which a
    filled geom's ``alpha`` leaves alone; an NA colour transparent), widths
    in points (``linewidth * .pt``; an NA width 0) and dash styles (each
    ``linetype``'s dashes at its width, :func:`hea.plot._util.lty_style`)."""
    from ..plot._util import lty_style
    from ._glyph import _rgba

    colours = list(colours)
    edge = _rgba(colours, [None] * len(colours))
    widths = [
        0.0 if w is None or np.isnan(float(w)) else linewidth_points(float(w))
        for w in linewidths
    ]
    styles = [lty_style(t, w, lineend) for t, w in zip(linetypes, widths)]
    return edge, widths, styles


def _element_field(element, given: dict, name: str):
    """``modify_list(element_gp, gp)``'s value for ``name``: the one
    ``element_grob`` is given, else the element's."""
    return given[name] if name in given else getattr(element, name, None)


def _gp_lwd(linewidth) -> float:
    """``gg_par``'s ``lwd = linewidth * .pt`` in points (an NA width 0)."""
    if linewidth is None or (isinstance(linewidth, float) and np.isnan(linewidth)):
        return 0.0
    return linewidth_points(float(linewidth))


def _gp_lty(linetype):
    """``gg_par``'s ``lty``: an NA linetype blank (0), none solid."""
    if linetype is None:
        return 1
    if isinstance(linetype, float) and np.isnan(linetype):
        return 0
    return linetype


def element_rect_gp(element, **given) -> dict:
    """``element_grob``'s ``gp`` of an ``element_rect``, ``gg_par(lwd =
    linewidth, col = colour, fill, lty = linetype, linejoin)`` with the
    element's fields where ``given`` (``element_grob``'s own arguments,
    such as ``fill = NA``) sets none, as a matplotlib patch's properties:
    the face and edge colours (NA transparent), the edge's width in
    points, its dashes and join, grid's ``linejoin`` (round) where the
    element has none, and grid's ``lineend`` (round) capping the dashes."""
    from ..plot._util import CAPSTYLE, JOINSTYLE, lty_style
    from ._glyph import _rgba

    face, edge = _rgba(
        [
            _element_field(element, given, "fill"),
            _element_field(element, given, "colour"),
        ],
        [None, None],
    )
    width = _gp_lwd(_element_field(element, given, "linewidth"))
    join = _element_field(element, given, "linejoin") or "round"
    return {
        "facecolor": tuple(face),
        "edgecolor": tuple(edge),
        "linewidth": width,
        "linestyle": lty_style(
            _gp_lty(_element_field(element, given, "linetype")), width, "round"
        ),
        "joinstyle": JOINSTYLE[join],
        "capstyle": CAPSTYLE["round"],
    }


def element_line_gp(element, **given) -> dict:
    """``element_grob``'s ``gp`` of an ``element_line``, ``gg_par(col =
    colour, lwd = linewidth, lty = linetype, lineend, linejoin)`` with the
    element's fields where ``given`` sets none, as a matplotlib line's
    properties: the colour (NA transparent), width in points, dashes, cap
    and join (grid's round where the element has none)."""
    from ..plot._util import CAPSTYLE, JOINSTYLE, lty_style
    from ._glyph import _rgba

    (colour,) = _rgba([_element_field(element, given, "colour")], [None])
    width = _gp_lwd(_element_field(element, given, "linewidth"))
    end = _element_field(element, given, "lineend") or "round"
    join = _element_field(element, given, "linejoin") or "round"
    return {
        "color": tuple(colour),
        "linewidth": width,
        "linestyle": lty_style(
            _gp_lty(_element_field(element, given, "linetype")), width, end
        ),
        "capstyle": CAPSTYLE[end],
        "joinstyle": JOINSTYLE[join],
    }


def polar_arc_interp(ax, *artists, steps: int = 100) -> None:
    """Enable arc-edge tessellation on polar axes.

    matplotlib's ``PolarTransform.transform_path_non_affine`` substitutes
    ``Path.arc()`` (CURVE4) segments for constant-r ``LINETO`` edges and
    radial lines for constant-θ ``LINETO`` edges — but **only** when the
    path's ``_interpolation_steps`` is not 1. ``ax.bar`` Rectangle paths
    set this to 100 by default; ``ax.plot`` Line2D and
    ``ax.fill_between`` PolyCollection paths set it to 1, so paths and
    ribbons render as chord polylines between consecutive data points.

    Call this on the artists returned by ``ax.plot`` / ``ax.fill_between``
    on a polar axes to lift them to the same arc-edged behaviour
    matplotlib gives bars. No-op when ``ax`` is not polar.

    Accepts ``Line2D`` instances (single path via ``.get_path()``) and
    ``PolyCollection`` instances (multiple paths via ``.get_paths()``).
    ``ax.plot`` returns a list of ``Line2D`` — unpack with ``*``.
    """
    if getattr(ax, "name", None) != "polar":
        return
    for a in artists:
        if hasattr(a, "get_paths"):
            for p in a.get_paths():
                p._interpolation_steps = steps
        else:
            a.get_path()._interpolation_steps = steps


def to_numeric_aes(s: pl.Series) -> np.ndarray:
    """Coerce a Series mapped to a numeric aesthetic (x / y / size / …)
    into a 1-D float ndarray, mirroring ggplot2's ``mapped_discrete`` but
    in Python's 0-based convention.

    ggplot2 silently lets a factor or string column flow into a continuous
    aesthetic by mapping it to its integer level codes; in R that's
    1-based (N→1, Y→2). hea uses 0-based codes (N→0, Y→1) — consistent
    with polars ``to_physical()``, numpy indexing, and the rest of hea —
    so a binary response lands on the natural ``[0, 1]`` axis without
    extra subtraction.

    Rules, by dtype:

    * Numeric (Int / Float) — cast to float, NaN preserved.
    * Boolean               — cast to float (False→0.0, True→1.0).
    * Enum / Categorical    — polars ``to_physical()`` codes (0-based).
    * String / Utf8         — alphabetical sort of unique values as the
                              implicit factor order, then physical codes
                              (0-based).

    Other dtypes raise ``TypeError``.
    """
    dt = s.dtype
    if dt.is_numeric():
        return s.cast(pl.Float64).to_numpy()
    if dt == pl.Boolean:
        return s.cast(pl.Float64).to_numpy()
    if isinstance(dt, (pl.Enum, pl.Categorical)):
        return s.to_physical().to_numpy().astype(float)
    if dt == pl.String or dt == pl.Utf8:
        levels = sorted(s.drop_nulls().unique().to_list())
        coded = s.cast(pl.Enum(levels))
        return coded.to_physical().to_numpy().astype(float)
    raise TypeError(f"cannot coerce {dt} to a numeric aesthetic; cast first.")


def fortify(data):
    """ggplot2's ``fortify`` of a plot's or a layer's data: a data frame
    or a function as it is (None for none); a grouped frame (dplyr's
    ``grouped_df``, hea.tidy's ``GroupBy``) ungrouped, with its rows'
    ``group_indices`` (1-based, the groups ordered by their keys, missing
    keys last) in a ``.group`` column (``fortify.grouped_df``)."""
    from ..tidy.groupby import GroupBy

    if not isinstance(data, GroupBy):
        return data
    df, by = data.ungroup(), data.groups
    keys = (
        df.select(by)
        .unique()
        .sort(by, nulls_last=True)
        .with_row_index(".group", offset=1)
        .with_columns(pl.col(".group").cast(pl.Int32))
    )
    return (
        df.with_row_index("..row")
        .join(keys, on=by, how="left", nulls_equal=True)
        .sort("..row")
        .drop("..row")
    )


def to_series(x, length: int, name: str = "value") -> pl.Series:
    """Coerce a scalar / array / Series into a polars Series of given length.

    Length-1 Series broadcast to ``length`` — covers the "constant
    computed from data" idiom, e.g. ``geom_tile(fill=pl.len())``
    where the Expr evaluates to a single number that we want every
    row to share. Mirrors :func:`numpy.asarray` 0-dim broadcasting
    one level up at the Series boundary.
    """
    if isinstance(x, pl.Series):
        if len(x) == 1 and length != 1:
            return pl.Series(name=name, values=[x[0]] * length, dtype=x.dtype)
        if len(x) != length:
            raise ValueError(
                f"length mismatch: aes value has {len(x)} rows, data has {length}"
            )
        return x.alias(name)
    arr = np.asarray(x)
    if arr.ndim == 0:
        arr = np.repeat(arr, length)
    if len(arr) != length:
        raise ValueError(
            f"length mismatch: aes value has {len(arr)} rows, data has {length}"
        )
    if arr.dtype == object:
        # dates, date-times and times keep their polars type (numpy holds
        # them as objects); values polars cannot type stay objects
        try:
            return pl.Series(name=name, values=arr.tolist())
        except (TypeError, pl.exceptions.PolarsError):
            pass
    return pl.Series(name=name, values=arr)


_GGPLOT_SHAPE_NAMES: dict[str, tuple[str, str]] = {
    "square open": ("s", "open"),
    "circle open": ("o", "open"),
    "triangle open": ("^", "open"),
    "plus": ("+", "stroke"),
    "cross": ("x", "stroke"),
    "diamond open": ("D", "open"),
    "triangle down open": ("v", "open"),
    "square cross": ("$⊠$", "solid"),  # ⊠
    "asterisk": ("*", "solid"),
    "diamond plus": ("$⟐$", "solid"),  # ⟐
    "circle plus": ("$⊕$", "solid"),  # ⊕
    "star": ("*", "solid"),
    "square plus": ("$⊞$", "solid"),  # ⊞
    "circle cross": ("$⊗$", "solid"),  # ⊗
    "square triangle": ("$⧈$", "solid"),  # ⧈
    "triangle square": ("$⧈$", "solid"),
    "square": ("s", "solid"),
    "circle small": (".", "solid"),
    "triangle": ("^", "solid"),
    "diamond": ("D", "solid"),
    "circle": ("o", "solid"),
    "bullet": (".", "solid"),
    "circle filled": ("o", "fillable"),
    "square filled": ("s", "fillable"),
    "diamond filled": ("D", "fillable"),
    "triangle filled": ("^", "fillable"),
    "triangle down filled": ("v", "fillable"),
}

_R_PCH_TO_NAME: dict[int, str] = {
    0: "square open",
    1: "circle open",
    2: "triangle open",
    3: "plus",
    4: "cross",
    5: "diamond open",
    6: "triangle down open",
    7: "square cross",
    8: "asterisk",
    9: "diamond plus",
    10: "circle plus",
    11: "star",
    12: "square plus",
    13: "circle cross",
    14: "square triangle",
    15: "square",
    16: "circle small",
    17: "triangle",
    18: "diamond",
    19: "circle",
    20: "bullet",
    21: "circle filled",
    22: "square filled",
    23: "diamond filled",
    24: "triangle filled",
    25: "triangle down filled",
}


def r_shape(shape):
    """Translate a ggplot2 / R shape value to ``(matplotlib_marker, fill_mode)``.

    Accepts:
      * ggplot2 shape NAME (``"circle open"``, ``"square filled"``, …)
      * R pch INTEGER (0–25)
      * matplotlib marker (passed through; e.g. ``"o"``, ``"^"``)

    Returns a ``(marker, fill_mode)`` tuple. ``fill_mode`` controls how the
    geom should colour the marker — see ``_GGPLOT_SHAPE_NAMES`` above.
    Unknown values fall through as ``(value, "solid")`` so existing
    matplotlib-flavoured callers keep working.
    """
    if shape is None:
        return ("o", "solid")
    if isinstance(shape, str):
        if shape in _GGPLOT_SHAPE_NAMES:
            return _GGPLOT_SHAPE_NAMES[shape]
        return (shape, "solid")
    if isinstance(shape, (bool, np.bool_)):
        return (shape, "solid")
    if isinstance(shape, (int, np.integer)):
        name = _R_PCH_TO_NAME.get(int(shape))
        if name is not None:
            return _GGPLOT_SHAPE_NAMES[name]
    return (shape, "solid")


def r_color(c):
    """An R colour as matplotlib draws it: R's colour (grDevices
    ``inRGBpar3``: a name from R's table, a ``#RRGGBB[AA]``/``#RGB[A]``
    string, a palette index, NA transparent) as ``#RRGGBBAA``. ``None``
    stays ``None``, and so do matplotlib's ``"none"`` and RGBA tuples."""
    if c is None:
        return None
    if isinstance(c, str):
        if c == "none":
            return c
        return code2hex(col2code(c))
    if isinstance(c, (bool, int, float, np.integer, np.floating)):
        return code2hex(col2code(c))
    return c


def _complete_mask(s: pl.Series, finite: bool) -> np.ndarray:
    """ggplot2's ``is_finite`` (``finite``) or ``is_complete`` of a column:
    a value is there, and for a double also not NaN, and for ``is_finite``
    not infinite either."""
    ok = ~s.is_null().to_numpy()
    if s.dtype.is_float():
        v = s.to_numpy()
        ok &= np.isfinite(v) if finite else ~np.isnan(v)
    return ok


def detect_missing(df: pl.DataFrame, vars, finite: bool = False) -> np.ndarray:
    """ggplot2's ``detect_missing`` (utilities.R:122-125): rows with a
    missing value, or with ``finite`` a non-finite one, in any of ``vars``
    the data has."""
    ok = np.ones(len(df), dtype=bool)
    for v in dict.fromkeys(vars):
        if v in df.columns:
            ok &= _complete_mask(df[v], finite)
    return ~ok


def vec_rbind0(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """ggplot2's ``vec_rbind0`` (vctrs' ``vec_rbind``) of data frames: every
    column of any of them, filled with nulls where a frame lacks it; a
    factor column (an Enum) takes the union of the frames' levels in order
    of appearance, as vctrs combines factors."""
    levels: dict[str, list] = {}
    for f in frames:
        for name, dtype in f.schema.items():
            if isinstance(dtype, pl.Enum):
                lv = levels.setdefault(name, [])
                have = set(lv)
                for c in dtype.categories.to_list():
                    if c not in have:
                        lv.append(c)
                        have.add(c)
    if levels:
        frames = [
            f.with_columns(
                pl.col(name).cast(pl.Enum(lv))
                for name, lv in levels.items()
                if name in f.columns and isinstance(f.schema[name], pl.Enum)
            )
            for f in frames
        ]
    return pl.concat(frames, how="diagonal_relaxed")


def dapply(df: pl.DataFrame, by, fun) -> pl.DataFrame:
    """ggplot2's ``dapply`` (compat-plyr.R): ``fun`` on the rows of each
    combination of the ``by`` columns, in their sorted order (missing
    values last) and with the rows in the data's order, the results bound
    by :func:`vec_rbind0`; on all the data at once when there is one
    combination. A result lacking a ``by`` column gets it from the first
    row given to ``fun``, and its columns are put in the data's order,
    ``by`` first, its new columns after; ``None`` and a result with no
    columns give no rows."""
    by = [by] if isinstance(by, str) else list(by)
    fallback_order = list(dict.fromkeys([*by, *df.columns]))

    def apply_fun(x: pl.DataFrame) -> pl.DataFrame | None:
        res = fun(x)
        if res is None:
            return None
        if res.width == 0:
            return pl.DataFrame()
        if all(b in res.columns for b in by):
            return res
        n = len(res)
        cols = {}
        for b in by:
            first = x[b].head(1) if len(x) else pl.Series(b, [None], dtype=x[b].dtype)
            cols[b] = first.gather(np.zeros(n, dtype=np.int64))
        for c in res.columns:
            cols[c] = res[c]
        names = [c for c in fallback_order if c in cols]
        names += [c for c in cols if c not in names]
        return pl.DataFrame([cols[c].alias(c) for c in names])

    keys = df.select(by)
    if len(df) == 0 or keys.unique().height == 1:
        out = apply_fun(df)
        return pl.DataFrame() if out is None else out
    order = df.with_row_index("__row").sort([*by, "__row"], nulls_last=True)
    result = [
        apply_fun(part.drop("__row"))
        for _, part in order.group_by(by, maintain_order=True)
    ]
    result = [r for r in result if r is not None and r.width]
    return vec_rbind0(result) if result else pl.DataFrame()


def remove_missing(
    df: pl.DataFrame,
    na_rm: bool = False,
    vars=None,
    name: str = "",
    finite: bool = False,
) -> pl.DataFrame:
    """ggplot2's ``remove_missing`` (utilities.R:102-121): drop the rows
    ``detect_missing`` finds, warning how many unless ``na_rm``."""
    if vars is None:
        vars = df.columns
    missing = detect_missing(df, vars, finite)
    if missing.any():
        df = df.filter(pl.Series(~missing))
        if not na_rm:
            n = int(missing.sum())
            where = f" (`{name}()`)" if name != "" else ""
            what = "non-finite" if finite else "missing values or values"
            warnings.warn(
                f"Removed {n} row{'' if n == 1 else 's'} containing {what} "
                f"outside the scale range{where}.",
                UserWarning,
                stacklevel=3,
            )
    return df


X_AES = (
    "x",
    "xmin",
    "xmax",
    "xend",
    "xintercept",
    "xmin_final",
    "xmax_final",
    "xlower",
    "xmiddle",
    "xupper",
    "x0",
)
Y_AES = (
    "y",
    "ymin",
    "ymax",
    "yend",
    "yintercept",
    "ymin_final",
    "ymax_final",
    "lower",
    "middle",
    "upper",
    "y0",
)


def switch_orientation(aes: str) -> str:
    """ggplot2's ``switch_orientation`` of one aesthetic name."""
    if aes in X_AES:
        return Y_AES[X_AES.index(aes)]
    if aes in Y_AES:
        return X_AES[Y_AES.index(aes)]
    return aes


def flip_data(data: pl.DataFrame, flip: bool | None = None) -> pl.DataFrame:
    """ggplot2's ``flip_data``: every x aesthetic renamed to its y
    counterpart and back when ``flip`` (default: any ``flipped_aes``)."""
    if flip is None:
        flip = "flipped_aes" in data.columns and bool(
            data["flipped_aes"].fill_null(False).any()
        )
    if not flip:
        return data
    names = {c: switch_orientation(c) for c in data.columns}
    return data.rename({k: v for k, v in names.items() if k != v}).select(
        [names[c] for c in data.columns]
    )


def aes_size(value) -> int:
    """vctrs' ``vec_size`` of an evaluated aesthetic or parameter: a
    scalar is one value, a ``None`` none."""
    if value is None:
        return 0
    if isinstance(value, pl.Series):
        return len(value)
    if isinstance(value, np.ndarray):
        return 1 if value.ndim == 0 else len(value)
    if isinstance(value, (list, tuple)):
        return len(value)
    return 1


def check_aesthetics(sizes: dict, n: int) -> None:
    """ggplot2's ``check_aesthetics`` (geom-.R): every aesthetic of length
    1 or ``n``, else an error naming the others."""
    bad = [f"`{k}`" for k, size in sizes.items() if size != 1 and size != n]
    if bad:
        raise ValueError(
            f"Aesthetics must be either length 1 or the same as the data ({n}).\n"
            f"✖ Fix the following mappings: {cli_collapse(bad)}."
        )


def check_required_aesthetics(required, present, name: str, call=None) -> None:
    """ggplot2's ``check_required_aesthetics`` (utilities.R): an error
    naming the ``required`` aesthetics absent from ``present``, each
    ``"a|b"`` satisfied by either side. The missing single aesthetics (or
    3+ alternatives) are listed by ``or`` first, then the missing pairs:
    the pairs' first sides joined by ``and``, ``or`` the second sides.
    The error's call is ``call``, by default the caller's (R's
    ``caller_env()``)."""
    if not required:
        return
    present = set(present)
    req = [r.split("|") for r in required]
    is_present = [any(a in present for a in r) for r in req]
    if all(is_present):
        return
    pairs: list[str] = []
    paired = [r for r in req if len(r) == 2]
    if paired:
        sides = [[r[k] for r in paired] for k in (0, 1)]
        sides = [[a for a in dict.fromkeys(side) if a not in present] for side in sides]
        pairs = [cli_collapse([cli_collapse(side) for side in sides], last="or")]
    other = [
        cli_collapse([a for a in r if a not in present], last="or")
        for r, ok in zip(req, is_present)
        if not ok and len(r) != 2
    ]
    missing = [*other, *pairs]
    err = ValueError(
        f"`{name}()` requires the following missing aesthetics: "
        f"{cli_collapse(missing)}."
    )
    raise err if call is None else with_call(err, call)


def resolution(x, zero: bool = True, discrete: bool = False, mapped=False) -> float:
    """ggplot2's ``resolution`` (utilities-resolution.R): 1 for integer data
    or a zero range, and for ``mapped`` (``mapped_discrete``) data when
    ``discrete``; otherwise the smallest gap above ``sqrt(eps)`` between the
    sorted unique values (with 0 when ``zero``), 1 when there is none."""
    if isinstance(x, pl.Series):
        if x.dtype.is_integer():
            return 1.0
        arr = x.cast(pl.Float64).to_numpy()
    else:
        arr = np.asarray(x, dtype=float)
    fin = arr[~np.isnan(arr)]
    lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (np.inf, -np.inf)
    if _zero_range2(lo, hi):
        return 1.0
    if discrete and mapped:
        return 1.0
    u = np.unique(fin)
    if zero:
        u = np.unique(np.concatenate([[0.0], u]))
    d = np.diff(u)
    tol = float(np.sqrt(np.finfo(float).eps))
    if not np.any(d >= tol):
        return 1.0
    return float(d[d > tol].min())


def _zero_range2(lo: float, hi: float) -> bool:
    """scales' ``zero_range`` of a range that may be ``c(Inf, -Inf)``."""
    if lo == hi:
        return True
    if np.isinf(lo) and np.isinf(hi):
        return False
    from .scales.continuous import _zero_range

    return _zero_range(lo, hi)


def compute_data_size(
    data: pl.DataFrame,
    size=None,
    default: float = 0.9,
    target: str = "width",
    panels: str = "across",
    zero: bool = True,
    discrete: bool = False,
    mapped: bool = False,
    panel_ids=None,
) -> pl.DataFrame:
    """ggplot2's ``compute_data_size`` (utilities.R:895-922): the data's
    ``width`` (``height``), else ``size``, else ``default`` times the
    ``resolution`` of x (y): the smallest over the panels (every panel of
    the layout, an empty one counting 1) for ``"across"``, each panel's
    own for ``"by"``, the whole column's for ``"ignore"``."""
    if target in data.columns:
        return data
    if size is not None:
        return data.with_columns(pl.lit(float(size)).alias(target))
    var = "y" if target == "height" else "x"
    col = data[var]
    if panels == "across":
        pids = list(panel_ids) if panel_ids is not None else None
        if pids is None:
            pids = data["PANEL"].unique(maintain_order=True).to_list()
        res = [
            resolution(col.filter(data["PANEL"] == pid), zero, discrete, mapped)
            for pid in pids
        ]
        res = min(r for r in res if not np.isnan(r))
        value = pl.lit(res * default)
    elif panels == "by":
        per = {
            pid: resolution(col.filter(data["PANEL"] == pid), zero, discrete, mapped)
            for pid in data["PANEL"].unique().to_list()
        }
        value = pl.col("PANEL").replace_strict(per, return_dtype=pl.Float64) * default
    else:
        value = pl.lit(resolution(col, zero, discrete, mapped) * default)
    return data.with_columns(value.cast(pl.Float64).alias(target))


def match_sorted(x: pl.Series) -> pl.Series:
    """ggplot2's ``match_sorted(x)``: each value's 1-based position among
    the sorted unique values."""
    return x.rank("dense").cast(pl.Float64)


def is_mapped_discrete(data: pl.DataFrame, params: dict | None, aes: str) -> bool:
    """ggplot2's ``is_mapped_discrete(data[[aes]])`` after ``map_position``:
    the column is in the data and its axis has a discrete scale (every
    value on such an axis is mapped to a ``mapped_discrete`` double)."""
    from .scales.ordinal import ScaleOrdinal

    if aes not in data.columns:
        return False
    axis = "y" if aes in Y_AES else "x"
    return isinstance(((params or {}).get("scales") or {}).get(axis), ScaleOrdinal)


def has_flipped_aes(
    data: pl.DataFrame,
    params: dict | None = None,
    main_is_orthogonal: bool | None = None,
    range_is_orthogonal: bool | None = None,
    group_has_equal: bool = False,
    ambiguous: bool = False,
    main_is_continuous: bool = False,
    default: bool | None = False,
) -> bool | None:
    """ggplot2's ``has_flipped_aes`` (utilities.R:493-566): the orientation
    in the data's ``flipped_aes``, else the ``orientation`` parameter,
    else inferred from which of x and y are given, which range is given,
    which one alone is discrete, or whether each group has one value, in
    that order; ``default`` otherwise. ``None`` is R's ``NA``."""
    params = params or {}
    if "flipped_aes" in data.columns:
        not_na = data["flipped_aes"].drop_nulls()
        if len(not_na):
            return bool(not_na[0])
    orientation = params.get("orientation")
    if orientation is not None:
        return orientation == "y"

    def _has(a):
        return a in data.columns or params.get(a) is not None

    has_x, has_y = _has("x"), _has("y")
    if main_is_orthogonal is not None and has_x != has_y:
        return (not has_y) == main_is_orthogonal
    if range_is_orthogonal is not None:
        if _has("ymin") or _has("ymax"):
            return not range_is_orthogonal
        if _has("xmin") or _has("xmax"):
            return range_is_orthogonal
    if ambiguous:
        return False
    y_disc = is_mapped_discrete(data, params, "y")
    x_disc = is_mapped_discrete(data, params, "x")
    if x_disc != y_disc:
        return y_disc != main_is_continuous
    if group_has_equal:
        for a, flipped in (("x", False), ("y", True)):
            if not (a in data.columns or params.get(a) is not None):
                continue
            if a not in data.columns or len(data) == 1:
                return flipped
            per_group = (
                data.group_by("group").agg(pl.col(a).n_unique())[a]
                if "group" in data.columns
                else pl.Series([data[a].n_unique()])
            )
            if (per_group == 1).all():
                return flipped
    return None if default is None else bool(default)


def _adist(a: str, b: str) -> int:
    """base's ``adist(a, b)`` with its default costs: the Levenshtein
    distance (insertions, deletions and substitutions each 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _pmatch(x: str, table) -> int | None:
    """base's ``pmatch(x, table)`` for one string: the exact match, else
    the only value ``x`` is a prefix of; None for no match, an ambiguous
    one or an empty ``x``."""
    if x == "":
        return None
    if x in table:
        return list(table).index(x)
    hits = [i for i, v in enumerate(table) if v.startswith(x)]
    return hits[0] if len(hits) == 1 else None


def arg_match0(arg, values, arg_nm: str):
    """rlang's ``arg_match0``: ``arg`` when it is one of ``values``, else
    ``stop_arg_match``'s error, "`arg_nm` must be one of "a", "b", or "c",
    not "x"." and, when one value is likely meant, "ℹ Did you mean "a"?":
    the value ``arg`` partially matches (``pmatch``), overridden by the
    nearest one (the first) within half its length in edits (``adist``),
    case ignored only when neither found one."""
    values = list(values)
    if arg in values:
        return arg
    quoted = [f'"{v}"' for v in values]
    msg = f'`{arg_nm}` must be one of {cli_collapse(quoted, last="or")}, not "{arg}".'
    arg = str(arg)
    candidate = None
    i_partial = _pmatch(arg, values)
    if i_partial is not None:
        candidate = values[i_partial]
    for fold in (False, True):
        if fold and candidate is not None:
            break
        close = [
            _adist(arg.lower(), v.lower()) / len(v) if fold else _adist(arg, v) / len(v)
            for v in values
        ]
        if min(close) <= 0.5:
            candidate = values[close.index(min(close))]
    if candidate is not None:
        msg += f'\nℹ Did you mean "{candidate}"?'
    raise ValueError(msg)


def _scalar_kind(v) -> str | None:
    """R's ``typeof`` of one Python value inside a vector: None (NA) has
    none; a bool logical, a NumPy integer integer, any other number double,
    a str character; anything else makes the vector a list."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return "logical"
    if isinstance(v, np.integer):
        return "integer"
    if isinstance(v, (int, float, np.floating)):
        return "double"
    if isinstance(v, (complex, np.complexfloating)):
        return "complex"
    if isinstance(v, str):
        return "character"
    return "list"


_NP_KINDS = {
    "b": "logical",
    "i": "integer",
    "u": "integer",
    "f": "double",
    "c": "complex",
    "U": "character",
    "S": "character",
}


def _r_vector(x) -> tuple[str, list | None, int]:
    """A Python value as R holds it: ``(typeof, items, n_dim)``. None is
    ``NULL``; a bool, number or str a length-one vector (a Python int R's
    double); a list, tuple, NumPy array or polars Series a vector of its
    items' one kind (None in it NA), a list when they are of several; a
    dict a list; anything else ``"object"``."""
    if x is None:
        return "NULL", [], 0
    if isinstance(x, np.ndarray):
        kind = _NP_KINDS.get(x.dtype.kind)
        if kind is None:
            kinds = {_scalar_kind(v) for v in x.ravel().tolist()} - {None}
            kind = kinds.pop() if len(kinds) == 1 else "list"
        return kind, x.ravel().tolist(), (x.ndim if x.ndim >= 2 else 0)
    if isinstance(x, pl.Series):
        dtype = x.dtype
        if dtype == pl.Boolean:
            kind = "logical"
        elif dtype.is_integer():
            kind = "integer"
        elif dtype.is_float():
            kind = "double"
        elif dtype == pl.String:
            kind = "character"
        else:
            return "object", None, 0
        return kind, x.to_list(), 0
    if isinstance(x, dict):
        return "list", list(x.values()), 0
    if isinstance(x, (list, tuple)):
        items = list(x)
        kinds = {_scalar_kind(v) for v in items} - {None}
        if not kinds:
            return ("logical" if items else "list"), items, 0
        return (kinds.pop() if len(kinds) == 1 else "list"), items, 0
    kind = _scalar_kind(x)
    if kind is None or kind == "list":
        return "object", None, 0
    return kind, [x], 0


def _str_encode(x: str, width: int = 30) -> str:
    """``obj_type_friendly``'s ``str_encode``: a string longer than
    ``width`` cut to ``width - 3`` characters and "...", then base's
    ``encodeString(quote = '"')``."""
    if len(x) > width:
        x = x[: width - 3] + "..."
    escapes = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}
    return '"' + "".join(escapes.get(c, c) for c in x) + '"'


def obj_type_friendly(x, value: bool = True) -> str:
    """rlang's ``obj_type_friendly`` (ggplot2's import-standalone-obj-type.R)
    of ``x`` as R holds it (:func:`_r_vector`): a length-one vector by its value (a
    number as ``as.character(round(x, 2))``, NaN R's numeric ``NA``), an
    empty one by its type, a longer one as ``vec_type_friendly``; a
    polars frame or factor, or any other object, by its class."""
    import math

    from .._rformat import r_as_character_double
    from ..R.nmath import fround

    if isinstance(x, pl.DataFrame):
        return "a <data.frame> object"
    if isinstance(x, pl.Series) and x.dtype in (pl.Categorical, pl.Enum):
        return "a <factor> object"
    if callable(x) and not isinstance(x, type):
        return "a function"
    kind, items, n_dim = _r_vector(x)
    if kind == "NULL":
        return "`NULL`"
    if kind == "object":
        return f"a <{type(x).__name__}> object"
    if not n_dim and kind != "list" and len(items) == 1:
        v = items[0]
        if v is None or (kind == "double" and math.isnan(float(v))):
            return {
                "logical": "`NA`",
                "integer": "an integer `NA`",
                "double": "a numeric `NA`",
                "complex": "a complex `NA`",
                "character": "a character `NA`",
            }[kind]
        if kind in ("double", "integer") and math.isinf(float(v)):
            return "`Inf`" if v > 0 else "`-Inf`"
        if value:
            if kind in ("double", "integer"):
                return "the number " + r_as_character_double(fround(float(v), 2))
            if kind == "complex":
                re_, im = fround(v.real, 2), fround(v.imag, 2)
                sign = "-" if im < 0 else "+"
                return (
                    f"the complex number {r_as_character_double(re_)}{sign}"
                    f"{r_as_character_double(abs(im))}i"
                )
            if kind == "logical":
                return "`TRUE`" if v else "`FALSE`"
            what = "the string" if v else "the empty string"
            return f"{what} {_str_encode(v)}"
        return {
            "logical": "a logical value",
            "integer": "an integer",
            "double": "a number",
            "complex": "a complex number",
            "character": "a string" if v else '""',
        }[kind]
    if not n_dim and len(items) == 0:
        return {
            "logical": "an empty logical vector",
            "integer": "an empty integer vector",
            "double": "an empty numeric vector",
            "complex": "an empty complex vector",
            "character": "an empty character vector",
            "list": "an empty list",
        }[kind]
    if kind == "list":
        return (
            "a list"
            if not n_dim
            else ("a list matrix" if n_dim == 2 else "a list array")
        )
    article = "an" if kind == "integer" else "a"
    shape = "vector" if not n_dim else ("matrix" if n_dim == 2 else "array")
    return f"{article} {kind} {shape}"


def cli_friendly_type(x) -> str:
    """cli's ``friendly_type`` (cli 3.6.6), which its ``{.obj_type_friendly
    x}`` inline style renders: a data frame as such, another object by its
    class, a length-one vector by its type (a logical by its value, NA and
    NaN as their type's ``NA``, infinities as numbers), an empty one as
    empty, else the vector's type and shape. Not ggplot2's own
    :func:`obj_type_friendly`, which its non-cli messages use."""
    import math

    if isinstance(x, pl.DataFrame):
        return "a data frame"
    if isinstance(x, pl.Series) and x.dtype in (pl.Categorical, pl.Enum):
        return "a <factor> object"
    if callable(x) and not isinstance(x, type):
        return "a function"
    kind, items, n_dim = _r_vector(x)
    if kind == "NULL":
        return "NULL"
    if kind == "object":
        name = type(x).__name__
        return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} <{name}> object"
    if not n_dim and kind != "list" and len(items) == 1:
        v = items[0]
        if v is None or (kind in ("double", "complex") and math.isnan(abs(v))):
            return {
                "logical": "`NA`",
                "integer": "an integer `NA`",
                "double": "a numeric `NA`",
                "complex": "a complex `NA`",
                "character": "a character `NA`",
            }[kind]
        if kind == "logical":
            return "`TRUE`" if v else "`FALSE`"
        return {
            "integer": "an integer",
            "double": "a number",
            "complex": "a complex number",
            "character": "a string" if v else '`""`',
        }[kind]
    if not n_dim and len(items) == 0:
        return {
            "logical": "an empty logical vector",
            "integer": "an empty integer vector",
            "double": "an empty numeric vector",
            "complex": "an empty complex vector",
            "character": "an empty character vector",
            "list": "an empty list",
        }[kind]
    shape = "vector" if n_dim < 2 else ("matrix" if n_dim == 2 else "array")
    if kind == "list":
        return "a list" if n_dim < 2 else f"a list {shape}"
    article = "an" if kind == "integer" else "a"
    return f"{article} {kind} {shape}"


class InputTypeError(TypeError, ValueError):
    """rlang's ``stop_input_type`` error; R has one kind of error for a
    value of the wrong type and one out of range."""


def stop_input_type(x, what, arg: str, *, allow_na=False, allow_null=False):
    """rlang's ``stop_input_type``: "`arg` must be <what>, not <x>.", the
    ``what``s joined by ``oxford_comma`` with ``NA`` and ``NULL`` added
    when allowed."""
    whats = list(what) if isinstance(what, (list, tuple)) else [what]
    whats += (["`NA`"] if allow_na else []) + (["`NULL`"] if allow_null else [])
    raise InputTypeError(
        f"`{arg}` must be {cli_collapse(whats, last='or')}, not {obj_type_friendly(x)}."
    )


def check_bool(x, arg: str, *, allow_na=False, allow_null=False) -> None:
    """rlang's ``check_bool`` (``ffi_standalone_is_bool``): one logical
    value, NA only with ``allow_na``, None (NULL) only with
    ``allow_null``."""
    if x is None:
        if allow_null:
            return
    else:
        kind, items, _ = _r_vector(x)
        if kind == "logical" and len(items) == 1 and (items[0] is not None or allow_na):
            return
    stop_input_type(
        x, ["`TRUE`", "`FALSE`"], arg, allow_na=allow_na, allow_null=allow_null
    )


def _check_number(x, allow_decimal, lo, hi, allow_infinite, allow_na, allow_null):
    """rlang's ``ffi_standalone_check_number``: 0 when ``x`` is one number
    (whole unless ``allow_decimal``; NaN is NA), 2 when it lies outside
    ``[lo, hi]``, else 1."""
    import math

    kind, items, _ = _r_vector(x)
    if kind == "NULL":
        return 0 if allow_null else 1
    if kind == "logical":
        return (0 if allow_na else 1) if len(items) == 1 and items[0] is None else 1
    if kind not in ("integer", "double") or len(items) != 1:
        return 1
    v = items[0]
    if v is None or math.isnan(float(v)):
        return 0 if allow_na else 1
    v = float(v)
    if kind == "double":
        if math.isinf(v):
            return 0 if allow_infinite else 1
        if not allow_decimal and v != math.trunc(v):
            return 1
    if lo is not None or hi is not None:
        lo_ = -math.inf if lo is None else float(lo)
        hi_ = math.inf if hi is None else float(hi)
        if v < lo_ or v > hi_:
            return 2
    return 0


def _check_number_or_stop(
    x, arg, allow_decimal, lo, hi, allow_infinite, allow_na, allow_null
):
    """``check_number_decimal``/``check_number_whole`` with
    ``.stop_not_number``'s message: "a number" ("a whole number"),
    "between lo and hi", "larger than or equal to lo" or "smaller than or
    equal to hi" when out of range."""
    import math

    from .._rformat import r_as_character_double

    code = _check_number(x, allow_decimal, lo, hi, allow_infinite, allow_na, allow_null)
    if code == 0:
        return
    what = "a number" if allow_decimal else "a whole number"
    if code == 2:
        lo_ = -math.inf if lo is None else float(lo)
        hi_ = math.inf if hi is None else float(hi)
        v = float(_r_vector(x)[1][0])
        if lo_ > -math.inf and hi_ < math.inf:
            what = (
                f"{what} between {r_as_character_double(lo_)} and "
                f"{r_as_character_double(hi_)}"
            )
        elif v < lo_:
            what = f"{what} larger than or equal to {r_as_character_double(lo_)}"
        else:
            what = f"{what} smaller than or equal to {r_as_character_double(hi_)}"
    stop_input_type(x, what, arg, allow_na=allow_na, allow_null=allow_null)


def check_number_decimal(
    x,
    arg: str,
    *,
    min=None,
    max=None,
    allow_infinite=True,
    allow_na=False,
    allow_null=False,
) -> None:
    """rlang's ``check_number_decimal``: one number, within ``[min, max]``
    when given."""
    _check_number_or_stop(x, arg, True, min, max, allow_infinite, allow_na, allow_null)


def check_number_whole(
    x,
    arg: str,
    *,
    min=None,
    max=None,
    allow_infinite=False,
    allow_na=False,
    allow_null=False,
) -> None:
    """rlang's ``check_number_whole``: one whole number, within ``[min,
    max]`` when given."""
    _check_number_or_stop(x, arg, False, min, max, allow_infinite, allow_na, allow_null)


def check_numeric(x, arg: str) -> None:
    """ggplot2's ``check_numeric``: ``stop_input_type`` unless ``x`` is
    numeric (R's ``is.numeric``: a double or integer vector)."""
    if _r_vector(x)[0] not in ("double", "integer"):
        stop_input_type(x, "a <numeric> vector", arg)


def oxford_comma(chr, sep: str = ", ", final: str = "or") -> str:
    """ggplot2's ``oxford_comma``: "a or b", "a, b, or c"."""
    chr = [str(c) for c in chr]
    if len(chr) < 2:
        return "".join(chr)
    head = sep.join(chr[:-1])
    if len(chr) > 2:
        return f"{head}{sep}{final} {chr[-1]}"
    return f"{head} {final} {chr[-1]}"


def _r_num(v) -> str:
    """``paste0`` of a whole number or infinity, as R prints it."""
    v = float(v)
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return str(int(v)) if v == int(v) else repr(v)


class AsIs(str):
    """base's ``I()`` of an argument name: ggplot2's checks print it as
    it is, where a plain name is put in backticks."""


def check_length(x, length=(), arg: str = "x", *, min=0, max=math.inf) -> None:
    """ggplot2's ``check_length``: ``x``'s length is one of ``length``
    ("`x` must be a vector of length 2, not length 1."), or, when none are
    given, within ``[min, max]`` ("``x`` must be a vector with a length
    between 1 and 2, not length 3.", the name in backticks twice as R's
    format has it). An :class:`AsIs` ``arg`` is printed as it is."""
    n = len(_r_vector(x)[1] or [])
    lengths = [int(v) for v in np.atleast_1d(np.asarray(length, dtype=float))]
    if n in lengths:
        return
    name = arg if isinstance(arg, AsIs) else f"`{arg}`"
    if lengths:
        what = "a vector of length " + oxford_comma(lengths)
        if len(lengths) == 1:
            what = {0: "an empty vector", 1: "a scalar of length 1"}.get(
                lengths[0], what
            )
        raise ValueError(f"{name} must be {what}, not length {n}.")
    lo, hi = np.fmax(np.sort(np.array([min, max], dtype=float)), 0.0)
    if min <= n <= max:
        return
    if lo == hi:
        check_length(x, lo, arg)
        return
    kind = "scalar" if hi == 1 else "vector"
    what = f"a length between {_r_num(lo)} and {_r_num(hi)}"
    if math.isinf(hi):
        what = f"at least length {_r_num(lo)}"
    if lo == 0:
        what = f"at most length {_r_num(hi)}"
    raise ValueError(f"`{name}` must be a {kind} with {what}, not length {n}.")


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_ASCII_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def to_lower_ascii(x: str) -> str:
    """ggplot2's ``to_lower_ascii``: ``chartr`` of the ASCII capitals to
    lower case, every other character as it is."""
    return x.translate(_ASCII_LOWER)


def camelize(x: str, first: bool = False) -> str:
    """ggplot2's ``camelize``: each "_" and the character after it that
    character upper-cased; with ``first``, the first character too."""
    x = re.sub(r"_(.)", lambda m: m.group(1).upper(), x)
    if first:
        x = x[:1].translate(_ASCII_UPPER) + x[1:]
    return x


def snakeize(x: str) -> str:
    """ggplot2's ``snakeize``: "_" before each upper-case letter that
    starts a word, "." to "_", then lower-cased (ASCII)."""
    x = re.sub(r"([A-Za-z])([A-Z])([a-z])", r"\1_\2\3", x)
    x = x.replace(".", "_")
    x = re.sub(r"([a-z])([A-Z])", r"\1_\2", x)
    return to_lower_ascii(x)


@functools.cache
def _ggplot_namespace() -> dict:
    """hea.ggplot's namespace, R's ``asNamespace("ggplot2")``: each public
    class and function its modules define, by name."""
    import importlib
    import pkgutil

    import hea.ggplot as package

    namespace = {}
    for info in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if not name.startswith("_") and getattr(obj, "__module__", None) == (
                module.__name__
            ):
                namespace.setdefault(name, obj)
    return namespace


def find_global(name: str, mode: str = "any"):
    """ggplot2's ``find_global``: ``name`` in hea.ggplot's namespace, then
    in ``__main__`` (R's global environment, which the environment of
    ggplot2's constructors reaches after the namespace); with ``mode =
    "function"`` only a function (not a class); else None."""
    import sys

    main = sys.modules.get("__main__")
    for env in (_ggplot_namespace(), vars(main) if main is not None else {}):
        obj = env.get(name)
        if obj is None:
            continue
        if mode == "function" and (not callable(obj) or isinstance(obj, type)):
            continue
        return obj
    return None


# rlang's checks report the function that called them as the error's call
# (``call = caller_env()``)
_CHECKS = frozenset(
    {
        "check_required_aesthetics",
        "stop_input_type",
        "check_bool",
        "_check_number_or_stop",
        "check_number_decimal",
        "check_number_whole",
        "check_numeric",
        "check_length",
        "arg_match0",
    }
)


def error_call(e: BaseException) -> str | None:
    """The function an error was raised in, rlang's ``cnd$call``: the
    error's ``r_call`` when the raise set one (R's ``call =``; None for
    none), else the innermost frame of its traceback, past rlang's checks
    (whose call is their caller); None for a lambda, comprehension or
    module."""
    import traceback

    if hasattr(e, "r_call"):
        return e.r_call
    for frame in reversed(traceback.extract_tb(e.__traceback__)):
        if frame.name in _CHECKS and frame.filename == __file__:
            continue
        return None if frame.name.startswith("<") else frame.name
    return None


class IfCall(str):
    """An ``if`` statement as an error's call, by its condition's R
    source: rlang's ``error_call_as_string`` shows it as ``if (cond)
    ...``, the branches dropped, where a function's call is its name
    and ``()``."""


def format_error_call(call: str) -> str:
    """rlang's ``error_call_as_string`` of an error's call: an
    :class:`IfCall` as ``if (cond) ...``, a function by its name, any
    namespace kept, and ``()``."""
    if isinstance(call, IfCall):
        return f"if ({call}) ..."
    return f"{call}()"


def with_parent(message: str, e: BaseException) -> str:
    """cli's ``parent = cnd``: ``message``, then "Caused by error in
    `call`:" (:func:`format_error_call`; "Caused by error:" for none) and
    the error's message after "! "."""
    call = error_call(e)
    head = (
        f"Caused by error in `{format_error_call(call)}`:"
        if call
        else "Caused by error:"
    )
    return f"{message}\n{head}\n! {e}"


def with_call(e: BaseException, call: str | None) -> BaseException:
    """``e`` with R's error call ``call`` (``call = caller_env()`` and
    the like), which :func:`error_call` reports in place of the frame the
    error was raised in."""
    e.r_call = call
    return e


def ordinal(n: int) -> str:
    """scales' ``ordinal()`` with ``ordinal_english()``: ``n`` with a
    space every three digits and "st", "nd", "rd" after a last 1, 2, 3
    not preceded by a 1, else "th"."""
    digits = str(int(n))
    suffix = "th"
    for pattern, suf in ((r"(?<!1)1$", "st"), (r"(?<!1)2$", "nd"), (r"(?<!1)3$", "rd")):
        if re.search(pattern, digits):
            suffix = suf
            break
    return f"{int(n):,}".replace(",", " ") + suffix


def _rethrown(e: BaseException, message: str) -> BaseException:
    """An error of ``e``'s class with ``message``, so a handler of that
    class still catches it; a RuntimeError when the class cannot be made
    from a message alone."""
    try:
        new = type(e)(message)
    except Exception:  # noqa: BLE001 (any class may refuse a message)
        return RuntimeError(message)
    return new if str(new) == message else RuntimeError(message)


@contextlib.contextmanager
def by_layer(i: int, step: str):
    """ggplot2's ``by_layer``: an error in step ``step`` of the ``i``-th
    layer (0-based) becomes "Problem while {step}." with "ℹ Error
    occurred in the {ordinal} layer." and the error as its parent."""
    try:
        yield
    except Exception as e:
        raise _rethrown(
            e,
            with_parent(
                f"Problem while {step}.\nℹ Error occurred in the "
                f"{ordinal(i + 1)} layer.",
                e,
            ),
        ) from e


# R's base functions that hea.R leaves out because Python's builtins have
# their names
_R_BASE = {"max": _r_max, "min": _r_min, "sum": _r_sum}

# hea.R's functions that drop missing values by default where R's keep
# them (``na.rm = FALSE``; ``use = "everything"`` for cor and cov)
_NA_RM_FALSE_IN_R = frozenset(
    {"IQR", "cor", "cov", "mean", "median", "quantile", "sd", "var"}
)


def get(x: str, mode: str = "any"):
    """base's ``get(x, mode = mode)`` as ggplot2's code sees names:
    hea.ggplot's namespace and ``__main__`` (:func:`find_global`), then
    :mod:`hea.R` (with R's default of keeping missing values where hea's
    drops them), then R's base ``max``, ``min`` and ``sum``; R's error
    when there is none."""
    import functools

    from hea import R

    obj = find_global(x, mode=mode)
    if obj is None and x in R.__all__:
        obj = getattr(R, x)
        if x in _NA_RM_FALSE_IN_R:
            obj = functools.partial(obj, na_rm=False)
    if obj is None:
        obj = _R_BASE.get(x)
    if obj is None or (mode == "function" and not callable(obj)):
        if mode == "any":
            raise ValueError(f"object '{x}' not found")
        raise ValueError(f"object '{x}' of mode '{mode}' was not found")
    return obj


def match_fun(fun):
    """base's ``match.fun``: a function as it is, a string the function
    of that name (``get(fun, mode = "function")``)."""
    if callable(fun):
        return fun
    if isinstance(fun, str):
        return get(fun, mode="function")
    raise TypeError(f"'{fun}' is not a function, character or symbol")


def _user_env() -> dict:
    """The variables of the first frame outside hea.ggplot: the
    environment of the user's code, where a formula it wrote was made."""
    import sys

    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").startswith(
        "hea.ggplot"
    ):
        frame = frame.f_back
    return {**frame.f_globals, **frame.f_locals} if frame is not None else {}


class _RBaseFunctions(Mapping):
    """hea.R's functions by their R names (a dot an underscore): the base
    environment a formula's body reaches after its own."""

    def __getitem__(self, key):
        import importlib

        try:
            value = getattr(importlib.import_module("hea.R"), key.replace(".", "_"))
        except AttributeError:
            raise KeyError(key) from None
        if not callable(value):
            raise KeyError(key)
        return value

    def __iter__(self):
        return iter(())

    def __len__(self) -> int:
        return 0


_HEA_R_FUNCTIONS = _RBaseFunctions()


def is_lambda_formula(x) -> bool:
    """rlang's ``is_formula(x, lhs = FALSE)`` for a formula written as a
    string (the translator's form of R's ``~``): a one-sided one."""
    return isinstance(x, str) and x.lstrip().startswith("~")


def as_function(x, arg: str = "x", env: dict | None = None):
    """rlang's ``as_function``: a function as it is; a one-sided formula
    (``"~ body"``) the function of ``...`` evaluating ``body`` with
    ``.x`` and ``.`` the first argument (``..1``) and ``.y`` the second
    (``..2``), in the environment the formula was written in (``env``,
    else the user's frame); another string the function of that name. A
    two-sided formula is the error "Can't convert `x`, a two-sided
    formula, to a function."."""
    if callable(x):
        return x
    if isinstance(x, str) and "~" in x:
        from ..formula import parse

        f = parse(x)
        if f.lhs is not None:
            raise ValueError(
                f"Can't convert `{arg}`, a two-sided formula, to a function."
            )
        from collections import ChainMap

        from ..plot.formula_eval import DEFAULT_ENV, eval_node

        user = env if env is not None else _user_env()
        body = f.rhs

        def lambda_fn(*args):
            local: dict = {}
            for i, a in enumerate(args, start=1):
                local[f"..{i}"] = a
            if args:
                local[".x"] = local["."] = args[0]
            if len(args) > 1:
                local[".y"] = args[1]
            return eval_node(
                body, None, ChainMap(local, user, DEFAULT_ENV, _HEA_R_FUNCTIONS)
            )

        return lambda_fn
    if isinstance(x, str):
        return get(x, mode="function")
    raise TypeError(f"Can't convert `{arg}`, {obj_type_friendly(x)}, to a function.")


def allow_lambda(x):
    """ggplot2's ``allow_lambda``: a one-sided formula as its function
    (:func:`as_function`), anything else as it is."""
    return as_function(x, env=_user_env()) if is_lambda_formula(x) else x


class _Deprecated:
    """lifecycle's ``deprecated()``, the default of a deprecated argument:
    an argument given, None (R's NULL) included, is not it."""

    def __repr__(self) -> str:
        return "deprecated()"


DEPRECATED = _Deprecated()

_DEPRECATIONS_SHOWN: set[str] = set()


def user_stacklevel() -> int:
    """The ``stacklevel`` for ``warnings.warn`` called by the caller of
    this function that names the first frame outside hea.ggplot: the
    user's call of a constructor, as R's warnings name it."""
    import sys

    frame = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_globals.get("__name__", "").startswith(
        "hea.ggplot"
    ):
        frame = frame.f_back
        level += 1
    return level


def deprecate_warn(msg: str, stacklevel: int = 2) -> None:
    """lifecycle's ``deprecate_warn``, and its ``deprecate_soft`` as
    ggplot2's ``deprecate_soft0`` calls it from the user's environment: the
    message as a warning once per session; ``stacklevel`` counts from the
    caller."""
    if msg in _DEPRECATIONS_SHOWN:
        return
    _DEPRECATIONS_SHOWN.add(msg)
    warnings.warn(msg, UserWarning, stacklevel=stacklevel + 1)


def cli_collapse(items, last: str = "and") -> str:
    """cli's inline collapse of a vector: ``a``, ``a and b``,
    ``a, b, and c`` (``or`` for cli's ``{.or}``)."""
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} {last} {items[1]}"
    return ", ".join(items[:-1]) + f", {last} {items[-1]}"


def rotate_just(angle=None, hjust=None, vjust=None) -> tuple[float, float]:
    """ggplot2's ``rotate_just`` (margins.R) for one text: the reference
    point's justification in the unrotated frame, the text's ``hjust``
    and ``vjust`` (names as 0, 0.5 or 1) turned by the quadrant of
    ``angle``."""
    angle = (0.0 if angle is None else float(angle)) % 360
    if isinstance(hjust, str):
        hjust = {"left": 0.0, "right": 1.0}.get(hjust, 0.5)
    if isinstance(vjust, str):
        vjust = {"bottom": 0.0, "top": 1.0}.get(vjust, 0.5)
    hjust = float(hjust)
    vjust = float(vjust)
    if 90 <= angle < 180:
        return (1 - vjust, hjust)
    if 180 <= angle < 270:
        return (1 - hjust, 1 - vjust)
    if 270 <= angle < 360:
        return (vjust, 1 - hjust)
    return (hjust, vjust)

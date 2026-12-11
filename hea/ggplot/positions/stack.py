"""``position_stack()`` and ``position_fill()``: ggplot2's
``PositionStack``/``PositionFill`` (position-stack.R).

Rows sharing an x interval are stacked in order of their group (the last
group at the bottom unless ``reverse``), negative values separately below
zero; ``position_fill()`` scales each stack to 1. ``vjust`` places ``y``
within its segment.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rsum import r_cumsum
from .._util import detect_missing, flip_data, has_flipped_aes
from .collide import collide
from .position import Position


def stack_var(data: pl.DataFrame):
    """``stack_var``: ``"ymax"`` when the data has it (warning when a row
    is anchored at neither 0), else ``"y"``, else nothing to stack."""
    if "ymax" in data.columns:
        if "ymin" in data.columns:
            # R's comparisons with NA or NaN are NA, which na.rm drops
            ymin = data["ymin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            ymax = data["ymax"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            with np.errstate(invalid="ignore"):
                both = (ymin != 0) & (ymax != 0) & ~np.isnan(ymin) & ~np.isnan(ymax)
            if both.any():
                warnings.warn(
                    "Stacking not well defined when not anchored on the axis",
                    UserWarning,
                    stacklevel=4,
                )
        return "ymax"
    if "y" in data.columns:
        return "y"
    warnings.warn(
        "Stacking requires either the ymin and ymax or the y aesthetics\n"
        'ℹ Maybe you want `position = "identity"`?',
        UserWarning,
        stacklevel=4,
    )
    return None


def pos_stack(df: pl.DataFrame, width, vjust: float = 1.0, fill: bool = False):
    """``pos_stack``: the rows' y (NA as 0) stacked from 0 by cumulative
    sum (R's ``cumsum``), scaled to a total of 1 for ``fill``; each row's
    ``ymin``/``ymax`` its segment (kept reversed where it was), ``y`` at
    ``vjust`` within it."""
    y = df["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    heights = np.concatenate([[0.0], r_cumsum(np.where(np.isnan(y), 0.0, y))])
    if fill:
        total = abs(heights[-1])
        if total > np.sqrt(np.finfo(float).eps):
            heights = heights / total
    a, b = heights[:-1], heights[1:]
    lo = np.where(b < a, b, a)
    hi = np.where(b > a, b, a)
    if "ymin" in df.columns and "ymax" in df.columns:
        ymin0 = df["ymin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        ymax0 = df["ymax"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        unknown = np.isnan(ymin0) | np.isnan(ymax0)
        lower = ymax0 < ymin0
    else:
        unknown = np.zeros(len(df), dtype=bool)
        lower = np.zeros(len(df), dtype=bool)
    new_y = (1 - vjust) * lo + vjust * hi
    new_ymin = np.where(unknown, np.nan, np.where(lower, hi, lo))
    new_ymax = np.where(unknown, np.nan, np.where(lower, lo, hi))
    return df.with_columns(
        y=pl.Series(new_y), ymin=pl.Series(new_ymin), ymax=pl.Series(new_ymax)
    )


@dataclass
class PositionStack(Position):
    vjust: float = 1.0
    reverse: bool = False
    fill: ClassVar[bool] = False

    def setup_params(self, data, scales=None):
        """``PositionStack$setup_params``: the orientation and the stacked
        variable, nothing to stack when every x differs (unless filling or
        ``vjust`` is not 1)."""
        flipped = has_flipped_aes(data, {"scales": scales or {}})
        d = flip_data(data, flipped)
        var = stack_var(d)
        dup = "x" in d.columns and bool(d["x"].is_duplicated().any())
        if not dup and not self.fill and self.vjust == 1:
            var = None
        return {
            "var": var,
            "fill": self.fill,
            "vjust": self.vjust,
            "reverse": self.reverse,
            "flipped_aes": flipped,
        }

    def setup_data(self, data, params):
        """``PositionStack$setup_data``: ``ymax`` from y, or from ``ymin``
        where it is 0; a row missing any of x, xmin, xmax, y has them all
        set to NA. Without a stacked variable the data stays flipped, which
        :meth:`compute_panel` undoes, as in ggplot2."""
        data = flip_data(data, params["flipped_aes"])
        if params["var"] is None:
            return data
        if params["var"] == "y":
            data = data.with_columns(ymax=pl.col("y"))
        else:
            data = data.with_columns(
                ymax=pl.when(pl.col("ymax") == 0)
                .then(pl.col("ymin"))
                .otherwise(pl.col("ymax"))
                .cast(pl.Float64)
            )
        vars_ = [c for c in ("x", "xmin", "xmax", "y") if c in data.columns]
        missing = pl.Series(detect_missing(data, vars_, False))
        if missing.any():
            data = data.with_columns(
                [
                    pl.when(missing).then(None).otherwise(pl.col(c)).alias(c)
                    for c in vars_
                ]
            )
        return flip_data(data, params["flipped_aes"])

    def compute_panel(self, data, params, scales):
        """``PositionStack$compute_panel``: rows with a negative ``ymax``
        stacked apart from the others, each by ``collide`` with
        ``pos_stack``, in the original row order."""
        data = flip_data(data, params["flipped_aes"])
        if params["var"] is None:
            return data
        ymax = data["ymax"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        negative = ymax < 0
        neg_idx = np.flatnonzero(negative)
        pos_idx = np.flatnonzero(~negative)
        kw = {"vjust": params["vjust"], "fill": params["fill"]}
        parts = []
        if neg_idx.size:
            parts.append(
                collide(
                    data[neg_idx],
                    None,
                    "position_stack",
                    pos_stack,
                    reverse=params["reverse"],
                    **kw,
                )
            )
        if pos_idx.size:
            parts.append(
                collide(
                    data[pos_idx],
                    None,
                    "position_stack",
                    pos_stack,
                    reverse=params["reverse"],
                    **kw,
                )
            )
        if not parts:
            return flip_data(data, params["flipped_aes"])
        combined = pl.concat(parts, how="diagonal_relaxed")
        where = np.concatenate([neg_idx, pos_idx])
        inverse = np.empty(len(where), dtype=np.int64)
        inverse[where] = np.arange(len(where))
        return flip_data(combined[inverse], params["flipped_aes"])


@dataclass
class PositionFill(PositionStack):
    fill: ClassVar[bool] = True


def position_stack(*, vjust=1.0, reverse=False):
    return PositionStack(vjust=vjust, reverse=reverse)


def position_fill(*, vjust=1.0, reverse=False):
    return PositionFill(vjust=vjust, reverse=reverse)

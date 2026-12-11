"""``position_dodge()`` (ggplot2's ``PositionDodge``, position-dodge.R)
and ``position_dodge2()`` (``PositionDodge2``, position-dodge2.R).

Dodging places the groups sharing an x interval side by side within it:
each group's slot is the interval's width over the number of groups (the
most at any x with ``preserve = "single"``), in the order of the groups
at that x (or of ``order``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rsum import r_cumsum, r_sum
from .._util import (
    arg_match0,
    check_required_aesthetics,
    flip_data,
    has_flipped_aes,
    match_sorted,
)
from .collide import collide, collide2
from .position import Position


def _vec_ave(x: pl.Series, by: pl.DataFrame, fn) -> pl.Series:
    """ggplot2's ``vec_ave``: ``fn`` applied to ``x`` within each group of
    the rows of ``by``, in place."""
    out = np.empty(len(x), dtype=float)
    keyed = by.with_row_index("_row")
    for _, sub in keyed.group_by([c for c in by.columns], maintain_order=True):
        rows = sub["_row"].to_numpy()
        out[rows] = fn(x[rows]).to_numpy()
    return pl.Series(x.name, out)


def pos_dodge(df: pl.DataFrame, width, n=None) -> pl.DataFrame:
    """``pos_dodge``: each group's centre moved to its slot of ``width``
    and its interval to the largest width over the number of groups."""
    if n is None:
        n = df["group"].n_unique()
    if n == 1:
        return df
    if not ("xmin" in df.columns and "xmax" in df.columns):
        df = df.with_columns(xmin=pl.col("x"), xmax=pl.col("x"))
    d_width = (df["xmax"] - df["xmin"]).cast(pl.Float64).to_numpy()
    d_width = float(np.nan if np.isnan(d_width).any() else d_width.max())
    idx = (
        df["order"].cast(pl.Float64)
        if "order" in df.columns
        else match_sorted(df["group"])
    )
    x = df["x"].cast(pl.Float64) + width * ((idx - 0.5) / n - 0.5)
    return df.with_columns(x=x, xmin=x - d_width / n / 2, xmax=x + d_width / n / 2)


@dataclass
class PositionDodge(Position):
    default_aes: ClassVar[dict] = {"order": None}
    width: float | None = None
    preserve: str = "total"
    orientation: str = "x"
    reverse: bool | None = None

    def setup_params(self, data, scales=None):
        """``PositionDodge$setup_params``: the orientation, and with
        ``preserve = "single"`` the most groups at any x of a panel."""
        flipped = has_flipped_aes(
            data, {"scales": scales or {}}, default=self.orientation == "y"
        )
        check_required_aesthetics(
            ("y|ymin",) if flipped else ("x|xmin",), data.columns, "position_dodge"
        )
        d = flip_data(data, flipped)
        if "xmin" not in d.columns and "xmax" not in d.columns and self.width is None:
            warnings.warn(
                "Width not defined\n\u2139 Set with `position_dodge(width = ...)`",
                UserWarning,
                stacklevel=4,
            )
        if self.preserve == "total":
            n = None
        else:
            if "xmin" not in d.columns:
                d = d.with_columns(xmin=pl.col("x"))
            cols = [c for c in d.columns if c in ("group", "PANEL", "xmin")]
            cells = [c for c in cols if c != "group"]
            uniq = d.select(cols).unique(maintain_order=True)
            n = int(uniq.group_by(cells).len()["len"].max())
        return {
            "width": self.width,
            "n": n,
            "flipped_aes": flipped,
            "reverse": bool(self.reverse) if self.reverse is not None else False,
        }

    def setup_data(self, data, params):
        """``PositionDodge$setup_data``: x from the interval when missing,
        and ``order``, the group's rank among the groups at its x (or the
        given ``order``), reversed with ``reverse``, ranked again at its x
        or, with ``preserve = "single"``, overall."""
        d = flip_data(data, params["flipped_aes"])
        if "x" not in d.columns and "xmin" in d.columns and "xmax" in d.columns:
            d = d.with_columns(x=(pl.col("xmin") + pl.col("xmax")) / 2)
        cell = d.select([c for c in ("x", "PANEL") if c in d.columns])
        if "order" in d.columns:
            order = d["order"].cast(pl.Float64)
        else:
            order = _vec_ave(d["group"], cell, match_sorted)
        if params["reverse"]:
            order = -order
        if params["n"] is None:
            order = _vec_ave(order, cell, match_sorted)
        else:
            order = match_sorted(order)
        d = d.with_columns(order.alias("order"))
        return flip_data(d, params["flipped_aes"])

    def compute_panel(self, data, params, scales):
        """``PositionDodge$compute_panel``: ``collide`` with ``pos_dodge``,
        groups ascending unless ``reverse``."""
        d = flip_data(data, params["flipped_aes"])
        out = collide(
            d,
            params["width"],
            "position_dodge",
            pos_dodge,
            reverse=not params["reverse"],
            n=params["n"],
        )
        return flip_data(out, params["flipped_aes"])


def _fill_downup(x: np.ndarray) -> np.ndarray:
    """vctrs' ``vec_fill_missing(x, "downup")``: each missing value takes
    the last value before it, a leading one the first value after it."""
    out = x.copy()
    for i in range(1, len(out)):
        if np.isnan(out[i]):
            out[i] = out[i - 1]
    for i in range(len(out) - 2, -1, -1):
        if np.isnan(out[i]):
            out[i] = out[i + 1]
    return out


def find_x_overlaps(df: pl.DataFrame) -> np.ndarray:
    """``find_x_overlaps`` (position-dodge2.R): 1-based ids of the runs of
    overlapping x intervals in row order, a new run where an interval
    starts past every end before it (at it, for one of non-zero width);
    an interval with a missing end is a run of its own."""
    xmin = df["xmin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    xmax = df["xmax"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    missing = np.isnan(xmin) | np.isnan(xmax)
    start = _fill_downup(xmin)
    end = _fill_downup(xmax)
    end = np.maximum.accumulate(np.concatenate([end[:1], end[:-1]]))
    # R's `start > end | (start == end & nonzero)`, each logical a pair of
    # (TRUE, NA) masks
    cmp_na = np.isnan(start) | np.isnan(end)
    with np.errstate(invalid="ignore"):
        gt = (start > end) & ~cmp_na
        eq = (start == end) & ~cmp_na
        nonzero = (xmax != xmin) & ~missing
    and_false = (~cmp_na & ~eq) | (~missing & ~nonzero)
    and_na = ~and_false & (cmp_na | missing)
    and_true = ~and_false & ~and_na
    or_val = gt | and_true
    or_na = ~or_val & (cmp_na | and_na)
    overlaps = np.cumsum(or_val.astype(float))
    if or_na.any():
        overlaps[np.argmax(or_na) :] = np.nan
    if missing.any():
        top = np.nanmax(overlaps) if not np.isnan(overlaps).all() else -np.inf
        overlaps[missing] = np.arange(1, int(missing.sum()) + 1) + top
    keys = [None if np.isnan(v) else float(v) for v in overlaps]
    first: dict = {}
    for k in keys:
        first.setdefault(k, len(first) + 1)
    return np.array([first[k] for k in keys], dtype=np.int64)


def pos_dodge2(df: pl.DataFrame, width, n=None, padding: float = 0.1) -> pl.DataFrame:
    """``pos_dodge2``: the overlapping intervals at each position laid side
    by side over their joint extent, each its width over the number there
    (over ``n`` when given), then shrunk by ``padding`` about its centre
    when any position holds more than one."""
    if not ("xmin" in df.columns and "xmax" in df.columns):
        df = df.with_columns(xmin=pl.col("x"), xmax=pl.col("x"))
    xid = find_x_overlaps(df)
    xmin = df["xmin"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    xmax = df["xmax"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    k = int(xid.max()) if len(xid) else 0
    lo = np.array([xmin[xid == i].min() for i in range(1, k + 1)])
    hi = np.array([xmax[xid == i].max() for i in range(1, k + 1)])
    newx = ((lo + hi) / 2)[xid - 1]
    if n is None:
        counts = np.bincount(xid, minlength=k + 1)[1:].astype(float)
        new_width = (xmax - xmin) / counts[xid - 1]
    else:
        new_width = (xmax - xmin) / n
    # stats::aggregate(list(size = new_width), list(newx = newx), sum):
    # one row per distinct non-missing newx, ascending
    centres = np.unique(newx[~np.isnan(newx)])
    sizes = np.array([r_sum(new_width[newx == c]) for c in centres])
    starts = centres - sizes / 2
    for i, start in enumerate(starts, start=1):
        rows = xid == i
        divisions = r_cumsum(np.concatenate([[start], new_width[rows]]))
        xmin[rows] = divisions[:-1]
        xmax[rows] = divisions[1:]
    x = (xmin + xmax) / 2
    df = df.with_columns(
        xmin=pl.Series(xmin),
        xmax=pl.Series(xmax),
        xid=pl.Series(xid, dtype=pl.Int32),
        newx=pl.Series(newx),
        new_width=pl.Series(new_width),
        x=pl.Series(x),
    )
    if len(np.unique(xid)) == len(xid):
        return df
    pad_width = new_width * (1 - padding)
    return df.with_columns(
        xmin=pl.Series(x - pad_width / 2), xmax=pl.Series(x + pad_width / 2)
    ).drop("xid", "newx", "new_width")


@dataclass
class PositionDodge2(PositionDodge):
    """``position_dodge2()`` (ggplot2's ``PositionDodge2``): PositionDodge's
    ``setup_data`` (``order``), its own parameters and ``collide2`` with
    ``pos_dodge2``."""

    width: float | None = None
    preserve: str = "total"
    padding: float = 0.1
    reverse: bool = False

    def setup_params(self, data, scales=None):
        """``PositionDodge2$setup_params``: the orientation, and with
        ``preserve = "single"`` the most rows at any x of a panel (the most
        overlapping intervals without x)."""
        flipped = bool(has_flipped_aes(data, {"scales": scales or {}}))
        d = flip_data(data, flipped)
        if "xmin" not in d.columns and "xmax" not in d.columns and self.width is None:
            warnings.warn(
                "Width not defined. Set with `position_dodge2(width = ...)`",
                UserWarning,
                stacklevel=4,
            )
        if self.preserve == "total":
            n = None
        else:
            panels = (
                [p for _, p in d.group_by("PANEL", maintain_order=True)]
                if "PANEL" in d.columns
                else [d]
            )
            per_panel = []
            for panel in panels:
                if "x" in d.columns:
                    counts = panel["x"].drop_nulls().drop_nans().value_counts()["count"]
                    per_panel.append(float(counts.max()) if len(counts) else -np.inf)
                else:
                    per_panel.append(float(find_x_overlaps(panel).max()))
            n = max(per_panel)
        return {
            "width": self.width,
            "n": n,
            "padding": self.padding,
            "reverse": bool(self.reverse),
            "flipped_aes": flipped,
        }

    def compute_panel(self, data, params, scales):
        """``PositionDodge2$compute_panel``: ``collide2`` with
        ``pos_dodge2``."""
        d = flip_data(data, params["flipped_aes"])
        out = collide2(
            d,
            params["width"],
            "position_dodge2",
            pos_dodge2,
            reverse=params["reverse"],
            n=params["n"],
            padding=params["padding"],
        )
        return flip_data(out, params["flipped_aes"])


def position_dodge(*, width=None, preserve="total", orientation="x", reverse=False):
    preserve = arg_match0(preserve, ("total", "single"), "preserve")
    return PositionDodge(
        width=width, preserve=preserve, orientation=orientation, reverse=reverse
    )


def position_dodge2(*, width=None, preserve="total", padding=0.1, reverse=False):
    preserve = arg_match0(preserve, ("total", "single"), "preserve")
    return PositionDodge2(
        width=width, preserve=preserve, padding=padding, reverse=reverse
    )

"""ggplot2's ``collide`` (position-collide.R), which stacking and dodging
share: each row given an x interval, the rows ordered by it and their
group, the strategy applied to each set of rows with the same ``xmin``,
and the original row order restored; and ``collide2``, which
``position_dodge2`` uses."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import polars as pl


def collide_setup(data: pl.DataFrame, width=None):
    """``collide_setup``: ``xmin``/``xmax`` from x and the given width (or x
    itself without one), and the width, else the first non-NA width of the
    data's intervals."""
    has = "xmin" in data.columns and "xmax" in data.columns
    if width is not None:
        if not has:
            data = data.with_columns(
                xmin=pl.col("x") - width / 2, xmax=pl.col("x") + width / 2
            )
        return data, width
    if not has:
        data = data.with_columns(xmin=pl.col("x"), xmax=pl.col("x"))
    widths = (
        (data["xmax"] - data["xmin"])
        .cast(pl.Float64)
        .fill_nan(None)
        .drop_nulls()
        .unique(maintain_order=True)
    )
    return data, (float(widths[0]) if len(widths) else float("nan"))


def _check_overlap(data: pl.DataFrame, name: str) -> None:
    """``collide``'s warning when the sorted x intervals overlap."""
    uniq = data.select(
        pl.col("xmin").cast(pl.Float64), pl.col("xmax").cast(pl.Float64)
    ).unique(maintain_order=True)
    iv = np.column_stack([uniq["xmin"].to_numpy(), uniq["xmax"].to_numpy()]).ravel()
    iv = iv[~np.isnan(iv)]
    if np.unique(iv).size > 1:
        sd = float(np.std(iv, ddof=1))
        if np.any(np.diff((iv - iv.mean()) / sd) < -1e-6):
            warnings.warn(
                f"`{name}()` requires non-overlapping x intervals.",
                UserWarning,
                stacklevel=4,
            )


def _by_xmin(data: pl.DataFrame, strategy, **kwargs) -> pl.DataFrame:
    """``dapply(data, "xmin", strategy, ...)`` on rows sorted by ``xmin``:
    the strategy on each run of equal ``xmin`` (NA last), in order."""
    xmin = data["xmin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    if len(data) == 0:
        return data
    na = np.isnan(xmin)
    key = np.where(na, np.inf, xmin)
    starts = np.flatnonzero(
        np.concatenate([[True], (key[1:] != key[:-1]) | (na[1:] != na[:-1])])
    )
    bounds = [*starts.tolist(), len(data)]
    parts = [
        strategy(data.slice(a, b - a), **kwargs) for a, b in itertools.pairwise(bounds)
    ]
    return pl.concat(parts, how="diagonal_relaxed")


def collide(
    data: pl.DataFrame, width, name: str, strategy, reverse: bool = False, **kwargs
) -> pl.DataFrame:
    """ggplot2's ``collide``: ``strategy(df, width, ...)`` on each set of
    rows sharing ``xmin``, after ordering by ``xmin`` and ``group``
    (descending unless ``reverse``); ``ymax`` stands in for a missing
    ``y``."""
    data, width = collide_setup(data, width)
    n = len(data)
    xmin = data["xmin"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    group = (
        data["group"].cast(pl.Float64).to_numpy()
        if "group" in data.columns
        else np.zeros(n)
    )
    ord_ = np.lexsort((group if reverse else -group, xmin))
    data = data[ord_]
    _check_overlap(data, name)
    if "ymax" in data.columns:
        data = _by_xmin(data, strategy, width=width, **kwargs)
    elif "y" in data.columns:
        data = data.with_columns(ymax=pl.col("y"))
        data = _by_xmin(data, strategy, width=width, **kwargs)
        data = data.with_columns(y=pl.col("ymax"))
    else:
        raise ValueError("`y` and `ymax` are undefined.")
    inverse = np.empty(n, dtype=np.int64)
    inverse[ord_] = np.arange(n)
    return data[inverse]


def collide2(
    data: pl.DataFrame, width, name: str, strategy, reverse: bool = False, **kwargs
) -> pl.DataFrame:
    """``collide2``, ``position_dodge2``'s collide: the intervals set up as
    ``collide``'s, the rows ordered by x and group (descending with
    ``reverse``) and the strategy applied to them all, in that order."""
    data, width = collide_setup(data, width)
    x = data["x"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    group = data["group"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    order = np.lexsort((-group if reverse else group, x))
    return strategy(data[order], width, **kwargs)

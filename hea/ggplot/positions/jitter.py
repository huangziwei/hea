"""``position_jitter()`` — ggplot2's ``PositionJitter`` (position-jitter.R):
each point moved by ``runif(-width, width)`` along x and
``runif(-height, height)`` along y, on R's random stream.

``width``/``height`` default to 0.4 of the data's resolution (1 on a
discrete axis). With a ``seed`` every panel jitters from ``set.seed(seed)``
and the global stream is left as it was; the default ``seed = NA`` draws
that seed from the global stream once per layer, and ``seed = None`` jitters
from the global stream itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ...R.distributions import _r_rng
from ...R.rng import RMersenneTwister
from .._util import X_AES, Y_AES, resolution
from ..scales.ordinal import ScaleOrdinal
from .position import Position

# .Machine$integer.max
_INT_MAX = 2147483647


def draw_seed() -> int:
    """``sample.int(.Machine$integer.max, 1L)``: ``useHash`` sampling
    (``do_sample2``), one ``R_unif_index`` draw plus 1."""
    return _r_rng().unif_index(_INT_MAX) + 1


def seeded_stream(seed) -> RMersenneTwister:
    """``with_seed_null(seed, ...)``'s stream: the global one when ``seed``
    is ``None``, else a fresh one from ``set.seed(seed)`` (``withr::with_seed``
    restores the global state afterwards, so the global stream is untouched)."""
    return _r_rng() if seed is None else RMersenneTwister(int(seed))


def is_na_seed(seed) -> bool:
    """R's ``!is.null(seed) && is.na(seed)``."""
    return seed is not None and isinstance(seed, float) and math.isnan(seed)


@dataclass
class PositionJitter(Position):
    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    width: float | None = None
    height: float | None = None
    seed: float | int | None = math.nan

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        """``PositionJitter$setup_params``: an ``NA`` seed drawn now, once
        for the layer."""
        seed = draw_seed() if is_na_seed(self.seed) else self.seed
        return {"width": self.width, "height": self.height, "seed": seed}

    def compute_panel(self, data: pl.DataFrame, params: dict, scales) -> pl.DataFrame:
        return compute_jitter(
            data, params["width"], params["height"], params["seed"], scales or {}
        )


def compute_jitter(
    data: pl.DataFrame, width, height, seed, scales: dict
) -> pl.DataFrame:
    """ggplot2's ``compute_jitter``: x's jitter drawn before y's (none along
    an axis whose amount is not positive), each ``jitter(v, amount =
    a)``, i.e. ``v + runif(n, -a, a)``; the offsets, 0 where the value is
    infinite, then added to every x (y) aesthetic."""
    n = len(data)
    xs = [a for a in X_AES if a in data.columns]
    ys = [a for a in Y_AES if a in data.columns]
    if width is None:
        width = _resolution(data, xs, scales.get("x")) * 0.4
    if height is None:
        height = _resolution(data, ys, scales.get("y")) * 0.4
    x = data[xs[0]].cast(pl.Float64).to_numpy() if xs else np.zeros(n)
    y = data[ys[0]].cast(pl.Float64).to_numpy() if ys else np.zeros(n)
    rng = seeded_stream(seed)
    jx = x + rng.runif(n, -width, width) if width > 0 else x
    jy = y + rng.runif(n, -height, height) if height > 0 else y
    x_jit = jx - x
    x_jit[np.isinf(x)] = 0.0
    y_jit = jy - y
    y_jit[np.isinf(y)] = 0.0
    x_jit, y_jit = pl.Series(x_jit), pl.Series(y_jit)
    return data.with_columns(
        *(pl.col(a).cast(pl.Float64) + x_jit for a in xs),
        *(pl.col(a).cast(pl.Float64) + y_jit for a in ys),
    )


def _resolution(data: pl.DataFrame, cols: list[str], scale) -> float:
    """``resolution(data$x, zero = FALSE, TRUE)`` of the axis' first
    aesthetic (``data$x`` is NULL without one: ``range(NULL)`` is a zero
    range, so 1)."""
    if not cols or cols[0] not in ("x", "y"):
        return 1.0
    return resolution(
        data[cols[0]], zero=False, discrete=True, mapped=isinstance(scale, ScaleOrdinal)
    )


def position_jitter(*, width=None, height=None, seed=math.nan):
    return PositionJitter(width=width, height=height, seed=seed)

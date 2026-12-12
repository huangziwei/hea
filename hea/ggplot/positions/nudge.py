"""``position_nudge()``: a constant offset on x and/or y (ggplot2's
position-nudge.R)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .position import Position, transform_position


@dataclass
class PositionNudge(Position):
    """ggplot2's ``PositionNudge``: every x aesthetic moved by ``x``, else
    by the ``nudge_x`` aesthetic, and every y aesthetic by ``y``, else by
    ``nudge_y``; an axis whose offsets are all 0 is left as it is."""

    x: Any = None
    y: Any = None
    default_aes: ClassVar[dict] = {"nudge_x": 0.0, "nudge_y": 0.0}
    layer_wide: ClassVar[bool] = True

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        def offset(given, col):
            if given is not None:
                return np.asarray(given, dtype=float)
            if col in data.columns:
                return data[col].cast(pl.Float64).to_numpy()
            return None

        return {"x": offset(self.x, "nudge_x"), "y": offset(self.y, "nudge_y")}

    def compute_panel(self, data: pl.DataFrame, params: dict, scales) -> pl.DataFrame:
        def shift(by):
            if by is None or not np.any(by != 0):
                return None
            return lambda v: v + by

        return transform_position(data, shift(params["x"]), shift(params["y"]))


def position_nudge(x=None, y=None) -> PositionNudge:
    """Nudge every x aesthetic by ``x`` and every y aesthetic by ``y``;
    left ``None``, the ``nudge_x``/``nudge_y`` aesthetics give the offsets."""
    return PositionNudge(x=x, y=y)

"""``position_jitterdodge()`` — ggplot2's ``PositionJitterdodge``
(position-jitterdodge.R): the groups at each x dodged side by side within
``dodge_width``, then each point jittered within its slot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import polars as pl

from .._util import check_bool, flip_data, has_flipped_aes, resolution
from ..scales.ordinal import ScaleOrdinal
from .collide import collide
from .dodge import pos_dodge
from .jitter import compute_jitter, draw_seed, is_na_seed
from .position import Position


@dataclass
class PositionJitterdodge(Position):
    """ggplot2's ``PositionJitterdodge``. A ``seed`` of None (the class's,
    as R's field is NULL) jitters from the global random stream."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    jitter_width: float | None = None
    jitter_height: float | None = None
    dodge_width: float | None = None
    reverse: bool | None = None
    seed: float | int | None = None

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        """``PositionJitterdodge$setup_params``: the orientation; the jitter
        width (0.4 of the dodged axis' resolution unless given) over two
        more than the most groups at any x of a panel."""
        scales = scales or {}
        flipped = has_flipped_aes(data, {"scales": scales})
        d = flip_data(data, flipped)
        width = self.jitter_width
        if width is None:
            scale = scales.get("y" if flipped else "x")
            width = (
                resolution(
                    d["x"],
                    zero=False,
                    discrete=True,
                    mapped=isinstance(scale, ScaleOrdinal),
                )
                * 0.4
            )
        cols = [c for c in ("group", "PANEL", "x") if c in d.columns]
        cells = [c for c in cols if c != "group"]
        uniq = d.select(cols).unique(maintain_order=True)
        ndodge = int(uniq.group_by(cells).len()["len"].max()) if cells else len(uniq)
        return {
            "dodge_width": 0.75 if self.dodge_width is None else self.dodge_width,
            "jitter_height": 0 if self.jitter_height is None else self.jitter_height,
            "jitter_width": width / (ndodge + 2),
            "seed": self.seed,
            "flipped_aes": flipped,
            "reverse": False if self.reverse is None else bool(self.reverse),
        }

    def compute_panel(self, data: pl.DataFrame, params: dict, scales) -> pl.DataFrame:
        """``PositionJitterdodge$compute_panel``: ``collide`` with
        ``pos_dodge`` (groups ascending unless ``reverse``), then
        ``compute_jitter`` of the dodged positions."""
        d = flip_data(data, params["flipped_aes"])
        d = collide(
            d,
            params["dodge_width"],
            "position_jitterdodge",
            pos_dodge,
            reverse=not params["reverse"],
        )
        d = compute_jitter(
            d,
            params["jitter_width"],
            params["jitter_height"],
            params["seed"],
            scales or {},
        )
        return flip_data(d, params["flipped_aes"])


def position_jitterdodge(
    *,
    jitter_width=None,
    jitter_height=0,
    dodge_width=0.75,
    reverse=False,
    seed=math.nan,
):
    """ggplot2's ``position_jitterdodge``: dodge then jitter. An NA
    ``seed`` (the default) is drawn here, from R's global random stream,
    as R draws it when the position is made."""
    if is_na_seed(seed):
        seed = draw_seed()
    check_bool(reverse, "reverse")
    return PositionJitterdodge(
        jitter_width=jitter_width,
        jitter_height=jitter_height,
        dodge_width=dodge_width,
        reverse=reverse,
        seed=seed,
    )

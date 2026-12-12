"""ggridges' positions (position.R) for the ridgeline geoms' ``"point"``
rows: ``position_points_sina`` spreads each point at random between its
baseline and the ridge above it, ``position_points_jitter`` jitters it
about its baseline (``position_raincloud``: below it), optionally moving
the ``"vline"`` rows to the same band. The draws come from R's stream: the
global one without a ``seed``, else one set by ``set.seed(seed)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import polars as pl

from .jitter import draw_seed, is_na_seed, seeded_stream
from .position import Position


def _or(value, default):
    """R's ``%||%``."""
    return default if value is None else value


@dataclass
class PositionPointsJitter(Position):
    required_aes: ClassVar[tuple[str, ...]] = ("x", "ymin", "ymax")
    layer_wide: ClassVar[bool] = True
    width: float | None = None
    height: float | None = None
    yoffset: float | None = None
    adjust_vlines: bool | None = None
    seed: int | None = None

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        return {
            "width": _or(self.width, 0),
            "height": _or(self.height, 0.2),
            "yoffset": _or(self.yoffset, 0),
            "adjust_vlines": _or(self.adjust_vlines, False),
            "seed": self.seed,
        }

    def compute_panel(self, data: pl.DataFrame, params: dict, scales) -> pl.DataFrame:
        """``PositionPointsJitter$compute_layer``: the points' x moved by
        ``-width + 2 * width * runif()`` when ``width > 0``, then their
        ``ymin`` by ``yoffset - height + 2 * height * runif()``; with
        ``adjust_vlines``, the vlines run from ``ymin + yoffset - height``
        up ``2 * height``."""
        if "datatype" not in data.columns:
            return data
        kind = data["datatype"].cast(pl.Utf8)
        points = (kind == "point").fill_null(False).to_numpy()
        x = data["x"].cast(pl.Float64).to_numpy().copy()
        ymin = data["ymin"].cast(pl.Float64).to_numpy().copy()
        ymax = data["ymax"].cast(pl.Float64).to_numpy().copy()
        k = int(points.sum())
        w, h, off = params["width"], params["height"], params["yoffset"]
        rng = seeded_stream(params["seed"])
        if w > 0:
            x[points] = x[points] - w + 2 * w * rng.runif(k)
        ymin[points] = ymin[points] + off - h + 2 * h * rng.runif(k)
        if params["adjust_vlines"]:
            vlines = (kind == "vline").fill_null(False).to_numpy()
            ymin[vlines] = ymin[vlines] + off - h
            ymax[vlines] = ymin[vlines] + 2 * h
        return data.with_columns(
            x=pl.Series(x), ymin=pl.Series(ymin), ymax=pl.Series(ymax)
        )


@dataclass
class PositionRaincloud(PositionPointsJitter):
    ygap: float | None = None

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        """``PositionRaincloud$setup_params``: half the ``height`` as the
        jitter's, centred that far plus ``ygap`` below the baseline."""
        height = _or(self.height, 0.4) / 2
        return {
            "width": _or(self.width, 0),
            "height": height,
            "yoffset": -height - _or(self.ygap, 0.05),
            "adjust_vlines": _or(self.adjust_vlines, False),
            "seed": self.seed,
        }


@dataclass
class PositionPointsSina(Position):
    required_aes: ClassVar[tuple[str, ...]] = ("x", "ymin", "ymax")
    layer_wide: ClassVar[bool] = True
    rel_min: float | None = None
    rel_max: float | None = None
    seed: int | None = None

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        return {
            "rel_min": _or(self.rel_min, 0.02),
            "rel_max": _or(self.rel_max, 0.98),
            "seed": self.seed,
        }

    def compute_panel(self, data: pl.DataFrame, params: dict, scales) -> pl.DataFrame:
        """``PositionPointsSina$compute_layer``: each point's ``ymin`` moved
        up ``(rel_min + (rel_max - rel_min) * runif())`` of its ``ymax -
        ymin``."""
        if "datatype" not in data.columns:
            return data
        points = (data["datatype"].cast(pl.Utf8) == "point").fill_null(False).to_numpy()
        ymin = data["ymin"].cast(pl.Float64).to_numpy().copy()
        ymax = data["ymax"].cast(pl.Float64).to_numpy()
        lo, hi = params["rel_min"], params["rel_max"]
        u = seeded_stream(params["seed"]).runif(int(points.sum()))
        ymin[points] = ymin[points] + (lo + (hi - lo) * u) * (
            ymax[points] - ymin[points]
        )
        return data.with_columns(ymin=pl.Series(ymin))


def position_points_jitter(
    width=0, height=0.2, yoffset=0, adjust_vlines=False, seed=None
) -> PositionPointsJitter:
    """ggridges' ``position_points_jitter``; a ``seed`` of NA (NaN) is
    drawn now from R's global stream."""
    if is_na_seed(seed):
        seed = draw_seed()
    return PositionPointsJitter(
        width=width,
        height=height,
        yoffset=yoffset,
        adjust_vlines=adjust_vlines,
        seed=seed,
    )


def position_raincloud(
    width=0, height=0.4, ygap=0.05, adjust_vlines=False, seed=None
) -> PositionRaincloud:
    """ggridges' ``position_raincloud``."""
    if is_na_seed(seed):
        seed = draw_seed()
    return PositionRaincloud(
        width=width, height=height, ygap=ygap, adjust_vlines=adjust_vlines, seed=seed
    )


def position_points_sina(rel_min=0.02, rel_max=0.98, seed=None) -> PositionPointsSina:
    """ggridges' ``position_points_sina``."""
    if is_na_seed(seed):
        seed = draw_seed()
    return PositionPointsSina(rel_min=rel_min, rel_max=rel_max, seed=seed)

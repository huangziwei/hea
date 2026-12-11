"""Base :class:`Position` — adjusts geom positions (jitter, dodge, stack, …)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import polars as pl

from .._util import check_required_aesthetics, snakeize


@dataclass
class Position:
    """ggplot2's ``Position``: ``Layer$compute_position`` calls
    :meth:`use_defaults`, :meth:`setup_params` and :meth:`setup_data` on the
    layer's data, then :meth:`compute_panel` on each panel's rows with that
    panel's scales."""

    required_aes: ClassVar[tuple[str, ...]] = ()
    default_aes: ClassVar[dict] = {}
    # a position that overrides ``compute_layer`` to work over the whole
    # layer at once: :meth:`compute_panel` then gets all of it
    layer_wide: ClassVar[bool] = False

    def aesthetics(self) -> list[str]:
        """``Position$aesthetics``: the required aesthetics (either side of
        an ``"a|b"``) and those with a default."""
        req = [a for r in self.required_aes for a in r.split("|")]
        return list(dict.fromkeys([*req, *self.default_aes]))

    def use_defaults(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        """``Position$use_defaults``: the position's aesthetics missing from
        the data, from the layer's aesthetic parameters, else the defaults
        (one of ``None`` dropped), each of length 1 or the data's."""
        from .._util import aes_size, check_aesthetics, to_series

        if len(data) == 0 or len(data.columns) == 0:
            return data
        aes = self.aesthetics()
        params = {k: v for k, v in params.items() if k in aes and k not in data.columns}
        defaults = {
            k: v
            for k, v in self.default_aes.items()
            if k not in params and k not in data.columns
        }
        if len(params) + len(defaults) < 1:
            return data
        params = {k: v for k, v in params.items() if aes_size(v) != 0}
        new = {k: v for k, v in defaults.items() if v is not None}
        new.update(params)
        check_aesthetics({k: aes_size(v) for k, v in new.items()}, len(data))
        return data.with_columns(
            [to_series(v, len(data), name=k).alias(k) for k, v in new.items()]
        )

    def setup_params(self, data: pl.DataFrame, scales: dict | None = None) -> dict:
        return {}

    def setup_data(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        """``Position$setup_data``: an error when a required aesthetic is
        missing."""
        check_required_aesthetics(self.required_aes, data.columns, self.snake_class())
        return data

    def snake_class(self) -> str:
        return snakeize(type(self).__name__)

    def compute_panel(self, data: pl.DataFrame, params: dict, scales) -> pl.DataFrame:
        return self.compute_layer(data)

    def compute_layer(self, data: pl.DataFrame) -> pl.DataFrame:
        return data


def transform_position(data: pl.DataFrame, trans_x=None, trans_y=None) -> pl.DataFrame:
    """ggplot2's ``transform_position`` (position-.R): ``trans_x`` applied
    to every x aesthetic of the data, ``trans_y`` to every y one, each taking
    and giving the column's values."""
    from .._util import X_AES, Y_AES

    cols = []
    for names, trans in ((X_AES, trans_x), (Y_AES, trans_y)):
        if trans is None:
            continue
        for c in data.columns:
            if c in names:
                v = data[c].cast(pl.Float64).to_numpy()
                cols.append(pl.Series(c, trans(v)))
    return data.with_columns(cols) if cols else data

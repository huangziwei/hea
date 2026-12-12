"""``stat_connect()`` — ggplot2's ``StatConnect`` (stat-connect.R): each
group's points, in the order of x, joined by the steps a ``connection``
describes: per pair of neighbours, points at the fractions of the way from
one to the next that the connection's rows give (x in the first column, y
in the second), the first and last points kept."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from .._util import (
    X_AES,
    Y_AES,
    arg_match0,
    cli_friendly_type,
    flip_data,
    has_flipped_aes,
    stop_input_type,
    vec_rbind0,
)
from .stat import Stat

# the connections a name gives: `matrix(c(...), 2, 2)`, filled by column
_CONNECTIONS = {
    "hv": np.array([[1.0, 0.0], [1.0, 1.0]]),
    "vh": np.array([[0.0, 0.0], [0.0, 1.0]]),
    "mid": np.array([[0.5, 0.0], [0.5, 1.0]]),
    "linear": np.array([[0.0, 0.0], [1.0, 1.0]]),
}


def _is_character(x) -> bool:
    if isinstance(x, (list, tuple)):
        return bool(x) and all(isinstance(v, str) for v in x)
    return isinstance(x, np.ndarray) and x.dtype.kind in "US"


@dataclass
class StatConnect(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("x|xmin|xmax", "y|ymin|ymax")

    def setup_params(self, data, params, panel_vars=()):
        """``StatConnect$setup_params``: the orientation, and ``connection``
        as a matrix of two columns (a name's, or one given), None when it
        has no rows."""
        params = dict(params)
        params["flipped_aes"] = has_flipped_aes(
            data, params, range_is_orthogonal=True, ambiguous=True
        )
        connection = params.get("connection")
        if connection is None:
            connection = "hv"
        if isinstance(connection, str) or _is_character(connection):
            if not isinstance(connection, str):
                stop_input_type(connection, "a single string", "connection")
            connection = _CONNECTIONS[
                arg_match0(connection, ("hv", "vh", "mid", "linear"), "connection")
            ]
        numeric = (
            isinstance(connection, np.ndarray)
            and connection.ndim == 2
            and connection.dtype.kind in "iuf"
        )
        if not numeric or connection.shape[1] != 2:
            extra = ""
            if isinstance(connection, np.ndarray) and connection.ndim >= 2:
                extra = f" with {connection.shape[1]} column(s)"
            raise ValueError(
                "`connection` must be a numeric <matrix> with 2 columns, not "
                f"{cli_friendly_type(connection)}{extra}."
            )
        if not np.isfinite(connection).all():
            raise ValueError(
                "`connection` cannot contain missing or other non-finite values."
            )
        params["connection"] = (
            None if connection.shape[0] < 1 else connection.astype(float)
        )
        return params

    def compute_group(self, data, params):
        """``StatConnect$compute_group``: the group sorted by x (``xmin``
        without one), each neighbouring pair's points at ``a * (1 - j) + b *
        j`` for every x and y aesthetic, the first point kept when the
        connection does not start at (0, 0) and the last when it does not
        end at (1, 1); nothing for fewer than two points, the data as it is
        without a connection."""
        flipped = bool(params.get("flipped_aes", False))
        connection = params.get("connection")
        data = flip_data(data, flipped)
        n = len(data)
        if n <= 1:
            return data.head(0)
        if not isinstance(connection, np.ndarray):
            return data
        m = connection.shape[0]
        before = np.repeat(np.arange(n - 1), m)
        after = np.repeat(np.arange(1, n), m)
        key = "x" if "x" in data.columns else "xmin"
        v = data[key].cast(pl.Float64).fill_null(np.nan).to_numpy()
        data = data[np.argsort(v, kind="stable").tolist()]
        new_data = data[before.tolist()]
        for cols, just in (
            ([c for c in data.columns if c in X_AES], connection[:, 0]),
            ([c for c in data.columns if c in Y_AES], connection[:, 1]),
        ):
            j = np.tile(just, n - 1)
            for c in cols:
                a = data[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
                new_data = new_data.with_columns(
                    pl.Series(c, a[before] * (1 - j) + a[after] * j, dtype=pl.Float64)
                )
        parts = [new_data]
        if not (connection[0] == (0.0, 0.0)).all():
            parts.insert(0, _as_types(data[:1], new_data))
        if not (connection[m - 1] == (1.0, 1.0)).all():
            parts.append(_as_types(data[n - 1 :], new_data))
        return flip_data(vec_rbind0(parts) if len(parts) > 1 else new_data, flipped)


def _as_types(rows: pl.DataFrame, like: pl.DataFrame) -> pl.DataFrame:
    """``rows`` with the column types of ``like``, which ``vec_c`` binds
    them to."""
    return rows.with_columns(
        pl.col(c).cast(like.schema[c]) for c in rows.columns if c in like.schema
    )


def stat_connect(
    mapping=None,
    data=None,
    *,
    geom="path",
    position="identity",
    connection="hv",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_connect``: each group's points joined by
    ``connection`` ("hv", "vh", "mid", "linear", or a numeric matrix of two
    columns, a step's fractions of the way in x and in y), drawn by
    ``geom``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="connect",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={"na_rm": na_rm, "connection": connection, **kwargs},
    )

"""``stat_manual()`` — ggplot2's ``StatManual`` (stat-manual.R): each
group's data passed through ``fun`` (with ``args``), the result taken as
the group's computed data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from .._util import stop_input_type
from .stat import Stat


def _identity(data):
    return data


def _as_gg_data_frame(x) -> pl.DataFrame:
    """ggplot2's ``as_gg_data_frame``: a data frame of ``x``'s columns, a
    one-column matrix as its vector (``drop_column_vec``) and a length-one
    column recycled to the others' length (``data_frame0``)."""
    if isinstance(x, pl.DataFrame):
        return x
    if hasattr(x, "to_dict") and hasattr(x, "columns"):
        x = {c: np.asarray(x[c]) for c in x.columns}
    cols = {}
    for name, v in dict(x).items():
        if isinstance(v, pl.Series):
            cols[name] = v
            continue
        a = np.asarray(v)
        if a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        cols[name] = np.atleast_1d(a)
    sizes = {len(v) for v in cols.values()} - {1}
    if len(sizes) > 1:
        raise ValueError(f"Can't recycle columns of sizes {sorted(sizes)}.")
    n = sizes.pop() if sizes else (1 if cols else 0)
    return pl.DataFrame(
        {
            name: (v if len(v) == n else pl.Series(name, list(v) * n))
            for name, v in cols.items()
        }
    )


@dataclass
class StatManual(Stat):
    def setup_params(self, data, params, panel_vars=()):
        """``StatManual$setup_params``: ``fun`` must be a function."""
        params = dict(params)
        params["fun"] = params.get("fun", _identity)
        if not callable(params["fun"]):
            stop_input_type(params["fun"], "a function", "fun")
        return params

    def compute_group(self, data, params):
        """``fun(data, !!!args)`` as a data frame: ``args`` a mapping passes
        by name, a sequence by position."""
        fun = params.get("fun", _identity)
        args = params.get("args") or {}
        if isinstance(args, dict):
            out = fun(data, **args)
        else:
            out = fun(data, *args)
        return _as_gg_data_frame(out)


def stat_manual(
    mapping=None,
    data=None,
    *,
    geom="point",
    position="identity",
    fun=_identity,
    args=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_manual``: each group's data through ``fun`` (given
    ``args``: a dict's by name, a list's by position), drawn by ``geom``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="manual",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "fun": fun,
            "args": {} if args is None else args,
            **kwargs,
        },
    )

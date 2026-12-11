"""ggplot2's limits.R: ``expand_limits()``."""

from __future__ import annotations

import numpy as np
import polars as pl


def _values(v) -> list:
    """An argument's values as a list (a scalar is one)."""
    if isinstance(v, pl.Series):
        return v.to_list()
    if isinstance(v, (list, tuple, np.ndarray)):
        return list(v)
    return [v]


def expand_limits(*args, **kwargs):
    """ggplot2's ``expand_limits(...)``: a ``geom_blank()`` layer, not
    inheriting the plot's aesthetics, whose data are the values given,
    each the aesthetic its argument names (``x = 0``, ``colour =
    ["a", "b"]``), all recycled to the longest (``rep(length.out = )``),
    so that the scales cover them. A data frame's columns come after the
    other arguments, named ``name.column`` when it is passed by name (R's
    ``unlist``); a data frame alone is passed positionally."""
    from .aes import aes_all
    from .geoms.blank import geom_blank

    columns: dict[str, list] = {}
    frames: list[tuple[str | None, pl.DataFrame]] = []
    for a in args:
        if not isinstance(a, pl.DataFrame):
            raise TypeError(
                "`expand_limits()` takes data frames by position, values by name"
            )
        frames.append((None, a))
    for name, v in kwargs.items():
        if isinstance(v, pl.DataFrame):
            frames.append((name, v))
        else:
            columns[name] = _values(v)
    for name, df in frames:
        for c in df.columns:
            columns[c if name is None else f"{name}.{c}"] = df[c].to_list()
    n = max((len(v) for v in columns.values()), default=0)
    data = pl.DataFrame(
        {
            k: [v[i % len(v)] if v else None for i in range(n)]
            for k, v in columns.items()
        },
        strict=False,
    )
    return geom_blank(aes_all(data.columns), data, inherit_aes=False)

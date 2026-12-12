"""``stat_summary_bin()`` — ggplot2's ``StatSummaryBin``
(stat-summary-bin.R): y summarised in bins of x (``compute_bins``, as
``stat_bin`` cuts them) instead of at each distinct x, by the summary
``make_summary_fun`` makes, each bin's row at its centre and as wide as
the bin."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ...R.vector import cut
from .._util import DEPRECATED, dapply, deprecate_warn, flip_data, has_flipped_aes
from .bin import compute_bins
from .bin2d import bin_loc
from .stat import Stat
from .summary import _summary_frame, make_summary_fun, mean_se


@dataclass
class StatSummaryBin(Stat):
    """ggplot2's ``StatSummaryBin``: x the main axis unless the
    orientation (``has_flipped_aes``) says y; the summary of each bin's
    rows (``dapply`` by ``bin``)."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    fun_data: Callable | str | None = None
    fun: Callable | str | None = None
    fun_min: Callable | str | None = None
    fun_max: Callable | str | None = None
    fun_args: dict = field(default_factory=dict)
    orientation: str | None = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatSummaryBin$setup_params``: the orientation and the summary
        (``make_summary_fun``, with its message when no function is
        given)."""
        params = dict(params)
        params["flipped_aes"] = bool(has_flipped_aes(data, params))
        params["fun"] = make_summary_fun(
            params.get("fun_data"),
            params.get("fun"),
            params.get("fun_max"),
            params.get("fun_min"),
            params.get("fun_args") or {},
        )
        return params

    def compute_group(self, data, params):
        """``StatSummaryBin$compute_group``: the main axis's bins on its
        scale, each row's bin (``bin_cut``, a factor of ``cut``'s labels),
        the summary of each bin, at the bin's midpoint and, unless
        ``width`` is given, as wide as the bin (0.9 on a discrete
        scale)."""
        from ..scales.ordinal import ScaleOrdinal

        flipped = bool(params.get("flipped_aes", False))
        x = "y" if flipped else "x"
        scale = (params.get("scales") or {}).get(x)
        v = data[x].cast(pl.Float64).fill_null(np.nan).to_numpy()
        bins = compute_bins(
            v,
            scale,
            breaks=params.get("breaks"),
            binwidth=params.get("binwidth"),
            bins=params.get("bins", 30),
            center=params.get("center"),
            boundary=params.get("boundary"),
            closed=params.get("closed") or "right",
        )
        data = data.with_columns(
            cut(
                v, bins["fuzzy"], right=bins["right_closed"], include_lowest=True
            ).alias("bin")
        )
        data = flip_data(data, flipped)
        fun = params.get("fun")
        if fun is None:

            def fun(df):
                return mean_se(df["y"].to_numpy())

        out = dapply(data, "bin", lambda df: _summary_frame(fun(df)))
        codes = out["bin"].to_physical().to_numpy().astype(np.int64) + 1
        mid, length = bin_loc(bins["breaks"], codes)
        width = params.get("width")
        if width is None:
            width = 0.9 if isinstance(scale, ScaleOrdinal) else length
        out = out.with_columns(
            pl.Series("x", mid, dtype=pl.Float64),
            pl.Series("width", np.broadcast_to(width, len(out)), dtype=pl.Float64),
            flipped_aes=pl.lit(flipped),
        )
        return flip_data(out, flipped)


def stat_summary_bin(
    mapping=None,
    data=None,
    *,
    geom="pointrange",
    position="identity",
    fun_data=None,
    fun=None,
    fun_max=None,
    fun_min=None,
    fun_args=None,
    bins=30,
    binwidth=None,
    breaks=None,
    na_rm=False,
    orientation=None,
    show_legend=None,
    inherit_aes=True,
    fun_y=DEPRECATED,
    fun_ymin=DEPRECATED,
    fun_ymax=DEPRECATED,
    **kwargs,
):
    """ggplot2's ``stat_summary_bin``: y summarised in ``bins`` bins of x
    (or of ``binwidth``, or at ``breaks``) by ``fun_data`` or by ``fun``,
    ``fun_min`` and ``fun_max``, each called with ``fun_args``; without
    any, ``mean_se``. ``fun_y``, ``fun_ymin`` and ``fun_ymax`` are
    deprecated for ``fun``, ``fun_min`` and ``fun_max``."""
    from ..layer import layer

    given = {"fun.y": fun_y, "fun.ymin": fun_ymin, "fun.ymax": fun_ymax}
    for old, new in (
        ("fun.y", "fun"),
        ("fun.ymin", "fun.min"),
        ("fun.ymax", "fun.max"),
    ):
        if given[old] is DEPRECATED:
            continue
        deprecate_warn(
            f"The `{old}` argument of `stat_summary_bin()` is deprecated as of "
            f"ggplot2 3.3.0.\nℹ Please use the `{new}` argument instead.",
            stacklevel=2,
        )
        if new == "fun":
            fun = given[old] if fun is None else fun
        elif new == "fun.min":
            fun_min = given[old] if fun_min is None else fun_min
        else:
            fun_max = given[old] if fun_max is None else fun_max

    return layer(
        data=data,
        mapping=mapping,
        stat=StatSummaryBin(),
        geom=geom,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "fun_data": fun_data,
            "fun": fun,
            "fun_max": fun_max,
            "fun_min": fun_min,
            "fun_args": fun_args,
            "bins": bins,
            "binwidth": binwidth,
            "breaks": breaks,
            "na_rm": na_rm,
            "orientation": orientation,
            **kwargs,
        },
    )

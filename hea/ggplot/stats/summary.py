"""``stat_summary()`` — group y by x and emit summary rows ``(y, ymin, ymax)``.

Five built-in summary helpers (looked up by name as ``fun_data="..."``),
each the R function ggplot2 names, NA dropped first:

* ``mean_se`` — sample mean ± ``mult`` × SE (default ``mult=1``).
* ``mean_cl_normal`` — mean ± t × SE at confidence ``conf`` (default 0.95).
* ``mean_cl_boot`` — mean with bootstrap CI (B resamples, default 1000).
* ``mean_sdl`` — mean ± ``mult`` sample SDs (default ``mult=2``).
* ``median_hilow`` — median + symmetric quantile envelope at ``conf``.

Pass a callable for custom: ``f(y) → {"y": ..., "ymin": ..., "ymax": ...}``.

Default geom is ``"pointrange"``, mirroring ggplot2.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rformat import NA_REAL
from ..._rquantile import r_quantile
from ..._rsum import r_mean, r_sum, r_var
from ...R import distributions as _dist
from ...R.distributions import _r_rng
from ...R.rng import RMersenneTwister
from .._util import DEPRECATED, deprecate_warn, flip_data, has_flipped_aes
from .stat import Stat


def _na_omit(x) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    return x[~np.isnan(x)]


def mean_se(x: np.ndarray, mult: float = 1.0) -> dict:
    """ggplot2's ``mean_se``: NA dropped, R's ``mean`` ± ``mult *
    sqrt(var(x) / n)``, so a single value has NA bounds."""
    x = _na_omit(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = mult * float(np.sqrt(np.float64(r_var(x)) / x.size))
    m = float(r_mean(x))
    return {"y": m, "ymin": m - se, "ymax": m + se}


def mean_cl_normal(x: np.ndarray, conf: float = 0.95) -> dict:
    """Hmisc's ``smean.cl.normal`` (ggplot2's ``mean_cl_normal``): NA
    dropped, ``xbar = sum(x)/n``, ``se = sqrt(sum((x - xbar)^2)/n/(n-1))``
    and ``xbar ± qt((1 + conf)/2, n - 1) * se``; fewer than two values give
    the mean with NA bounds."""
    x = _na_omit(x)
    n = x.size
    if n < 2:
        return {"y": float(r_mean(x)), "ymin": NA_REAL, "ymax": NA_REAL}
    xbar = float(r_sum(x)) / n
    d = x - xbar
    se = math.sqrt(float(r_sum(d * d)) / n / (n - 1))
    mult = float(_dist.qt((1 + conf) / 2, n - 1))
    return {"y": xbar, "ymin": xbar - mult * se, "ymax": xbar + mult * se}


def mean_cl_boot(
    x: np.ndarray, conf: float = 0.95, B: int = 1000, seed: int | None = None
) -> dict:
    """Hmisc's ``smean.cl.boot`` (ggplot2's ``mean_cl_boot``): NA dropped,
    R's ``mean``, and the type-7 ``(1 - conf)/2`` and ``(1 + conf)/2``
    quantiles of ``B`` bootstrap means, each R's ``sum`` of ``n`` values
    drawn by ``sample.int(n, n, TRUE)`` divided by ``n``; fewer than two
    values give NA bounds. ``seed`` starts a fresh R Mersenne-Twister
    stream, as ``set.seed(seed)`` does; without it the draws continue
    :mod:`hea.R`'s global stream."""
    x = _na_omit(x)
    n = x.size
    xbar = float(r_mean(x))
    if n < 2:
        return {"y": xbar, "ymin": NA_REAL, "ymax": NA_REAL}
    rng = RMersenneTwister(int(seed)) if seed is not None else _r_rng()
    z = (
        np.array(
            [float(r_sum(x[rng.sample_int(n, n, replace=True)])) for _ in range(int(B))]
        )
        / n
    )
    lo, hi = r_quantile(z, [(1 - conf) / 2, (1 + conf) / 2])
    return {"y": xbar, "ymin": float(lo), "ymax": float(hi)}


def mean_sdl(x: np.ndarray, mult: float = 2.0) -> dict:
    """Hmisc's ``smean.sdl`` (ggplot2's ``mean_sdl``): NA dropped, ``xbar =
    sum(x)/n`` ± ``mult * sqrt(sum((x - xbar)^2)/(n - 1))``; NA throughout
    for no values."""
    x = _na_omit(x)
    n = x.size
    if n == 0:
        return {"y": NA_REAL, "ymin": NA_REAL, "ymax": NA_REAL}
    xbar = float(r_sum(x)) / n
    d = x - xbar
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = float(np.sqrt(np.float64(r_sum(d * d)) / (n - 1)))
    return {"y": xbar, "ymin": xbar - mult * sd, "ymax": xbar + mult * sd}


def median_hilow(x: np.ndarray, conf: float = 0.95) -> dict:
    """Hmisc's ``smedian.hilow`` (ggplot2's ``median_hilow``): the type-7
    quantiles at 0.5, ``(1 - conf)/2`` and ``(1 + conf)/2`` of ``x`` with NA
    dropped."""
    q = r_quantile(_na_omit(x), [0.5, (1 - conf) / 2, (1 + conf) / 2])
    return {"y": float(q[0]), "ymin": float(q[1]), "ymax": float(q[2])}


def make_summary_fun(fun_data, fun, fun_max, fun_min, fun_args):
    """ggplot2's ``make_summary_fun``: the summary of one cell's data
    frame, ``fun_data(df$y, **fun_args)`` when given, else ``ymin``, ``y``
    and ``ymax`` from ``fun_min``, ``fun`` and ``fun_max`` (NA for one not
    given), else, with the message, ``mean_se``. A name is ``match.fun``'s
    function of that name, looked up when the summary runs."""
    from ..._rmessage import message
    from .._util import match_fun

    def as_function(x):
        return match_fun(x) if isinstance(x, str) else x

    if fun_data is not None:
        fun_data = as_function(fun_data)

        def summary(df):
            return fun_data(df["y"].to_numpy(), **fun_args)

        return summary
    if fun is not None or fun_max is not None or fun_min is not None:

        def call_f(f, x):
            if f is None:
                return NA_REAL
            return as_function(f)(x, **fun_args)

        def summary(df):
            y = df["y"].to_numpy()
            return {
                "ymin": call_f(fun_min, y),
                "y": call_f(fun, y),
                "ymax": call_f(fun_max, y),
            }

        return summary
    message("No summary function supplied, defaulting to `mean_se()`")

    def summary(df):
        return mean_se(df["y"].to_numpy())

    return summary


def _summary_frame(res) -> pl.DataFrame:
    """``data_frame0(!!!res)`` of a summary's result: a data frame as it
    is, a dict's values (numbers or vectors, recycled) as its columns."""
    if isinstance(res, pl.DataFrame):
        return res
    cols = {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in dict(res).items()}
    n = max((len(v) for v in cols.values()), default=0)
    return pl.DataFrame(
        {k: np.resize(v, n) if len(v) == 1 else v for k, v in cols.items()}
    )


def _cells(data: pl.DataFrame) -> list[pl.DataFrame]:
    """ggplot2's ``dapply(data, c("group", "x"), ...)`` split: the rows of
    each group and x, by ``id(c(group, x), drop = TRUE)`` (group the outer
    order, x the inner, each by its sorted distinct values)."""
    from ..build import _id_var

    if len(data) == 0:
        return []
    g = _id_var(data["group"])
    x = _id_var(data["x"])
    key = (g - 1) * (int(x.max()) if len(x) else 1) + x
    order = np.argsort(key, kind="stable")
    keys = key[order]
    bounds = np.flatnonzero(np.diff(keys)) + 1
    return [data[idx] for idx in np.split(order, bounds)]


def summarise_by_x(data: pl.DataFrame, summary) -> pl.DataFrame:
    """ggplot2's ``summarise_by_x``: ``summary`` of each cell of group and
    x (``dapply``), its rows led by the cell's group and x, merged (on x
    and group, in the summaries' order) with the columns constant within
    the cell (``uniquecols``) but ``y``."""
    order = [*dict.fromkeys(["group", "x", *data.columns])]
    summaries, uniques = [], []
    for cell in _cells(data):
        res = _summary_frame(summary(cell))
        if res.width == 0:
            continue
        lead = {"group": cell["group"][0], "x": cell["x"][0]}
        res = res.with_columns(
            [
                pl.lit(v, dtype=cell[k].dtype).alias(k)
                for k, v in lead.items()
                if k not in res.columns
            ]
        )
        names = [c for c in [*order, *res.columns] if c in res.columns]
        summaries.append(res.select(list(dict.fromkeys(names))))
        constant = [c for c in cell.columns if cell[c].n_unique() == 1]
        uniques.append(cell.head(1).select(constant))
    if not summaries:
        return pl.DataFrame()
    summary_df = pl.concat(summaries, how="diagonal_relaxed")
    unique_df = pl.concat(uniques, how="diagonal_relaxed")
    if "y" in unique_df.columns:
        unique_df = unique_df.drop("y")
    by = ["x", "group"]
    left = [c for c in summary_df.columns if c not in by]
    right = [c for c in unique_df.columns if c not in by]
    both = set(left) & set(right)
    summary_df = summary_df.rename({c: f"{c}.x" for c in both})
    unique_df = unique_df.rename({c: f"{c}.y" for c in both})
    out = summary_df.with_row_index("__row").join(
        unique_df, on=by, how="inner", nulls_equal=True
    )
    return (
        out.sort("__row")
        .drop("__row")
        .select([*by, *[c for c in out.columns if c not in (*by, "__row")]])
    )


@dataclass
class StatSummary(Stat):
    """ggplot2's ``StatSummary``: ``summarise_by_x`` of each panel with the
    summary ``setup_params`` makes (``make_summary_fun``), x the main axis
    unless the orientation (``has_flipped_aes``) says y."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    fun_data: Callable | str | None = None
    fun: Callable | str | None = None
    fun_min: Callable | str | None = None
    fun_max: Callable | str | None = None
    fun_args: dict = field(default_factory=dict)
    orientation: str | None = None

    def setup_params(self, data, params, panel_vars=()):
        params = dict(params)
        params["flipped_aes"] = bool(
            has_flipped_aes(data, {**params, "orientation": self.orientation})
        )
        params["fun"] = make_summary_fun(
            self.fun_data, self.fun, self.fun_max, self.fun_min, self.fun_args or {}
        )
        return params

    def compute_panel(self, data, params):
        flipped = bool(params.get("flipped_aes", False))
        data = flip_data(data, flipped)
        fun = params.get("fun")
        if fun is None:

            def fun(df):
                return mean_se(df["y"].to_numpy())

        summarised = summarise_by_x(data, fun)
        summarised = summarised.with_columns(flipped_aes=pl.lit(flipped))
        return flip_data(summarised, flipped)


def stat_summary(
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
    orientation=None,
    fun_y=DEPRECATED,
    fun_ymin=DEPRECATED,
    fun_ymax=DEPRECATED,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_summary``: each x's y summarised by ``fun_data``
    (a function of the values returning ``y``, ``ymin``, ``ymax``; a
    function or its name, as ``match.fun`` finds it: ``"mean_se"``,
    ``"mean_cl_normal"``, ...) or by ``fun``, ``fun_min`` and ``fun_max``
    (each of the values to one number; ``"mean"``, ``"median"``, ...), each
    called with ``fun_args``; without any, ``mean_se``. ``geom``,
    ``"pointrange"`` by default, is a geom or a geom's name. ``fun_y``,
    ``fun_ymin`` and ``fun_ymax`` are deprecated for ``fun``, ``fun_min``
    and ``fun_max``."""
    from ..layer import layer

    for old, new in (
        ("fun.y", "fun"),
        ("fun.ymin", "fun.min"),
        ("fun.ymax", "fun.max"),
    ):
        given = {"fun.y": fun_y, "fun.ymin": fun_ymin, "fun.ymax": fun_ymax}[old]
        if given is DEPRECATED:
            continue
        deprecate_warn(
            f"The `{old}` argument of `stat_summary()` is deprecated as of "
            f"ggplot2 3.3.0.\nℹ Please use the `{new}` argument instead.",
            stacklevel=2,
        )
        if new == "fun":
            fun = given if fun is None else fun
        elif new == "fun.min":
            fun_min = given if fun_min is None else fun_min
        else:
            fun_max = given if fun_max is None else fun_max

    return layer(
        data=data,
        mapping=mapping,
        stat=StatSummary(),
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
            "na_rm": na_rm,
            "orientation": orientation,
            **kwargs,
        },
    )

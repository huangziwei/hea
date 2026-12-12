"""ggplot2's ``geom_qq`` (``stat_qq``) and ``geom_qq_line``
(``stat_qq_line``): the sorted ``sample`` against the theoretical quantiles
of ``distribution`` at ``ppoints(n)``, and the line through the ``line_p``
quantile pair, drawn by ``geom_abline``.

``distribution`` names R's quantile function without its ``q`` (``"norm"``
for ``qnorm``, the default; ``"t"``, ``"exp"``, ...), taken from
:mod:`hea.R.distributions` with its parameters in ``dparams`` by R's names
(``{"df": 3}``); a quantile function itself, or a ``scipy.stats`` name R
lacks, also works.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import polars as pl

from ..._rquantile import r_quantile
from ...R.stats_summary import ppoints
from .stat import Stat


def _sorted_sample(data: pl.DataFrame) -> np.ndarray:
    """``sort(data$sample)``: the sample's values in increasing order, NA
    dropped."""
    x = data["sample"].cast(pl.Float64).drop_nulls().to_numpy()
    return np.sort(x[~np.isnan(x)])


def _ppf(distribution, dparams: dict):
    """The quantile function ``p -> q(p, **dparams)``: a callable as given,
    else R's ``q<name>`` from :mod:`hea.R.distributions` (``"norm"`` is
    ``qnorm``, ggplot2's default), with R's argument names in ``dparams``; a
    name R lacks falls back to that ``scipy.stats`` distribution's
    ``ppf``."""
    if callable(distribution):
        return lambda p: np.asarray(distribution(p, **(dparams or {})), dtype=float)
    from ...R import distributions as rdist

    name = {"normal": "norm", "expon": "exp"}.get(distribution, distribution)
    rq = getattr(rdist, f"q{name}", None)
    if rq is not None:
        return lambda p: np.asarray(
            rq(np.asarray(p, dtype=float), **(dparams or {})), dtype=float
        )
    from scipy import stats as scstats

    dist = getattr(scstats, name, None)
    if dist is None:
        raise ValueError(
            f"stat_qq: unknown distribution {distribution!r}; "
            "must be an R distribution name (qnorm -> 'norm'), a scipy.stats "
            "continuous distribution name or a quantile function"
        )

    def ppf(p):
        return dist.ppf(p, **(dparams or {}))

    return ppf


@dataclass
class StatQq(Stat):
    """ggplot2's ``StatQq``: ``sample`` sorted and ``theoretical``, the
    ``distribution``'s quantiles at ``quantiles`` (``ppoints(n)``)."""

    required_aes: ClassVar[tuple[str, ...]] = ("sample",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "x": "theoretical",
        "y": "sample",
    }
    distribution: Any = "norm"
    dparams: dict = field(default_factory=dict)

    def compute_group(self, data, params):
        sample = _sorted_sample(data)
        n = len(sample)
        quantiles = params.get("quantiles")
        if quantiles is None:
            quantiles = ppoints(n)
        elif len(np.atleast_1d(quantiles)) != n:
            raise ValueError(
                "The length of `quantiles` must match the length of the data."
            )
        theoretical = _ppf(self.distribution, self.dparams)(
            np.asarray(quantiles, dtype=float)
        )
        return pl.DataFrame(
            {"sample": sample, "theoretical": np.asarray(theoretical, dtype=float)}
        )


@dataclass
class StatQqLine(Stat):
    """ggplot2's ``StatQqLine``: the line through the ``line_p`` quantiles
    (type 7) of ``sample`` against the ``distribution``'s, as ``slope`` and
    ``intercept``, and its ends ``x``, ``y`` at the range of the
    theoretical quantiles, or with ``fullrange`` at the x scale's
    ``dimension()`` when the panel has an x scale."""

    required_aes: ClassVar[tuple[str, ...]] = ("sample",)
    dropped_aes: ClassVar[tuple[str, ...]] = ("sample",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {"x": "x", "y": "y"}
    distribution: Any = "norm"
    dparams: dict = field(default_factory=dict)
    line_p: tuple = (0.25, 0.75)
    fullrange: bool = False

    def compute_group(self, data, params):
        from ..._rformat import r_as_character_double
        from .._util import cli_collapse

        sample = _sorted_sample(data)
        n = len(sample)
        quantiles = params.get("quantiles")
        if quantiles is None:
            quantiles = ppoints(n)
        elif len(np.atleast_1d(quantiles)) != n:
            raise ValueError("`quantiles` must have the same length as the data.")
        ppf = _ppf(self.distribution, self.dparams)
        theoretical = np.asarray(ppf(np.asarray(quantiles, dtype=float)), dtype=float)
        line_p = np.atleast_1d(np.asarray(self.line_p, dtype=float))
        if len(line_p) != 2:
            shown = cli_collapse(r_as_character_double(float(v)) for v in line_p)
            raise ValueError(
                f"Cannot fit line quantiles {shown}. `line.p` must have length 2."
            )
        x_coords = np.asarray(ppf(line_p), dtype=float)
        y_coords = r_quantile(sample, line_p)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (y_coords[1] - y_coords[0]) / (x_coords[1] - x_coords[0])
        intercept = y_coords[0] - slope * x_coords[0]
        scale = (params.get("scales") or {}).get("x")
        if self.fullrange and scale is not None:
            x = np.asarray(scale.dimension(), dtype=float)
        else:
            x = np.array([np.min(theoretical), np.max(theoretical)])
        return pl.DataFrame(
            {
                "x": x,
                "y": slope * x + intercept,
                "slope": np.full(2, slope),
                "intercept": np.full(2, intercept),
            }
        )


def geom_qq(
    mapping=None,
    data=None,
    *,
    geom="point",
    position="identity",
    distribution="norm",
    dparams=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_qq`` (``stat_qq``): ``aes(sample = ...)``'s sorted
    values against the theoretical quantiles of ``distribution``, drawn
    by ``geom``; a ``quantiles`` parameter replaces ``ppoints(n)``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="qq",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "distribution": distribution,
            "dparams": dparams,
            **kwargs,
        },
    )


stat_qq = geom_qq


def geom_qq_line(
    mapping=None,
    data=None,
    *,
    geom="abline",
    position="identity",
    distribution="norm",
    dparams=None,
    line_p=(0.25, 0.75),
    fullrange=False,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_qq_line`` (``stat_qq_line``): the line through the
    ``line_p`` quantile pair of ``aes(sample = ...)`` against the
    theoretical quantiles, drawn by ``geom``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="qq_line",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "distribution": distribution,
            "dparams": dparams,
            "line_p": line_p,
            "fullrange": fullrange,
            **kwargs,
        },
    )


stat_qq_line = geom_qq_line

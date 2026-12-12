"""ggplot2's ``StatQuantile`` (stat-quantilemethods.R): each group's
quantile regression lines, fitted by quantreg's ``rq`` (:mod:`hea.models.rq`)
and predicted at 100 points over the group's x range."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rformat import r_as_character_double
from ..._rmessage import message
from .._util import vec_rbind0
from .stat import Stat


@dataclass
class StatQuantile(Stat):
    """ggplot2's ``StatQuantile``: for each of ``quantiles``, the fit of
    ``formula`` (``y ~ x`` unless given) by ``method`` ("rq", or a
    function called as ``method(formula, data, tau, weights, **method_args)``
    whose result predicts on new data), predicted at ``xseq`` (100 points
    from the group's least x to its greatest); each line its own group,
    "<group>-<quantile>"."""

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)
    quantiles: object = (0.25, 0.5, 0.75)
    formula: object = None
    xseq: object = None
    method: object = "rq"
    method_args: dict = field(default_factory=dict)
    lambda_: float = 1

    def compute_group(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        from ...R import seq

        method = self.method
        formula = self.formula
        if formula is None:
            if method == "rqss":
                raise NotImplementedError(
                    "stat_quantile(method = 'rqss'): quantreg's rqss is not ported"
                )
            formula = "y ~ x"
            message(f"Smoothing formula not specified. Using: {formula}")
        if "weight" not in data.columns:
            data = data.with_columns(weight=pl.lit(1.0))
        xseq = self.xseq
        if xseq is None:
            x = data["x"].cast(pl.Float64).drop_nulls().drop_nans()
            xseq = seq(float(x.min()), float(x.max()), length_out=100)
        grid = pl.DataFrame({"x": np.asarray(xseq, dtype=float)})
        if method == "rq":
            from ...models.rq import rq

            fit = rq
        elif method == "rqss":
            raise NotImplementedError(
                "stat_quantile(method = 'rqss'): quantreg's rqss is not ported"
            )
        elif callable(method):
            fit = method
        else:
            raise ValueError(f'could not find function "{method}"')
        quantiles = np.atleast_1d(np.asarray(self.quantiles, dtype=float))
        return vec_rbind0(
            [
                quant_pred(
                    float(q), data, fit, formula, grid, dict(self.method_args or {})
                )
                for q in quantiles
            ]
        )


def quant_pred(quantile, data, method, formula, grid, method_args) -> pl.DataFrame:
    """stat-quantilemethods.R's ``quant_pred``: ``method(formula, data,
    tau = quantile, weights = weight, ...)``'s predictions on ``grid``,
    with the quantile and the group "<data's first group>-<quantile>"."""
    model = method(
        formula,
        data,
        tau=quantile,
        weights=data["weight"].cast(pl.Float64).to_numpy(),
        **method_args,
    )
    y = np.asarray(model.predict(newdata=grid), dtype=float)
    group = data["group"][0] if "group" in data.columns else -1
    label = f"{_r_as_character(group)}-{r_as_character_double(quantile)}"
    return grid.with_columns(
        y=pl.Series(y),
        quantile=pl.lit(quantile),
        group=pl.lit(label),
    )


def _r_as_character(v) -> str:
    """``as.character`` of a group id: an integer as its digits."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def stat_quantile(
    mapping=None,
    data=None,
    *,
    geom="quantile",
    position="identity",
    quantiles=(0.25, 0.5, 0.75),
    formula=None,
    method="rq",
    method_args=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_quantile`` (``make_constructor(StatQuantile, geom =
    "quantile")``): the layer of :class:`StatQuantile`, drawn as
    :class:`hea.ggplot.geoms.quantile.GeomQuantile` by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="quantile",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "quantiles": quantiles,
            "formula": formula,
            "method": method,
            "method_args": {} if method_args is None else method_args,
            **kwargs,
        },
    )

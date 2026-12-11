"""``stat_ellipse()`` — ggplot2's ``StatEllipse`` (stat-ellipse.R): per
group, the ``level`` ellipse of the points' x and y, from a multivariate t
fit (MASS's ``cov.trob``, ``type = "t"``), the weighted covariance
(``cov.wt``, ``"norm"``), or a circle of radius ``level`` over the larger
side of the smaller variance's Cholesky factor (``"euclid"``), traced
through ``segments`` steps."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rlinalg import r_chol, r_crossprod, r_matprod, r_matvec, r_svd
from ..._rmath1 import r_cos, r_sin
from ..._rmessage import message
from ..._rsum import r_colsums, r_mean, r_sum
from ...R.nmath import qf
from .._util import IfCall, with_call
from .stat import Stat


def _if_all_below(d: np.ndarray, tol: float) -> bool:
    """``if (all(d < tol))``: FALSE when any known ``d`` is not below
    ``tol``, else R's error for a missing value when any ``d`` is NaN."""
    nan = np.isnan(d)
    if not (d[~nan] < tol).all():
        return False
    if nan.any():
        raise with_call(
            ValueError("missing value where TRUE/FALSE needed"),
            IfCall("all(abs(w - w0) < tol)"),
        )
    return True


def cov_wt(x: np.ndarray, wt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``stats::cov.wt(x, wt)`` (cov.wt.R) with ``center = TRUE`` and
    ``method = "unbiased"``: the weights scaled to sum to one, their mean
    of the rows (``colSums``), and ``crossprod`` of the rows less it, each
    scaled by its weight's square root, over ``1 - sum(wt^2)``. Returns
    ``(cov, center)``."""
    if not np.isfinite(x).all():
        raise with_call(
            ValueError("'x' must contain finite values only"), "stats::cov.wt"
        )
    n = x.shape[0]
    if wt.size != n:
        raise with_call(
            ValueError("length of 'wt' must equal the number of rows in 'x'"),
            "stats::cov.wt",
        )
    bad = with_call(
        ValueError("weights must be non-negative and not all zero"), "stats::cov.wt"
    )
    if (wt < 0).any():
        raise bad
    if np.isnan(wt).any():
        raise with_call(
            ValueError("missing value where TRUE/FALSE needed"),
            IfCall("any(wt < 0) || (s <- sum(wt)) == 0"),
        )
    s = r_sum(wt)
    if s == 0:
        raise bad
    wt = wt / s
    center = r_colsums(wt[:, None] * x)
    xs = np.sqrt(wt)[:, None] * (x - center)
    return r_crossprod(xs) / (1 - r_sum(wt * wt)), center


def cov_trob(
    x: np.ndarray, wt: np.ndarray, nu: float = 5.0, maxit: int = 25, tol: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """MASS's ``cov.trob(x, wt)`` (cov.trob.R) with ``center = TRUE``: the
    rows of positive weight, a location and the scatter of a multivariate
    t with ``nu`` degrees of freedom, re-weighting each row by ``(nu + p)
    / (nu + Q)`` (``Q`` its squared distance in the current scatter's
    metric, from the SVD) until no weight moves by ``tol``, at most
    ``maxit`` times; R's warning when that or the fit's checks fail.
    Returns ``(cov, center)``."""
    if np.isnan(x).any() or np.isinf(x).any():
        raise with_call(ValueError("missing or infinite values in 'x'"), "test.values")
    n, p = x.shape
    if np.isnan(wt).any() or np.isinf(wt).any():
        raise with_call(ValueError("missing or infinite values in 'x'"), "test.values")
    if wt.size != n:
        raise with_call(
            ValueError("length of 'wt' must equal number of observations"),
            "MASS::cov.trob",
        )
    if (wt < 0).any():
        raise with_call(ValueError("negative weights not allowed"), "MASS::cov.trob")
    if not r_sum(wt):
        raise with_call(ValueError("no positive weights"), "MASS::cov.trob")
    keep = wt > 0
    x = x[keep]
    wt = wt[keep]
    loc = r_colsums(wt[:, None] * x) / r_sum(wt)
    w = wt * (1 + p / nu)
    endit = 0
    q = xc = None
    for it in range(1, maxit + 1):
        w0 = w
        xc = x - loc
        sx = r_svd(np.sqrt(w / r_sum(w))[:, None] * xc, nu=0)
        with np.errstate(divide="ignore"):  # R's 1/0 is a silent Inf
            wx = r_matprod(r_matprod(xc, sx["v"]), np.diag(1 / sx["d"]))
        q = r_matvec(wx * wx, np.ones(p))
        w = (wt * (nu + p)) / (nu + q)
        loc = r_colsums(w[:, None] * x) / r_sum(w)
        if _if_all_below(np.abs(w - w0), tol):
            break
        endit = it
    if (
        endit == maxit
        or abs(r_mean(w) - r_mean(wt)) > tol
        or abs(r_mean(w * q) / p - 1) > tol
    ):
        warnings.warn("Probable convergence failure", UserWarning, stacklevel=2)
    return r_crossprod(np.sqrt(w)[:, None] * xc) / r_sum(wt), loc


def calculate_ellipse(
    data: pl.DataFrame, vars_: tuple[str, str], type_: str, level, segments
) -> pl.DataFrame:
    """ggplot2's ``calculate_ellipse``: the weights scaled to sum to one,
    the shape and centre for ``type_``, and the points ``center + radius *
    (cos a, sin a) %*% chol(shape)`` at ``segments + 1`` angles round the
    circle, the radius ``sqrt(2 * qf(level, 2, n - 1))`` (``level`` over
    the factor's largest entry for ``"euclid"``); R's message and a row
    of NA for an unknown type or fewer than four points."""
    n = len(data)
    dfd = n - 1
    if "weight" in data.columns:
        weight = data["weight"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    else:
        weight = np.ones(n)
    weight = weight / r_sum(weight)
    if type_ not in ("t", "norm", "euclid"):
        message("Unrecognized ellipse type")
        ellipse = np.full((1, 2), np.nan)
    elif dfd < 3:
        message("Too few points to calculate an ellipse")
        ellipse = np.full((1, 2), np.nan)
    else:
        x = np.column_stack(
            [data[v].cast(pl.Float64).fill_null(np.nan).to_numpy() for v in vars_]
        )
        if type_ == "t":
            shape, center = cov_trob(x, weight * n)
        else:
            shape, center = cov_wt(x, weight)
            if type_ == "euclid":
                shape = np.diag(np.repeat(np.diag(shape).min(), 2))
        try:
            chol_decomp = r_chol(shape)
        except ValueError as e:
            raise with_call(e, "chol.default") from None
        if type_ == "euclid":
            radius = level / chol_decomp.max()
        else:
            radius = math.sqrt(2 * qf(level, 2, dfd))
        angles = np.arange(int(segments) + 1) * 2.0 * math.pi / segments
        unit_circle = np.column_stack([r_cos(angles), r_sin(angles)])
        ellipse = center + radius * r_matprod(unit_circle, chol_decomp)
    return pl.DataFrame(
        {vars_[0]: ellipse[:, 0], vars_[1]: ellipse[:, 1]},
        schema={vars_[0]: pl.Float64, vars_[1]: pl.Float64},
    )


@dataclass
class StatEllipse(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")
    optional_aes: ClassVar[tuple[str, ...]] = ("weight",)
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)

    def setup_params(self, data, params, panel_vars=()):
        """``StatEllipse$setup_params``: ``type`` "t" when unset."""
        params = dict(params)
        if params.get("type") is None:
            params["type"] = "t"
        return params

    def compute_group(self, data, params):
        """``StatEllipse$compute_group``: :func:`calculate_ellipse` of x
        and y."""
        return calculate_ellipse(
            data,
            ("x", "y"),
            params.get("type", "t"),
            params.get("level", 0.95),
            params.get("segments", 51),
        )


def stat_ellipse(
    mapping=None,
    data=None,
    *,
    geom="path",
    position="identity",
    type="t",
    level=0.95,
    segments=51,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_ellipse``: each group's ``level`` ellipse (``type``
    "t", "norm" or "euclid"), traced in ``segments`` steps, drawn by
    ``geom``."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="ellipse",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "type": type,
            "level": level,
            "segments": segments,
            "na_rm": na_rm,
            **kwargs,
        },
    )

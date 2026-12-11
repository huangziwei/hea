"""``stat_smooth()`` — fit a smoother and evaluate it on a grid, ggplot2's
``StatSmooth``.

The method is settled once per layer: ``"loess"`` while every group of
every panel has fewer than 1000 rows, ``"gam"`` (``y ~ s(x, bs = "cs")``,
REML) from there, or the ``method`` given (``"lm"``, ``"glm"``,
``"gam"``, ``"loess"``). Each group is fitted with its ``weight`` and
predicted on ``xseq``; ``ymin``/``ymax`` are the band ``predictdf`` gives
for the model's class. ``loess`` here is hea's own local regression, not
R's ``stats::loess``.

Output columns are ``x``, ``y`` (= fit), ``ymin``, ``ymax`` (CI bounds), and
``se``. ``geom_smooth`` then layers a ribbon (ymin..ymax) plus a path (y).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

from ..._dispatch import rs_fn
from ..._rmessage import message
from ...R import nmath as _nmath
from .._util import flip_data, has_flipped_aes, to_numeric_aes, with_parent
from .stat import Stat

_rs_loess = rs_fn("loess_eval")


@dataclass
class LoessFit:
    """Result of fitting a loess smoother. Holds enough state to predict at
    new x values via :meth:`predict`."""

    x: np.ndarray
    y: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    span: float
    degree: int
    family: str
    iterations: int
    sigma: float  # residual standard deviation
    df_residual: float  # n - trace(S)
    robust_weights: np.ndarray  # final M-step weights (1s for gaussian)

    def predict(self, newx, *, se: bool = False):
        """Evaluate the fitted smoother at ``newx``.

        With ``se=False`` returns the fitted vector. With ``se=True``
        returns ``(fit, se)`` where ``se`` is the pointwise standard error.
        """
        newx = np.asarray(newx, dtype=float)
        fit, var = _loess_eval(
            newx,
            self.x,
            self.y,
            self.span,
            self.degree,
            self.robust_weights,
            want_var=se,
        )
        se_arr = self.sigma * np.sqrt(np.maximum(var, 0.0)) if se else None

        return (fit, se_arr) if se else fit


def loess(
    x,
    y,
    *,
    span: float = 0.75,
    degree: int = 2,
    family: str = "gaussian",
    iterations: int = 4,
) -> LoessFit:
    """Fit a loess smoother. See :class:`LoessFit` for what comes back."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1-D arrays")
    if len(x) != len(y):
        raise ValueError(f"length mismatch: x={len(x)}, y={len(y)}")
    if not 0 < span <= 1:
        raise ValueError(f"span must be in (0, 1], got {span}")
    if degree not in (1, 2):
        raise ValueError(f"degree must be 1 or 2, got {degree}")
    if family not in ("gaussian", "symmetric"):
        raise ValueError(f"family must be 'gaussian' or 'symmetric', got {family!r}")

    n = len(x)
    robust_w = np.ones(n)
    n_robust_iter = iterations if family == "symmetric" else 0

    for _ in range(n_robust_iter + 1):
        fitted, leverages = _loess_eval(x, x, y, span, degree, robust_w, want_var=True)

        residuals = y - fitted

        if family != "symmetric":
            break

        s = np.median(np.abs(residuals))
        if s == 0:
            break
        u = residuals / (6.0 * s)
        robust_w = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)

    eff_p = max(degree + 1, np.sum(leverages))
    df_residual = max(n - eff_p, 1.0)
    sigma = float(np.sqrt(np.sum(residuals**2 * robust_w) / df_residual))

    return LoessFit(
        x=x,
        y=y,
        fitted=fitted,
        residuals=residuals,
        span=span,
        degree=degree,
        family=family,
        iterations=n_robust_iter,
        sigma=sigma,
        df_residual=df_residual,
        robust_weights=robust_w,
    )


def _loess_local_fit(
    x_query: float,
    x: np.ndarray,
    y: np.ndarray,
    span: float,
    degree: int,
    extra_w: np.ndarray,
    *,
    want_var: bool,
):
    """Fit a local polynomial of given degree at ``x_query`` using
    ``span`` fraction of nearest neighbours of ``x``. ``extra_w`` is the
    M-step robustness vector (or all-1 for gaussian). Returns
    ``(beta, var00)`` — coefficients of the centred polynomial and the
    [0, 0] entry of ``(X^T W X)^-1`` (variance of β_0)."""
    n = len(x)
    k = max(int(np.ceil(span * n)), degree + 1)

    d = np.abs(x - x_query)
    if k >= n:
        h = d.max()
    else:
        h = np.partition(d, k - 1)[k - 1]

    if h <= 0:
        w = (d == 0).astype(float) * extra_w
        if w.sum() == 0:
            return np.zeros(degree + 1), 1e300
        beta = np.zeros(degree + 1)
        beta[0] = np.average(y, weights=w)
        return beta, np.inf

    u = d / h
    tricube = np.where(u < 1, (1 - u**3) ** 3, 0.0)
    w = tricube * extra_w

    if (w > 0).sum() < degree + 1:
        return np.full(degree + 1, np.nan), np.nan

    xc = x - x_query
    X = np.column_stack([xc**p for p in range(degree + 1)])
    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)

    if want_var:
        XtWX = Xw.T @ Xw
        try:
            inv = np.linalg.inv(XtWX)
            var00 = float(inv[0, 0])
        except np.linalg.LinAlgError:
            var00 = np.nan
        return beta, var00
    return beta, np.nan


def _loess_eval(xq, x, y, span, degree, extra_w, want_var):
    """Per-query local fits at ``xq`` against data ``(x, y)``."""
    xq = np.asarray(xq, dtype=float)
    if _rs_loess is not None:
        fitted, var = _rs_loess(
            np.ascontiguousarray(xq),
            np.ascontiguousarray(np.asarray(x, dtype=float)),
            np.ascontiguousarray(np.asarray(y, dtype=float)),
            float(span),
            int(degree),
            np.ascontiguousarray(np.asarray(extra_w, dtype=float)),
            bool(want_var),
        )
        return np.asarray(fitted), np.asarray(var)
    m = len(xq)
    fitted = np.empty(m)
    var = np.empty(m)
    for i in range(m):
        beta, var00 = _loess_local_fit(
            xq[i], x, y, span, degree, extra_w, want_var=want_var
        )
        fitted[i] = beta[0]
        var[i] = var00
    return fitted, var


@dataclass
class StatSmooth(Stat):
    """ggplot2's ``StatSmooth`` (stat-smooth.R): ``setup_params`` settles
    the method and formula once per layer, ``compute_group`` fits each
    group and predicts on ``xseq``, and ``predictdf``
    (stat-smooth-methods.R) gives the band per model class."""

    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-smooth.R

    method: str | None = None  # None or "auto": loess, gam from 1000 rows
    formula: str | None = None
    se: bool = True
    level: float = 0.95
    span: float = 0.75
    n: int = 80
    fullrange: bool = False
    xseq: object = None
    method_args: dict = field(default_factory=dict)

    required_aes: ClassVar[tuple[str, ...]] = ("x", "y")

    def setup_params(self, data: pl.DataFrame, params: dict, panel_vars=()) -> dict:
        """The orientation (``has_flipped_aes(ambiguous = TRUE)``: flipped
        only by ``orientation = "y"`` or the data's ``flipped_aes``), the
        method by the largest group of any panel (loess below 1000 rows,
        else gam), the default formula (``y ~ s(x, bs = "cs")`` for gam,
        ``y ~ x`` otherwise), loess's ``span`` and gam's REML, and the
        message naming what was chosen."""
        params = dict(params)
        params["flipped_aes"] = has_flipped_aes(data, params, ambiguous=True)
        msg = []
        method = self.method
        if method is None or method == "auto":
            keys = [c for c in ("group", *panel_vars) if c in data.columns]
            if keys and len(data):
                max_group = int(data.group_by(keys).len()["len"].max())
            else:
                max_group = len(data)
            method = "loess" if max_group < 1000 else "gam"
            msg.append(f"method = '{method}'")
        formula = self.formula
        if formula is None:
            formula = 'y ~ s(x, bs = "cs")' if method == "gam" else "y ~ x"
            msg.append(f"formula = '{formula}'")
        method_args = dict(self.method_args or {})
        if method == "loess":
            method_args["span"] = 0.75 if self.span is None else self.span
        if method == "gam":
            method_args.setdefault("method", "REML")
        if msg:
            message("`geom_smooth()` using " + " and ".join(msg))
        params.update(method=method, formula=formula, method_args=method_args)
        return params

    def compute_group(self, data, params):
        """``StatSmooth$compute_group``: the group's data flipped by
        ``flipped_aes``; no fit for fewer than two distinct x; the model
        predicted on ``xseq``, else on ``n`` points over the x range, or
        with ``fullrange`` over the dimension of the scale of the axis
        that x is (the y scale when flipped, where ggplot2 4.0.3 takes
        the x scale's); a failed fit is the warning "Failed to fit group
        ...". The prediction carries ``flipped_aes`` and is flipped
        back."""
        from ...R import seq

        if "method" not in params:
            params = self.setup_params(data, params)
        flipped = params.get("flipped_aes") is True
        data = flip_data(data, flipped)
        x = to_numeric_aes(data["x"])
        if np.unique(x).size < 2:
            return pl.DataFrame()
        frame = pl.DataFrame({"x": x, "y": to_numeric_aes(data["y"])})
        w = (
            np.asarray(data["weight"].to_numpy(), dtype=float)
            if "weight" in data.columns
            else np.ones(len(x))
        )
        if self.xseq is not None:
            xseq = np.asarray(self.xseq, dtype=float)
        else:
            # positions are doubles once mapped, so ggplot2's integer branch
            # (the distinct x values) is never taken
            if self.fullrange:
                scale = (params.get("scales") or {}).get("y" if flipped else "x")
                lo, hi = scale.dimension()
            else:
                lo, hi = float(np.min(x)), float(np.max(x))
            xseq = np.asarray(seq(lo, hi, length_out=self.n), dtype=float)
        try:
            out = _predictdf(
                params["method"],
                params["formula"],
                frame,
                w,
                xseq,
                se=self.se,
                level=self.level,
                method_args=params["method_args"],
            )
        except Exception as exc:  # noqa: BLE001 (R's try_fetch catches every error)
            group = data["group"][0] if "group" in data.columns else -1
            warnings.warn(
                with_parent(f"Failed to fit group {group}.", exc),
                UserWarning,
                stacklevel=2,
            )
            return pl.DataFrame()
        prediction = pl.DataFrame(out).with_columns(flipped_aes=pl.lit(flipped))
        return flip_data(prediction, flipped)


def _predictdf(method, formula, frame, w, xseq, *, se, level, method_args):
    """``predictdf`` for the model ``method(formula, data, weights = w,
    ...)``: lm's confidence interval at ``level`` (``predict.lm``), glm's
    and gam's ``qnorm(level / 2 + 0.5)`` band on the link scale mapped back
    through ``linkinv``, loess's ``qt(level / 2 + 0.5, df)`` band."""
    new = pl.DataFrame({"x": xseq})
    args = dict(method_args)
    if method == "loess":
        fit = loess(
            frame["x"].to_numpy(), frame["y"].to_numpy(), span=args.get("span", 0.75)
        )
        if not se:
            return {"x": xseq, "y": fit.predict(xseq)}
        y, se_fit = fit.predict(xseq, se=True)
        ci = se_fit * _nmath.qt(level / 2 + 0.5, fit.df_residual, True, False)
        return {"x": xseq, "y": y, "ymin": y - ci, "ymax": y + ci, "se": se_fit}
    if method == "lm":
        from ...models.lm import lm

        fit = lm(formula, frame, weights=w, **args)
        if not se:
            return {"x": xseq, "y": fit.predict(newdata=new)["fit"].to_numpy()}
        pred = fit.predict(newdata=new, interval="confidence", level=level, se_fit=True)
        return {
            "x": xseq,
            "y": pred["fit"].to_numpy(),
            "ymin": pred["lwr"].to_numpy(),
            "ymax": pred["upr"].to_numpy(),
            "se": pred["se.fit"].to_numpy(),
        }
    if method in ("glm", "gam"):
        if "family" in args:
            args["family"] = _resolve_family(args["family"])
        if method == "glm":
            from ...models.glm import glm

            fit = glm(formula, frame, weights=w, **args)
            pred = fit.predict(new=new, type="link", se_fit=se)
        else:
            from ...models.gam import gam

            fit = gam(formula, frame, weights=w, **args)
            pred = fit.predict(newdata=new, type="link", se_fit=se)
        linkinv = fit.family.link.linkinv
        eta = pred["fit"].to_numpy()
        if not se:
            return {"x": xseq, "y": linkinv(eta)}
        se_fit = pred["se.fit"].to_numpy()
        std = _nmath.qnorm5(level / 2 + 0.5, 0.0, 1.0, True, False)
        return {
            "x": xseq,
            "y": linkinv(eta),
            "ymin": linkinv(eta - std * se_fit),
            "ymax": linkinv(eta + std * se_fit),
            "se": se_fit,
        }
    raise ValueError(f"stat_smooth: unknown method {method!r}")


def _resolve_family(family):
    """Coerce ``family`` to a :class:`hea.family.Family` instance."""
    from ...family import Family, gaussian

    if family is None:
        return gaussian()
    if isinstance(family, Family):
        return family
    if callable(family):
        result = family()
        if isinstance(result, Family):
            return result
    if isinstance(family, str):
        import hea.family as _f

        name = family.lower().replace(".", "_")
        cls = getattr(_f, name, None)
        if cls is None:
            raise ValueError(
                f"unknown family {family!r}; expected one of gaussian, "
                "binomial, poisson, Gamma, inverse_gaussian, quasi"
            )
        return cls()
    raise TypeError(
        f"family must be None, a Family instance, or a string; "
        f"got {type(family).__name__}"
    )


def stat_smooth(
    mapping=None,
    data=None,
    *,
    geom="smooth",
    position="identity",
    orientation=None,
    method=None,
    formula=None,
    se=True,
    n=80,
    span=0.75,
    fullrange=False,
    xseq=None,
    level=0.95,
    method_args=None,
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_smooth``: the layer of :class:`StatSmooth`,
    drawn as a smooth by default."""
    from ..layer import Layer

    return Layer(
        geom=geom,
        stat="smooth",
        position=position,
        mapping=mapping,
        data=data,
        geom_params={
            "orientation": orientation,
            "method": method,
            "formula": formula,
            "se": se,
            "n": n,
            "span": span,
            "fullrange": fullrange,
            "xseq": xseq,
            "level": level,
            "method_args": method_args,
            **kwargs,
        },
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
    )

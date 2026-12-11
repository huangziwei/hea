"""quantreg's ``rq`` (quantreg 6.1, GPL >= 2): linear quantile regression
by ``method = "br"``, ``rq.fit.br``'s Barrodale-Roberts simplex
(:mod:`hea.models._rqbr`), with its quantile process and its rank-inversion
confidence intervals; ``rq.fit``, ``rq.wfit``, ``bandwidth.rq`` and
``predict.rq``."""

from __future__ import annotations

import sys
import warnings

import numpy as np

from .._rformat import r_as_character_double, r_format_num
from .._rlinalg import r_crossprod, r_matprod, r_matvec, r_solve
from .._rpow import _r_pow_scalar
from .._rsum import r_sum
from ..formula import materialize, prepare_design
from ..R import nmath as _nmath
from ..R.linalg import dqrls_rank
from ._rqbr import rqbr
from .lm import _lm_fit, _model_frame_na_keep

__all__ = ["bandwidth_rq", "rq", "rq_fit", "rq_fit_br", "rq_wfit"]

# .Machine$double.eps and .Machine$double.xmax
_EPS = 2.0**-52
_BIG = sys.float_info.max

# rq.fit's methods besides "br", none of them ported
_OTHER_METHODS = (
    "fn",
    "fnb",
    "fnc",
    "sfn",
    "conquer",
    "pfn",
    "pfnb",
    "ppro",
    "lasso",
    "scad",
)


def _stop(message: str, call: str) -> ValueError:
    """R's ``stop(message)`` raised in the quantreg function ``call``, its
    condition's call (``r_call``)."""
    e = ValueError(message)
    e.r_call = call
    return e


def bandwidth_rq(p, n, hs: bool = True, alpha: float = 0.05) -> float:
    """quantreg's ``bandwidth.rq``: Hall and Sheather's bandwidth for the
    sparsity at quantile ``p`` of ``n`` observations (``hs``), else
    Bofinger's."""
    x0 = _nmath.qnorm5(p, 0.0, 1.0, True, False)
    f0 = _nmath.dnorm5(x0, 0.0, 1.0, False)
    if hs:
        return (
            _r_pow_scalar(float(n), -1 / 3)
            * _r_pow_scalar(_nmath.qnorm5(1 - alpha / 2, 0.0, 1.0, True, False), 2 / 3)
            * _r_pow_scalar((1.5 * (f0 * f0)) / (2 * (x0 * x0) + 1), 1 / 3)
        )
    den = 2 * (x0 * x0) + 1
    return _r_pow_scalar(float(n), -0.2) * _r_pow_scalar(
        (4.5 * _r_pow_scalar(f0, 4.0)) / (den * den), 0.2
    )


@np.errstate(divide="ignore", invalid="ignore")
def rq_fit_br(
    x,
    y,
    tau: float = 0.5,
    alpha: float = 0.1,
    ci: bool = False,
    iid: bool = True,
    interp: bool = True,
    tcrit: bool = True,
    *,
    names=None,
) -> dict:
    """quantreg's ``rq.fit.br``: the ``tau`` regression quantile of ``y``
    on the columns of ``x`` (``names`` theirs). Its warning when the
    solution may be nonunique or ends early; for ``tau`` outside [0, 1]
    the whole process (``sol``, ``dsol``); with ``ci``, the coefficients'
    confidence bounds by inverting a rank test at level ``alpha``, their
    sparsity iid or by ``bandwidth.rq`` (``iid = False``), the bounds
    interpolated (``interp``) or the test statistics and p-values."""
    tol = _r_pow_scalar(_EPS, 2 / 3)
    eps = tol
    big = _BIG
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    y = np.asarray(y, dtype=float).ravel()
    n, p = x.shape
    nsol = 2
    ndsol = 2
    if dqrls_rank(x, 1e-7)[0] < p:
        raise _stop("Singular design matrix", "rq.fit.br")
    cutoff = 0.0
    lci1 = False
    qn = np.zeros(p)
    if tau < 0 or tau > 1:
        nsol = 3 * n
        ndsol = 3 * n
        tau = -1.0
    else:
        if p == 1:
            ci = False
        if ci:
            lci1 = True
            if tcrit:
                cutoff = _nmath.qt(1 - alpha / 2, n - p, True, False)
            else:
                cutoff = _nmath.qnorm5(1 - alpha / 2, 0.0, 1.0, True, False)
            if not iid:
                h = bandwidth_rq(tau, n, hs=True)
                bhi = rq_fit_br(x, y, tau + h, ci=False).get("coefficients")
                blo = rq_fit_br(x, y, tau - h, ci=False).get("coefficients")
                if bhi is None or blo is None:
                    # tau +- h outside [0, 1] gives the process, which has no
                    # coefficients: R's x %*% (NULL - ...) then stops
                    raise ValueError("non-conformable arguments")
                dyhat = r_matvec(x, bhi - blo)
                if (dyhat <= 0).any():
                    pfis = (100 * int((dyhat <= 0).sum())) / n
                    warnings.warn(
                        f"{r_as_character_double(pfis)} percent fis <=0",
                        UserWarning,
                        stacklevel=2,
                    )
                f = np.maximum(eps, (2 * h) / (dyhat - eps))
                for j in range(p):
                    others = [k for k in range(p) if k != j]
                    qnj = np.asarray(_lm_fit(x[:, others], x[:, j], f)["residuals"])
                    qn[j] = r_sum(qnj * qnj)
            else:
                qn = 1 / np.diag(r_solve(r_crossprod(x)))
    z = rqbr(x, y, tau, tol, nsol, ndsol, qn, cutoff, big, lci1)
    if z["flag"] != 0:
        msg = {
            1: "Solution may be nonunique",
            2: "Premature end - possible conditioning problem in x",
        }.get(z["flag"], "")
        warnings.warn(msg, UserWarning, stacklevel=2)
    if tau < 0 or tau > 1:
        lsol = z["lsol"]
        return {
            "sol": z["sol"][:, :lsol],
            "dsol": z["dsol"][:, :lsol],
            "sol_rownames": ["tau", "Qbar", "Obj.Fun", *(names or [])],
        }
    coef = z["coef"]
    if not ci:
        return {
            "coefficients": coef,
            "x": x,
            "y": y,
            "residuals": y - r_matvec(x, coef),
            "dual": z["dsol"][:, 0],
        }
    tn = z["tnmat"]
    tci = z["ci"].copy()
    if interp:
        tci[2] = tci[2] + (np.abs(tci[3] - tci[2]) * (cutoff - np.abs(tn[2]))) / np.abs(
            tn[3] - tn[2]
        )
        tci[1] = tci[1] - (np.abs(tci[0] - tci[1]) * (cutoff - np.abs(tn[1]))) / np.abs(
            tn[0] - tn[1]
        )
        tci[1][np.isnan(tci[1])] = -big
        tci[2][np.isnan(tci[2])] = big
        return {
            "coefficients": np.column_stack([coef, tci[1], tci[2]]),
            "coef_colnames": ["coefficients", "lower bd", "upper bd"],
            "residuals": y - r_matvec(x, coef),
        }
    c_values = tn.T[:, ::-1]
    if tcrit:
        p_values = np.vectorize(lambda v: _nmath.pt(v, n - p, True, False))(c_values)
    else:
        p_values = np.vectorize(lambda v: _nmath.pnorm5(v, 0.0, 1.0, True, False))(
            c_values
        )
    return {
        "coefficients": np.column_stack([coef, tci.T]),
        "coef_colnames": [
            "coefficients",
            "lower bound",
            "Lower Bound",
            "upper bd",
            "Upper Bound",
        ],
        "residuals": y - r_matvec(x, coef),
        "c_values": c_values,
        "p_values": p_values,
    }


def _fit_method(x, y, tau, method, names, kwargs, where: str) -> dict:
    """``rq.fit``'s and ``rq.wfit``'s ``switch(method, ...)``."""
    if method == "br":
        return rq_fit_br(x, y, tau=tau, names=names, **kwargs)
    if method in _OTHER_METHODS:
        raise NotImplementedError(
            f"rq(method = {method!r}) is not ported; only 'br' is"
        )
    raise _stop(f"unimplemented method: {method}", where)


def _first_tau(tau, where: str) -> float:
    taus = np.atleast_1d(np.asarray(tau, dtype=float))
    if taus.size > 1:
        warnings.warn(
            f"Multiple taus not allowed in {where}: solution restricted to first element",
            UserWarning,
            stacklevel=3,
        )
    return float(taus[0])


def rq_fit(x, y, tau=0.5, method: str = "br", *, names=None, **kwargs) -> dict:
    """quantreg's ``rq.fit``: the fit of ``method`` (only "br" is ported)
    and ``fitted.values = y - residuals``."""
    tau = _first_tau(tau, "rq.fit") if method != "ppro" else tau
    fit = _fit_method(x, y, tau, method, names, kwargs, "rq.fit")
    if "residuals" in fit:
        fit["fitted_values"] = np.asarray(y, dtype=float).ravel() - fit["residuals"]
    return fit


def rq_wfit(
    x, y, tau=0.5, weights=None, method: str = "br", *, names=None, **kwargs
) -> dict:
    """quantreg's ``rq.wfit``: the fit of ``x * weights`` and ``y *
    weights``, then the fitted values ``x %*% coef`` (the process: each
    solution's) and the residuals of the unweighted data."""
    weights = np.asarray(weights, dtype=float).ravel()
    if (weights < 0).any():
        raise _stop("negative weights not allowed", "rq.wfit")
    tau = _first_tau(tau, "rq.wfit")
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    y = np.asarray(y, dtype=float).ravel()
    fit = _fit_method(
        x * weights[:, None], y * weights, tau, method, names, kwargs, "rq.wfit"
    )
    if "sol" in fit:
        fitted = r_matprod(x, fit["sol"][3:, :])
    else:
        coef = np.asarray(fit["coefficients"], dtype=float)
        fitted = r_matprod(x, coef.reshape(coef.shape[0], -1))
    fit["fitted_values"] = fitted
    fit["residuals"] = y[:, None] - fitted
    fit["weights"] = weights
    return fit


def _rho(u, tau) -> float:
    """``sum(Rho(u, tau))``, ``Rho <- function(u, tau) u * (tau - (u < 0))``."""
    u = np.asarray(u, dtype=float).ravel()
    return r_sum(u * (tau - (u < 0)))


class rq:
    """quantreg's ``rq(formula, tau, data, weights, method = "br")``: the
    ``tau`` regression quantile(s) of the formula's response.

    ``tau`` is sorted and made unique, a 0 or 1 nudged in by
    ``.Machine$double.eps^(2/3)``; one ``tau`` in [0, 1] gives ``rq``'s
    ``coefficients`` (a :class:`hea.R.NamedVector`), ``residuals``,
    ``fitted_values``, ``dual`` and ``rho``, the objective; several give
    the ``rqs`` matrices, one column per ``tau`` (``tau_labels``); one
    outside [0, 1] the ``rq.process`` (``sol``, ``dsol``). ``weights``
    (an array) give ``rq.wfit``'s fit. ``kwargs`` go to ``rq.fit.br``."""

    def __init__(
        self,
        formula: str,
        data,
        tau=0.5,
        weights=None,
        method: str = "br",
        na_action: str = "omit",
        contrasts=None,
        **kwargs,
    ):
        from ..formula import normalize_data
        from ..R import NamedVector

        if method == "model.frame":
            raise NotImplementedError("rq(method = 'model.frame') is not ported")
        data = normalize_data(data)
        w = None if weights is None else np.asarray(weights, dtype=float).ravel()
        if w is not None and w.shape[0] != data.height:
            raise ValueError("variable lengths differ (found for '(weights)')")
        keep = _model_frame_na_keep(formula, data, na_action, w)
        if not keep.all():
            import polars as pl

            data = data.filter(pl.Series(keep))
            if w is not None:
                w = w[keep]
        self._basis_state: dict = {}
        d = prepare_design(
            formula,
            data,
            contrasts=contrasts,
            na_action="pass",
            basis_state=self._basis_state,
        )
        self.formula = formula
        self.method = method
        self.contrasts = contrasts
        self._expanded = d.expanded
        self.column_names = list(d.X_names)
        x = np.asarray(d.X_values, dtype=float).reshape(
            data.height, len(self.column_names)
        )
        y = np.asarray(d.y.to_numpy(), dtype=float).ravel()
        self.weights = w

        taus = np.unique(np.atleast_1d(np.asarray(tau, dtype=float)))
        eps = _r_pow_scalar(_EPS, 2 / 3)
        taus[taus == 0] = eps
        taus[taus == 1] = 1 - eps
        weighted = w is not None and w.size > 0
        names = self.column_names

        def fit_one(t):
            if weighted:
                return rq_wfit(x, y, t, w, method, names=names, **kwargs)
            return rq_fit(x, y, t, method, names=names, **kwargs)

        if taus.size > 1:
            if (taus < 0).any() or (taus > 1).any():
                raise _stop("invalid tau:  taus should be >= 0 and <= 1", "rq")
            if method in ("ppro", "qfnb", "pfnb"):
                raise NotImplementedError(f"rq(method = {method!r}) is not ported")
            k = taus.size
            coef = np.zeros((len(names), k))
            resid = np.zeros((x.shape[0], k))
            fitted = np.zeros((x.shape[0], k))
            rho = np.zeros(k)
            for i, t in enumerate(taus):
                z = fit_one(float(t))
                coef[:, i] = np.asarray(z["coefficients"], dtype=float).ravel()
                r = np.asarray(z["residuals"], dtype=float).ravel()
                resid[:, i] = r
                rho[i] = _rho(r, t)
                fitted[:, i] = y - r
            self.tau_labels = [f"tau= {s}" for s in r_format_num(_r_round(taus, 3))]
            self.coefficients = coef
            self.residuals = resid
            self.fitted_values = fitted
            self.rho = rho
            self.dual = z.get("dual")
            self.kind = "rqs"
        else:
            t = float(taus[0])
            process = t < 0 or t > 1
            if process and method != "br":
                raise _stop("when tau not in [0,1] method br must be used", "rq")
            fit = fit_one(t)
            if process:
                self.sol = fit["sol"]
                self.dsol = fit["dsol"]
                self.sol_rownames = fit["sol_rownames"]
                self.rho = {"tau": fit["sol"][0], "rho": fit["sol"][2]}
                self.kind = "rq.process"
            else:
                c = np.asarray(fit["coefficients"], dtype=float)
                if c.ndim == 1:
                    self.coefficients = NamedVector(names, c)
                else:
                    self.coefficients = c
                    self.coef_colnames = fit.get("coef_colnames")
                r = np.asarray(fit["residuals"], dtype=float)
                self.residuals = r[:, 0] if r.ndim == 2 and r.shape[1] == 1 else r
                fv = np.asarray(fit["fitted_values"], dtype=float)
                self.fitted_values = (
                    fv[:, 0] if fv.ndim == 2 and fv.shape[1] == 1 else fv
                )
                self.dual = fit.get("dual")
                self.rho = _rho(r, t)
                self.kind = "rq"
                for key in ("c_values", "p_values"):
                    if key in fit:
                        setattr(self, key, fit[key])
        self.tau = taus if taus.size > 1 else float(taus[0])

    def predict(self, newdata=None):
        """quantreg's ``predict.rq`` (``interval = "none"``): the fitted
        values, or ``drop(X %*% coefficients)`` for the design of
        ``newdata`` on the fit's terms."""
        if self.kind != "rq":
            raise NotImplementedError(f"predict for an {self.kind} fit is not ported")
        coef = np.asarray(self.coefficients, dtype=float)
        if newdata is None:
            return self.fitted_values
        from ..formula import normalize_data

        newdata = normalize_data(newdata)
        x = (
            materialize(self._expanded, newdata, basis_state=self._basis_state)
            .select(self.column_names)
            .to_numpy()
            .astype(float)
        )
        if coef.ndim == 1:
            return r_matvec(x, coef)
        return r_matprod(x, coef)


def _r_round(x, digits: int) -> np.ndarray:
    from ..R.math import round as r_round

    return np.asarray(r_round(np.asarray(x, dtype=float), digits), dtype=float)

"""quantreg's ``rq`` (quantreg 6.1, GPL >= 2): linear quantile regression
by ``method = "br"``, ``rq.fit.br``'s Barrodale-Roberts simplex
(:mod:`hea.models._rqbr`), with its quantile process and its rank-inversion
confidence intervals, or ``method = "fn"``, ``rq.fit.fnb``'s Frisch-Newton
interior point method (:mod:`hea.models._rqfnb`); ``rq.fit``, ``rq.wfit``,
``bandwidth.rq``, ``predict.rq``, ``print.rq`` and ``summary.rq``."""

from __future__ import annotations

import sys
import warnings

import numpy as np

from .._rformat import r_as_character_double, r_format_num
from .._rlinalg import r_crossprod, r_matprod, r_matvec, r_solve
from .._rpow import _r_pow_scalar
from .._rsum import r_sum
from ..formula import materialize, prepare_design, with_contrasts
from ..R import nmath as _nmath
from ..R.linalg import dqrls_rank
from ._rqbr import rqbr
from .lm import _lm_fit, _model_frame_na_keep

__all__ = [
    "SummaryRq",
    "SummaryRqs",
    "bandwidth_rq",
    "rq",
    "rq_fit",
    "rq_fit_br",
    "rq_fit_fnb",
    "rq_wfit",
]

# .Machine$double.eps and .Machine$double.xmax
_EPS = 2.0**-52
_BIG = sys.float_info.max

# rq.fit's methods besides "br", "fn" and "fnb", none of them ported
_OTHER_METHODS = (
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


def rq_fit_fnb(
    x,
    y,
    tau: float = 0.5,
    rhs=None,
    beta: float = 0.99995,
    eps: float = 1e-06,
    *,
    names=None,
) -> dict:
    """quantreg's ``rq.fit.fnb`` (``method = "fn"`` or ``"fnb"``): the
    ``tau`` regression quantile by the Frisch-Newton interior point method
    (:mod:`hea.models._rqfnb`), with the dual's right-hand side ``rhs``
    (by default ``(1 - tau) * colSums(x)``), the step damping ``beta``
    and the duality-gap tolerance ``eps``. Warns, as quantreg does, when a
    Cholesky factorization fails; ``nit`` counts the iterations, the
    corrector steps and the observations."""
    from ._rqfnb import rqfnb

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    y = np.asarray(y, dtype=float).ravel()
    n, p = len(y), x.shape[1]
    if n != x.shape[0]:
        raise _stop("x and y don't match n", "rq.fit.fnb")
    if tau < eps or tau > 1 - eps:
        raise _stop(
            "No parametric Frisch-Newton method.  Set tau in (0,1)", "rq.fit.fnb"
        )
    if rhs is None:
        rhs = (1 - tau) * np.array([r_sum(x[:, j]) for j in range(p)])
    wp, nit, info = rqfnb(x, -y, rhs, 1 - tau, beta, eps)
    if info != 0:
        warnings.warn(
            f"Error info =  {info} in stepy: possibly singular design",
            UserWarning,
            stacklevel=3,
        )
    coef = -np.asarray(wp, dtype=float)[:p]
    return {
        "coefficients": coef,
        "tau": tau,
        "residuals": y - r_matvec(x, coef),
        "nit": nit,
    }


def _fit_method(x, y, tau, method, names, kwargs, where: str) -> dict:
    """``rq.fit``'s and ``rq.wfit``'s ``switch(method, ...)``."""
    if method == "br":
        return rq_fit_br(x, y, tau=tau, names=names, **kwargs)
    if method in ("fn", "fnb"):
        return rq_fit_fnb(x, y, tau=tau, names=names, **kwargs)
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
    """quantreg's ``rq.fit``: the fit of ``method`` ("br", "fn" or "fnb")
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
    ``tau`` regression quantile(s) of the formula's response, by the
    simplex (``"br"``) or the interior point method (``"fn"``, ``"fnb"``).

    ``tau`` is sorted and made unique, a 0 or 1 nudged in by
    ``.Machine$double.eps^(2/3)``; one ``tau`` in [0, 1] gives ``rq``'s
    ``coefficients`` (a :class:`hea.R.NamedVector`), ``residuals``,
    ``fitted_values``, ``dual`` and ``rho``, the objective; several give
    the ``rqs`` matrices, one column per ``tau`` (``tau_labels``); one
    outside [0, 1] the ``rq.process`` (``sol``, ``dsol``). ``weights``
    (an array) give ``rq.wfit``'s fit. ``kwargs`` go to the method's
    fitter (``rq.fit.br`` or ``rq.fit.fnb``)."""

    def __init__(
        self,
        formula: str,
        data,
        tau=None,
        weights=None,
        method: str | None = None,
        na_action: str = "omit",
        contrasts=None,
        **kwargs,
    ):
        from .._rcall import call_arg_names
        from ..formula import normalize_data
        from ..R import NamedVector

        self._call_given = {"tau": tau, "method": method, "kwargs": dict(kwargs)}
        self._call_args = call_arg_names(
            data=data, weights=None if isinstance(weights, str) else weights
        )
        tau = 0.5 if tau is None else tau
        method = "br" if method is None else method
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
        self._x, self._y = x, y
        self.na_action = na_action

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

    def _call_lines(self) -> list[str]:
        """``dput(x$call)``: ``rq(formula = ...)`` with the arguments the
        call gave, in rq's formals order (``tau``, ``data``, ``weights``,
        ``na.action``, ``method``, ``contrasts``, then ``...``)."""
        from .._rcall import call_lines
        from ..formula import Literal, Name, parse

        given = self._call_given
        ca = self._call_args
        args = [("formula", parse(self.formula))]
        if given["tau"] is not None:
            args.append(("tau", _value_node(given["tau"])))
        if "data" in ca:
            args.append(("data", Name(ca["data"][0])))
        if "weights" in ca:
            args.append(("weights", Name(ca["weights"][0])))
        if self.na_action != "omit":
            args.append(("na.action", Name("na." + self.na_action)))
        if given["method"] is not None:
            args.append(("method", Literal(given["method"], "str")))
        for k, v in given["kwargs"].items():
            args.append((k, _value_node(v)))
        return call_lines("rq", args)

    def _print_text(self) -> str:
        """``print.rq`` (``print.rqs`` for several taus): the call, the
        coefficients printed as R prints them, and the degrees of
        freedom, ``n`` total and ``n - p`` residual."""
        from .._rformat import r_print_matrix, r_print_named_vector

        out = "Call:\n" + "\n".join(self._call_lines()) + "\n"
        coef = np.asarray(self.coefficients, dtype=float)
        out += "\nCoefficients:\n"
        if self.kind == "rqs":
            out += r_print_matrix(coef, self.column_names, self.tau_labels)
            nobs = self.residuals.shape[0]
            p = coef.shape[0]
        else:
            if coef.ndim == 1:
                out += r_print_named_vector(coef, self.column_names)
            else:
                out += r_print_matrix(coef, self.column_names, self.coef_colnames)
            nobs = len(np.asarray(self.residuals).reshape(len(self._y), -1))
            p = coef.shape[0]
        return out + f"\nDegrees of freedom: {nobs} total; {nobs - p} residual\n"

    def __repr__(self) -> str:
        if self.kind == "rq.process":
            return object.__repr__(self)
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()

    def summary(self, se=None, covariance=False, hs=True, U=None, gamma=0.7, **kwargs):
        """quantreg's ``summary.rq`` (``summary.rqs`` for several taus, a
        list of one summary per tau): the coefficient table by ``se``
        (by default ``"rank"`` below 1001 observations without
        ``covariance``, else ``"nid"``): ``"rank"`` the rank-inversion
        confidence intervals of ``rq.fit.br`` (``kwargs`` go to it),
        ``"iid"`` the iid sparsity, ``"nid"`` the Huber sandwich with a
        local sparsity, ``"ker"`` Powell's kernel sandwich; with
        ``covariance`` the covariance matrix and its parts."""
        if self.kind == "rqs":
            return SummaryRqs(
                [
                    SummaryRq(self, se, covariance, hs, U, gamma, kwargs, column=i)
                    for i in range(len(self.tau))
                ]
            )
        if self.kind != "rq":
            raise NotImplementedError(f"summary of an {self.kind} fit is not ported")
        return SummaryRq(self, se, covariance, hs, U, gamma, kwargs)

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
        with with_contrasts(self.contrasts):
            X = materialize(self._expanded, newdata, basis_state=self._basis_state)
        x = X.select(self.column_names).to_numpy().astype(float)
        if coef.ndim == 1:
            return r_matvec(x, coef)
        return r_matprod(x, coef)


def _value_node(v):
    """A Python value as the expression ``match.call`` keeps for it: a
    number, string or logical literal, or ``c(...)`` of several."""
    from ..formula import Call, Literal

    def one(x):
        if isinstance(x, (bool, np.bool_)):
            return Literal(bool(x), "bool")
        if isinstance(x, str):
            return Literal(x, "str")
        return Literal(float(x), "num")

    if isinstance(v, (list, tuple, np.ndarray)):
        vals = list(np.asarray(v).ravel()) if isinstance(v, np.ndarray) else list(v)
        if len(vals) == 1:
            return one(vals[0])
        return Call("c", [one(x) for x in vals])
    return one(v)


class SummaryRq:
    """quantreg's ``summary.rq`` of one tau (see :meth:`rq.summary`):
    ``coefficients`` (a matrix with ``coef_rownames`` and
    ``coef_colnames``), ``residuals``, ``rdf``, ``tau``, and with
    ``covariance`` ``cov`` and, by ``se``, ``scale``, ``Hinv`` and
    ``J``."""

    def __init__(self, fit, se, covariance, hs, U, gamma, kwargs, column=None):
        if fit.method == "lasso":
            raise _stop(
                "no inference for lasso'd rq fitting: try rqss (if brave, or credulous)",
                "summary.rq",
            )
        self._fit = fit
        x, y = fit._x, fit._y
        vnames = list(fit.column_names)
        wt = fit.weights
        tau = float(fit.tau[column]) if column is not None else float(fit.tau)
        eps = _r_pow_scalar(_EPS, 1 / 2)
        coef = np.asarray(fit.coefficients, dtype=float)
        if column is not None:
            coef = coef[:, column]
        elif coef.ndim == 2:
            coef = coef[:, 0]
        resid = np.asarray(fit.residuals, dtype=float)
        if column is not None:
            resid = resid[:, column]
        resid = resid.ravel()
        n = len(y)
        p = len(coef)
        rdf = n - p
        if wt is not None:
            resid = resid * wt
            x = x * wt[:, None]
            y = y * wt
        if se is None:
            se = "rank" if (n < 1001 and not covariance) else "nid"
        cov = scale = fxxinv = None
        if se == "rank":
            f = rq_fit_br(x, y, tau=tau, ci=True, names=vnames, **kwargs)
        elif se == "iid":
            xxinv = _qr_r_inverse(x, p)
            xxinv = r_matprod(xxinv, np.ascontiguousarray(xxinv.T))
            pz = int(np.sum(np.abs(resid) < eps))
            h = max(p + 1, int(np.ceil(n * bandwidth_rq(tau, n, hs=hs))))
            ir = np.arange(pz + 1, h + pz + 2)
            ranked = resid[np.argsort(np.abs(resid), kind="stable")]
            picked = ranked[ir[ir <= n] - 1]
            if len(picked) < len(ir):
                raise _stop(
                    "variable lengths differ (found for 'xt')", "model.frame.default"
                )
            ord_resid = np.sort(picked)
            xt = ir / (n - p)
            sparsity = float(
                rq_fit_br(np.column_stack([np.ones(len(xt)), xt]), ord_resid, 0.5)[
                    "coefficients"
                ][1]
            )
            cov = (((sparsity * sparsity) * xxinv) * tau) * (1 - tau)
            scale = 1 / sparsity
            serr = np.sqrt(np.diag(cov))
        elif se == "nid":
            h = bandwidth_rq(tau, n, hs=hs)
            while (tau - h < 0) or (tau + h > 1):
                h = h / 2
            method = fit.method
            bhi = np.asarray(rq_fit(x, y, tau=tau + h, method=method)["coefficients"])
            blo = np.asarray(rq_fit(x, y, tau=tau - h, method=method)["coefficients"])
            dyhat = r_matvec(x, bhi - blo)
            if (dyhat <= 0).any():
                warnings.warn(
                    f"{int(np.sum(dyhat <= 0))} non-positive fis",
                    UserWarning,
                    stacklevel=3,
                )
            f = np.maximum(0.0, (2 * h) / (dyhat - eps))
            fxxinv = _qr_r_inverse(np.sqrt(f)[:, None] * x, p)
            fxxinv = r_matprod(fxxinv, np.ascontiguousarray(fxxinv.T))
            xx = r_matprod(np.ascontiguousarray(x.T), x)
            cov = (tau * (1 - tau)) * r_matprod(r_matprod(fxxinv, xx), fxxinv)
            scale = r_mean(f)
            serr = np.sqrt(np.diag(cov))
        elif se == "ker":
            from .._rquantile import r_quantile
            from ..R import nmath

            h = bandwidth_rq(tau, n, hs=hs)
            while (tau - h < 0) or (tau + h > 1):
                h = h / 2
            uhat = y - r_matvec(x, coef)
            spread = min(
                float(np.sqrt(r_var(uhat))),
                float(r_quantile(uhat, 0.75)[0] - r_quantile(uhat, 0.25)[0]) / 1.34,
            )
            h = (
                nmath.qnorm5(tau + h, 0.0, 1.0, True, False)
                - nmath.qnorm5(tau - h, 0.0, 1.0, True, False)
            ) * spread
            f = np.array([nmath.dnorm5(u / h, 0.0, 1.0, False) for u in uhat]) / h
            fxxinv = _qr_r_inverse(np.sqrt(f)[:, None] * x, p)
            fxxinv = r_matprod(fxxinv, np.ascontiguousarray(fxxinv.T))
            cov = (tau * (1 - tau)) * r_matprod(
                r_matprod(fxxinv, r_crossprod(x)), fxxinv
            )
            scale = r_mean(f)
            serr = np.sqrt(np.diag(cov))
        elif se in ("boot", "BLB", "extreme", "conquer"):
            raise NotImplementedError(f"summary.rq(se = {se!r}) is not ported")
        else:
            serr = None
        if se == "rank":
            c = np.asarray(f["coefficients"], dtype=float)
            self.coefficients = c
            self.coef_colnames = f.get("coef_colnames")
        else:
            if serr is None:
                # R's `coef[, 2] <- serr` with no `serr`
                raise _stop("object 'serr' not found", "summary.rq")
            table = np.column_stack([coef, coef, coef, coef])
            table[:, 1] = serr
            table[:, 2] = table[:, 0] / table[:, 1]
            if rdf > 0:
                table[:, 3] = 2 * (
                    1
                    - np.array(
                        [_nmath.pt(abs(t), rdf, True, False) for t in table[:, 2]]
                    )
                )
            else:
                table[:, 3] = np.nan
            self.coefficients = table
            self.coef_colnames = ["Value", "Std. Error", "t value", "Pr(>|t|)"]
        self.coef_rownames = vnames
        if covariance:
            if se != "rank":
                self.cov = cov
            if se == "iid":
                self.scale = scale
            if se in ("nid", "ker"):
                self.Hinv = fxxinv
                self.J = r_crossprod(x)
                self.scale = scale
        self.residuals = resid
        self.rdf = rdf
        self.tau = tau
        self.se = se

    def _print_text(self, digits: int = 5) -> str:
        """``print.summary.rq``: the call, ``tau`` and the coefficient
        table, each ``format(round(., digits))`` printed unquoted."""
        from .._rformat import (
            r_format_num,
            r_print_named_vector,
            r_print_string_matrix,
        )

        out = "\nCall: " + "\n".join(self._fit._call_lines()) + "\n"
        out += f"\ntau: [1] {r_format_num(_r_round([self.tau], digits))[0]}\n"
        out += "\nCoefficients:\n"
        c = self.coefficients
        cells = r_format_num(_r_round(c, digits).ravel(order="C"))
        if c.ndim == 1:
            return out + r_print_named_vector(cells, self.coef_rownames)
        k = c.shape[1]
        rows = [cells[i * k : (i + 1) * k] for i in range(c.shape[0])]
        return out + r_print_string_matrix(rows, self.coef_rownames, self.coef_colnames)

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()


class SummaryRqs(list):
    """quantreg's ``summary.rqs``: one :class:`SummaryRq` per tau,
    printed one after another (``print.summary.rqs``)."""

    def _print_text(self) -> str:
        return "".join(s._print_text() for s in self)

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()


def _qr_r_inverse(x: np.ndarray, p: int) -> np.ndarray:
    """``backsolve(qr(x)$qr[1:p, 1:p, drop = FALSE], diag(p))``: the
    inverse of LINPACK's R factor (``dqrdc2`` at R's default tolerance,
    its pivoting kept as R keeps it)."""
    from .._rlinalg import r_backsolve
    from ..R.linalg import dqrdc2

    qr = dqrdc2(np.asarray(x, dtype=float), 1e-7)[0]
    return r_backsolve(np.asarray(qr)[:p, :p], np.eye(p))


def r_mean(x) -> float:
    """base's ``mean`` of a double vector."""
    from ..R.stats_summary import mean

    return float(mean(np.asarray(x, dtype=float), na_rm=False))


def r_var(x) -> float:
    """stats' ``var`` of one double vector."""
    from ..R.stats_summary import var

    return float(var(np.asarray(x, dtype=float), na_rm=False))


def _r_round(x, digits: int) -> np.ndarray:
    from ..R.math import round as r_round

    return np.asarray(r_round(np.asarray(x, dtype=float), digits), dtype=float)

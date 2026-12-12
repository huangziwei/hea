"""Local polynomial regression, R's ``loess`` (stats: loess.R).

:class:`loess` fits ``y`` on one to four numeric predictors by
``simpleLoess``, through the dloess kernel :mod:`hea.models._loess`;
``predict`` is ``predict.loess`` and ``predLoess``, and ``print`` and
``summary`` print as ``print.loess`` and ``print.summary.loess``.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl

from .._rcall import call_arg_names
from .._rformat import r_format_num, r_print_named_vector
from .._rquantile import r_quantile
from .._rsum import r_rowsums, r_sum, r_var
from ..formula import BinOp as _BinOp
from ..formula import (
    Call,
    Dot,
    Literal,
    Name,
    Paren,
    UnaryOp,
    _deparse,
    _eval_atom,
    deparse_lines,
    parse,
)
from ..R._shared import match_arg
from ..R.formula_helpers import NAAction, napredict, naresid
from ..R.nmath import fprec, fround
from . import _loess as _k
from .lm import _NA_ACTIONS, _resolve_subset, _subset_keep

__all__ = ["loess", "loess_control", "loess_smooth"]


def loess_control(
    surface: str = "interpolate",
    statistics: str = "approximate",
    trace_hat: str = "exact",
    cell: float = 0.2,
    iterations: int = 4,
    iter_trace=False,
) -> dict:
    """R's ``loess.control``: how the fit is computed. ``surface`` is
    "interpolate" (a k-d tree and blending, the default) or "direct";
    ``statistics`` "approximate", "exact" or "none"; ``trace_hat`` how the
    trace of the hat matrix is computed, "exact" or "approximate"; ``cell``
    the cell size of the tree as a fraction of ``span``; ``iterations`` the
    robustness iterations of a ``family = "symmetric"`` fit; ``iter_trace``
    whether (and at level 2, how much) to report each iteration."""
    if (
        not isinstance(iterations, (int, float, np.integer, np.floating))
        or isinstance(iterations, bool)
        or math.isnan(iterations)
        or int(iterations) <= 0
    ):
        raise ValueError("as.integer(iterations) > 0L is not TRUE")
    if iter_trace is None or int(iter_trace) < 0:
        raise ValueError("as.integer(iterTrace) >= 0L is not TRUE")
    return {
        "surface": match_arg(surface, ("interpolate", "direct")),
        "statistics": match_arg(statistics, ("approximate", "exact", "none")),
        "trace.hat": match_arg(trace_hat, ("exact", "approximate")),
        "cell": cell,
        "iterations": iterations,
        "iterTrace": iter_trace,
    }


def _variables(node, out: list) -> None:
    """``ExtractVars`` (model.c) on one side of a formula: each operand of
    the formula operators is a variable, in order of first appearance."""
    if node is None or isinstance(node, Dot):
        return
    if isinstance(node, Literal) and node.kind == "num" and node.value in (0, 1):
        return
    if isinstance(node, Paren):
        _variables(node.expr, out)
    elif isinstance(node, UnaryOp) and node.op in ("+", "-"):
        _variables(node.operand, out)
    elif isinstance(node, _BinOp) and node.op in ("+", "-", "*", "/", ":", "%in%"):
        _variables(node.left, out)
        _variables(node.right, out)
    elif isinstance(node, _BinOp) and node.op == "^":
        _variables(node.left, out)
    elif isinstance(node, Literal):
        raise ValueError("invalid model formula in ExtractVars")
    elif all(_deparse(node) != _deparse(v) for v in out):
        out.append(node)


def _numeric_variable(node, data: pl.DataFrame) -> np.ndarray:
    """A model-frame variable as numeric columns (n x k); a factor stops
    loess."""
    if isinstance(node, Name) and node.ident in data.columns:
        s = data[node.ident]
        if s.dtype == pl.Boolean or s.dtype.is_numeric():
            return s.cast(pl.Float64).to_numpy().reshape(-1, 1).astype(float)
        raise ValueError("predictors must all be numeric")
    blk = _eval_atom(node, data)
    values = getattr(blk, "values", None)
    if values is None:
        raise ValueError("predictors must all be numeric")
    return np.asarray(values, dtype=float).reshape(data.height, -1)


def _select(nmx: list[str], sel) -> np.ndarray:
    """``match(nmx, nmx[sel], 0L) > 0L``: which predictors ``sel`` names,
    by a logical vector (recycled) or by names."""
    D = len(nmx)
    if isinstance(sel, (bool, np.bool_)):
        sel = [bool(sel)]
    sel = list(sel) if not isinstance(sel, str) else [sel]
    if not sel:
        return np.zeros(D, dtype=bool)
    if all(isinstance(v, (bool, np.bool_)) for v in sel):
        picked = {nmx[i] for i in range(D) if sel[i % len(sel)]}
    elif all(isinstance(v, str) for v in sel):
        picked = set(sel)
    else:
        raise TypeError("parametric and drop_square must be logical or names")
    return np.array([n in picked for n in nmx], dtype=bool)


def _r_seq_rows(lo: int, hi: int) -> list[int]:
    """``seq(lo, hi)`` as 1-based row indices: down by one when ``lo >
    hi``; a 0 selects nothing."""
    step = 1 if lo <= hi else -1
    return [i for i in range(lo, hi + step, step) if i != 0]


def _simple_loess(
    y,
    x,
    weights,
    span=0.75,
    degree=2,
    parametric=False,
    drop_square=False,
    normalize=True,
    statistics="approximate",
    surface="interpolate",
    cell=0.2,
    iterations=1,
    iter_trace=False,
    trace_hat="exact",
) -> dict:
    """R's ``simpleLoess``: the fit as a dict of R's ``loess`` components."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    D = x.shape[1]
    if D > 4:
        raise ValueError("only 1-4 predictors are allowed")
    N = x.shape[0]
    if not N or not D:
        raise ValueError("invalid 'x'")
    y = np.asarray(y, dtype=float).ravel()
    if y.size != N:
        raise ValueError("invalid 'y'")
    weights = np.asarray(weights, dtype=float).ravel()
    robust = np.ones(N)
    if normalize and D > 1:
        trim = math.ceil(0.1 * N)
        rows = _r_seq_rows(trim + 1, N - trim)
        divisor = np.empty(D)
        for j in range(D):
            col = np.sort(x[:, j])
            sub = np.array([col[r - 1] if r <= N else np.nan for r in rows])
            divisor[j] = math.sqrt(r_var(sub))
        x = x / divisor
    else:
        divisor = 1.0
    parametric = np.asarray(parametric, dtype=bool).reshape(-1)
    drop_square = np.asarray(drop_square, dtype=bool).reshape(-1)
    if parametric.size < D:
        parametric = np.resize(parametric, D)
    if drop_square.size < D:
        drop_square = np.resize(drop_square, D)
    sum_drop_sqr = int(drop_square.sum())
    sum_parametric = int(parametric.sum())
    nonparametric = int((~parametric).sum())
    order_parametric = np.argsort(parametric, kind="stable")
    x = x[:, order_parametric]
    order_drop_sqr = (2 - drop_square.astype(int))[order_parametric]
    if degree == 1 and sum_drop_sqr:
        raise ValueError(
            "specified the square of a factor predictor to be dropped when degree = 1"
        )
    if D == 1 and sum_drop_sqr:
        raise ValueError(
            "specified the square of a predictor to be dropped with only one numeric predictor"
        )
    if sum_parametric == D:
        raise ValueError("specified parametric for all predictors")
    for name, val in (("span", span), ("cell", cell), ("degree", degree)):
        if np.ndim(val) != 0:
            raise ValueError(f"invalid argument '{name}'")
    if surface == "interpolate" and statistics == "approximate":
        statistics = "1.approx" if trace_hat == "exact" else "2.approx"
    surf_stat = f"{surface}/{statistics}"
    do_rob = iterations > 1
    if not do_rob and iter_trace:
        warnings.warn(
            f"iterTrace = {int(iter_trace)} is not obeyed since iterations = {int(iterations)}",
            stacklevel=3,
        )
        iter_trace = False
    xf = np.ascontiguousarray(x.ravel(order="F"))
    ones = np.ones(N)
    wrss = math.nan
    z = None
    fitted = fitted_residuals = None
    trace_hat_out = one_delta = two_delta = 0.0
    for j in range(1, int(iterations) + 1):
        no_st = statistics == "none"
        z = _k.loess_raw(
            y,
            xf,
            ones if no_st else weights,
            weights * robust if no_st else ones,
            D,
            N,
            float(span),
            int(degree),
            nonparametric,
            order_drop_sqr,
            sum_drop_sqr,
            float(span * cell),
            surf_stat,
            surf_stat == "interpolate/exact",
        )
        fitted = z["fitted"]
        fitted_residuals = y - fitted
        if j < iterations:
            old_rob = robust
            robust = _k.lowesw(fitted_residuals, N)
        if j == 1:
            trace_hat_out = z["trL"]
            one_delta = z["one_delta"]
            two_delta = z["two_delta"]
            if do_rob:
                statistics = "none"
                surf_stat = f"{surface}/{statistics}"
        if iter_trace:
            o_ss = wrss
            wrss = r_sum(weights * (fitted_residuals * fitted_residuals))
            del_ss = abs(o_ss - wrss) / (1.0 if wrss == 0 else wrss)
            d_rob_w = (
                r_sum(np.abs(old_rob - robust)) / r_sum(robust)
                if j < iterations
                else math.nan
            )
            print(
                f"iter.{j:2d}: wRSS={_c_g(wrss, '%#14.9g', 14)}, rel. changes: "
                f"(SS={_c_g(del_ss, '%#9.4g', 9)}, rob.wgts={_c_g(d_rob_w, '%#9.4g', 9)})"
            )
            if int(iter_trace) >= 2 and j < iterations:
                probs = [i / 8 for i in range(9)]
                print("robustness weights:")
                print(
                    r_print_named_vector(
                        r_quantile(robust, probs),
                        [
                            "0%",
                            "12.5%",
                            "25%",
                            "37.5%",
                            "50%",
                            "62.5%",
                            "75%",
                            "87.5%",
                            "100%",
                        ],
                        digits=3,
                    ),
                    end="",
                )
    fit_kd = None
    if surface == "interpolate":
        parameter, a, xi, vert, vval = z["kd"]
        fit_kd = {
            "parameter": dict(
                zip(("d", "n", "vc", "nc", "nv", "liv", "lv"), parameter)
            ),
            "a": a,
            "xi": xi,
            "vert": vert,
            "vval": vval,
        }
    if do_rob:
        pseudovalues = _k.lowesp(N, y, fitted, weights, robust)
        zz = _k.loess_raw(
            pseudovalues,
            xf,
            weights,
            weights,
            D,
            N,
            float(span),
            int(degree),
            nonparametric,
            order_drop_sqr,
            sum_drop_sqr,
            float(span * cell),
            surf_stat,
            False,
        )["fitted"]
        pseudo_resid = pseudovalues - zz
        sum_squares = r_sum(weights * (pseudo_resid * pseudo_resid))
    else:
        sum_squares = r_sum(weights * (fitted_residuals * fitted_residuals))
    enp = (one_delta + 2 * trace_hat_out) - N
    with np.errstate(divide="ignore", invalid="ignore"):
        s = float(np.sqrt(np.float64(sum_squares) / np.float64(one_delta)))
    return {
        "n": N,
        "fitted": fitted,
        "residuals": fitted_residuals,
        "enp": enp,
        "s": s,
        "one.delta": one_delta,
        "two.delta": two_delta,
        "trace.hat": trace_hat_out,
        "divisor": divisor,
        "robust": robust,
        "pars": {
            "span": span,
            "degree": degree,
            "normalize": normalize,
            "parametric": parametric,
            "drop.square": drop_square,
            "surface": surface,
            "cell": cell,
            "family": "gaussian" if iterations <= 1 else "symmetric",
            "trace.hat": trace_hat,
            "iterations": iterations,
        },
        "kd": fit_kd,
    }


def _c_g(v: float, spec: str, width: int) -> str:
    """R's ``sprintf`` of a double under the C conversion ``spec``: NA
    (here every NaN, which the iteration trace only meets as NA) as
    ``"NA"`` right-justified to the field ``width``."""
    return "NA".rjust(width) if math.isnan(v) else spec % v


def _scaled_rowsums(L: np.ndarray, M: int, N: int, weights: np.ndarray) -> np.ndarray:
    """``rowSums(matrix(L^2, M, N) / rep(weights, rep_len(M, N)))``."""
    L2 = L.reshape((M, N), order="F")
    return r_rowsums((L2 * L2) / weights[np.newaxis, :])


def _pred_loess(
    y,
    x,
    newx,
    s,
    weights,
    robust,
    span,
    degree,
    normalize,
    parametric,
    drop_square,
    surface,
    cell,
    family,
    kd,
    divisor,
    se=False,
):
    """R's ``predLoess``: the fit at the rows of ``newx`` (NA outside the
    data's range for an interpolated surface), with ``se.fit`` and
    ``residual.scale`` when ``se``."""
    x = np.asarray(x, dtype=float)
    newx = np.asarray(newx, dtype=float)
    if newx.ndim == 1:
        newx = newx.reshape(-1, x.shape[1])
    D = x.shape[1]
    N = x.shape[0]
    M = newx.shape[0]
    if np.any(np.asarray(divisor) != 1):
        newx = newx / divisor
        x = x / divisor
    sum_drop_sqr = int(np.sum(drop_square))
    nonparametric = int(np.sum(~np.asarray(parametric, dtype=bool)))
    order_parametric = np.argsort(np.asarray(parametric, dtype=bool), kind="stable")
    x = x[:, order_parametric]
    x_evaluate = newx[:, order_parametric]
    order_drop_sqr = (2 - np.asarray(drop_square, dtype=int))[order_parametric]
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    robust = np.asarray(robust, dtype=float)
    if weights.size < N:
        weights = np.ones(N)
    if robust.size < N:
        robust = np.ones(N)
    xf = np.ascontiguousarray(x.ravel(order="F"))
    if surface == "direct":
        nas = np.isnan(newx).sum(axis=1) > 0
        fit = np.full(nas.size, np.nan)
        x_evaluate = x_evaluate[~nas]
        M = x_evaluate.shape[0]
        xe = np.ascontiguousarray(x_evaluate.ravel(order="F"))
        if se:
            se_fit = fit.copy()
            zfit, L = _k.loess_dfitse(
                y,
                xf,
                xe,
                weights * robust,
                robust,
                family == "gaussian",
                float(span),
                int(degree),
                nonparametric,
                order_drop_sqr,
                sum_drop_sqr,
                D,
                N,
                M,
            )
            fit[~nas] = zfit
            ses = _scaled_rowsums(L, M, N, weights)
            se_fit[~nas] = s * np.sqrt(ses)
        else:
            fit[~nas] = _k.loess_dfit(
                y,
                xf,
                xe,
                weights * robust,
                float(span),
                int(degree),
                nonparametric,
                order_drop_sqr,
                sum_drop_sqr,
                D,
                N,
                M,
            )
    else:
        lo = x.min(axis=0)
        hi = x.max(axis=0)
        inside = ((x_evaluate <= hi) & (x_evaluate >= lo)).sum(axis=1) == D
        M1 = int(inside.sum())
        fit = np.full(M, np.nan)
        xe = np.ascontiguousarray(x_evaluate[inside].ravel(order="F"))
        if M1:
            par = kd["parameter"]
            fit[inside] = _k.loess_ifit(
                [int(par[k]) for k in ("d", "n", "vc", "nc", "nv", "liv", "lv")],
                kd["a"],
                kd["xi"],
                kd["vert"],
                kd["vval"],
                M1,
                xe,
            )
        if se:
            se_fit = np.full(M, np.nan)
            if M1:
                L = _k.loess_ise(
                    y,
                    xf,
                    xe,
                    weights,
                    float(span),
                    int(degree),
                    nonparametric,
                    order_drop_sqr,
                    sum_drop_sqr,
                    float(span * cell),
                    D,
                    N,
                    M1,
                )
                tmp = _scaled_rowsums(L, M1, N, weights)
                se_fit[inside] = s * np.sqrt(tmp)
    if se:
        return {"fit": fit, "se.fit": se_fit, "residual.scale": s}
    return fit


class loess:
    """Local polynomial regression, R's ``loess``.

    Parameters
    ----------
    formula : str
        ``"y ~ x"`` or ``"y ~ x1 * x2"``: the response and one to four
        numeric predictors (the formula's variables; ``*`` and ``+`` both
        just name them).
    data : polars.DataFrame
    weights : array-like or str, optional
        Prior weights, or the name of a column of ``data`` holding them.
    subset, na_action
        As for :class:`hea.models.lm`; the default ``"omit"`` drops rows
        with a missing response, predictor or weight.
    model : bool
        Keep the model frame as ``model``.
    span : float
        The fraction of the data in each local neighbourhood (0.75 unless
        ``enp_target`` sets it).
    enp_target : float, optional
        The equivalent number of parameters to aim for, used to choose
        ``span`` when ``span`` is not given.
    degree : {0, 1, 2}
        The degree of the local polynomials.
    parametric, drop_square : bool, sequence of bool, or predictor names
        Predictors fitted globally, and predictors whose square is left
        out of the local quadratic.
    normalize : bool
        Scale two or more predictors by their 10% trimmed standard
        deviation.
    family : {"gaussian", "symmetric"}
        Least squares, or a redescending M estimator by iterated bisquare
        reweighting.
    method : {"loess", "model.frame"}
        ``"model.frame"`` returns the model frame without fitting.
    control : dict, optional
        :func:`loess_control`'s settings; keyword arguments it takes may be
        given here instead.

    Attributes are R's components: ``n``, ``fitted``, ``residuals``,
    ``enp``, ``s``, ``one_delta``, ``two_delta``, ``trace_hat``,
    ``divisor``, ``robust``, ``pars``, ``kd``, ``x``, ``y``, ``weights``,
    ``xnames``.
    """

    def __new__(
        cls,
        formula: str | None = None,
        data: pl.DataFrame | None = None,
        weights=None,
        subset=None,
        na_action: str = "omit",
        model: bool = False,
        span: float | None = None,
        enp_target: float | None = None,
        degree: int = 2,
        parametric=False,
        drop_square=False,
        normalize: bool = True,
        family: str = "gaussian",
        method: str = "loess",
        control: dict | None = None,
        **kwargs,
    ):
        if match_arg(method, ("loess", "model.frame")) == "model.frame":
            mf, *_ = _model_frame(formula, data, weights, subset, na_action)
            return mf
        return super().__new__(cls)

    def __init__(
        self,
        formula: str,
        data: pl.DataFrame,
        weights=None,
        subset=None,
        na_action: str = "omit",
        model: bool = False,
        span: float | None = None,
        enp_target: float | None = None,
        degree: int = 2,
        parametric=False,
        drop_square=False,
        normalize: bool = True,
        family: str = "gaussian",
        method: str = "loess",
        control: dict | None = None,
        **kwargs,
    ):
        family = match_arg(family, ("gaussian", "symmetric"))
        match_arg(method, ("loess", "model.frame"))
        if control is None:
            control = loess_control(**kwargs)
        self._call = {
            "formula": formula,
            "span": span,
            "enp_target": enp_target,
            "degree": degree,
            "parametric": parametric,
            "drop_square": drop_square,
            "normalize": normalize,
            "family": family,
            "model": model,
            "na_action": na_action,
            "kwargs": kwargs,
        }
        self._call_args = call_arg_names(
            data=data,
            weights=None if isinstance(weights, str) else weights,
            subset=subset,
            control=control if kwargs == {} else None,
        )
        self._weights_arg = weights
        self._subset_arg = subset
        mf, y, w, x, nmx, terms_vars, na = _model_frame(
            formula, data, weights, subset, na_action
        )
        D = x.shape[1]
        drop_square = _select(nmx, drop_square)
        parametric = _select(nmx, parametric)
        if degree not in (0, 1, 2):
            raise ValueError("'degree' must be 0, 1 or 2")
        iterations = 1 if family == "gaussian" else control["iterations"]
        if enp_target is not None:
            if span is not None:
                warnings.warn(
                    "both 'span' and 'enp.target' specified: 'span' will be used",
                    stacklevel=2,
                )
            else:
                tau = (1.0, D + 1.0, (D + 1) * (D + 2) / 2)[int(degree)] - int(
                    drop_square.sum()
                )
                span = 1.2 * tau / enp_target
        if span is None:
            span = 0.75
        if (
            not isinstance(control, dict)
            or not isinstance(control.get("surface"), str)
            or not isinstance(control.get("statistics"), str)
            or not isinstance(control.get("trace.hat"), str)
            or not isinstance(control.get("cell"), (int, float))
            or not isinstance(iterations, (int, float))
        ):
            raise TypeError("invalid 'control' argument")
        fit = _simple_loess(
            y,
            x,
            w,
            span,
            degree=degree,
            parametric=parametric,
            drop_square=drop_square,
            normalize=normalize,
            statistics=control["statistics"],
            surface=control["surface"],
            cell=control["cell"],
            iterations=iterations,
            iter_trace=control["iterTrace"],
            trace_hat=control["trace.hat"],
        )
        self.formula = formula
        self.n = fit["n"]
        self.fitted = fit["fitted"]
        self.residuals = fit["residuals"]
        self.enp = fit["enp"]
        self.s = fit["s"]
        self.one_delta = fit["one.delta"]
        self.two_delta = fit["two.delta"]
        self.trace_hat = fit["trace.hat"]
        self.divisor = fit["divisor"]
        self.robust = fit["robust"]
        self.pars = fit["pars"]
        self.kd = fit["kd"]
        self.xnames = nmx
        self.x = x
        self.y = y
        self.weights = w
        self.model = mf if model else None
        self.na_action = na
        self._terms_vars = terms_vars
        self._control = control

    def fitted_values(self) -> np.ndarray:
        """``fitted(object)``: the fitted values, padded with NA at the rows
        ``na_action = "exclude"`` dropped."""
        return napredict(self.na_action, self.fitted)

    def resid(self) -> np.ndarray:
        """``residuals(object)``: the residuals, padded as
        :meth:`fitted_values` is."""
        return naresid(self.na_action, self.residuals)

    def predict(self, newdata=None, se: bool = False, na_action: str = "pass"):
        """R's ``predict.loess``: the fit at ``newdata`` (a data frame
        holding the predictors, or a matrix of them), NA outside the range
        of the data for an interpolated surface. With ``se``, a dict of
        ``fit``, ``se.fit``, ``residual.scale`` and the t ``df`` for
        intervals, ``one.delta^2 / two.delta``. With neither, the fitted
        values."""
        if newdata is None and not se:
            return self.fitted_values()
        if newdata is None:
            newx = self.x
        elif isinstance(newdata, (pl.DataFrame, dict)):
            frame = (
                newdata if isinstance(newdata, pl.DataFrame) else pl.DataFrame(newdata)
            )
            cols = [_numeric_variable(v, frame) for v in self._terms_vars]
            newx = np.hstack(cols) if cols else np.zeros((frame.height, 0))
            na = _NA_ACTIONS.get(str(na_action))
            if na is None:
                raise ValueError(f"unknown na_action {na_action!r}")
            miss = np.isnan(newx).any(axis=1)
            if na == "fail" and miss.any():
                raise ValueError("missing values in object")
            if na in ("omit", "exclude"):
                newx = newx[~miss]
        else:
            newx = np.asarray(newdata, dtype=float)
            if newx.ndim == 1:
                newx = newx.reshape(-1, self.x.shape[1])
        op = self.pars
        res = _pred_loess(
            self.y,
            self.x,
            newx,
            self.s,
            self.weights,
            self.robust,
            op["span"],
            op["degree"],
            op["normalize"],
            op["parametric"],
            op["drop.square"],
            op["surface"],
            op["cell"],
            op["family"],
            self.kd,
            self.divisor,
            se=se,
        )
        if se:
            res["df"] = (self.one_delta * self.one_delta) / self.two_delta
        return res

    def _call_lines(self, cutoff: int = 60) -> list[str]:
        """``deparse(x$call)``'s lines at ``width.cutoff``: ``loess(formula =
        ...)`` with the arguments the call gave, in loess's formals order."""
        ca = self._call_args
        c = self._call
        args = [("formula", parse(c["formula"]))]
        if "data" in ca:
            args.append(("data", Name(ca["data"][0])))
        if isinstance(self._weights_arg, str):
            args.append(("weights", Name(self._weights_arg)))
        elif "weights" in ca:
            args.append(("weights", Name(ca["weights"][0])))
        if isinstance(self._subset_arg, str):
            args.append(("subset", parse("~" + self._subset_arg).rhs))
        elif "subset" in ca:
            args.append(("subset", Name(ca["subset"][0])))
        if c["na_action"] not in ("omit", "na.omit"):
            args.append(("na.action", Name("na." + _NA_ACTIONS[c["na_action"]])))
        if c["model"]:
            args.append(("model", Literal(True, "bool")))
        for key, rname in (("span", "span"), ("enp_target", "enp.target")):
            if c[key] is not None:
                args.append((rname, _literal(c[key])))
        if c["degree"] != 2:
            args.append(("degree", _literal(c["degree"])))
        for key, rname in (
            ("parametric", "parametric"),
            ("drop_square", "drop.square"),
        ):
            if c[key] is not False:
                args.append((rname, _literal(c[key])))
        if not c["normalize"]:
            args.append(("normalize", Literal(False, "bool")))
        if c["family"] != "gaussian":
            args.append(("family", Literal(c["family"], "str")))
        if "control" in ca:
            args.append(("control", Name(ca["control"][0])))
        for k, v in c["kwargs"].items():
            args.append((_R_CONTROL_NAMES.get(k, k), _literal(v)))
        return deparse_lines(Call("loess", [], dict(args)), cutoff)

    def _print_text(self, digits: int | None = None) -> str:
        """``print.loess``."""
        digits = 4 if digits is None else digits
        out = "Call:\n" + "\n".join(self._call_lines()) + "\n"
        out += f"\nNumber of Observations: {self.n} \n"
        out += (
            "Equivalent Number of Parameters: "
            + r_format_num([fround(self.enp, 2)])[0]
            + " \n"
        )
        label = (
            "Standard Error:"
            if self.pars["family"] == "gaussian"
            else "Scale Estimate:"
        )
        out += f"Residual {label} " + r_format_num([fprec(self.s, digits)])[0] + " \n"
        return out

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()

    def summary(self) -> SummaryLoess:
        """R's ``summary.loess``: the fit, printing with its trace and
        control settings."""
        return SummaryLoess(self)


_R_CONTROL_NAMES = {"trace_hat": "trace.hat", "iter_trace": "iterTrace"}


def _literal(v):
    """A Python value as the formula node R's ``dput`` would deparse."""
    if isinstance(v, (bool, np.bool_)):
        return Literal(bool(v), "bool")
    if isinstance(v, str):
        return Literal(v, "str")
    if isinstance(v, (list, tuple, np.ndarray)):
        return Call("c", [_literal(e) for e in v], {})
    return Literal(v, "num")


def _cat_logical(v) -> str:
    return " ".join("TRUE" if bool(e) else "FALSE" for e in np.atleast_1d(v))


class SummaryLoess:
    """R's ``summary.loess`` object: the fit, printed by
    ``print.summary.loess``."""

    def __init__(self, fit: loess):
        self.fit = fit

    def __getattr__(self, name):
        return getattr(self.fit, name)

    def _print_text(self, digits: int | None = None) -> str:
        fit = self.fit
        prs = fit.pars
        out = fit._print_text(digits)
        out += (
            "Trace of smoother matrix: "
            + r_format_num([fround(fit.trace_hat, 2)])[0]
            + f"  ({prs['trace.hat']})\n"
        )
        out += "\nControl settings:\n"
        out += "  span     :  " + r_format_num([float(prs["span"])])[0] + " \n"
        out += "  degree   :  " + r_format_num([float(prs["degree"])])[0] + " \n"
        out += "  family   :  " + prs["family"]
        if prs["family"] != "gaussian":
            out += "\t    iterations = " + r_format_num([float(prs["iterations"])])[0]
        out += "\n  surface  :  " + prs["surface"]
        if prs["surface"] == "interpolate":
            out += "\t  cell = " + r_format_num([float(prs["cell"])])[0]
        out += "\n  normalize:  " + ("TRUE" if prs["normalize"] else "FALSE")
        out += "\n parametric:  " + _cat_logical(prs["parametric"])
        out += "\ndrop.square:  " + _cat_logical(prs["drop.square"]) + " \n"
        return out

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()


def _model_frame(formula, data, weights, subset, na_action):
    """loess's ``model.frame``: the response, the formula's variables as
    numeric columns, and ``(weights)``, after ``subset`` and the NA action.
    Returns ``(mf, y, w, x, xnames, variables, na)``."""
    if data is None:
        raise ValueError("loess needs a data frame")
    if isinstance(data, dict):
        data = pl.DataFrame(data)
    na = _NA_ACTIONS.get(str(na_action))
    if na is None:
        raise ValueError(
            "na_action must be one of 'omit' / 'exclude' / 'fail' / 'pass'; "
            f"got {na_action!r}"
        )
    parsed = parse(formula)
    if isinstance(weights, str):
        weights = data[weights].cast(pl.Float64).to_numpy()
    w = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if w is not None and w.size != data.height:
        raise ValueError("variable lengths differ (found for '(weights)')")
    rows = np.arange(data.height)
    if subset is not None:
        keep = _subset_keep(data.height, _resolve_subset(subset, data))
        data = data[keep]
        rows = np.asarray(keep, dtype=np.intp)
        if w is not None:
            w = w[keep]
    rhs_vars: list = []
    rhs = parsed.rhs
    if _contains_dot(rhs):
        lhs_name = _deparse(parsed.lhs) if parsed.lhs is not None else None
        for c in data.columns:
            if c != lhs_name:
                rhs_vars.append(Name(c))
    _variables(rhs, rhs_vars)
    if parsed.lhs is None:
        raise ValueError("loess needs a response")
    yv = _numeric_variable(parsed.lhs, data)[:, 0]
    cols = [_numeric_variable(v, data) for v in rhs_vars]
    nmx = []
    for v, col in zip(rhs_vars, cols):
        name = _deparse(v)
        nmx.extend(
            [name]
            if col.shape[1] == 1
            else [f"{name}{j + 1}" for j in range(col.shape[1])]
        )
    x = np.hstack(cols) if cols else np.zeros((data.height, 0))
    miss = np.isnan(yv) | np.isnan(x).any(axis=1)
    if w is not None:
        miss |= np.isnan(w)
    na_obj = None
    if na == "fail" and miss.any():
        raise ValueError("missing values in object")
    if na in ("omit", "exclude") and miss.any():
        na_obj = NAAction(omit=rows[miss], kind=na)
        yv, x = yv[~miss], x[~miss]
        if w is not None:
            w = w[~miss]
        data = data.filter(pl.Series(~miss))
    mf = {_deparse(parsed.lhs): yv}
    for name, col in zip(nmx, x.T):
        mf[name] = col
    if w is not None:
        mf["(weights)"] = w
    mf = pl.DataFrame(mf)
    if w is None:
        w = np.ones(yv.size)
    return mf, yv, w, x, nmx, rhs_vars, na_obj


def _contains_dot(node) -> bool:
    if isinstance(node, Dot):
        return True
    if isinstance(node, _BinOp):
        return _contains_dot(node.left) or _contains_dot(node.right)
    if isinstance(node, (Paren,)):
        return _contains_dot(node.expr)
    if isinstance(node, UnaryOp):
        return _contains_dot(node.operand)
    return False


def loess_smooth(
    x,
    y,
    span: float = 2 / 3,
    degree: int = 1,
    family: str = "symmetric",
    evaluation: int = 50,
    **kwargs,
) -> dict:
    """R's ``loess.smooth``: the loess curve of ``y`` on ``x`` at
    ``evaluation`` equally spaced points over the range of ``x``, as a
    dict of ``x`` and ``y`` (the points ``scatter.smooth`` draws)."""
    from ..R import seq

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    notna = ~(np.isnan(x) | np.isnan(y))
    x = x[notna]
    y = y[notna]
    new_x = np.asarray(
        seq(float(x.min()), float(x.max()), length_out=evaluation), dtype=float
    )
    control = loess_control(**kwargs)
    w = np.ones(y.size)
    family = match_arg(family, ("symmetric", "gaussian"))
    iterations = 1 if family == "gaussian" else control["iterations"]
    kd = _simple_loess(
        y,
        x,
        w,
        span,
        degree=degree,
        parametric=False,
        drop_square=False,
        normalize=False,
        statistics="none",
        surface="interpolate",
        cell=control["cell"],
        iterations=iterations,
        iter_trace=control["iterTrace"],
        trace_hat=control["trace.hat"],
    )["kd"]
    par = kd["parameter"]
    z = _k.loess_ifit(
        [int(par[k]) for k in ("d", "n", "vc", "nc", "nv", "liv", "lv")],
        kd["a"],
        kd["xi"],
        kd["vert"],
        kd["vval"],
        int(evaluation),
        new_x,
    )
    return {"x": new_x, "y": z}

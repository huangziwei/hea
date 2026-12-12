"""car's ``Anova`` of a linear model (car 3.1-5, ``Anova.R``): Type II and
III tests from ``linearHypothesis`` (``linearHypothesis.R``), and, for a
model with aliased coefficients, from refits of the model as a gaussian
glm."""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl

from .._rformat import NA_REAL, r_isna
from .._rlinalg import r_matprod, r_qr, r_qr_qy, r_solve
from .._rmessage import message
from .._rsum import r_sum
from . import distributions as _dist
from ._anova import Anova, _na_col, _r_frame
from ._shared import match_arg

_DBL_EPSILON = float(np.finfo(float).eps)


class AnovaTable(Anova):
    """car's ``Anova`` table of a linear model: R's ``anova`` data frame of
    ``Sum Sq``, ``Df``, the F statistic and ``Pr(>F)``, a row per term and
    a last ``Residuals`` row, under car's heading, printed by
    ``print.anova``. ``response`` is the response's name and ``type`` the
    tests' type; :attr:`rows`, :attr:`residual_df` and :attr:`residual_ss`
    read the table as records."""

    def __init__(
        self,
        table: pl.DataFrame,
        row_names: list[str],
        heading: list[str],
        response: str,
        type: str,
    ):
        super().__init__(table, row_names, heading)
        self.response = response
        self.type = type

    def _col(self, j: int) -> list:
        vals, na = _na_col(self.table, self.table.columns[j])
        return [None if k else float(v) for v, k in zip(vals, na)]

    @property
    def rows(self) -> list[dict]:
        """The term rows: ``term``, ``df``, ``sum_sq``, ``mean_sq``, ``F`` and
        ``p``, None where R's value is NA."""
        ss, df, f, p = (self._col(j) for j in range(4))
        out = []
        for i, term in enumerate(self.row_names[:-1]):
            d = int(df[i]) if df[i] is not None else 0
            out.append(
                {
                    "term": term,
                    "df": d,
                    "sum_sq": ss[i],
                    "mean_sq": ss[i] / d if d and ss[i] is not None else None,
                    "F": f[i],
                    "p": p[i],
                }
            )
        return out

    @property
    def residual_df(self) -> int:
        """The ``Residuals`` row's ``Df``."""
        return int(self._col(1)[-1])

    @property
    def residual_ss(self) -> float:
        """The ``Residuals`` row's ``Sum Sq``."""
        return float(self._col(0)[-1])


def _relatives(i: int, var_sets: list[frozenset]) -> list[int]:
    """``relatives(term, names, factors)``: the other terms (0-based) whose
    variables include all of term ``i``'s, in the terms' order."""
    if len(var_sets) == 1:
        return []
    return [j for j in range(len(var_sets)) if j != i and var_sets[i] <= var_sets[j]]


def _conj_comp(X: np.ndarray, Z: np.ndarray, ip: np.ndarray) -> np.ndarray:
    """``ConjComp(X, Z, ip)``: ``Z`` times the columns of
    ``qr.Q(qr(t(Z) %*% ip %*% X), complete = TRUE)`` past the rank, or
    ``Z`` when the rank is 0."""
    xq = r_qr(r_matprod(r_matprod(Z.T, ip), X))
    if xq["rank"] == 0:
        return Z
    n = xq["qr"].shape[0]
    Q = r_qr_qy(xq, np.eye(n))
    return r_matprod(Z, Q[:, xq["rank"] :])


def _coef_full(mod) -> np.ndarray:
    """``coef(mod)``: every column's coefficient, NA where aliased."""
    full = np.full(len(mod._full_names), NA_REAL)
    full[mod._kept_idx] = mod._bhat_arr
    return full


def _vcov(mod) -> np.ndarray:
    """``vcov(mod, complete = FALSE)``: ``sigma^2 * cov.unscaled``."""
    return (mod.sigma * mod.sigma) * mod.XtXinv


def _deviance(mod) -> float:
    from .model_generics import deviance

    return deviance(mod)


def _linear_hypothesis_lm(mod, L: np.ndarray, singular_ok: bool) -> tuple[float, int]:
    """``linearHypothesis.lm(mod, L, singular.ok = singular_ok)`` with the
    F test and the model's own coefficient covariance: its ``Sum of Sq`` and
    ``Df``. ``linearHypothesis.default`` gives the Wald statistic
    ``SSH = t(Lb) solve(L V t(L)) Lb``, divided by ``q`` for F; the sum of
    squares is then ``|RSS - (RSS + F q RSS / df)|``."""
    df = mod.df_residuals
    if df == 0:
        raise ValueError("residual df = 0")
    error_ss = _deviance(mod)
    if error_ss < math.sqrt(_DBL_EPSILON):
        raise ValueError("residual sum of squares is 0 (within rounding error)")
    b = _coef_full(mod)
    aliased = np.isnan(b)
    if not singular_ok and aliased.any():
        raise ValueError("there are aliased coefficients in the model.")
    V = _vcov(mod)
    b = b[~aliased]
    q = L.shape[0]
    value_hyp = r_matprod(L, b.reshape(-1, 1)) - np.zeros((q, 1))
    vcov_hyp = r_matprod(r_matprod(L, V), L.T)
    ssh = float(r_matprod(r_matprod(value_hyp.T, r_solve(vcov_hyp)), value_hyp)[0, 0])
    ssh = (ssh / q) * abs(q)
    rss = error_ss + ssh * error_ss / df
    return abs(error_ss - rss), q


def _table(ss, df, f, p, row_names, heading, response, type, f_name="F value"):
    table = _r_frame({"Sum Sq": ss, "Df": df, f_name: f, "Pr(>F)": p})
    return AnovaTable(table, row_names, heading, response, type)


def _anova_ii_lm(mod, singular_ok: bool) -> AnovaTable:
    """``Anova_II_lm``: each term's hypothesis is its coefficients made
    conjugate, in the coefficients' covariance, to those of the terms that
    contain it; the residual sum of squares is ``sigma^2`` times the
    residual df."""
    not_aliased = ~np.isnan(_coef_full(mod))
    if not singular_ok and not not_aliased.all():
        raise ValueError("there are aliased coefficients in the model")
    var_sets = [t._key for t in mod._expanded.terms]
    I_p = np.eye(len(not_aliased))
    assign = np.asarray(mod.assign, dtype=float)
    assign[~not_aliased] = math.nan
    names = list(mod._expanded.term_labels)
    n_terms = len(names)
    V = _vcov(mod)
    SS = np.zeros(n_terms + 1)
    df = np.zeros(n_terms + 1)
    f = np.zeros(n_terms + 1)
    p = np.zeros(n_terms + 1)
    df_res = mod.df_residuals
    SS[n_terms] = (mod.sigma * mod.sigma) * df_res
    df[n_terms] = df_res
    f[n_terms] = p[n_terms] = NA_REAL
    for i in range(n_terms):
        subs_term = np.flatnonzero(assign == i + 1)
        subs_rel = [
            k for r in _relatives(i, var_sets) for k in np.flatnonzero(assign == r + 1)
        ]
        h1 = I_p[subs_rel][:, not_aliased]
        h2 = I_p[[*subs_rel, *subs_term]][:, not_aliased]
        if h1.shape[0] == 0:
            hyp = h2
        else:
            hyp = _conj_comp(h1.T, h2.T, V).T
        hyp = hyp[~np.all(hyp == 0, axis=1)]
        if hyp.shape[0] == 0:
            SS[i], df[i] = NA_REAL, 0.0
        else:
            ss, q = _linear_hypothesis_lm(mod, hyp, singular_ok)
            SS[i], df[i] = abs(ss), abs(q)
        if r_isna(SS[i]):
            f[i] = p[i] = NA_REAL
        else:
            f[i] = df[n_terms] * SS[i] / (df[i] * SS[n_terms])
            p[i] = float(_dist.pf(f[i], df[i], df[n_terms], lower_tail=False))
    heading = ["Anova Table (Type II tests)\n", f"Response: {_response(mod)}"]
    return _table(SS, df, f, p, [*names, "Residuals"], heading, _response(mod), "II")


def _anova_iii_lm(mod, singular_ok: bool) -> AnovaTable:
    """``Anova_III_lm``: each term's hypothesis is its own coefficients; the
    residual sum of squares is the deviance."""
    error_df = mod.df_residuals
    error_ss = _deviance(mod)
    intercept = int(mod._has_intercept)
    b = _coef_full(mod)
    I_p = np.eye(b.size)
    source = (["(Intercept)"] if intercept else []) + list(mod._expanded.term_labels)
    n_terms = len(source)
    SS = np.zeros(n_terms + 1)
    df = np.zeros(n_terms + 1)
    f = np.zeros(n_terms + 1)
    p = np.zeros(n_terms + 1)
    assign = np.asarray(mod.assign)
    not_aliased = ~np.isnan(b)
    if not singular_ok and not not_aliased.all():
        raise ValueError("there are aliased coefficients in the model")
    for term in range(1, n_terms + 1):
        subs = np.flatnonzero(assign == term - intercept)
        hyp = I_p[subs][:, not_aliased]
        hyp = hyp[~np.all(hyp == 0, axis=1)]
        if hyp.shape[0] == 0:
            SS[term - 1], df[term - 1] = NA_REAL, 0.0
        else:
            ss, q = _linear_hypothesis_lm(mod, hyp, singular_ok)
            SS[term - 1], df[term - 1] = ss, q
    SS[n_terms] = error_ss
    df[n_terms] = error_df
    for i in range(n_terms):
        if r_isna(SS[i]):
            f[i] = p[i] = NA_REAL
        else:
            f[i] = (SS[i] / df[i]) / (error_ss / error_df)
            p[i] = float(_dist.pf(f[i], df[i], error_df, lower_tail=False))
    f[n_terms] = p[n_terms] = NA_REAL
    heading = ["Anova Table (Type III tests)\n", f"Response: {_response(mod)}"]
    return _table(SS, df, f, p, [*source, "Residuals"], heading, _response(mod), "III")


def _response(mod) -> str:
    """``responseName(mod)``: the response as the formula writes it."""
    return str(mod.y.name)


def _lm2glm(mod):
    """``lm2glm(mod)``: the model refitted by ``glm`` on its data, with its
    weights (else 1) and ``epsilon`` 1000 times ``lm``'s ``tol``."""
    from ..family import gaussian
    from ..models.glm import glm

    n = mod.data.height
    wts = np.ones(n) if mod.weights is None else np.asarray(mod.weights, dtype=float)
    return glm(
        mod.formula,
        mod.data,
        family=gaussian(),
        weights=wts,
        control={"epsilon": 1000 * 1e-7},
    )


def _pearson_ss(gm) -> float:
    """``sum(residuals(gm, "pearson")^2, na.rm = TRUE)``."""
    y = np.asarray(gm._y_numeric, dtype=float)
    mu = np.asarray(gm.fitted_values, dtype=float)
    wts = np.asarray(gm._prior_w, dtype=float)
    r = (y - mu) * np.sqrt(wts) / np.sqrt(gm.family.variance(mu))
    r = r * r
    return r_sum(r[~np.isnan(r)])


def _anova_ii_f_glm(gm, mod) -> AnovaTable:
    """``Anova_II_F_glm`` with Pearson's error estimate: each term's sum of
    squares is the deviance gained by dropping it and the terms containing
    it, over dropping those alone, each a ``glm.fit`` of the remaining
    columns."""
    from .add import _glm_fit

    df_res = gm.df_residual
    error_ss = _pearson_ss(gm)
    var_sets = [t._key for t in gm._expanded.terms]
    names = list(gm._expanded.term_labels)
    n_terms = len(names)
    X = np.asarray(gm._X, dtype=float)
    y = gm._y_numeric
    wt = gm._prior_w
    asgn = np.asarray(gm.assign)
    SS = np.zeros(n_terms + 1)
    df = np.zeros(n_terms + 1)
    f = np.zeros(n_terms + 1)
    p = np.zeros(n_terms + 1)
    f[n_terms] = p[n_terms] = NA_REAL
    df[n_terms] = df_res
    SS[n_terms] = error_ss
    dispersion = error_ss / df_res

    def which_nms(j: int) -> list[int]:
        return [int(k) for k in np.flatnonzero(asgn == j + 1)]

    def fit_without(cols: list[int]) -> dict:
        keep = [k for k in range(X.shape[1]) if k not in set(cols)]
        return _glm_fit(gm, X[:, keep], y, wt, gm._offset)

    for term in range(n_terms):
        rels = _relatives(term, var_sets)
        mod1 = fit_without([k for j in [term, *rels] for k in which_nms(j)])
        dev1 = mod1["deviance"]
        if rels:
            mod2 = fit_without([k for j in rels for k in which_nms(j)])
            dev2, dfr2 = mod2["deviance"], mod2["df_residual"]
        else:
            dev2, dfr2 = gm.deviance, gm.df_residual
        df[term] = mod1["df_residual"] - dfr2
        if df[term] == 0:
            SS[term] = f[term] = p[term] = NA_REAL
        else:
            SS[term] = dev1 - dev2
            f[term] = SS[term] / (dispersion * df[term])
            p[term] = float(_dist.pf(f[term], df[term], df_res, lower_tail=False))
    heading = [
        "Anova Table (Type II tests)",
        "",
        f"Response: {_response(mod)}",
    ]
    return _table(SS, df, f, p, [*names, "Residuals"], heading, _response(mod), "II")


def _anova_iii_f_glm(gm, mod) -> AnovaTable:
    """``Anova_III_F_glm`` with Pearson's error estimate: each term's sum of
    squares is ``drop1``'s deviance without it, less the model's."""
    from .add import _drop1_glm

    df_res = gm.df_residual
    error_ss = _pearson_ss(gm)
    source = list(gm._expanded.term_labels)
    n_terms = len(source)
    SS = np.zeros(n_terms + 1)
    df = np.zeros(n_terms + 1)
    f = np.zeros(n_terms + 1)
    p = np.zeros(n_terms + 1)
    f[n_terms] = p[n_terms] = NA_REAL
    df[n_terms] = df_res
    SS[n_terms] = error_ss
    dispersion = error_ss / df_res
    deviance = gm.deviance
    for term in range(n_terms):
        d1 = _drop1_glm(gm, scope=[source[term]])
        dfs, _ = _na_col(d1.table, "Df")
        dev, _ = _na_col(d1.table, "Deviance")
        df[term] = dfs[1]
        SS[term] = dev[1] - deviance
        f[term] = NA_REAL if df[term] == 0 else (SS[term] / df[term]) / dispersion
        p[term] = (
            NA_REAL
            if r_isna(f[term])
            else float(_dist.pf(f[term], df[term], df_res, lower_tail=False))
        )
    heading = [
        "Anova Table (Type III tests)",
        "",
        f"Response: {_response(mod)}",
    ]
    return _table(
        SS,
        df,
        f,
        p,
        [*source, "Residuals"],
        heading,
        _response(mod),
        "III",
        f_name="F values",
    )


def anova_lm(mod, type="II", singular_ok: bool | None = None) -> AnovaTable:
    """car's ``Anova(mod, type, singular.ok)`` for an ``lm`` fit
    (``Anova.lm``). ``type`` is ``"II"``, ``"III"``, ``2`` or ``3``;
    ``singular_ok`` defaults to true for Type II. An intercept-only model
    gets the Type III test, with car's warning. A model with aliased
    coefficients and ``singular_ok`` is tested by refits of the gaussian
    glm (``lm2glm``), with car's note."""
    if getattr(mod, "_is_mlm", False):
        raise ValueError("Anova of a multivariate linear model is not supported")
    if mod.df_residuals == 0:
        raise ValueError("residual df = 0")
    if _deviance(mod) < math.sqrt(_DBL_EPSILON):
        raise ValueError("residual sum of squares is 0 (within rounding error)")
    type = match_arg(str(type), ("II", "III", "2", "3"))
    if singular_ok is None:
        singular_ok = type in ("2", "II")
    if mod._has_intercept and len(mod._full_names) == 1 and type in ("2", "II"):
        type = "III"
        warnings.warn(
            "the model contains only an intercept: Type III test substituted",
            stacklevel=2,
        )
    if mod._aliased_cols and singular_ok:
        message(
            "Note: model has aliased coefficients\n"
            "      sums of squares computed by model comparison"
        )
        gm = _lm2glm(mod)
        if type in ("2", "II"):
            return _anova_ii_f_glm(gm, mod)
        return _anova_iii_f_glm(gm, mod)
    if type in ("2", "II"):
        return _anova_ii_lm(mod, singular_ok)
    return _anova_iii_lm(mod, singular_ok)

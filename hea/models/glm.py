"""Parametric generalized linear models — port of R's ``stats::glm``.

Fisher-scored IRLS using the family/link primitives in :mod:`hea.family`.
Output API mirrors :class:`hea.lm` (so ``bhat``, ``se_bhat``, ``ci_bhat``,
``yhat`` exist as 1-row :class:`polars.DataFrame`s) and adds the GLM-specific
fields that ``summary.glm`` reports: ``deviance``, ``null_deviance``,
``df_residual``, ``df_null``, ``dispersion``, ``aic``, ``iter``, ``converged``.

Whether the dispersion is estimated (and so whether Wald inference uses t
or z) is R's ``estDisp``: the family's ``dispersion``, then its name.
"""

from __future__ import annotations

import math
import warnings
from functools import cached_property

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .._rcall import call_arg_names, call_lines
from .._rformat import (
    NA_REAL,
    r_cat,
    r_format_num,
    r_print_coefmat,
    r_print_named_vector,
    r_print_string_matrix,
)
from .._rlinalg import r_chol2inv, r_matprod, r_qr, r_qr_coef, r_qr_R
from .._rpow import r_pmax
from .._rsum import r_sum
from ..family import (
    Binomial,
    Family,
    Gaussian,
    QuasiBinomial,
    _coerce_response,
    _r_get_family,
)
from ..formula import Call, _eval_atom, deparse, materialize, parse, prepare_design
from ..R import distributions as _dist
from ..R import nmath as _nmath
from ..R.formula_helpers import naprint
from .lm import (
    _NA_ACTIONS,
    _label_top_n,
    _lowess,
    _qq_plot,
    _resolve_subset,
    _subset_keep,
)
from .lm import lm as _lm

__all__ = ["glm"]


def _r_lgl_subset(x: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """R's ``x[keep]`` for a logical ``keep``: recycled to the longer
    length, and NA where it selects past the end of ``x``."""
    keep = np.asarray(keep, dtype=bool)
    n = max(x.size, keep.size)
    if keep.size < n:
        keep = np.resize(keep, n)
    idx = np.flatnonzero(keep)
    out = np.full(idx.size, np.nan)
    inside = idx < x.size
    out[inside] = x[idx[inside]]
    return out


def _row_frame(values: np.ndarray, columns: list[str]) -> pl.DataFrame:
    """Build a 1-row pl.DataFrame from a flat numpy array + column names."""
    flat = np.asarray(values).reshape(-1)
    return pl.DataFrame({c: [float(flat[i])] for i, c in enumerate(columns)})


_R_FAMILY_FUNCS = {
    "gaussian": "gaussian",
    "binomial": "binomial",
    "poisson": "poisson",
    "Gamma": "Gamma",
    "inverse.gaussian": "inverse.gaussian",
    "quasibinomial": "quasibinomial",
    "quasipoisson": "quasipoisson",
}


def _family_call_node(fam):
    """The family as R's call would hold it: the family function, bare at
    its default link (``poisson``), else with the link (``binomial(link =
    "probit")``); ``quasi`` with its non-default link and variance."""
    from ..formula import Call, Literal, Name

    if fam.name == "quasi":
        kw = {}
        if fam.link.name != fam.canonical_link_name:
            kw["link"] = Literal(fam.link.name, "str")
        if fam.variance_name != "constant":
            kw["variance"] = Literal(fam.variance_name, "str")
        return Call("quasi", [], kw) if kw else Name("quasi")
    fn = _R_FAMILY_FUNCS.get(fam.name, type(fam).__name__)
    if fam.link.name == fam.canonical_link_name:
        return Name(fn)
    return Call(fn, [], {"link": Literal(fam.link.name, "str")})


def _literal_node(v):
    """A Python constant as the formula node R would deparse it from."""
    from ..formula import Literal

    if isinstance(v, bool):
        return Literal(v, "bool")
    if isinstance(v, str):
        return Literal(v, "str")
    return Literal(v, "num")


def _est_disp(fam) -> bool:
    """R's ``estDisp``: whether ``summary.glm`` estimates the dispersion,
    as it does unless the family fixes it or is binomial or poisson."""
    d = fam.dispersion
    return (d is None or math.isnan(d)) and fam.name not in ("poisson", "binomial")


def _loglik_extra_df(fam) -> int:
    """The df ``logLik.glm`` adds for the dispersion: one when the family's
    ``dispersion`` is NA; for a family without one, one for gaussian,
    Gamma and inverse.gaussian."""
    d = fam.dispersion
    if d is not None:
        return 1 if math.isnan(d) else 0
    return 1 if fam.name in ("gaussian", "Gamma", "inverse.gaussian") else 0


class glm:
    """Generalized linear model — parity target is R's ``stats::glm``.

    Parameters
    ----------
    formula : str
        R-style formula, e.g. ``"y ~ x1 + x2"``. The binomial
        ``cbind(success, failure) ~ ...`` form is rewritten to
        (proportion, ``weights=`` · trials) exactly like R's binomial
        ``initialize``; small LHS expressions (``log(y)``, ``y/100``)
        are also accepted.
    data : polars.DataFrame
        Input data. R's model frame is cut from it: ``subset`` keeps rows,
        then ``na_action`` handles rows with an NA in a referenced column,
        weight, offset, ``etastart`` or ``mustart``.
    family : :class:`hea.family.Family`, optional
        Defaults to :class:`Gaussian` (= identity link). Pass e.g.
        ``Poisson()``, ``Gamma(link="log")``, ``Binomial(link="probit")``.
    weights : array-like or None
        Prior weights, one per row of ``data``. For binomial, this is the
        binomial size ``m`` (= 1 for Bernoulli). Defaults to ones.
    offset : array-like or None
        Offset added directly to the linear predictor (η = Xβ + offset),
        one per row of ``data``. Defaults to zeros.
    control : dict
        IRLS control: ``epsilon`` (default 1e-8), ``maxit`` (25). Match R.
    start, etastart, mustart : array-like or None
        R's starting coefficients, linear predictor or means for the IRLS
        (``glm.fit``).
    subset : str, polars expression, bool mask or row indices, optional
        R's ``subset=``: an R expression in the data's columns, a boolean
        mask, or 0-based row indices.
    na_action : {"omit", "exclude", "fail", "pass"}, default "omit"
        R's ``na.action`` (``"na.omit"`` and the like also accepted):
        ``exclude`` drops the rows as ``omit`` does, and residuals, fitted
        values, influence measures and predictions without new data come
        back at the frame's length with NA at them; ``fail`` stops on one;
        ``pass`` keeps them, and the fit stops as ``glm.fit`` does.

    Attributes
    ----------
    bhat, se_bhat, ci_bhat, t_values, p_values : 1-row pl.DataFrame
        Coefficient estimates and Wald inference: t when the dispersion is
        estimated (every family but poisson and binomial, R's ``estDisp``),
        z otherwise, as ``summary.glm`` reports them.
    yhat : pl.DataFrame
        Single-column ``Fitted`` (= μ̂). Use ``predict`` for new data.
    fitted_values, linear_predictors : numpy.ndarray
        μ̂ and η̂ on the training rows.
    deviance, null_deviance, df_residual, df_null : float / int
        From ``family.dev_resids``; null fit refits an intercept-only model.
    dispersion : float
        ``summary.glm``'s: the Pearson estimator ``Σ w·(y−μ)²/V /
        df_residual``, or 1 for poisson and binomial. Aliased as ``scale``
        and ``sigma_squared``.
    aic, bic, loglike : float
        ``glm.fit``'s ``aic = family.aic(...) + 2·rank``; ``logLik.glm``'s
        ``loglike = npar - aic/2``, ``npar`` the rank plus one for an
        estimated dispersion; ``bic = -2·loglike + log(n)·npar``.
    iter, converged : int / bool
        Fisher-scoring iteration count and convergence flag.
    """

    def __init__(
        self,
        formula: str,
        data: pl.DataFrame,
        family: Family | None = None,
        weights: None | np.ndarray | list = None,
        offset: None | np.ndarray | list = None,
        control: dict | None = None,
        start: None | np.ndarray | list = None,
        etastart: None | np.ndarray | list = None,
        mustart: None | np.ndarray | list = None,
        subset=None,
        na_action: str = "omit",
    ):
        self.formula = formula
        self.data = data
        self._call = {
            "data": data,
            "family": family,
            "weights": weights,
            "offset": offset,
            "control": control,
            "start": start,
            "etastart": etastart,
            "mustart": mustart,
            "subset": subset,
            "na_action": na_action,
        }
        self._call_args = call_arg_names(
            data=data,
            family=None if isinstance(family, type) else family,
            weights=weights,
            subset=subset,
            start=start,
            etastart=etastart,
            mustart=mustart,
            offset=offset,
            control=control,
        )
        na = _NA_ACTIONS.get(str(na_action))
        if na is None:
            raise ValueError(
                "na_action must be one of 'omit' / 'exclude' / 'fail' / 'pass'; "
                f"got {na_action!r}"
            )
        self.na_action = na
        # R's model frame: the formula's variables and (weights), (offset),
        # (etastart), (mustart), cut to ``subset`` before na.action
        extra: dict[str, np.ndarray] = {}
        for nm, v in (
            ("weights", weights),
            ("offset", offset),
            ("etastart", etastart),
            ("mustart", mustart),
        ):
            if v is None:
                continue
            a = np.asarray(v, dtype=float).ravel()
            if a.shape[0] != data.height:
                raise ValueError(f"variable lengths differ (found for '({nm})')")
            extra[nm] = a
        frame_rows = np.arange(data.height)
        if subset is not None:
            frame_rows = np.asarray(
                _subset_keep(data.height, _resolve_subset(subset, data)), dtype=np.intp
            )
            data = data[frame_rows]
            extra = {k: a[frame_rows] for k, a in extra.items()}
        self._n_full = data.height
        if isinstance(family, str):
            family = _r_get_family(family)
        if callable(family) and not isinstance(family, Family):
            family = family()
        if family is not None and not isinstance(family, Family):
            raise ValueError("'family' not recognized")
        self.family = Gaussian() if family is None else family
        ctl = {"epsilon": 1e-8, "maxit": 25}
        if control:
            ctl.update(control)

        f_parsed = parse(formula)
        _cbind = (
            isinstance(f_parsed.lhs, Call)
            and f_parsed.lhs.fn == "cbind"
            and len(f_parsed.lhs.args) == 2
        )
        if _cbind:
            if not isinstance(self.family, (Binomial, QuasiBinomial)):
                raise ValueError(
                    "cbind(success, failure) ~ ... LHS only makes sense "
                    "for Binomial/QuasiBinomial; got family="
                    f"{self.family.name!r}"
                )
            s_blk = _eval_atom(f_parsed.lhs.args[0], data)
            f_blk = _eval_atom(f_parsed.lhs.args[1], data)
            s = s_blk.values.flatten().astype(float)
            f = f_blk.values.flatten().astype(float)
            if np.any(s < 0) or np.any(f < 0):
                raise ValueError("negative counts in cbind() response")
            if np.any(np.abs(s - np.rint(s)) > 0.001) or np.any(
                np.abs(f - np.rint(f)) > 0.001
            ):
                import warnings

                warnings.warn("non-integer counts in a binomial glm!", stacklevel=2)
            tot = s + f
            with np.errstate(divide="ignore", invalid="ignore"):
                p = np.where(tot > 0, s / tot, 0.0)
            p = np.where(np.isnan(tot), np.nan, p)
            data = data.with_columns(
                pl.Series("_hea_cbind_p", p),
                pl.Series("_hea_cbind_n", tot),
            )
            formula = f"`_hea_cbind_p` ~ {deparse(f_parsed.rhs)}"

        # an NA in a frame column drops the row with the formula variables'
        extra_na = np.zeros(data.height, dtype=bool)
        if na != "pass":
            for a in extra.values():
                extra_na |= np.isnan(a)
        design_data = data.filter(pl.Series(~extra_na)) if extra_na.any() else data

        self._basis_state: dict = {}
        d = prepare_design(
            formula,
            design_data,
            na_action="pass" if na == "pass" else "omit",
            basis_state=self._basis_state,
        )
        keep = ~extra_na
        if d.keep is not None:
            keep[keep] = d.keep
        if na == "fail" and not keep.all():
            raise ValueError("missing values in object")
        self._na_mask = keep
        self._set_frame_rows(frame_rows, keep)
        extra = {k: a[keep] for k, a in extra.items()}
        self._expanded = d.expanded
        self.assign = (
            None if d.param_assign is None else np.asarray(d.param_assign, dtype=int)
        )
        self._control = ctl
        self._design_data = d.data
        self.X = d.X  # pl.DataFrame
        self.y = d.y  # pl.Series

        X = d.X_values
        if X is None:
            X = self.X.to_numpy().astype(float)
        elif X.dtype != np.float64:
            X = X.astype(np.float64)
        y = _coerce_response(self.y, self.family)
        self._y_numeric = y
        if X.shape[1] == 0:
            X = np.zeros((y.size, 0))
        n, p = X.shape
        if na == "pass":
            # glm.fit with NA left in: the family's initialize meets an NA
            # response first (gaussian's and quasi's do not look at it),
            # then Cdqrls an NA in x or y
            y_na = bool(np.isnan(y).any())
            if y_na and self.family.name not in ("gaussian", "quasi"):
                raise ValueError("missing value where TRUE/FALSE needed")
            if not np.all(np.isfinite(X)):
                raise ValueError("NA/NaN/Inf in 'x'")
            if y_na:
                raise ValueError("NA/NaN/Inf in 'y'")

        prior_w = extra.get("weights", np.ones(n))
        if np.any(prior_w < 0):
            raise ValueError("negative weights not allowed")
        self._binom_n = None
        if _cbind:
            self._binom_n = d.data["_hea_cbind_n"].to_numpy().astype(float)
            prior_w = prior_w * self._binom_n
        self._prior_w = prior_w

        off = extra.get("offset", np.zeros(n))
        for off_node in d.expanded.offsets:
            blk = _eval_atom(off_node, d.data)
            off = off + blk.values.flatten().astype(float)
        self._offset = off

        self.column_names = list(self.X.columns)
        self.feature_names = (
            self.column_names[1:]
            if "(Intercept)" in self.column_names
            else self.column_names
        )
        self.has_intercept = "(Intercept)" in self.column_names

        self.n = n
        self.p = p

        from ..R.glm_fit import glm_fit

        fit = glm_fit(
            X,
            y,
            family=self.family,
            weights=prior_w,
            offset=off,
            start=start,
            etastart=extra.get("etastart"),
            mustart=extra.get("mustart"),
            epsilon=ctl["epsilon"],
            maxit=ctl["maxit"],
            intercept=self.has_intercept,
            binom_n=self._binom_n,
        )
        self._fit = fit
        self._y_numeric = fit["y"]
        self._X = X
        self._has_offset = offset is not None or len(d.expanded.offsets) > 0
        self._offset_arg = offset is not None
        self.iter = fit["iter"]
        self.converged = fit["converged"]
        self.rank = fit["rank"]
        self.df_residual = fit["df_residual"]
        self.df_residuals = self.df_residual  # lm-style alias

        self._bhat_arr = np.asarray(fit["coefficients"], dtype=float).copy()
        self.bhat = _row_frame(self._bhat_arr, self.column_names)
        from ..R import NamedVector

        self.coef = NamedVector(self.column_names, self._bhat_arr)
        self.coefficients = self.coef

        self.fitted_values = fit["fitted"]
        self.linear_predictors = fit["linear_predictors"]
        self.yhat = pl.DataFrame({"fit": fit["fitted"]})  # lm-style
        self.fitted = self.fitted_values

        self.deviance = fit["deviance"]

        self.dispersion = self._compute_dispersion(fit)
        self.scale = self.dispersion  # gam-style alias
        self.sigma_squared = self.dispersion  # lm-style alias
        self.sigma = float(np.sqrt(self.dispersion))

        self.vcov, self._XtWXinv = self._compute_vcov(fit)
        self.V_bhat = self.vcov  # lm-style alias
        se = np.sqrt(np.diag(self.vcov))
        self._se_bhat_arr = se
        self.se_bhat = _row_frame(se, self.column_names)

        self._test_kind = "t" if _est_disp(self.family) else "z"
        with np.errstate(invalid="ignore", divide="ignore"):
            stat = self._bhat_arr / self._se_bhat_arr
        self._stat_arr = stat
        self.t_values = _row_frame(stat, self.column_names)
        self.z_values = self.t_values  # alias for known-scale
        self.p_values = _row_frame(self._wald_p(stat), self.column_names)
        self.ci_bhat = self._compute_ci(0.05)

        self.null_deviance = self._compute_null_deviance(y, prior_w, off, ctl)
        self.df_null = fit["df_null"]
        self.npar = fit["rank"] + _loglik_extra_df(self.family)
        self.aic = fit["aic"]
        self.AIC = self.aic
        self.loglike = float(self.npar) - 0.5 * self.aic
        self.bic = -2.0 * self.loglike + float(np.log(self.n)) * self.npar
        self.BIC = self.bic

    def _compute_dispersion(self, fit: dict) -> float:
        """summary.glm's dispersion: the family's own when it fixes one, 1
        for poisson and binomial, otherwise the working weights times the
        squared working residuals summed over the rows of positive weight,
        over the residual df (NaN without residual df)."""
        fam = self.family
        if fam.dispersion is not None and not math.isnan(fam.dispersion):
            return float(fam.dispersion)
        if fam.name in ("poisson", "binomial"):
            return 1.0
        if self.df_residual <= 0:
            return float("nan")
        wts = fit["weights"]
        res = fit["residuals"]
        return r_sum((wts * res**2)[wts > 0]) / self.df_residual

    def _summary_dispersion(self) -> float:
        """``summary(object)$dispersion``: :attr:`dispersion`, with
        ``summary.glm``'s warning when the estimate leaves out rows of zero
        working weight."""
        if (
            _est_disp(self.family)
            and self.df_residual > 0
            and bool(np.any(self._fit["weights"] == 0))
        ):
            warnings.warn(
                "observations with zero weight not used for calculating dispersion",
                stacklevel=3,
            )
        return self.dispersion

    def _compute_vcov(self, fit: dict):
        """vcov.glm: ``chol2inv`` of the leading rank-by-rank block of the
        last IRLS step's QR factor, in pivoted order, times the dispersion;
        the aliased coefficients' rows and columns NA. Returns the scaled
        and the unscaled covariance."""
        p = self.p
        rank = fit["rank"]
        V = np.full((p, p), np.nan)
        U = np.full((p, p), np.nan)
        if rank == 0:
            return V, U
        piv = np.asarray(fit["qr"]["pivot"])[:rank] - 1
        cov_unscaled = r_chol2inv(np.asarray(fit["qr"]["qr"])[:rank, :rank])
        U[np.ix_(piv, piv)] = cov_unscaled
        V[np.ix_(piv, piv)] = self.dispersion * cov_unscaled
        return V, U

    def _wald_p(self, stat: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            if self._test_kind == "z":
                return 2.0 * _nmath.pnorm5_vec(np.abs(stat), lower_tail=False)
            return 2.0 * _dist.pt(np.abs(stat), self.df_residual, lower_tail=False)

    def _compute_ci(self, alpha: float) -> pl.DataFrame:
        q = float(_nmath.qnorm5(1.0 - alpha / 2.0))
        bhat = self._bhat_arr
        se = self._se_bhat_arr
        lo = bhat - q * se
        hi = bhat + q * se
        return pl.DataFrame(
            {
                "coef": self.column_names,
                f"CI[{alpha / 2 * 100}%]": lo,
                f"CI[{100 - alpha / 2 * 100}]%": hi,
            }
        )

    def _compute_null_deviance(self, y, prior_w, offset, ctl) -> float:
        """glm's null deviance: glm.fit's (the weighted mean, or the offset
        alone without an intercept), refitted by glm.fit on the intercept
        from the model's fitted values when there is an offset and an
        intercept (glm.R)."""
        if not (self._has_offset and self.has_intercept):
            return self._fit["null_deviance"]
        from ..R.glm_fit import glm_fit

        icol = self.column_names.index("(Intercept)")
        fit2 = glm_fit(
            self._X[:, [icol]],
            y,
            family=self.family,
            weights=prior_w,
            offset=offset,
            mustart=self._fit["fitted"],
            epsilon=ctl["epsilon"],
            maxit=ctl["maxit"],
            intercept=True,
            binom_n=self._binom_n,
        )
        if not fit2["converged"]:
            import warnings

            warnings.warn(
                "fitting to calculate the null deviance did not converge -- "
                "increase 'maxit'?",
                stacklevel=3,
            )
        return fit2["deviance"]

    def _on_prior_rows(self, values) -> np.ndarray:
        """Values over the cases of nonzero prior weight spread over every
        fitted case, 0 at those of zero prior weight."""
        out = np.zeros(self.n)
        out[self._prior_w != 0] = values
        return out

    @cached_property
    def leverage(self) -> np.ndarray:
        """``hatvalues(model)`` on every fitted case, 0 at those of zero
        prior weight, which R leaves out."""
        from ..R.diagnostics import hatvalues

        return self._on_prior_rows(hatvalues(self))

    @cached_property
    def std_dev_residuals(self) -> np.ndarray:
        """``rstandard(model, type = "deviance")`` on every fitted case (0
        at those of zero prior weight)."""
        from ..R.diagnostics import rstandard

        return self._on_prior_rows(rstandard(self, type="deviance"))

    @cached_property
    def std_pearson_residuals(self) -> np.ndarray:
        """``rstandard(model, type = "pearson")`` on every fitted case (0
        at those of zero prior weight)."""
        from ..R.diagnostics import rstandard

        return self._on_prior_rows(rstandard(self, type="pearson"))

    def _weighted_residuals(self, drop0: bool = True) -> np.ndarray:
        """``weighted.residuals(model, drop0)``: ``residuals(model,
        "working")`` times the square root of ``weights(model, "working")``,
        both padded with NA by ``naresid`` under ``na.exclude``, the cases
        of zero prior weight dropped with ``drop0`` (a padded NA stays, as
        R's NA index keeps it)."""
        r = self._na_pad(np.asarray(self._fit["residuals"], dtype=float)) * np.sqrt(
            self._na_pad(np.asarray(self._fit["weights"], dtype=float))
        )
        return r[self._na_pad(self._prior_w) != 0] if drop0 else r

    def _qr_list(self) -> dict:
        """``qr.lm(model)``: the QR of the last IRLS step. A model without
        columns has none, and R stops."""
        if self._fit["qr"] is None:
            raise ValueError(
                "lm object does not have a proper 'qr' component.\n"
                " Rank zero or should not have used lm(.., qr=FALSE)."
            )
        return self._fit["qr"]

    _set_frame_rows = _lm._set_frame_rows
    _na_pad = _lm._na_pad
    _na_pad_frame = _lm._na_pad_frame

    @property
    def _na_dropped(self) -> bool:
        """Whether rows were dropped for missing values (R's
        ``model$na.action`` is not NULL)."""
        return self._na_action is not None

    def _estimable_names(self) -> list[str]:
        """``names(coef(model))[!is.na(coef(model))]``."""
        return [c for c, b in zip(self.column_names, self._bhat_arr) if not np.isnan(b)]

    def lm_influence(self, do_coef: bool = True) -> dict:
        """R's ``lm.influence(model, do.coef)`` on the last IRLS step:
        ``hat``, ``coefficients``, ``sigma`` and ``wt.res`` (the working
        residuals times the square root of the working weights) from R's
        ``lminfl``, the cases of zero prior weight left out."""
        from .lm import _lm_influence

        return _lm_influence(self, do_coef)

    def influence_glm(self, do_coef: bool = True) -> dict:
        """R's ``influence.glm``: :meth:`lm_influence` plus ``pear.res``
        and ``dev.res``, the Pearson and deviance residuals without NA at
        the cases of nonzero prior weight."""
        out = self.lm_influence(do_coef)
        keep = self._prior_w != 0
        for key, kind in (("pear.res", "pearson"), ("dev.res", "deviance")):
            r = np.asarray(self.residuals_of(kind), dtype=float)
            out[key] = self._na_pad(_r_lgl_subset(r[~np.isnan(r)], keep))
        return out

    def residuals_of(self, type: str = "deviance") -> np.ndarray:
        """Residuals of the requested type, as ``residuals.glm``.

        ``type`` ∈ ``{"deviance", "pearson", "working", "response"}``;
        defaults to deviance: ``sqrt(pmax(dev.resids, 0))`` with the sign
        of ``y > mu`` (negative where ``y <= mu``), or zeros when the
        residual degrees of freedom are 0.
        """
        y = self._y_numeric
        mu = self.fitted_values
        prior_w = self._prior_w
        if type == "response":
            return y - mu
        if type == "working":
            return self._fit["residuals"]
        if type == "pearson":
            V = self.family.variance(mu)
            return np.sqrt(prior_w) * (y - mu) / np.sqrt(V)
        if type == "deviance":
            if not self.df_residual > 0:
                return np.zeros(np.size(mu))
            per_obs = np.asarray(self.family.dev_resids(y, mu, prior_w), dtype=float)
            d = np.sqrt(r_pmax(per_obs, 0.0))
            return np.where(y > mu, d, -d)
        raise ValueError(
            f"unknown residual type {type!r}; "
            "expected one of: deviance, pearson, working, response"
        )

    @property
    def residuals(self) -> pl.DataFrame:
        return pl.DataFrame({"residuals": self.residuals_of("deviance")})

    def predict(
        self,
        new: pl.DataFrame | None = None,
        type: str = "response",
        se_fit: bool = False,
        offset: None | np.ndarray | list = None,
        alpha: float = 0.05,
        dispersion: float | None = None,
    ):
        """Generate predictions on new data — :func:`predict.glm` parity.

        ``type='response'`` returns μ̂ = linkinv(η̂); ``type='link'`` returns
        η̂. Returns a ``pl.DataFrame`` with column ``fit``; if ``se_fit=True``
        also a column ``se.fit``. Without new data and standard errors the
        fit's own values come back; otherwise ``predict.lm``'s
        ``X[, piv] %*% beta[piv]`` plus the offset, and its standard errors
        from ``X[, piv]`` times the inverse of the QR factor at the scale
        ``sqrt(dispersion)``; on the response scale they are multiplied by
        ``|dμ/dη|``.

        On new data the offset is the formula's ``offset()`` terms plus the
        fit's ``offset=`` argument, which R re-evaluates on the new data
        and hea takes as ``offset=`` here: required when the fit has one.

        ``dispersion`` scales the standard errors; ``None`` or 0 take
        ``summary.glm``'s (which returns a given 0 as it is). Without new
        data under ``na.exclude`` the rows come back at the frame's length,
        NA where rows were dropped (``napredict``).
        """
        out = self._predict_rows(new, type, se_fit, offset, alpha, dispersion)
        if new is None and self.na_action == "exclude" and not self._na_mask.all():
            out = self._na_pad_frame(out)
        return out

    def _predict_rows(self, new, type, se_fit, offset, alpha, dispersion):
        """:meth:`predict` at the fitted rows (or ``new``'s)."""
        if new is None:
            if offset is not None:
                raise ValueError("predict(offset=) applies to new data")
            X_new = self._X
            n_new = self.n
            off_new = self._offset if self._has_offset else None
        else:
            X_new = (
                materialize(self._expanded, new, basis_state=self._basis_state)
                .to_numpy()
                .astype(float)
            )
            if X_new.shape[1] == 0:
                X_new = np.zeros((new.height, 0))
            n_new = X_new.shape[0]
            # predict.lm: model.offset() of the new frame (0 plus each
            # offset() term; NULL without one), plus the call's offset.
            off_new = None
            if self._expanded.offsets:
                off_new = 0.0
                for off_node in self._expanded.offsets:
                    blk = _eval_atom(off_node, new)
                    off_new = off_new + blk.values.flatten().astype(float)
            if offset is not None:
                add = np.asarray(offset, dtype=float).flatten()
                if add.shape != (n_new,):
                    raise ValueError(f"offset must have length {n_new}")
                off_new = add if off_new is None else off_new + add
            elif self._offset_arg:
                raise ValueError(
                    "the fit has an offset= argument, which R re-evaluates on "
                    "new data; pass its values for new data as predict(offset=)"
                )

        if new is None and not se_fit:
            # predict.glm without newdata returns the fit's own values.
            if type == "link":
                return pl.DataFrame({"fit": self.linear_predictors})
            if type == "response":
                return pl.DataFrame({"fit": self.fitted_values})
        if type not in ("link", "response"):
            raise ValueError(
                f"unknown predict type {type!r}; expected 'response' or 'link'"
            )
        # predict.lm: X[, piv] %*% beta[piv] plus the offset.
        rank = self.rank
        if rank > 0:
            piv = np.asarray(self._fit["qr"]["pivot"])[:rank] - 1
            eta = r_matprod(
                np.ascontiguousarray(X_new[:, piv]),
                self._bhat_arr[piv].reshape(-1, 1),
            )[:, 0]
        else:
            eta = np.zeros(n_new)
        if off_new is not None:
            eta = eta + off_new
        fit = eta if type == "link" else self.family.link.linkinv(eta)
        if not se_fit:
            return pl.DataFrame({"fit": fit})
        # predict.lm's se.fit at scale sqrt(dispersion): X[, piv] times the
        # inverse of the QR factor's leading block (qr.solve), squared and
        # summed against res.var = scale^2.
        if dispersion is not None and math.isnan(float(dispersion)):
            raise ValueError("missing value where TRUE/FALSE needed")
        if dispersion is None:
            dispersion = self._summary_dispersion()
        dispersion = float(dispersion)
        if dispersion < 0:
            warnings.warn("NaNs produced", stacklevel=2)
        if rank > 0:
            Rp = r_qr_R(self._fit["qr"])[:rank, :rank]
            qrR = r_qr(Rp)
            if qrR["rank"] != rank:
                raise ValueError("singular matrix 'a' in solve")
            Rinv = r_qr_coef(qrR, np.eye(rank))
            Rinv[np.isnan(Rinv)] = 0.0
            XRinv = r_matprod(np.ascontiguousarray(X_new[:, piv]), Rinv)
            scale = math.sqrt(dispersion) if dispersion >= 0 else math.nan
            res_var = scale * scale
            ip = r_matprod(XRinv * XRinv, np.full((rank, 1), res_var))[:, 0]
        else:
            ip = np.zeros(n_new)
        se_link = np.sqrt(ip)
        if type == "link":
            return pl.DataFrame({"fit": fit, "se.fit": se_link})
        mu_eta_v = self.family.link.mu_eta(eta)
        return pl.DataFrame({"fit": fit, "se.fit": se_link * np.abs(mu_eta_v)})

    def _call_lines(self) -> list[str]:
        """``deparse(x$call)``: ``glm(formula = ...)`` with the other
        arguments the call gave, in glm's formals order; ``data``,
        ``weights``, ``subset``, ``start``, ``etastart``, ``mustart``,
        ``offset`` and ``control`` by the variable the caller passed (left
        out when there is no single name for it, except a ``control`` dict,
        written as ``list(...)``), a string ``subset`` as the expression it
        is, ``na.action`` when not ``na.omit``, ``family`` by its variable
        or else as R's family function, bare at the default link."""
        from ..formula import Call, Name, parse

        ca = self._call_args
        args = [("formula", parse(self.formula))]
        if "family" in ca:
            args.append(("family", Name(ca["family"][0])))
        elif isinstance(self._call["family"], str):
            args.append(("family", _literal_node(self._call["family"])))
        elif self._call["family"] is not None:
            args.append(("family", _family_call_node(self.family)))
        for k in ("data", "weights"):
            if k in ca:
                args.append((k, Name(ca[k][0])))
        sub = self._call.get("subset")
        if isinstance(sub, str):
            args.append(("subset", parse("~" + sub).rhs))
        elif "subset" in ca:
            args.append(("subset", Name(ca["subset"][0])))
        if self.na_action != "omit":
            args.append(("na.action", Name("na." + self.na_action)))
        for k in ("start", "etastart", "mustart", "offset"):
            if k in ca:
                args.append((k, Name(ca[k][0])))
        ctl = self._call["control"]
        if "control" in ca:
            args.append(("control", Name(ca["control"][0])))
        elif ctl:
            args.append(
                (
                    "control",
                    Call("list", [], {k: _literal_node(v) for k, v in ctl.items()}),
                )
            )
        return call_lines("glm", args)

    def _print_text(self, digits: int = 4) -> str:
        """``print.glm``: the call, ``format(coefficients, digits)`` printed
        at ``print.gap = 2`` (or ``No coefficients``), the null and residual
        degrees of freedom, the ``naprint`` line, and the null deviance,
        residual deviance and AIC through ``format(signif(., digits))``."""
        out = ["\nCall:  " + "\n".join(self._call_lines()) + "\n\n"]
        if len(self.column_names):
            out.append(
                "Coefficients:\n"
                + r_print_named_vector(
                    r_format_num(self._bhat_arr, digits=digits),
                    list(self.column_names),
                    gap=2,
                )
            )
        else:
            out.append("No coefficients\n\n")
        out.append(
            r_cat(
                "\nDegrees of Freedom:",
                int(self.df_null),
                "Total (i.e. Null); ",
                int(self.df_residual),
                "Residual\n",
            )
        )
        mess = naprint(self._na_action)
        if mess:
            out.append(f"  ({mess})\n")
        sig = [
            r_format_num([_nmath.fprec(float(v), digits)])[0]
            for v in (self.null_deviance, self.deviance, self.aic)
        ]
        out.append(
            r_cat(
                "Null Deviance:\t   ",
                sig[0],
                "\nResidual Deviance:",
                sig[1],
                "\tAIC:",
                sig[2],
            )
            + "\n"
        )
        return "".join(out)

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()

    def summary(
        self,
        dispersion: float | None = None,
        correlation: bool = False,
        digits: int = 4,
    ) -> SummaryGlm:
        """R's ``summary.glm``: the coefficient table (z tests when the
        dispersion is known or given, t tests on the residual df when it is
        estimated), the dispersion, the deviances, AIC and iterations; its
        repr is ``print.summary.glm`` at ``digits``. ``dispersion`` replaces
        the estimate; ``correlation`` adds the coefficients' correlations."""
        return SummaryGlm(
            self, dispersion=dispersion, correlation=correlation, digits=digits
        )

    def plot_observed_fitted(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        label_n=3,
    ):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        y = self._y_numeric
        yhat = self.fitted_values
        ax.scatter(yhat, y, facecolor=facecolor, edgecolor=edgecolor)
        lo = float(min(y.min(), yhat.min()))
        hi = float(max(y.max(), yhat.max()))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--")
        _label_top_n(ax, yhat, y, scores=y - yhat, n=label_n)
        ax.set_xlabel("Fitted (μ̂)")
        ax.set_ylabel("Observed")
        ax.set_title("Observed vs. Fitted")
        return ax

    def plot_residuals(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        smooth=True,
        label_n=3,
    ):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        eta = self.linear_predictors
        r = self.residuals_of("pearson")
        ax.scatter(eta, r, facecolor=facecolor, edgecolor=edgecolor)
        ax.axhline(0, color="black", linestyle="--")
        if smooth:
            xs, ys = _lowess(eta, r, iter=0)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, eta, r, scores=r, n=label_n)
        ax.set_xlabel("Predicted values")
        ax.set_ylabel("Pearson Residuals")
        ax.set_title("Residuals vs. Fitted Plot")
        return ax

    def plot_qq(self, ax=None, figsize=None, label_n=3):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        _qq_plot(
            ax,
            self.std_dev_residuals,
            label_n=label_n,
            ylabel="|Std. deviance resid.|",
            title="Q-Q Residuals",
            halfnormal=True,
        )
        return ax

    def plot_scale_location(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        smooth=True,
        label_n=3,
    ):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        eta = self.linear_predictors
        rs = self.std_pearson_residuals
        s = np.sqrt(np.abs(rs))
        ax.scatter(eta, s, facecolor=facecolor, edgecolor=edgecolor)
        if smooth:
            xs, ys = _lowess(eta, s, iter=0)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, eta, s, scores=rs, n=label_n)
        ax.set_xlabel("Predicted values")
        ax.set_ylabel(r"$\sqrt{|\mathrm{Std.\ Pearson\ resid.}|}$")
        ax.set_title("Scale-Location")
        return ax

    def plot_leverage(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        cook_levels=(0.5, 1.0),
        smooth=True,
        label_n=3,
    ):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        h = self.leverage
        r = self.std_pearson_residuals
        ax.scatter(h, r, facecolor=facecolor, edgecolor=edgecolor)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        if smooth:
            xs, ys = _lowess(h, r, iter=0)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        ymin, ymax = ax.get_ylim()
        h_max = float(np.clip(h.max() * 1.1, 1e-3, 0.999))
        h_grid = np.linspace(1e-3, h_max, 200)
        for c in cook_levels:
            rline = np.sqrt(c * self.rank * (1 - h_grid) / h_grid)
            ax.plot(h_grid, rline, color="red", linestyle="--", linewidth=0.8)
            ax.plot(h_grid, -rline, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylim(ymin, ymax)
        from ..R.diagnostics import cooks_distance

        _label_top_n(ax, h, r, scores=cooks_distance(self), n=label_n)
        ax.set_xlabel("Leverage")
        ax.set_ylabel("Std. Pearson resid.")
        ax.set_title("Residuals vs. Leverage")
        return ax

    def plot(self, figsize=None, smooth=True, label_n=3):
        """4-panel diagnostic, matching R's plot.glm default."""
        if figsize is None:
            figsize = (10, 8)
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        self.plot_residuals(ax=axes[0, 0], smooth=smooth, label_n=label_n)
        self.plot_qq(ax=axes[0, 1], label_n=label_n)
        self.plot_scale_location(ax=axes[1, 0], smooth=smooth, label_n=label_n)
        self.plot_leverage(ax=axes[1, 1], smooth=smooth, label_n=label_n)
        fig.tight_layout()
        return fig


class SummaryGlm:
    """R's ``summary.glm`` value. ``coefficients`` is the estimable
    coefficients' table (estimate, standard error, z or t value, p-value),
    ``aliased`` marks every coefficient that is NA, ``df`` is ``(rank,
    residual df, columns)``; ``cov_unscaled`` / ``cov_scaled`` are the
    estimable coefficients' covariances before and after the dispersion,
    ``correlation`` their correlations when asked for. The repr is
    ``print.summary.glm``."""

    def __init__(self, model, *, dispersion=None, correlation=False, digits=4):
        self._model = model
        self._digits = digits
        fit = model._fit
        df_r = model.df_residual
        est_disp = False
        if dispersion is None:
            est_disp = _est_disp(model.family)
            dispersion = model._summary_dispersion()
        self.dispersion = float(dispersion)
        self.family = model.family
        self.deviance = model.deviance
        self.aic = model.aic
        self.df_residual = df_r
        self.null_deviance = model.null_deviance
        self.df_null = model.df_null
        self.iter = model.iter
        self.na_action = model._na_action
        self.aliased = np.isnan(np.asarray(model._bhat_arr, dtype=float))
        self._names = list(model.column_names)
        p = model.rank
        if p > 0:
            piv = np.asarray(fit["qr"]["pivot"])[:p] - 1
            coef_p = np.asarray(model._bhat_arr, dtype=float)[piv]
            self.cov_unscaled = r_chol2inv(np.asarray(fit["qr"]["qr"])[:p, :p])
            self.cov_scaled = self.dispersion * self.cov_unscaled
            s_err = np.sqrt(np.diag(self.cov_scaled))
            with np.errstate(divide="ignore", invalid="ignore"):
                tvalue = coef_p / s_err
            dn = ["Estimate", "Std. Error"]
            if not est_disp:
                pvalue = 2.0 * _nmath.pnorm5_vec(-np.abs(tvalue))
                self.coefficients = np.column_stack([coef_p, s_err, tvalue, pvalue])
                self._coef_colnames = [*dn, "z value", "Pr(>|z|)"]
            elif df_r > 0:
                pvalue = 2.0 * _dist.pt(-np.abs(tvalue), df_r)
                self.coefficients = np.column_stack([coef_p, s_err, tvalue, pvalue])
                self._coef_colnames = [*dn, "t value", "Pr(>|t|)"]
            else:
                nan = np.full(p, np.nan)
                self.coefficients = np.column_stack([coef_p, nan, nan, nan])
                self._coef_colnames = [*dn, "t value", "Pr(>|t|)"]
            df_f = len(self._names)
            if correlation:
                dd = np.sqrt(np.diag(self.cov_unscaled))
                self.correlation = self.cov_unscaled / np.outer(dd, dd)
                self._cor_names = [self._names[i] for i in piv]
        else:
            self.coefficients = np.empty((0, 4))
            self._coef_colnames = ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]
            self.cov_unscaled = self.cov_scaled = np.empty((0, 0))
            df_f = self.aliased.size
        self.df = (p, df_r, df_f)

    def _print_text(self, digits: int | None = None, signif_stars: bool = True) -> str:
        """``print.summary.glm`` (``show.residuals = FALSE``): the call; the
        coefficient matrix through ``printCoefmat`` with the aliased rows
        NA; the dispersion; the null and residual deviances at
        ``max(5, digits + 1)`` digits with their df; the ``naprint`` line;
        AIC at ``max(4, digits + 1)``; the iterations; and the lower
        triangle of the correlations when present."""
        m = self._model
        digits = self._digits if digits is None else digits
        out = ["\nCall:\n" + "\n".join(m._call_lines()) + "\n"]
        aliased = self.aliased
        if aliased.size == 0:
            out.append("\nNo Coefficients\n")
        else:
            nsing = self.df[2] - self.df[0]
            out.append(
                f"\nCoefficients: ({nsing} not defined because of singularities)\n"
                if nsing
                else "\nCoefficients:\n"
            )
            coefs = np.full((aliased.size, 4), NA_REAL)
            coefs[~aliased] = self.coefficients
            out.append(
                r_print_coefmat(
                    coefs,
                    self._names,
                    self._coef_colnames,
                    digits=digits,
                    signif_stars=signif_stars,
                    na_print="NA",
                )
            )
        dev = r_format_num(
            [self.null_deviance, self.deviance], digits=max(5, digits + 1)
        )
        dfs = [str(int(self.df_null)), str(int(self.df_residual))]
        wd = max(len(t) for t in dfs)
        out.append(
            f"\n(Dispersion parameter for {self.family.name} family taken to be "
            f"{r_format_num([self.dispersion])[0]})\n\n"
        )
        for lab, dv, d in zip(("    Null", "Residual"), dev, dfs):
            out.append(f"{lab} deviance: {dv}  on {d.rjust(wd)}  degrees of freedom\n")
        mess = naprint(self.na_action)
        if mess:
            out.append(f"  ({mess})\n")
        out.append(
            f"AIC: {r_format_num([self.aic], digits=max(4, digits + 1))[0]}\n\n"
            f"Number of Fisher Scoring iterations: {self.iter}\n"
        )
        corr = getattr(self, "correlation", None)
        if corr is not None and corr.shape[1] > 1:
            k = corr.shape[1]
            out.append("\nCorrelation of Coefficients:\n")
            cells = np.asarray(
                r_format_num(
                    _nmath.fround_vec(corr, 2).ravel(order="F"),
                    digits=digits,
                    nsmall=2,
                ),
                dtype=object,
            ).reshape(corr.shape, order="F")
            cells[~np.tri(k, k, -1, dtype=bool)] = ""
            names = self._cor_names
            out.append(
                r_print_string_matrix(
                    cells[1:, : k - 1].tolist(), names[1:], names[: k - 1]
                )
            )
        out.append("\n")
        return "".join(out)

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

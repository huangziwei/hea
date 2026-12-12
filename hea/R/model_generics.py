"""Free-function dispatch over hea's fitted model objects
(``lm`` / ``glm`` / ``gam`` / ``bam`` / ``gmm``).

Pure duck typing — no model-class imports needed at module load. Where R
has multiple aliases (``coef`` / ``coefficients``, ``resid`` / ``residuals``,
``fitted`` / ``fitted.values``), both are exposed.

Also hosts the formula-update bookkeeping (``terms`` / :class:`Terms`,
``update``, ``_merge_formula_vars_from_caller``) and the single-model
``AIC`` / ``BIC`` accessors plus their multi-model comparison-table forms.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import polars as pl

from ._shared import NamedVector, _caller_names, match_arg


def _is_mlm(model) -> bool:
    return getattr(model, "_is_mlm", False)


def _logLik_mlm(model) -> None:
    """``logLik.lm``'s stop for an mlm, which ``AIC`` and ``BIC`` reach."""
    if _is_mlm(model):
        raise ValueError("'logLik.lm' does not support multiple responses")


def _bhat_to_named_vector(model):
    """Build a ``NamedVector`` from a fitted model's ``.bhat`` row."""

    if not hasattr(model, "bhat") or not isinstance(model.bhat, pl.DataFrame):
        raise TypeError(f"{model.__class__.__name__} has no .bhat DataFrame")
    return NamedVector(model.bhat.columns, model.bhat.row(0))


def coef(model):
    """R: ``coef()`` — model coefficients.

    For ``lm`` / ``glm`` / ``gam`` / ``bam`` returns a
    :class:`hea.R.NamedVector` of the fitted coefficients — 0-based positional
    indexing (``coef(m)[0]`` is the first coefficient), name lookup
    (``coef(m)["x"]``), and elementwise arithmetic.

    For a ``gmm`` (mixed model) returns ``lme4::coef.merMod`` — a dict of
    per-group coefficient frames (the fixed effects plus the matching
    random-effect BLUP at each level of every grouping factor). Use
    :func:`fixef` for the fixed effects alone.

    An mlm (a ``cbind()`` response) gives R's coefficient matrix as a frame:
    a ``term`` column, then a column per response, NaN in an aliased
    coefficient's row.
    """
    if model.__class__.__name__ == "gmm":
        return model.coef()
    if _is_mlm(model):
        return model.coef
    return _bhat_to_named_vector(model)


def coefficients(model):
    """R alias for :func:`coef`."""
    return coef(model)


def fixef(model):
    """R: ``fixef()`` — fixed-effect coefficients as a named numeric vector.

    For a ``gmm`` these are the fixed effects β̂ only (unlike :func:`coef`,
    which adds the per-group BLUPs); for non-mixed models the two coincide.
    """
    return _bhat_to_named_vector(model)


def ranef(model, condVar=False, postVar=False, drop=False, whichel=None):
    """R: ``ranef(model, condVar=, postVar=, drop=, whichel=)`` — random
    effects (gmm only). ``postVar=True`` attaches the full per-level
    conditional-covariance arrays under ``.postVar``; ``drop=`` returns a
    level-named vector for scalar bars; ``whichel=`` selects grouping factors."""
    if hasattr(model, "ranef"):
        return model.ranef(condVar=condVar, postVar=postVar, drop=drop, whichel=whichel)
    raise TypeError(f"ranef(): {model.__class__.__name__} has no random effects")


def refitML(model):
    """R: ``refitML()`` — refit a REML-fitted LMM by ML (lme4's
    ``refitML.merMod``).

    A model already fitted by ML is returned unchanged — that covers any
    GLMM (``glmer`` is ML by construction, via the Laplace approximation) and
    an LMM fit with ``REML=False``. A REML LMM is refit with ``REML=False`` so
    its likelihood is comparable across models with different fixed effects
    (the reason ``anova`` / AIC need ML). As in lme4, the refit keeps the
    response, offset and prior weights, and runs ``bobyqa`` from the REML θ̂
    with derivatives computed.
    """
    import numpy as np

    from ..models.gmm import gmm

    if not isinstance(model, gmm):
        raise TypeError(
            "refitML(): only mixed models (gmm) have a REML/ML distinction; "
            f"got {model.__class__.__name__}"
        )
    if not model.REML:
        return model  # already ML (ML-LMM or any GLMM)
    return gmm(
        model.formula,
        model.data,
        family=model.family,
        REML=False,
        weights=model._weights_arg,
        offset=model._offset_arg,
        contrasts=model._contrasts_arg,
        start={"theta": np.asarray(model.theta, dtype=float).copy()},
        control={"optimizer": "bobyqa", "calc.derivs": True},
    )


def refit(model, newresp=None, control=None):
    """R: ``refit()`` — refit a mixed model, optionally to a new response
    (lme4's ``refit.merMod``).

    The model is refitted as ``refit.merMod`` does
    (:meth:`~hea.models.gmm.gmm._refit_merMod`): one ``optwrap`` from the
    fitted θ (and a GLMM's β) with the fit's optimizer, ``control``'s
    ``optCtrl`` (``(g)lmerControl()``'s when ``control`` is ``None``) and
    derivatives when the fit has them; a GLMM's from a copy of its fitted
    predictor module after PIRLS on the new response. ``newresp`` has one
    value per observation, or for a binomial GLMM one row of (successes,
    failures); a one-column data frame (``simulate()``'s value for
    ``nsim = 1``) stands for its column.
    """
    from ..models.gmm import gmm

    if not isinstance(model, gmm):
        raise TypeError(
            f"refit(): only mixed models (gmm) are supported; "
            f"got {model.__class__.__name__}"
        )
    if isinstance(newresp, pl.DataFrame):
        if newresp.width != 1:
            raise ValueError(
                "refit not implemented for 'newresp' lists of length > 1: "
                "consider \u2018lapply(object,refit)\u2019"
            )
        newresp = newresp.to_series()
    return model._refit_merMod(newresp, control=control)


def resid(model, type=None, scaled=False):
    """R: ``resid()`` / ``residuals()`` — residuals as 1D ``ndarray``.

    For ``glm`` / ``gam`` / ``bam``, ``type`` selects among
    ``{"deviance"`` (default, matches R), ``"pearson"``, ``"working"``,
    ``"response"}``. For ``lm`` and an mlm (``n x q``; matching ``residuals.lm``):
    ``"response"`` / ``"working"`` are the raw residuals and
    ``"pearson"`` / ``"deviance"`` are the weighted residuals ``√wᵢ·rᵢ``
    (equal to raw when unweighted). ``"partial"`` returns the
    component-plus-residual *matrix* (one column per RHS term,
    ``r + predict(type="terms")``) as a 2-D frame — see
    :func:`_lm_partial_residuals`.

    For a ``gmm`` (mixed model) ``type`` selects the same four scales
    (``residuals.merMod``); the default is ``"response"`` for an LMM and
    ``"deviance"`` for a GLMM (lme4's defaults). On the LMM path
    ``"response"`` and ``"working"`` are ``y − μ`` and ``"deviance"`` and
    ``"pearson"`` the weighted ``√wᵢ·(yᵢ − μᵢ)``. ``scaled=True`` divides by σ̂ (lme4's
    ``residuals(., scaled=TRUE)``) and is mixed-model only.
    """
    is_gmm = model.__class__.__name__ == "gmm"
    if scaled and not is_gmm:
        raise TypeError("resid(): scaled= is only supported for mixed models (gmm)")
    if _is_mlm(model):
        return model._mlm_residuals("working" if type is None else type)
    if hasattr(model, "residuals_of"):
        if type is None:
            is_glmm_fn = getattr(model, "_is_glmm", None)
            is_lmm = is_gmm and is_glmm_fn is not None and not is_glmm_fn()
            type = "response" if is_lmm else "deviance"
        arr = (
            np.asarray(model.residuals_of(type, scaled=scaled))
            if is_gmm
            else model.residuals_of(type)
        )
        # naresid(object$na.action, .): na.exclude pads to the frame's length
        pad = getattr(model, "_na_pad", None)
        return pad(arr) if pad is not None else arr
    r = getattr(model, "residuals", None)
    if isinstance(r, pl.DataFrame):
        raw = r.to_series().to_numpy()
    elif isinstance(r, np.ndarray):
        raw = r
    elif isinstance(r, pl.Series):
        raw = r.to_numpy()
    else:
        raise TypeError(f"resid(): {model.__class__.__name__} has no usable residuals")
    is_lm = hasattr(model, "_w")  # lm carries the prior-weight vector
    if type in (None, "response") or (is_lm and type == "working"):
        arr = raw
    elif is_lm and type in ("pearson", "deviance"):
        arr = raw * np.sqrt(model._w)
    elif is_lm and type == "partial":
        return _lm_partial_residuals(model, raw)
    else:
        allowed = (
            "'response' / None, 'working', 'pearson', 'deviance', 'partial'"
            if is_lm
            else "'response' / None"
        )
        raise ValueError(
            f"resid(): type={type!r} not supported for "
            f"{model.__class__.__name__} (only {allowed})"
        )
    pad = getattr(model, "_na_pad", None)
    return pad(arr) if pad is not None else arr


def residuals(model, type=None, scaled=False):
    """R alias for :func:`resid`."""
    return resid(model, type, scaled=scaled)


def _lm_partial_residuals(model, raw):
    """R: ``residuals.lm(type="partial")`` — component-plus-residual matrix."""
    terms = model._predict_terms()  # centered per-term contributions
    pad = getattr(model, "_na_pad", None)
    cols = {}
    for c in terms.columns:
        partial = raw + terms[c].to_numpy().astype(float)
        cols[c] = pad(partial) if pad is not None else partial
    from ..tidy import DataFrame as _DF  # local: avoid import cycle

    out = _DF(cols)
    out.constant = getattr(terms, "constant", 0.0)
    return out


def fitted(model):
    """R: ``fitted()`` — fitted values as 1D ``ndarray``.

    For lm/glm this is the response-scale prediction (μ̂); for gam/gmm
    same. Equivalent to ``model.predict()`` on the training data.
    """
    fv = getattr(model, "fitted_values", None)
    if fv is not None:
        arr = np.asarray(fv)
    else:
        f = getattr(model, "fitted", None)
        if f is not None and not callable(f):
            arr = np.asarray(f)
        else:
            yh = getattr(model, "yhat", None)
            if isinstance(yh, pl.DataFrame):
                col = "fit" if "fit" in yh.columns else yh.columns[0]
                arr = yh[col].to_numpy()
            elif isinstance(yh, np.ndarray):
                arr = yh
            else:
                raise TypeError(
                    f"fitted(): {model.__class__.__name__} has no fitted values"
                )
    pad = getattr(model, "_na_pad", None)
    return pad(arr) if pad is not None else arr


def fitted_values(model):
    """R alias for :func:`fitted`."""
    return fitted(model)


def predict(model, *args, **kwargs):
    """R: ``predict()`` — dispatches to ``model.predict(...)``.

    Forwards positional and keyword arguments untouched, so
    ``predict(m, newdata, interval="confidence")`` works exactly like
    the bound method.
    """
    if not hasattr(model, "predict"):
        raise TypeError(f"predict(): {model.__class__.__name__} has no .predict()")
    return model.predict(*args, **kwargs)


def confint(model, level=0.95, **kwargs):
    """R: ``confint()`` — confidence intervals.

    Returns a polars DataFrame with one row per parameter.

    Dispatch:

    * ``gmm`` (mixed model) / profile objects — defer to their ``.confint``.
      For ``gmm`` the lme4 keyword surface passes through: ``method`` ∈
      ``{"profile"(default),"Wald","boot"}``, plus ``parm``/``nsim``/
      ``boot_type``/``seed``/``FUN`` (see :meth:`hea.models.gmm.confint`).
    * ``glm`` — R's ``confint.glm``: profile-likelihood limits
      (:func:`hea.R.glm_profile.confint_glm`; ``parm``, ``trace`` and
      ``test = "LRT"`` or ``"Rao"`` pass through).
    * ``lm`` — exact CIs at ``alpha = 1 - level`` via ``compute_ci_bhat``;
      an mlm takes the same ``confint.lm`` over every response's
      coefficients, labelled ``response:coefficient`` (``vcov.mlm``'s names).
    * Other model types — return ``model.ci_bhat`` when ``level=0.95``;
      otherwise raise.
    """
    if _is_mlm(model) and not kwargs:
        return _confint_mlm(model, level)
    if model.__class__.__name__ == "glm":
        from .glm_profile import confint_glm

        return confint_glm(model, level=level, **kwargs)
    if (
        hasattr(model, "confint")
        and not hasattr(model, "ci_bhat")
        and not hasattr(model, "compute_ci_bhat")
    ):
        return model.confint(level=level, **kwargs)
    if not kwargs and level == 0.95 and hasattr(model, "ci_bhat"):
        return model.ci_bhat
    if not kwargs and hasattr(model, "compute_ci_bhat"):
        ci = model.compute_ci_bhat(alpha=1 - level)
        if getattr(model, "_aliased_cols", None):  # NA rows, as confint.lm's
            lo, hi = ci.columns[1], ci.columns[2]
            ci = pl.DataFrame(
                {
                    "coef": list(model._full_names),
                    lo: model._expand_to_full(ci[lo].to_numpy()),
                    hi: model._expand_to_full(ci[hi].to_numpy()),
                }
            )
        return ci
    raise NotImplementedError(
        f"confint(): level={level} not supported for {model.__class__.__name__}"
    )


def _confint_mlm(model, level: float) -> pl.DataFrame:
    """``confint.lm`` of an mlm: ``cf + ses %o% fac``, ``cf`` the coefficient
    matrix by columns, ``ses = sqrt(diag(vcov.mlm))``, ``fac = qt(c(a, 1 -
    a), df.residual)``; the columns are labelled as a single fit's."""
    from . import distributions as _dist

    alpha = 1 - level
    a = (1 - level) / 2
    fac = np.array(
        [
            float(_dist.qt(a, model.df_residuals)),
            float(_dist.qt(1 - a, model.df_residuals)),
        ]
    )
    cf = np.asarray(model._coef_matrix, dtype=float).ravel(order="F")
    with np.errstate(invalid="ignore"):
        ses = np.sqrt(np.diag(model._mlm_vcov()))
    ci = cf[:, None] + ses[:, None] * fac[None, :]
    return pl.DataFrame(
        {
            "coef": model._mlm_vcov_names(),
            f"CI[{alpha / 2 * 100}%]": ci[:, 0],
            f"CI[{100 - alpha / 2 * 100}]%": ci[:, 1],
        }
    )


def family(object):
    """R's ``family`` generic. ``family.lm`` (an lm, an mlm too) is
    ``gaussian()``; ``family.glm`` (a glm, gam or bam) the fit's family;
    lme4's ``family.merMod`` gaussian for a linear mixed model and the
    family of a generalized one."""
    from ..family import Gaussian
    from ..models.gmm import gmm as _gmm
    from ..models.lm import lm as _lm

    if isinstance(object, _gmm):
        return object.family
    fam = getattr(object, "family", None)
    if fam is not None and not isinstance(fam, str):
        return fam
    if isinstance(object, _lm):
        return Gaussian()
    raise TypeError(
        f"no applicable method for 'family' applied to an object of class "
        f'"{type(object).__name__}"'
    )


_NO_QR = (
    "lm object does not have a proper 'qr' component.\n"
    " Rank zero or should not have used lm(.., qr=FALSE)."
)


def _has_qr(model) -> bool:
    """Whether R's object keeps a ``qr``: an lm, mlm or glm with design
    columns does; a fit of an empty model, and a gam, do not."""
    from ..models.gam import gam as _gam
    from ..models.glm import glm as _glm

    if isinstance(model, _gam):
        return False
    if isinstance(model, _glm):
        return model._fit["qr"] is not None
    m = model._mlm_models[model._response_names[0]] if _is_mlm(model) else model
    return bool(m._full_names)


def qr(x, tol: float = 1e-7) -> dict:
    """R's ``qr`` generic. Of an lm, mlm or glm fit, ``qr.lm``: the fit's
    LINPACK QR as R's ``"qr"`` list (``qr``, ``qraux``, ``pivot`` 1-based,
    ``tol``, ``rank``), R's error when the fit keeps none (an empty model,
    or a gam, whose object has no ``qr``). Of a matrix, ``qr.default`` with
    LINPACK: ``dqrdc2`` at ``tol``."""
    from .._rlinalg import r_qr
    from ..models.gam import gam as _gam
    from ..models.glm import glm as _glm
    from ..models.gmm import gmm as _gmm
    from ..models.lm import lm as _lm

    if isinstance(x, _gmm):
        raise TypeError("cannot coerce type 'S4' to vector of type 'any'")
    if isinstance(x, (_lm, _glm, _gam)):
        if not _has_qr(x):
            raise ValueError(_NO_QR)
        m = x._mlm_models[x._response_names[0]] if _is_mlm(x) else x
        q = m._qr_list()
        return {
            "qr": np.asarray(q["qr"], dtype=float),
            "qraux": np.asarray(q["qraux"], dtype=float),
            "pivot": np.asarray(q["pivot"], dtype=int),
            "tol": float(q.get("tol", getattr(m, "_tol", 1e-7))),
            "rank": int(q["rank"]),
        }
    a = np.asarray(x, dtype=float)
    if a.ndim < 2:
        a = a.reshape(-1, 1)
    q = r_qr(a, tol)
    return {
        "qr": q["qr"],
        "qraux": q["qraux"],
        "pivot": np.asarray(q["pivot"], dtype=int),
        "tol": float(tol),
        "rank": q["rank"],
    }


def kappa(
    z,
    exact: bool = False,
    norm=None,
    method: str = "qr",
    triangular: bool = False,
    uplo: str = "U",
) -> float:
    """R's ``kappa`` generic: an estimate of the condition number. Of an
    lm, mlm, glm or gam fit ``kappa.lm``, :func:`hea.R.linalg.kappa_qr` of
    its QR (``exact``, ``norm`` as there), ``kappa.qr``'s ``stopifnot``
    when the fit keeps none. Of a matrix ``kappa.default``
    (:func:`hea.R.linalg.kappa`)."""
    from ..models.gam import gam as _gam
    from ..models.glm import glm as _glm
    from ..models.lm import lm as _lm
    from . import linalg as _la

    if isinstance(z, (_lm, _glm, _gam)):
        if not _has_qr(z):
            raise ValueError("length(d <- dim(qr <- z$qr)) == 2L is not TRUE")
        return _la.kappa_qr(qr(z), exact=exact, norm=norm)
    return _la.kappa(
        z, exact=exact, norm=norm, method=method, triangular=triangular, uplo=uplo
    )


def profile(model, **kwargs):
    """R: ``profile()`` — ``profile.merMod`` for a ``gmm`` fit (thin
    delegator to :meth:`hea.models.gmm.profile`; the result's
    ``.confint(level=)`` inverts each ζ-curve), ``profile.glm`` for a glm
    (:func:`hea.R.glm_profile.profile_glm`, whose result's ``.confint``
    is ``confint.profile.glm``). Raises for other models.
    """
    if model.__class__.__name__ == "glm":
        from .glm_profile import profile_glm

        return profile_glm(model, **kwargs)
    if not hasattr(model, "profile"):
        raise TypeError(
            f"profile(): {model.__class__.__name__} has no profile method "
            f"(only mixed models / gmm)"
        )
    return model.profile(**kwargs)


def bootMer(x, FUN, **kwargs):
    """R: ``bootMer(x, FUN, ...)`` — parametric bootstrap of a ``gmm`` fit.

    Delegates to :meth:`hea.models.gmm.bootMer` (simulate → refit → ``FUN``).
    Keyword args mirror lme4: ``nsim``/``seed``/``use_u``/``type``/
    ``parallel``/``ncpus``. Returns a :class:`hea.models.gmm.BootMer` whose
    ``.confint(type=...)`` gives perc/basic/norm intervals.
    """
    if not hasattr(x, "bootMer"):
        raise TypeError(f"bootMer(): {x.__class__.__name__} is not a mixed model (gmm)")
    return x.bootMer(FUN, **kwargs)


def vcov(model, correlation=False, full=False, use_hessian=None, complete=True):
    """R: ``vcov()`` — variance-covariance matrix of the coefficients.

    Return type varies by model: lm/glm return ``ndarray`` (``V_bhat``);
    gam/bam return ``ndarray`` (``Vp``, the Bayesian posterior); gmm
    returns a polars ``DataFrame`` (fixed effects only). For a gmm,
    ``correlation=True`` returns the correlation matrix and ``full=True`` the
    joint ``[b̂; β̂]`` conditional covariance (``vcov.merMod`` forms); both are
    mixed-model only.

    For lm/glm, ``complete`` is R's (``.vcov.aliased``): with aliased
    coefficients the matrix spans every coefficient, NA in the aliased
    rows and columns; ``complete=False`` gives the estimable block only.
    An mlm gives ``vcov.mlm``'s ``kronecker(estVar, cov.unscaled)``, its
    rows and columns response by response (R stops on a weighted mlm).
    """
    if model.__class__.__name__ == "gmm":
        return model.vcov(correlation=correlation, full=full, use_hessian=use_hessian)
    if correlation or full:
        raise TypeError(
            "vcov(): correlation=/full= are only supported for mixed models (gmm)"
        )
    if hasattr(model, "Vp"):  # gam / bam (Bayesian posterior)
        return model.Vp
    if _is_mlm(model):
        return model._mlm_vcov(complete)
    cls = model.__class__.__name__
    if cls == "lm" and not getattr(model, "_is_mlm", False):
        vc = np.asarray(model.V_bhat)
        aliased = np.array([c not in model.column_names for c in model._full_names])
        if complete and vc.shape[0] < aliased.size and aliased.any():
            VC = np.full((aliased.size, aliased.size), np.nan)
            j = np.flatnonzero(~aliased)
            VC[np.ix_(j, j)] = vc
            return VC
        return vc
    if cls == "glm":
        model._summary_dispersion()
        V = np.asarray(model.V_bhat)
        if complete:
            return V
        j = np.flatnonzero(~np.isnan(model._bhat_arr))
        return V[np.ix_(j, j)]
    if hasattr(model, "V_bhat"):
        return model.V_bhat
    raise TypeError(f"vcov(): {model.__class__.__name__} not supported")


def logLik(model, REML=None):
    """R: ``logLik()`` — model log-likelihood.

    For a ``gmm`` (mixed model) defers to ``logLik.merMod``: ``REML=None``
    uses the fit's own criterion, while ``REML=True``/``False`` recomputes the
    other criterion at the fitted θ̂ (no refit). ``REML=`` is only meaningful
    for a ``gmm``.
    """
    if model.__class__.__name__ == "gmm":
        return model.logLik(REML=REML)
    if REML is not None:
        raise TypeError("logLik(): REML= is only meaningful for mixed models (gmm)")
    _logLik_mlm(model)
    if hasattr(model, "loglike"):
        return float(model.loglike)
    if hasattr(model, "REML_criterion"):
        return -float(model.REML_criterion) / 2.0
    raise TypeError(f"logLik(): {model.__class__.__name__} has no log-likelihood")


def _require_gmm(model, fn):
    """Raise unless ``model`` is a ``gmm`` — for the merMod-only generics."""
    if model.__class__.__name__ != "gmm":
        raise TypeError(
            f"{fn}(): only mixed models (gmm) are supported; "
            f"got {model.__class__.__name__}"
        )


def VarCorr(model):
    """R: ``VarCorr()`` — estimated random-effect (co)variances of a mixed
    model. Returns the :class:`hea.models.gmm.VarCorr` object (per-bar
    covariance with stddev / correlation views and residual SD ``sc``; prints
    in lme4's Groups / Name / Std.Dev. / Corr layout)."""
    _require_gmm(model, "VarCorr")
    return model.VarCorr()


def getME(model, name):
    """R: ``getME(object, name)`` — extract a named component of a fitted mixed
    model (design matrices, θ/β, Λ/L, dims, …). See
    :meth:`hea.models.gmm.gmm.getME` for the supported names."""
    _require_gmm(model, "getME")
    return model.getME(name)


def isREML(model):
    """R: ``isREML()`` — ``True`` only for a REML-fit LMM (a GLMM or ML LMM is
    ``False``)."""
    _require_gmm(model, "isREML")
    return model.isREML()


def isLMM(model):
    """R: ``isLMM()`` — ``True`` for a linear mixed model (Gaussian/identity)."""
    _require_gmm(model, "isLMM")
    return model.isLMM()


def isGLMM(model):
    """R: ``isGLMM()`` — ``True`` for a generalized linear mixed model."""
    _require_gmm(model, "isGLMM")
    return model.isGLMM()


def isNLMM(model):
    """R: ``isNLMM()`` — ``True`` for a nonlinear mixed model (always ``False``
    in hea; there is no NLMM path)."""
    _require_gmm(model, "isNLMM")
    return model.isNLMM()


def isSingular(model, tol=1e-4):
    """R: ``isSingular(x, tol=1e-4)`` — ``True`` if the fit sits on the boundary
    of the feasible θ region (a variance driven to ~0 or a ±1 correlation)."""
    _require_gmm(model, "isSingular")
    return model.isSingular(tol=tol)


def getData(model):
    """R: ``getData()`` — the data frame the mixed model was fit to."""
    _require_gmm(model, "getData")
    return model.getData()


def extractAIC(model, scale=0, k=2):
    """R: ``extractAIC()`` — ``(edf, AIC)``. A mixed model takes
    ``extractAIC.merMod`` (``-2·logLik + k·edf`` on the fit's own
    criterion); a glm, gam or bam ``extractAIC.glm`` (the fit's ``aic`` plus
    ``(k - 2)`` per residual-df-unaccounted case); an lm, an mlm too,
    ``extractAIC.lm`` (``n log(RSS/n)``, or ``RSS/scale - n``, plus ``k``
    per case, ``n`` counting every residual and ``RSS`` summing over every
    response)."""
    if model.__class__.__name__ == "gmm":
        return model.extractAIC(scale=scale, k=k)
    from .add import _extract_aic

    return _extract_aic(model, scale, k)


def rePCA(model):
    """R: ``rePCA()`` — lme4's principal components of each grouping
    factor's relative random-effect covariance, a ``prcomplist`` of
    ``prcomp`` objects (``sdev``, ``rotation``); a near-zero ``sdev``
    flags a singular random-effects term."""
    _require_gmm(model, "rePCA")
    return model.rePCA()


def deviance(model, REML=None):
    """R: ``deviance()`` — model deviance.

    For ``lm``, ``deviance.lm``: ``sum(residuals(model, "deviance")^2)``,
    the residuals times ``sqrt(weights)`` when weighted; for an mlm,
    ``deviance.mlm``, one per response. A ``gmm`` takes
    ``deviance.merMod``'s ``REML``.
    """
    if model.__class__.__name__ == "gmm":
        return model._deviance_merMod(REML)
    if REML is not None:
        raise TypeError("deviance(): REML= is only meaningful for mixed models (gmm)")
    if getattr(model, "_is_mlm", False):
        return model._mlm_deviance()
    if hasattr(model, "deviance") and not callable(model.deviance):
        return float(model.deviance)
    if hasattr(model, "_deviance") and not getattr(model, "_is_mlm", False):
        return float(model._deviance())
    if hasattr(model, "rss"):  # lm
        return float(model.rss)
    raise TypeError(f"deviance(): {model.__class__.__name__} has no deviance")


def REMLcrit(model):
    """R: lme4's ``REMLcrit()`` — ``devCrit(object, REML = TRUE)``: an
    LMM's REML criterion at the fitted θ̂ (a GLMM raises)."""
    _require_gmm(model, "REMLcrit")
    return model._dev_crit(True)


def nobs(model):
    """R's ``nobs``: ``nobs.lm`` counts the rows of nonzero weight
    (``model._n_eff``), ``nobs.glm`` the rows of nonzero prior weight (a gam
    and a bam are glms by class), and lme4's ``nobs.merMod`` every row of
    the model frame."""
    cls = model.__class__.__name__
    if _is_mlm(model):  # NROW(object$residuals), or the nonzero weights
        w = model._mlm_models[model._response_names[0]].weights
        if w is not None:
            return int(np.count_nonzero(np.asarray(w) != 0))
        return int(model._mlm_residual_matrix().shape[0])
    if cls == "glm":
        return int(np.count_nonzero(model._prior_w != 0))
    if cls in ("gam", "bam"):
        return int(np.count_nonzero(np.asarray(model.prior_weights) != 0))
    n_eff = getattr(model, "_n_eff", None)
    return int(n_eff if n_eff is not None else model.n)


def weights(model, type: str = "prior"):
    """R: ``weights()``.

    A ``gmm`` takes ``weights.merMod`` (``type`` ``"prior"``, ones by
    default, or ``"working"``). A ``glm``, ``gam`` or ``bam`` takes
    ``weights.glm``: ``type = "prior"`` the prior weights (ones by
    default), ``"working"`` the fitting routine's ``object$weights`` (a
    glm's final working weights; for a gam or bam what mgcv's fitter
    returned, ``None`` from a general family's gam.fit5, which returns
    none), either one padded with NA under ``na.exclude`` (``naresid``).
    Any other fit takes ``weights.default``: its weights through
    ``napredict``, or ``None`` when it was fitted without (``type`` falls
    into R's ``...``).
    """
    if model.__class__.__name__ == "gmm":
        return model._weights_merMod(type)
    from ..models.gam import gam as _gam
    from ..models.glm import glm as _glm

    if isinstance(model, _glm | _gam):
        type = match_arg(type, ("prior", "working"))
        if type == "prior":
            res = model._prior_w if isinstance(model, _glm) else model.prior_weights
        elif isinstance(model, _glm):
            res = model._fit["weights"]
        else:
            res = model._working_weights
            if res is None:
                return None
        return model._na_pad(np.asarray(res, dtype=float))
    w = getattr(model, "weights", None)
    if w is None:
        return None
    w = np.asarray(w)
    pad = getattr(model, "_na_pad", None)
    return pad(w) if pad is not None else w


def effects(model):
    """R: ``effects()`` — orthogonal single-degree-of-freedom effects ``Q'y``.

    A length-``n`` vector from the fit's QR: the first ``rank`` entries are the
    named regression effects, the remainder the residual effects (names beyond
    the rank are ``""``, as in R). Read off the ``effects`` component the fit
    already stored (``Qᵀ(√w·y)`` on the offset-adjusted response, ``lm.wfit``).
    lm only; an mlm gives a frame, a ``term`` column then a column per
    response.
    """
    if _is_mlm(model):  # the n x q matrix, by response
        from ..tidy import DataFrame as _DF

        subs = [model._mlm_models[r] for r in model._response_names]
        n = np.asarray(subs[0].effects).size
        names = list(model.column_names) + [""] * (n - len(model.column_names))
        cols = {"term": names}
        for r, sub in zip(model._response_names, subs, strict=True):
            cols[r] = np.asarray(sub.effects, dtype=float).reshape(-1)
        return _DF(pl.DataFrame(cols))
    if not hasattr(model, "column_names"):
        raise TypeError(
            f"effects(): {model.__class__.__name__} has no QR/effects component"
        )
    eff = getattr(model, "effects", None)
    if eff is None:  # effects.lm's stop (an empty model has none)
        raise ValueError("'object' has no 'effects' component")
    eff = np.asarray(eff, dtype=float).reshape(-1)
    pad = len(eff) - len(model.column_names)
    names = list(model.column_names) + [""] * pad
    return NamedVector(names, eff)


def simulate(model, nsim=1, seed=None, **kwargs):
    """R: ``simulate`` — draw ``nsim`` response vectors from the fitted model.

    For a ``gmm`` (mixed model) this delegates to
    :meth:`hea.models.gmm.simulate` — ``simulate.merMod`` (RE draws then
    per-family draws, ``use_u=`` for conditional simulation). For ``lm`` /
    gaussian it's ``simulate.lm``: ``ŷ + N(0, σ²)`` with
    ``σ² = deviance/df.residual`` (per-row ``σ²/wᵢ`` for a weighted fit).

    Pass ``seed=`` to reproduce R's ``set.seed(seed); simulate(object, nsim)``
    bit-for-bit — draws come from hea's R Mersenne-Twister
    (:class:`hea.R.rng.RMersenneTwister`), **not** numpy. ``seed=None`` picks a
    fresh seed. Returns a polars DataFrame with columns ``sim_1`` … ``sim_{nsim}``.
    """
    from .rng import RMersenneTwister

    if hasattr(model, "simulate") and model.__class__.__name__ == "gmm":
        return model.simulate(nsim=nsim, seed=seed, **kwargs)

    ftd = np.asarray(fitted(model), dtype=float).reshape(-1)
    n = ftd.shape[0]
    var0 = float(deviance(model)) / float(df_residual(model))
    w = weights(model)
    sd_vec = (
        np.full(n, np.sqrt(var0))
        if w is None
        else np.sqrt(var0 / np.asarray(w, dtype=float))
    )
    if seed is None:
        import random

        seed = random.Random().randint(0, 2**31 - 1)
    rng = RMersenneTwister(int(seed))
    z = rng.rnorm(int(n * nsim))
    draws = z * np.tile(sd_vec, int(nsim))
    return pl.DataFrame(
        {f"sim_{i + 1}": ftd + draws[i * n : (i + 1) * n] for i in range(int(nsim))}
    )


def df_residual(model):
    """R: ``df.residual()`` — residual degrees of freedom."""
    for attr in ("df_residual", "df_residuals", "df_resid"):
        v = getattr(model, attr, None)
        if v is not None:
            return float(v)
    raise TypeError(f"df_residual(): {model.__class__.__name__} has no residual df")


def formula(model):
    """R's ``formula``: the model formula, as a string. For an lm or glm fit
    it is ``formula.lm``/``formula.glm``'s ``formula(x$terms)``: the
    formula with ``.`` expanded over the data's columns."""
    return _formula_of(model)


def _formula_of(model) -> str:
    if model.__class__.__name__ in ("lm", "glm"):
        from .add import _model_formula
        from .formula_helpers import _deparse_formula

        return _deparse_formula(_model_formula(model))
    return model.formula


def model_matrix(model, data=None):
    """R: ``model.matrix(model_or_formula, data=df)`` — design matrix.

    Two forms:

    - ``model_matrix(fitted_model)`` — return the design matrix already
      stored on the fitted model.
    - ``model_matrix(formula_str, data=df)`` — build a design matrix
      from the formula against ``df``. Mirrors R's bare-formula form.

    Returns a polars DataFrame; columns are the named design columns
    (intercept, dummy-coded factor levels, spline bases, …). R returns
    an unnamed numeric matrix; we keep the names attached. A gam or bam
    gives mgcv's ``model.matrix.gam``, ``predict(object, type =
    "lpmatrix")``: every column, the smooths' too, named by the
    coefficients.
    """
    from ..models.gam import gam as _gam

    if isinstance(model, _gam):
        L = np.asarray(model.predict(type="lpmatrix"), dtype=float)
        names = list(coef(model).names)
        return pl.DataFrame({nm: L[:, j] for j, nm in enumerate(names)})
    if hasattr(model, "X"):
        return model.X
    if isinstance(model, str) and data is not None:
        from ..formula import prepare_design

        design = prepare_design(model, data)
        return design.X
    raise TypeError(
        f"model_matrix(): {model.__class__.__name__} has no design matrix; "
        f"for the formula form pass data= explicitly."
    )


def model_frame(model):
    """R: ``model.frame()`` — original data passed at fit time."""
    return model.data


@dataclass
class Terms:
    """Lightweight stand-in for R's ``terms`` object.

    R's ``terms`` carries a factor matrix and many attributes; we expose
    only what hea actually keeps around: the formula string, the
    response (LHS) variable name, and the top-level term labels (the
    same list ``aov`` / ``anova`` use to build their tables).
    """

    formula: str
    response: str
    term_labels: list

    def __repr__(self) -> str:
        return (
            f"Terms(formula={self.formula!r}, response={self.response!r}, "
            f"term_labels={self.term_labels!r})"
        )


def terms(model) -> Terms:
    """R: ``terms()`` — formula structure summary.

    Returns a :class:`Terms` with the formula string, response name, and
    top-level term labels. Less than R's full terms object (no factor
    matrix, no order vector) but enough to drive things like ``anova``
    table titles or to round-trip a formula via ``update``.
    """
    f = model.formula
    if "~" not in f:
        raise ValueError(f"terms(): bad formula on {model.__class__.__name__}")
    lhs, rhs = f.split("~", 1)
    response = lhs.strip()
    if hasattr(model, "_expanded") and hasattr(model._expanded, "term_labels"):
        labels = list(model._expanded.term_labels)
    else:
        labels = [t.strip() for t in rhs.split("+") if t.strip()]
    return Terms(formula=f, response=response, term_labels=labels)


def variable_names(model, full=False):
    """R: ``variable.names()`` — the model's coefficient (design-column) names.

    ``full=False`` (default) returns the estimable/kept columns (the fit's
    rank); ``full=True`` returns every design column including aliased ones
    (R's ``dimnames(qr$qr)[[2]]``).
    """
    if full and hasattr(model, "_full_names"):
        return list(model._full_names)
    return list(model.column_names)


def labels(model):
    """R: ``labels.lm()`` — the top-level term labels (RHS terms, no intercept)."""
    return list(terms(model).term_labels)


def case_names(model, full=False):
    """R: ``case.names()`` — observation labels as strings.

    0-based row indices (hea's convention; R uses 1-based). ``full=False``
    (default) drops zero-weight rows for a weighted fit — R parity, the rows
    that actually entered the fit — while ``full=True`` keeps every row. An
    mlm gives ``None``: R's ``names(residuals(object))`` of a matrix.
    """
    if _is_mlm(model):
        return None
    n = int(model.n)
    names = [str(i) for i in range(n)]
    if full:
        return names
    w = weights(model)
    if w is None:
        return names
    w = np.asarray(w)
    return [names[i] for i in range(n) if w[i] != 0]


_UPDATE_AUTO_FORWARD = ("family", "method", "weights", "REML")


def update(model, formula=None, **kwargs):
    """R's ``update.default``: the model's call evaluated again, with each
    keyword argument replacing the call's and ``formula``, when given, as
    the new formula: R's ``update.formula`` of the model's
    :func:`formula`, so a ``.`` on either side stands for that side of
    the old formula and the result is simplified as ``terms`` does
    (``". ~ . + x3"``, ``"log(y) ~ . - x1"``).

    A model without a stored call is refitted on its ``data`` with the
    ``family``, ``method``, ``weights`` and ``REML`` it has, unless given.
    Variables the formula names that the data lacks are taken from the
    caller's namespace when one of the data's length is bound there.
    """
    if formula is None:
        f = model.formula
    else:
        f = formula.strip()
        if "~" not in f:
            raise ValueError(f"update(): formula must contain '~'; got {f!r}")
        from .formula_helpers import update_formula

        f = update_formula(_formula_of(model), f)
    cls = type(model)
    call = getattr(model, "_call", None)
    if call is not None:
        args = {**call, **kwargs}
        data = args.pop("data")
    else:
        args = dict(kwargs)
        data = args.pop("data", model.data)
        try:
            accepted = set(inspect.signature(cls.__init__).parameters)
        except (TypeError, ValueError):
            accepted = set()
        for name in _UPDATE_AUTO_FORWARD:
            if name in args or name not in accepted:
                continue
            v = getattr(model, name, None)
            if v is None or callable(v):
                continue
            args[name] = v
    data = _merge_formula_vars_from_caller(f, data, inspect.currentframe().f_back)
    return cls(f, data, **args)


def _merge_formula_vars_from_caller(
    formula: str, data: pl.DataFrame, frame
) -> pl.DataFrame:
    """Find identifier-shaped names in ``formula`` that aren't columns of
    ``data``; pull each from ``frame``'s locals/globals if a length-match
    vector is bound there; return ``data`` augmented with those columns.
    """
    import re

    if frame is None:
        return data
    names = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_.]*\b", formula))
    missing = [n for n in names if n not in data.columns and "." not in n]
    if not missing:
        return data
    ns = {**frame.f_globals, **frame.f_locals}
    add: dict[str, list] = {}
    n_rows = data.height
    for name in missing:
        if name not in ns:
            continue
        val = ns[name]
        try:
            arr = np.asarray(val).ravel()
        except Exception:  # noqa: BLE001, S112
            continue
        if arr.size == n_rows:
            add[name] = arr.tolist()
    if not add:
        return data
    return data.with_columns([pl.Series(k, v) for k, v in add.items()])


def AIC(*models):
    """R: ``AIC()`` — scalar for one model, comparison table for many.

    With one argument, returns ``model.AIC`` as a float. With two or
    more, returns a polars DataFrame with row labels recovered from the
    caller's variable names (R-style), plus columns ``df`` and ``AIC``.

    Note: ``hea.AIC`` (without the ``from hea.R import *``) prints the
    table and returns ``None``. This R-style version always returns.
    """
    if not models:
        raise TypeError("AIC(): need at least one model")
    for m in models:
        _logLik_mlm(m)
    if len(models) == 1:
        return float(models[0].AIC)
    names = _caller_names(models, inspect.currentframe().f_back)
    return pl.DataFrame(
        {
            "": names,
            "df": [m.npar for m in models],
            "AIC": [float(m.AIC) for m in models],
        }
    )


def BIC(*models):
    """R: ``BIC()`` — scalar for one model, comparison table for many.

    Same convention as :func:`AIC`.
    """
    if not models:
        raise TypeError("BIC(): need at least one model")
    for m in models:
        _logLik_mlm(m)
    if len(models) == 1:
        return float(models[0].BIC)
    names = _caller_names(models, inspect.currentframe().f_back)
    return pl.DataFrame(
        {
            "": names,
            "df": [m.npar for m in models],
            "BIC": [float(m.BIC) for m in models],
        }
    )

"""R's regression-diagnostics family: ``hatvalues``, ``rstandard``,
``rstudent``, ``cooks.distance``, ``dffits``, ``dfbeta``, ``dfbetas``,
``influence``.

For ``lm`` and ``glm`` each is R's method over ``lm.influence`` (R's
``lminfl`` on the fit's QR, for a glm the last IRLS step's), with
``influence.glm``'s Pearson and deviance residuals and ``estDisp`` choosing
the glm branches. An mlm (a ``cbind()`` response) takes the same methods on
its ``n x q`` residuals: an ``n x q`` array per measure, ``hatvalues`` one
vector, ``dfbeta`` an ``n x k x q`` and ``dfbetas`` an ``n x q x k`` array. An mgcv fit (gam, bam) has methods for ``influence``
(its ``hat``) and ``cooks.distance`` only; R's other functions reach
``lm.influence`` or ``qr.lm``, or read ``$pear.res`` off the hat vector,
and stop there with R's message.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ..models.glm import _est_disp
from ._shared import match_arg


def _is_lm(model) -> bool:
    return model.__class__.__name__ == "lm" and not getattr(model, "_is_mlm", False)


def _is_mlm(model) -> bool:
    return getattr(model, "_is_mlm", False)


def _is_glm(model) -> bool:
    return model.__class__.__name__ == "glm"


def _is_mgcv(model) -> bool:
    from ..models.gam import gam

    return isinstance(model, gam)


_QR_LM_STOP = (
    "lm object does not have a proper 'qr' component.\n"
    " Rank zero or should not have used lm(.., qr=FALSE)."
)


def _mgcv_lm_influence(model):
    """R's ``lm.influence`` reached with an mgcv fit, which it cannot take.
    ``weighted.residuals`` asks for ``"working"`` residuals first, which a
    general family's own ``residuals`` refuses through its ``match.arg``;
    then ``qr.lm`` stops on a gam, which keeps no ``qr``. A bam's ``qr``
    holds ``R``, ``f`` and ``y.norm2`` but no ``qr`` matrix, so ``n <-
    as.integer(nrow(mqr$qr))`` is empty and ``if (is.na(n))`` stops."""
    model.residuals_of("working")
    if model.__class__.__name__ == "bam":
        raise ValueError("argument is of length zero")
    raise ValueError(_QR_LM_STOP)


def _mgcv_qr_chol2inv(model):
    """``chol2inv(qr(model)$qr, qr(model)$rank)`` on an mgcv fit: ``qr.lm``
    stops on a gam; a bam's ``qr`` has no ``qr`` or ``rank``, and
    ``chol2inv(NULL, NULL)`` stops on its size."""
    if model.__class__.__name__ == "bam":
        raise ValueError("'size' argument must be a positive integer")
    raise ValueError(_QR_LM_STOP)


def _mgcv_pear_res(model) -> np.ndarray:
    """``infl$pear.res`` with ``infl`` mgcv's ``influence.gam`` value: the
    hat vector, which ``$`` cannot index, or NULL for a general family,
    whose ``$pear.res`` is NULL and leaves rstandard's and rstudent's
    arithmetic empty."""
    if model.influence() is None:
        return np.empty(0)
    raise TypeError("$ operator is invalid for atomic vectors")


def _sigma_glm(model) -> float:
    """``sigma.glm``: ``sqrt(summary(model)$dispersion)``."""
    return float(np.sqrt(np.float64(model._summary_dispersion())))


def _nan_inf(x: np.ndarray) -> np.ndarray:
    """``res[is.infinite(res)] <- NaN``."""
    x = np.array(x, dtype=float)
    x[np.isinf(x)] = np.nan
    return x


def hatvalues(model):
    """R: ``hatvalues()`` — leverage ``h_ii`` (hat-matrix diagonal)."""
    if model.__class__.__name__ == "gmm":  # mixed model
        return np.asarray(model.hatvalues())
    if _is_lm(model) or _is_glm(model) or _is_mlm(model):
        return model.lm_influence(do_coef=False)["hat"]
    if _is_mgcv(model):  # hatvalues.lm: lm.influence(model)$hat
        _mgcv_lm_influence(model)
    raise TypeError(f"hatvalues(): {model.__class__.__name__} not supported")


def rstandard(model, type=None):
    """R: ``rstandard()`` — internally studentized residuals.

    For ``lm``, ``rstandard.lm``: ``wt.res / (sqrt(1 - hat) * sigma(model))``
    (``type="sd.1"``, the default) or ``wt.res / (1 - hat)``
    (``type="predictive"``), infinite values NaN. For ``glm``,
    ``rstandard.glm``: the Pearson (``type="pearson"``, the default) or
    deviance residuals of ``influence.glm`` over ``sigma(model) * sqrt(1 -
    hat)``, infinite values NaN. ``rstandard.glm`` on an mgcv fit takes
    ``$pear.res`` or ``$dev.res`` off ``influence.gam``'s hat vector, where
    R stops; a general-family fit has no hat and gets an empty vector. A
    GLMM takes lme4's ``rstandard.glmerMod``.
    """
    if model.__class__.__name__ == "gmm":  # mixed model
        return np.asarray(model.rstandard("pearson" if type is None else type))
    if _is_glm(model):
        if type not in (None, "pearson", "deviance"):
            raise ValueError(
                f"rstandard(): type={type!r} not recognized (use 'pearson' or 'deviance')"
            )
        infl = model.influence_glm(do_coef=False)
        res = infl["dev.res"] if type == "deviance" else infl["pear.res"]
        with np.errstate(divide="ignore", invalid="ignore"):
            res = res / (_sigma_glm(model) * np.sqrt(1 - infl["hat"]))
        return _nan_inf(res)
    if _is_lm(model) or _is_mlm(model):
        if type not in (None, "sd.1", "predictive"):
            raise ValueError(
                f"rstandard(): type={type!r} not recognized (use 'sd.1' or 'predictive')"
            )
        infl = model.lm_influence(do_coef=False)
        h = infl["hat"]
        if _is_mlm(model):  # sd = sigma.mlm, one per response
            from .lm_aov_extras import sigma

            h = h[:, None]
            sd = np.sqrt(1 - h) * np.asarray(sigma(model))[None, :]
        else:
            sd = np.sqrt(1 - h) * model._sigma_default()
        with np.errstate(divide="ignore", invalid="ignore"):
            if type == "predictive":
                res = infl["wt.res"] / (1 - h)
            else:
                res = infl["wt.res"] / sd
        return _nan_inf(res)
    if _is_mgcv(model):
        match_arg(type, ("pearson", "deviance"))
        return _mgcv_pear_res(model)
    raise TypeError(f"rstandard(): {model.__class__.__name__} not supported")


def rstudent(model):
    """R: ``rstudent()`` — externally studentized residuals.

    For ``lm``, ``rstudent.lm``: ``wt.res / (sigma_i * sqrt(1 - hat))`` with
    ``lm.influence``'s leave-one-out sigma. For ``glm``, ``rstudent.glm``:
    ``rstandard(type = "pearson")`` at a fixed dispersion, else ``pear.res /
    (sigma_i * sqrt(1 - hat))``; infinite values NaN. On an mgcv fit both
    branches take ``$pear.res`` off ``influence.gam``'s hat vector, where R
    stops; a general-family fit has no hat and gets an empty vector.
    """
    if model.__class__.__name__ == "gmm":  # mixed model
        return np.asarray(model.rstudent())
    if _is_lm(model) or _is_mlm(model):
        infl = model.lm_influence(do_coef=False)
        h = infl["hat"][:, None] if _is_mlm(model) else infl["hat"]
        with np.errstate(divide="ignore", invalid="ignore"):
            res = infl["wt.res"] / (infl["sigma"] * np.sqrt(1 - h))
        return _nan_inf(res)
    if _is_glm(model):
        if not _est_disp(model.family):
            return rstandard(model, type="pearson")
        infl = model.influence_glm(do_coef=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            return infl["pear.res"] / (infl["sigma"] * np.sqrt(1 - infl["hat"]))
    if _is_mgcv(model):
        return _mgcv_pear_res(model)
    raise TypeError(f"rstudent(): {model.__class__.__name__} not supported")


def cooks_distance(model):
    """R: ``cooks.distance()`` — Cook's distance for each observation.

    ``cooks.distance.lm``: ``((res/(outer(1 - hat, sd)))^2 * hat)/p`` with
    the weighted residuals, ``sd = sqrt(deviance/df.residual)`` and ``p``
    the rank. ``cooks.distance.glm``: ``(pear.res/(1 - hat))^2 * hat /
    (dispersion * p)``. Both turn infinite values NaN. mgcv's
    ``cooks.distance.gam`` for a gam or bam (:meth:`hea.models.gam.gam.
    cooks_distance`), and lme4's for a mixed model or its deletion object.
    """
    if model.__class__.__name__ in ("gmm", "Influence"):
        return np.asarray(model.cooks_distance())
    if _is_lm(model) or _is_mlm(model):
        hat = model.lm_influence(do_coef=False)["hat"]
        if _is_mlm(model):  # sd = sqrt(deviance.mlm / df.residual), per response
            res = model._mlm_weighted_residuals()
            hat = hat[:, None]
            dev = np.asarray(model._mlm_deviance())[None, :]
        else:
            res = model._weighted_residuals()
            dev = np.float64(model._deviance())
        with np.errstate(divide="ignore", invalid="ignore"):
            sd = np.sqrt(dev / model.df_residuals)
            x = res / ((1 - hat) * sd)
            out = ((x * x) * hat) / model.rank
        return _nan_inf(out)
    if _is_glm(model):
        infl = model.influence_glm(do_coef=False)
        hat = infl["hat"]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = infl["pear.res"] / (1 - hat)
            out = (x * x) * hat / (np.float64(model._summary_dispersion()) * model.rank)
        return _nan_inf(out)
    if _is_mgcv(model):
        return model.cooks_distance()
    raise TypeError(f"cooks_distance(): {model.__class__.__name__} not supported")


def dffits(model):
    """R: ``dffits()``: ``res * sqrt(hat)/(sigma_i * (1 - hat))`` with the
    weighted residuals and ``lm.influence``'s leave-one-out sigma
    (``dffits.lm``); ``dffits.glm`` puts ``sigma(model)`` in place of
    ``sigma_i`` at a fixed dispersion. Infinite values NaN. On an mgcv fit R
    stops in ``lm.influence``.
    """
    if _is_lm(model) or _is_mlm(model):
        # dffits.lm: res * sqrt(hat)/(sigma * (1 - hat)), res the weighted
        # residuals.
        infl = model.lm_influence(do_coef=False)
        h = infl["hat"]
        if _is_mlm(model):
            h = h[:, None]
            res = model._mlm_weighted_residuals()
        else:
            res = model._weighted_residuals()
        with np.errstate(divide="ignore", invalid="ignore"):
            out = res * np.sqrt(h) / (infl["sigma"] * (1 - h))
        return _nan_inf(out)
    if _is_glm(model):
        # dffits.glm: the leave-one-out sigma only with an estimated
        # dispersion, else sigma(model).
        infl = model.lm_influence(do_coef=False)
        h = infl["hat"]
        res = model._weighted_residuals()
        s = infl["sigma"] if _est_disp(model.family) else _sigma_glm(model)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = res * np.sqrt(h) / (s * (1 - h))
        return _nan_inf(out)
    if _is_mgcv(model):
        _mgcv_lm_influence(model)
    raise TypeError(f"dffits(): {model.__class__.__name__} not supported")


def dfbetas(model):
    """R: ``dfbetas()`` — standardized leave-one-out coefficient changes.

    Returns an ``n × p`` polars DataFrame whose columns are the
    coefficients. ``dfbetas.lm``: ``dfbeta / outer(sigma_i,
    sqrt(diag(chol2inv(qr, rank))))``; ``dfbetas.glm`` at a fixed
    dispersion divides each column by ``sqrt(sigma(model) * diag(xxi))``
    instead. On an mgcv fit R stops in ``qr(model)`` or ``chol2inv``.
    """
    if model.__class__.__name__ == "Influence":  # deletion object
        return model.dfbetas()
    if _is_mlm(model):
        # aperm(dfbeta, c(1, 3, 2)) / outer(sigma, sqrt(diag(xxi)))
        from .._rlinalg import r_chol2inv

        qrm = model._mlm_models[model._response_names[0]]._qr_list()
        xxi = r_chol2inv(qrm["qr"], qrm["rank"])
        infl = model.lm_influence(do_coef=True)
        db = np.transpose(infl["coefficients"], (0, 2, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            return db / (
                infl["sigma"][:, :, None] * np.sqrt(np.diag(xxi))[None, None, :]
            )
    if _is_lm(model) or _is_glm(model):
        # dfbetas.lm: dfbeta / outer(sigma, sqrt(diag(chol2inv(qr, rank))));
        # dfbetas.glm at a fixed dispersion divides each column by
        # sqrt(sigma(model) * diag(xxi)) instead.
        from .._rlinalg import r_chol2inv

        qrm = model._qr_list()
        xxi = r_chol2inv(qrm["qr"], qrm["rank"])
        infl = model.lm_influence(do_coef=True)
        db = infl["coefficients"]
        if _is_glm(model) and not _est_disp(model.family):
            den = np.sqrt(_sigma_glm(model) * np.diag(xxi))[None, :]
        else:
            den = infl["sigma"][:, None] * np.sqrt(np.diag(xxi))[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = db.to_numpy() / den
        return pl.DataFrame({c: out[:, i] for i, c in enumerate(db.columns)})
    if _is_mgcv(model):
        _mgcv_qr_chol2inv(model)
    raise TypeError(f"dfbetas(): {model.__class__.__name__} not supported")


def dfbeta(model):
    """R: ``dfbeta()`` — *unstandardized* leave-one-out coefficient changes.

    Returns an ``n × p`` polars DataFrame; element ``[i, j]`` is
    ``β̂_j − β̂_j(−i)``, the raw change in coefficient ``j`` when observation
    ``i`` is dropped: ``lm.influence``'s ``coefficients`` (``dfbeta.lm``,
    for lm and glm). On an mgcv fit R stops in ``lm.influence``.

    For an :class:`hea.models.gmm.Influence` deletion object, returns lme4's
    ``dfbeta.influence.merMod`` (``β̂[-i] − β̂``, the *deleted minus full*
    convention — opposite sign to ``dfbeta.lm``).
    """
    if model.__class__.__name__ == "Influence":  # deletion object
        return model.dfbeta()
    if _is_lm(model) or _is_glm(model) or _is_mlm(model):
        return model.lm_influence(do_coef=True)["coefficients"]
    if _is_mgcv(model):
        _mgcv_lm_influence(model)
    raise TypeError(f"dfbeta(): {model.__class__.__name__} not supported")


def influence(model, groups=None, **kwargs):
    """R: ``influence()`` / ``lm.influence()`` — deletion diagnostics bundle.

    For a ``gmm`` (mixed model) this is ``influence.merMod``: each observation
    (``groups=None``) or grouping-factor level (``groups="<factor>"``) is
    deleted and the model refit, returning an :class:`hea.models.gmm.Influence`
    object (``.dfbeta()`` / ``.dfbetas()`` / ``.cooks_distance()``).

    For ``lm`` this is ``lm.influence(model, do.coef = TRUE)``
    (:meth:`hea.models.lm.lm.lm_influence`): ``hat``, ``coefficients``,
    ``sigma`` and ``wt.res``. For ``glm``, ``influence.glm``
    (:meth:`hea.models.glm.glm.influence_glm`), which adds ``pear.res`` and
    ``dev.res``.

    For a ``gam`` or ``bam`` this is mgcv's ``influence.gam``, the fit's
    ``hat`` (:meth:`hea.models.gam.gam.influence`).
    """
    if model.__class__.__name__ == "gmm":  # → Influence object
        return model.influence(groups=groups, **kwargs)
    if _is_lm(model) or _is_mlm(model):
        return model.lm_influence(do_coef=True)
    if _is_glm(model):
        return model.influence_glm(do_coef=True)
    if _is_mgcv(model):
        return model.influence()
    raise TypeError(f"influence(): {model.__class__.__name__} not supported")

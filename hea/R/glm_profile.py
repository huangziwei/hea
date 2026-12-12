"""R's ``profile.glm`` (stats ``glm-profile.R``) and ``confint.glm`` /
``confint.profile.glm`` (stats ``confint.R``).

``profile.glm`` profiles the deviance one coefficient at a time: the
coefficient's column moves into the offset at steps of ``del`` standard
errors either side of the estimate, ``glm.fit`` refits the others from the
previous linear predictor, and each step records the signed root of the
deviance increase over the dispersion (or, for ``test = "Rao"``, of the
score statistic). ``confint.profile.glm`` reads the limits off a cubic
spline through that statistic, at the normal quantiles of the level.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from .._rlinalg import r_matprod
from .._rmessage import message
from . import distributions as _dist
from ._shared import match_arg
from .glm_fit import glm_fit
from .vector import approx, spline


class ProfileGlm(dict):
    """``profile.glm``'s value: per coefficient name, a dict holding the
    signed root statistic (key ``"z"``, or ``"tau"`` when the dispersion is
    estimated) and ``"par.vals"``, the coefficients at each step (one row
    each), both sorted by the statistic; ``None`` for an aliased coefficient
    and absent for one not profiled. ``original_fit``, ``summary`` and
    ``test`` are R's attributes."""

    def __init__(self, prof: dict, original_fit, summary, test: str):
        super().__init__(prof)
        self.original_fit = original_fit
        self.summary = summary
        self.test = test

    def confint(self, parm=None, level: float = 0.95, trace: bool = False, test=None):
        """``confint.profile.glm``: see :func:`confint_profile_glm`."""
        return confint_profile_glm(self, parm, level, trace, test)


def _which(which, pnames: list[str]) -> list[int]:
    """``which``/``parm`` as 0-based positions: every coefficient when
    ``None``, names matched against ``pnames``, else 1-based positions."""
    if which is None:
        return list(range(len(pnames)))
    if isinstance(which, (str, int)):
        which = [which]
    out = []
    for w in which:
        if isinstance(w, str):
            if w not in pnames:
                raise ValueError(f"no coefficient named {w!r}")
            out.append(pnames.index(w))
        else:
            out.append(int(w) - 1)
    return out


def profile_glm(
    fitted,
    which=None,
    alpha: float = 0.01,
    maxsteps: int = 10,
    del_: float | None = None,
    trace: bool = False,
    test: str = "LRT",
) -> ProfileGlm:
    """R's ``profile.glm(fitted, which, alpha, maxsteps, del, trace,
    test)``. ``which`` takes names or 1-based positions; ``del_`` (R's
    ``del``) defaults to ``zmax/5``, ``zmax`` being ``sqrt(qchisq(1 -
    alpha, 1))`` for binomial, poisson and ``"Negative Binomial"`` and
    ``sqrt(qf(1 - alpha, 1, n - p))`` for every other family. The response,
    prior weights and offset are the fit's (a two-column binomial
    response's proportions and trials, as ``glm.fit``'s ``initialize`` forms
    them)."""
    from ..models.glm import SummaryGlm

    test = match_arg(test, ("LRT", "Rao"))
    B0 = np.asarray(fitted._bhat_arr, dtype=float)
    pnames = list(fitted.column_names)
    non_a = ~np.isnan(B0)
    p = len(pnames)
    which = _which(which, pnames)
    summ = SummaryGlm(fitted)
    piv = (
        np.asarray(fitted._fit["qr"]["pivot"])[: fitted.rank] - 1 if fitted.rank else []
    )
    std_err = {
        pnames[j]: float(s) for j, s in zip(piv, summ.coefficients[:, 1], strict=True)
    }
    Y = fitted._y_numeric
    n = Y.shape[0]
    O = np.asarray(fitted._offset, dtype=float)
    W = np.asarray(fitted._prior_w, dtype=float)
    original_deviance = float(fitted.deviance)
    dispersion = summ.dispersion
    X = np.asarray(fitted._X, dtype=float)
    fam = fitted.family
    ctl = fitted._control
    if fam.name in ("binomial", "poisson", "Negative Binomial"):
        zmax = math.sqrt(float(_dist.qchisq(1 - alpha, 1)))
        prof_name = "z"
    else:
        zmax = math.sqrt(float(_dist.qf(1 - alpha, 1, n - p)))
        prof_name = "tau"
    if del_ is None:
        del_ = zmax / 5
    prof: dict = {}
    for i in which:
        pi = pnames[i]
        if not non_a[i]:
            prof[pi] = None
            continue
        zi = [0.0]
        pvi = [B0.copy()]
        a = non_a.copy()
        a[i] = False
        Xi = X[:, a]
        for sgn in (-1.0, 1.0):
            if trace:
                message(f"\nParameter: {pi} {'down' if sgn < 0 else 'up'}")
            step = 0
            z = 0.0
            LP = r_matprod(X[:, non_a], B0[non_a].reshape(-1, 1)).ravel() + O
            while True:
                step += 1
                if not (step < maxsteps and abs(z) < zmax):
                    break
                bi = B0[i] + sgn * step * del_ * std_err[pi]
                o = O + X[:, i] * bi
                fm = glm_fit(
                    Xi,
                    Y,
                    family=fam,
                    weights=W,
                    offset=o,
                    etastart=LP,
                    epsilon=ctl["epsilon"],
                    maxit=ctl["maxit"],
                    binom_n=fitted._binom_n,
                )
                cf = np.asarray(fm["coefficients"], dtype=float)
                LP = r_matprod(Xi, cf.reshape(-1, 1)).ravel() + o
                ri = B0.copy()
                ri[a] = cf
                ri[i] = bi
                pvi.append(ri)
                zz = (float(fm["deviance"]) - original_deviance) / dispersion
                if zz > -1e-3:
                    zz = max(zz, 0.0)
                else:
                    raise ValueError(
                        "profiling has found a better solution, so original fit "
                        "had not converged"
                    )
                if test == "Rao":
                    from ..family import Gaussian

                    fml = glm_fit(
                        X,
                        np.asarray(fm["residuals"], dtype=float),
                        family=Gaussian(),
                        weights=np.asarray(fm["weights"], dtype=float),
                        epsilon=ctl["epsilon"],
                        maxit=ctl["maxit"],
                        intercept=False,
                    )
                    zz = (
                        float(fml["null_deviance"]) - float(fml["deviance"])
                    ) / dispersion
                    zz = max(zz, 0.0)
                z = sgn * math.sqrt(zz)
                zi.append(z)
        si = np.argsort(np.asarray(zi), kind="stable")
        prof[pi] = {
            prof_name: np.asarray(zi)[si],
            "par.vals": np.vstack(pvi)[si],
        }
    return ProfileGlm(prof, fitted, summ, test)


def confint_profile_glm(
    object: ProfileGlm, parm=None, level: float = 0.95, trace: bool = False, test=None
) -> pl.DataFrame:
    """R's ``confint.profile.glm``: per profiled coefficient, ``approx`` of
    the parameter values against the statistic of ``spline(par.vals,
    statistic)`` at ``qnorm(c(a, 1 - a))``, ``a = (1 - level)/2``; NA for an
    aliased one. A ``test`` other than the profile's profiles again
    (R's message first). The bound columns are labelled as the glm's other
    intervals."""
    of = object.original_fit
    pnames = list(of.column_names)
    parm = _which(parm, pnames)
    test = object.test if test is None else test
    if test != object.test:
        message(f"Reprofiling for {test} statistic. Waiting...")
        object = profile_glm(
            of,
            which=[k + 1 for k in parm],
            alpha=(1.0 - level) / 4.0,
            trace=trace,
            test=test,
        )
    a = (1 - level) / 2
    cutoff = np.asarray(_dist.qnorm(np.array([a, 1 - a])), dtype=float)
    lo = np.full(len(parm), np.nan)
    hi = np.full(len(parm), np.nan)
    for k, pm in enumerate(parm):
        pro = object.get(pnames[pm])
        if pro is None:
            continue
        stat = next(v for key, v in pro.items() if key != "par.vals")
        pv = pro["par.vals"]
        x = pv[:, pm] if len(pnames) > 1 else pv[:, 0]
        sp = spline(x, stat)
        lo[k], hi[k] = approx(sp["y"], sp["x"], xout=cutoff)["y"]
    alpha = 1 - level
    return pl.DataFrame(
        {
            "coef": [pnames[pm] for pm in parm],
            f"CI[{alpha / 2 * 100}%]": lo,
            f"CI[{100 - alpha / 2 * 100}]%": hi,
        }
    )


def confint_glm(
    object, parm=None, level: float = 0.95, trace: bool = False, test: str = "LRT"
) -> pl.DataFrame:
    """R's ``confint.glm``: "Waiting for profiling to be done...", then
    :func:`profile_glm` of the ``parm`` coefficients at ``alpha = (1 -
    level)/4`` and :func:`confint_profile_glm` of it."""
    test = match_arg(test, ("LRT", "Rao"))
    pnames = list(object.column_names)
    which = [k + 1 for k in _which(parm, pnames)]
    message("Waiting for profiling to be done...")
    prof = profile_glm(
        object, which=which, alpha=(1.0 - level) / 4.0, trace=trace, test=test
    )
    return confint_profile_glm(prof, which, level, trace, test)

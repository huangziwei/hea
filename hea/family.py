"""GLM family + link abstraction — mirrors R's ``family()`` augmented with
mgcv's ``fix.family.{link,var,ls}`` derivative fields.

Each :class:`Family` exposes the variance function ``V(μ)`` and its first
two derivatives, the deviance residuals ``dev_resids``, the saturated
log-likelihood ``ls(y, w, scale)`` (with first/second derivatives wrt
``log scale`` for unknown-scale REML), an ``initialize`` for starting
values, ``validmu``, and the AIC contribution.

Each :class:`Link` exposes ``link(μ)``, ``linkinv(η)``, ``mu_eta(η) =
dμ/dη``, plus second-through-fourth derivatives ``d²g/dμ²``, ``d³g/dμ³``,
``d⁴g/dμ⁴`` (with respect to μ, not η — matching mgcv's ``$d2link``
naming).

For a non-canonical link the PIRLS Newton step uses

    αᵢ = 1 + (yᵢ − μᵢ)·(V'/V + g''·dμ/dη)ᵢ
    wᵢ = αᵢ · (dμᵢ/dηᵢ)² / V(μᵢ)
    zᵢ = ηᵢ + (yᵢ − μᵢ) / ((dμᵢ/dηᵢ) · αᵢ)

so that the converged ``H = X'WX + Sλ`` is the **observed** penalized
Hessian, not the Fisher one. That makes ``∂β̂/∂ρ_k = -exp(ρ_k) H⁻¹ S_k β̂``
valid even for non-canonical links — the same identity that drives the
Gaussian REML derivatives in :mod:`hea.gam`.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import polars as pl
from scipy.special import (
    expit,
    logit,
)
from scipy.special import (
    gamma as _gamma_fn,
)

from ._dispatch import rs_fn as _rs_fn
from ._libm import libm_lgamma
from ._rfma import _mgcv_strict8_dot, _rfma, _rfma_dot, _rfma_vec
from ._rformat import NA_REAL, r_as_character_double, r_format_num
from ._rlinalg import (
    r_backsolve,
    r_chol,
    r_crossprod,
    r_eigen_sym,
    r_matprod,
    r_matprod_safe,
    r_matvec,
    r_may_have_nan_or_inf,
    r_norm,
    r_qr,
    r_qr_coef,
    r_qr_lapack,
    r_qr_qy,
    r_qr_qy_lapack,
    r_qr_R,
    r_rowsums_xvx,
    r_solve,
)
from ._rmath1 import r_asinh, r_cosh, r_exp, r_expm1, r_log1p, r_sinh, r_tanh
from ._rpow import _rpow, _rpow_ew, _rpow_int, r_pmax
from ._rsum import (
    r_all_equal,
    r_colsums,
    r_cumsum,
    r_mean,
    r_rowsums,
    r_rowsums_prod,
    r_sum,
    r_var,
)
from .R import nmath as _nmath
from .R._shared import match_arg
from .R.nmath import (
    _brent_fmin,
    _dbinom_raw,
    _dpois_raw,
    _lgammafn_arr,
    dnorm5_vec,
    pnorm5_vec,
)


def _polygamma(deriv, x):
    """R's ``psigamma(x, deriv)`` (nmath ``dpsifn``, polygamma.c) with
    ``scipy.special.polygamma``'s argument order."""
    return _nmath.psigamma_vec(x, deriv)


def _r_lgamma(x):
    """R's ``lgamma`` (nmath ``lgammafn``), elementwise."""
    a = np.asarray(x, dtype=float)
    out = _lgammafn_arr(np.atleast_1d(a))
    return out.reshape(a.shape) if a.ndim else float(out[0])


def _r_digamma(x):
    """R's ``digamma`` (nmath ``dpsifn``), elementwise."""
    a = np.asarray(x, dtype=float)
    out = _nmath.psigamma_vec(np.atleast_1d(a), 0)
    return out.reshape(a.shape) if a.ndim else float(out[0])


_rs_dbinom_raw = _rs_fn("dbinom_raw")
_rs_dpois_raw = _rs_fn("dpois_raw")
# mgcv coxlpl (coxph.c:141) single-pass risk-set sweeps (deriv 0 → l/lb/lbb,
# deriv 1/2 → +d1H, deriv 3 → d2H); the numpy `_coxlpl` below is the bit-close
# oracle + HEA_NO_RS fallback. None when the extension is absent.
_rs_cox_l = _rs_fn("cox_l")
_rs_cox_lpl0 = _rs_fn("cox_lpl0")
_rs_cox_lpl_d1 = _rs_fn("cox_lpl_d1")
_rs_cox_d2h = _rs_fn("cox_d2h")
# mgcv coxpp (coxph.c:61): the baseline hazard pieces cox.ph's postproc forms
_rs_cox_pp = _rs_fn("cox_pp")


def _dbinom_raw_disp(x, n, p, q, give_log=True):
    """``_dbinom_raw`` via Rust when available, else the pure-Python kernel."""
    if _rs_dbinom_raw is None:
        return _dbinom_raw(x, n, p, q, give_log)
    shape = np.broadcast_shapes(np.shape(x), np.shape(n), np.shape(p), np.shape(q))
    a = [
        np.ascontiguousarray(np.broadcast_to(v, shape), dtype=float).ravel()
        for v in (x, n, p, q)
    ]
    return np.asarray(_rs_dbinom_raw(a[0], a[1], a[2], a[3], give_log)).reshape(shape)


def _dpois_raw_disp(x, lam, give_log=True):
    """``_dpois_raw`` via Rust when available, else the pure-Python kernel."""
    if _rs_dpois_raw is None:
        return _dpois_raw(x, lam, give_log)
    shape = np.broadcast_shapes(np.shape(x), np.shape(lam))
    bx = np.ascontiguousarray(np.broadcast_to(x, shape), dtype=float).ravel()
    bl = np.ascontiguousarray(np.broadcast_to(lam, shape), dtype=float).ravel()
    return np.asarray(_rs_dpois_raw(bx, bl, give_log)).reshape(shape)


class Link:
    """Base class. Subclasses must implement ``link``, ``linkinv``,
    ``mu_eta``, ``d2link``, ``d3link``, ``d4link``."""

    name: str

    def link(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def linkinv(self, eta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def mu_eta(self, eta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def d2link(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def d3link(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def d4link(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def d23link(self, mu: np.ndarray):
        return self.d2link(mu), self.d3link(mu)

    def d234link(self, mu: np.ndarray):
        return self.d2link(mu), self.d3link(mu), self.d4link(mu)

    def valideta(self, eta: np.ndarray) -> bool:
        return True

    def g2g(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__}.g2g() is not implemented; needed for "
            "extended families under this non-identity link."
        )

    def g3g(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__}.g3g() is not implemented; needed for "
            "extended families under this non-identity link (level≥1)."
        )

    def g4g(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__}.g4g() is not implemented; needed for "
            "extended families under this non-identity link (level≥2)."
        )

    def __repr__(self) -> str:
        return self.name


class IdentityLink(Link):
    name = "identity"

    def g2g(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def g3g(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def g4g(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def link(self, mu):
        return np.asarray(mu, dtype=float)

    def linkinv(self, eta):
        return np.asarray(eta, dtype=float)

    def mu_eta(self, eta):
        return np.ones_like(np.asarray(eta, dtype=float))

    def d2link(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d3link(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d4link(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))


class LogLink(Link):
    name = "log"

    def link(self, mu):
        with np.errstate(divide="ignore"):
            return np.log(np.asarray(mu, dtype=float))

    def linkinv(self, eta):
        return np.maximum(r_exp(np.asarray(eta, dtype=float)), np.finfo(float).eps)

    def mu_eta(self, eta):
        return np.maximum(r_exp(np.asarray(eta, dtype=float)), np.finfo(float).eps)

    def d2link(self, mu):
        return -1.0 / _rpow_int(np.asarray(mu, dtype=float), 2)

    def d3link(self, mu):
        return 2.0 / _rpow_int(np.asarray(mu, dtype=float), 3)

    def d4link(self, mu):
        return -6.0 / _rpow_int(np.asarray(mu, dtype=float), 4)

    # log link: g'(μ)=1/μ, g''(μ)=-1/μ², g'''(μ)=2/μ³, g''''(μ)=-6/μ⁴ →
    # g2g=g''/g'²=-1, g3g=g'''/g'³=2, g4g=g''''/g'⁴=-6.
    # mgcv gam.fit3.r:2229-2231.
    def g2g(self, mu):
        return -np.ones_like(np.asarray(mu, dtype=float))

    def g3g(self, mu):
        return 2.0 * np.ones_like(np.asarray(mu, dtype=float))

    def g4g(self, mu):
        return -6.0 * np.ones_like(np.asarray(mu, dtype=float))


class InverseLink(Link):
    name = "inverse"

    def link(self, mu):
        return 1.0 / np.asarray(mu, dtype=float)

    def linkinv(self, eta):
        return 1.0 / np.asarray(eta, dtype=float)

    def mu_eta(self, eta):
        return -1.0 / _rpow_int(np.asarray(eta, dtype=float), 2)

    # R-level ^ = R_pow: ^2/^3/^4 sequential multiplies at |μ|≤11,
    # ^5 always libm pow (arithmetic.c:217-221) — not numpy **.
    def d2link(self, mu):
        return 2.0 / _rpow_int(np.asarray(mu, dtype=float), 3)

    def d3link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mu = mu * mu
        return -6.0 / (mu * mu)

    def d4link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mu2 = mu * mu
        return 24.0 / (mu2 * mu2 * mu)

    # inverse link: g'=-1/μ², g''=2/μ³, g'''=-6/μ⁴, g''''=24/μ⁵ →
    # g2g = g''/g'² = (2/μ³)·μ⁴ = 2μ;  g3g = g'''/g'³ = (-6/μ⁴)·(-μ⁶) = 6μ²;
    # g4g = g''''/g'⁴ = (24/μ⁵)·μ⁸ = 24μ³.
    # mgcv gam.fit3.r:2234-2236.
    def g2g(self, mu):
        return 2.0 * np.asarray(mu, dtype=float)

    def g3g(self, mu):
        return 6.0 * _rpow_int(np.asarray(mu, dtype=float), 2)

    def g4g(self, mu):
        return 24.0 * _rpow_int(np.asarray(mu, dtype=float), 3)

    def valideta(self, eta):
        eta = np.asarray(eta)
        return bool(np.all(eta != 0))


class SqrtLink(Link):
    """``g(μ) = √μ`` — alternate poisson link."""

    name = "sqrt"

    def link(self, mu):
        return np.sqrt(np.asarray(mu, dtype=float))

    def linkinv(self, eta):
        return np.asarray(eta, dtype=float) ** 2

    def mu_eta(self, eta):
        return 2.0 * np.asarray(eta, dtype=float)

    def d2link(self, mu):
        return -0.25 * _rpow(np.asarray(mu, dtype=float), -1.5)

    def d3link(self, mu):
        return 0.375 * _rpow(np.asarray(mu, dtype=float), -2.5)

    def d4link(self, mu):
        return -0.9375 * _rpow(np.asarray(mu, dtype=float), -3.5)

    # fix.family.link's extended-family ratios (gam.fit3.r:2243-2247):
    # g' = ½μ^-½ ⇒ g2g = g″/g′² = -μ^-½, g3g = g‴/g′³ = 3/μ,
    # g4g = g⁗/g′⁴ = -15·μ^-1.5. μ = 0 rows (censored count families'
    # zero counts) give R's silent ±Inf — numpy would warn.
    def g2g(self, mu):
        with np.errstate(divide="ignore"):
            return -_rpow(np.asarray(mu, dtype=float), -0.5)

    def g3g(self, mu):
        with np.errstate(divide="ignore"):
            return 3.0 * _rpow(np.asarray(mu, dtype=float), -1.0)

    def g4g(self, mu):
        with np.errstate(divide="ignore"):
            return -15.0 * _rpow(np.asarray(mu, dtype=float), -1.5)

    def valideta(self, eta):
        eta = np.asarray(eta)
        return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))


class PowerLink(Link):
    """R's ``power(λ)`` link for 0 < λ ≠ 1: ``g(μ) = μ^λ``, named
    ``paste0("mu^", round(λ, 3))``.

    Use the :func:`power` factory, which mirrors R exactly — ``λ ≤ 0``
    returns the log link and ``λ = 1`` the identity, so only genuine
    powers reach this class. ``linkinv``/``mu_eta`` carry R's
    ``.Machine$double.eps`` floor; d2link..d4link are fix.family.link's
    ``"mu^"`` branch (gam.fit3.r:2415-2421), which every family with a
    power link reaches, with ``λ`` as ``power`` stored it.
    """

    def __init__(self, lam: float):
        self.lam = float(lam)
        self.name = "mu^" + r_as_character_double(_nmath.fround(self.lam, 3))

    def link(self, mu):
        return _rpow(np.asarray(mu, dtype=float), self.lam)

    def linkinv(self, eta):
        eps = np.finfo(float).eps
        return np.maximum(_rpow(np.asarray(eta, dtype=float), 1.0 / self.lam), eps)

    def mu_eta(self, eta):
        eps = np.finfo(float).eps
        lam = self.lam
        return np.maximum(
            (1.0 / lam) * _rpow(np.asarray(eta, dtype=float), 1.0 / lam - 1.0), eps
        )

    def d2link(self, mu):
        lam = self.lam
        return (lam * (lam - 1.0)) * _rpow(np.asarray(mu, dtype=float), lam - 2.0)

    def d3link(self, mu):
        lam = self.lam
        return (lam * (lam - 1.0) * (lam - 2.0)) * _rpow(
            np.asarray(mu, dtype=float), lam - 3.0
        )

    def d4link(self, mu):
        lam = self.lam
        return (lam * (lam - 1.0) * (lam - 2.0) * (lam - 3.0)) * _rpow(
            np.asarray(mu, dtype=float), lam - 4.0
        )

    def valideta(self, eta):
        eta = np.asarray(eta)
        return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))


def power(lam: float = 1.0) -> Link:
    """R ``stats::power(lambda)``: the ``μ^λ`` link-glm object.

    Exact R semantics: ``λ ≤ 0`` → the log link, ``λ = 1`` → identity,
    otherwise :class:`PowerLink`. Pass the OBJECT to a family —
    ``quasi(link=power(1/3))`` — exactly as in R (R's ``make.link``
    does not accept a "power(...)" string and neither does hea).
    """
    lam = float(lam)
    if not np.isfinite(lam):
        raise ValueError("invalid argument 'lambda'")
    if lam <= 0.0:
        return LogLink()
    if lam == 1.0:
        return IdentityLink()
    return PowerLink(lam)


class LogitLink(Link):
    """``g(μ) = log(μ/(1-μ))`` — canonical binomial link."""

    name = "logit"

    def link(self, mu):
        # stats C ``logit_link`` (family.c:59-71): ``x_d_omx`` stops at the
        # first value outside [0, 1]; NaN passes through.
        mu = np.asarray(mu, dtype=float)
        bad = (mu < 0.0) | (mu > 1.0)
        if bad.any():
            raise ValueError(
                f"Value {float(mu.ravel()[bad.ravel()][0]):g} out of range (0, 1)"
            )
        return np.log(mu / (1.0 - mu))

    def linkinv(self, eta):
        # stats C ``logit_linkinv`` (family.c:73-90) verbatim:
        # tmp = η<-30 ? eps : (η>30 ? 1/eps : e^η), return tmp/(1+tmp) —
        # the thresholds are what keep PIRLS off μ = 0/1 where
        # V(μ) = μ(1-μ) collapses. exp(η) for η ∈ (30, 710) is finite
        # and unused; beyond that numpy would warn where C silently
        # overflows, so compute it only where selected.
        eta = np.asarray(eta, dtype=float)
        eps = np.finfo(float).eps
        tmp = np.exp(np.where(np.abs(eta) > 30.0, 0.0, eta))
        tmp = np.where(eta < -30.0, eps, np.where(eta > 30.0, 1.0 / eps, tmp))
        return tmp / (1.0 + tmp)

    def mu_eta(self, eta):
        # stats C ``logit_mu_eta`` (family.c:92-108) verbatim:
        # |η|>30 → eps (a hard drop below the true value — R's own
        # guard); else e^η/((1+e^η)·(1+e^η)).
        eta = np.asarray(eta, dtype=float)
        eps = np.finfo(float).eps
        expE = np.exp(np.where(np.abs(eta) > 30.0, 0.0, eta))
        opexp = 1.0 + expE
        return np.where(np.abs(eta) > 30.0, eps, expE / (opexp * opexp))

    # μ-derivative table (fix.family.link's logit rows) and the
    # extended-family ratios (gam.fit3.r:2237-2241): R-level ``^`` is
    # R_pow — sequential multiplies for ^2/^3/^4 at |x| ≤ 11 — not
    # numpy ``**`` (last-ulp drift for ^3/^4).
    def d2link(self, mu):
        mu = np.asarray(mu, dtype=float)
        return 1.0 / _rpow_int(1.0 - mu, 2) - 1.0 / _rpow_int(mu, 2)

    def d3link(self, mu):
        mu = np.asarray(mu, dtype=float)
        return 2.0 / _rpow_int(1.0 - mu, 3) + 2.0 / _rpow_int(mu, 3)

    def d4link(self, mu):
        mu = np.asarray(mu, dtype=float)
        return 6.0 / _rpow_int(1.0 - mu, 4) - 6.0 / _rpow_int(mu, 4)

    def g2g(self, mu):
        mu = np.asarray(mu, dtype=float)
        return _rpow_int(mu, 2) - _rpow_int(1.0 - mu, 2)

    def g3g(self, mu):
        mu = np.asarray(mu, dtype=float)
        return 2.0 * _rpow_int(mu, 3) + 2.0 * _rpow_int(1.0 - mu, 3)

    def g4g(self, mu):
        mu = np.asarray(mu, dtype=float)
        return 6.0 * _rpow_int(mu, 4) - 6.0 * _rpow_int(1.0 - mu, 4)


def _dnorm(x):
    return _nmath.dnorm5_vec(np.asarray(x, dtype=float))


def _qcauchy(p):
    """R's ``qcauchy(p)``, the cauchit link."""
    return _nmath._disp(
        "qcauchy", _nmath.qcauchy, [np.asarray(p, dtype=float), 0.0, 1.0], (True, False)
    )


class ProbitLink(Link):
    """``g(μ) = Φ⁻¹(μ)`` — probit binomial link."""

    name = "probit"

    def link(self, mu):
        return _nmath.qnorm5_vec(np.asarray(mu, dtype=float))

    def linkinv(self, eta):
        eta = np.asarray(eta, dtype=float)
        thresh = -_nmath.qnorm5(np.finfo(float).eps)
        return _nmath.pnorm5_vec(np.clip(eta, -thresh, thresh))

    def mu_eta(self, eta):
        eps = np.finfo(float).eps
        return np.maximum(_dnorm(np.asarray(eta, dtype=float)), eps)

    def d2link(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        d = np.maximum(_dnorm(eta), np.finfo(float).eps)
        return eta / _rpow_int(d, 2)

    def d3link(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        d = np.maximum(_dnorm(eta), np.finfo(float).eps)
        return (1.0 + 2.0 * _rpow_int(eta, 2)) / _rpow_int(d, 3)

    def d4link(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        d = np.maximum(_dnorm(eta), np.finfo(float).eps)
        return (7.0 * eta + 6.0 * _rpow_int(eta, 3)) / _rpow_int(d, 4)

    def d23link(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        d = np.maximum(_dnorm(eta), np.finfo(float).eps)
        return eta / _rpow_int(d, 2), (1.0 + 2.0 * _rpow_int(eta, 2)) / _rpow_int(d, 3)

    def d234link(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        d = np.maximum(_dnorm(eta), np.finfo(float).eps)
        return (
            eta / _rpow_int(d, 2),
            (1.0 + 2.0 * _rpow_int(eta, 2)) / _rpow_int(d, 3),
            (7.0 * eta + 6.0 * _rpow_int(eta, 3)) / _rpow_int(d, 4),
        )

    # extended-family ratios (gam.fit3.r:2249-2266): with η=Φ⁻¹(μ) and
    # g'=1/φ(η), the g″/g'ᵏ ratios collapse to polynomials in η.
    def g2g(self, mu):
        return _nmath.qnorm5_vec(np.asarray(mu, dtype=float))

    def g3g(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        return 1.0 + 2.0 * _rpow_int(eta, 2)

    def g4g(self, mu):
        eta = _nmath.qnorm5_vec(np.asarray(mu, dtype=float))
        return 7.0 * eta + 6.0 * _rpow_int(eta, 3)


class CauchitLink(Link):
    """``g(μ) = tan(π(μ-½))`` — Cauchy-quantile binomial link.

    Heavier-tailed than probit/logit; fits well when a fraction of obs are
    far from the (logit) decision boundary.
    """

    name = "cauchit"

    def link(self, mu):
        return _qcauchy(mu)

    def linkinv(self, eta):
        thresh = -_qcauchy(np.finfo(float).eps)
        eta_c = np.minimum(np.maximum(np.asarray(eta, dtype=float), -thresh), thresh)
        return _nmath._disp("pcauchy", _nmath.pcauchy, [eta_c, 0.0, 1.0], (True, False))

    def mu_eta(self, eta):
        d = _nmath._disp(
            "dcauchy",
            _nmath.dcauchy,
            [np.asarray(eta, dtype=float), 0.0, 1.0],
            (False,),
        )
        return np.maximum(d, np.finfo(float).eps)

    def d2link(self, mu):
        eta = _qcauchy(mu)
        return 2.0 * np.pi * np.pi * eta * (1.0 + eta * eta)

    def d3link(self, mu):
        eta = _qcauchy(mu)
        eta2 = eta * eta
        return 2.0 * np.pi * np.pi * np.pi * (1.0 + 3.0 * eta2) * (1.0 + eta2)

    def d4link(self, mu):
        eta = _qcauchy(mu)
        eta2 = eta * eta
        pi4 = np.pi * np.pi * np.pi * np.pi
        return 2.0 * pi4 * (8.0 * eta + 12.0 * eta2 * eta) * (1.0 + eta2)

    # extended-family ratios (gam.fit3.r:2272-2291), eta = qcauchy(mu)
    def g2g(self, mu):
        eta = _qcauchy(mu)
        return eta / (1.0 + eta * eta)

    def g3g(self, mu):
        eta = _qcauchy(mu)
        eta2 = eta * eta
        return (1.0 + 3.0 * eta2) / _rpow_int(1.0 + eta2, 2)

    def g4g(self, mu):
        eta = _qcauchy(mu)
        eta2 = eta * eta
        return ((8.0 + 12.0 * eta2) / _rpow_int(1.0 + eta2, 2)) * (eta / (1.0 + eta2))


class CloglogLink(Link):
    """``g(μ) = log(-log(1-μ))`` — complementary log-log binomial link."""

    name = "cloglog"

    def link(self, mu):
        return np.log(-np.log(1.0 - np.asarray(mu, dtype=float)))

    def linkinv(self, eta):
        eps = np.finfo(float).eps
        eta = np.asarray(eta, dtype=float)
        return np.clip(-r_expm1(-r_exp(eta)), eps, 1.0 - eps)

    def mu_eta(self, eta):
        eps = np.finfo(float).eps
        eta = np.minimum(np.asarray(eta, dtype=float), 700.0)
        return np.maximum(r_exp(eta) * r_exp(-r_exp(eta)), eps)

    def d2link(self, mu):
        mu = np.asarray(mu, dtype=float)
        l1m = r_log1p(-mu)
        return -1.0 / ((1.0 - mu) ** 2 * l1m) * (1.0 + 1.0 / l1m)

    def d3link(self, mu):
        mu = np.asarray(mu, dtype=float)
        l1m = r_log1p(-mu)
        mu3 = _rpow_int(1.0 - mu, 3)
        return (-2.0 - 3.0 * l1m - 2.0 * _rpow_int(l1m, 2)) / mu3 / _rpow_int(l1m, 3)

    def d4link(self, mu):
        mu = np.asarray(mu, dtype=float)
        l1m = r_log1p(-mu)
        mu4 = _rpow_int(1.0 - mu, 4)
        return (
            (-12.0 - 11.0 * l1m - 6.0 * _rpow_int(l1m, 2) - 6.0 / l1m)
            / mu4
            / _rpow_int(l1m, 3)
        )

    # extended-family ratios (gam.fit3.r:2293-2303), l1m = log1p(−μ):
    # g'=−1/(l1m·(1−μ)) ⇒ g2g=−l1m−1, g3g=l1m(2·l1m+3)+2,
    # g4g=−l1m(l1m(6·l1m+11)+12)−6.
    def g2g(self, mu):
        l1m = r_log1p(-np.asarray(mu, dtype=float))
        return -l1m - 1.0

    def g3g(self, mu):
        l1m = r_log1p(-np.asarray(mu, dtype=float))
        return l1m * (2.0 * l1m + 3.0) + 2.0

    def g4g(self, mu):
        l1m = r_log1p(-np.asarray(mu, dtype=float))
        return -l1m * (l1m * (6.0 * l1m + 11.0) + 12.0) - 6.0


class InverseSquareLink(Link):
    """``g(μ) = 1/μ²`` — canonical inverse-Gaussian link."""

    name = "1/mu^2"

    def link(self, mu):
        return 1.0 / np.asarray(mu, dtype=float) ** 2

    def linkinv(self, eta):
        with np.errstate(invalid="ignore"):
            return 1.0 / np.sqrt(np.asarray(eta, dtype=float))

    def mu_eta(self, eta):
        with np.errstate(invalid="ignore"):
            return -1.0 / (2.0 * _rpow(np.asarray(eta, dtype=float), 1.5))

    def d2link(self, mu):
        return 6.0 * _rpow(np.asarray(mu, dtype=float), -4.0)

    def d3link(self, mu):
        return -24.0 * _rpow(np.asarray(mu, dtype=float), -5.0)

    def d4link(self, mu):
        return 120.0 * _rpow(np.asarray(mu, dtype=float), -6.0)

    def valideta(self, eta):
        eta = np.asarray(eta)
        return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))


class SoftplusLink(Link):
    """``μ = softplus(η) = log(1 + e^η)`` — the smooth-rectifier link.

    Not an mgcv/`make.link` built-in (its variance-function home is the
    transcendental ``V(μ)=1−e^{−μ}``, outside the Morris NEF-QVF families), but
    standard in the neural-GLM literature (Paninski 2004; Pillow et al.) as a
    numerically gentle, concavity-preserving alternative to the canonical log
    link for `Poisson()` point-process / RF models: log-link-like (μ≈e^η) at
    low rates, identity-like (μ≈η) at high rates, so no exponential blow-up.

    ``g(μ) = log(e^μ − 1)`` (μ>0); ``g′(μ) = 1/(1−e^{−μ})``. Writing
    ``u = e^{−μ}``, ``s = 1−u``:

    * ``g″  = −u/s²``            ``g‴  =  u(1+u)/s³``      ``g⁗ = −u(1+4u+u²)/s⁴``
    * ``g2g = g″/g′²  = −u``     ``g3g = g‴/g′³ = u(1+u)`` ``g4g = g⁗/g′⁴ = −u(1+4u+u²)``

    PIRLS handles this as an ordinary non-canonical link (full-Newton inner
    steps); pairing with `Poisson()` forfeits only the canonical-log
    convenience, not global concavity. Use ``s = -expm1(-μ)`` for ``1−u`` so the
    small-μ (log-like) regime keeps full precision.
    """

    name = "softplus"

    def link(self, mu):
        mu = np.maximum(np.asarray(mu, dtype=float), np.finfo(float).eps)
        return np.log(r_expm1(mu))

    def linkinv(self, eta):
        return np.maximum(
            np.logaddexp(0.0, np.asarray(eta, dtype=float)), np.finfo(float).eps
        )

    def mu_eta(self, eta):
        return np.maximum(expit(np.asarray(eta, dtype=float)), np.finfo(float).eps)

    def _u_s(self, mu):
        mu = np.maximum(np.asarray(mu, dtype=float), np.finfo(float).eps)
        u = r_exp(-mu)
        s = -r_expm1(-mu)  # 1 − e^{−μ}, accurate as μ→0⁺
        return u, s

    def d2link(self, mu):
        u, s = self._u_s(mu)
        return -u / s**2

    def d3link(self, mu):
        u, s = self._u_s(mu)
        return u * (1.0 + u) / s**3

    def d4link(self, mu):
        u, s = self._u_s(mu)
        return -u * (1.0 + 4.0 * u + u * u) / s**4

    def g2g(self, mu):
        u, _ = self._u_s(mu)
        return -u

    def g3g(self, mu):
        u, _ = self._u_s(mu)
        return u * (1.0 + u)

    def g4g(self, mu):
        u, _ = self._u_s(mu)
        return -u * (1.0 + 4.0 * u + u * u)


_LINKS = {
    "identity": IdentityLink,
    "log": LogLink,
    "inverse": InverseLink,
    "sqrt": SqrtLink,
    "logit": LogitLink,
    "probit": ProbitLink,
    "cauchit": CauchitLink,
    "cloglog": CloglogLink,
    "1/mu^2": InverseSquareLink,
    "softplus": SoftplusLink,
}


def _resolve_link(link, default: str) -> Link:
    if link is None:
        return _LINKS[default]()
    if isinstance(link, Link):
        return link
    if isinstance(link, str):
        if link not in _LINKS:
            raise ValueError(f"unknown link {link!r}; supported: {list(_LINKS)}")
        return _LINKS[link]()
    name = getattr(link, "__name__", None)
    if name in _LINKS:
        return _LINKS[name]()
    raise ValueError(f"unknown link {link!r}")


def find_null_dev(family: Family, y, eta, offset, weights) -> float:
    """mgcv ``find.null.dev`` (efam.r:98-117): the null deviance of an
    extended family — deviance of the best single-constant model on the
    link scale, found by 1-D ``optimize`` over the constant with mgcv's
    interval-doubling protocol (double the half-width until the minimum
    is interior). Replaces the standard weighted-mean null deviance in
    the extended postprocs (nb efam.r:283, tw efam.r:3239,
    scat efam.r:3742) — for non-canonical-ish links the optimal constant
    is NOT the weighted mean, so the two differ at 1e-3 level.

    ``eta`` is the converged linear predictor INCLUDING the offset
    (mgcv's ``linear.predictors``); the initial constant comes from the
    weighted mean of ``linkinv(eta − offset)``, while the candidate
    models are ``μ = linkinv(γ + offset)``.
    """
    y = np.asarray(y, dtype=float)
    eta = np.asarray(eta, dtype=float)
    offset = np.zeros_like(eta) if offset is None else np.asarray(offset, dtype=float)
    weights = np.asarray(weights, dtype=float)
    link = family.link

    def fnull(gamma: float) -> float:
        mu = link.linkinv(gamma + offset)
        return float(r_sum(family.dev_resids(y, mu, weights)))

    mu0 = link.linkinv(eta - offset)
    mum = float(np.mean(mu0 * weights) / np.mean(weights))
    eta0 = float(link.link(mum))
    deta = abs(eta0) * 0.1 + 1.0  # search interval half width
    tol = float(np.finfo(float).eps) ** 0.25  # optimize's default tol
    while True:
        lo, hi = eta0 - deta, eta0 + deta
        x_min, f_min = _brent_fmin(fnull, lo, hi, tol)
        if lo < x_min < hi:
            return f_min
        deta *= 2.0


def _paste_round(values, digits) -> str:
    """``paste(round(values, digits), collapse = ",")``, as mgcv builds its
    family labels: nmath's ``fround`` (skipped when ``digits`` is ``None``,
    for values already rounded), then R's 15-significant-digit
    ``as.character``."""
    v = np.atleast_1d(np.asarray(values, dtype=float))
    if digits is not None:
        v = _nmath.fround_vec(v, digits)
    return ",".join(r_as_character_double(float(t)) for t in v)


class Family:
    """Base class for GLM families."""

    name: str
    canonical_link_name: str
    scale_known: bool
    # R's ``family$dispersion``: 1 for ``binomial`` and ``poisson``, NA for
    # stats' other families, absent (``None``) for every other package's.
    # ``summary.glm`` and ``logLik.glm`` read it to tell a fixed dispersion
    # from an estimated one.
    dispersion: float | None = None
    n_theta: int = 0
    is_extended: bool = False
    estimate_theta_callback: bool = False

    # mgcv's canonical link for PIRLS's full-Newton/Fisher switch
    # (fix.family.link's table, gam.fit3.r:2316-2323). ``None`` means
    # "same as canonical_link_name" (the table's gaussian/poisson/
    # binomial/Gamma/IG rows). Families outside that table set "none"
    # explicitly — quasi (table fallback :2322), Tweedie
    # (gam.fit3.r:3105), tw (efam.r:3262), scat/nb — so the inner loop
    # never takes the Fisher shortcut whatever the link. Distinct from
    # ``canonical_link_name``, which also resolves the *default* link.
    _newton_canonical: str | None = None

    def __init__(self, link=None):
        self.link = _resolve_link(link, self.canonical_link_name)

    @property
    def is_canonical(self) -> bool:
        canon = self._newton_canonical
        if canon is None:
            canon = self.canonical_link_name
        return self.link.name == canon

    def set_theta(self, values) -> None:
        """Mutate the family's extra parameters from a length-``n_theta``
        array. Default is a no-op (consistent with ``n_theta = 0``);
        :class:`tw` overrides to update ``self.theta`` and ``self.p``.
        """
        if self.n_theta != 0:
            raise NotImplementedError(
                f"{type(self).__name__} declares n_theta={self.n_theta} "
                f"but did not override set_theta()."
            )

    def get_theta(self) -> np.ndarray:
        """Return the current extra parameters as a length-``n_theta`` array.
        Default empty; :class:`tw` returns ``[θ_tw]``."""
        return np.zeros(0)

    def variance(self, mu):
        raise NotImplementedError

    def dvar(self, mu):
        raise NotImplementedError

    def d2var(self, mu):
        raise NotImplementedError

    def d3var(self, mu):
        raise NotImplementedError

    def dev_resids(self, y, mu, wt, theta=None) -> np.ndarray:
        """Per-observation deviance contributions; sum is the deviance D.

        ``theta`` is accepted but ignored for standard exponential
        families. Extended families (``is_extended=True``) read it to
        compute deviance at a probe θ during inner-Newton θ estimation.
        """
        raise NotImplementedError

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        """Mirrors mgcv ``family$Dd``. Returns a dict of derivatives of
        ``-logL`` wrt μ and θ at fixed (y, μ, θ, w):

        * level 0: ``Dmu``, ``Dmu2``, ``EDmu2`` (all length-n).
        * level ≥ 1: + ``Dth``, ``Dmuth``, ``Dmu2th``, ``EDmu2th``,
          ``Dmu3``, ``EDmu3``. ``D*th`` shape ``(n, n_theta)``.
        * level ≥ 2: + ``Dmu4``, ``Dth2``, ``Dmuth2``, ``Dmu2th2``,
          ``Dmu3th``. ``D*th2`` packed column-major upper-triangle of
          shape ``(n, n_theta·(n_theta+1)/2)``.

        Standard families don't implement ``Dd`` — bam's PIRLS path uses
        the Fisher branch for them. Only extended families override.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.Dd() is not implemented; this family "
            "uses the standard-Fisher PIRLS path. Set is_extended=True "
            "and implement Dd() to use the extended-family Newton path."
        )

    def dDeta(self, y, mu, wt, theta, level: int = 0) -> dict:
        """Convert ``Dd`` (μ-space derivatives) to η-space via the link
        chain rule. Mirrors mgcv ``dDeta`` (R/efam.r). For identity link
        it copies ``Dmu → Deta``, ``Dmu2 → Deta2``, ...; for non-identity
        it applies ``Deta = Dmu · μ_η`` etc with the ``g2g``/``g3g``/
        ``g4g`` link curvature terms.

        Returns a dict with at minimum ``Deta``, ``Deta2``, ``EDeta2``
        (level 0). ``Deta.Deta2 = Dmu/(Dmu2·μ_η - Dmu·g2g)`` is the
        Newton-step working-response numerator that bam's PIRLS reads.
        """
        r = self.Dd(y, mu, theta, wt, level=level)
        link = self.link
        if link.name == "identity":
            # Unguarded divisions as in mgcv (gam.fit4.r:17-19): vanishing
            # Dmu2 rows (extreme-z clog) give R's silent Inf/NaN.
            with np.errstate(divide="ignore", invalid="ignore"):
                d = {
                    "Deta": r["Dmu"],
                    "Deta2": r["Dmu2"],
                    "EDeta2": r["EDmu2"],
                    "Deta.Deta2": r["Dmu"] / r["Dmu2"],
                    "Deta.EDeta2": r["Dmu"] / r["EDmu2"],
                }
            if level > 0:
                # θ-derivative keys use R's NULL list-read semantics: a
                # family with no parameters (cpois) emits no D*th at all —
                # propagate the absence as None. Nothing downstream reads
                # them when the θ block is empty (mgcv's nth==0 guard,
                # gam.fit4.r:66-75; hea gates on family.n_theta > 0).
                d.update(
                    {
                        "Dth": r.get("Dth"),
                        "Detath": r.get("Dmuth"),
                        "Deta3": r["Dmu3"],
                        "Deta2th": r.get("Dmu2th"),
                        "EDeta3": r.get("EDmu3"),
                    }
                )
                # EDmu2th is optional (ziP omits it; mgcv's R-NULL list
                # access silently skips it, gam.fit4.r:23) — mirror that.
                if r.get("EDmu2th") is not None:
                    d["EDeta2th"] = r["EDmu2th"]
            if level > 1:
                d.update(
                    {
                        "Deta4": r["Dmu4"],
                        "Dth2": r.get("Dth2"),
                        "Detath2": r.get("Dmuth2"),
                        "Deta2th2": r.get("Dmu2th2"),
                        "Deta3th": r.get("Dmu3th"),
                    }
                )
            return d
        # Non-identity link path. mgcv ``dDeta`` expects ``link.g2g(μ)``,
        # ``g3g``, ``g4g`` to be implemented on the link object. R computes
        # the whole table silently — μ = 0 rows (censored count families)
        # make ±Inf·0 → NaN products that the caller-side ``good`` mask
        # then drops (gam.fit4.r:62) — so keep numpy quiet too.
        ig1 = link.mu_eta(link.link(np.asarray(mu, dtype=float)))
        ig12 = ig1 * ig1

        def _cb(a, v):
            a = np.asarray(a, dtype=float)
            return a * (v[:, None] if a.ndim == 2 else v)

        g2g = link.g2g(mu)
        with np.errstate(invalid="ignore"):
            d = {
                "Deta": r["Dmu"] * ig1,
                "Deta2": r["Dmu2"] * ig12 - r["Dmu"] * g2g * ig1,
                "EDeta2": r["EDmu2"] * ig12,
            }
        # Unguarded divisions, mirroring mgcv gam.fit4.r:39-40: where the
        # denominator vanishes R yields Inf silently, so ignore the FP flag.
        with np.errstate(divide="ignore", invalid="ignore"):
            d["Deta.Deta2"] = r["Dmu"] / (r["Dmu2"] * ig1 - r["Dmu"] * g2g)
            d["Deta.EDeta2"] = r["Dmu"] / (r["EDmu2"] * ig1)
        if level > 0:
            ig13 = ig12 * ig1
            has_th = r.get("Dth") is not None
            d["Dth"] = r.get("Dth")
            g3g = link.g3g(mu)
            with np.errstate(invalid="ignore"):
                d["Detath"] = _cb(r["Dmuth"], ig1) if has_th else None
                d["Deta3"] = (
                    r["Dmu3"] * ig13
                    - 3.0 * r["Dmu2"] * g2g * ig12
                    + r["Dmu"] * (3.0 * (g2g * g2g) - g3g) * ig1
                )
                EDmu3 = r.get("EDmu3")
                if EDmu3 is not None:
                    d["EDeta3"] = EDmu3 * ig13 - 3.0 * r["EDmu2"] * g2g * ig12
                d["Deta2th"] = (
                    _cb(r["Dmu2th"], ig12) - _cb(_cb(r["Dmuth"], g2g), ig1)
                    if has_th
                    else None
                )
                EDmu2th = r.get("EDmu2th")
                if EDmu2th is not None:
                    d["EDeta2th"] = _cb(EDmu2th, ig12)
        if level > 1:
            g4g = link.g4g(mu)
            ig14 = ig12 * ig12
            has_th2 = r.get("Dth2") is not None
            d["Dth2"] = r.get("Dth2")
            with np.errstate(invalid="ignore"):
                d["Deta4"] = (
                    ig14 * r["Dmu4"]
                    - 6.0 * r["Dmu3"] * ig13 * g2g
                    + r["Dmu2"] * (15.0 * (g2g * g2g) - 4.0 * g3g) * ig12
                    - r["Dmu"]
                    * (15.0 * _rpow_int(g2g, 3) - 10.0 * g2g * g3g + g4g)
                    * ig1
                )
                d["Detath2"] = _cb(r["Dmuth2"], ig1) if has_th2 else None
                d["Deta2th2"] = (
                    _cb(r["Dmu2th2"], ig12) - _cb(_cb(r["Dmuth2"], g2g), ig1)
                    if has_th2
                    else None
                )
                d["Deta3th"] = (
                    (
                        _cb(r["Dmu3th"], ig13)
                        - _cb(
                            _cb(3.0 * np.asarray(r["Dmu2th"], dtype=float), g2g), ig12
                        )
                        + _cb(_cb(r["Dmuth"], 3.0 * (g2g * g2g) - g3g), ig1)
                    )
                    if has_th2
                    else None
                )
        return d

    def preinitialize(self, y) -> dict | None:
        """One-shot pre-fit hook. mgcv ``family$preinitialize(y, family)``
        runs once before the first PIRLS iter and may return ``{"Theta":
        ...}`` (initial θ override) and/or ``{"y": ...}`` (transformed
        response). Default: no-op. Extended families with data-dependent
        θ start (Scat: ``c(1.5, log(0.8·sd(y)))``) override.
        """
        return None

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """One-shot post-fit hook — mgcv ``family$postproc(family, y,
        prior.weights, fitted, linear.predictors, offset, intercept)``.
        Extended families return ``{"null_deviance": ...}`` (via
        :func:`find_null_dev`, replacing the standard weighted-mean null
        deviance) and ``{"family_name": ...}`` (the θ-embedding relabel
        mgcv writes into ``family$family`` — "Scaled t(ν,σ)",
        "Negative Binomial(Θ)", "Tweedie(p=…)"). Default: empty dict
        (standard families keep estimate.gam's generics).
        """
        return {}

    def set_ind(self, ind) -> None:
        """Per-chunk row-subset hook for bam's chunked evaluation.

        mgcv's bgam.fit windows two kinds of per-row family state to the
        chunk rows: ``family$setInd(ind)`` (bam.r:1063, NULL-guarded —
        gfam's ``fi`` index) and ``subsety(y, ind)`` (bam.r:1068 — the
        censored families' ``attr(y,"censor")``, which rides the y being
        passed in mgcv but lives on the family in hea). Families carrying
        such state override; ``ind=None`` restores the full view. Default:
        no per-row state — no-op (mgcv's ``is.null(family$setInd)``).
        """
        return

    # ----- qq.gam hooks (mgcv fix.family.qf / fix.family.rd,
    # plots.r:31-91). ``None`` means unavailable: the qq machinery then
    # tries simulation (rd) and finally falls back to a normal QQ plot.
    # Subclasses override with methods qf(p, mu, wt, scale) — the
    # response quantile function — and rd(rng, mu, wt, scale) — random
    # deviates (rng is a numpy Generator; mgcv uses R's global RNG).
    qf = None
    rd = None

    # mgcv residuals.gam dispatches to ``family$residuals(object, type)``
    # when the family supplies one (mgcv.r:3429) — general families
    # (gaulss & co) define their own residuals this way. hea's signature
    # is ``residuals(y, fitted, type)`` (the only pieces mgcv's hooks
    # read off the object). ``None`` means use the standard
    # deviance/pearson/working/response computations.
    residuals = None

    def initialize(self, y, wt) -> np.ndarray:
        """Starting μ̂ for PIRLS. Return a length-n positive (or family-valid)
        vector. Default: y; subclasses override when y can be at the boundary.
        """
        return np.asarray(y, dtype=float).copy()

    def initialize_y(self, y, wt, n=None) -> np.ndarray:
        """The response as R's ``initialize`` leaves it in the fitting
        routine's frame, where the fit then uses it and returns it as
        ``object$y``: unchanged here."""
        return y

    def gam_initialize(self, y, wt, n=None) -> np.ndarray:
        """Starting μ̂ for gam/bam PIRLS — mgcv patches some families'
        ``initialize`` before fitting (``fix.family``, gam.fit3.r:2550),
        making starts valid where glm's would refuse (e.g. gaussian-log
        with y ≤ 0). Default: same as ``initialize``; Gaussian overrides.

        ``n`` is the binomial trials vector from a ``cbind(succ, fail)``
        response (R's initialize keeps it distinct from the prior
        weights); only forwarded when given so ``initialize`` overrides
        without an ``n`` parameter stay valid.
        """
        if n is not None:
            return self.initialize(y, wt, n=n)
        return self.initialize(y, wt)

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(mu)))

    def aic(self, y, mu, dev, wt, n, theta=None) -> float:
        """``-2·loglik + 2·k_overhead``. Returned without smoothing penalty;
        the caller adds ``+2·edf`` (or whatever df rule it uses).

        ``theta`` is accepted but ignored for standard families.
        Extended families read it for the AIC contribution from θ.
        """
        raise NotImplementedError

    def _aic_dev1(self, dev, scale, wt) -> float:
        """The ``dev1`` argument that ``aic(y, μ, dev1, wt, n)`` consumes.
        Mirrors ``gam.fit3.r:848-849``. For unknown-scale non-Gaussian families
        """
        return float(scale) * r_sum(np.asarray(wt, dtype=float))

    def ls(self, y, wt, scale) -> np.ndarray:
        """Saturated log-likelihood at μ=y, plus its 1st/2nd derivative
        wrt ``log φ`` (φ = scale) — used by REML when scale is unknown.

        Returns a length-3 ``(ls0, d_ls/d_log_φ, d²_ls/d_log_φ²)`` array
        summed over observations. mgcv's ``family$ls`` returns ``d/dφ``
        and ``d²/dφ²``; we apply the chain rule internally so the caller
        works directly in the ρ = log φ parametrisation that REML and
        gam.fit3's outer optimiser use. For scale-known families
        (Poisson, binomial) ``d1 = d2 = 0``.
        """
        raise NotImplementedError

    def ls_phi(self, y, wt, scale, n=None):
        """mgcv's ``family$ls`` (fix.family.ls, gam.fit3.r:2497): the
        saturated log-likelihood and its first and second derivatives with
        respect to φ itself, as gam.fit3 combines them. For a family whose
        scale derivatives are zero these are :meth:`ls`'s."""
        return self.ls(y, wt, scale) if n is None else self.ls(y, wt, scale, n=n)

    def __repr__(self) -> str:
        return f"{self.name}(link={self.link.name})"


class Gaussian(Family):
    """``y ~ N(μ, σ²)``; scale σ² is unknown."""

    name = "gaussian"
    canonical_link_name = "identity"
    scale_known = False
    dispersion = math.nan

    def variance(self, mu):
        return np.ones_like(np.asarray(mu, dtype=float))

    def dvar(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d2var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def gam_initialize(self, y, wt):
        # mgcv fix.family (gam.fit3.r:2550-2561): link-aware starting μ̂ so
        # gaussian fits with log/inverse links start inside the valid
        # region (glm's initialize refuses y ≤ 0 under a log link).
        y = np.asarray(y, dtype=float)
        if self.link.name == "inverse":
            return y + (y == 0.0) * np.std(y, ddof=1) * 0.01
        if self.link.name == "log":
            return np.maximum(y, 0.01 * np.std(y, ddof=1))
        return y.copy()

    def qf(self, p, mu, wt, scale):
        sd = np.sqrt(scale / np.asarray(wt, dtype=float))
        return _nmath.qnorm5_vec(p, mu, sd, True, False)

    def rd(self, rng, mu, wt, scale):
        return rng.normal(mu, np.sqrt(scale / np.asarray(wt, dtype=float)))

    def dev_resids(self, y, mu, wt, theta=None):
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        return wt * (y - mu) ** 2

    def aic(self, y, mu, dev, wt, n, theta=None):
        wt = np.asarray(wt, dtype=float)
        nobs = float(np.asarray(y).shape[0])
        sigma2 = dev / nobs
        with np.errstate(divide="ignore"):
            log_wt_sum = r_sum(np.log(wt))
        return nobs * (np.log(2.0 * np.pi * sigma2) + 1.0) + 2.0 - log_wt_sum

    def _aic_dev1(self, dev, scale, wt):
        # Gaussian MLE σ² = dev/n is closed-form, so mgcv passes dev directly
        # (gam.fit3.r:848). Caller's `dev` is the family deviance = RSS for
        # Gaussian. n_eff = Σwt and dev/n_eff = MLE σ².
        return float(dev)

    def ls(self, y, wt, scale):
        wt = np.asarray(wt, dtype=float)
        good = wt > 0
        nobs = int(np.sum(good))
        ls0 = (
            -nobs * math.log(2.0 * math.pi * scale) / 2.0
            + r_sum(np.log(wt[good])) / 2.0
        )
        return np.array([ls0, -0.5 * nobs, 0.0], dtype=float)

    def ls_phi(self, y, wt, scale, n=None):
        nobs = int(np.sum(np.asarray(wt, dtype=float) > 0))
        ls0 = self.ls(y, wt, scale)[0]
        return np.array(
            [ls0, -nobs / (2.0 * scale), nobs / (2.0 * scale * scale)], dtype=float
        )


class Gamma(Family):
    """``y ~ Gamma(shape=1/φ, scale=μ·φ)``; mean μ, variance φ·μ²."""

    name = "Gamma"
    canonical_link_name = "inverse"
    scale_known = False
    dispersion = math.nan

    def variance(self, mu):
        mu = np.asarray(mu, dtype=float)
        return mu * mu

    def dvar(self, mu):
        mu = np.asarray(mu, dtype=float)
        return 2.0 * mu

    def d2var(self, mu):
        return np.full_like(np.asarray(mu, dtype=float), 2.0)

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def dev_resids(self, y, mu, wt, theta=None):
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        ratio = np.where(y == 0, 1.0, y / mu)
        return -2.0 * wt * (np.log(ratio) - (y - mu) / mu)

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(y <= 0):
            raise ValueError("Gamma family requires strictly positive responses")
        return y.copy()

    def validmu(self, mu):
        mu = np.asarray(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))

    def aic(self, y, mu, dev, wt, n, theta=None):
        wt = np.asarray(wt, dtype=float)
        n_eff = r_sum(wt)
        disp = dev / n_eff
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = _nmath._disp(
                "dgamma",
                _nmath.dgamma,
                [y, 1.0 / disp, np.asarray(mu, dtype=float) * disp],
                (True,),
            )
        return -2.0 * r_sum(logp * wt) + 2.0

    def ls_phi(self, y, wt, scale, n=None):
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        good = wt > 0
        y = y[good]
        w = wt[good]
        sw = scale / w  # per-obs scale
        usw, inv = np.unique(sw, return_inverse=True)
        isw = 1.0 / usw
        lsw = np.log(usw)
        u_lg = _lgammafn_arr(isw)
        u_dg = _nmath.psigamma_vec(isw, 0)
        u_tg = _nmath.psigamma_vec(isw, 1)
        k1 = (-u_lg - lsw / usw - isw)[inv]
        ls0 = r_sum(k1 - np.log(y))
        k2 = ((u_dg + lsw) / (usw * usw))[inv]
        d1_phi = r_sum(k2 / w)
        k3 = ((-u_tg / usw + (1.0 - 2.0 * lsw - 2.0 * u_dg)) / _rpow(usw, 3.0))[inv]
        d2_phi = r_sum(k3 / (w * w))
        return np.array([ls0, d1_phi, d2_phi], dtype=float)

    def ls(self, y, wt, scale):
        ls0, d1_phi, d2_phi = self.ls_phi(y, wt, scale)
        d1 = scale * d1_phi
        d2 = scale * d1_phi + scale * scale * d2_phi
        return np.array([ls0, d1, d2], dtype=float)

    def qf(self, p, mu, wt, scale):
        sc = np.asarray(mu, dtype=float) * scale
        return _nmath._disp(
            "qgamma", _nmath.qgamma, [p, 1.0 / scale, sc], (True, False)
        )

    def rd(self, rng, mu, wt, scale):
        mu = np.asarray(mu, dtype=float)
        return rng.gamma(shape=1.0 / scale, scale=mu * scale)


class Poisson(Family):
    """``y ~ Poisson(μ)``; mean = variance = μ; scale fixed at 1."""

    name = "poisson"
    canonical_link_name = "log"
    scale_known = True
    dispersion = 1.0

    def variance(self, mu):
        return np.asarray(mu, dtype=float).copy()

    def dvar(self, mu):
        return np.ones_like(np.asarray(mu, dtype=float))

    def d2var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def dev_resids(self, y, mu, wt, theta=None):
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        positive = y > 0
        ratio = np.where(positive, y / np.where(positive, mu, 1.0), 1.0)
        # a negative mu (an identity link) makes log(y/mu) NaN, silently as
        # in R's C
        with np.errstate(invalid="ignore", divide="ignore"):
            logr = np.log(ratio)
        contrib = np.where(positive, wt * (y * logr - (y - mu)), wt * mu)
        return 2.0 * contrib

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the 'Poisson' family")
        return y + 0.1

    def validmu(self, mu):
        mu = np.asarray(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))

    def aic(self, y, mu, dev, wt, n, theta=None):
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        logp = _dpois_raw_disp(y, mu, True)
        return -2.0 * float(np.cumsum(logp * wt)[-1])

    def ls(self, y, wt, scale):
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = _nmath._disp("dpois", _nmath.dpois, [y, y], (True,))
        ls0 = r_sum(logp * wt)
        return np.array([ls0, 0.0, 0.0], dtype=float)

    def qf(self, p, mu, wt, scale):
        return _nmath._disp(
            "qpois", _nmath.qpois, [p, np.asarray(mu, dtype=float)], (True, False)
        )

    def rd(self, rng, mu, wt, scale):
        return rng.poisson(np.asarray(mu, dtype=float)).astype(float)


class Binomial(Family):
    """``y·m ~ Binomial(m, μ)``; ``y`` is the success proportion in [0,1],
    ``wt`` is the binomial size ``m`` (= 1 for Bernoulli).

    The cbind(success, failure) response form is handled by the *model*
    front ends (``gam``, ``glm``), which convert it to (proportion,
    weights·trials) before fitting — R's binomial ``initialize`` does the
    same. The trials vector ``n`` stays distinct from the prior weights
    in ``aic``/``ls``/``initialize`` (R keeps them separate whenever the
    caller also supplies its own ``weights=``); when ``n`` is omitted,
    the prior weights play both roles exactly as before.
    """

    name = "binomial"
    canonical_link_name = "logit"
    scale_known = True
    dispersion = 1.0

    def variance(self, mu):
        mu = np.asarray(mu, dtype=float)
        return mu * (1.0 - mu)

    def dvar(self, mu):
        return 1.0 - 2.0 * np.asarray(mu, dtype=float)

    def d2var(self, mu):
        return np.full_like(np.asarray(mu, dtype=float), -2.0)

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def dev_resids(self, y, mu, wt, theta=None):
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)

        def yly(a, b):
            pos = a > 0
            safe_a = np.where(pos, a, 1.0)
            safe_b = np.where(pos, b, 1.0)
            return np.where(pos, a * np.log(safe_a / safe_b), 0.0)

        return 2.0 * wt * (yly(y, mu) + yly(1.0 - y, 1.0 - mu))

    def initialize_y(self, y, wt, n=None):
        """``binomInitialize``'s ``y[weights == 0] <- 0`` for a response
        vector, or ``y[n == 0] <- 0`` for a two-column one (``y`` its
        proportions, ``n`` its trials)."""
        y = np.array(y, dtype=float)
        y[np.asarray(wt if n is None else n) == 0] = 0.0
        return y

    def initialize(self, y, wt, n=None, warn_non_integer=True):
        y = self.initialize_y(y, wt, n)
        wt = np.asarray(wt, dtype=float)
        if n is not None:
            n = np.asarray(n, dtype=float)
            return (n * y + 0.5) / (n + 1.0)
        if np.any(y < 0) or np.any(y > 1):
            raise ValueError("y values must be 0 <= y <= 1")
        if warn_non_integer:
            m = wt * y
            if np.any(np.abs(m - np.rint(m)) > 0.001):
                import warnings as _w

                _w.warn("non-integer #successes in a binomial glm!", stacklevel=2)
        return (wt * y + 0.5) / (wt + 1.0)

    def validmu(self, mu):
        mu = np.asarray(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0) and np.all(mu < 1))

    def aic(self, y, mu, dev, wt, n, theta=None):
        # binomial()$aic (family.R): m the trials when any exceeds 1, else
        # the weights; -2*sum(ifelse(m > 0, wt/m, 0) * dbinom(round(m*y),
        # round(m), mu, log = TRUE)). ``n`` is the trials only as a vector
        # matching ``y``; callers that pass the observation count have none.
        from .R.distributions import dbinom

        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        n_arr = None if n is None else np.asarray(n, dtype=float)
        trials = n_arr is not None and n_arr.ndim == 1 and n_arr.shape == y.shape
        m = n_arr if trials and np.any(n_arr > 1.0) else wt
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(np.isnan(m), np.nan, np.where(m > 0, wt / m, 0.0))
        logp = np.asarray(dbinom(np.rint(m * y), np.rint(m), mu, log=True))
        return -2.0 * r_sum(weight * logp)

    def ls(self, y, wt, scale, n=None):
        # mgcv: ls = -binomial$aic(y, n, y, w, 0) / 2; scale-known.
        # ``n`` (trials, cbind responses) flows into the aic exactly as in
        # fix.family.ls (gam.fit3.r:2516) — None keeps the wt-only path.
        ls0 = -0.5 * self.aic(y, y, 0.0, wt, n)
        return np.array([ls0, 0.0, 0.0], dtype=float)

    def qf(self, p, mu, wt, scale):
        wt = np.asarray(wt, dtype=float)
        if not np.allclose(wt, np.ceil(wt)):
            wt = np.ceil(wt)
            import warnings as _w

            _w.warn(
                "non-integer binomial denominator: quantiles incorrect", stacklevel=2
            )
        q = _nmath._disp(
            "qbinom", _nmath.qbinom, [p, wt, np.asarray(mu, dtype=float)], (True, False)
        )
        return q / (wt + (wt == 0))

    def rd(self, rng, mu, wt, scale):
        wt = np.asarray(wt, dtype=float)
        d = rng.binomial(np.rint(wt).astype(np.int64), np.asarray(mu, dtype=float))
        return d / (wt + (wt == 0))


class InverseGaussian(Family):
    """``y ~ IG(μ, φ)``; mean μ, variance φ·μ³; scale φ unknown."""

    name = "inverse.gaussian"
    canonical_link_name = "1/mu^2"
    scale_known = False
    dispersion = math.nan

    def variance(self, mu):
        return _rpow_int(mu, 3)

    def dvar(self, mu):
        # fix.family.var: 3*mu^2
        mu = np.asarray(mu, dtype=float)
        return 3.0 * (mu * mu)

    def d2var(self, mu):
        return 6.0 * np.asarray(mu, dtype=float)

    def d3var(self, mu):
        return np.full_like(np.asarray(mu, dtype=float), 6.0)

    def dev_resids(self, y, mu, wt, theta=None):
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        return wt * (y - mu) ** 2 / (y * (mu * mu))

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(y <= 0):
            raise ValueError(
                "positive values only are allowed for the 'inverse.gaussian' family"
            )
        return y.copy()

    def validmu(self, mu):
        return bool(np.all(np.isfinite(np.asarray(mu, dtype=float))))

    def aic(self, y, mu, dev, wt, n, theta=None):
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        sw = r_sum(wt)
        return (
            sw * (1.0 + np.log(dev / sw * 2.0 * np.pi))
            + 3.0 * r_sum(np.log(y) * wt)
            + 2.0
        )

    def ls(self, y, wt, scale):
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        good = wt > 0
        nobs = int(np.sum(good))
        ls0 = (
            -r_sum(np.log(2.0 * np.pi * scale * _rpow(y[good], 3.0))) / 2.0
            + r_sum(np.log(wt[good])) / 2.0
        )
        return np.array([ls0, -0.5 * nobs, 0.0], dtype=float)

    def ls_phi(self, y, wt, scale, n=None):
        nobs = int(np.sum(np.asarray(wt, dtype=float) > 0))
        ls0 = self.ls(y, wt, scale)[0]
        return np.array(
            [ls0, -nobs / (2.0 * scale), nobs / (2.0 * scale * scale)], dtype=float
        )

    def rd(self, rng, mu, wt, scale):
        mu = np.asarray(mu, dtype=float)
        n = mu.shape[0]
        y = np.asarray(rng.normal(size=n)) ** 2
        mys = mu * scale * y
        x = np.empty(n)
        big = mys < np.finfo(float).eps ** -0.5
        x[big] = mu[big] * (
            1.0 + 0.5 * (mys[big] - np.sqrt(4.0 * mys[big] + mys[big] ** 2))
        )
        x[~big] = mu[~big] / mys[~big]
        swap = np.asarray(rng.uniform(size=n)) > mu / (mu + x)
        x[swap] = mu[swap] ** 2 / x[swap]
        return x


_QUASI_VARIANCE_FAMILIES = {
    "constant": Gaussian,  # V(μ) = 1
    "mu": Poisson,  # V(μ) = μ
    "mu^2": Gamma,  # V(μ) = μ²
    "mu^3": InverseGaussian,  # V(μ) = μ³
    "mu(1-mu)": Binomial,  # V(μ) = μ(1-μ)
}


class Quasi(Family):
    """R's ``quasi(link, variance)``: pure quasi-likelihood.

    The mean–variance relation is set by ``variance=`` (one of
    ``"constant"``, ``"mu"``, ``"mu^2"``, ``"mu^3"``, ``"mu(1-mu)"``).
    Dispersion is always estimated from the Pearson χ²/df_resid; there is
    no proper likelihood, so ``aic`` and ``ls`` return NaN — Wald inference
    uses the t-distribution because the scale is unknown.

    The variance functions are those of the matching parametric families,
    and so are the deviances except for ``"mu^2"``, whose quasi deviance
    takes ``log(y)`` as 0 at ``y = 0`` and is floored at 0. ``initialize``
    and ``validmu`` are quasi's own: ``mustart = y`` (constant), ``y``
    clamped to [0.001, 0.999] (``"mu(1-mu)"``), else ``y + 0.1 * (y == 0)``;
    any mean for the constant variance, means in (0, 1) for ``"mu(1-mu)"``,
    positive means otherwise.
    """

    name = "quasi"
    canonical_link_name = "identity"  # R's quasi() default, regardless of variance
    scale_known = False
    dispersion = math.nan
    # fix.family.link's table fallback (gam.fit3.r:2322): plain quasi →
    # "none"; quasipoisson/quasibinomial override with log/logit.
    _newton_canonical = "none"

    def __init__(self, link=None, variance: str = "constant"):
        if variance not in _QUASI_VARIANCE_FAMILIES:
            raise ValueError(
                f"quasi(): variance must be one of {list(_QUASI_VARIANCE_FAMILIES)}; "
                f"got {variance!r}"
            )
        self.variance_name = variance
        self._shadow = _QUASI_VARIANCE_FAMILIES[variance]()
        super().__init__(link=link)

    def variance(self, mu):
        return self._shadow.variance(mu)

    def dvar(self, mu):
        return self._shadow.dvar(mu)

    def d2var(self, mu):
        return self._shadow.d2var(mu)

    def d3var(self, mu):
        return self._shadow.d3var(mu)

    def dev_resids(self, y, mu, wt, theta=None):
        if self.variance_name == "mu^2":
            y = np.asarray(y, dtype=float)
            mu = np.asarray(mu, dtype=float)
            wt = np.asarray(wt, dtype=float)
            r = -2.0 * wt * (np.log(np.where(y == 0, 1.0, y) / mu) - (y - mu) / mu)
            return np.maximum(r, 0.0)
        return self._shadow.dev_resids(y, mu, wt)

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if self.variance_name == "constant":
            return y.copy()
        if self.variance_name == "mu(1-mu)":
            if np.any(y < 0) or np.any(y > 1):
                raise ValueError(
                    "y values must be 0 <= y <= 1 for quasi(variance='mu(1-mu)')"
                )
            return np.maximum(0.001, np.minimum(0.999, y))
        return y + 0.1 * (y == 0)

    def validmu(self, mu):
        mu = np.asarray(mu, dtype=float)
        if self.variance_name == "constant":
            return True
        if self.variance_name == "mu(1-mu)":
            return bool(np.all(mu > 0) and np.all(mu < 1))
        return bool(np.all(mu > 0))

    def aic(self, y, mu, dev, wt, n, theta=None):
        # quasi()$aic is ``function(y, n, mu, wt, dev) NA``
        return NA_REAL

    def ls(self, y, wt, scale, n=None):
        # ``n`` (trials, quasibinomial cbind responses) accepted and
        # ignored — mgcv's quasi ls(y,w,n,scale) never reads it.
        # Extended quasi-likelihood saturated piece (Nelder & Pregibon 1987;
        # McCullagh & Nelder 1989, §9.6). mgcv's ``quasi$ls`` drops both the
        # log(2π) and log V(y) constants — neither depends on φ or ρ, so they
        # don't affect REML's argmin; dropping log V(y) also sidesteps log 0
        # when y is at the support boundary (e.g. count zeros under
        # variance='mu'). What's left is the Gaussian φ-shape:
        #
        #     ls0 = -n_obs/2 · log φ + ½·Σ_{w>0} log w
        #     d/dφ ls = -n_obs/(2φ),  d²/dφ² ls = n_obs/(2φ²)
        #
        # Chain-ruled to log φ (hea's convention):
        #     d/dlog φ  = -n_obs/2
        #     d²/dlog φ² = -n_obs/2 + n_obs/2 = 0
        wt = np.asarray(wt, dtype=float)
        good = wt > 0
        nobs = int(np.sum(good))
        ls0 = -nobs * math.log(scale) / 2.0 + r_sum(np.log(wt[good])) / 2.0
        return np.array([ls0, -0.5 * nobs, 0.0], dtype=float)

    def ls_phi(self, y, wt, scale, n=None):
        nobs = int(np.sum(np.asarray(wt, dtype=float) > 0))
        ls0 = self.ls(y, wt, scale)[0]
        return np.array(
            [ls0, -nobs / (2.0 * scale), nobs / (2.0 * scale * scale)], dtype=float
        )

    def __repr__(self) -> str:
        return f"quasi(link={self.link.name}, variance={self.variance_name!r})"


class QuasiPoisson(Quasi):
    """R's ``quasipoisson(link="log")``: Poisson variance/deviance with
    estimated dispersion (no likelihood — AIC/logLik are NaN, EQL ls).

    Differs from ``Quasi(variance="mu")`` exactly where R differs:
    default link log, poisson's ``initialize`` (μ₀ = y + 0.1 with the
    negative-y check), canonical log for the Newton/Fisher switch
    (gam.fit3.r:2318), and the family name printers show.
    """

    name = "quasipoisson"
    canonical_link_name = "log"
    _newton_canonical = "log"

    def __init__(self, link=None):
        super().__init__(link=link, variance="mu")

    def initialize(self, y, wt):
        return self._shadow.initialize(y, wt)

    __repr__ = Family.__repr__


class QuasiBinomial(Quasi):
    """R's ``quasibinomial(link="logit")``: binomial variance/deviance
    with estimated dispersion (no likelihood — AIC/logLik are NaN).

    Shares binomial's ``initialize`` verbatim — the proportion-smoothing
    mustart and the ``cbind(succ, fail)`` trials form (which warns on
    non-integer counts, like R) — unlike ``Quasi(variance="mu(1-mu)")``'s
    clip-style start. Canonical logit (gam.fit3.r:2319).
    """

    name = "quasibinomial"
    canonical_link_name = "logit"
    _newton_canonical = "logit"

    def __init__(self, link=None):
        super().__init__(link=link, variance="mu(1-mu)")

    def initialize(self, y, wt, n=None):
        return self._shadow.initialize(y, wt, n=n, warn_non_integer=False)

    def initialize_y(self, y, wt, n=None):
        return self._shadow.initialize_y(y, wt, n)

    __repr__ = Family.__repr__


# mgcv passes eps = .Machine$double.eps^2 to C_tweedious (gam.fit3.r:2944)
_TWEEDIOUS_EPS = float(np.finfo(float).eps) ** 2


def _tw_p_th(th, a, b):
    """``p`` and its first two derivatives in ``th`` as mgcv's C
    ``tweedious``/``tweedious2`` compute them (misc.c:209-222), fused as
    compiled."""
    if th > 0:
        exp_th = math.exp(-th)
        x = 1.0 + exp_th
        p = _rfma(a, exp_th, b) / x
        x1 = x * x
        bma = exp_th * (b - a)
        return p, bma / x1, _rfma(a - b, exp_th, exp_th * bma) / (x * x1)
    exp_th = math.exp(th)
    x = exp_th + 1.0
    p = _rfma(b, exp_th, a) / x
    x1 = x * x
    bma = exp_th * (b - a)
    return p, bma / x1, _rfma((a - b) * exp_th, exp_th, bma) / (x * x1)


def _tw_bases(p, rho):
    """The parts of ``log W_j`` and its derivatives that are a multiple of
    ``j`` (misc.c:229-232): ``(onep, onep2, alpha, w_base, wp_base,
    wp2_base)``."""
    onep = 1.0 - p
    onep2 = onep * onep
    twop = 2.0 - p
    alpha = twop / onep
    w_base = _rfma(alpha, math.log(-onep), rho / onep) - math.log(twop)
    lr = math.log(-onep) + rho
    wp_base = lr / onep2 - alpha / onep + 1.0 / twop
    wp2_base = (
        (lr + lr) / (onep2 * onep)
        - _rfma(alpha, 3.0, -2.0) / onep2
        + 1.0 / (twop * twop)
    )
    return onep, onep2, alpha, w_base, wp_base, wp2_base


def _tw_jterms(j, bases):
    """``tweedious``'s buffered terms for ``j`` (misc.c:285-293): ``(wb,
    wb1, wp1, wp2, wpp)``, with libm ``lgamma`` and R's digamma/trigamma."""
    onep, onep2, alpha, w_base, wp_base, wp2_base = bases
    jf = float(j)
    nja = float(-j) * alpha
    wb = _rfma(jf, w_base, -libm_lgamma(jf + 1.0)) - libm_lgamma(nja)
    xx = jf / onep2
    x = xx * _psi_scalar(nja, 0)
    wp1 = _rfma(jf, wp_base, x)
    xx2 = _psi_scalar(nja, 1) * xx * xx
    wp2 = _rfma(jf, wp2_base, (x + x) / onep) - xx2
    return wb, float(-j) / onep, wp1, wp2, jf / onep2


def _psi_scalar(x, deriv):
    return float(_nmath.psigamma5(float(x), deriv))


class _TwSums:
    """The six sums of a ``tweedious`` sweep, each term fused as compiled
    (misc.c:331-352)."""

    __slots__ = ("dwpp", "w1i", "w2i", "wd_w2d2w", "wdlogwdp", "wi")

    def __init__(self):
        self.wi = self.w1i = self.w2i = 0.0
        self.wdlogwdp = self.wd_w2d2w = self.dwpp = 0.0

    def add(self, j, wj, wmax, w1j, wp1, wp2, wpp, logy1p2, logy1p3, d1, d2, onep):
        jf = float(j)
        wp1j0 = _rfma(-jf, logy1p2, wp1)
        wp2j0 = _rfma(-float(2 * j), logy1p3, wp2)
        wp2j = _rfma(wp1j0, d2, wp2j0 * d1 * d1)
        wp1j = wp1j0 * d1
        wppj = wpp * d1
        ws = math.exp(wj - wmax)
        self.wi += ws
        self.w1i = _rfma(ws, w1j, self.w1i)
        self.w2i = _rfma(ws * w1j, w1j, self.w2i)
        self.wdlogwdp += ws * wp1j
        self.wd_w2d2w += ws * _rfma(wp1j, wp1j, wp2j)
        self.dwpp += ws * (wp1j * jf / onep + wppj)

    def finish(self, wmax, row):
        """The final transformations (misc.c:498-503), fused as compiled."""
        a1 = self.w1i / self.wi
        a2 = self.wdlogwdp / self.wi
        row[0] = wmax + math.log(self.wi)
        row[1] = -self.w1i / self.wi
        row[2] = _rfma(-a1, a1, self.w2i / self.wi)
        row[3] = a2
        row[4] = _rfma(-a2, a2, self.wd_w2d2w / self.wi)
        row[5] = _rfma(a1, a2, self.dwpp / self.wi)


# mgcv's limit on the length of one series (jal_lim, misc.c)
_TW_JAL_LIM = 50_000_000


def _tw_jmax(yi, twop, phi):
    x = math.pow(yi, twop) / (phi * twop)
    jm = math.floor(x)
    if x - jm > 0.5 or jm < 1:
        jm += 1
    return int(jm), x


def _tweedious_work_scalar_py(y, th, rho, a, b, eps=_TWEEDIOUS_EPS):
    """mgcv C ``tweedious`` (misc.c:170-510) at one ``(th, rho)``: the
    columns ``[w, w1, w2, w1p, w2p, w2pp]`` for each ``y > 0`` and mgcv's
    returned ``eps`` (``-1`` series too long, ``-2`` index overflow, rows
    from that one on left at 0)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    out = np.zeros((n, 6))
    if n == 0:
        return out, eps
    phi = math.exp(rho)
    p, d1, d2 = _tw_p_th(th, a, b)
    log_eps = math.log(eps)
    bases = _tw_bases(p, rho)
    onep, onep2, alpha = bases[0], bases[1], bases[2]
    twop = 2.0 - p
    ymax = ymin = float(y[0])
    for yi in y[1:]:
        if yi > ymax:
            ymax = float(yi)
        elif yi < ymin:
            ymin = float(yi)
    j_lo = max(math.floor(math.pow(ymin, twop) / (phi * twop)), 1)
    j_hi = max(math.ceil(math.pow(ymax, twop) / (phi * twop)), j_lo)
    j0 = max(j_lo - 1000, 1)
    cache: dict[int, tuple] = {}

    def term(j):
        t = cache.get(j)
        if t is None:
            t = cache[j] = _tw_jterms(j, bases)
        return t

    eps_out = eps
    for i in range(n):
        yi = float(y[i])
        jm, x = _tw_jmax(yi, twop, phi)
        if abs(jm - x) > 1.0:
            eps_out = -2.0
            break
        ly = math.log(yi)
        alogy = alpha * ly
        logy1p2 = ly / onep2
        logy1p3 = logy1p2 / onep
        jalogy = jm * alogy
        jm = min(max(jm, j_lo), j_hi)
        wmax = term(jm)[0] - jalogy
        wmin = wmax + log_eps
        sums = _TwSums()
        j = jm
        while True:
            wb, wb1, wp1, wp2, wpp = term(j)
            wj = wb - j * alogy
            sums.add(j, wj, wmax, wb1, wp1, wp2, wpp, logy1p2, logy1p3, d1, d2, onep)
            if wj < wmin:
                break
            j += 1
            if j - j0 >= _TW_JAL_LIM:
                eps_out = -1.0
                break
        j = jm - 1
        while j >= 1:
            wb, wb1, wp1, wp2, wpp = term(j)
            wj = wb - j * alogy
            sums.add(j, wj, wmax, wb1, wp1, wp2, wpp, logy1p2, logy1p3, d1, d2, onep)
            if wj < wmin:
                break
            j -= 1
        sums.finish(wmax, out[i])
    return out, eps_out


def _tweedious_work_pv_py(y, th, rho, a, b, eps=_TWEEDIOUS_EPS):
    """mgcv C ``tweedious2`` (misc.c:513-661): as ``tweedious`` with a
    ``(th, rho)`` per row; ``lgamma(j + 1)`` is carried along each sweep by
    ``+= log(j)`` up and ``+= -log(j + 1)`` down, and ``wmax`` is one
    expression with its last product fused."""
    y = np.asarray(y, dtype=float)
    th = np.broadcast_to(np.asarray(th, dtype=float), y.shape)
    rho = np.broadcast_to(np.asarray(rho, dtype=float), y.shape)
    n = y.size
    out = np.zeros((n, 6))
    log_eps = math.log(eps)
    eps_out = eps
    for i in range(n):
        phi = math.exp(float(rho[i]))
        p, d1, d2 = _tw_p_th(float(th[i]), a, b)
        twop = 2.0 - p
        yi = float(y[i])
        jm, x = _tw_jmax(yi, twop, phi)
        if abs(jm - x) > 1.0:
            eps_out = -2.0
            break
        bases = _tw_bases(p, float(rho[i]))
        onep, onep2, alpha, w_base, wp_base, wp2_base = bases
        ly = math.log(yi)
        logy1p2 = ly / onep2
        logy1p3 = logy1p2 / onep
        alogy = ly * alpha
        jmf = float(jm)
        wmax = _rfma(
            -jmf,
            alogy,
            _rfma(jmf, w_base, -libm_lgamma(jmf + 1.0))
            - libm_lgamma(float(-jm) * alpha),
        )
        wmin = wmax + log_eps
        sums = _TwSums()
        j, incr = jm, 1
        lgammaj1 = libm_lgamma(jmf + 1.0)
        k = 0
        while True:
            jf = float(j)
            nja = float(-j) * alpha
            wbj = _rfma(jf, w_base, -lgammaj1) - libm_lgamma(nja)
            xx = jf / onep2
            xd = xx * _psi_scalar(nja, 0)
            wp1jb = _rfma(jf, wp_base, xd)
            xx2 = _psi_scalar(nja, 1) * xx * xx
            wp2jb = _rfma(jf, wp2_base, (xd + xd) / onep) - xx2
            wj = wbj - jf * alogy
            sums.add(
                j,
                wj,
                wmax,
                float(-j) / onep,
                wp1jb,
                wp2jb,
                xx,
                logy1p2,
                logy1p3,
                d1,
                d2,
                onep,
            )
            j += incr
            done = False
            if incr > 0:
                lgammaj1 += math.log(j)
                if wj < wmin:
                    j, incr = jm - 1, -1
                    if j == 0:
                        done = True
                    lgammaj1 = libm_lgamma(j + 1.0)
            else:
                lgammaj1 += -math.log(j + 1)
                if wj < wmin or j < 1:
                    done = True
            k += 1
            if k >= _TW_JAL_LIM:
                eps_out = -1.0
                done = True
            if done:
                break
        sums.finish(wmax, out[i])
    return out, eps_out


_rs_tweedious_work = _rs_fn("tweedious_work")
_rs_tweedious_work_pv = _rs_fn("tweedious_work_pv")


def _tweedious_work_scalar(y, th, rho, a, b):
    """mgcv C ``tweedious`` at one ``(th, rho)``: ``(out, eps)``."""
    y = np.ascontiguousarray(np.asarray(y, dtype=float))
    if _rs_tweedious_work is not None:
        out, eps_out = _rs_tweedious_work(
            y, float(th), float(rho), float(a), float(b), _TWEEDIOUS_EPS
        )
        return np.asarray(out), float(eps_out)
    return _tweedious_work_scalar_py(y, float(th), float(rho), float(a), float(b))


def _tweedious_work_pv(y, th, rho, a, b):
    """mgcv C ``tweedious2`` with a ``(th, rho)`` per row: ``(out, eps)``."""
    y = np.ascontiguousarray(np.asarray(y, dtype=float))
    th = np.ascontiguousarray(np.broadcast_to(np.asarray(th, dtype=float), y.shape))
    rho = np.ascontiguousarray(np.broadcast_to(np.asarray(rho, dtype=float), y.shape))
    if _rs_tweedious_work_pv is not None:
        out, eps_out = _rs_tweedious_work_pv(
            y, th, rho, float(a), float(b), _TWEEDIOUS_EPS
        )
        return np.asarray(out), float(eps_out)
    return _tweedious_work_pv_py(y, th, rho, float(a), float(b))


def _ld_tweedie_pphi(y, mu, p, phi, a: float = 1.001, b: float = 1.999):
    """mgcv ``ldTweedie(y, mu, p, phi)`` (gam.fit3.r:2838-3035) with ``p``
    and ``phi`` given, ``1 <= p <= 2``: the log Tweedie density and its
    derivatives in φ and p, columns ``(l, dφ, dφ², dp, dp², dφdp)``. At
    ``p = 2`` it is the Gamma density and at ``p = 1`` the Poisson-like
    one, each with its φ derivatives and no p derivatives (NA). Inside,
    the working ``theta = log((p-a)/(b-p))`` (with ``a``/``b`` moved inside
    a ``p`` beyond them) drives mgcv's C series, whose working-parameter
    derivatives are taken back to φ and p before the saddle part is added;
    a single ``p`` and ``phi`` use the buffered ``tweedious`` at the first
    row's ``theta`` and ``log(phi)``."""
    y = np.asarray(y, dtype=float)
    n = y.size
    p_arg = np.atleast_1d(np.asarray(p, dtype=float))
    phi_arg = np.atleast_1d(np.asarray(phi, dtype=float))
    buffer = np.unique(p_arg).size == 1 and np.unique(phi_arg).size == 1
    rho = np.log(phi_arg)
    if not (p_arg.min() >= 1.0 and p_arg.max() <= 2.0):
        raise ValueError("p must be in [1,2]")
    ind = (p_arg > 1.0) & (p_arg < 2.0)
    theta_v = dthp1_v = dthp2_v = None
    if np.any(ind):
        p_ind = p_arg[ind]
        if p_ind.min() <= a:
            a = (1.0 + p_ind.min()) / 2.0
        if p_ind.max() >= b:
            b = (2.0 + p_ind.max()) / 2.0
        pabp = (p_ind - a) / (b - p_ind)
        pa = p_ind - a
        # rep(0, n) filled at ind; a single p fills every row
        sel = np.broadcast_to(ind, y.shape)
        theta_v, dthp1_v, dthp2_v = np.zeros(n), np.zeros(n), np.zeros(n)
        theta_v[sel] = np.log((p_ind - a) / (b - p_ind))
        dthp1_v[sel] = (1.0 + pabp) / pa
        dthp2_v[sel] = (pabp + 1.0) / (pa * (b - p_ind)) - (pabp + 1.0) / (pa * pa)
    p = np.ascontiguousarray(np.broadcast_to(p_arg, y.shape), dtype=float)
    phi = np.ascontiguousarray(np.broadcast_to(phi_arg, y.shape), dtype=float)
    mu = np.ascontiguousarray(
        np.broadcast_to(np.asarray(mu, dtype=float), y.shape), dtype=float
    )
    rho_v = np.broadcast_to(rho, y.shape)

    ld = np.empty((n, 6))
    ld[:, :3] = y[:, None]
    ld[:, 3:] = np.nan
    g = p == 2.0
    if np.any(g):
        # the Gamma density (gam.fit3.r:2885-2891)
        yg, mug, phig = y[g], mu[g], phi[g]
        if np.any(yg <= 0.0):
            raise ValueError("y must be strictly positive for a Gamma density")
        with np.errstate(divide="ignore", invalid="ignore"):
            # dgamma(y, shape = 1/phi, rate = 1/(phi*mu)): scale = 1/rate
            ld[g, 0] = _nmath._disp(
                "dgamma",
                _nmath.dgamma,
                [yg, 1.0 / phig, 1.0 / (1.0 / (phig * mug))],
                (True,),
            )
            ld[g, 1] = (
                _r_digamma(1.0 / phig)
                + np.log(phig)
                - 1.0
                + yg / mug
                - np.log(yg / mug)
            ) / (phig * phig)
            ld[g, 2] = -2.0 * ld[g, 1] / phig + (
                1.0 - _nmath.psigamma_vec(1.0 / phig, 1) / phig
            ) / _rpow(phig, 3.0)
    q = p == 1.0
    if np.any(q):
        # the Poisson-like density of y/phi (gam.fit3.r:2894-2907)
        yq, muq, phiq = y[q], mu[q], phi[q]
        yphi = yq / phiq
        if not r_all_equal(yphi, np.round(yphi)):
            raise ValueError("y must be an integer multiple of phi for Tweedie(p=1)")
        # y*log(mu/phi) - mu, 0 where y = mu = 0
        indi = (yq != 0.0) | (muq != 0.0)
        bkt = yq * 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            bkt[indi] = yq[indi] * np.log((muq / phiq)[indi]) - muq[indi]
            dig = _r_digamma(yphi + 1.0)
            trig = _nmath.psigamma_vec(yphi + 1.0, 1)
            ld[q, 0] = bkt / phiq - _r_lgamma(yphi + 1.0)
            ld[q, 1] = (-bkt - yq + dig * yq) / (phiq * phiq)
            ld[q, 2] = (
                2.0 * bkt + 3.0 * yq - 2.0 * dig * yq - trig * (yq * yq) / phiq
            ) / _rpow(phiq, 3.0)
    zero = (y == 0.0) & (p > 1.0) & (p < 2.0)
    ld[zero] = 0.0
    zm = zero & (mu > 0.0)
    if np.any(zm):
        mu_z, p_z, phi_z = mu[zm], p[zm], phi[zm]
        lmu = np.log(mu_z)
        l0 = -_rpow_ew(mu_z, 2.0 - p_z) / (phi_z * (2.0 - p_z))
        ld[zm, 0] = l0
        ld[zm, 1] = -l0 / phi_z
        ld[zm, 2] = -2.0 * ld[zm, 1] / phi_z
        ld[zm, 3] = -l0 * (lmu - 1.0 / (2.0 - p_z))
        ld[zm, 4] = 2.0 * ld[zm, 3] / (2.0 - p_z) + l0 * (lmu * lmu)
        ld[zm, 5] = -ld[zm, 3] / phi_z
    pos = (y > 0.0) & (p > 1.0) & (p < 2.0)
    if np.any(pos):
        y_i, mu_i, p_i, phii = y[pos], mu[pos], p[pos], phi[pos]
        if buffer:
            sw, eps_out = _tweedious_work_scalar(
                y_i, float(theta_v[0]), float(rho_v[0]), a, b
            )
        else:
            sw, eps_out = _tweedious_work_pv(y_i, theta_v[pos], rho_v[pos], a, b)
        if eps_out < -0.5:
            if eps_out < -1.5:
                sw[:, 1:] = np.nan
            else:
                warnings.warn(
                    "Tweedie density may be unreliable - series not fully converged",
                    stacklevel=2,
                )
        w, w1, w2, w1p, w2p, w2pp = (sw[:, k] for k in range(6))
        d1i = dthp1_v[pos]
        phii2 = phii * phii
        w2 = w2 / phii2 - w1 / phii2
        w1 = w1 / phii
        w2p = w2p * (d1i * d1i) + dthp2_v[pos] * w1p
        w1p = w1p * d1i
        w2pp = w2pp * d1i / phii
        log_mu = np.log(mu_i)
        onep = 1.0 - p_i
        twop = 2.0 - p_i
        mu1p = _rpow_ew(mu_i, onep)
        k_theta = mu_i * mu1p / twop
        theta_s = mu1p / onep
        a1 = y_i / onep - mu_i / twop
        l_base = mu1p * a1 / phii
        x_ = (
            theta_s * y_i * (1.0 / onep - log_mu) / phii
            + k_theta * (log_mu - 1.0 / twop) / phii
        )
        ld[pos, 0] = (l_base - np.log(y_i)) + w
        ld[pos, 1] = -l_base / phii + w1
        ld[pos, 2] = 2.0 * l_base / phii2 + w2
        ld[pos, 3] = x_ + w1p
        ld[pos, 4] = (
            theta_s
            * y_i
            * (log_mu * log_mu - 2.0 * log_mu / onep + 2.0 / (onep * onep))
            / phii
            - k_theta
            * (log_mu * log_mu - 2.0 * log_mu / twop + 2.0 / (twop * twop))
            / phii
        ) + w2p
        ld[pos, 5] = -x_ / phii + w2pp
    return ld


def _ld_tweedie_work(
    y, mu, theta, rho, a: float = 1.001, b: float = 1.999
) -> np.ndarray:
    """mgcv ``ldTweedie`` in the working (ρ, θ) parameterization with
    ``all.derivs=TRUE`` (gam.fit3.r:2838-3035): the log Tweedie density and
    its derivatives for vector ``mu``/``theta``/``rho``, with
    p = (a + b·e^θ)/(1 + e^θ) ∈ (a, b) and φ = e^ρ. The zero and saddle
    parts are ldTweedie's own R arithmetic; the series part is mgcv's C
    ``tweedious`` (one θ and ρ for every row) or ``tweedious2`` (θ, ρ per
    row), added after the transform to the working parameters
    (gam.fit3.r:3013-3020).
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    mu = np.ascontiguousarray(np.broadcast_to(np.asarray(mu, dtype=float), y.shape))
    theta = np.ascontiguousarray(
        np.broadcast_to(np.asarray(theta, dtype=float), y.shape)
    )
    rho = np.ascontiguousarray(np.broadcast_to(np.asarray(rho, dtype=float), y.shape))
    if not (1.0 < a < b < 2.0):
        raise ValueError("1<a<b<2 (strict) required")

    # p(θ) and its θ-derivatives, the ±θ-stable branches
    # (gam.fit3.r:2849-2858)
    pos = theta > 0
    eth = r_exp(-np.abs(theta))
    p = np.where(pos, (b + a * eth) / (1.0 + eth), (b * eth + a) / (eth + 1.0))
    d1eth = 1.0 + eth
    d3 = d1eth * d1eth * d1eth
    dpth1 = eth * (b - a) / (d1eth * d1eth)
    # R's ``ethi^2`` is ``ethi*ethi``, formed before the multiply
    dpth2 = np.where(
        pos,
        ((a - b) * eth + (b - a) * (eth * eth)) / d3,
        ((a - b) * (eth * eth) + (b - a) * eth) / d3,
    )
    phi = r_exp(rho)

    ld = np.zeros((n, 10))

    # y == 0 rows: closed forms (gam.fit3.r:2920-2937), mu > 0 gate
    zm = (y == 0.0) & (mu > 0.0)
    if np.any(zm):
        mu_z = mu[zm]
        p_z = p[zm]
        phi_z = phi[zm]
        lmu_z = np.log(mu_z)
        ld[zm, 0] = -_rpow_ew(mu_z, 2.0 - p_z) / (phi_z * (2.0 - p_z))
        ld[zm, 1] = -ld[zm, 0] / phi_z
        ld[zm, 2] = -2.0 * ld[zm, 1] / phi_z
        ld[zm, 3] = -ld[zm, 0] * (lmu_z - 1.0 / (2.0 - p_z))
        ld[zm, 4] = 2.0 * ld[zm, 3] / (2.0 - p_z) + ld[zm, 0] * lmu_z**2
        ld[zm, 5] = -ld[zm, 3] / phi_z
        mup = _rpow_ew(mu_z, p_z)
        ld[zm, 6] = -mu_z / (mup * phi_z)
        ld[zm, 7] = -(1.0 - p_z) / (mup * phi_z)
        ld[zm, 8] = lmu_z * mu_z / (mup * phi_z)
        ld[zm, 9] = -ld[zm, 6] / phi_z

    # y > 0 rows: saddle part in (p, φ) (gam.fit3.r:2974-2989)
    ind = y > 0.0
    any_pos = bool(np.any(ind))
    if any_pos:
        y_i = y[ind]
        mu_i = mu[ind]
        p_i = p[ind]
        phii = phi[ind]
        log_mu = np.log(mu_i)
        onep = 1.0 - p_i
        twop = 2.0 - p_i
        mu1p = _rpow_ew(mu_i, onep)
        k_theta = mu_i * mu1p / twop  # mu^(2-p)/(2-p)
        theta_s = mu1p / onep  # mu^(1-p)/(1-p)
        a1 = y_i / onep - mu_i / twop
        l_base = mu1p * a1 / phii
        ld[ind, 0] = l_base - np.log(y_i)
        ld[ind, 1] = -l_base / phii
        ld[ind, 2] = 2.0 * l_base / phii**2
        x_ = (
            theta_s * y_i * (1.0 / onep - log_mu) / phii
            + k_theta * (log_mu - 1.0 / twop) / phii
        )
        ld[ind, 3] = x_
        ld[ind, 4] = (
            theta_s * y_i * (log_mu**2 - 2.0 * log_mu / onep + 2.0 / onep**2) / phii
            - k_theta * (log_mu**2 - 2.0 * log_mu / twop + 2.0 / twop**2) / phii
        )
        ld[ind, 5] = -x_ / phii

    # transform (p, φ) derivatives to working (θ, ρ)
    # (gam.fit3.r:2990-2997) — all rows, zeros included
    ld[:, 2] = ld[:, 2] * phi**2 + ld[:, 1] * phi
    ld[:, 1] = ld[:, 1] * phi
    ld[:, 4] = ld[:, 4] * dpth1**2 + ld[:, 3] * dpth2
    ld[:, 3] = ld[:, 3] * dpth1
    ld[:, 5] = ld[:, 5] * dpth1 * phi

    # all.derivs μ-columns for y > 0 (gam.fit3.r:2999-3009)
    if any_pos:
        a2 = mu1p / (mu_i * phii)  # 1/(mu^p · φ)
        ld[ind, 6] = a2 * (onep * a1 - mu_i / twop)
        ld[ind, 7] = -a2 * (onep * p_i * a1 / mu_i + 2.0 * onep / twop)
        ld[ind, 8] = a2 * (
            -log_mu * onep * a1
            - a1
            + onep * (y_i / onep**2 - mu_i / twop**2)
            + mu_i * log_mu / twop
            - mu_i / twop**2
        )
        ld[ind, 9] = a2 * (mu_i / (phii * twop) - onep * a1 / phii)
    ld[:, 9] = ld[:, 9] * phi
    ld[:, 8] = ld[:, 8] * dpth1

    # series part — added AFTER the transform: like the C code, it is
    # computed natively in (θ, ρ) (gam.fit3.r:3013-3020)
    if any_pos:
        # mgcv's ldTweedie dispatch (gam.fit3.r:2847,2942): when θ AND ρ are
        # constant across rows it sets `buffer=TRUE` and calls the scalar-p
        # C_tweedious, whose lgamma/digamma/trigamma(-jα) tables are shared
        # across rows (α is then a single value); only genuinely per-row θ/ρ
        # take the C_tweedious2 vector path. tw.null.fit's Newton evaluates a
        # CONSTANT (μ,θ,ρ) on every row (~1200×), so the shared-table path is
        # the difference between matching mgcv and a ~13× null-fit blow-up.
        # `np.ptp == 0` ⇔ mgcv's `length(unique(·))==1` (ULP-exact).
        buffer = (theta.size <= 1 or float(np.ptp(theta)) == 0.0) and (
            rho.size <= 1 or float(np.ptp(rho)) == 0.0
        )
        # Series part: a faithful port of mgcv's C_tweedious / C_tweedious2
        # (misc.c:170-661) — the per-row up-then-down sweep with the θ-chain
        # applied PER TERM, returning the six working-parameter log-density
        # derivatives [w, w1, w2, w1p, w2p, w2pp] = [logW, dρ, dρρ, dθ, dθθ,
        # dθρ] directly (the C's outputs). Added to the saddle part below,
        # exactly as ldTweedie does (gam.fit3.r:3013-3020).
        if buffer:
            sw, eps_out = _tweedious_work_scalar(
                y_i, float(theta[ind].flat[0]), float(rho[ind].flat[0]), a, b
            )
        else:
            sw, eps_out = _tweedious_work_pv(y_i, theta[ind], rho[ind], a, b)
        if eps_out < -0.5:
            # gam.fit3.r:2953-2958: a failed series leaves only the log
            # density; an unconverged one warns.
            if eps_out < -1.5:
                sw[:, 1:] = np.nan
            else:
                warnings.warn(
                    "Tweedie density may be unreliable - series not fully converged",
                    stacklevel=2,
                )
        ld[ind, 0] += sw[:, 0]
        ld[ind, 1] += sw[:, 1]
        ld[ind, 2] += sw[:, 2]
        ld[ind, 3] += sw[:, 3]
        ld[ind, 4] += sw[:, 4]
        ld[ind, 5] += sw[:, 5]
    return ld


def _tw_null_fit(y, a: float = 1.001, b: float = 1.999):
    """mgcv ``tw.null.fit`` (gamlss.r:2454-2490): stabilized,
    step-controlled Newton MLE of (μ, p, φ) for a plain Tweedie sample,
    iterating on the working scale (log μ, θ, ρ). Returns
    ``(mu, p, phi)`` — R's ``c(mu, p, sigma)``. The Hessian's log-μ
    chain and the negative-definite eigenvalue clamp are ported
    literally (the gradient stop test is exact, so the approximate
    chain only shapes the path)."""
    y = np.asarray(y, dtype=float)
    th = np.zeros(3)  # log mu, theta, rho
    ones = np.ones_like(y)

    def _ld_sums(t):
        ld = _ld_tweedie_work(y, r_exp(t[0]) * ones, t[1] * ones, t[2] * ones, a=a, b=b)
        return r_colsums(ld)

    lds = _ld_sums(th)
    gmag_prev = float("inf")
    n_stall = 0
    for _ in range(50):
        g = lds[[6, 3, 1]].copy()
        if np.sum(np.abs(g) > 1e-9 * abs(lds[0])) == 0:
            break
        gmag = float(np.max(np.abs(g)))
        if gmag >= gmag_prev:
            n_stall += 1
            if n_stall >= 2:
                break
        else:
            n_stall = 0
        gmag_prev = gmag
        g[0] = g[0] * r_exp(th[0])  # work on log scale for mu
        H = np.zeros((3, 3))  # mu, th, rh
        H[0, 0] = lds[7]
        H[1, 1] = lds[4]
        H[2, 2] = lds[2]
        H[0, 1] = H[1, 0] = lds[8]
        H[0, 2] = H[2, 0] = lds[9]
        H[1, 2] = H[2, 1] = lds[5]
        H[:, 0] = H[:, 0] * r_exp(th[0])
        H[0, 1:] = H[0, 1:] * r_exp(th[0])
        ev, V = r_eigen_sym(H)
        tol = float(np.max(np.abs(ev))) * 1e-7
        ev[ev > -tol] = -tol
        Vt_g = r_matprod(
            np.ascontiguousarray(V.T), np.asarray(g, dtype=float).reshape(-1, 1)
        )
        step = r_matprod(V, Vt_g / ev[:, None])[:, 0]
        ms = float(np.max(np.abs(step)))
        if ms > 3.0:
            step = step * 3.0 / ms
        accepted = False
        for _h in range(40):
            th1 = th - step
            lds1 = _ld_sums(th1)
            if lds1[0] < lds[0]:
                step = step / 2.0
            else:
                th = th1
                lds = lds1
                accepted = True
                break
        if not accepted:
            break
    t2 = th[1]
    if t2 > 0:
        p = (b + a * r_exp(-t2)) / (1.0 + r_exp(-t2))
    else:
        p = (b * r_exp(t2) + a) / (r_exp(t2) + 1.0)
    return float(r_exp(th[0])), float(p), float(r_exp(th[2]))


def _shash_log1pexp(x):
    """shash's ``.log1pexp`` (gamlss.r:3431-3441): log(1 + e^x) with
    R's binned stabilization. The x = −Inf corner (z = 0 exactly)
    falls in the first bin here and returns 0 — R's ``.bincode``
    NA-drops that boundary and would propagate the −Inf."""
    x = np.asarray(x, dtype=float)
    out = x.copy()
    m1 = x <= -37.0
    m2 = (x > -37.0) & (x <= 18.0)
    m3 = (x > 18.0) & (x <= 33.3)
    out[m1] = r_exp(x[m1])
    out[m2] = r_log1p(r_exp(x[m2]))
    out[m3] = x[m3] + r_exp(-x[m3])
    return out


def _sqrt_x2pm(x, m):
    """shash's ``.sqrtX2pm`` (gamlss.r:3444-3451): sqrt(x² + m),
    passing |x| through unchanged once |x| ≥ 1e8."""
    x = np.abs(np.asarray(x, dtype=float))
    out = x.copy()
    kk = x < 1e8
    out[kk] = np.sqrt(x[kk] ** 2 + m)
    return out


def _ax2m1_div_x2m2_sq(x, m1, m2, a=1.0):
    """shash's ``.ax2m1DivX2m2SQ`` (gamlss.r:3454-3466):
    (a·x² + m1)/(x² + m2)² computed stably for large |x|."""
    if a < 0:
        raise ValueError("'a' has to be positive")
    x = np.abs(np.asarray(x, dtype=float))
    kk = (a * x**2 + m1) < 0.0
    out = np.zeros_like(x)
    if np.any(kk):
        out[kk] = (a * x[kk] ** 2 + m1) / (x[kk] ** 2 + m2) ** 2
    nk = ~kk
    if np.any(nk):
        out[nk] = (
            (_sqrt_x2pm(np.sqrt(a) * x[nk], m1) / _sqrt_x2pm(x[nk], m2))
            / _sqrt_x2pm(x[nk], m2)
        ) ** 2
    return out


def _sech(x):
    return 1.0 / r_cosh(x)


def _shash_derivs(y, mu, tau, eps, phi, phi_pen, deriv):
    """shash log-density and packed parameter-space derivatives — mgcv's
    shash ``ll`` body (gamlss.r:3487-3956) up to the etamu hand-off, the
    code statement for statement (``del`` is ``delta``, ``phiPen``
    ``phi_pen``) with R's arithmetic: ``x^2`` is ``x*x``, ``x^3`` and
    ``x^4`` R_pow's products, and any other power — ``exp1^(...)`` with
    ``exp1 <- exp(1)`` included — R_pow element by element. A power the
    code takes more than once is computed once, as a ``pw_`` temporary.
    Returns ``(l0, L1, L2, L3, L4)`` with the (μ, τ, ε, φ) packing; L3/L4
    are None below the requesting deriv level.
    """
    y = np.asarray(y, dtype=float)
    sig = r_exp(tau)
    delta = r_exp(phi)
    z = (y - mu) / (sig * delta)
    dTasMe = delta * r_asinh(z) - eps
    g = -dTasMe
    CC = r_cosh(dTasMe)
    SS = r_sinh(dTasMe)
    l0 = (
        -tau
        - 0.5 * np.log(2.0 * math.pi)
        + np.log(CC)
        - 0.5 * _shash_log1pexp(2.0 * np.log(np.abs(z)))
        - 0.5 * SS**2
        - phi_pen * phi**2
    )
    if deriv == 0:
        return l0, None, None, None, None
    zsd = z * sig * delta
    sSp1 = _sqrt_x2pm(z, 1.0)
    asinhZ = r_asinh(z)
    De = r_tanh(g) - 0.5 * r_sinh(2.0 * g)
    Dm = 1.0 / (delta * sig * sSp1) * (delta * (De) + z / sSp1)
    Dt = zsd * Dm - 1.0
    Dp = Dt + 1.0 - delta * asinhZ * De - 2.0 * phi_pen * phi
    L1 = np.column_stack([Dm, Dt, De, Dp])
    Dme = (_sech(g) ** 2 - r_cosh(2.0 * g)) / (sig * sSp1)
    Dte = zsd * Dme
    pw_sSp1_3 = _rpow_int(sSp1, 3)
    Dmm = (
        Dme / (sig * sSp1)
        + z * De / (sig**2 * delta * pw_sSp1_3)
        + _ax2m1_div_x2m2_sq(z, -1.0, 1.0) / (delta * sig * delta * sig)
    )
    Dmt = zsd * Dmm - Dm
    Dee = -2.0 * r_cosh(g) ** 2 + _sech(g) ** 2 + 1.0
    Dtt = zsd * Dmt
    Dep = Dte - delta * asinhZ * Dee
    Dmp = Dmt + De / (sig * sSp1) - delta * asinhZ * Dme
    Dtp = zsd * Dmp
    Dpp = Dtp - delta * asinhZ * Dep + delta * (z / sSp1 - asinhZ) * De - 2.0 * phi_pen
    L2 = np.column_stack([Dmm, Dmt, Dme, Dmp, Dtt, Dte, Dtp, Dee, Dep, Dpp])
    L3 = L4 = None
    if deriv > 1:
        Deee = -2.0 * (r_sinh(2.0 * g) + _sech(g) ** 2 * r_tanh(g))
        Dmee = Deee / (sig * sSp1)
        Dmme = Dmee / (sig * sSp1) + z * Dee / (sig * sig * delta * pw_sSp1_3)
        Dmmm = (
            2.0 * z * Dme / (sig * sig * delta * pw_sSp1_3)
            + Dmme / (sig * sSp1)
            + _ax2m1_div_x2m2_sq(z, -1.0, 1.0, 2.0)
            * De
            / (_rpow_int(sig, 3) * delta**2 * sSp1)
            + 2.0
            * (z / sSp1)
            * _ax2m1_div_x2m2_sq(z, -3.0, 1.0)
            / (_rpow_int((sig * delta), 3) * sSp1)
        )
        Dmmt = zsd * Dmmm - 2.0 * Dmm
        Dtee = zsd * Dmee
        Dmte = zsd * Dmme - Dme
        Dtte = zsd * Dmte
        Dmtt = zsd * Dmmt - Dmt
        Dttt = zsd * Dmtt
        Dmep = Dmte + Dee / (sig * sSp1) - delta * asinhZ * Dmee
        Dtep = zsd * Dmep
        Deep = Dtee - delta * asinhZ * Deee
        Depp = Dtep - delta * asinhZ * Deep + delta * (z / sSp1 - asinhZ) * Dee
        Dmmp = (
            Dmmt
            + 2.0 * Dme / (sig * sSp1)
            + z * De / (delta * sig * sig * pw_sSp1_3)
            - delta * asinhZ * Dmme
        )
        Dmtp = zsd * Dmmp - Dmp
        Dttp = zsd * Dmtp
        Dmpp = (
            Dmtp
            + Dep / (sig * sSp1)
            + z**2 * De / (sig * pw_sSp1_3)
            - delta * asinhZ * Dmep
            + delta * Dme * (z / sSp1 - asinhZ)
        )
        Dtpp = zsd * Dmpp
        Dppp = (
            Dtpp
            - delta * asinhZ * Depp
            + delta * (z / sSp1 - asinhZ) * (2.0 * Dep + De)
            + delta * _rpow_int((z / sSp1), 3) * De
        )
        L3 = np.column_stack(
            [
                Dmmm,
                Dmmt,
                Dmme,
                Dmmp,
                Dmtt,
                Dmte,
                Dmtp,
                Dmee,
                Dmep,
                Dmpp,
                Dttt,
                Dtte,
                Dttp,
                Dtee,
                Dtep,
                Dtpp,
                Deee,
                Deep,
                Depp,
                Dppp,
            ]
        )
    if deriv > 3:
        m = mu
        t = tau
        p = phi
        e = eps
        exp1 = r_exp(1.0)
        aaa1 = -t
        aaa2 = y - m
        pw_exp1_p = _rpow_ew(exp1, p)
        aaa3 = pw_exp1_p * r_asinh(_rpow_ew(exp1, (aaa1 - p)) * aaa2) - e
        abb8 = r_cosh(aaa3)
        abb9 = r_sinh(aaa3)
        abb1 = _rpow_ew(exp1, ((-2.0 * t) - 2.0 * p))
        abb3 = aaa2**2
        pw_exp1_t = _rpow_ew(exp1, t)
        abb4 = 1.0 / pw_exp1_t
        abb5 = -t - p
        pw_exp1_2abb5 = _rpow_ew(exp1, (2.0 * abb5))
        abb7 = pw_exp1_2abb5 * abb3 + 1.0
        abb6 = 1.0 / np.sqrt(abb7)
        aee5 = aaa3 + e
        aff04 = abb1 * abb3 + 1.0
        aff05 = abb4**2
        aff08 = 2.0 * abb5
        aff10 = 1.0 / abb7
        aff13 = abb8**2
        pw_exp1_aaa1paff08 = _rpow_ew(exp1, (aaa1 + aff08))
        aff14 = pw_exp1_aaa1paff08
        pw_abb6_3 = _rpow_int(abb6, 3)
        aff15 = pw_abb6_3
        aff17 = abb9**2
        agg15 = 1.0 / abb6
        agg17 = 1.0 / abb8
        aii11 = aaa3 + e
        aii12 = aii11 - abb4 * aaa2 * abb6
        aii17 = pw_abb6_3
        pw_aaa2_3 = _rpow_int(aaa2, 3)
        ajj15 = pw_aaa2_3
        ann05 = pw_exp1_p
        ann06 = r_asinh(_rpow_ew(exp1, abb5) * aaa2)
        aoo09 = -aaa2 / (pw_exp1_t * agg15)
        app02 = -2.0 * t
        pw_exp1_app02m2p = _rpow_ew(exp1, (app02 - 2.0 * p))
        app04 = pw_exp1_app02m2p * abb3 + 1.0
        app08 = _rpow_ew(exp1, (app02 + aff08))
        app10 = 1.0 / abb7**2
        app14 = _rpow_ew(exp1, (aaa1 + 4.0 * abb5))
        app16 = 1.0 / _rpow(agg15, 5.0)
        app21 = 1.0 / _rpow_ew(exp1, (3.0 * t))
        aqq03 = pw_exp1_app02m2p
        aqq05 = aqq03 * abb3 + 1.0
        aqq27 = 1.0 / aff13
        pw_exp1_aff08 = _rpow_ew(exp1, aff08)
        arr06 = pw_exp1_aff08 * aaa2**2 + 1.0
        arr07 = 1.0 / _rpow_int(np.sqrt(arr06), 3)
        arr12 = 1.0 / arr06
        ass16 = aii11 - aaa2 / (pw_exp1_t * agg15)
        ass23 = 1.0 / abb8
        ass28 = 1.0 / aff13
        pw_aaa2_4 = _rpow_int(aaa2, 4)
        att19 = pw_aaa2_4
        avv19 = aii11 - abb4 * aaa2 * abb6
        ayy14 = -abb4 * aaa2 * abb6
        ayy16 = aii11 + ayy14
        ayy17 = aii11 + ayy14 - aff14 * ajj15 * aii17
        ayy24 = ayy16**2
        azz19 = _rpow(aaa2, 5.0)
        bdd07 = np.sqrt(pw_exp1_aff08 * aaa2**2 + 1.0)
        pw_bdd07_3 = _rpow_int(bdd07, 3)
        bdd08 = 1.0 / pw_bdd07_3
        bdd14 = 1.0 / bdd07
        bdd15 = aii11 - abb4 * aaa2 * bdd14
        bgg4 = aee5 - aaa2 / (pw_exp1_t * np.sqrt(pw_exp1_2abb5 * aaa2**2 + 1.0))
        bhh13 = -abb4 * aaa2 * bdd14
        bhh14 = ann05 * ann06
        bii11 = aii11 + aoo09
        bii15 = aii11 + aoo09 - aff14 * ajj15 * aii17
        bjj07 = 4.0 * abb5
        bjj08 = _rpow_ew(exp1, (app02 + bjj07))
        bjj11 = 1.0 / _rpow_int(abb7, 3)
        bjj14 = 1.0 / _rpow_ew(exp1, (4.0 * t))
        pw_exp1_aaa1p6abb5 = _rpow_ew(exp1, (aaa1 + 6.0 * abb5))
        bjj18 = pw_exp1_aaa1p6abb5
        bjj21 = 1.0 / _rpow(agg15, 7.0)
        bjj24 = _rpow_ew(exp1, (aff08 - 3.0 * t))
        bjj26 = _rpow_ew(exp1, (aaa1 + bjj07))
        pw_abb9_4 = _rpow_int(abb9, 4)
        pw_abb8_4 = _rpow_int(abb8, 4)
        pw_abb9_3 = _rpow_int(abb9, 3)
        pw_abb8_3 = _rpow_int(abb8, 3)
        pw_app04_3 = _rpow_int(app04, 3)
        pw_app04_4 = _rpow_int(app04, 4)
        pw_exp1_n4tm4p = _rpow_ew(exp1, ((-4.0 * t) - 4.0 * p))
        pw_exp1_n6tm6p = _rpow_ew(exp1, ((-6.0 * t) - 6.0 * p))
        pw_exp1_n8tm8p = _rpow_ew(exp1, ((-8.0 * t) - 8.0 * p))
        j2 = (
            (-(6.0 * bjj14 * app10 * pw_abb9_4) / pw_abb8_4)
            - (12.0 * bjj24 * aaa2 * app16 * pw_abb9_3) / pw_abb8_3
            + 8.0 * bjj14 * app10 * aqq27 * aff17
            + 4.0 * app08 * app10 * aqq27 * aff17
            - 15.0 * bjj08 * abb3 * bjj11 * aqq27 * aff17
            - 4.0 * bjj14 * app10 * aff17
            + 4.0 * app08 * app10 * aff17
            - 15.0 * bjj08 * abb3 * bjj11 * aff17
            - 9.0 * bjj26 * aaa2 * app16 * abb8 * abb9
            + 24.0 * bjj24 * aaa2 * app16 * abb8 * abb9
            + 15.0 * bjj18 * ajj15 * bjj21 * abb8 * abb9
            + 9.0 * bjj26 * aaa2 * app16 * agg17 * abb9
            + 12.0 * bjj24 * aaa2 * app16 * agg17 * abb9
            - 15.0 * bjj18 * ajj15 * bjj21 * agg17 * abb9
            - 4.0 * bjj14 * app10 * aff13
            + 4.0 * app08 * app10 * aff13
            - 15.0 * bjj08 * abb3 * bjj11 * aff13
            - 2.0 * bjj14 * app10
            - 4.0 * app08 * app10
            + 15.0 * bjj08 * abb3 * bjj11
            + (6.0 * pw_exp1_n4tm4p) / app04**2
            - (48.0 * pw_exp1_n6tm6p * abb3) / pw_app04_3
            + (48.0 * pw_exp1_n8tm8p * pw_aaa2_4) / pw_app04_4
        )
        bkk33 = 1.0 / pw_abb8_3
        bkk34 = pw_abb9_3
        k2 = (
            (-(6.0 * bjj14 * aaa2 * app10 * pw_abb9_4) / pw_abb8_4)
            + 6.0 * app21 * aff15 * bkk33 * bkk34
            - 12.0 * bjj24 * abb3 * app16 * bkk33 * bkk34
            + 8.0 * bjj14 * aaa2 * app10 * aqq27 * aff17
            + 13.0 * app08 * aaa2 * app10 * aqq27 * aff17
            - 15.0 * bjj08 * ajj15 * bjj11 * aqq27 * aff17
            - 4.0 * bjj14 * aaa2 * app10 * aff17
            + 13.0 * app08 * aaa2 * app10 * aff17
            - 15.0 * bjj08 * ajj15 * bjj11 * aff17
            - 12.0 * app21 * aff15 * abb8 * abb9
            + 3.0 * aff14 * aff15 * abb8 * abb9
            - 18.0 * bjj26 * abb3 * app16 * abb8 * abb9
            + 24.0 * bjj24 * abb3 * app16 * abb8 * abb9
            + 15.0 * bjj18 * att19 * bjj21 * abb8 * abb9
            - 6.0 * app21 * aff15 * agg17 * abb9
            - 3.0 * aff14 * aff15 * agg17 * abb9
            + 18.0 * bjj26 * abb3 * app16 * agg17 * abb9
            + 12.0 * bjj24 * abb3 * app16 * agg17 * abb9
            - 15.0 * bjj18 * att19 * bjj21 * agg17 * abb9
            - 4.0 * bjj14 * aaa2 * app10 * aff13
            + 13.0 * app08 * aaa2 * app10 * aff13
            - 15.0 * bjj08 * ajj15 * bjj11 * aff13
            - 2.0 * bjj14 * aaa2 * app10
            - 13.0 * app08 * aaa2 * app10
            + 15.0 * bjj08 * ajj15 * bjj11
            + (24.0 * pw_exp1_n4tm4p * aaa2) / app04**2
            - (72.0 * pw_exp1_n6tm6p * ajj15) / pw_app04_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 5.0)) / pw_app04_4
        )
        bll16 = _rpow_ew(exp1, (aff08 - 2.0 * t))
        l2 = (
            (-(6.0 * app21 * aff15 * pw_abb9_4) / pw_abb8_4)
            - (6.0 * bll16 * aaa2 * app10 * pw_abb9_3) / pw_abb8_3
            + 8.0 * app21 * aff15 * aqq27 * aff17
            + aff14 * aff15 * aqq27 * aff17
            - 3.0 * app14 * abb3 * app16 * aqq27 * aff17
            - 4.0 * app21 * aff15 * aff17
            + aff14 * aff15 * aff17
            - 3.0 * app14 * abb3 * app16 * aff17
            + 12.0 * bll16 * aaa2 * app10 * abb8 * abb9
            + (6.0 * bll16 * aaa2 * app10 * abb9) / abb8
            - 4.0 * app21 * aff15 * aff13
            + aff14 * aff15 * aff13
            - 3.0 * app14 * abb3 * app16 * aff13
            - 2.0 * app21 * aff15
            - aff14 * aff15
            + 3.0 * app14 * abb3 * app16
        )
        bmm34 = 1.0 / pw_abb8_3
        bmm35 = pw_abb9_3
        m2 = (
            (6.0 * app21 * aff15 * ass16 * pw_abb9_4) / pw_abb8_4
            + 6.0 * app08 * aaa2 * app10 * ass16 * bmm34 * bmm35
            - 6.0 * bjj24 * abb3 * app16 * bmm34 * bmm35
            - 8.0 * app21 * aff15 * ass16 * ass28 * aff17
            - aff14 * aff15 * ass16 * ass28 * aff17
            + 3.0 * bjj26 * abb3 * app16 * ass16 * ass28 * aff17
            + 6.0 * app08 * aaa2 * app10 * ass28 * aff17
            - 12.0 * bjj08 * ajj15 * bjj11 * ass28 * aff17
            + 4.0 * app21 * aff15 * ass16 * aff17
            - aff14 * aff15 * ass16 * aff17
            + 3.0 * bjj26 * abb3 * app16 * ass16 * aff17
            + 6.0 * app08 * aaa2 * app10 * aff17
            - 12.0 * bjj08 * ajj15 * bjj11 * aff17
            - 12.0 * app08 * aaa2 * app10 * ass16 * abb8 * abb9
            + 2.0 * aff14 * aff15 * abb8 * abb9
            - 15.0 * bjj26 * abb3 * app16 * abb8 * abb9
            + 12.0 * bjj24 * abb3 * app16 * abb8 * abb9
            + 15.0 * bjj18 * att19 * bjj21 * abb8 * abb9
            - 6.0 * app08 * aaa2 * app10 * ass16 * ass23 * abb9
            - 2.0 * aff14 * aff15 * ass23 * abb9
            + 15.0 * bjj26 * abb3 * app16 * ass23 * abb9
            + 6.0 * bjj24 * abb3 * app16 * ass23 * abb9
            - 15.0 * bjj18 * att19 * bjj21 * ass23 * abb9
            + 4.0 * app21 * aff15 * ass16 * aff13
            - aff14 * aff15 * ass16 * aff13
            + 3.0 * bjj26 * abb3 * app16 * ass16 * aff13
            + 6.0 * app08 * aaa2 * app10 * aff13
            - 12.0 * bjj08 * ajj15 * bjj11 * aff13
            + 2.0 * app21 * aff15 * ass16
            + aff14 * aff15 * ass16
            - 3.0 * bjj26 * abb3 * app16 * ass16
            - 6.0 * app08 * aaa2 * app10
            + 12.0 * bjj08 * ajj15 * bjj11
            + (24.0 * pw_exp1_n4tm4p * aaa2) / app04**2
            - (72.0 * pw_exp1_n6tm6p * ajj15) / pw_app04_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 5.0)) / pw_app04_4
        )
        pw_aqq05_3 = _rpow_int(aqq05, 3)
        pw_aqq05_4 = _rpow_int(aqq05, 4)
        n2 = (
            (-(6.0 * bjj14 * abb3 * app10 * pw_abb9_4) / pw_abb8_4)
            + 10.0 * app21 * aaa2 * aff15 * bkk33 * bkk34
            - 12.0 * bjj24 * ajj15 * app16 * bkk33 * bkk34
            - 4.0 * aff05 * aff10 * aqq27 * aff17
            + 8.0 * bjj14 * abb3 * app10 * aqq27 * aff17
            + 19.0 * app08 * abb3 * app10 * aqq27 * aff17
            - 15.0 * bjj08 * att19 * bjj11 * aqq27 * aff17
            - 4.0 * aff05 * aff10 * aff17
            - 4.0 * bjj14 * abb3 * app10 * aff17
            + 19.0 * app08 * abb3 * app10 * aff17
            - 15.0 * bjj08 * att19 * bjj11 * aff17
            - 20.0 * app21 * aaa2 * aff15 * abb8 * abb9
            + 9.0 * aff14 * aaa2 * aff15 * abb8 * abb9
            - 24.0 * bjj26 * ajj15 * app16 * abb8 * abb9
            + 24.0 * bjj24 * ajj15 * app16 * abb8 * abb9
            + 15.0 * bjj18 * azz19 * bjj21 * abb8 * abb9
            - 10.0 * app21 * aaa2 * aff15 * agg17 * abb9
            - 9.0 * aff14 * aaa2 * aff15 * agg17 * abb9
            + 24.0 * bjj26 * ajj15 * app16 * agg17 * abb9
            + 12.0 * bjj24 * ajj15 * app16 * agg17 * abb9
            - 15.0 * bjj18 * azz19 * bjj21 * agg17 * abb9
            - 4.0 * aff05 * aff10 * aff13
            - 4.0 * bjj14 * abb3 * app10 * aff13
            + 19.0 * app08 * abb3 * app10 * aff13
            - 15.0 * bjj08 * att19 * bjj11 * aff13
            + 4.0 * aff05 * aff10
            - 2.0 * bjj14 * abb3 * app10
            - 19.0 * app08 * abb3 * app10
            + 15.0 * bjj08 * att19 * bjj11
            - (4.0 * aqq03) / aqq05
            + (44.0 * pw_exp1_n4tm4p * abb3) / aqq05**2
            - (88.0 * pw_exp1_n6tm6p * att19) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 6.0)) / pw_aqq05_4
        )
        o2 = (
            (-(6.0 * app21 * aaa2 * aff15 * pw_abb9_4) / pw_abb8_4)
            + 4.0 * aff05 * aff10 * bkk33 * bkk34
            - 6.0 * bll16 * abb3 * app10 * bkk33 * bkk34
            + 8.0 * app21 * aaa2 * aff15 * aqq27 * aff17
            + 3.0 * aff14 * aaa2 * aff15 * aqq27 * aff17
            - 3.0 * app14 * ajj15 * app16 * aqq27 * aff17
            - 4.0 * app21 * aaa2 * aff15 * aff17
            + 3.0 * aff14 * aaa2 * aff15 * aff17
            - 3.0 * app14 * ajj15 * app16 * aff17
            - 8.0 * aff05 * aff10 * abb8 * abb9
            + 12.0 * bll16 * abb3 * app10 * abb8 * abb9
            - 4.0 * aff05 * aff10 * agg17 * abb9
            + 6.0 * bll16 * abb3 * app10 * agg17 * abb9
            - 4.0 * app21 * aaa2 * aff15 * aff13
            + 3.0 * aff14 * aaa2 * aff15 * aff13
            - 3.0 * app14 * ajj15 * app16 * aff13
            - 2.0 * app21 * aaa2 * aff15
            - 3.0 * aff14 * aaa2 * aff15
            + 3.0 * app14 * ajj15 * app16
        )
        p2 = (
            (6.0 * app21 * aaa2 * aff15 * ass16 * pw_abb9_4) / pw_abb8_4
            - 4.0 * aff05 * aff10 * ass16 * bmm34 * bmm35
            + 6.0 * app08 * abb3 * app10 * ass16 * bmm34 * bmm35
            - 6.0 * bjj24 * ajj15 * app16 * bmm34 * bmm35
            - 8.0 * app21 * aaa2 * aff15 * ass16 * ass28 * aff17
            - 3.0 * aff14 * aaa2 * aff15 * ass16 * ass28 * aff17
            + 3.0 * bjj26 * ajj15 * app16 * ass16 * ass28 * aff17
            + 10.0 * app08 * abb3 * app10 * ass28 * aff17
            - 12.0 * bjj08 * att19 * bjj11 * ass28 * aff17
            + 4.0 * app21 * aaa2 * aff15 * ass16 * aff17
            - 3.0 * aff14 * aaa2 * aff15 * ass16 * aff17
            + 3.0 * bjj26 * ajj15 * app16 * ass16 * aff17
            + 10.0 * app08 * abb3 * app10 * aff17
            - 12.0 * bjj08 * att19 * bjj11 * aff17
            + 8.0 * aff05 * aff10 * ass16 * abb8 * abb9
            - 12.0 * app08 * abb3 * app10 * ass16 * abb8 * abb9
            + 6.0 * aff14 * aaa2 * aff15 * abb8 * abb9
            - 21.0 * bjj26 * ajj15 * app16 * abb8 * abb9
            + 12.0 * bjj24 * ajj15 * app16 * abb8 * abb9
            + 15.0 * bjj18 * azz19 * bjj21 * abb8 * abb9
            + 4.0 * aff05 * aff10 * ass16 * ass23 * abb9
            - 6.0 * app08 * abb3 * app10 * ass16 * ass23 * abb9
            - 6.0 * aff14 * aaa2 * aff15 * ass23 * abb9
            + 21.0 * bjj26 * ajj15 * app16 * ass23 * abb9
            + 6.0 * bjj24 * ajj15 * app16 * ass23 * abb9
            - 15.0 * bjj18 * azz19 * bjj21 * ass23 * abb9
            + 4.0 * app21 * aaa2 * aff15 * ass16 * aff13
            - 3.0 * aff14 * aaa2 * aff15 * ass16 * aff13
            + 3.0 * bjj26 * ajj15 * app16 * ass16 * aff13
            + 10.0 * app08 * abb3 * app10 * aff13
            - 12.0 * bjj08 * att19 * bjj11 * aff13
            + 2.0 * app21 * aaa2 * aff15 * ass16
            + 3.0 * aff14 * aaa2 * aff15 * ass16
            - 3.0 * bjj26 * ajj15 * app16 * ass16
            - 10.0 * app08 * abb3 * app10
            + 12.0 * bjj08 * att19 * bjj11
            - (4.0 * aqq03) / aqq05
            + (44.0 * pw_exp1_n4tm4p * abb3) / aqq05**2
            - (88.0 * pw_exp1_n6tm6p * att19) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 6.0)) / pw_aqq05_4
        )
        q2 = (
            (-(6.0 * aff05 * arr12 * pw_abb9_4) / pw_abb8_4)
            - (2.0 * aff14 * aaa2 * arr07 * pw_abb9_3) / pw_abb8_3
            + (8.0 * aff05 * arr12 * aff17) / aff13
            - 4.0 * aff05 * arr12 * aff17
            + 4.0 * aff14 * aaa2 * arr07 * abb8 * abb9
            + (2.0 * aff14 * aaa2 * arr07 * abb9) / abb8
            - 4.0 * aff05 * arr12 * aff13
            - 2.0 * aff05 * arr12
        )
        r2 = (
            (6.0 * aff05 * aff10 * ass16 * pw_abb9_4) / pw_abb8_4
            + 2.0 * aff14 * aaa2 * aff15 * ass16 * bmm34 * bmm35
            - 4.0 * bll16 * abb3 * app10 * bmm34 * bmm35
            - 8.0 * aff05 * aff10 * ass16 * ass28 * aff17
            + 2.0 * aff14 * aaa2 * aff15 * ass28 * aff17
            - 3.0 * app14 * ajj15 * app16 * ass28 * aff17
            + 4.0 * aff05 * aff10 * ass16 * aff17
            + 2.0 * aff14 * aaa2 * aff15 * aff17
            - 3.0 * app14 * ajj15 * app16 * aff17
            - 4.0 * aff14 * aaa2 * aff15 * ass16 * abb8 * abb9
            + 8.0 * bll16 * abb3 * app10 * abb8 * abb9
            - 2.0 * aff14 * aaa2 * aff15 * ass16 * ass23 * abb9
            + 4.0 * bll16 * abb3 * app10 * ass23 * abb9
            + 4.0 * aff05 * aff10 * ass16 * aff13
            + 2.0 * aff14 * aaa2 * aff15 * aff13
            - 3.0 * app14 * ajj15 * app16 * aff13
            + 2.0 * aff05 * aff10 * ass16
            - 2.0 * aff14 * aaa2 * aff15
            + 3.0 * app14 * ajj15 * app16
        )
        bss21 = 2.0 * aff14 * abb3 * aff15 - 3.0 * bjj26 * att19 * app16
        bss23 = -abb4 * aaa2 * abb6
        bss25 = aii11 + bss23
        bss26 = aii11 + bss23 - aff14 * ajj15 * aff15
        bss29 = bss25**2
        bss33 = (
            (-4.0 * aff14 * aaa2 * aff15)
            + 18.0 * bjj26 * ajj15 * app16
            - (15.0 * pw_exp1_aaa1p6abb5 * _rpow(aaa2, 5.0)) / _rpow(agg15, 7.0)
        )
        s2 = (
            (-(6.0 * aff05 * aff10 * bss29 * pw_abb9_4) / pw_abb8_4)
            - 2.0 * aff14 * aaa2 * aff15 * bss29 * bmm34 * bmm35
            + 2.0 * aff05 * aff10 * bss26 * bmm34 * bmm35
            + 8.0 * app08 * abb3 * app10 * bss25 * bmm34 * bmm35
            + 8.0 * aff05 * aff10 * bss29 * ass28 * aff17
            + aff14 * aaa2 * aff15 * bss26 * ass28 * aff17
            - 4.0 * aff14 * aaa2 * aff15 * bss25 * ass28 * aff17
            + 6.0 * bjj26 * ajj15 * app16 * bss25 * ass28 * aff17
            + 2.0 * abb4 * abb6 * bss21 * ass28 * aff17
            - 2.0 * bjj08 * att19 * bjj11 * ass28 * aff17
            - 4.0 * aff05 * aff10 * bss29 * aff17
            + aff14 * aaa2 * aff15 * bss26 * aff17
            - 4.0 * aff14 * aaa2 * aff15 * bss25 * aff17
            + 6.0 * bjj26 * ajj15 * app16 * bss25 * aff17
            + 2.0 * abb4 * abb6 * bss21 * aff17
            - 2.0 * bjj08 * att19 * bjj11 * aff17
            + 4.0 * aff14 * aaa2 * aff15 * bss29 * abb8 * abb9
            - 4.0 * aff05 * aff10 * bss26 * abb8 * abb9
            - 16.0 * app08 * abb3 * app10 * bss25 * abb8 * abb9
            - bss33 * abb8 * abb9
            + 2.0 * aff14 * aaa2 * aff15 * bss29 * ass23 * abb9
            - 2.0 * aff05 * aff10 * bss26 * ass23 * abb9
            - 8.0 * app08 * abb3 * app10 * bss25 * ass23 * abb9
            + bss33 * ass23 * abb9
            - 4.0 * aff05 * aff10 * bss29 * aff13
            + aff14 * aaa2 * aff15 * bss26 * aff13
            - 4.0 * aff14 * aaa2 * aff15 * bss25 * aff13
            + 6.0 * bjj26 * ajj15 * app16 * bss25 * aff13
            + 2.0 * abb4 * abb6 * bss21 * aff13
            - 2.0 * bjj08 * att19 * bjj11 * aff13
            - 2.0 * aff05 * aff10 * bss29
            - aff14 * aaa2 * aff15 * bss26
            + 4.0 * aff14 * aaa2 * aff15 * bss25
            - 6.0 * bjj26 * ajj15 * app16 * bss25
            - 2.0 * abb4 * abb6 * bss21
            + 2.0 * bjj08 * att19 * bjj11
            - (4.0 * aqq03) / aqq05
            + (44.0 * pw_exp1_n4tm4p * abb3) / aqq05**2
            - (88.0 * pw_exp1_n6tm6p * att19) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 6.0)) / pw_aqq05_4
        )
        btt24 = _rpow(aaa2, 6.0)
        t2 = (
            (-(6.0 * bjj14 * ajj15 * app10 * pw_abb9_4) / pw_abb8_4)
            + 12.0 * app21 * abb3 * aff15 * bkk33 * bkk34
            - 12.0 * bjj24 * att19 * app16 * bkk33 * bkk34
            - 7.0 * aff05 * aaa2 * aff10 * aqq27 * aff17
            + 8.0 * bjj14 * ajj15 * app10 * aqq27 * aff17
            + 22.0 * app08 * ajj15 * app10 * aqq27 * aff17
            - 15.0 * bjj08 * azz19 * bjj11 * aqq27 * aff17
            - 7.0 * aff05 * aaa2 * aff10 * aff17
            - 4.0 * bjj14 * ajj15 * app10 * aff17
            + 22.0 * app08 * ajj15 * app10 * aff17
            - 15.0 * bjj08 * azz19 * bjj11 * aff17
            - abb4 * abb6 * abb8 * abb9
            - 24.0 * app21 * abb3 * aff15 * abb8 * abb9
            + 13.0 * aff14 * abb3 * aff15 * abb8 * abb9
            - 27.0 * bjj26 * att19 * app16 * abb8 * abb9
            + 24.0 * bjj24 * att19 * app16 * abb8 * abb9
            + 15.0 * bjj18 * btt24 * bjj21 * abb8 * abb9
            + abb4 * abb6 * agg17 * abb9
            - 12.0 * app21 * abb3 * aff15 * agg17 * abb9
            - 13.0 * aff14 * abb3 * aff15 * agg17 * abb9
            + 27.0 * bjj26 * att19 * app16 * agg17 * abb9
            + 12.0 * bjj24 * att19 * app16 * agg17 * abb9
            - 15.0 * bjj18 * btt24 * bjj21 * agg17 * abb9
            - 7.0 * aff05 * aaa2 * aff10 * aff13
            - 4.0 * bjj14 * ajj15 * app10 * aff13
            + 22.0 * app08 * ajj15 * app10 * aff13
            - 15.0 * bjj08 * azz19 * bjj11 * aff13
            + 7.0 * aff05 * aaa2 * aff10
            - 2.0 * bjj14 * ajj15 * app10
            - 22.0 * app08 * ajj15 * app10
            + 15.0 * bjj08 * azz19 * bjj11
            - (8.0 * aqq03 * aaa2) / aqq05
            + (56.0 * pw_exp1_n4tm4p * ajj15) / aqq05**2
            - (96.0 * pw_exp1_n6tm6p * azz19) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 7.0)) / pw_aqq05_4
        )
        u2 = (
            (-(6.0 * app21 * abb3 * aff15 * pw_abb9_4) / pw_abb8_4)
            + 6.0 * aff05 * aaa2 * aff10 * bkk33 * bkk34
            - 6.0 * bll16 * ajj15 * app10 * bkk33 * bkk34
            - abb4 * abb6 * aqq27 * aff17
            + 8.0 * app21 * abb3 * aff15 * aqq27 * aff17
            + 4.0 * aff14 * abb3 * aff15 * aqq27 * aff17
            - 3.0 * app14 * att19 * app16 * aqq27 * aff17
            - abb4 * abb6 * aff17
            - 4.0 * app21 * abb3 * aff15 * aff17
            + 4.0 * aff14 * abb3 * aff15 * aff17
            - 3.0 * app14 * att19 * app16 * aff17
            - 12.0 * aff05 * aaa2 * aff10 * abb8 * abb9
            + 12.0 * bll16 * ajj15 * app10 * abb8 * abb9
            - 6.0 * aff05 * aaa2 * aff10 * agg17 * abb9
            + 6.0 * bll16 * ajj15 * app10 * agg17 * abb9
            - abb4 * abb6 * aff13
            - 4.0 * app21 * abb3 * aff15 * aff13
            + 4.0 * aff14 * abb3 * aff15 * aff13
            - 3.0 * app14 * att19 * app16 * aff13
            + abb4 * abb6
            - 2.0 * app21 * abb3 * aff15
            - 4.0 * aff14 * abb3 * aff15
            + 3.0 * app14 * att19 * app16
        )
        v2 = (
            (6.0 * app21 * abb3 * aff15 * avv19 * pw_abb9_4) / pw_abb8_4
            - 6.0 * aff05 * aaa2 * aff10 * avv19 * bmm34 * bmm35
            + 6.0 * app08 * ajj15 * app10 * avv19 * bmm34 * bmm35
            - 6.0 * bjj24 * att19 * app16 * bmm34 * bmm35
            + abb4 * abb6 * avv19 * ass28 * aff17
            - 8.0 * app21 * abb3 * aff15 * avv19 * ass28 * aff17
            - 4.0 * aff14 * abb3 * aff15 * avv19 * ass28 * aff17
            + 3.0 * bjj26 * att19 * app16 * avv19 * ass28 * aff17
            + 12.0 * app08 * ajj15 * app10 * ass28 * aff17
            - 12.0 * bjj08 * azz19 * bjj11 * ass28 * aff17
            + abb4 * abb6 * avv19 * aff17
            + 4.0 * app21 * abb3 * aff15 * avv19 * aff17
            - 4.0 * aff14 * abb3 * aff15 * avv19 * aff17
            + 3.0 * bjj26 * att19 * app16 * avv19 * aff17
            + 12.0 * app08 * ajj15 * app10 * aff17
            - 12.0 * bjj08 * azz19 * bjj11 * aff17
            + 12.0 * aff05 * aaa2 * aff10 * avv19 * abb8 * abb9
            - 12.0 * app08 * ajj15 * app10 * avv19 * abb8 * abb9
            + 9.0 * aff14 * abb3 * aff15 * abb8 * abb9
            - 24.0 * bjj26 * att19 * app16 * abb8 * abb9
            + 12.0 * bjj24 * att19 * app16 * abb8 * abb9
            + 15.0 * bjj18 * btt24 * bjj21 * abb8 * abb9
            + 6.0 * aff05 * aaa2 * aff10 * avv19 * ass23 * abb9
            - 6.0 * app08 * ajj15 * app10 * avv19 * ass23 * abb9
            - 9.0 * aff14 * abb3 * aff15 * ass23 * abb9
            + 24.0 * bjj26 * att19 * app16 * ass23 * abb9
            + 6.0 * bjj24 * att19 * app16 * ass23 * abb9
            - 15.0 * bjj18 * btt24 * bjj21 * ass23 * abb9
            + abb4 * abb6 * avv19 * aff13
            + 4.0 * app21 * abb3 * aff15 * avv19 * aff13
            - 4.0 * aff14 * abb3 * aff15 * avv19 * aff13
            + 3.0 * bjj26 * att19 * app16 * avv19 * aff13
            + 12.0 * app08 * ajj15 * app10 * aff13
            - 12.0 * bjj08 * azz19 * bjj11 * aff13
            - abb4 * abb6 * avv19
            + 2.0 * app21 * abb3 * aff15 * avv19
            + 4.0 * aff14 * abb3 * aff15 * avv19
            - 3.0 * bjj26 * att19 * app16 * avv19
            - 12.0 * app08 * ajj15 * app10
            + 12.0 * bjj08 * azz19 * bjj11
            - (8.0 * aqq03 * aaa2) / aqq05
            + (56.0 * pw_exp1_n4tm4p * ajj15) / aqq05**2
            - (96.0 * pw_exp1_n6tm6p * azz19) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 7.0)) / pw_aqq05_4
        )
        w2 = (
            (-(6.0 * aff05 * aaa2 * aff10 * pw_abb9_4) / pw_abb8_4)
            + 2.0 * abb4 * abb6 * bkk33 * bkk34
            - 2.0 * aff14 * abb3 * aff15 * bkk33 * bkk34
            + (8.0 * aff05 * aaa2 * aff10 * aff17) / aff13
            - 4.0 * aff05 * aaa2 * aff10 * aff17
            - 4.0 * abb4 * abb6 * abb8 * abb9
            + 4.0 * aff14 * abb3 * aff15 * abb8 * abb9
            - 2.0 * abb4 * abb6 * agg17 * abb9
            + 2.0 * aff14 * abb3 * aff15 * agg17 * abb9
            - 4.0 * aff05 * aaa2 * aff10 * aff13
            - 2.0 * aff05 * aaa2 * aff10
        )
        x2 = (
            (6.0 * aff05 * aaa2 * aff10 * avv19 * pw_abb9_4) / pw_abb8_4
            - 2.0 * abb4 * abb6 * avv19 * bmm34 * bmm35
            + 2.0 * aff14 * abb3 * aff15 * avv19 * bmm34 * bmm35
            - 4.0 * bll16 * ajj15 * app10 * bmm34 * bmm35
            - 8.0 * aff05 * aaa2 * aff10 * avv19 * ass28 * aff17
            + 3.0 * aff14 * abb3 * aff15 * ass28 * aff17
            - 3.0 * app14 * att19 * app16 * ass28 * aff17
            + 4.0 * aff05 * aaa2 * aff10 * avv19 * aff17
            + 3.0 * aff14 * abb3 * aff15 * aff17
            - 3.0 * app14 * att19 * app16 * aff17
            + 4.0 * abb4 * abb6 * avv19 * abb8 * abb9
            - 4.0 * aff14 * abb3 * aff15 * avv19 * abb8 * abb9
            + 8.0 * bll16 * ajj15 * app10 * abb8 * abb9
            + 2.0 * abb4 * abb6 * avv19 * ass23 * abb9
            - 2.0 * aff14 * abb3 * aff15 * avv19 * ass23 * abb9
            + 4.0 * bll16 * ajj15 * app10 * ass23 * abb9
            + 4.0 * aff05 * aaa2 * aff10 * avv19 * aff13
            + 3.0 * aff14 * abb3 * aff15 * aff13
            - 3.0 * app14 * att19 * app16 * aff13
            + 2.0 * aff05 * aaa2 * aff10 * avv19
            - 3.0 * aff14 * abb3 * aff15
            + 3.0 * app14 * att19 * app16
        )
        byy24 = 2.0 * aff14 * ajj15 * aff15 - 3.0 * bjj26 * azz19 * app16
        byy35 = (
            (-6.0 * aff14 * abb3 * aff15)
            + 21.0 * bjj26 * att19 * app16
            - (15.0 * pw_exp1_aaa1p6abb5 * _rpow(aaa2, 6.0)) / _rpow(agg15, 7.0)
        )
        y2 = (
            (-(6.0 * aff05 * aaa2 * aff10 * bss29 * pw_abb9_4) / pw_abb8_4)
            + 2.0 * abb4 * abb6 * bss29 * bmm34 * bmm35
            - 2.0 * aff14 * abb3 * aff15 * bss29 * bmm34 * bmm35
            + 2.0 * aff05 * aaa2 * aff10 * bss26 * bmm34 * bmm35
            + 8.0 * app08 * ajj15 * app10 * bss25 * bmm34 * bmm35
            + 8.0 * aff05 * aaa2 * aff10 * bss29 * ass28 * aff17
            - abb4 * abb6 * bss26 * ass28 * aff17
            + aff14 * abb3 * aff15 * bss26 * ass28 * aff17
            - 6.0 * aff14 * abb3 * aff15 * bss25 * ass28 * aff17
            + 6.0 * bjj26 * att19 * app16 * bss25 * ass28 * aff17
            + abb4 * abb6 * byy24 * ass28 * aff17
            + abb4 * aaa2 * abb6 * bss21 * ass28 * aff17
            - 2.0 * bjj08 * azz19 * bjj11 * ass28 * aff17
            - 4.0 * aff05 * aaa2 * aff10 * bss29 * aff17
            - abb4 * abb6 * bss26 * aff17
            + aff14 * abb3 * aff15 * bss26 * aff17
            - 6.0 * aff14 * abb3 * aff15 * bss25 * aff17
            + 6.0 * bjj26 * att19 * app16 * bss25 * aff17
            + abb4 * abb6 * byy24 * aff17
            + abb4 * aaa2 * abb6 * bss21 * aff17
            - 2.0 * bjj08 * azz19 * bjj11 * aff17
            - 4.0 * abb4 * abb6 * bss29 * abb8 * abb9
            + 4.0 * aff14 * abb3 * aff15 * bss29 * abb8 * abb9
            - 4.0 * aff05 * aaa2 * aff10 * bss26 * abb8 * abb9
            - 16.0 * app08 * ajj15 * app10 * bss25 * abb8 * abb9
            - byy35 * abb8 * abb9
            - 2.0 * abb4 * abb6 * bss29 * ass23 * abb9
            + 2.0 * aff14 * abb3 * aff15 * bss29 * ass23 * abb9
            - 2.0 * aff05 * aaa2 * aff10 * bss26 * ass23 * abb9
            - 8.0 * app08 * ajj15 * app10 * bss25 * ass23 * abb9
            + byy35 * ass23 * abb9
            - 4.0 * aff05 * aaa2 * aff10 * bss29 * aff13
            - abb4 * abb6 * bss26 * aff13
            + aff14 * abb3 * aff15 * bss26 * aff13
            - 6.0 * aff14 * abb3 * aff15 * bss25 * aff13
            + 6.0 * bjj26 * att19 * app16 * bss25 * aff13
            + abb4 * abb6 * byy24 * aff13
            + abb4 * aaa2 * abb6 * bss21 * aff13
            - 2.0 * bjj08 * azz19 * bjj11 * aff13
            - 2.0 * aff05 * aaa2 * aff10 * bss29
            + abb4 * abb6 * bss26
            - aff14 * abb3 * aff15 * bss26
            + 6.0 * aff14 * abb3 * aff15 * bss25
            - 6.0 * bjj26 * att19 * app16 * bss25
            - abb4 * abb6 * byy24
            - abb4 * aaa2 * abb6 * bss21
            + 2.0 * bjj08 * azz19 * bjj11
            - (8.0 * aqq03 * aaa2) / aqq05
            + (56.0 * pw_exp1_n4tm4p * ajj15) / aqq05**2
            - (96.0 * pw_exp1_n6tm6p * azz19) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 7.0)) / pw_aqq05_4
        )
        bzz7 = abb8**2
        bzz9 = abb9**2
        z2 = (
            (-(6.0 * abb4 * abb6 * pw_abb9_4) / pw_abb8_4)
            + (8.0 * abb4 * abb6 * bzz9) / bzz7
            - 4.0 * abb4 * abb6 * bzz9
            - 4.0 * abb4 * abb6 * bzz7
            - 2.0 * abb4 * abb6
        )
        a3 = (
            (6.0 * abb4 * abb6 * aii12 * pw_abb9_4) / pw_abb8_4
            - (2.0 * aff14 * abb3 * aii17 * pw_abb9_3) / pw_abb8_3
            - (8.0 * abb4 * abb6 * aii12 * aff17) / aff13
            + 4.0 * abb4 * abb6 * aii12 * aff17
            + 4.0 * aff14 * abb3 * aii17 * abb8 * abb9
            + (2.0 * aff14 * abb3 * aii17 * abb9) / abb8
            + 4.0 * abb4 * abb6 * aii12 * aff13
            + 2.0 * abb4 * abb6 * aii12
        )
        cbb09 = 1.0 / _rpow(agg15, 5.0)
        cbb18 = 2.0 * aff14 * abb3 * aii17 - 3.0 * app14 * att19 * cbb09
        cbb24 = aii11 + ayy14 - aff14 * pw_aaa2_3 * aii17
        b3 = (
            (-(6.0 * abb4 * abb6 * ayy24 * pw_abb9_4) / pw_abb8_4)
            + 2.0 * abb4 * abb6 * cbb24 * bmm34 * bmm35
            + 4.0 * aff14 * abb3 * aii17 * ayy16 * bmm34 * bmm35
            + 8.0 * abb4 * abb6 * ayy24 * ass28 * aff17
            + cbb18 * ass28 * aff17
            - 4.0 * abb4 * abb6 * ayy24 * aff17
            + cbb18 * aff17
            - 4.0 * abb4 * abb6 * cbb24 * abb8 * abb9
            - 8.0 * aff14 * abb3 * aii17 * ayy16 * abb8 * abb9
            - 2.0 * abb4 * abb6 * cbb24 * ass23 * abb9
            - 4.0 * aff14 * abb3 * aii17 * ayy16 * ass23 * abb9
            - 4.0 * abb4 * abb6 * ayy24 * aff13
            + cbb18 * aff13
            - 2.0 * abb4 * abb6 * ayy24
            - 2.0 * aff14 * abb3 * aii17
            + 3.0 * app14 * att19 * cbb09
        )
        ccc23 = aii11 + ayy14 + aff14 * ajj15 * aii17 - 3.0 * app14 * azz19 * cbb09
        ccc24 = _rpow_int(ayy16, 3)
        ccc28 = (
            (-4.0 * aff14 * abb3 * aii17)
            + 18.0 * app14 * att19 * cbb09
            - (15.0 * pw_exp1_aaa1p6abb5 * _rpow(aaa2, 6.0)) / _rpow(agg15, 7.0)
        )
        pw_aff04_3 = _rpow_int(aff04, 3)
        pw_aff04_4 = _rpow_int(aff04, 4)
        c3 = (
            (6.0 * abb4 * abb6 * ccc24 * pw_abb9_4) / pw_abb8_4
            - 6.0 * aff14 * abb3 * aii17 * ayy24 * bmm34 * bmm35
            - 6.0 * abb4 * abb6 * ayy16 * ayy17 * bmm34 * bmm35
            - 8.0 * abb4 * abb6 * ccc24 * ass28 * aff17
            + abb4 * abb6 * ccc23 * ass28 * aff17
            + 3.0 * aff14 * abb3 * aii17 * ayy17 * ass28 * aff17
            - 3.0 * cbb18 * ayy16 * ass28 * aff17
            + 4.0 * abb4 * abb6 * ccc24 * aff17
            + abb4 * abb6 * ccc23 * aff17
            + 3.0 * aff14 * abb3 * aii17 * ayy17 * aff17
            - 3.0 * cbb18 * ayy16 * aff17
            + 12.0 * aff14 * abb3 * aii17 * ayy24 * abb8 * abb9
            + 12.0 * abb4 * abb6 * ayy16 * ayy17 * abb8 * abb9
            - ccc28 * abb8 * abb9
            + 6.0 * aff14 * abb3 * aii17 * ayy24 * ass23 * abb9
            + 6.0 * abb4 * abb6 * ayy16 * ayy17 * ass23 * abb9
            + ccc28 * ass23 * abb9
            + 4.0 * abb4 * abb6 * ccc24 * aff13
            + abb4 * abb6 * ccc23 * aff13
            + 3.0 * aff14 * abb3 * aii17 * ayy17 * aff13
            - 3.0 * cbb18 * ayy16 * aff13
            + 2.0 * abb4 * abb6 * ccc24
            - abb4 * abb6 * ccc23
            - 3.0 * aff14 * abb3 * aii17 * ayy17
            + 3.0 * cbb18 * ayy16
            - (8.0 * abb1 * aaa2) / aff04
            + (56.0 * pw_exp1_n4tm4p * ajj15) / aff04**2
            - (96.0 * pw_exp1_n6tm6p * azz19) / pw_aff04_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 7.0)) / pw_aff04_4
        )
        cdd24 = _rpow(aaa2, 7.0)
        d3 = (
            (-(6.0 * bjj14 * att19 * app10 * pw_abb9_4) / pw_abb8_4)
            + 12.0 * app21 * ajj15 * aff15 * bkk33 * bkk34
            - 12.0 * bjj24 * azz19 * app16 * bkk33 * bkk34
            - 7.0 * aff05 * abb3 * aff10 * aqq27 * aff17
            + 8.0 * bjj14 * att19 * app10 * aqq27 * aff17
            + 22.0 * app08 * att19 * app10 * aqq27 * aff17
            - 15.0 * bjj08 * btt24 * bjj11 * aqq27 * aff17
            - 7.0 * aff05 * abb3 * aff10 * aff17
            - 4.0 * bjj14 * att19 * app10 * aff17
            + 22.0 * app08 * att19 * app10 * aff17
            - 15.0 * bjj08 * btt24 * bjj11 * aff17
            - abb4 * aaa2 * abb6 * abb8 * abb9
            - 24.0 * app21 * ajj15 * aff15 * abb8 * abb9
            + 13.0 * aff14 * ajj15 * aff15 * abb8 * abb9
            - 27.0 * bjj26 * azz19 * app16 * abb8 * abb9
            + 24.0 * bjj24 * azz19 * app16 * abb8 * abb9
            + 15.0 * bjj18 * cdd24 * bjj21 * abb8 * abb9
            + abb4 * aaa2 * abb6 * agg17 * abb9
            - 12.0 * app21 * ajj15 * aff15 * agg17 * abb9
            - 13.0 * aff14 * ajj15 * aff15 * agg17 * abb9
            + 27.0 * bjj26 * azz19 * app16 * agg17 * abb9
            + 12.0 * bjj24 * azz19 * app16 * agg17 * abb9
            - 15.0 * bjj18 * cdd24 * bjj21 * agg17 * abb9
            - 7.0 * aff05 * abb3 * aff10 * aff13
            - 4.0 * bjj14 * att19 * app10 * aff13
            + 22.0 * app08 * att19 * app10 * aff13
            - 15.0 * bjj08 * btt24 * bjj11 * aff13
            + 7.0 * aff05 * abb3 * aff10
            - 2.0 * bjj14 * att19 * app10
            - 22.0 * app08 * att19 * app10
            + 15.0 * bjj08 * btt24 * bjj11
            - (8.0 * aqq03 * abb3) / aqq05
            + (56.0 * pw_exp1_n4tm4p * att19) / aqq05**2
            - (96.0 * pw_exp1_n6tm6p * btt24) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 8.0)) / pw_aqq05_4
        )
        e3 = (
            (-(6.0 * app21 * ajj15 * aff15 * pw_abb9_4) / pw_abb8_4)
            + 6.0 * aff05 * abb3 * aff10 * bkk33 * bkk34
            - 6.0 * bll16 * att19 * app10 * bkk33 * bkk34
            - abb4 * aaa2 * abb6 * aqq27 * aff17
            + 8.0 * app21 * ajj15 * aff15 * aqq27 * aff17
            + 4.0 * aff14 * ajj15 * aff15 * aqq27 * aff17
            - 3.0 * app14 * azz19 * app16 * aqq27 * aff17
            - abb4 * aaa2 * abb6 * aff17
            - 4.0 * app21 * ajj15 * aff15 * aff17
            + 4.0 * aff14 * ajj15 * aff15 * aff17
            - 3.0 * app14 * azz19 * app16 * aff17
            - 12.0 * aff05 * abb3 * aff10 * abb8 * abb9
            + 12.0 * bll16 * att19 * app10 * abb8 * abb9
            - 6.0 * aff05 * abb3 * aff10 * agg17 * abb9
            + 6.0 * bll16 * att19 * app10 * agg17 * abb9
            - abb4 * aaa2 * abb6 * aff13
            - 4.0 * app21 * ajj15 * aff15 * aff13
            + 4.0 * aff14 * ajj15 * aff15 * aff13
            - 3.0 * app14 * azz19 * app16 * aff13
            + abb4 * aaa2 * abb6
            - 2.0 * app21 * ajj15 * aff15
            - 4.0 * aff14 * ajj15 * aff15
            + 3.0 * app14 * azz19 * app16
        )
        f3 = (
            (6.0 * app21 * ajj15 * aff15 * avv19 * pw_abb9_4) / pw_abb8_4
            - 6.0 * aff05 * abb3 * aff10 * avv19 * bmm34 * bmm35
            + 6.0 * app08 * att19 * app10 * avv19 * bmm34 * bmm35
            - 6.0 * bjj24 * azz19 * app16 * bmm34 * bmm35
            + abb4 * aaa2 * abb6 * avv19 * ass28 * aff17
            - 8.0 * app21 * ajj15 * aff15 * avv19 * ass28 * aff17
            - 4.0 * aff14 * ajj15 * aff15 * avv19 * ass28 * aff17
            + 3.0 * bjj26 * azz19 * app16 * avv19 * ass28 * aff17
            + 12.0 * app08 * att19 * app10 * ass28 * aff17
            - 12.0 * bjj08 * btt24 * bjj11 * ass28 * aff17
            + abb4 * aaa2 * abb6 * avv19 * aff17
            + 4.0 * app21 * ajj15 * aff15 * avv19 * aff17
            - 4.0 * aff14 * ajj15 * aff15 * avv19 * aff17
            + 3.0 * bjj26 * azz19 * app16 * avv19 * aff17
            + 12.0 * app08 * att19 * app10 * aff17
            - 12.0 * bjj08 * btt24 * bjj11 * aff17
            + 12.0 * aff05 * abb3 * aff10 * avv19 * abb8 * abb9
            - 12.0 * app08 * att19 * app10 * avv19 * abb8 * abb9
            + 9.0 * aff14 * ajj15 * aff15 * abb8 * abb9
            - 24.0 * bjj26 * azz19 * app16 * abb8 * abb9
            + 12.0 * bjj24 * azz19 * app16 * abb8 * abb9
            + 15.0 * bjj18 * cdd24 * bjj21 * abb8 * abb9
            + 6.0 * aff05 * abb3 * aff10 * avv19 * ass23 * abb9
            - 6.0 * app08 * att19 * app10 * avv19 * ass23 * abb9
            - 9.0 * aff14 * ajj15 * aff15 * ass23 * abb9
            + 24.0 * bjj26 * azz19 * app16 * ass23 * abb9
            + 6.0 * bjj24 * azz19 * app16 * ass23 * abb9
            - 15.0 * bjj18 * cdd24 * bjj21 * ass23 * abb9
            + abb4 * aaa2 * abb6 * avv19 * aff13
            + 4.0 * app21 * ajj15 * aff15 * avv19 * aff13
            - 4.0 * aff14 * ajj15 * aff15 * avv19 * aff13
            + 3.0 * bjj26 * azz19 * app16 * avv19 * aff13
            + 12.0 * app08 * att19 * app10 * aff13
            - 12.0 * bjj08 * btt24 * bjj11 * aff13
            - abb4 * aaa2 * abb6 * avv19
            + 2.0 * app21 * ajj15 * aff15 * avv19
            + 4.0 * aff14 * ajj15 * aff15 * avv19
            - 3.0 * bjj26 * azz19 * app16 * avv19
            - 12.0 * app08 * att19 * app10
            + 12.0 * bjj08 * btt24 * bjj11
            - (8.0 * aqq03 * abb3) / aqq05
            + (56.0 * pw_exp1_n4tm4p * att19) / aqq05**2
            - (96.0 * pw_exp1_n6tm6p * btt24) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 8.0)) / pw_aqq05_4
        )
        g3 = (
            (-(6.0 * aff05 * abb3 * aff10 * pw_abb9_4) / pw_abb8_4)
            + 2.0 * abb4 * aaa2 * abb6 * bkk33 * bkk34
            - 2.0 * aff14 * ajj15 * aff15 * bkk33 * bkk34
            + (8.0 * aff05 * abb3 * aff10 * aff17) / aff13
            - 4.0 * aff05 * abb3 * aff10 * aff17
            - 4.0 * abb4 * aaa2 * abb6 * abb8 * abb9
            + 4.0 * aff14 * ajj15 * aff15 * abb8 * abb9
            - 2.0 * abb4 * aaa2 * abb6 * agg17 * abb9
            + 2.0 * aff14 * ajj15 * aff15 * agg17 * abb9
            - 4.0 * aff05 * abb3 * aff10 * aff13
            - 2.0 * aff05 * abb3 * aff10
        )
        h3 = (
            (6.0 * aff05 * abb3 * aff10 * avv19 * pw_abb9_4) / pw_abb8_4
            - 2.0 * abb4 * aaa2 * abb6 * avv19 * bmm34 * bmm35
            + 2.0 * aff14 * ajj15 * aff15 * avv19 * bmm34 * bmm35
            - 4.0 * bll16 * att19 * app10 * bmm34 * bmm35
            - 8.0 * aff05 * abb3 * aff10 * avv19 * ass28 * aff17
            + 3.0 * aff14 * ajj15 * aff15 * ass28 * aff17
            - 3.0 * app14 * azz19 * app16 * ass28 * aff17
            + 4.0 * aff05 * abb3 * aff10 * avv19 * aff17
            + 3.0 * aff14 * ajj15 * aff15 * aff17
            - 3.0 * app14 * azz19 * app16 * aff17
            + 4.0 * abb4 * aaa2 * abb6 * avv19 * abb8 * abb9
            - 4.0 * aff14 * ajj15 * aff15 * avv19 * abb8 * abb9
            + 8.0 * bll16 * att19 * app10 * abb8 * abb9
            + 2.0 * abb4 * aaa2 * abb6 * avv19 * ass23 * abb9
            - 2.0 * aff14 * ajj15 * aff15 * avv19 * ass23 * abb9
            + 4.0 * bll16 * att19 * app10 * ass23 * abb9
            + 4.0 * aff05 * abb3 * aff10 * avv19 * aff13
            + 3.0 * aff14 * ajj15 * aff15 * aff13
            - 3.0 * app14 * azz19 * app16 * aff13
            + 2.0 * aff05 * abb3 * aff10 * avv19
            - 3.0 * aff14 * ajj15 * aff15
            + 3.0 * app14 * azz19 * app16
        )
        i3 = (
            (-(6.0 * aff05 * abb3 * aff10 * bss29 * pw_abb9_4) / pw_abb8_4)
            + 2.0 * abb4 * aaa2 * abb6 * bss29 * bmm34 * bmm35
            - 2.0 * aff14 * ajj15 * aff15 * bss29 * bmm34 * bmm35
            + 2.0 * aff05 * abb3 * aff10 * bss26 * bmm34 * bmm35
            + 8.0 * app08 * att19 * app10 * bss25 * bmm34 * bmm35
            + 8.0 * aff05 * abb3 * aff10 * bss29 * ass28 * aff17
            - abb4 * aaa2 * abb6 * bss26 * ass28 * aff17
            + aff14 * ajj15 * aff15 * bss26 * ass28 * aff17
            - 6.0 * aff14 * ajj15 * aff15 * bss25 * ass28 * aff17
            + 6.0 * bjj26 * azz19 * app16 * bss25 * ass28 * aff17
            + 4.0 * app08 * att19 * app10 * ass28 * aff17
            - 8.0 * bjj08 * btt24 * bjj11 * ass28 * aff17
            - 4.0 * aff05 * abb3 * aff10 * bss29 * aff17
            - abb4 * aaa2 * abb6 * bss26 * aff17
            + aff14 * ajj15 * aff15 * bss26 * aff17
            - 6.0 * aff14 * ajj15 * aff15 * bss25 * aff17
            + 6.0 * bjj26 * azz19 * app16 * bss25 * aff17
            + 4.0 * app08 * att19 * app10 * aff17
            - 8.0 * bjj08 * btt24 * bjj11 * aff17
            - 4.0 * abb4 * aaa2 * abb6 * bss29 * abb8 * abb9
            + 4.0 * aff14 * ajj15 * aff15 * bss29 * abb8 * abb9
            - 4.0 * aff05 * abb3 * aff10 * bss26 * abb8 * abb9
            - 16.0 * app08 * att19 * app10 * bss25 * abb8 * abb9
            + 6.0 * aff14 * ajj15 * aff15 * abb8 * abb9
            - 21.0 * bjj26 * azz19 * app16 * abb8 * abb9
            + 15.0 * bjj18 * cdd24 * bjj21 * abb8 * abb9
            - 2.0 * abb4 * aaa2 * abb6 * bss29 * ass23 * abb9
            + 2.0 * aff14 * ajj15 * aff15 * bss29 * ass23 * abb9
            - 2.0 * aff05 * abb3 * aff10 * bss26 * ass23 * abb9
            - 8.0 * app08 * att19 * app10 * bss25 * ass23 * abb9
            - 6.0 * aff14 * ajj15 * aff15 * ass23 * abb9
            + 21.0 * bjj26 * azz19 * app16 * ass23 * abb9
            - 15.0 * bjj18 * cdd24 * bjj21 * ass23 * abb9
            - 4.0 * aff05 * abb3 * aff10 * bss29 * aff13
            - abb4 * aaa2 * abb6 * bss26 * aff13
            + aff14 * ajj15 * aff15 * bss26 * aff13
            - 6.0 * aff14 * ajj15 * aff15 * bss25 * aff13
            + 6.0 * bjj26 * azz19 * app16 * bss25 * aff13
            + 4.0 * app08 * att19 * app10 * aff13
            - 8.0 * bjj08 * btt24 * bjj11 * aff13
            - 2.0 * aff05 * abb3 * aff10 * bss29
            + abb4 * aaa2 * abb6 * bss26
            - aff14 * ajj15 * aff15 * bss26
            + 6.0 * aff14 * ajj15 * aff15 * bss25
            - 6.0 * bjj26 * azz19 * app16 * bss25
            - 4.0 * app08 * att19 * app10
            + 8.0 * bjj08 * btt24 * bjj11
            - (8.0 * aqq03 * abb3) / aqq05
            + (56.0 * pw_exp1_n4tm4p * att19) / aqq05**2
            - (96.0 * pw_exp1_n6tm6p * btt24) / pw_aqq05_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 8.0)) / pw_aqq05_4
        )
        j3 = (
            (-(6.0 * abb4 * aaa2 * abb6 * pw_abb9_4) / pw_abb8_4)
            + (8.0 * abb4 * aaa2 * abb6 * bzz9) / bzz7
            - 4.0 * abb4 * aaa2 * abb6 * bzz9
            - 4.0 * abb4 * aaa2 * abb6 * bzz7
            - 2.0 * abb4 * aaa2 * abb6
        )
        k3 = (
            (6.0 * abb4 * aaa2 * bdd14 * bdd15 * pw_abb9_4) / pw_abb8_4
            - (2.0 * aff14 * ajj15 * bdd08 * pw_abb9_3) / pw_abb8_3
            - (8.0 * abb4 * aaa2 * bdd14 * bdd15 * aff17) / aff13
            + 4.0 * abb4 * aaa2 * bdd14 * bdd15 * aff17
            + 4.0 * aff14 * ajj15 * bdd08 * abb8 * abb9
            + (2.0 * aff14 * ajj15 * bdd08 * abb9) / abb8
            + 4.0 * abb4 * aaa2 * bdd14 * bdd15 * aff13
            + 2.0 * abb4 * aaa2 * bdd14 * bdd15
        )
        cll08 = 1.0 / _rpow(bdd07, 5.0)
        cll16 = aii11 + bhh13
        cll17 = cll16**2
        cll18 = 2.0 * aff14 * ajj15 * bdd08 - 3.0 * app14 * azz19 * cll08
        cll24 = aii11 + bhh13 - aff14 * ajj15 * bdd08
        l3 = (
            (-(6.0 * abb4 * aaa2 * bdd14 * cll17 * pw_abb9_4) / pw_abb8_4)
            + 2.0 * abb4 * aaa2 * bdd14 * cll24 * bmm34 * bmm35
            + 4.0 * aff14 * ajj15 * bdd08 * cll16 * bmm34 * bmm35
            + 8.0 * abb4 * aaa2 * bdd14 * cll17 * ass28 * aff17
            + cll18 * ass28 * aff17
            - 4.0 * abb4 * aaa2 * bdd14 * cll17 * aff17
            + cll18 * aff17
            - 4.0 * abb4 * aaa2 * bdd14 * cll24 * abb8 * abb9
            - 8.0 * aff14 * ajj15 * bdd08 * cll16 * abb8 * abb9
            - 2.0 * abb4 * aaa2 * bdd14 * cll24 * ass23 * abb9
            - 4.0 * aff14 * ajj15 * bdd08 * cll16 * ass23 * abb9
            - 4.0 * abb4 * aaa2 * bdd14 * cll17 * aff13
            + cll18 * aff13
            - 2.0 * abb4 * aaa2 * bdd14 * cll17
            - 2.0 * aff14 * ajj15 * bdd08
            + 3.0 * app14 * azz19 * cll08
        )
        cmm12 = -3.0 * app14 * azz19 * cbb09
        cmm16 = 2.0 * aff14 * ajj15 * aii17 + cmm12
        cmm23 = aii11 + ayy14 + aff14 * ajj15 * aii17 + cmm12
        cmm28 = (
            (-4.0 * aff14 * ajj15 * aii17)
            + 18.0 * app14 * azz19 * cbb09
            - (15.0 * pw_exp1_aaa1p6abb5 * _rpow(aaa2, 7.0)) / _rpow(agg15, 7.0)
        )
        m3 = (
            (6.0 * abb4 * aaa2 * abb6 * ccc24 * pw_abb9_4) / pw_abb8_4
            - 6.0 * aff14 * ajj15 * aii17 * ayy24 * bmm34 * bmm35
            - 6.0 * abb4 * aaa2 * abb6 * ayy16 * ayy17 * bmm34 * bmm35
            - 8.0 * abb4 * aaa2 * abb6 * ccc24 * ass28 * aff17
            + abb4 * aaa2 * abb6 * cmm23 * ass28 * aff17
            + 3.0 * aff14 * ajj15 * aii17 * ayy17 * ass28 * aff17
            - 3.0 * cmm16 * ayy16 * ass28 * aff17
            + 4.0 * abb4 * aaa2 * abb6 * ccc24 * aff17
            + abb4 * aaa2 * abb6 * cmm23 * aff17
            + 3.0 * aff14 * ajj15 * aii17 * ayy17 * aff17
            - 3.0 * cmm16 * ayy16 * aff17
            + 12.0 * aff14 * ajj15 * aii17 * ayy24 * abb8 * abb9
            + 12.0 * abb4 * aaa2 * abb6 * ayy16 * ayy17 * abb8 * abb9
            - cmm28 * abb8 * abb9
            + 6.0 * aff14 * ajj15 * aii17 * ayy24 * ass23 * abb9
            + 6.0 * abb4 * aaa2 * abb6 * ayy16 * ayy17 * ass23 * abb9
            + cmm28 * ass23 * abb9
            + 4.0 * abb4 * aaa2 * abb6 * ccc24 * aff13
            + abb4 * aaa2 * abb6 * cmm23 * aff13
            + 3.0 * aff14 * ajj15 * aii17 * ayy17 * aff13
            - 3.0 * cmm16 * ayy16 * aff13
            + 2.0 * abb4 * aaa2 * abb6 * ccc24
            - abb4 * aaa2 * abb6 * cmm23
            - 3.0 * aff14 * ajj15 * aii17 * ayy17
            + 3.0 * cmm16 * ayy16
            - (8.0 * abb1 * abb3) / aff04
            + (56.0 * pw_exp1_n4tm4p * pw_aaa2_4) / aff04**2
            - (96.0 * pw_exp1_n6tm6p * _rpow(aaa2, 6.0)) / pw_aff04_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 8.0)) / pw_aff04_4
        )
        cnn3 = abb8**2
        cnn5 = abb9**2
        n3 = (
            (-(6.0 * pw_abb9_4) / pw_abb8_4)
            + (8.0 * cnn5) / cnn3
            - 4.0 * cnn5
            - 4.0 * cnn3
            - 2.0
        )
        coo7 = abb8**2
        coo9 = abb9**2
        o3 = (
            (6.0 * bgg4 * pw_abb9_4) / pw_abb8_4
            - (8.0 * bgg4 * coo9) / coo7
            + 4.0 * bgg4 * coo9
            + 4.0 * bgg4 * coo7
            + 2.0 * bgg4
        )
        cpp06 = -aaa2 / (pw_exp1_t * bdd07)
        cpp08 = (cpp06 + aii11) ** 2
        cpp12 = aii11 + cpp06 - (pw_exp1_aaa1paff08 * pw_aaa2_3) / pw_bdd07_3
        p3 = (
            (-(6.0 * cpp08 * pw_abb9_4) / pw_abb8_4)
            + (2.0 * cpp12 * pw_abb9_3) / pw_abb8_3
            + (8.0 * cpp08 * aff17) / aff13
            - 4.0 * cpp08 * aff17
            - 4.0 * cpp12 * abb8 * abb9
            - (2.0 * cpp12 * abb9) / abb8
            - 4.0 * cpp08 * aff13
            - 2.0 * cpp08
        )
        cqq12 = -aff14 * ajj15 * bdd08
        cqq19 = bhh14 + bhh13
        cqq20 = _rpow_int(cqq19, 3)
        cqq21 = bhh14 + bhh13 + aff14 * ajj15 * bdd08 - 3.0 * app14 * azz19 * cll08
        cqq25 = bhh14 + bhh13 + cqq12
        cqq28 = 1.0 / aff13
        q3 = (
            (6.0 * cqq20 * pw_abb9_4) / pw_abb8_4
            - (6.0 * cqq19 * cqq25 * pw_abb9_3) / pw_abb8_3
            - 8.0 * cqq20 * cqq28 * aff17
            + cqq21 * cqq28 * aff17
            + 4.0 * cqq20 * aff17
            + cqq21 * aff17
            + 12.0 * cqq19 * cqq25 * abb8 * abb9
            + (6.0 * cqq19 * cqq25 * abb9) / abb8
            + 4.0 * cqq20 * aff13
            + cqq21 * aff13
            + 2.0 * cqq20
            - ann05 * ann06
            + abb4 * aaa2 * bdd14
            + cqq12
            + 3.0 * app14 * azz19 * cll08
        )
        crr18 = aii11 + aoo09 + aff14 * ajj15 * aii17 - 3.0 * app14 * azz19 * cbb09
        crr19 = _rpow_int(bii11, 4)
        crr21 = bii15**2
        crr25 = (
            aii11
            + aoo09
            - 3.0 * aff14 * ajj15 * aii17
            + 15.0 * app14 * azz19 * cbb09
            - (15.0 * pw_exp1_aaa1p6abb5 * _rpow(aaa2, 7.0)) / _rpow(agg15, 7.0)
        )
        crr28 = bii11**2
        r3 = (
            (-(6.0 * crr19 * pw_abb9_4) / pw_abb8_4)
            + (12.0 * crr28 * bii15 * pw_abb9_3) / pw_abb8_3
            - 3.0 * crr21 * ass28 * aff17
            + 8.0 * crr19 * ass28 * aff17
            - 4.0 * bii11 * crr18 * ass28 * aff17
            - 3.0 * crr21 * aff17
            - 4.0 * crr19 * aff17
            - 4.0 * bii11 * crr18 * aff17
            - 24.0 * crr28 * bii15 * abb8 * abb9
            - crr25 * abb8 * abb9
            - 12.0 * crr28 * bii15 * ass23 * abb9
            + crr25 * ass23 * abb9
            - 3.0 * crr21 * aff13
            - 4.0 * crr19 * aff13
            - 4.0 * bii11 * crr18 * aff13
            + 3.0 * crr21
            - 2.0 * crr19
            + 4.0 * bii11 * crr18
            - (8.0 * abb1 * abb3) / aff04
            + (56.0 * pw_exp1_n4tm4p * pw_aaa2_4) / aff04**2
            - (96.0 * pw_exp1_n6tm6p * _rpow(aaa2, 6.0)) / pw_aff04_3
            + (48.0 * pw_exp1_n8tm8p * _rpow(aaa2, 8.0)) / pw_aff04_4
        )
        L4 = np.column_stack(
            [
                j2,
                k2,
                l2,
                m2,
                n2,
                o2,
                p2,
                q2,
                r2,
                s2,
                t2,
                u2,
                v2,
                w2,
                x2,
                y2,
                z2,
                a3,
                b3,
                c3,
                d3,
                e3,
                f3,
                g3,
                h3,
                i3,
                j3,
                k3,
                l3,
                m3,
                n3,
                o3,
                p3,
                q3,
                r3,
            ]
        )
    return l0, L1, L2, L3, L4


def _r_tweedie(rng, mu, p: float, phi: float) -> np.ndarray:
    """mgcv ``rTweedie``: compound Poisson-Gamma deviates for 1 < p < 2 —
    ``N_i ~ Poisson(λ_i)`` jumps per row, each ``Gamma(shape, scale_i)``, summed
    (mgcv's ``C_psum``). R draws all ``rpois`` first, then every individual gamma
    jump in row order; reproducing that order makes this bit-exact via
    ``hea.R.rng`` (the earlier collapsed one-gamma-per-row form was Monte-Carlo).
    """
    mu = np.asarray(mu, dtype=float)
    if not (1.0 < p < 2.0):
        raise ValueError("p must be in (1,2)")
    if np.any(mu < 0):
        raise ValueError("mean, mu, must be non negative")
    if phi <= 0:
        raise ValueError("scale parameter must be positive")
    lam = _rpow(mu, 2.0 - p) / ((2.0 - p) * phi)
    shape = (2.0 - p) / (p - 1.0)
    scale = phi * (p - 1.0) * _rpow(mu, p - 1.0)
    n = mu.shape[0]
    N = np.asarray(rng.poisson(lam)).astype(np.int64)  # n Poisson jump counts
    gs = np.repeat(scale, N)  # scale_i repeated N_i×
    jumps = rng.gamma(shape, gs)  # Σ N_i gamma jumps
    y = np.zeros(n)
    np.add.at(y, np.repeat(np.arange(n), N), jumps)  # C_psum per row
    return y


class Tweedie(Family):
    """mgcv's ``Tweedie(p)``: the Tweedie EDF with a fixed power
    ``1 < p <= 2``, compound Poisson-Gamma below 2 and the Gamma at 2.

    Mean ``μ``, variance ``φ·μ^p``. Below ``p = 2`` the density mixes an
    exact point mass at ``y = 0`` with a continuous part on ``y > 0``;
    ``ls`` and ``aic`` evaluate it with mgcv's ``ldTweedie`` (the
    Dunn-Smyth series, the Gamma density at 2). For joint estimation of
    ``p`` with the smoothing parameters, use :class:`tw`.

    Default link is ``log``. Scale ``φ`` is unknown (Pearson/REML estimated).
    """

    canonical_link_name = "log"  # mgcv's default; no canonical link in the strict
    # EDF sense for non-integer p.
    # mgcv sets canonical="none" explicitly (gam.fit3.r:3105; tw
    # efam.r:3262): PIRLS runs full Newton even at the default log link.
    _newton_canonical = "none"
    scale_known = False

    def __init__(self, p: float, link=None):
        if p <= 1.0 or p > 2.0:
            raise ValueError("Only 1<p<=2 supported")
        self.p = float(p)
        super().__init__(link=link)

    @property
    def name(self) -> str:
        """``paste("Tweedie(", p, ")", sep = "")`` (gam.fit3.r:3102)."""
        return f"Tweedie({r_as_character_double(self.p)})"

    def variance(self, mu):
        return _rpow(mu, self.p)

    def dvar(self, mu):
        return self.p * _rpow(mu, self.p - 1.0)

    def d2var(self, mu):
        if self.p == 1.0:
            return 0.0 * np.asarray(mu, dtype=float)
        return self.p * (self.p - 1.0) * _rpow(mu, self.p - 2.0)

    def d3var(self, mu):
        if self.p == 1.0 or self.p == 2.0:
            return 0.0 * np.asarray(mu, dtype=float)
        return self.p * (self.p - 1.0) * (self.p - 2.0) * _rpow(mu, self.p - 3.0)

    def dev_resids(self, y, mu, wt, theta=None):
        """mgcv Tweedie ``dev.resids`` (gam.fit3.r:3066-3074):
        ``pmax(2*wt*(y*theta - kappa), 0)`` with ``y1 = y + (y == 0)``,
        ``theta = (y1^(1-p) - mu^(1-p))/(1-p)`` (``log(y1/mu)`` at ``p =
        1``) and ``kappa = (y^(2-p) - mu^(2-p))/(2-p)`` (``log(y1/mu)`` at
        ``p = 2``)."""
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        p = self.p
        y1 = y + (y == 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            if p == 1.0:
                th = np.log(y1 / mu)
            else:
                th = (_rpow(y1, 1.0 - p) - _rpow(mu, 1.0 - p)) / (1.0 - p)
            if p == 2.0:
                kappa = np.log(y1 / mu)
            else:
                kappa = (_rpow(y, 2.0 - p) - _rpow(mu, 2.0 - p)) / (2.0 - p)
        return r_pmax(2.0 * wt * (y * th - kappa), 0.0)

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the 'Tweedie' family")
        # mgcv: mustart = y + 0.1·(y==0) — bump only the zeros so log(μ)
        # stays finite (Tweedie gam.fit3.r:3078, tw efam.r:3234).
        return y + 0.1 * (y == 0.0)

    def validmu(self, mu):
        """``all(mu >= 0)`` (gam.fit3.r:3064); a NaN, which makes R's
        ``all`` NA and its fitter stop, counts as invalid."""
        return bool(np.all(np.asarray(mu, dtype=float) >= 0.0))

    def rd(self, rng, mu, wt, scale):
        # Tweedie rd (gam.fit3.r:3092-3100) / tw rd (efam.r:3245-3254):
        # rgamma(mu, shape = 1/scale, scale = mu*scale) at p = 2, else
        # rTweedie(mu, p, phi = scale). ``wt`` is in mgcv's signature but
        # unread: prior weights do not enter.
        if self.p == 2.0:
            mu = np.asarray(mu, dtype=float)
            return rng.gamma(shape=1.0 / scale, scale=mu * scale)
        return _r_tweedie(rng, mu, self.p, float(scale))

    def _log_density(self, y, mu, phi, p=None):
        """Per-observation log density at one ``phi``: mgcv's
        ``ldTweedie(y, mu, p, phi)[, 1]``. ``p`` defaults to the family's
        own power."""
        if p is None:
            p = self.p
        return _ld_tweedie_pphi(y, mu, p, float(phi))[:, 0]

    def aic(self, y, mu, dev, wt, n, theta=None):
        """mgcv ``Tweedie()$aic`` (gam.fit3.r): ``scale <- dev/sum(wt)``,
        then ``-2*sum(ldTweedie(y, mu, p, phi=scale)[, 1]*wt) + 2``."""
        wt = np.asarray(wt, dtype=float)
        phi = float(dev) / r_sum(wt)
        log_f = self._log_density(y, mu, phi)
        return -2.0 * r_sum(log_f * wt) + 2.0

    def ls_phi(self, y, wt, scale, n=None):
        """mgcv ``Tweedie()$ls``: ``colSums(w*ldTweedie(y, y, p,
        phi=scale))``, of which gam.fit3 reads the saturated log-likelihood
        and its first two derivatives in φ. The prior weight multiplies the
        log density at the unmodified φ."""
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        ld = _ld_tweedie_pphi(y, y, self.p, float(scale))
        return r_colsums(wt[:, None] * ld[:, :3])

    def ls(self, y, wt, scale):
        """:meth:`ls_phi` with the derivatives taken in log φ: ``(ls, φ·ls_φ,
        φ²·ls_φφ + φ·ls_φ)``."""
        LS = self.ls_phi(y, wt, scale)
        sc = float(scale)
        return np.array([LS[0], LS[1] * sc, LS[2] * (sc * sc) + LS[1] * sc])

    def __repr__(self):
        return f"Tweedie(p={self.p:.4g}, link={self.link.name})"


class tw(Tweedie):
    """Tweedie family with the power parameter ``p`` estimated jointly with
    the smoothing parameters — mgcv's ``tw()`` extended family.

    ``p`` is reparametrised through a scalar ``θ`` to keep the optimisation
    unconstrained:

        p(θ) = (a + b·exp(θ)) / (1 + exp(θ))    ⇒ p ∈ (a, b) as θ ∈ ℝ

    with default ``a = 1.01``, ``b = 1.99``. Initial p defaults to 1.5
    (mgcv's start) unless ``theta`` is passed (sets p = p(theta)).

    ``hea.gam`` estimates θ jointly with (ρ, log φ) in the analytical
    outer Newton (the family-generic Dd chain supplies the θ gradient
    and the analytic θ rows/cols of the REML Hessian — mgcv's gdi2
    ``D2``/``P2``/``ldet2`` blocks). The fitted ``p̂`` is stored on
    ``family.p``; the converged θ̂ on ``family.theta``.
    """

    name = "Tweedie"
    n_theta = 1

    # mgcv tw() okLinks (efam.r:3098-3101) — tw validates strictly,
    # UNLIKE fixed-p Tweedie() whose is.character fallback
    # (gam.fit3.r:3042-3045) accepts any make.link name (R-verified:
    # Tweedie(1.5, link="logit") constructs, tw(link="logit") errors).
    _OK_LINKS = ("log", "identity", "sqrt", "inverse")

    def __init__(
        self, theta: float | None = None, link=None, a: float = 1.01, b: float = 1.99
    ):
        if not (1.0 <= a < b <= 2.0):
            raise ValueError(f"tw() requires 1 ≤ a < b ≤ 2; got a={a!r}, b={b!r}")
        self.a = float(a)
        self.b = float(b)
        if theta is None:
            p_init = 1.5
            theta_init = float(np.log((p_init - self.a) / (self.b - p_init)))
        else:
            theta_init = float(theta)
            p_init = self._p_of_theta(theta_init)
        self.theta = theta_init
        super().__init__(p=p_init, link=link)
        if self.link.name not in self._OK_LINKS:
            raise ValueError(
                f'link "{self.link.name}" not available for tw family; '
                f"available links are {self._OK_LINKS}"
            )

    def validmu(self, mu):
        """``all(mu > 0)`` (efam.r:3137); a NaN counts as invalid."""
        return bool(np.all(np.asarray(mu, dtype=float) > 0.0))

    def _p_of_theta(self, theta: float) -> float:
        # mgcv's literal branch expressions (tw dev.resids/variance/Dd,
        # efam.r:3141-3149):
        #   p <- if (th>0) (b+a*exp(-th))/(1+exp(-th))
        #        else      (b*exp(th)+a)/(exp(th)+1)
        # as written: the deviance's y^(2-p) - mu^(2-p) cancels, so an ulp
        # in p shows in it
        th = float(theta)
        a, b = self.a, self.b
        if th > 0:
            e = r_exp(-th)
            return (b + a * e) / (1.0 + e)
        e = r_exp(th)
        return (b * e + a) / (e + 1.0)

    def dev_resids(self, y, mu, wt, theta=None):
        if theta is None:
            p = self.p
        else:
            th = float(np.atleast_1d(np.asarray(theta, dtype=float))[0])
            p = self._p_of_theta(th)
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        y1 = y + (y == 0.0)
        om1 = 1.0 - p
        tm = 2.0 - p
        t_term = (_rpow(y1, om1) - _rpow(mu, om1)) / om1
        kappa = (_rpow(y, tm) - _rpow(mu, tm)) / tm
        return r_pmax(2.0 * (y * t_term - kappa) * wt, 0.0)

    def dp_dtheta(self) -> float:
        """``dp/dθ`` — mgcv's ``dpth1`` literal branches (tw Dd,
        efam.r:3158-3159). Used by the outer Newton chain rule when
        joint-estimating θ_tw. R's ``^2`` is R_pow's ``x·x``."""
        th = float(self.theta)
        a, b = self.a, self.b
        if th > 0:
            e = r_exp(-th)
            d = 1.0 + e
            return e * (b - a) / (d * d)
        e = r_exp(th)
        d = e + 1.0
        return e * (b - a) / (d * d)

    def d2p_dtheta2(self) -> float:
        """``d²p/dθ²`` — mgcv's ``dpth2`` literal branches
        (efam.r:3160-3161); ``^3`` is R_pow's sequential ``x·x·x``."""
        th = float(self.theta)
        a, b = self.a, self.b
        if th > 0:
            e = r_exp(-th)
            d = e + 1.0
            return ((a - b) * e + (b - a) * r_exp(-2.0 * th)) / (d * d * d)
        e = r_exp(th)
        d = e + 1.0
        return ((a - b) * r_exp(2.0 * th) + (b - a) * e) / (d * d * d)

    def set_theta(self, theta) -> None:
        """Update θ (and the implied ``p``). Accepts a scalar or a 1-element
        array (consistent with the Family base ``n_theta``-array signature).
        """
        if hasattr(theta, "__len__"):
            if len(theta) != 1:
                raise ValueError(f"tw expects a single theta; got length {len(theta)}")
            theta = theta[0]
        self.theta = float(theta)
        self.p = self._p_of_theta(self.theta)

    def get_theta(self) -> np.ndarray:
        return np.array([self.theta], dtype=float)

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # tw postproc (efam.r:3237-3243): find.null.dev + "Tweedie(p=…)"
        # relabel with the fitted power rounded to 3 decimals.
        return {
            "null_deviance": find_null_dev(
                self,
                y,
                eta=linear_predictors,
                offset=offset,
                weights=prior_weights,
            ),
            "family_name": f"Tweedie(p={_paste_round(self.p, 3)})",
        }

    def aic(self, y, mu, dev, wt, n, theta=None):
        """mgcv ``tw()$aic`` (efam.r:3211-3219): ``p`` from ``theta`` (the
        family's own when none is given) by mgcv's two-branch expression,
        ``scale <- dev/sum(wt)``, then ``-2*sum(ldTweedie(y, mu, p,
        phi=scale)[, 1]*wt) + 2`` at ldTweedie's default ``a``, ``b``."""
        th = float(
            self.theta if theta is None else np.asarray(theta, dtype=float).ravel()[0]
        )
        a, b = self.a, self.b
        p = (
            (b + a * r_exp(-th)) / (1.0 + r_exp(-th))
            if th > 0
            else (b * r_exp(th) + a) / (r_exp(th) + 1.0)
        )
        wt = np.asarray(wt, dtype=float)
        phi = float(dev) / r_sum(wt)
        log_f = self._log_density(y, mu, phi, p=p)
        return -2.0 * r_sum(log_f * wt) + 2.0

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        """mgcv ``tw()$ls`` in dict form (efam.r:3221-3230): one
        ``ldTweedie(y, y, rho = log(scale), theta)`` in the working
        parameters, weighted and column-summed:

            ls = LS₁, lsth1 = (LS₄, LS₂), lsth2 = [[LS₅, LS₆], [LS₆, LS₃]]

        and ``LSTH1 = Ls[, c(4, 2)]``.

        ``lsth2`` gives gam.fit4's θ rows and columns of the REML Hessian:
        the ``−2·lsth2/γ`` ``ls2`` block for θ-θ and the
        ``−2·lsth2[θ,logφ]/γ`` cross for θ-log φ (gam.fit4.r:746,757).
        """
        saved = None
        if theta is not None:
            th = np.asarray(theta, dtype=float).reshape(-1)
            if not np.array_equal(th, self.get_theta()):
                saved = self.get_theta().copy()
                self.set_theta(th)
        try:
            # colSums accumulates each column in order
            yv = np.asarray(y, dtype=float)
            wv = np.asarray(wt, dtype=float)
            ld = _ld_tweedie_work(
                yv,
                yv,
                np.full(yv.shape, self.theta),
                np.full(yv.shape, math.log(scale)),
                self.a,
                self.b,
            )
            Ls = wv[:, None] * ld
            LS = np.array([_rsum(Ls[:, j]) for j in range(6)])
            lsth2 = np.array([[LS[4], LS[5]], [LS[5], LS[2]]])
            return {
                "ls": float(LS[0]),
                "lsth1": np.array([LS[3], LS[1]]),
                "lsth2": lsth2,
                "LSTH1": Ls[:, [3, 1]],
            }
        finally:
            if saved is not None:
                self.set_theta(saved)

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        """Tweedie deviance derivatives wrt μ and θ — full port of mgcv
        tw()$Dd (efam.r:3155-3210). Level 0 feeds ``initial.spg``; level
        1's ``Dmuth`` feeds the family-θ column of ``db.drho``
        (∂β̂/∂θ for the Vc/edf2 sp-uncertainty correction)."""
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        th = float(np.asarray(theta, dtype=float).ravel()[0])
        a, b = self.a, self.b
        if th > 0:
            p = (b + a * r_exp(-th)) / (1 + r_exp(-th))
            d1 = 1 + r_exp(-th)
            dpth1 = r_exp(-th) * (b - a) / (d1 * d1)
            d2 = r_exp(-th) + 1
            dpth2 = ((a - b) * r_exp(-th) + (b - a) * r_exp(-2 * th)) / (d2 * d2 * d2)
        else:
            p = (b * r_exp(th) + a) / (r_exp(th) + 1)
            d1 = r_exp(th) + 1
            dpth1 = r_exp(th) * (b - a) / (d1 * d1)
            d2 = r_exp(th) + 1
            dpth2 = ((a - b) * r_exp(2 * th) + (b - a) * r_exp(th)) / (d2 * d2 * d2)
        mu1p = _rpow(mu, 1 - p)
        mup = _rpow(mu, p)
        mupm1 = _rpow(mu, -1 - p)
        r = {}
        ymupi = y / mup
        r["Dmu"] = 2 * wt * (mu1p - ymupi)
        r["Dmu2"] = 2 * wt * (mupm1 * p * y + (1 - p) / mup)
        r["EDmu2"] = (2 * wt) / mup
        if level > 0:
            i1p = 1 / (1 - p)
            y1 = y + (y == 0)
            logmu = np.log(mu)
            logy1 = np.log(y1)
            y2p = _rpow(y, 2 - p)
            y2plogy = y2p * logy1
            mu2p = mu * mu1p
            mup1 = mupm1
            # (2-p)^2 / i1p^2: R_pow x·x on the scalar (arithmetic.c:204).
            tmp2 = (2 - p) * (2 - p)
            i1p2 = i1p * i1p
            r["Dth"] = (
                2
                * wt
                * (
                    (y2plogy - mu2p * logmu) / (2 - p)
                    + (y * mu1p * logmu - y2plogy) / (1 - p)
                    - (y2p - mu2p) / tmp2
                    + (y2p - y * mu1p) * i1p2
                )
                * dpth1
            )
            r["Dmuth"] = 2 * wt * logmu * (ymupi - mu1p) * dpth1
            r["Dmu3"] = -2 * wt * mup1 * p * (y / mu * (p + 1) + 1 - p)
            r["Dmu2th"] = (
                2
                * wt
                * (mup1 * y * (1 - p * logmu) - (logmu * (1 - p) + 1) / mup)
                * dpth1
            )
            r["EDmu3"] = -2 * wt * p * mup1
            r["EDmu2th"] = -2 * wt * logmu / mup * dpth1
        if level > 1:
            logmu2 = logmu**2
            mup2 = mup1 / mu
            r["Dmu4"] = 2 * wt * mup2 * p * (p + 1) * (y * (p + 2) / mu + 1 - p)
            y2plog2y = y2plogy * logy1
            tm2 = (2 - p) * (2 - p)
            tm3 = tm2 * (2 - p)
            om2 = (1 - p) * (1 - p)
            om3 = om2 * (1 - p)
            dpth1_2 = dpth1 * dpth1
            r["Dth2"] = (
                2
                * wt
                * (
                    (
                        (mu2p * logmu2 - y2plog2y) / (2 - p)
                        + (y2plog2y - y * mu1p * logmu2) / (1 - p)
                        + 2 * (y2plogy - mu2p * logmu) / tm2
                        + 2 * (y * mu1p * logmu - y2plogy) / om2
                        + 2 * (mu2p - y2p) / tm3
                        + 2 * (y2p - y * mu1p) / om3
                    )
                    * dpth1_2
                )
                + r["Dth"] * dpth2 / dpth1
            )
            r["Dmuth2"] = (
                2 * wt * ((mu1p * logmu2 - logmu2 * ymupi) * dpth1_2)
                + r["Dmuth"] * dpth2 / dpth1
            )
            r["Dmu2th2"] = (
                2
                * wt
                * (
                    (
                        mup1 * logmu * y * (logmu * p - 2)
                        + logmu / mup * (logmu * (1 - p) + 2)
                    )
                    * dpth1_2
                )
                + r["Dmu2th"] * dpth2 / dpth1
            )
            r["Dmu3th"] = (
                2
                * wt
                * mup1
                * (
                    y / mu * (logmu * (1 + p) * p - p - p - 1)
                    + logmu * (1 - p) * p
                    + p
                    - 1
                    + p
                )
                * dpth1
            )
        return r

    def __repr__(self):
        return f"tw(p={self.p:.4g}, link={self.link.name}, a={self.a!r}, b={self.b!r})"


class Scat(Family):
    """Scaled-t extended family — direct port of mgcv ``scat()``
    (efam.r:3552-3768).

    Likelihood (with location ``μ``, scale ``σ``, dof ``ν``):

        f(y | μ, ν, σ) ∝ σ⁻¹ · (1 + ((y-μ)/σ)² / ν)^{-(ν+1)/2}

    Parameters ν and σ are estimated jointly with the smoothing
    parameters (mgcv ``estimate.theta``). Internally stored in log-form
    with a lower-bound shift on ν:

        θ₀ = log(ν − min_df)        ⇒  ν = exp(θ₀) + min_df > min_df
        θ₁ = log(σ)                  ⇒  σ = exp(θ₁) > 0

    ``min_df`` (default 3) prevents degenerate ν → 2 where the variance
    blows up. Set higher when the data clearly aren't very heavy-tailed.

    Default link ``identity``; ``log`` and ``inverse`` are also accepted
    (mgcv ``okLinks``).
    """

    name = "scat"
    canonical_link_name = "identity"
    _newton_canonical = "none"  # efam.r:2641 (canonical=""); extended
    scale_known = True
    is_extended = True
    n_theta = 2

    _OK_LINKS = ("identity", "log", "inverse")

    def __init__(self, theta=None, link: str = "identity", min_df: float = 3.0):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for scat family; available '
                f"links are {self._OK_LINKS}"
            )
        # Match mgcv's ``min.df`` clamp + theta-sign decoding (efam.r:3576-3587):
        # * theta=None  → free θ, log-internal start (-2, -1)  → (ν=min_df+e⁻², σ=e⁻¹)
        # * theta given, all positive → fixed θ, n_theta=0
        # * theta given, any negative → free θ at |theta| as start
        # * if |theta[0]| ≤ min_df, lower min_df to 0.9·|theta[0]| with a warning.
        n_theta = 2
        if theta is not None and not np.any(np.asarray(theta) == 0.0):
            t = np.asarray(theta, dtype=float)
            if t.shape != (2,):
                raise ValueError(
                    f"scat theta must be a length-2 array (ν, σ); got shape {t.shape}"
                )
            if abs(t[0]) <= min_df:
                import warnings

                min_df = 0.9 * abs(t[0])
                warnings.warn(
                    "Supplied df below min.df. min.df reset",
                    stacklevel=2,
                )
            if np.any(t < 0):
                ini = np.array(
                    [np.log(abs(t[0]) - min_df), np.log(abs(t[1]))], dtype=float
                )
            else:
                ini = np.array([np.log(t[0] - min_df), np.log(t[1])], dtype=float)
                n_theta = 0
        else:
            ini = np.array([-2.0, -1.0], dtype=float)
        self.n_theta = int(n_theta)
        self.estimate_theta_callback = bool(n_theta > 0)
        self._min_df = float(min_df)
        self._theta = ini.copy()
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float)
        if v.shape != (2,):
            raise ValueError(
                f"Scat.set_theta expects length-2 array (log θ); got shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        """Return current θ. ``trans=True`` returns ``(ν, σ)`` on the
        original scale; ``trans=False`` returns the log-internal storage.
        Mirrors mgcv ``getTheta(trans=)``.
        """
        if trans:
            out = r_exp(self._theta).copy()
            out[0] += self._min_df
            return out
        return self._theta.copy()

    @property
    def min_df(self) -> float:
        return self._min_df

    def variance(self, mu):
        nu = np.float64(r_exp(self._theta[0]) + self._min_df)
        sig = np.float64(r_exp(self._theta[1]))
        return np.full(np.shape(mu), sig * sig * nu / max(nu - 2.0, 1e-10), dtype=float)

    def dvar(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d2var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def dev_resids(self, y, mu, wt, theta=None):
        # mgcv: wt * (ν+1) * log1p((1/ν) * ((y-μ)/σ)²)  (efam.r:3609-3614)
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        nu = np.float64(r_exp(th[0]) + self._min_df)
        sig = np.float64(r_exp(th[1]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        return wt * (nu + 1.0) * r_log1p((1.0 / nu) * ((y - mu) / sig) ** 2)

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(np.isnan(y)):
            raise ValueError("NA values not allowed for the scaled t family")
        # mgcv: mustart <- y + (y == 0) * 0.1   (efam.r:3736-3740)
        return y + (y == 0.0).astype(float) * 0.1

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(mu)))

    def aic(self, y, mu, dev, wt, n, theta=None):
        # mgcv: -2·logL = 2·Σ wt·[ -lgamma((ν+1)/2) + lgamma(ν/2)
        #                          + log(σ·sqrt(πν))
        #                          + (ν+1)·log1p(((y-μ)/σ)²/ν)/2 ]
        # (efam.r:3690-3697)
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        nu = np.float64(r_exp(th[0]) + self._min_df)
        sig = np.float64(r_exp(th[1]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        term = (
            -_r_lgamma((nu + 1.0) / 2.0)
            + _r_lgamma(nu / 2.0)
            + np.log(sig * np.sqrt(np.pi * nu))
            + (nu + 1.0) * r_log1p(((y - mu) / sig) ** 2 / nu) / 2.0
        )
        return 2.0 * r_sum(term * wt)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        """Saturated log-likelihood and θ-derivatives — mgcv ``ls`` for
        scat (efam.r:3699-3723). Returns a dict matching mgcv's shape:

            ls    : scalar saturated log-lik, Σᵢ wᵢ · ls_i(θ)
            lsth1 : (2,)   first derivatives wrt θ summed over i
            LSTH1 : (n,2)  per-obs first-derivative matrix
            lsth2 : (2,2)  Hessian wrt θ

        Used by ``_estimate_theta`` (Phase D). The base
        ``Family.ls(y, wt, scale)`` 3-vector signature is preserved for
        the standard families; extended-family callers test
        ``family.is_extended`` and dispatch here.
        """
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.asarray(wt, dtype=float)
        if w.size == 1:
            w = np.full(y.shape, float(w))
        nu = np.float64(r_exp(th[0]) + self._min_df)
        sig = np.float64(r_exp(th[1]))
        nu2 = nu - self._min_df  # = exp(th[0])
        nu2nu = nu2 / nu
        nu12 = (nu + 1.0) / 2.0
        term0 = (
            _r_lgamma(nu12) - _r_lgamma(nu / 2.0) - np.log(sig * _rpow(np.pi * nu, 0.5))
        )
        ls0 = float(r_sum(term0 * w))
        col0 = (
            nu2 * _r_digamma(nu12) / 2.0
            - nu2 * _r_digamma(nu / 2.0) / 2.0
            - 0.5 * nu2nu
        )
        LSTH = np.column_stack([w * col0, -1.0 * w])
        lsth = r_colsums(LSTH)
        d11 = (
            nu2 * nu2 * _polygamma(1, nu12) / 4.0
            + nu2 * _r_digamma(nu12) / 2.0
            - nu2 * nu2 * _polygamma(1, nu / 2.0) / 4.0
            - nu2 * _r_digamma(nu / 2.0) / 2.0
            + 0.5 * (nu2nu * nu2nu)
            - 0.5 * nu2nu
        )
        lsth2 = np.zeros((2, 2), dtype=float)
        lsth2[0, 0] = float(r_sum(d11 * w))
        return {"ls": ls0, "lsth1": lsth, "LSTH1": LSTH, "lsth2": lsth2}

    def ls(self, y, wt, scale):
        """Standard 3-vector ``ls`` contract: ``(ls0, d/dlogφ, d²/dlogφ²)``.

        Scat is ``scale_known = True`` — σ lives in θ, not φ — so the
        log-φ derivatives are identically zero, mirroring Poisson and
        Binomial. ``ls0`` is the saturated log-lik at μ=y under the
        current internal θ:

            ls0 = Σᵢ wᵢ · [lgamma((ν+1)/2) − lgamma(ν/2) − log(σ·√(πν))]

        The (y-μ)²/(σ²ν) term vanishes at μ=y so the saturated form
        carries only the normalising constants. ``_estimate_theta``
        (Phase D) reads the richer θ-derivative shape via
        :meth:`ls_extended` instead.
        """
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        nu = np.float64(r_exp(self._theta[0]) + self._min_df)
        sig = np.float64(r_exp(self._theta[1]))
        term = (
            _nmath._lgammafn(float((nu + 1.0) / 2.0))
            - _nmath._lgammafn(float(nu / 2.0))
            - math.log(sig * float(_rpow(np.pi * nu, 0.5)))
        )
        ls0 = r_sum(term * wt)
        return np.array([ls0, 0.0, 0.0], dtype=float)

    # ----- Dd: μ- and θ-derivatives of −logL  (mgcv efam.r:3616-3687) ---

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        min_df = self._min_df
        th = np.asarray(theta, dtype=float)
        nu = np.float64(r_exp(th[0]) + min_df)
        sig = np.float64(r_exp(th[1]))
        nu1 = nu + 1.0
        nu2 = nu - min_df
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        w = np.asarray(wt, dtype=float)
        ym = y - mu
        a = 1.0 + (ym / sig) ** 2 / nu
        nu1ym = nu1 * ym
        sig2a = sig * sig * a
        nusig2a = nu * sig2a
        f = nu1ym / nusig2a
        f1 = ym / nusig2a
        n = y.shape[0]

        oo: dict = {}
        oo["Dmu"] = -2.0 * w * f
        oo["Dmu2"] = 2.0 * w * nu1 * (1.0 / nusig2a - 2.0 * f1**2)
        EDmu2_scalar = 2.0 * nu1 / (sig * sig) / (nu + 3.0)
        oo["EDmu2"] = np.full(n, EDmu2_scalar, dtype=float)

        if level > 0:
            nu1nusig2a = nu1 / nusig2a
            nu2nu = nu2 / nu
            fym = f * ym
            ff1 = f * f1
            f1ym = f1 * ym
            fymf1 = fym * f1
            ymsig2a = ym / sig2a

            Dth = np.zeros((n, 2), dtype=float)
            Dmuth = np.zeros((n, 2), dtype=float)
            Dmu2th = np.zeros((n, 2), dtype=float)
            EDmu2th = np.zeros((n, 2), dtype=float)
            Dth[:, 0] = w * nu2 * (np.log(a) - fym / nu)
            Dth[:, 1] = -2.0 * w * fym
            Dmuth[:, 0] = 2.0 * w * (f - ymsig2a - fymf1) * nu2nu
            Dmuth[:, 1] = 4.0 * w * f * (1.0 - f1ym)
            Dmu3 = 4.0 * w * f * (3.0 / nusig2a - 4.0 * f1**2)
            Dmu2th[:, 0] = (
                2.0
                * w
                * (
                    -nu1nusig2a
                    + 1.0 / sig2a
                    + 5.0 * ff1
                    - 2.0 * f1ym / sig2a
                    - 4.0 * fymf1 * f1
                )
                * nu2nu
            )
            Dmu2th[:, 1] = 4.0 * w * (-nu1nusig2a + ff1 * 5.0 - 4.0 * ff1 * f1ym)
            EDmu3 = np.zeros(n, dtype=float)
            EDmu2th[:, 0] = (
                4.0 / (sig * sig * ((nu + 3.0) * (nu + 3.0))) * np.float64(r_exp(th[0]))
            )
            EDmu2th[:, 1] = -2.0 * oo["EDmu2"]

            oo["Dth"] = Dth
            oo["Dmuth"] = Dmuth
            oo["Dmu3"] = Dmu3
            oo["Dmu2th"] = Dmu2th
            oo["EDmu3"] = EDmu3
            oo["EDmu2th"] = EDmu2th

        if level > 1:
            nu1nu = nu1 / nu
            fymf1ym = fym * f1ym
            f1ymf1 = f1ym * f1

            Dmu4 = (
                12.0
                * w
                * (-nu1nusig2a / nusig2a + 8.0 * ff1 / nusig2a - 8.0 * ff1 * f1**2)
            )
            n2d = 3
            Dmu3th = np.zeros((n, 2), dtype=float)
            Dmu2th2 = np.zeros((n, n2d), dtype=float)
            Dmuth2 = np.zeros((n, n2d), dtype=float)
            Dth2 = np.zeros((n, n2d), dtype=float)

            Dmu3th[:, 0] = (
                4.0
                * w
                * (
                    -6.0 * f / nusig2a
                    + 3.0 * f1 / sig2a
                    + 18.0 * ff1 * f1
                    - 4.0 * f1ymf1 / sig2a
                    - 12.0 * nu1ym * _rpow_int(f1, 4)
                )
                * nu2nu
            )
            Dmu3th[:, 1] = (
                48.0 * w * f * (-1.0 / nusig2a + 3.0 * f1**2 - 2.0 * f1ymf1 * f1)
            )

            Dth2[:, 0] = w * (
                nu2 * np.log(a)
                + nu2nu
                * ym**2
                * (-2.0 * nu2 - nu1 + 2.0 * nu1 * nu2nu - nu1 * nu2nu * f1ym)
                / nusig2a
            )
            Dth2[:, 1] = 2.0 * w * (fym - ym * ymsig2a - fymf1ym) * nu2nu
            Dth2[:, 2] = 4.0 * w * fym * (1.0 - f1ym)

            term_a = 2.0 * nu2nu - 2.0 * nu1nu * nu2nu - 1.0 + nu1nu
            Dmuth2[:, 0] = (
                2.0
                * w
                * f1
                * nu2
                * (
                    term_a
                    - 2.0 * nu2nu * f1ym
                    + 4.0 * fym * nu2nu / nu
                    - fym / nu
                    - 2.0 * fymf1ym * nu2nu / nu
                )
            )
            Dmuth2[:, 1] = (
                4.0
                * w
                * (-f + ymsig2a + 3.0 * fymf1 - ymsig2a * f1ym - 2.0 * fymf1 * f1ym)
                * nu2nu
            )
            Dmuth2[:, 2] = 8.0 * w * f * (-1.0 + 3.0 * f1ym - 2.0 * f1ym**2)

            Dmu2th2[:, 0] = (
                2.0
                * w
                * nu2
                * (
                    -term_a
                    + 10.0 * nu2nu * f1ym
                    - 16.0 * fym * nu2nu / nu
                    - 2.0 * f1ym
                    + 5.0 * nu1nu * f1ym
                    - 8.0 * nu2nu * f1ym**2
                    + 26.0 * fymf1ym * nu2nu / nu
                    - 4.0 * nu1nu * f1ym**2
                    - 12.0 * nu1nu * nu2nu * _rpow_int(f1ym, 3)
                )
                / nusig2a
            )
            Dmu2th2[:, 1] = (
                4.0
                * w
                * (
                    nu1nusig2a
                    - 1.0 / sig2a
                    - 11.0 * nu1 * f1**2
                    + 5.0 * f1ym / sig2a
                    + 22.0 * nu1 * f1ymf1 * f1
                    - 4.0 * f1ym**2 / sig2a
                    - 12.0 * nu1 * f1ymf1**2
                )
                * nu2nu
            )
            Dmu2th2[:, 2] = (
                8.0
                * w
                * (
                    nu1nusig2a
                    - 11.0 * nu1 * f1**2
                    + 22.0 * nu1 * f1ymf1 * f1
                    - 12.0 * nu1 * f1ymf1**2
                )
            )

            oo["Dmu4"] = Dmu4
            oo["Dmu3th"] = Dmu3th
            oo["Dmu2th2"] = Dmu2th2
            oo["Dmuth2"] = Dmuth2
            oo["Dth2"] = Dth2

        return oo

    # ----- preinitialize / postproc / rd  (mgcv efam.r:3725-3757) -------

    def preinitialize(self, y) -> dict | None:
        # mgcv: when n.theta > 0, start with moderate ν and high σ:
        #   Theta <- c(1.5, log(0.8 * sd(y)))  (efam.r:3725-3734)
        # When all θ are user-fixed (n_theta = 0), no override.
        if self.n_theta > 0:
            y = np.asarray(y, dtype=float)
            sd_y = math.sqrt(r_var(y)) if y.size > 1 else 1.0
            sd_y = max(sd_y, 1e-10)  # guard against constant y
            return {"Theta": np.array([1.5, np.log(0.8 * sd_y)], dtype=float)}
        return None

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # scat postproc (efam.r:3742-3749): find.null.dev null deviance
        # + "Scaled t(ν,σ)" relabel, θ rounded to 3 decimals, ν > 999
        # reported as Inf.
        nu, sig = self.get_theta(trans=True)
        th = _nmath.fround_vec(np.array([nu, sig], dtype=float), 3)
        if th[0] > 999.0:
            th[0] = np.inf
        return {
            "null_deviance": find_null_dev(
                self,
                y,
                eta=linear_predictors,
                offset=offset,
                weights=prior_weights,
            ),
            "family_name": f"Scaled t({_paste_round(th, None)})",
        }

    def rd(self, rng, mu, wt, scale):
        nu, sig = self.get_theta(trans=True)
        n = np.asarray(mu, dtype=float).shape[0]
        return rng.standard_t(nu, size=n) * sig + np.asarray(mu, dtype=float)

    def __repr__(self):
        nu, sig = self.get_theta(trans=True)
        return (
            f"Scat(theta=({nu:.4g}, {sig:.4g}), "
            f"link={self.link.name}, min_df={self._min_df:g})"
        )


class nb(Family):
    """Negative binomial extended family — direct port of mgcv ``nb()``
    (efam.r:161-306).

    ``Var(y) = μ + μ²/Θ`` with the size parameter Θ estimated jointly
    with the smoothing parameters (θ = log Θ internally; scale fixed
    at 1 like Poisson).

    Constructor ``theta`` follows mgcv's sign convention:
    ``None``/``0`` → free θ starting at Θ=1; ``theta > 0`` → Θ fixed
    (``n_theta = 0``); ``theta < 0`` → free θ starting at ``|theta|``.
    Links: log (default), identity, sqrt.
    """

    name = "negative binomial"
    canonical_link_name = "log"
    _newton_canonical = "none"  # extended family: no Fisher shortcut.
    scale_known = True
    is_extended = True
    n_theta = 1

    _OK_LINKS = ("log", "identity", "sqrt")

    def __init__(self, theta: float | None = None, link: str = "log"):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for nb family; available '
                f"links are {self._OK_LINKS}"
            )
        n_theta = 1
        if theta is not None and theta != 0.0:
            if theta > 0:
                ini = float(np.log(theta))
                n_theta = 0
            else:
                ini = float(np.log(-theta))
        else:
            ini = 0.0
        self.n_theta = int(n_theta)
        self._theta = np.array([ini], dtype=float)
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape != (1,):
            raise ValueError(
                f"nb.set_theta expects a single log Θ; got shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        if trans:
            return r_exp(self._theta).copy()
        return self._theta.copy()

    def variance(self, mu):
        Th = float(r_exp(self._theta[0]))
        mu = np.asarray(mu, dtype=float)
        return mu + mu * mu / Th

    def dvar(self, mu):
        Th = float(r_exp(self._theta[0]))
        return 1.0 + 2.0 * np.asarray(mu, dtype=float) / Th

    def d2var(self, mu):
        Th = float(r_exp(self._theta[0]))
        return np.full_like(np.asarray(mu, dtype=float), 2.0 / Th)

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def dev_resids(self, y, mu, wt, theta=None):
        # mgcv (efam.r:199-205): 2·wt·[y·log(max(1,y)/μ)
        #                              − (y+Θ)·log((y+Θ)/(μ+Θ))]
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        Th = float(r_exp(np.asarray(th).reshape(-1)[0]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        return (
            2.0
            * wt
            * (
                y * np.log(np.maximum(1.0, y) / mu)
                - (y + Th) * np.log((y + Th) / (mu + Th))
            )
        )

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        # mgcv nb()$Dd verbatim (efam.r:207-237); θ = log Θ supplied.
        Th = float(r_exp(np.asarray(theta, dtype=float).reshape(-1)[0]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        yth = y + Th
        muth = mu + Th
        r = {}
        r["Dmu"] = 2.0 * wt * (yth / muth - y / mu)
        r["Dmu2"] = -2.0 * wt * (yth / muth**2 - y / mu**2)
        r["EDmu2"] = 2.0 * wt * (1.0 / mu - 1.0 / muth)
        if level > 0:
            r["Dth"] = -2.0 * wt * Th * (np.log(yth / muth) + (1.0 - yth / muth))
            r["Dmuth"] = 2.0 * wt * Th * (1.0 - yth / muth) / muth
            r["Dmu3"] = 4.0 * wt * (yth / _rpow_int(muth, 3) - y / _rpow_int(mu, 3))
            r["Dmu2th"] = 2.0 * wt * Th * (2.0 * yth / muth - 1.0) / muth**2
            r["EDmu2th"] = 2.0 * wt / muth**2
        if level > 1:
            r["Dmu4"] = (
                2.0 * wt * (6.0 * y / _rpow_int(mu, 4) - 6.0 * yth / _rpow_int(muth, 4))
            )
            r["Dth2"] = (
                -2.0
                * wt
                * Th
                * (
                    np.log(yth / muth)
                    + Th * yth / muth**2
                    - yth / muth
                    - 2.0 * Th / muth
                    + 1.0
                    + Th / yth
                )
            )
            r["Dmuth2"] = (
                2.0
                * wt
                * Th
                * (2.0 * Th * yth / muth**2 - yth / muth - 2.0 * Th / muth + 1.0)
                / muth
            )
            r["Dmu2th2"] = (
                2.0
                * wt
                * Th
                * (-6.0 * yth * Th / muth**2 + 2.0 * yth / muth + 4.0 * Th / muth - 1.0)
                / muth**2
            )
            r["Dmu3th"] = 4.0 * wt * Th * (1.0 - 3.0 * yth / muth) / _rpow_int(muth, 3)
        return r

    def aic(self, y, mu, dev, wt, n, theta=None):
        # mgcv nb()$aic (efam.r:239-246); `dev` is unused (Θ-form direct).
        # R-level lgamma is nmath lgammafn (see ls_extended note).
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        Th = float(r_exp(np.asarray(th).reshape(-1)[0]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        term = (
            (y + Th) * np.log(mu + Th)
            - y * np.log(mu)
            + _lgammafn_arr(y + 1.0)
            - Th * np.log(Th)
            + _nmath._lgammafn(Th)
            - _lgammafn_arr(Th + y)
        )
        return 2.0 * r_sum(term * wt)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        # mgcv nb()$ls (efam.r:248-275). scale is fixed at 1, so lsth1 is
        # the single θ derivative (no scale slot).
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        th0 = float(np.asarray(th).reshape(-1)[0])
        Th = float(r_exp(th0))
        y = np.asarray(y, dtype=float)
        w = np.asarray(wt, dtype=float)
        cache = getattr(self, "_ls_cache", None)
        if cache is None:
            cache = self._ls_cache = {}
        key = (
            th0,
            float(scale),
            y.size,
            float(y[0]) if y.size else 0.0,
            float(y[-1]) if y.size else 0.0,
            float(y.sum()),
            float(w.sum()) if w.size else 0.0,
        )
        hit = cache.get(key)
        if hit is not None:
            return hit
        ylogy = np.where(y > 0, y * np.log(np.maximum(y, 1e-300)), 0.0)
        term = (
            (y + Th) * np.log(y + Th)
            - ylogy
            + _lgammafn_arr(y + 1.0)
            - Th * np.log(Th)
            + _nmath._lgammafn(Th)
            - _lgammafn_arr(Th + y)
        )
        ls0 = -float(_rsum(term * w))
        yth = y + Th
        lyth = np.log(yth)
        psi0_yth = _nmath.psigamma_vec(yth, 0.0)
        psi0_th = _nmath.psigamma5(Th, 0.0)
        term1 = Th * (lyth - psi0_yth + psi0_th - th0)
        LSTH = (-term1 * w)[:, None]
        lsth = float(_rsum(LSTH.ravel()))
        psi1_yth = _polygamma(1, yth)
        psi1_th = _polygamma(1, Th)
        term2 = Th * (
            lyth
            - Th * psi1_yth
            - psi0_yth
            + Th / yth
            + Th * psi1_th
            + psi0_th
            - th0
            - 1.0
        )
        lsth2 = -float(_rsum(term2 * w))
        res = {
            "ls": ls0,
            "lsth1": np.array([lsth]),
            "lsth2": np.array([[lsth2]]),
            "LSTH1": LSTH,
        }
        if len(cache) >= 64:
            cache.clear()
        cache[key] = res
        return res

    def ls(self, y, wt, scale):
        ls0 = float(self.ls_extended(y, wt, scale=scale)["ls"])
        return np.array([ls0, 0.0, 0.0], dtype=float)

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError(
                "negative values not allowed for the negative binomial family"
            )
        return y + (y == 0.0) / 6.0

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # nb postproc (efam.r:283-289): find.null.dev + "Negative
        # Binomial(Θ)" relabel, Θ rounded to 3 decimals.
        Th = float(self.get_theta(trans=True)[0])
        return {
            "null_deviance": find_null_dev(
                self,
                y,
                eta=linear_predictors,
                offset=offset,
                weights=prior_weights,
            ),
            "family_name": f"Negative Binomial({_paste_round(Th, 3)})",
        }

    def rd(self, rng, mu, wt, scale):
        Th = float(self.get_theta(trans=True)[0])
        mu = np.asarray(mu, dtype=float)
        out = np.empty(mu.shape[0])
        for i in range(mu.shape[0]):
            out[i] = rng.poisson(rng.gamma(shape=Th, scale=mu[i] / Th))
        return out

    def __repr__(self):
        Th = float(self.get_theta(trans=True)[0])
        return f"nb(theta={Th:.4g}, link={self.link.name})"


class negbin(Family):
    """Fixed-θ negative binomial — direct port of mgcv ``negbin()``
    (gam.fit3.r:2564-2642, "modified from Venables and Ripley's MASS
    library to work with gam.fit3").

    Unlike :class:`nb` (mgcv's extended family, θ estimated jointly with
    the smoothing parameters), ``negbin`` is a PLAIN exponential family:
    ``Var(y) = μ + μ²/θ`` at a fixed, user-supplied θ. Under ``gam``,
    estimate.gam forces φ = 1 whatever ``scale=`` says and turns
    GCV.Cp/GACV.Cp into UBRE (mgcv.r:1963-1966 + 1975-1979); under
    ``bam`` the scale is ESTIMATED (bam.r:2206 keys its known-scale
    list on famname ∈ {poisson, binomial} only — verified live:
    ``bam(negbin(2))`` reports ``scale.estimated=TRUE``).

    ``theta`` may be a vector (the legacy θ-range/θ-set search
    interface), but the only live mgcv path for ``len(θ) > 1`` is
    gam.outer's stop "Please provide a single value for theta or use nb
    to estimate it" (mgcv.r:1649-1650) — the search itself is
    deprecated.r-only (dead performance iteration). Every computation
    uses θ[0], mirroring mgcv's ``get(".Theta")[1]``.

    Links: any standard link name resolves — mgcv's ``negbin`` falls
    through to ``make.link(link)`` for character input
    (gam.fit3.r:2577-2579), so e.g. ``"inverse"`` is accepted despite
    the nominal okLinks of log/identity/sqrt (verified live).
    """

    name = "Negative Binomial"  # __init__ overrides with the θ-form
    canonical_link_name = "log"
    # canonical="" (gam.fit3.r:2641): never equal to the link name, so
    # PIRLS always takes the full-Newton branch (gam.fit3.r:118).
    _newton_canonical = "none"
    scale_known = True

    def __init__(self, theta=None, link: str = "log"):
        if theta is None:
            raise ValueError("'theta' must be specified")
        th = np.asarray(theta, dtype=float).reshape(-1)
        if th.size < 1 or not np.all(np.isfinite(th)) or np.any(th <= 0):
            raise ValueError(
                "negbin theta must be positive and finite; use nb() to estimate theta"
            )
        self._theta_all = th.copy()
        self.name = f"Negative Binomial({r_format_num(_nmath.fround_vec(th, 3))[0]})"
        super().__init__(link=link)

    @property
    def _th(self) -> float:
        """``get(".Theta")[1]`` — all computations use the first θ."""
        return float(self._theta_all[0])

    def get_theta(self) -> np.ndarray:
        """mgcv ``negbin()$getTheta()`` — the full θ vector on the
        NATURAL scale (unlike :class:`nb`, whose getTheta is log-scale)."""
        return self._theta_all.copy()

    # ----- variance (gam.fit3.r:2590-2595) -------------------------------

    def variance(self, mu):
        mu = np.asarray(mu, dtype=float)
        return mu + mu * mu / self._th

    def dvar(self, mu):
        return 1.0 + 2.0 * np.asarray(mu, dtype=float) / self._th

    def d2var(self, mu):
        return np.full_like(np.asarray(mu, dtype=float), 2.0 / self._th)

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    # ----- deviance / likelihood (gam.fit3.r:2599-2617) ------------------

    def dev_resids(self, y, mu, wt, theta=None):
        Th = self._th
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        return (
            2.0
            * wt
            * (
                y * np.log(np.maximum(1.0, y) / mu)
                - (y + Th) * np.log((y + Th) / (mu + Th))
            )
        )

    def aic(self, y, mu, dev, wt, n, theta=None):
        Th = self._th
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        term = (
            (y + Th) * np.log(mu + Th)
            - y * np.log(mu)
            + _lgammafn_arr(y + 1.0)
            - Th * math.log(Th)
            + _nmath._lgammafn(float(Th))
            - _lgammafn_arr(Th + y)
        )
        return 2.0 * r_sum(term * wt)

    def ls(self, y, wt, scale):
        Th = self._th
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        ylogy = np.where(y > 0, y * np.log(np.maximum(y, 1e-300)), y)
        term = (
            (y + Th) * np.log(y + Th)
            - ylogy
            + _lgammafn_arr(y + 1.0)
            - Th * math.log(Th)
            + _nmath._lgammafn(float(Th))
            - _lgammafn_arr(Th + y)
        )
        return np.array([-r_sum(term * wt), 0.0, 0.0])

    # ----- initialization / validity (gam.fit3.r:2597, 2618-2622) --------

    def initialize(self, y, wt):
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError(
                "negative values not allowed for the negative binomial family"
            )
        return y + (y == 0.0) / 6.0

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))

    # ----- qq hooks (gam.fit3.r:2624-2632) --------------------------------

    def qf(self, p, mu, wt, scale):
        return _nmath._disp(
            "qnbinom_mu",
            _nmath.qnbinom_mu,
            [p, self._th, np.asarray(mu, dtype=float)],
            (True, False),
        )

    def rd(self, rng, mu, wt, scale):
        Th = self._th
        mu = np.asarray(mu, dtype=float)
        out = np.empty(mu.shape[0])
        for i in range(mu.shape[0]):
            out[i] = rng.poisson(rng.gamma(shape=Th, scale=mu[i] / Th))
        return out

    def __repr__(self):
        th = self._theta_all
        inner = (
            f"{th[0]:.4g}"
            if th.size == 1
            else "[" + ", ".join(f"{t:.4g}" for t in th) + "]"
        )
        return f"negbin(theta={inner}, link={self.link.name})"


class betar(Family):
    """Beta regression extended family — direct port of mgcv ``betar()``
    (efam.r:3269-3546).

    The response lies in (0, 1); ``μ`` is the mean and the single
    parameter ``θ`` (log-precision internally, ``φ = e^θ``) controls
    dispersion: ``Var(y) = μ(1−μ)/(1+φ)``. betar is mgcv's prototype for
    "−2logLik as deviance": :meth:`dev_resids` returns ``−2 logLik`` (the
    saturated term is omitted), ``ls`` is identically 0, and the true
    deviance (with its saturated reference) is assembled in
    :meth:`postproc` / :meth:`residuals` via the :meth:`saturated_ll`
    Newton solver. φ is estimated jointly with the smoothing parameters.

    Constructor ``theta`` follows mgcv's sign convention: ``None``/``0``
    → free θ starting at φ=1; ``theta > 0`` → φ fixed (``n_theta = 0``);
    ``theta < 0`` → free θ starting at ``|theta|``. Links: logit
    (default), probit, cloglog, cauchit.
    """

    name = "Beta regression"
    # the types mgcv's own residuals function (efam.r:3493) branches on;
    # it has no match.arg
    residual_types = ("working", "response", "deviance", "pearson")
    canonical_link_name = "logit"
    _newton_canonical = "none"  # extended family: no Fisher shortcut.
    scale_known = True
    is_extended = True
    n_theta = 1

    _OK_LINKS = ("logit", "probit", "cloglog", "cauchit")

    def __init__(
        self, theta: float | None = None, link: str = "logit", eps: float | None = None
    ):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for betar family; available '
                f"links are {self._OK_LINKS}"
            )
        n_theta = 1
        if theta is not None and theta != 0.0:
            if theta > 0:
                ini = float(np.log(theta))
                n_theta = 0
            else:
                ini = float(np.log(-theta))
        else:
            ini = 0.0
        self.n_theta = int(n_theta)
        self._theta = np.array([ini], dtype=float)
        self._eps = float(np.finfo(float).eps * 100) if eps is None else float(eps)
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape != (1,):
            raise ValueError(
                f"betar.set_theta expects a single log φ; got shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        if trans:
            return r_exp(self._theta).copy()
        return self._theta.copy()

    def variance(self, mu):
        th = float(self._theta[0])
        mu = np.asarray(mu, dtype=float)
        return mu * (1.0 - mu) / (1.0 + r_exp(th))

    def dvar(self, mu):
        th = float(self._theta[0])
        return (1.0 - 2.0 * np.asarray(mu, dtype=float)) / (1.0 + r_exp(th))

    def d2var(self, mu):
        th = float(self._theta[0])
        return np.full_like(np.asarray(mu, dtype=float), -2.0 / (1.0 + r_exp(th)))

    def d3var(self, mu):
        return np.zeros_like(np.asarray(mu, dtype=float))

    def dev_resids(self, y, mu, wt, theta=None):
        # mgcv betar dev.resids (efam.r:3316-3324): −2logLik per datum
        # (the saturated reference is added later via saturated_ll).
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        theta = float(r_exp(np.asarray(th).reshape(-1)[0]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        muth = mu * theta
        return (
            2.0
            * wt
            * (
                -_r_lgamma(theta)
                + _r_lgamma(muth)
                + _r_lgamma(theta - muth)
                - muth * (np.log(y) - r_log1p(-y))
                - theta * r_log1p(-y)
                + np.log(y)
                + r_log1p(-y)
            )
        )

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        # mgcv betar()$Dd verbatim (efam.r:3326-3367); θ = log φ supplied.
        theta = float(r_exp(np.asarray(theta, dtype=float).reshape(-1)[0]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        onemu = 1.0 - mu
        muth = mu * theta
        onemuth = onemu * theta
        psi0_th = _r_digamma(theta)
        psi1_th = _polygamma(1, theta)
        psi0_muth = _r_digamma(muth)
        psi0_onemuth = _r_digamma(onemuth)
        psi1_muth = _polygamma(1, muth)
        psi1_onemuth = _polygamma(1, onemuth)
        psi2_muth = _polygamma(2, muth)
        psi2_onemuth = _polygamma(2, onemuth)
        psi3_muth = _polygamma(3, muth)
        psi3_onemuth = _polygamma(3, onemuth)
        log_yoney = np.log(y) - r_log1p(-y)
        r: dict = {}
        r["Dmu"] = 2.0 * wt * theta * (psi0_muth - psi0_onemuth - log_yoney)
        r["Dmu2"] = 2.0 * wt * (theta * theta) * (psi1_muth + psi1_onemuth)
        r["EDmu2"] = r["Dmu2"]
        if level > 0:
            r["Dth"] = (
                2.0
                * wt
                * theta
                * (
                    -mu * log_yoney
                    - r_log1p(-y)
                    + mu * psi0_muth
                    + onemu * psi0_onemuth
                    - psi0_th
                )
            )
            r["Dmuth"] = r["Dmu"] + 2.0 * wt * (theta * theta) * (
                mu * psi1_muth - onemu * psi1_onemuth
            )
            r["Dmu3"] = 2.0 * wt * _rpow_int(theta, 3) * (psi2_muth - psi2_onemuth)
            r["Dmu2th"] = 2.0 * r["Dmu2"] + 2.0 * wt * _rpow_int(theta, 3) * (
                mu * psi2_muth + onemu * psi2_onemuth
            )
            r["EDmu2th"] = r["Dmu2th"]
        if level > 1:
            r["Dmu4"] = 2.0 * wt * _rpow_int(theta, 4) * (psi3_muth + psi3_onemuth)
            r["Dth2"] = r["Dth"] + 2.0 * wt * (theta * theta) * (
                mu**2 * psi1_muth + onemu**2 * psi1_onemuth - psi1_th
            )
            r["Dmuth2"] = r["Dmuth"] + 2.0 * wt * (theta * theta) * (
                mu**2 * theta * psi2_muth
                + 2.0 * mu * psi1_muth
                - theta * onemu**2 * psi2_onemuth
                - 2.0 * onemu * psi1_onemuth
            )
            r["Dmu2th2"] = 2.0 * r["Dmu2th"] + 2.0 * wt * _rpow_int(theta, 3) * (
                mu**2 * theta * psi3_muth
                + 3.0 * mu * psi2_muth
                + onemu**2 * theta * psi3_onemuth
                + 3.0 * onemu * psi2_onemuth
            )
            r["Dmu3th"] = 3.0 * r["Dmu3"] + 2.0 * wt * _rpow_int(theta, 4) * (
                mu * psi3_muth - onemu * psi3_onemuth
            )
        return r

    def aic(self, y, mu, dev, wt, n, theta=None):
        # mgcv betar()$aic (efam.r:3369-3376); `dev` unused.
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        theta = float(r_exp(np.asarray(th).reshape(-1)[0]))
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        muth = mu * theta
        term = (
            -_r_lgamma(theta)
            + _r_lgamma(muth)
            + _r_lgamma(theta - muth)
            - (muth - 1.0) * np.log(y)
            - (theta - muth - 1.0) * r_log1p(-y)
        )
        return 2.0 * r_sum(term * wt)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        # betar ls ≡ 0 (efam.r:3378-3385): deviance is −2logLik, the
        # saturated reference is folded in via saturated_ll instead.
        y = np.asarray(y, dtype=float)
        return {
            "ls": 0.0,
            "lsth1": np.array([0.0]),
            "lsth2": np.array([[0.0]]),
            "LSTH1": np.zeros((y.shape[0], 1)),
        }

    def ls(self, y, wt, scale):
        return np.array([0.0, 0.0, 0.0], dtype=float)

    def saturated_ll(self, y, wt, theta):
        """Saturated log-lik by per-datum Newton — mgcv ``saturated.ll``
        (efam.r:3393-3462). ``theta`` is the precision φ (already
        exp'd). Returns ``{"f", "term", "mu"}``: the wt-summed saturated
        log-lik, the per-datum saturated log-lik, and the maximizing μ."""
        eps = self._eps
        y = np.asarray(y, dtype=float).copy()
        wt = np.asarray(wt, dtype=float)
        phi = float(theta)

        def gbh(yy, eta, deriv=False, a=1e-8):
            b = 1.0 - a
            ind = eta > 0
            expeta = np.where(
                ind, r_exp(-np.where(ind, eta, 0.0)), r_exp(np.where(ind, 0.0, eta))
            )
            mu = np.where(
                ind,
                (a * expeta + b) / (1.0 + expeta),
                (a + b * expeta) / (1.0 + expeta),
            )
            ll = _nmath._disp(
                "dbeta", _nmath.dbeta, [yy, phi * mu, phi * (1.0 - mu)], (True,)
            )
            g = h = None
            if deriv:
                g = (
                    phi * np.log(yy)
                    - phi * r_log1p(-yy)
                    - phi * _r_digamma(mu * phi)
                    + phi * _r_digamma((1.0 - mu) * phi)
                )
                h = -(phi * phi) * (
                    _polygamma(1, mu * phi) + _polygamma(1, (1.0 - mu) * phi)
                )
                dmueta1 = expeta * (b - a) / (1.0 + expeta) ** 2
                dmueta2 = (
                    np.sign(eta)
                    * ((a - b) * expeta + (b - a) * expeta**2)
                    / _rpow_int(expeta + 1.0, 3)
                )
                h = h * dmueta1**2 + g * dmueta2
                g = g * dmueta1
            return ll, g, h, mu

        n = y.shape[0]
        a = eps
        b = 1.0 - eps
        eta = y.copy()
        yc = y.copy()
        yc[yc < eps] = eps
        yc[yc > 1.0 - eps] = 1.0 - eps
        eta[yc <= eps * 1.2] = eps * 1.2
        eta[yc >= 1.0 - eps * 1.2] = 1.0 - eps * 1.2
        eta = np.log((eta - a) / (b - eta))
        yw = yc
        LS = np.zeros(n)
        muout = np.zeros(n)
        ii = np.arange(n)
        ls_l = ls_g = ls_h = None
        for _ in range(200):
            ls_l, ls_g, ls_h, ls_mu = gbh(yw, eta, True, a=eps / 10.0)
            conv = np.abs(ls_g) < r_mean(np.abs(ls_l) + 0.1) * 1e-8
            if np.sum(conv) > 0:
                LS[ii[conv]] = ls_l[conv]
                muout[ii[conv]] = ls_mu[conv]
                ii = ii[~conv]
                if ii.size > 0:
                    yw = yw[~conv]
                    eta = eta[~conv]
                    ls_l = ls_l[~conv]
                    ls_g = ls_g[~conv]
                    ls_h = ls_h[~conv]
                else:
                    break
            h = -ls_h
            if h.size:
                hmin = np.max(h) * 1e-4
                h[h < hmin] = hmin
            delta = ls_g / h
            big = np.abs(delta) > 2.0
            delta[big] = np.sign(delta[big]) * 2.0
            ls1_l = gbh(yw, eta + delta, False, a=eps / 10.0)[0]
            fail = ls1_l < ls_l
            k = 0
            while np.sum(fail) > 0 and k < 20:
                k += 1
                delta[fail] = delta[fail] / 2.0
                ls1_l[fail] = gbh(
                    yw[fail], eta[fail] + delta[fail], False, a=eps / 10.0
                )[0]
                fail = ls1_l < ls_l
            eta = eta + delta
        if ii.size > 0:
            LS[ii] = ls_l
            import warnings

            warnings.warn("saturated likelihood may be inaccurate", stacklevel=2)
        return {"f": r_sum(wt * LS), "term": LS, "mu": muout}

    def preinitialize(self, y) -> dict | None:
        # mgcv betar preinitialize (efam.r:3387-3391): clamp y into
        # (eps, 1−eps) so the log-lik is finite at the boundaries.
        eps = self._eps
        y = np.asarray(y, dtype=float).copy()
        y[y >= 1.0 - eps] = 1.0 - eps
        y[y <= eps] = eps
        return {"y": y}

    def initialize(self, y, wt):
        return np.asarray(y, dtype=float).copy()

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu)
        return bool(np.all(mu > 0.0) and np.all(mu < 1.0))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # betar postproc (efam.r:3468-3486): the TRUE deviance and null
        # deviance fold in the saturated log-lik (2·f) on top of the
        # −2logLik dev_resids; relabel "Beta regression(φ)".
        theta = float(self.get_theta(trans=True)[0])
        y = np.asarray(y, dtype=float)
        wt = np.asarray(prior_weights, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        lf = self.saturated_ll(y, wt, theta)
        dev = 2.0 * lf["f"] + r_sum(self.dev_resids(y, fitted, wt))
        if intercept:
            wtdmu = r_sum(wt * y) / r_sum(wt)
            mu_null = np.full(y.shape, wtdmu)
        else:
            mu_null = self.link.linkinv(np.asarray(offset, dtype=float))
        null_dev = 2.0 * lf["f"] + r_sum(self.dev_resids(y, mu_null, wt))
        return {
            "deviance": dev,
            "null_deviance": null_dev,
            "family_name": f"Beta regression({_paste_round(theta, 3)})",
        }

    def residuals_extended(self, y, mu, wt, type: str = "deviance"):
        """betar deviance residuals (efam.r:3493-3513): the saturated
        reference makes ``2·ls_term + dev_resids`` a proper (≥0) squared
        deviance residual, signed by ``sign(y−μ)``."""
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        if type == "response":
            return y - mu
        if type == "pearson":
            return (y - mu) / np.sqrt(self.variance(mu))
        if type != "deviance":
            raise ValueError("object 'res' not found")
        theta = float(self.get_theta(trans=True)[0])
        lf = self.saturated_ll(y, wt, theta)
        res = 2.0 * lf["term"] + self.dev_resids(y, mu, wt)
        res = np.where(res < 0, 0.0, res)
        return np.sqrt(res) * np.sign(y - mu)

    def rd(self, rng, mu, wt, scale):
        # mgcv betar rd (efam.r:3515-3523): Beta(φμ, φ(1−μ)) draws,
        # clamped into (eps, 1−eps).
        theta = float(self.get_theta(trans=True)[0])
        mu = np.asarray(mu, dtype=float)
        r = rng.beta(theta * mu, theta * (1.0 - mu))
        eps = self._eps
        r = np.where(r >= 1.0 - eps, 1.0 - eps, r)
        r = np.where(r < eps, eps, r)
        return r

    def qf(self, p, mu, wt, scale):
        # mgcv betar qf (efam.r:3525-3532): Beta quantile, clamped.
        from scipy.stats import beta as _beta

        theta = float(self.get_theta(trans=True)[0])
        mu = np.asarray(mu, dtype=float)
        q = _beta.ppf(p, theta * mu, theta * (1.0 - mu))
        eps = self._eps
        q = np.where(q >= 1.0 - eps, 1.0 - eps, q)
        q = np.where(q < eps, eps, q)
        return q

    def __repr__(self):
        phi = float(self.get_theta(trans=True)[0])
        return f"betar(theta={phi:.4g}, link={self.link.name})"


# ---------------------------------------------------------------------------
# Ordered categorical — mgcv ocat() (efam.r:2618-3081). The response is one
# of R ordered classes; a single latent variable μ (identity link, the only
# okLink) is split by R−1 cut points into class probabilities. The cut
# points are α = [−∞, −1, −1+cumsum(e^θ), +∞] with θ the n_theta = R−2 free
# log-step parameters. mgcv labels classes 1..R; hea is 0-based everywhere
# user-facing (and ``multinom`` already uses 0..K), so ``ocat`` exposes
# classes 0..R−1. The verbatim-transcribed Dd/dev/aic helpers below work in
# mgcv's 1-based convention (so they oracle-pin directly against mgcv); the
# ``ocat`` class converts 0↔1 only at the engine boundary.
# ---------------------------------------------------------------------------


def _ocat_alpha_full(theta: np.ndarray) -> tuple[np.ndarray, int]:
    """mgcv's ``alpha`` cut-point vector for Dd/dev.resids/aic: length R+1,
    ``alpha = [−∞, −1, −1+cumsum(e^θ), +∞]`` (0-based: alpha[0]=−∞,
    alpha[1]=−1, alpha[2:R]=…, alpha[R]=+∞). Returns (alpha, R)."""
    th = np.asarray(theta, dtype=float).reshape(-1)
    R = th.shape[0] + 2
    alpha = np.zeros(R + 1)
    alpha[0] = -np.inf
    alpha[R] = np.inf
    alpha[1] = -1.0
    if R > 2:
        alpha[2:R] = alpha[1] + np.cumsum(r_exp(th))
    return alpha, R


def _ocat_Fdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cancellation-resistant ``F(b) − F(a)`` for the logistic CDF F,
    with ``b > a`` (mgcv's inner ``Fdiff``, efam.r:2685-2696)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    hb = np.ones_like(b)
    hb[b > 0] = -1.0
    eb = r_exp(b * hb)
    ha = np.ones_like(a)
    ha[a > 0] = -1.0
    ea = r_exp(a * ha)
    out = np.empty_like(b)
    indb = b < 0
    out[indb] = eb[indb] / (1.0 + eb[indb]) - ea[indb] / (1.0 + ea[indb])
    inda = a > 0
    out[inda] = (ea[inda] - eb[inda]) / ((ea[inda] + 1.0) * (eb[inda] + 1.0))
    indm = (~indb) & (~inda)
    out[indm] = (1.0 - ea[indm] * eb[indm]) / ((eb[indm] + 1.0) * (ea[indm] + 1.0))
    return out


def _ocat_abcd(x: np.ndarray, level: int) -> tuple:
    """mgcv's ``abcd`` (efam.r:2736-2759): cancellation-resistant
    ``a_j = f_j²−f_j``, ``b_j = f_j−3f_j²+2f_j³``, ``c_j``, ``d_j`` for the
    logistic CDF, returned up to the requested level (None past it)."""
    x = np.asarray(x, dtype=float)
    h = np.ones_like(x)
    h[x > 0] = -1.0
    ex = r_exp(x * h)
    ex1 = ex + 1.0
    ex1k = ex1**2
    aj = -ex / ex1k
    bj = cj = dj = None
    if level >= 0:
        ex1k = ex1k * ex1
        ex2 = ex**2
        bj = h * (ex - ex2) / ex1k
        if level > 0:
            ex1k = ex1k * ex1
            ex3 = ex2 * ex
            cj = (-ex3 + 4.0 * ex2 - ex) / ex1k
            if level > 1:
                ex1k = ex1k * ex1
                ex4 = ex3 * ex
                dj = h * (-ex4 + 11.0 * ex3 - 11.0 * ex2 + ex) / ex1k
    return aj, bj, cj, dj


def _ocat_Dd(y1, mu, theta, wt, level: int = 0) -> dict:
    """mgcv ``ocat()$Dd`` (efam.r:2721-2887) verbatim. ``y1`` is the class
    label in mgcv's 1-based convention (1..R)."""
    y1 = np.asarray(y1).astype(int)
    mu = np.asarray(mu, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    wt = np.ones_like(mu) if wt is None else np.asarray(wt, dtype=float)
    alpha, R = _ocat_alpha_full(theta)
    al1 = alpha[y1]
    al0 = alpha[y1 - 1]
    al1mu = al1 - mu
    al0mu = al0 - mu
    f = np.maximum(_ocat_Fdiff(al0mu, al1mu), np.finfo(float).tiny)
    a1, b1, c1, d1 = _ocat_abcd(al1mu, level)
    a0, b0, c0, d0 = _ocat_abcd(al0mu, level)
    a = a1 - a0
    if level >= 0:
        b = b1 - b0
    if level > 0:
        c = c1 - c0
    if level > 1:
        d = d1 - d0
    n = y1.shape[0]
    oo: dict = {}
    oo["D"] = -2.0 * wt * np.log(f)
    if level >= 0:
        oo["Dmu"] = -2.0 * wt * a / f
        a2 = a**2
        oo["Dmu2"] = oo["EDmu2"] = 2.0 * wt * (a2 / f - b) / f
    if R < 3:
        level = 0
    if level > 0:
        f2 = f**2
        a3 = a2 * a
        oo["Dmu3"] = 2.0 * wt * (-c - 2.0 * a3 / f2 + 3.0 * a * b / f) / f
        Dmua0 = 2.0 * (a0 * a / f - b0) / f
        Dmua1 = -2.0 * (a1 * a / f - b1) / f
        Dmu2a0 = -2.0 * (c0 + (a0 * (2.0 * a2 / f - b) - 2.0 * b0 * a) / f) / f
        Dmu2a1 = 2.0 * (c1 + (2.0 * (a1 * a2 / f - b1 * a) - a1 * b) / f) / f
        Da0 = -2.0 * a0 / f
        Da1 = 2.0 * a1 / f
        Dth = np.zeros((n, R - 2))
        Dmuth = np.zeros((n, R - 2))
        Dmu2th = np.zeros((n, R - 2))
        for kk in range(R - 2):
            etk = r_exp(theta[kk])
            ind = y1 == kk + 2
            Dth[ind, kk] = wt[ind] * Da1[ind] * etk
            Dmuth[ind, kk] = wt[ind] * Dmua1[ind] * etk
            Dmu2th[ind, kk] = wt[ind] * Dmu2a1[ind] * etk
            if R > kk + 3:
                ind = (y1 > kk + 2) & (y1 < R)
                Dth[ind, kk] = wt[ind] * (Da1[ind] + Da0[ind]) * etk
                Dmuth[ind, kk] = wt[ind] * (Dmua1[ind] + Dmua0[ind]) * etk
                Dmu2th[ind, kk] = wt[ind] * (Dmu2a1[ind] + Dmu2a0[ind]) * etk
            ind = y1 == R
            Dth[ind, kk] = wt[ind] * Da0[ind] * etk
            Dmuth[ind, kk] = wt[ind] * Dmua0[ind] * etk
            Dmu2th[ind, kk] = wt[ind] * Dmu2a0[ind] * etk
        oo["Dth"] = Dth
        oo["Dmuth"] = Dmuth
        oo["Dmu2th"] = oo["EDmu2th"] = Dmu2th
    if level > 1:
        oo["Dmu4"] = (
            2.0
            * wt
            * ((3.0 * b**2 + 4.0 * a * c) / f + a2 * (6.0 * a2 / f - 12.0 * b) / f2 - d)
            / f
        )
        Dmu3a0 = (
            2.0
            * (
                (a0 * c + 3.0 * c0 * a + 3.0 * b0 * b) / f
                - d0
                + 6.0 * a * (a0 * a2 / f - b0 * a - a0 * b) / f2
            )
            / f
        )
        Dmu3a1 = (
            2.0
            * (
                d1
                - (a1 * c + 3.0 * (c1 * a + b1 * b)) / f
                + 6.0 * a * (b1 * a - a1 * a2 / f + a1 * b) / f2
            )
            / f
        )
        Dmua0a0 = 2.0 * (c0 + (2.0 * a0 * (b0 - a0 * a / f) - b0 * a) / f) / f
        Dmua1a1 = 2.0 * ((b1 * a + 2.0 * a1 * (b1 - a1 * a / f)) / f - c1) / f
        Dmua0a1 = 2.0 * (a0 * (2.0 * a1 * a / f - b1) - b0 * a1) / f2
        Dmu2a0a0 = (
            2.0
            * (
                d0
                + (b0 * (2.0 * b0 - b) + 2.0 * c0 * (a0 - a)) / f
                + 2.0
                * (b0 * a2 + a0 * (3.0 * a0 * a2 / f - 4.0 * b0 * a - a0 * b))
                / f2
            )
            / f
        )
        Dmu2a1a1 = (
            2.0
            * (
                (2.0 * c1 * (a + a1) + b1 * (2.0 * b1 + b)) / f
                + 2.0
                * (a1 * (3.0 * a1 * a2 / f - a1 * b) - b1 * a * (a + 4.0 * a1))
                / f2
                - d1
            )
            / f
        )
        Dmu2a0a1 = 0.0
        Da0a0 = 2.0 * (b0 + a0**2 / f) / f
        Da1a1 = -2.0 * (b1 - a1**2 / f) / f
        Da0a1 = -2.0 * a0 * a1 / f2
        n2d = (R - 2) * (R - 1) // 2
        Dmu3th = np.zeros((n, R - 2))
        Dth2 = np.zeros((n, n2d))
        Dmuth2 = np.zeros((n, n2d))
        Dmu2th2 = np.zeros((n, n2d))
        i = -1
        for jj in range(R - 2):
            for kk in range(jj, R - 2):
                i += 1
                ind = y1 >= jj + 1
                ar_k = np.full(n, r_exp(theta[kk]))
                ar1_k = ar_k.copy()
                ar_k[(y1 == R) | (y1 <= kk + 1)] = 0.0
                ar1_k[y1 < kk + 3] = 0.0
                ar_j = np.full(n, r_exp(theta[jj]))
                ar1_j = ar_j.copy()
                ar_j[(y1 == R) | (y1 <= jj + 1)] = 0.0
                ar1_j[y1 < jj + 3] = 0.0
                ar_kj = np.zeros(n)
                ar1_kj = np.zeros(n)
                if kk == jj:
                    ar_kj[(y1 > kk + 1) & (y1 < R)] = r_exp(theta[kk])
                    ar1_kj[y1 > kk + 2] = r_exp(theta[kk])
                    Dmu3th[ind, kk] = wt[ind] * (
                        Dmu3a1[ind] * ar_k[ind] + Dmu3a0[ind] * ar1_k[ind]
                    )
                Dth2[:, i] = wt * (
                    Da1a1 * ar_k * ar_j
                    + Da0a1 * ar_k * ar1_j
                    + Da1 * ar_kj
                    + Da0a0 * ar1_k * ar1_j
                    + Da0a1 * ar1_k * ar_j
                    + Da0 * ar1_kj
                )
                Dmuth2[:, i] = wt * (
                    Dmua1a1 * ar_k * ar_j
                    + Dmua0a1 * ar_k * ar1_j
                    + Dmua1 * ar_kj
                    + Dmua0a0 * ar1_k * ar1_j
                    + Dmua0a1 * ar1_k * ar_j
                    + Dmua0 * ar1_kj
                )
                Dmu2th2[:, i] = wt * (
                    Dmu2a1a1 * ar_k * ar_j
                    + Dmu2a0a1 * ar_k * ar1_j
                    + Dmu2a1 * ar_kj
                    + Dmu2a0a0 * ar1_k * ar1_j
                    + Dmu2a0a1 * ar1_k * ar_j
                    + Dmu2a0 * ar1_kj
                )
        oo["Dmu3th"] = Dmu3th
        oo["Dth2"] = Dth2
        oo["Dmuth2"] = Dmuth2
        oo["Dmu2th2"] = Dmu2th2
    return oo


def _ocat_dev_signed(y1, mu, wt, theta) -> tuple[np.ndarray, np.ndarray]:
    """ocat deviance residuals ``−2 wt log f`` plus the latent-midpoint
    sign (efam.r:2683-2719). ``y1`` 1-based."""
    y1 = np.asarray(y1).astype(int)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    alpha, _R = _ocat_alpha_full(theta)
    al1 = alpha[y1]
    al0 = alpha[y1 - 1]
    s = np.sign((al1 + al0) / 2.0 - mu)
    f = _ocat_Fdiff(al0 - mu, al1 - mu)
    return -2.0 * wt * np.log(f), s


def _ocat_ini(R: int, y0) -> np.ndarray | None:
    """mgcv ``ocat.ini`` (efam.r:2927-2938): seed the R−2 log-step θ from
    the empirical cumulative class proportions. ``y0`` 0-based labels."""
    if R < 3:
        return None
    yy = np.concatenate([np.arange(1, R + 1), np.asarray(y0).astype(int) + 1]).astype(
        float
    )
    yy = yy[np.isfinite(yy)].astype(int)
    counts = np.bincount(yy, minlength=R + 1)[1 : R + 1].astype(float)
    p = np.cumsum(counts / yy.shape[0])
    eta = 5.0 if p[0] == 0 else -1.0 - np.log(p[0] / (1.0 - p[0]))
    theta = np.full(R - 1, -1.0)
    for i in range(1, R - 1):
        theta[i] = np.log(p[i] / (1.0 - p[i])) + eta
    theta = np.diff(theta)
    theta[theta <= 0.01] = 0.01
    return np.log(theta)


def _ocat_prob(theta, lp, se=None) -> tuple:
    """mgcv ``ocat.prob`` (efam.r:3002-3021): per-class probabilities (and
    optional delta-method SE) from the finite cut points ``theta`` (length
    R−1) and the latent linear predictor ``lp``."""
    theta = np.asarray(theta, dtype=float).reshape(-1)
    lp = np.asarray(lp, dtype=float)
    R = theta.shape[0]
    n = lp.shape[0]
    prob = np.zeros((n, R + 2))
    dp = np.zeros((n, R + 2))
    prob[:, R + 1] = 1.0
    for i in range(R):
        x = theta[i] - lp
        ind = x > 0
        p = np.empty(n)
        with np.errstate(over="ignore"):
            p[ind] = 1.0 / (1.0 + r_exp(-x[ind]))
            ex = r_exp(x[~ind])
        with np.errstate(invalid="ignore"):
            p[~ind] = ex / (1.0 + ex)
        prob[:, i + 1] = p
        dp[:, i + 1] = p * (p - 1.0)
    prob = np.diff(prob, axis=1)
    dp = np.diff(dp, axis=1)
    if se is not None:
        se = np.asarray(se, dtype=float).reshape(-1, 1) * np.abs(dp)
    return prob, se


def _lp_off(X, beta, off) -> np.ndarray:
    """``off + drop(X %*% beta)``, a predict hook's linear predictor; a
    NULL offset adds ``0``."""
    return (0.0 if off is None else np.asarray(off, dtype=float)) + r_matvec(X, beta)


def _lp_se(X, V) -> np.ndarray:
    """``sqrt(pmax(0, rowSums((X %*% V) * X)))``, the standard error of a
    predict hook's linear predictor."""
    return np.sqrt(r_pmax(0.0, r_rowsums_xvx(X, V)))


def _lp_var(X1, V, X2) -> np.ndarray:
    """``drop(pmax(0, rowSums((X1 %*% V) * X2)))``, the (co)variance of two
    linear predictors as mgcv's multi-predictor hooks compute it, the
    covariances truncated at zero with the variances."""
    return r_pmax(0.0, r_rowsums(r_matprod(X1, V) * np.asarray(X2, dtype=float)))


class ocat(Family):
    """Ordered categorical extended family — port of mgcv ``ocat()``
    (efam.r:2618-3081).

    The R ordered response classes (hea: 0..R−1, mgcv: 1..R) arise from a
    single latent variable with mean ``μ`` (identity link — the only
    okLink) split by R−1 cut points ``[−1, −1+cumsum(e^θ)]``. The
    ``n_theta = R−2`` free log-step parameters ``θ`` are estimated jointly
    with the smoothing parameters (the first cut point is fixed at −1 for
    identifiability). ``ls ≡ 0``; the deviance is the standard
    ``Σ −2 wt log f`` (no saturated fold, unlike :class:`betar`). Construct
    with ``ocat(R=k)`` (free θ) or ``ocat(theta=…)`` (mgcv's sign
    convention: positive → fixed, ``n_theta = 0``).
    """

    name = "Ordered Categorical"
    # the types mgcv's own residuals function (efam.r:2962) branches on;
    # it has no match.arg
    residual_types = ("working", "response", "deviance")
    canonical_link_name = "identity"
    _newton_canonical = "none"
    scale_known = True
    is_extended = True
    no_r_sq = True  # mgcv ocat sets no.r.sq=TRUE (efam.r:3080)
    _OK_LINKS = ("identity",)

    def __init__(self, theta=None, R: int | None = None, link: str = "identity"):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for ocat family; available '
                f"links are {self._OK_LINKS}"
            )
        if theta is None and R is None:
            raise ValueError("Must supply theta or R to ocat")
        if theta is not None:
            theta = np.asarray(theta, dtype=float).reshape(-1)
            R = theta.shape[0] + 2
        R = int(R)
        if R < 2:
            raise ValueError(f"ocat requires R >= 2 categories; got R={R}")
        self._R = R
        n_theta = R - 2
        if theta is not None and np.sum(theta == 0.0) == 0:
            if np.sum(theta < 0.0):
                ini = np.log(np.abs(theta))  # initial θ supplied
            else:
                ini = np.log(theta)  # fixed θ
                n_theta = 0
        else:
            ini = np.full(R - 2, -1.0)
        self.n_theta = int(n_theta)
        self._theta = np.asarray(ini, dtype=float).reshape(-1)
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape[0] != self._R - 2:
            raise ValueError(
                f"ocat.set_theta expects {self._R - 2} log-step params; got "
                f"shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        if not trans:
            return th
        R = th.shape[0] + 2
        alpha = np.zeros(R - 1)
        alpha[0] = -1.0
        if R > 2:
            alpha[1:] = alpha[0] + np.cumsum(r_exp(th))
        return alpha

    def dev_resids(self, y, mu, wt, theta=None):
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        y1 = np.asarray(y).astype(int) + 1
        rsd, _ = _ocat_dev_signed(y1, mu, wt, th)
        return rsd

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        y1 = np.asarray(y).astype(int) + 1
        return _ocat_Dd(y1, mu, theta, wt, level=level)

    def aic(self, y, mu, dev, wt, n, theta=None):
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        y1 = np.asarray(y).astype(int) + 1
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        alpha, _ = _ocat_alpha_full(th)
        al1 = alpha[y1]
        al0 = alpha[y1 - 1]
        f = _ocat_Fdiff(al0 - mu, al1 - mu)
        return -2.0 * r_sum(np.log(f) * wt)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        # ocat ls ≡ 0 (efam.r:2918-2921).
        n = np.asarray(y).shape[0]
        nt = self._R - 2
        return {
            "ls": 0.0,
            "lsth1": np.zeros(nt),
            "lsth2": np.zeros((nt, nt)),
            "LSTH1": np.zeros((n, nt)),
        }

    def ls(self, y, wt, scale):
        return np.array([0.0, 0.0, 0.0], dtype=float)

    def preinitialize(self, y) -> dict | None:
        # mgcv ocat preinitialize (efam.r:2926-2945): integer-class check +
        # seed θ from the empirical class proportions.
        y = np.asarray(y)
        if not np.issubdtype(y.dtype, np.number):
            raise ValueError("Response should be integer class labels")
        if self._R > 2 and self.n_theta > 0:
            theta = _ocat_ini(self._R, y)
            if theta is not None:
                return {"Theta": theta}
        return None

    def initialize(self, y, wt):
        # mgcv ocat initialize (efam.r:2947-2960): mustart is the midpoint
        # of the (finite, init-only) cut interval bracketing each class.
        R = self._theta.shape[0] + 2
        y0 = np.asarray(y).astype(int)
        if np.any(y0 < 0) or np.any(y0 > R - 1):
            raise ValueError("values out of range")
        alpha = np.zeros(R + 1)
        alpha[0] = -2.0
        alpha[1] = -1.0
        if R > 2:
            alpha[2:R] = alpha[1] + np.cumsum(r_exp(self._theta))
        alpha[R] = alpha[R - 1] + 1.0
        y1 = y0 + 1
        return (alpha[y1] + alpha[y1 - 1]) / 2.0

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(np.asarray(mu))))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # ocat postproc (efam.r:2672-2679): null deviance via find.null.dev
        # (the optimal latent constant ≠ weighted mean), and the cut-point
        # relabel "Ordered Categorical(c1,c2,…)".
        null_dev = find_null_dev(
            self, y, eta=linear_predictors, offset=offset, weights=prior_weights
        )
        cuts = _paste_round(self.get_theta(True), 2)
        return {
            "null_deviance": null_dev,
            "family_name": f"Ordered Categorical({cuts})",
        }

    def residuals_extended(self, y, mu, wt, type: str = "deviance"):
        """ocat residuals (efam.r:2962-2993). ``deviance``: signed
        ``√(−2 wt log f)``. ``response``: ``y − ŷ`` with ŷ the class implied
        by the latent ``mu`` (both 0-based). ``working`` is the engine's."""
        y0 = np.asarray(y).astype(int)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        if type == "response":
            alpha, R = _ocat_alpha_full(self._theta)
            fv = np.zeros(mu.shape[0], dtype=float)
            for i in range(R):  # 0-based class i ⇔ (α_i, α_{i+1}]
                fv[(mu > alpha[i]) & (mu <= alpha[i + 1])] = i
            return y0.astype(float) - fv
        if type != "deviance":
            raise ValueError("object 'res' not found")
        rsd, s = _ocat_dev_signed(y0 + 1, mu, wt, self._theta)
        return np.sqrt(np.maximum(rsd, 0.0)) * s

    def predict(
        self, se=False, X=None, beta=None, off=None, Vb=None, eta=None, y=None, lpi=None
    ) -> dict:
        """ocat ``predict`` hook (efam.r:2996-3049): ``type="response"``
        returns the per-class probability matrix (n × R) with optional
        delta-method SE."""
        cuts = self.get_theta(trans=True)  # finite cut points (R−1)
        if eta is None:
            mu = _lp_off(X, beta, off)
            se_v = _lp_se(X, Vb) if se else None
            prob, sep = _ocat_prob(cuts, mu, se_v)
            return {"fit": prob, "se_fit": sep} if se else {"fit": prob}
        eta = np.asarray(eta, dtype=float)
        alpha = np.concatenate([[-np.inf], cuts, [np.inf]])
        fv = np.zeros(eta.shape[0], dtype=float)
        for i in range(alpha.shape[0] - 1):
            fv[(eta > alpha[i]) & (eta <= alpha[i + 1])] = i
        return {"fit": fv}

    def rd(self, rng, mu, wt, scale):
        # mgcv ocat rd (efam.r:3051-3070): latent = mu + logit(U), allocate
        # to classes by the [−∞,−1,…,+∞] cut points. Returns 0-based labels.
        alpha, R = _ocat_alpha_full(self._theta)
        mu = np.asarray(mu, dtype=float)
        u = rng.uniform(size=mu.shape[0])
        lat = mu + np.log(u / (1.0 - u))
        y = np.zeros(mu.shape[0], dtype=float)
        for i in range(R):  # 0-based class i
            y[(lat > alpha[i]) & (lat <= alpha[i + 1])] = i
        return y

    def __repr__(self):
        return f"ocat(R={self._R}, link={self.link.name})"


# ---------------------------------------------------------------------------
# ziP — single-formula zero-inflated Poisson (mgcv ziP(), efam.r:3848-4147).
# The ONE linear predictor μ is the log Poisson mean γ (E(Poisson)=e^γ);
# presence has probability p = 1 − exp(−exp(η)) with η = θ₁ + (b+e^θ₂)·γ a
# fixed affine map of γ (so presence rises with the mean). n_theta = 2.
# The log-lik kernel `zipll` is shared with the 2-LP `ziplss` GeneralFamily;
# the affine map's derivatives come from `lind`. mgcv's "−2logLik as
# deviance" (like betar): dev_resids omit the saturated reference, folded
# back via `saturated_ll` for the reported deviance/residuals.
# ---------------------------------------------------------------------------


def _zip_lind(mu, theta, deriv, k=0.0):
    """mgcv ``lind`` (efam.r:3774-3792): the affine presence map
    ``p = θ₁ + (k+e^θ₂)·μ`` and its μ/θ derivatives. Linear in μ, so
    ``p_ll = p_lll = p_llll = 0``."""
    mu = np.asarray(mu, dtype=float)
    th2 = r_exp(theta[1])
    n = mu.shape[0]
    r = {
        "p": theta[0] + (k + th2) * mu,
        "p_l": k + th2,
        "p_ll": 0.0,
        "p_lll": 0.0,
        "p_llll": 0.0,
    }
    if deriv:
        r["p_th"] = np.zeros((n, 2))
        r["p_th"][:, 0] = 1.0
        r["p_th"][:, 1] = th2 * mu
        r["p_lth"] = np.zeros((n, 2))
        r["p_lth"][:, 1] = th2
        r["p_llth"] = np.zeros((n, 2))
        r["p_lllth"] = np.zeros((n, 2))
        r["p_th2"] = np.zeros((n, 3))  # ordered th1th1, th1th2, th2th2
        r["p_th2"][:, 2] = mu * th2
        r["p_lth2"] = np.zeros((n, 3))
        r["p_lth2"][:, 2] = th2
        r["p_llth2"] = np.zeros((n, 3))
    return r


def _zip_Dd(y, mu, theta, wt, b, level: int = 0) -> dict:
    """mgcv ``ziP()$Dd`` (efam.r:3892-3949): the ZIP deviance derivatives in
    μ (= log Poisson mean γ) and θ, assembled from ``zipll`` (derivs w.r.t.
    γ and the presence LP) chained through ``lind`` (presence LP w.r.t. μ,θ).
    ``mu`` is the Poisson-mean linear predictor."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.ones_like(mu) if wt is None else np.asarray(wt, dtype=float)
    deriv = 1
    if level == 1:
        deriv = 2
    elif level > 1:
        deriv = 4
    g = _zip_lind(mu, theta, level, k=b)
    z = _zipll(y, mu, g["p"], deriv)
    pL = g["p_l"]
    pll = g["p_ll"]
    l1, l2, El2 = z["l1"], z["l2"], z["El2"]
    w2 = wt[:, None]
    oo: dict = {}
    oo["Dmu"] = -2.0 * wt * (l1[:, 0] + l1[:, 1] * pL)
    oo["Dmu2"] = (
        -2.0
        * wt
        * (
            l2[:, 0]
            + 2.0 * l2[:, 1] * pL
            + l2[:, 2] * _rpow_int(pL, 2)
            + l1[:, 1] * pll
        )
    )
    oo["EDmu2"] = (
        -2.0 * wt * (El2[:, 0] + 2.0 * El2[:, 1] * pL + El2[:, 2] * _rpow_int(pL, 2))
    )
    if level > 0:
        l3 = z["l3"]
        pth, plth, pllth = g["p_th"], g["p_lth"], g["p_llth"]
        plll = g["p_lll"]
        c1 = l1[:, 1][:, None]
        c2g, c2e = l2[:, 1][:, None], l2[:, 2][:, None]
        oo["Dth"] = -2.0 * w2 * c1 * pth
        oo["Dmuth"] = -2.0 * w2 * (c2g * pth + c2e * pL * pth + c1 * plth)
        oo["Dmu2th"] = (
            -2.0
            * w2
            * (
                l3[:, 1][:, None] * pth
                + 2.0 * l3[:, 2][:, None] * pL * pth
                + 2.0 * c2g * plth
                + l3[:, 3][:, None] * _rpow_int(pL, 2) * pth
                + c2e * (2.0 * pL * plth + pth * pll)
                + c1 * pllth
            )
        )
        oo["Dmu3"] = (
            -2.0
            * wt
            * (
                l3[:, 0]
                + 3.0 * l3[:, 1] * pL
                + 3.0 * l3[:, 2] * _rpow_int(pL, 2)
                + 3.0 * l2[:, 1] * pll
                + l3[:, 3] * _rpow_int(pL, 3)
                + 3.0 * l2[:, 2] * pL * pll
                + l1[:, 1] * plll
            )
        )
    if level > 1:
        l4 = z["l4"]
        pth, plth = g["p_th"], g["p_lth"]
        pllth, plllth = g["p_llth"], g["p_lllth"]
        pth2, plth2, pllth2 = g["p_th2"], g["p_lth2"], g["p_llth2"]
        plll, pllll = g["p_lll"], g["p_llll"]
        pthth = np.zeros((y.shape[0], 3))
        pthth[:, 0] = _rpow_int(pth[:, 0], 2)
        pthth[:, 1] = pth[:, 0] * pth[:, 1]
        pthth[:, 2] = _rpow_int(pth[:, 1], 2)
        plthth = np.zeros((y.shape[0], 3))
        plthth[:, 0] = pth[:, 0] * plth[:, 0] * 2.0
        plthth[:, 1] = pth[:, 0] * plth[:, 1] + pth[:, 1] * plth[:, 0]
        plthth[:, 2] = pth[:, 1] * plth[:, 1] * 2.0
        plthlth = np.zeros((y.shape[0], 3))
        plthlth[:, 0] = plth[:, 0] * plth[:, 0] * 2.0
        plthlth[:, 1] = plth[:, 0] * plth[:, 1] + plth[:, 1] * plth[:, 0]
        plthlth[:, 2] = plth[:, 1] * plth[:, 1] * 2.0
        pllthth = np.zeros((y.shape[0], 3))
        pllthth[:, 0] = pth[:, 0] * pllth[:, 0] * 2.0
        pllthth[:, 1] = pth[:, 0] * pllth[:, 1] + pth[:, 1] * pllth[:, 0]
        pllthth[:, 2] = pth[:, 1] * pllth[:, 1] * 2.0
        c1 = l1[:, 1][:, None]
        c2g, c2e = l2[:, 1][:, None], l2[:, 2][:, None]
        c3 = [l3[:, j][:, None] for j in range(4)]
        c4 = [l4[:, j][:, None] for j in range(5)]
        oo["Dth2"] = -2.0 * w2 * (c2e * pthth + c1 * pth2)
        oo["Dmuth2"] = (
            -2.0
            * w2
            * (
                c3[2] * pthth
                + c2g * pth2
                + c3[3] * pL * pthth
                + c2e * (pth2 * pL + plthth)
                + c1 * plth2
            )
        )
        oo["Dmu2th2"] = (
            -2.0
            * w2
            * (
                c4[2] * pthth
                + c3[1] * pth2
                + 2.0 * c4[3] * pthth * pL
                + 2.0 * c3[2] * (pth2 * pL + plthth)
                + 2.0 * c2g * plth2
                + c4[4] * pthth * _rpow_int(pL, 2)
                + c3[3] * (pth2 * _rpow_int(pL, 2) + 2.0 * plthth * pL + pthth * pll)
                + c2e * (plthlth + 2.0 * pL * plth2 + pllthth + pth2 * pll)
                + c1 * pllth2
            )
        )
        oo["Dmu3th"] = (
            -2.0
            * w2
            * (
                c4[1] * pth
                + 3.0 * c4[2] * pth * pL
                + 3.0 * c3[1] * plth
                + 2.0 * c4[3] * pth * _rpow_int(pL, 2)
                + c3[2] * (6.0 * plth * pL + 3.0 * pth * pll)
                + 3.0 * c2g * pllth
                + c4[3] * pth * _rpow_int(pL, 2)
                + c4[4] * pth * _rpow_int(pL, 3)
                + 3.0 * c3[3] * (_rpow_int(pL, 2) * plth + pth * pL * pll)
                + c2e * (3.0 * plth * pll + 3.0 * pL * pllth + pth * plll)
                + c1 * plllth
            )
        )
        oo["Dmu4"] = (
            -2.0
            * wt
            * (
                l4[:, 0]
                + 4.0 * l4[:, 1] * pL
                + 6.0 * l4[:, 2] * _rpow_int(pL, 2)
                + 6.0 * l3[:, 1] * pll
                + 4.0 * l4[:, 3] * _rpow_int(pL, 3)
                + 12.0 * l3[:, 2] * pL * pll
                + 4.0 * l2[:, 1] * plll
                + l4[:, 4] * _rpow_int(pL, 4)
                + 6.0 * l3[:, 3] * _rpow_int(pL, 2) * pll
                + l2[:, 2] * (4.0 * pL * plll + 3.0 * _rpow_int(pll, 2))
                + l1[:, 1] * pllll
            )
        )
    return oo


class ziP(Family):
    """Zero-inflated Poisson extended family — port of mgcv ``ziP()``
    (efam.r:3848-4147).

    The single linear predictor ``μ`` is the **log Poisson mean** ``γ``
    (so ``E(Poisson) = e^μ``); the probability of presence is
    ``p = 1 − exp(−exp(η))`` with ``η = θ₁ + (b + e^θ₂)·μ`` a fixed affine
    map (the slope ``b + e^θ₂ > b ≥ 0`` ties presence to the mean). The two
    parameters ``θ`` are estimated jointly with the smoothing parameters
    (``ziP(theta=…)`` fixes them, ``n_theta = 0``). Like :class:`betar`,
    ``dev_resids`` is the bare ``−2logLik`` and the saturated reference is
    folded back in :meth:`postproc` / :meth:`residuals_extended` via the
    :meth:`saturated_ll` Newton solver. Identity link only.
    """

    name = "zero inflated Poisson"
    # the types mgcv's own residuals function (efam.r:4070) branches on;
    # it has no match.arg
    residual_types = ("working", "response", "deviance")
    canonical_link_name = "identity"
    _newton_canonical = "none"
    scale_known = True
    is_extended = True
    n_theta = 2
    no_r_sq = True  # mgcv ziP sets no.r.sq=TRUE (efam.r:4142)
    _OK_LINKS = ("identity",)

    def __init__(self, theta=None, link: str = "identity", b: float = 0.0):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for ziP family; available '
                f"links are {self._OK_LINKS}"
            )
        self._b = max(float(b), 0.0)
        if theta is not None:
            ini = np.asarray(theta, dtype=float).reshape(-1)[:2]
            self.n_theta = 0
        else:
            ini = np.array([0.0, 0.0])  # start at plain Poisson
        self._theta = ini.astype(float)
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape[0] != 2:
            raise ValueError(
                f"ziP.set_theta expects 2 params (θ₁, θ₂); got shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        if trans:
            th[1] = self._b + r_exp(th[1])
        return th

    def _presence_lp(self, mu, theta):
        return theta[0] + (self._b + r_exp(theta[1])) * np.asarray(mu, dtype=float)

    def dev_resids(self, y, mu, wt, theta=None):
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        p = self._presence_lp(mu, th)
        # mgcv's R dev.resids is exactly `-2*zipll(...)$l` (efam.r:3884-3890).
        # For extreme trial η the Poisson mean e^η overflows; R folds that to
        # ±Inf silently (R's exp/`*` never warn), so mirror R's silence — the
        # Inf deviance for a rejected step is what mgcv's fitter sees too.
        with np.errstate(over="ignore", invalid="ignore"):
            return (
                -2.0
                * _zipll(
                    np.asarray(y, dtype=float), np.asarray(mu, dtype=float), p, deriv=0
                )["l"]
            )

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        return _zip_Dd(y, mu, np.asarray(theta, dtype=float), wt, self._b, level=level)

    def aic(self, y, mu, dev, wt, n, theta=None):
        th = self._theta if theta is None else np.asarray(theta, dtype=float)
        p = self._presence_lp(mu, th)
        wt = np.asarray(wt, dtype=float)
        ll = _zipll(
            np.asarray(y, dtype=float), np.asarray(mu, dtype=float), p, deriv=0
        )["l"]
        return r_sum(-2.0 * wt * ll)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        # ziP ls ≡ 0 (efam.r:3958-3967); deviance is −2logLik.
        n = np.asarray(y).shape[0]
        return {
            "ls": 0.0,
            "lsth1": np.zeros(2),
            "lsth2": np.zeros((2, 2)),
            "LSTH1": np.zeros((n, 2)),
        }

    def ls(self, y, wt, scale):
        return np.array([0.0, 0.0, 0.0], dtype=float)

    def saturated_ll(self, y, wt):
        """mgcv ``saturated.ll`` (efam.r:4032-4068): per-datum Newton
        minimization of the ZIP deviance over the latent log-mean μ (only
        y>0 contribute). Returns the per-datum ``−2·saturated logLik``
        (0 where y==0)."""
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        theta = self._theta
        pind = y > 0
        yp = y[pind]
        wp = wt[pind]
        if yp.shape[0] == 0:
            return np.zeros(y.shape[0])
        mu = np.log(yp)
        r = self.Dd(yp, mu, theta, wp, level=0)
        l = self.dev_resids(yp, mu, wp, theta=theta)
        lmax = float(np.max(np.abs(l)))
        ucov = np.abs(r["Dmu"]) > lmax * 1e-7
        k = 0
        while True:
            step = -r["Dmu"] / r["Dmu2"]
            step[~ucov] = 0.0
            mu1 = mu + step
            l1 = self.dev_resids(yp, mu1, wp, theta=theta)
            ind = (l1 > l) & ucov
            kk = 0
            while np.sum(ind) > 0 and kk < 50:
                step[ind] = step[ind] / 2.0
                mu1 = mu + step
                l1 = self.dev_resids(yp, mu1, wp, theta=theta)
                ind = (l1 > l) & ucov
                kk += 1
            mu = mu1
            l = l1
            r = self.Dd(yp, mu, theta, wp, level=0)
            ucov = np.abs(r["Dmu"]) > lmax * 1e-7
            k += 1
            if (not np.any(ucov)) or k == 100:
                break
        out = np.zeros(y.shape[0])
        out[pind] = l
        return out

    def initialize(self, y, wt):
        # mgcv ziP initialize (efam.r:3970-3978).
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError(
                "negative values not allowed for the zero inflated Poisson family"
            )
        if not np.allclose(y, np.round(y)):
            raise ValueError("Non-integer response variables are not allowed with ziP ")
        if y.min() == 0 and y.max() == 1:
            raise ValueError("Using ziP for binary data makes no sense")
        return np.log(y + (y == 0) / 5.0)

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(np.asarray(mu))))

    def _expected_y(self, gamma):
        """E(y) = p·E(y | present): p the presence prob, E(y|present) the
        zero-truncated Poisson mean (efam.r:4110-4119). Returns
        (fv, p, mu_trunc, lambda)."""
        gamma = np.asarray(gamma, dtype=float)
        th = self._theta
        with np.errstate(over="ignore", invalid="ignore"):
            eta = th[0] + (self._b + r_exp(th[1])) * gamma
            et = r_exp(eta)
            p = 1.0 - r_exp(-et)
            lam = r_exp(gamma)
            ind = gamma < np.log(np.finfo(float).eps) / 2.0
            mu = np.where(ind, 1.0, lam / (1.0 - r_exp(-lam)))
        return p * mu, p, mu, lam

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # ziP postproc (efam.r:3982-4004): deviance folds in the saturated
        # ll; null deviance from a 1-D optimize over the constant LP.
        y = np.asarray(y, dtype=float)
        wt = np.asarray(prior_weights, dtype=float)
        lf = self.saturated_ll(y, wt)
        dev = float(r_sum(self.dev_resids(y, linear_predictors, wt) - lf))

        def fnull(gamma):
            return float(r_sum(self.dev_resids(y, np.full(y.shape, gamma), wt)))

        meany = float(np.mean(y))
        tol = float(np.finfo(float).eps ** 0.25)
        _, obj = _brent_fmin(fnull, meany / 5.0, meany * 3.0, tol)
        null_dev = obj - float(r_sum(lf))
        cuts = _paste_round(self.get_theta(True), 3)
        return {
            "deviance": dev,
            "null_deviance": null_dev,
            "family_name": f"Zero inflated Poisson({cuts})",
        }

    def residuals_extended(self, y, mu, wt, type: str = "deviance", fv=None):
        """ziP residuals (efam.r:4070-4088). ``mu`` is the linear predictor
        γ, ``fv`` ``predict.gam(object, type = "response")`` (``E(y)`` at
        ``mu`` when not given). ``deviance``: √(dev_resids − saturated_ll)
        signed by ``y − fv``; ``response``: ``y − fv``."""
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        if fv is None:
            fv = self._expected_y(mu)[0]
        if type == "response":
            return y - fv
        if type != "deviance":
            raise ValueError("object 'res' not found")
        res = self.dev_resids(y, mu, wt) - self.saturated_ll(y, wt)
        s = np.sign(y - fv)
        return np.sqrt(np.maximum(res, 0.0)) * s

    def predict(
        self, se=False, X=None, beta=None, off=None, Vb=None, eta=None, y=None, lpi=None
    ) -> dict:
        """ziP ``predict`` hook (efam.r:4090-4130): ``type="response"``
        returns ``E(y) = p·E(y|present)`` with optional delta-method SE."""
        th = self._theta
        if eta is None:
            gamma = _lp_off(X, beta, off)
            se_v = _lp_se(X, Vb) if se else None
        else:
            gamma = np.asarray(eta, dtype=float)
            se_v = None
        fv, p, mu, lam = self._expected_y(gamma)
        if se_v is None:
            return {"fit": fv}
        with np.errstate(over="ignore", invalid="ignore"):
            eta_p = th[0] + (self._b + r_exp(th[1])) * gamma
            et = r_exp(eta_p)
            dp_dg = r_exp(-et) * et * (self._b + r_exp(th[1]))
            dmu_dg = (lam + 1.0) * mu - mu**2
        se_fit = np.abs(dp_dg * mu + dmu_dg * p) * se_v
        return {"fit": fv, "se_fit": se_fit}

    def rd(self, rng, mu, wt, scale):
        # mgcv ziP rd (efam.r:4006-4030): presence ~ Bernoulli(p), counts ~
        # zero-truncated Poisson(λ) via the inverse-CDF.
        from scipy.stats import poisson as _pois

        gamma = np.asarray(mu, dtype=float)
        th = self._theta
        n = gamma.shape[0]
        with np.errstate(over="ignore", invalid="ignore"):
            lam = r_exp(gamma)
            finite = np.isfinite(lam)
            mlam = max(
                float(np.max(lam[finite])) if np.any(finite) else 0.0,
                np.finfo(float).eps ** 0.2,
            )
            lam = np.where(finite, lam, mlam)
            eta = th[0] + (self._b + r_exp(th[1])) * gamma
            p = 1.0 - r_exp(-r_exp(eta))
        y = np.zeros(n)
        present = p > rng.uniform(size=n)
        lami = lam[present]
        p0 = _pois.pmf(0, lami)
        nearly1 = 1.0 - np.finfo(float).eps * 10.0
        ii = p0 > nearly1
        yi = np.ones(lami.shape[0])
        m = ~ii
        if np.any(m):
            u = rng.uniform(p0[m], nearly1, size=int(np.sum(m)))
            yi[m] = _pois.ppf(u, lami[m])
        y[present] = yi
        return y

    def __repr__(self):
        return f"ziP(theta={self._theta}, b={self._b}, link={self.link.name})"


# ---------------------------------------------------------------------------
# cnorm (censored normal / Tobit) — mgcv ``cnorm()`` (efam.r:734-1163).
#
# Single log-scale θ (σ = e^θ, per-datum th = θ − log(wt)/2). The response
# is a 2-column ``cbind(y, yat)``: column 0 is the observed value, column 1
# the censoring bound. Four cases by ``yat`` vs ``y`` — uncensored
# (yat==y), interval (finite & yat≠y), left (yat==−∞), right (yat==+∞).
# Unlike betar/ziP/ocat, cnorm's ``dev_resids`` is the PROPER deviance
# (saturated reference included; uncensored → z²) and ``ls`` is a genuinely
# nonzero saturated log-lik with ZERO θ-derivatives — so no saturated_ll
# Newton, no deviance override, no residuals_extended (the default √ works).
# ---------------------------------------------------------------------------

_LOG2PI = float(np.log(2.0 * np.pi))


def _dnorm_log(x):
    """R's ``dnorm(x, log = TRUE)`` (nmath dnorm4)."""
    return dnorm5_vec(np.asarray(x, dtype=float), give_log=True)


def _logexm1(x):
    """mgcv ``logexm1`` (misc.r:18-27): log(e^x − 1), overflow-safe. For
    x ≥ log(1/eps)+1 the −1 is negligible so log(e^x−1) ≈ x."""
    x = np.array(x, dtype=float, copy=True)
    xt = np.log(1.0 / np.finfo(float).eps) + 1.0
    ii = x < xt
    with np.errstate(divide="ignore", invalid="ignore"):
        x[ii] = np.log(r_expm1(x[ii]))
    return x


def _cnorm_logexp1(x):
    """mgcv ``logexp1`` (efam.r:801-807): log(e^x + 1), overflow-safe."""
    x = np.array(x, dtype=float, copy=True)
    xt = np.log(1.0 / np.finfo(float).eps) + 1.0
    ii = x < xt
    with np.errstate(over="ignore"):
        x[ii] = np.log(r_exp(x[ii]) + 1.0)
    return x


def _dpnorm(x0, x1, log_p=True):
    """mgcv's ``dpnorm`` (misc.r:29-40): ``log(Phi(x1) - Phi(x0))`` without
    cancellation, on R's ``pnorm``; both-positive pairs are reflected to the
    lower tail first."""
    x0 = np.array(x0, dtype=float, copy=True)
    x1 = np.array(x1, dtype=float, copy=True)
    ii = (x1 > 0) & (x0 > 0)
    d = x0[ii].copy()
    x0[ii] = -x1[ii]
    x1[ii] = -d
    p0 = pnorm5_vec(x0, log_p=True)
    p1 = pnorm5_vec(x1, log_p=True)
    dp = p0 + _logexm1(p1 - p0)
    return dp if log_p else r_exp(dp)


def _cnorm_ddnorm(x0, x1, a0=0.0, a1=0.0, s0=1.0, s1=1.0):
    """mgcv ``ddnorm`` (efam.r:809-829): cancellation-avoiding evaluation
    of ``c = s1·e^{a1}·φ(x1) − s0·e^{a0}·φ(x0)``. Returns ``(log|c|,
    sign)``."""
    x0 = np.asarray(x0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    shape = np.broadcast(x0, x1, a0, a1, s0, s1).shape
    a0 = np.broadcast_to(np.asarray(a0, dtype=float), shape).copy()
    a1 = np.broadcast_to(np.asarray(a1, dtype=float), shape).copy()
    s0 = np.broadcast_to(np.asarray(s0, dtype=float), shape).astype(float).copy()
    s1 = np.broadcast_to(np.asarray(s1, dtype=float), shape).astype(float).copy()
    with np.errstate(invalid="ignore"):
        p0 = _dnorm_log(x0) + a0
        p1 = _dnorm_log(x1) + a1
    dp = p0.copy()
    sgn = np.ones(shape)
    flip = (
        ((s1 < 0) & (s0 > 0))
        | ((s1 > 0) & (s0 > 0) & (p1 < p0))
        | ((s1 < 0) & (s0 < 0) & (p1 > p0))
    )
    sgn[flip] = -1.0
    swap = p0 > p1
    tmp = p1[swap].copy()
    p1[swap] = p0[swap]
    p0[swap] = tmp
    same = (s0 * s1) > 0
    dp[same] = p0[same] + _logexm1(p1[same] - p0[same])
    opp = (s0 * s1) < 0
    dp[opp] = p0[opp] + _cnorm_logexp1(p1[opp] - p0[opp])
    z0m = s0 == 0
    if np.any(z0m):
        sgn[z0m] = s1[z0m]
        dp[z0m] = p1[z0m]
    z1m = s1 == 0
    if np.any(z1m):
        sgn[z1m] = -s0[z1m]
        dp[z1m] = p0[z1m]
    return dp, sgn


def _cnorm_cases(y, censor):
    """Return (yat, iu, ii, il, ir): the censoring bound and the index sets
    for uncensored / interval / left / right (mgcv efam.r:836-843)."""
    y = np.asarray(y, dtype=float)
    yat = y if censor is None else np.asarray(censor, dtype=float)
    iu = np.where(yat == y)[0]
    ii = np.where(np.isfinite(yat) & (yat != y))[0]
    il = np.where(yat == -np.inf)[0]
    ir = np.where(yat == np.inf)[0]
    return yat, iu, ii, il, ir


def _cnorm_dev_resids(y, mu, wt, theta, censor):
    """mgcv cnorm ``dev.resids`` (efam.r:766-789): the proper deviance
    (−2·(logLik − l_sat)), per datum, by censoring case."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    th = float(theta) - np.log(wt) / 2.0
    yat, iu, ii, il, ir = _cnorm_cases(y, censor)
    d = np.zeros(y.shape[0])
    if iu.size:
        d[iu] = (y[iu] - mu[iu]) ** 2 * r_exp(-2.0 * th[iu])
    if ii.size:
        y1 = np.maximum(yat[ii], y[ii])
        y0 = np.minimum(yat[ii], y[ii])
        ethi = r_exp(-th[ii])
        zz = (y1 - y0) * ethi / 2.0
        d[ii] = 2.0 * _dpnorm(-zz, zz, log_p=True) - 2.0 * _dpnorm(
            (y0 - mu[ii]) * ethi, (y1 - mu[ii]) * ethi, log_p=True
        )
    if il.size:
        d[il] = -2.0 * pnorm5_vec((y[il] - mu[il]) * r_exp(-th[il]), log_p=True)
    if ir.size:
        d[ir] = -2.0 * pnorm5_vec(-(y[ir] - mu[ir]) * r_exp(-th[ir]), log_p=True)
    return d


def _cnorm_aic(y, mu, wt, theta, censor):
    """mgcv cnorm ``aic`` (efam.r:1068-1089): −2·logLik (no saturated
    reference). Left-censored means ``yat == -Inf``, as in ``dev.resids``
    and ``Dd``; mgcv's ``aic`` selects ``yat <= 0`` (bcg's left censoring at
    0), which takes uncensored and interval-censored responses at or below 0
    as left-censored."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    th = float(theta) - np.log(wt) / 2.0
    yat = y if censor is None else np.asarray(censor, dtype=float)
    d = np.zeros(y.shape[0])
    iu = np.where(yat == y)[0]
    if iu.size:
        d[iu] = -2.0 * _dnorm_log((y[iu] - mu[iu]) * r_exp(-th[iu]))
    ii = np.where(np.isfinite(yat) & (yat != y))[0]
    if ii.size:
        y1 = np.maximum(yat[ii], y[ii])
        y0 = np.minimum(yat[ii], y[ii])
        ethi = r_exp(-th[ii])
        d[ii] = -2.0 * _dpnorm((y0 - mu[ii]) * ethi, (y1 - mu[ii]) * ethi, log_p=True)
    il = np.where(yat == -np.inf)[0]
    if il.size:
        d[il] = -2.0 * pnorm5_vec((y[il] - mu[il]) * r_exp(-th[il]), log_p=True)
    ir = np.where(yat == np.inf)[0]
    if ir.size:
        d[ir] = -2.0 * pnorm5_vec(-(y[ir] - mu[ir]) * r_exp(-th[ir]), log_p=True)
    return float(r_sum(d))


def _cnorm_ls_val(y, wt, theta, censor):
    """mgcv cnorm ``ls`` (efam.r:1091-1114): the saturated log-likelihood
    VALUE (nonzero — uncensored normal entropy + interval span), with all
    θ-derivatives identically zero."""
    y = np.asarray(y, dtype=float)
    wt = np.asarray(wt, dtype=float)
    th = float(theta) - np.log(wt) / 2.0
    yat, iu, ii, _il, _ir = _cnorm_cases(y, censor)
    ls = 0.0
    if iu.size:
        ls += float(r_sum(-th[iu] - _LOG2PI / 2.0))
    if ii.size:
        y1 = np.maximum(yat[ii], y[ii])
        y0 = np.minimum(yat[ii], y[ii])
        zz = (y1 - y0) * r_exp(-th[ii]) / 2.0
        ls += float(r_sum(_dpnorm(-zz, zz, log_p=True)))
    return ls


def _cnorm_Dd(y, mu, theta, wt, censor, level=0):
    """mgcv cnorm ``Dd`` (efam.r:791-1066): derivatives of the cnorm
    deviance w.r.t. μ and the log-scale θ, by censoring case. Verbatim port
    (1-based R → 0-based numpy index sets); cancellation handled by
    :func:`_dpnorm` / :func:`_cnorm_ddnorm`."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = float(np.asarray(theta, dtype=float).reshape(-1)[0])
    th = theta - np.log(wt) / 2.0
    th3 = 3.0 * th
    eth = r_exp(-th)
    e2th = eth * eth
    yat, iu, ii, il, ir = _cnorm_cases(y, censor)

    n = mu.shape[0]
    Dmu = np.zeros(n)
    Dmu2 = np.zeros(n)
    Dth = np.zeros(n)
    Dmuth = np.zeros(n)
    Dmu2th = np.zeros(n)
    Dmu3 = np.zeros(n)
    Dth2 = np.zeros(n)
    Dmuth2 = np.zeros(n)
    Dmu2th2 = np.zeros(n)
    Dmu4 = np.zeros(n)
    Dmu3th = np.zeros(n)

    _es = {"divide": "ignore", "invalid": "ignore", "over": "ignore"}

    if iu.size:  # uncensored
        ethi = eth[iu]
        e2thi = e2th[iu]
        z = (y[iu] - mu[iu]) * ethi
        Dmui = -2.0 * z * ethi
        Dmu[iu] = Dmui
        Dmu2[iu] = 2.0 * e2thi
        if level > 0:
            Dth[iu] = -2.0 * (z**2 - 1.0)
            Dmuth[iu] = -2.0 * Dmui
            Dmu3[iu] = 0.0
            Dmu2th[iu] = -4.0 * e2thi
        if level > 1:
            Dmu4[iu] = 0.0
            Dmu3th[iu] = 0.0
            Dth2[iu] = 4.0 * z**2
            Dmuth2[iu] = 4.0 * Dmui
            Dmu2th2[iu] = 8.0 * e2thi

    if ii.size:  # interval censored
        muu = mu[ii]
        y0 = np.minimum(y[ii], yat[ii])
        y1 = np.maximum(y[ii], yat[ii])
        ethi = eth[ii]
        e2thi = e2th[ii]
        thi = th[ii]
        th3i = th3[ii]
        z0 = (y0 - muu) * ethi
        z1 = (y1 - muu) * ethi
        with np.errstate(**_es):
            ldp = _dpnorm(z0, z1, log_p=True)
            ldd, sdd = _cnorm_ddnorm(z0, z1)
            ldzdz, szdz = _cnorm_ddnorm(
                z0, z1, np.log(np.abs(z0)), np.log(np.abs(z1)), np.sign(z0), np.sign(z1)
            )
            Dmui = 2.0 * sdd * r_exp(-thi + ldd - ldp)
            Dt = 2.0 * szdz * r_exp(ldzdz - ldp)
            Dmu2i = Dmui**2 / 2.0 + e2thi * Dt
            Dmu[ii] = Dmui
            Dmu2[ii] = Dmu2i
            if level > 0:
                ldz2, sz2 = _cnorm_ddnorm(z0, z1, np.log(z0**2), np.log(z1**2))
                ldz3, sz3 = _cnorm_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(_rpow_int(z0, 3))),
                    np.log(np.abs(_rpow_int(z1, 3))),
                    np.sign(z0),
                    np.sign(z1),
                )
                z12 = z1**2
                z02 = z0**2
                z13 = z12 * z1
                z03 = z02 * z0
                Dmu3i = Dmui * (
                    3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0 - e2thi
                ) + 2.0 * sz2 * r_exp(ldz2 - ldp - th3i)
                Dmt = Dmui * Dt / 2.0 - Dmui + 2.0 * sz2 * r_exp(ldz2 - ldp - thi)
                Dtt = Dt**2 / 2.0 - Dt + 2.0 * sz3 * r_exp(ldz3 - ldp)
                Dmu2thi = Dmui * Dmt + e2thi * (Dtt - 2.0 * Dt)
                Dth[ii] = Dt
                Dmuth[ii] = Dmt
                Dmu3[ii] = Dmu3i
                Dmu2th[ii] = Dmu2thi
                if level > 1:
                    z14 = z13 * z1
                    z04 = z03 * z0
                    a1 = 2.0 * z13 * ethi + Dmui * z12 - 4.0 * z1 * ethi
                    a0 = 2.0 * z03 * ethi + Dmui * z02 - 4.0 * z0 * ethi
                    lda1, sa1 = _cnorm_ddnorm(
                        z0,
                        z1,
                        np.log(np.abs(a0)),
                        np.log(np.abs(a1)),
                        np.sign(a0),
                        np.sign(a1),
                    )
                    Dmu4[ii] = (
                        Dmu2i * (3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0 - e2thi)
                        + Dmui * (3.0 * Dmu3i - Dmui * Dmu2i) / 2.0
                        + sa1 * r_exp(lda1 - ldp - th3i)
                    )
                    ldz4, sz4 = _cnorm_ddnorm(
                        z0, z1, np.log(_rpow_int(z0, 4)), np.log(_rpow_int(z1, 4))
                    )
                    Dmu3th[ii] = (
                        Dmt * (3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0)
                        + Dmui * (3.0 * Dmu2thi - Dmui * Dmt) / 2.0
                        + e2thi * (2.0 * Dmui - Dmt)
                        + (Dt - 10.0) * sz2 * r_exp(ldz2 - ldp - th3i)
                        + 2.0 * sz4 * r_exp(ldz4 - ldp - th3i)
                    )
                    Dth2[ii] = Dtt
                    Dmtt = (
                        (Dmt * Dt + Dmui * Dtt) / 2.0
                        - Dmt
                        + (Dt - 6.0) * sz2 * r_exp(ldz2 - ldp - thi)
                        + 2.0 * sz4 * r_exp(ldz4 - ldp - thi)
                    )
                    Dmuth2[ii] = Dmtt
                    a1b = z13 * (z12 - 3.0)
                    a0b = z03 * (z02 - 3.0)
                    lda6, sa6 = _cnorm_ddnorm(
                        z0,
                        z1,
                        np.log(np.abs(a0b)),
                        np.log(np.abs(a1b)),
                        np.sign(a0b),
                        np.sign(a1b),
                    )
                    Dttt = (
                        Dtt * (Dt - 1.0)
                        + Dt * sz3 * r_exp(ldz3 - ldp)
                        + 2.0 * sa6 * r_exp(lda6 - ldp)
                    )
                    Dmu2th2[ii] = (
                        Dmt**2 + Dmui * Dmtt + e2thi * (Dttt - 4.0 * Dtt + 4.0 * Dt)
                    )

    if il.size:  # left censored (y0 = −∞)
        ethi = eth[il]
        e2thi = e2th[il]
        thi = th[il]
        th3i = th3[il]
        z1 = (y[il] - mu[il]) * ethi
        with np.errstate(**_es):
            ldp = pnorm5_vec(z1, log_p=True)
            ldn = _dnorm_log(z1)
            Dmui = 2.0 * r_exp(-thi + ldn - ldp)
            Dt = 2.0 * np.sign(z1) * r_exp(ldn + np.log(np.abs(z1)) - ldp)
            Dmu2i = Dmui**2 / 2.0 + e2thi * Dt
            Dmu[il] = Dmui
            Dmu2[il] = Dmu2i
            if level > 0:
                z12 = z1**2
                z13 = z12 * z1
                Dmu3i = Dmui * (
                    3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0 - e2thi
                ) + 2.0 * np.sign(z12) * r_exp(ldn + np.log(np.abs(z12)) - ldp - th3i)
                Dmt = (
                    Dmui * Dt / 2.0
                    - Dmui
                    + 2.0 * np.sign(z12) * r_exp(ldn + np.log(np.abs(z12)) - ldp - thi)
                )
                Dtt = (
                    Dt**2 / 2.0
                    - Dt
                    + 2.0 * np.sign(z13) * r_exp(ldn + np.log(np.abs(z13)) - ldp)
                )
                Dmu2thi = Dmui * Dmt + e2thi * (Dtt - 2.0 * Dt)
                Dth[il] = Dt
                Dmuth[il] = Dmt
                Dmu3[il] = Dmu3i
                Dmu2th[il] = Dmu2thi
                if level > 1:
                    z14 = z13 * z1
                    a1 = 2.0 * z13 * ethi + Dmui * z12 - 4.0 * z1 * ethi
                    Dmu4[il] = (
                        Dmu2i * (3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0 - e2thi)
                        + Dmui * (3.0 * Dmu3i - Dmui * Dmu2i) / 2.0
                        + np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th3i)
                    )
                    Dmu3th[il] = (
                        Dmt * (3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0)
                        + Dmui * (3.0 * Dmu2thi - Dmui * Dmt) / 2.0
                        + e2thi * (2.0 * Dmui - Dmt)
                        + (Dt - 10.0) * r_exp(ldn + np.log(z12) - ldp - th3i)
                        + 2.0 * r_exp(ldn + np.log(z14) - ldp - th3i)
                    )
                    Dth2[il] = Dtt
                    Dmtt = (
                        (Dmt * Dt + Dmui * Dtt) / 2.0
                        - Dmt
                        + (Dt - 6.0) * r_exp(ldn + np.log(z12) - ldp - thi)
                        + 2.0
                        * np.sign(z14)
                        * r_exp(ldn + np.log(np.abs(z14)) - ldp - thi)
                    )
                    Dmuth2[il] = Dmtt
                    a1b = z13 * (z12 - 3.0)
                    Dttt = (
                        Dtt * (Dt - 1.0)
                        + Dt * np.sign(z13) * r_exp(ldn + np.log(np.abs(z13)) - ldp)
                        + 2.0 * np.sign(a1b) * r_exp(ldn + np.log(np.abs(a1b)) - ldp)
                    )
                    Dmu2th2[il] = (
                        Dmt**2 + Dmui * Dmtt + e2thi * (Dttt - 4.0 * Dtt + 4.0 * Dt)
                    )

    if ir.size:  # right censored (y1 = +∞)
        ethi = eth[ir]
        e2thi = e2th[ir]
        thi = th[ir]
        th3i = th3[ir]
        z0 = (y[ir] - mu[ir]) * ethi
        with np.errstate(**_es):
            ldp = pnorm5_vec(-z0, log_p=True)
            ldn = _dnorm_log(z0)
            Dmui = -2.0 * r_exp(-thi + ldn - ldp)
            Dt = -2.0 * np.sign(z0) * r_exp(ldn + np.log(np.abs(z0)) - ldp)
            Dmu2i = Dmui**2 / 2.0 + e2thi * Dt
            Dmu[ir] = Dmui
            Dmu2[ir] = Dmu2i
            if level > 0:
                z02 = z0**2
                z03 = z02 * z0
                Dmu3i = Dmui * (
                    3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0 - e2thi
                ) - 2.0 * np.sign(z02) * r_exp(ldn + np.log(np.abs(z02)) - ldp - th3i)
                Dmt = (
                    Dmui * Dt / 2.0
                    - Dmui
                    - 2.0 * np.sign(z02) * r_exp(ldn + np.log(np.abs(z02)) - ldp - thi)
                )
                Dtt = (
                    Dt**2 / 2.0
                    - Dt
                    - 2.0 * np.sign(z03) * r_exp(ldn + np.log(np.abs(z03)) - ldp)
                )
                Dmu2thi = Dmui * Dmt + e2thi * (Dtt - 2.0 * Dt)
                Dth[ir] = Dt
                Dmuth[ir] = Dmt
                Dmu3[ir] = Dmu3i
                Dmu2th[ir] = Dmu2thi
                if level > 1:
                    z04 = z03 * z0
                    a1 = 2.0 * z03 * ethi + Dmui * z02 - 4.0 * z0 * ethi
                    Dmu4[ir] = (
                        Dmu2i * (3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0 - e2thi)
                        + Dmui * (3.0 * Dmu3i - Dmui * Dmu2i) / 2.0
                        - np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th3i)
                    )
                    Dmu3th[ir] = (
                        Dmt * (3.0 * Dmu2i / 2.0 - Dmui**2 / 4.0)
                        + Dmui * (3.0 * Dmu2thi - Dmui * Dmt) / 2.0
                        + e2thi * (2.0 * Dmui - Dmt)
                        - (Dt - 10.0) * r_exp(ldn + np.log(z02) - ldp - th3i)
                        - 2.0 * r_exp(ldn + np.log(z04) - ldp - th3i)
                    )
                    Dth2[ir] = Dtt
                    Dmtt = (
                        (Dmt * Dt + Dmui * Dtt) / 2.0
                        - Dmt
                        - (Dt - 6.0) * r_exp(ldn + np.log(z02) - ldp - thi)
                        - 2.0 * r_exp(ldn + np.log(z04) - ldp - thi)
                    )
                    Dmuth2[ir] = Dmtt
                    a1b = z03 * (z02 - 3.0)
                    Dttt = (
                        Dtt * (Dt - 1.0)
                        - Dt * np.sign(z03) * r_exp(ldn + np.log(np.abs(z03)) - ldp)
                        - 2.0 * np.sign(a1b) * r_exp(ldn + np.log(np.abs(a1b)) - ldp)
                    )
                    Dmu2th2[ir] = (
                        Dmt**2 + Dmui * Dmtt + e2thi * (Dttt - 4.0 * Dtt + 4.0 * Dt)
                    )

    r = {"Dmu": Dmu, "Dmu2": Dmu2, "EDmu2": Dmu2}
    if level > 0:
        r["Dth"] = Dth
        r["Dmuth"] = Dmuth
        r["Dmu3"] = Dmu3
        r["Dmu2th"] = Dmu2th
        r["EDmu2th"] = Dmu2th
    if level > 1:
        r["Dmu4"] = Dmu4
        r["Dth2"] = Dth2
        r["Dmuth2"] = Dmuth2
        r["Dmu2th2"] = Dmu2th2
        r["Dmu3th"] = Dmu3th
    return r


class cnorm(Family):
    """Censored normal (Tobit) extended family — port of mgcv ``cnorm()``
    (efam.r:734-1163).

    The single linear predictor ``μ`` is the latent Gaussian mean; the
    log-scale ``θ`` (σ = e^θ) is estimated jointly with the smoothing
    parameters (``cnorm(theta=…)`` fixes it, ``n_theta = 0``). The response
    is a 2-column ``cbind(y, yat)``: column 0 the observed value, column 1
    the censoring bound — ``yat == y`` uncensored, finite ``yat ≠ y``
    interval, ``yat == −∞`` left, ``yat == +∞`` right. A 1-column response
    is all-uncensored (plain Gaussian with σ = e^θ).

    Unlike :class:`betar` / :class:`ziP`, ``dev_resids`` is the proper
    deviance (≥ 0) and ``ls`` is a genuinely nonzero saturated log-lik with
    zero θ-derivatives, so the standard √-deviance residual and the
    ``(Dp/φ − 2·ls0)`` REML term apply directly. okLinks: identity (default),
    log, sqrt.
    """

    name = "cnorm"
    canonical_link_name = "identity"
    _newton_canonical = "none"
    scale_known = True
    is_extended = True
    n_theta = 1
    _OK_LINKS = ("identity", "log", "sqrt")

    def __init__(self, theta=None, link: str = "identity"):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for cnorm family; available '
                f"links are {self._OK_LINKS}"
            )
        # mgcv θ intake (efam.r:743-753): θ>0 fixed (store log θ, n_theta=0);
        # θ≤0 an initial working value (θ<0 → store log|θ|); None → 0.
        if theta is not None:
            t = float(theta)
            if t > 0:
                ini = float(np.log(t))
                self.n_theta = 0
            else:
                ini = float(np.log(-t)) if t < 0 else t
        else:
            ini = 0.0
        self._theta = np.array([ini], dtype=float)
        # bam's bgam.fit θ-update gate (bam.r:1204-1206): estimate.theta
        # runs between PIRLS iters whenever the extended family has free
        # θ (``family$n.theta>0``; the ``scale<0`` leg never fires here —
        # the censored families carry no ``scale`` slot, so bgam.fit's
        # scale resolves to 1, bam.r:924).
        self.estimate_theta_callback = self.n_theta > 0
        self._censor = None
        self._censorfull = None
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape[0] != 1:
            raise ValueError(
                f"cnorm.set_theta expects 1 param (log σ); got shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        return r_exp(th) if trans else th

    def set_censor(self, censor) -> None:
        """Stash the censoring bound (column 1 of the ``cbind(y, yat)``
        response), aligned with the full response. ``None`` ⇒ all
        uncensored (mgcv's ``attr(y,"censor")`` being NULL)."""
        self._censor = None if censor is None else np.asarray(censor, dtype=float)
        self._censorfull = None

    def set_ind(self, ind) -> None:
        """mgcv ``subsety`` (efam.r — identical body on all censored
        families): bam's chunk loop subsets the response *and its censor
        attribute* per chunk. hea carries ``attr(y,"censor")`` on the
        family, so the windowing lands here: stash the full bound on
        first use, window to ``ind``, restore with ``ind=None``
        (mirrors gfam's ``setInd``, gfam.r:78-86)."""
        if self._censorfull is None:
            if ind is None or self._censor is None:
                return  # never windowed / uncensored: nothing to do
            self._censorfull = self._censor
        self._censor = (
            self._censorfull
            if ind is None
            else self._censorfull[np.asarray(ind, dtype=int)]
        )

    def dev_resids(self, y, mu, wt, theta=None):
        th = float(
            self._theta[0]
            if theta is None
            else np.asarray(theta, dtype=float).reshape(-1)[0]
        )
        return _cnorm_dev_resids(y, mu, wt, th, self._censor)

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        return _cnorm_Dd(y, mu, theta, wt, self._censor, level=level)

    def aic(self, y, mu, dev, wt, n, theta=None) -> float:
        th = float(
            self._theta[0]
            if theta is None
            else np.asarray(theta, dtype=float).reshape(-1)[0]
        )
        return _cnorm_aic(y, mu, wt, th, self._censor)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        th = float(
            self._theta[0]
            if theta is None
            else np.asarray(theta, dtype=float).reshape(-1)[0]
        )
        ls = _cnorm_ls_val(y, wt, th, self._censor)
        n = np.asarray(y).shape[0]
        return {
            "ls": ls,
            "lsth1": np.array([0.0]),
            "lsth2": np.array([[0.0]]),
            "LSTH1": np.zeros((n, 1)),
        }

    def ls(self, y, wt, scale):
        ls = _cnorm_ls_val(y, wt, float(self._theta[0]), self._censor)
        return np.array([ls, 0.0, 0.0], dtype=float)

    def initialize(self, y, wt):
        # mgcv cnorm initialize (efam.r:1117-1124): the matrix split has
        # already happened at intake; mustart = y (identity) or
        # pmax(y, min(y>0)) — min of the LOGICAL vector y>0, i.e. a floor
        # of 1 when every y is positive and 0 otherwise.
        y = np.asarray(y, dtype=float)
        if self.link.name == "identity":
            return y.copy()
        return np.maximum(y, float(np.min(y > 0)))

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu, dtype=float)
        if self.link.name == "identity":
            return bool(np.all(np.isfinite(mu)))
        return bool(np.all(mu > 0))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # mgcv cnorm postproc (efam.r:1126-1137): null deviance from
        # find.null.dev; family relabel "cnorm(σ)".
        null_dev = find_null_dev(
            self, y, eta=linear_predictors, offset=offset, weights=prior_weights
        )
        sig = _paste_round(self.get_theta(True), 3)
        return {"null_deviance": null_dev, "family_name": f"cnorm({sig})"}

    def __repr__(self):
        return f"cnorm(theta={self._theta}, link={self.link.name})"


# ---------------------------------------------------------------------------
# cpois (censored Poisson) — mgcv ``cpois()`` (efam.r:344-537) and its
# ``dppois`` helper (efam.r:312-339).
#
# Same 2-column ``cbind(y, yat)`` censor encoding as cnorm — uncensored
# (yat==y), interval (finite & yat≠y), left (yat==−∞, saturated lik 1),
# right (yat==+∞) — but with NO family parameters at all (n_theta = 0;
# mgcv's getTheta/putTheta are empty functions) and φ ≡ 1. Like cnorm,
# ``dev_resids`` is the proper deviance and ``ls`` a genuinely nonzero,
# derivative-free saturated log-lik. mgcv exports no variance slot and
# its rd/qf are "NOTE - not done" stubs left out of the returned
# structure — the base-class NotImplementedError/None mirror that NULL.
# ---------------------------------------------------------------------------


_rs_sum_inorder = _rs_fn("sum_inorder")


def _rsum(a):
    """R's ``sum()`` over a double vector as compiled on arm64 (LDOUBLE ==
    double there): ``s = 0.0; s += x[k]`` left to right in double, where
    numpy's pairwise ``np.sum`` rounds differently in the last ulp. The
    extension's ``sum_inorder`` runs the loop; without it, ``cumsum`` from
    0.0 does."""
    a = np.asarray(a, dtype=float).ravel()
    if _rs_sum_inorder is not None:
        return _rs_sum_inorder(a)
    return float(np.cumsum(np.r_[0.0, a])[-1])


def _cpois_dpois_log(x, lam):
    """R ``dpois(x, λ, log=TRUE)`` via the nmath port (rust-accelerated;
    full dpois.c edge semantics — cpois's Dd probes x−1…x−4, so negative
    x → log(0) = −Inf is a live input here)."""
    return _nmath._disp(
        "dpois",
        _nmath.dpois,
        [np.asarray(x, dtype=float), np.asarray(lam, dtype=float)],
        (True,),
    )


def _cpois_ppois_log(x, lam, lower_tail=True):
    """R ``ppois(x, λ, lower.tail=, log.p=TRUE)`` via the nmath port."""
    return _nmath._disp(
        "ppois",
        _nmath.ppois,
        [np.asarray(x, dtype=float), np.asarray(lam, dtype=float)],
        (lower_tail, True),
    )


def _dppois(y0, y1, mu, log_p=True):
    """mgcv ``dppois`` (efam.r:312-339): log(ppois(y1,μ) − ppois(y0,μ))
    without underflow to log(0). Each bound's CDF is taken in whichever
    tail is small (yᵢ < μ ⇒ lower), then the difference is assembled per
    tail-combination — same-tail pairs through ``logexm1`` cancellation
    control; the only possible opposite-tail pair (p1 upper, p0 lower)
    directly. y1 < 0 ⇒ both probabilities 0 ⇒ log(0) = −Inf."""
    y0 = np.asarray(y0, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    mu = np.asarray(mu, dtype=float)
    y0, y1, mu = np.broadcast_arrays(y0, y1, mu)
    p0 = np.zeros(y1.shape)
    p1 = np.zeros(y1.shape)
    p = np.zeros(y1.shape)
    i1 = y1 < mu  # if !i1 compute log(1-p1)
    p1[i1] = _cpois_ppois_log(y1[i1], mu[i1], True)
    p1[~i1] = _cpois_ppois_log(y1[~i1], mu[~i1], False)
    i0 = y0 < mu  # if !i0 compute log(1-p0)
    p0[i0] = _cpois_ppois_log(y0[i0], mu[i0], True)
    p0[~i0] = _cpois_ppois_log(y0[~i0], mu[~i0], False)
    free = np.ones(y1.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        ii = y1 < 0  # both prob 0
        p[ii] = -np.inf
        free[ii] = False
        ii = i1 & (y0 < 0) & free  # y0 prob is zero, y1 lower tail
        p[ii] = p1[ii]
        free[ii] = False
        ii = ~i1 & (y0 < 0) & free  # y0 prob is zero, y1 upper tail
        p[ii] = np.log(1.0 - r_exp(p1[ii]))
        free[ii] = False
        ii = i1 & i0 & free  # both lower tail
        p[ii] = p0[ii] + _logexm1(p1[ii] - p0[ii])
        free[ii] = False
        ii = ~i1 & ~i0 & free  # both upper tail
        p[ii] = p1[ii] + _logexm1(p0[ii] - p1[ii])
        free[ii] = False
        ii = ~i1 & i0 & free  # p1 upper p0 lower (converse impossible)
        p[ii] = np.log(1.0 - r_exp(p1[ii]) - r_exp(p0[ii]))
    return p if log_p else r_exp(p)


def _cpois_dev_resids(y, mu, censor):
    """mgcv cpois ``dev.resids`` (efam.r:362-386): the proper deviance
    −2·(logLik − l_sat) per datum, by censoring case. ``wt``/``theta``
    play no role (φ ≡ 1, no family parameters). The interval case's
    saturated μ maximizes the interval probability analytically via the
    lgamma mean (efam.r:373-374)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    yat, iu, ii, il, ir = _cnorm_cases(y, censor)
    d = np.zeros(y.shape[0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if iu.size:
            d[iu] = 2.0 * (
                _cpois_dpois_log(y[iu], y[iu]) - _cpois_dpois_log(y[iu], mu[iu])
            )
        if ii.size:
            y1 = np.maximum(yat[ii], y[ii])
            y0 = np.minimum(yat[ii], y[ii])
            fy1 = np.floor(y1)
            fy0 = np.floor(y0)
            musat = r_exp(
                (_lgammafn_arr(fy1 + 1.0) - _lgammafn_arr(fy0 + 1.0)) / (fy1 - fy0)
            )
            d[ii] = 2.0 * (_dppois(y0, y1, musat) - _dppois(y0, y1, mu[ii]))
        if il.size:  # left censored (sat lik is 1)
            d[il] = -2.0 * _cpois_ppois_log(y[il], mu[il], True)
        if ir.size:  # right censored
            d[ir] = -2.0 * _cpois_ppois_log(y[ir], mu[ir], False)
    return d


def _cpois_Dd(y, mu, censor, level=0):
    """mgcv cpois ``Dd`` (efam.r:388-443): derivatives of the cpois
    deviance w.r.t. μ only — there are no θ blocks at any level. Each
    case reduces to ratios f_k of k-shifted densities/interval-probs/
    CDF-tails against the unshifted one; the interval case's
    ``is.finite(yat·y)`` index test is mgcv's own quirk (0·∞ → NaN rows
    fall through to the pure left/right cases)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    yat = y if censor is None else np.asarray(censor, dtype=float)
    # get case indices... (efam.r:391-396)
    iu = np.where(yat == y)[0]
    with np.errstate(invalid="ignore"):
        ii = np.where(np.isfinite(yat * y) & (yat != y))[0]
    il = np.where(yat == -np.inf)[0]
    ir = np.where(yat == np.inf)[0]
    n = mu.shape[0]
    f1 = np.zeros(n)
    f2 = np.zeros(n)
    f3 = np.zeros(n) if level > 0 else None
    f4 = np.zeros(n) if level > 1 else None

    _es = {"divide": "ignore", "invalid": "ignore", "over": "ignore"}

    if iu.size:  # uncensored
        yiu = y[iu]
        miu = mu[iu]
        with np.errstate(**_es):
            lf = _cpois_dpois_log(yiu, miu)
            f1[iu] = r_exp(_cpois_dpois_log(yiu - 1.0, miu) - lf)
            f2[iu] = r_exp(_cpois_dpois_log(yiu - 2.0, miu) - lf)
            if level > 0:
                f3[iu] = r_exp(_cpois_dpois_log(yiu - 3.0, miu) - lf)
            if level > 1:
                f4[iu] = r_exp(_cpois_dpois_log(yiu - 4.0, miu) - lf)

    if ii.size:  # interval censored
        y0 = np.minimum(y[ii], yat[ii])
        y1 = np.maximum(y[ii], yat[ii])
        mii = mu[ii]
        with np.errstate(**_es):
            lg = _dppois(y0, y1, mii)
            f1[ii] = r_exp(_dppois(y0 - 1.0, y1 - 1.0, mii) - lg)
            f2[ii] = r_exp(_dppois(y0 - 2.0, y1 - 2.0, mii) - lg)
            if level > 0:
                f3[ii] = r_exp(_dppois(y0 - 3.0, y1 - 3.0, mii) - lg)
            if level > 1:
                f4[ii] = r_exp(_dppois(y0 - 4.0, y1 - 4.0, mii) - lg)

    for lt in (True, False):  # do left then right censoring...
        idx = il if lt else ir
        if idx.size:
            yil = y[idx]
            mil = mu[idx]
            with np.errstate(**_es):
                lf = _cpois_ppois_log(yil, mil, lt)
                f1[idx] = r_exp(_cpois_ppois_log(yil - 1.0, mil, lt) - lf)
                f2[idx] = r_exp(_cpois_ppois_log(yil - 2.0, mil, lt) - lf)
                if level > 0:
                    f3[idx] = r_exp(_cpois_ppois_log(yil - 3.0, mil, lt) - lf)
                if level > 1:
                    f4[idx] = r_exp(_cpois_ppois_log(yil - 4.0, mil, lt) - lf)

    r = {"Dmu": -2.0 * (f1 - 1.0), "Dmu2": -2.0 * (f2 - _rpow_int(f1, 2))}
    r["EDmu2"] = r["Dmu2"]
    if level > 0:
        r["Dmu3"] = -2.0 * (f3 - 3.0 * f1 * f2 + 2.0 * _rpow_int(f1, 3))
    if level > 1:
        r["Dmu4"] = -2.0 * (
            f4
            - 4.0 * f3 * f1
            + 12.0 * _rpow_int(f1, 2) * f2
            - 3.0 * _rpow_int(f2, 2)
            - 6.0 * _rpow_int(f1, 4)
        )
    return r


def _cpois_aic(y, mu, censor):
    """mgcv cpois ``aic`` (efam.r:445-465): −2·logLik (no saturated
    reference). NOTE the uncensored selector here is ``is.na(yat) |
    yat==y`` (dev.resids uses plain ``yat==y``) — replicated verbatim."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    yat = y if censor is None else np.asarray(censor, dtype=float)
    d = np.zeros(y.shape[0])
    iu = np.where(np.isnan(yat) | (yat == y))[0]
    if iu.size:
        d[iu] = _cpois_dpois_log(y[iu], mu[iu])
    ii = np.where(np.isfinite(yat) & (yat != y))[0]
    if ii.size:
        y1 = np.maximum(yat[ii], y[ii])
        y0 = np.minimum(yat[ii], y[ii])
        d[ii] = _dppois(y0, y1, mu[ii])
    il = np.where(yat == -np.inf)[0]
    if il.size:
        d[il] = _cpois_ppois_log(y[il], mu[il], True)
    ir = np.where(yat == np.inf)[0]
    if ir.size:
        d[ir] = _cpois_ppois_log(y[ir], mu[ir], False)
    return -2.0 * _rsum(d)


def _cpois_ls_val(y, censor):
    """mgcv cpois ``ls`` (efam.r:467-491): the saturated log-likelihood
    VALUE — uncensored rows contribute dpois(y,y), interval rows the
    dppois at the saturated μ; left/right-censored rows are exactly 0,
    as are all θ/scale derivatives."""
    y = np.asarray(y, dtype=float)
    yat, iu, ii, _il, _ir = _cnorm_cases(y, censor)
    d = np.zeros(y.shape[0])
    if iu.size:
        d[iu] = _cpois_dpois_log(y[iu], y[iu])
    if ii.size:
        y1 = np.maximum(yat[ii], y[ii])
        y0 = np.minimum(yat[ii], y[ii])
        fy1 = np.floor(y1)
        fy0 = np.floor(y0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            mus = r_exp(
                (_lgammafn_arr(fy1 + 1.0) - _lgammafn_arr(fy0 + 1.0)) / (fy1 - fy0)
            )
        d[ii] = _dppois(y0, y1, mus)
    return _rsum(d)


class cpois(Family):
    """Censored Poisson extended family — port of mgcv ``cpois()``
    (efam.r:344-537) with its ``dppois`` helper (efam.r:312-339).

    The response is the same 2-column ``cbind(y, yat)`` censor encoding
    as :class:`cnorm`: ``yat == y`` uncensored, finite ``yat ≠ y``
    interval-censored (the count lies in [min(y,yat), max(y,yat)]),
    ``yat == −∞`` left-censored (count ≤ y), ``yat == +∞`` right-censored
    (count > y). A 1-column response is all-uncensored (plain Poisson
    likelihood).

    There are NO family parameters (``n_theta = 0``; mgcv's getTheta
    returns NULL) and the scale is fixed at φ = 1. ``dev_resids`` is the
    proper deviance (the interval case's saturated μ comes from the
    analytic lgamma mean) and ``ls`` the matching nonzero saturated
    log-lik with zero derivatives. mgcv exports no variance/rd/qf slots
    for cpois — the base-class NotImplementedError/None stand in for
    R's NULL. okLinks: log (default), identity, sqrt.
    """

    name = "cpois"
    canonical_link_name = "log"
    _newton_canonical = "none"
    scale_known = True
    is_extended = True
    n_theta = 0
    _OK_LINKS = ("log", "identity", "sqrt")

    def __init__(self, link: str = "log"):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for cpois family; available '
                f"links are {self._OK_LINKS}"
            )
        # bam's bgam.fit θ-update gate (bam.r:1204-1206): estimate.theta
        # runs between PIRLS iters whenever the extended family has free
        # θ (``family$n.theta>0``; the ``scale<0`` leg never fires here —
        # the censored families carry no ``scale`` slot, so bgam.fit's
        # scale resolves to 1, bam.r:924).
        self.estimate_theta_callback = self.n_theta > 0
        self._censor = None
        self._censorfull = None
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        pass

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.zeros(0)

    def set_censor(self, censor) -> None:
        """Stash the censoring bound (column 1 of the ``cbind(y, yat)``
        response), aligned with the full response. ``None`` ⇒ all
        uncensored (mgcv's ``attr(y,"censor")`` being NULL)."""
        self._censor = None if censor is None else np.asarray(censor, dtype=float)
        self._censorfull = None

    def set_ind(self, ind) -> None:
        """mgcv ``subsety`` (efam.r — identical body on all censored
        families): bam's chunk loop subsets the response *and its censor
        attribute* per chunk. hea carries ``attr(y,"censor")`` on the
        family, so the windowing lands here: stash the full bound on
        first use, window to ``ind``, restore with ``ind=None``
        (mirrors gfam's ``setInd``, gfam.r:78-86)."""
        if self._censorfull is None:
            if ind is None or self._censor is None:
                return  # never windowed / uncensored: nothing to do
            self._censorfull = self._censor
        self._censor = (
            self._censorfull
            if ind is None
            else self._censorfull[np.asarray(ind, dtype=int)]
        )

    def dev_resids(self, y, mu, wt, theta=None):
        return _cpois_dev_resids(y, mu, self._censor)

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        return _cpois_Dd(y, mu, self._censor, level=level)

    def aic(self, y, mu, dev, wt, n, theta=None) -> float:
        return _cpois_aic(y, mu, self._censor)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        ls = _cpois_ls_val(y, self._censor)
        n = np.asarray(y).shape[0]
        # mgcv: lsth1=0, LSTH1=matrix(0,n,1), lsth2=0 (efam.r:487-491).
        return {
            "ls": ls,
            "lsth1": np.array([0.0]),
            "lsth2": np.array([[0.0]]),
            "LSTH1": np.zeros((n, 1)),
        }

    def ls(self, y, wt, scale):
        return np.array([_cpois_ls_val(y, self._censor), 0.0, 0.0])

    def initialize(self, y, wt):
        # mgcv cpois initialize (efam.r:493-500): the matrix split happens
        # at intake; mustart = y (identity) or pmax(y, min(y>0)) — min of
        # the LOGICAL y>0 (0 if any y ≤ 0, else 1), as in cnorm.
        y = np.asarray(y, dtype=float)
        if self.link.name == "identity":
            return y.copy()
        return np.maximum(y, float(np.min(y > 0)))

    def validmu(self, mu) -> bool:
        # efam.r:359-360: identity → finite; log → μ>0; sqrt → μ≥0.
        mu = np.asarray(mu, dtype=float)
        if self.link.name == "identity":
            return bool(np.all(np.isfinite(mu)))
        if self.link.name == "log":
            return bool(np.all(mu > 0))
        return bool(np.all(mu >= 0))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # mgcv cpois postproc (efam.r:502-511): null deviance via
        # find.null.dev; the family label stays plain "cpois".
        null_dev = find_null_dev(
            self, y, eta=linear_predictors, offset=offset, weights=prior_weights
        )
        return {"null_deviance": null_dev, "family_name": "cpois"}

    def __repr__(self):
        return f"cpois(link={self.link.name})"


# ---------------------------------------------------------------------------
# clog (censored logistic) — mgcv ``clog()`` (efam.r:2192-2612, Chris Shen).
#
# Same 2-column ``cbind(y, yat)`` censor encoding as cnorm/cpois; one
# log-scale θ (σ = e^θ, per-datum s_i = e^θ/√wt_i), estimated jointly
# unless ``clog(theta>0)`` fixes it; φ ≡ 1. The local ``log1pexp``/
# ``log1mexp`` helpers are ported VERBATIM, including mgcv's own quirks:
# log1pexp's first mask reads ``x <= 37`` (not −37), so the band
# 33.3 < x ≤ 37 returns exp(x) (a plain typo in mgcv — replicated for
# bit parity); log1mexp leaves a ≤ 0 at 0. The ``aic`` slot contains
# only the SATURATED −2logLik pieces (no μ anywhere) — that is what
# mgcv reports (gam.fit4.r:794 uses the slot verbatim + 2·edf).
# ---------------------------------------------------------------------------


_M_LN2_CLOG = float(np.log(2.0))


def _clog_log1pexp(x):
    """clog's local ``log1pexp`` (efam.r:2235-2241 et al.): log(1+e^x)
    by Mächler bands, with mgcv's sequential-overwrite quirk — the first
    mask is ``x <= 37`` so 33.3 < x ≤ 37 keeps exp(x)."""
    x = np.asarray(x, dtype=float)
    result = x.copy()
    with np.errstate(over="ignore"):
        ii = x <= 37.0
        result[ii] = r_exp(x[ii])
        ii = (-37.0 < x) & (x <= 18.0)
        result[ii] = r_log1p(r_exp(x[ii]))
        ii = (18.0 < x) & (x <= 33.3)
        result[ii] = x[ii] + r_exp(-x[ii])
    return result


def _clog_log1mexp(a):
    """clog's local ``log1mexp`` (efam.r:2243-2248): log(1−e^(−a)) for
    a > 0 by the expm1/log1p split; a ≤ 0 rows stay 0 (mgcv inits the
    result to zeros and never touches them)."""
    a = np.asarray(a, dtype=float)
    result = np.zeros(a.shape)
    with np.errstate(divide="ignore"):
        ii = (0.0 < a) & (a <= _M_LN2_CLOG)
        result[ii] = np.log(-r_expm1(-a[ii]))
        ii = a > _M_LN2_CLOG
        result[ii] = r_log1p(-r_exp(-a[ii]))
    return result


def _clog_dev_resids(y, mu, wt, theta, censor):
    """mgcv clog ``dev.resids`` (efam.r:2233-2302): the proper deviance
    per datum by censoring case, s_i = e^θ/√wt_i."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = float(theta)
    yat, iu, ii, il, ir = _cnorm_cases(y, censor)
    d = np.zeros(y.shape[0])
    if iu.size:  # uncensored
        si = r_exp(theta) / np.sqrt(wt[iu])
        mui = mu[iu]
        yi = y[iu]
        d[iu] = 2.0 * (
            -2.0 * _M_LN2_CLOG
            + ((yi - mui) / si)
            + 2.0 * _clog_log1pexp(-(yi - mui) / si)
        )
    if ii.size:  # interval censored
        si = r_exp(theta) / np.sqrt(wt[ii])
        mui = mu[ii]
        yl = np.minimum(y[ii], yat[ii])
        yr = np.maximum(y[ii], yat[ii])
        lm = (
            ((yr - yl) / (2.0 * si))
            + _clog_log1mexp((yr - yl) / (2.0 * si))
            - _clog_log1pexp((yr - yl) / (2.0 * si))
        )
        line = (
            _clog_log1mexp((yr - yl) / si)
            - _clog_log1pexp((yl - mui) / si)
            - _clog_log1pexp(-(yr - mui) / si)
        )
        d[ii] = 2.0 * (lm - line)
    if il.size:  # left censored
        si = r_exp(theta) / np.sqrt(wt[il])
        mui = mu[il]
        yr = y[il]
        line = -_clog_log1pexp(-(yr - mui) / si)
        d[il] = 2.0 * (0.0 - line)
    if ir.size:  # right censored
        si = r_exp(theta) / np.sqrt(wt[ir])
        mui = mu[ir]
        yl = y[ir]
        line = (-(yl - mui) / si) - _clog_log1pexp(-(yl - mui) / si)
        d[ir] = 2.0 * (0.0 - line)
    return d


def _clog_Dd(y, mu, theta, wt, censor, level=0):
    """mgcv clog ``Dd`` (efam.r:2305-2459): derivatives of the clog
    deviance w.r.t. μ and the log-scale θ, by censoring case. Verbatim
    port — including the interval case's ``(4/si^2)`` Dmu3 scaling as
    written in mgcv; ``^`` sites ride :func:`_rpow_int`."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = float(np.asarray(theta, dtype=float).reshape(-1)[0])
    yat = y if censor is None else np.asarray(censor, dtype=float)
    iu = np.where(yat == y)[0]
    with np.errstate(invalid="ignore"):
        ii = np.where(np.isfinite(yat * y) & (yat != y))[0]
    il = np.where(yat == -np.inf)[0]
    ir = np.where(yat == np.inf)[0]

    n = mu.shape[0]
    Dmu = np.zeros(n)
    Dmu2 = np.zeros(n)
    if level > 0:
        Dth = np.zeros(n)
        Dmuth = np.zeros(n)
        Dmu3 = np.zeros(n)
        Dmu2th = np.zeros(n)
    if level > 1:
        Dmu4 = np.zeros(n)
        Dth2 = np.zeros(n)
        Dmuth2 = np.zeros(n)
        Dmu2th2 = np.zeros(n)
        Dmu3th = np.zeros(n)

    _es = {"divide": "ignore", "invalid": "ignore", "over": "ignore"}

    if iu.size:  # uncensored
        si = r_exp(theta) / np.sqrt(wt[iu])
        yi = y[iu]
        mui = mu[iu]
        with np.errstate(**_es):
            alphai = 1.0 / (2.0 + r_expm1((yi - mui) / si))
            Dmui = 2.0 / si * (2.0 * alphai - 1.0)
            Dmu[iu] = Dmui
            Dmu2i = 4.0 / _rpow_int(si, 2) * alphai * (1.0 - alphai)
            Dmu2[iu] = Dmu2i
            if level > 0:
                Dmuthi = -Dmui + (yi - mui) * Dmu2i
                Dmuth[iu] = Dmuthi
                Dth[iu] = (yi - mui) * Dmui
                Dmu3i = (-1.0 / 2.0) * Dmui * Dmu2i
                Dmu3[iu] = Dmu3i
                Dmu2thi = -2.0 * Dmu2i + (1.0 / 2.0) * (mui - yi) * Dmui * Dmu2i
                Dmu2th[iu] = Dmu2thi
            if level > 1:
                Dth2[iu] = (yi - mui) * Dmuthi
                Dmuth2[iu] = -Dmuthi + (yi - mui) * Dmu2thi
                Dmu4[iu] = (-1.0 / 2.0) * (_rpow_int(Dmu2i, 2) + Dmui * Dmu3i)
                Dmu3th[iu] = (-1.0 / 2.0) * (Dmu2i * Dmuthi + Dmui * Dmu2thi)
                Dmu2th2[iu] = -2.0 * Dmu2thi + (1.0 / 2.0) * (mui - yi) * (
                    Dmui * Dmu2thi + Dmu2i * Dmuthi
                )

    if ii.size:  # interval censored
        yl = np.minimum(y[ii], yat[ii])
        yr = np.maximum(y[ii], yat[ii])
        si = r_exp(theta) / np.sqrt(wt[ii])
        mui = mu[ii]
        with np.errstate(**_es):
            alphai = 1.0 / (2.0 + r_expm1(-(yr - mui) / si))
            betai = 1.0 / (2.0 + r_expm1(-(yl - mui) / si))
            Dmui = 2.0 / si * (1.0 - alphai - betai)
            Dmu[ii] = Dmui
            Dmu2i = (
                2.0
                / _rpow_int(si, 2)
                * (alphai - _rpow_int(alphai, 2) + betai - _rpow_int(betai, 2))
            )
            Dmu2[ii] = Dmu2i
            if level > 0:
                Dmuthi = -Dmui + 2.0 / _rpow_int(si, 2) * (
                    (yr - mui) * (alphai - _rpow_int(alphai, 2))
                    + (yl - mui) * (betai - _rpow_int(betai, 2))
                )
                Dmuth[ii] = Dmuthi
                lmth = (
                    (yr - yl)
                    * (1.0 / si)
                    * (
                        1.0
                        / (
                            r_expm1(-(yr - yl) / (2.0 * si))
                            - r_expm1((yr - yl) / (2.0 * si))
                        )
                    )
                )
                lth = (1.0 / si) * (
                    -(yr - yl) * (1.0 / r_expm1((yr - yl) / si))
                    + (yl - mui) * (1.0 / (r_expm1((mui - yl) / si) + 2.0))
                    - (yr - mui) * (1.0 / (r_expm1((yr - mui) / si) + 2.0))
                )
                Dth[ii] = 2.0 * (lmth - lth)
                Dmu3i = (
                    4.0
                    / _rpow_int(si, 2)
                    * (
                        _rpow_int(alphai, 2)
                        - _rpow_int(alphai, 3)
                        + _rpow_int(betai, 2)
                        - _rpow_int(betai, 3)
                    )
                    - Dmu2i
                )
                Dmu3[ii] = Dmu3i
                Dmu2thi = (
                    -2.0 * Dmu2i
                    + (-1.0 / si) * (Dmuthi + Dmui)
                    + 4.0
                    / _rpow_int(si, 3)
                    * (
                        (yr - mui) * (_rpow_int(alphai, 2) - _rpow_int(alphai, 3))
                        + (yl - mui) * (_rpow_int(betai, 2) - _rpow_int(betai, 3))
                    )
                )
                Dmu2th[ii] = Dmu2thi
            if level > 1:
                lmth2 = -lmth - (1.0 / 2.0) * _rpow_int(yr - yl, 2) * (
                    1.0 / _rpow_int(si, 2)
                ) * _rpow_int(
                    1.0
                    / (
                        r_expm1(-(yr - yl) / (2.0 * si))
                        + -r_expm1((yr - yl) / (2.0 * si))
                    ),
                    2,
                ) * (
                    2.0
                    + r_expm1(-(yr - yl) / (2.0 * si))
                    + r_expm1((yr - yl) / (2.0 * si))
                )
                lth2 = -lth - (1.0 / _rpow_int(si, 2)) * (
                    _rpow_int(yr - yl, 2)
                    * (1.0 / r_expm1((yr - yl) / si))
                    * (1.0 / -r_expm1(-(yr - yl) / si))
                    + _rpow_int(yl - mui, 2)
                    * (1.0 / (r_expm1((mui - yl) / si) + 2.0))
                    * (1.0 / (r_expm1((yl - mui) / si) + 2.0))
                    + _rpow_int(yr - mui, 2)
                    * (1.0 / (r_expm1((yr - mui) / si) + 2.0))
                    * (1.0 / (r_expm1((mui - yr) / si) + 2.0))
                )
                Dth2[ii] = 2.0 * (lmth2 - lth2)
                Dmuth2i = (
                    -3.0 * Dmuthi
                    - 2.0 * Dmui
                    + (-2.0 / _rpow_int(si, 3))
                    * (
                        _rpow_int(yr - mui, 2)
                        * (1.0 - 2.0 * alphai)
                        * (alphai - _rpow_int(alphai, 2))
                        + _rpow_int(yl - mui, 2)
                        * (1.0 - 2.0 * betai)
                        * (betai - _rpow_int(betai, 2))
                    )
                )
                Dmuth2[ii] = Dmuth2i
                Dmu4[ii] = (-4.0 / _rpow_int(si, 3)) * (
                    (2.0 * alphai - 3.0 * _rpow_int(alphai, 2))
                    * (alphai - _rpow_int(alphai, 2))
                    + (2.0 * betai - 3.0 * _rpow_int(betai, 2))
                    * (betai - _rpow_int(betai, 2))
                ) - Dmu3i
                Dmu3th[ii] = -2.0 * Dmu3i + 2.0 * (1.0 / _rpow_int(si, 3)) * (
                    (yr - mui)
                    * (alphai - _rpow_int(alphai, 2))
                    * (1.0 - 6.0 * alphai + 6.0 * _rpow_int(alphai, 2))
                    + (yl - mui)
                    * (betai - _rpow_int(betai, 2))
                    * (1.0 - 6.0 * betai + 6.0 * _rpow_int(betai, 2))
                )
                Dmu2th2[ii] = (
                    -2.0 * Dmu2thi
                    + (1.0 / si) * (Dmui - Dmuth2i)
                    + (-12.0 / _rpow_int(si, 3))
                    * (
                        (yr - mui) * (_rpow_int(alphai, 2) - _rpow_int(alphai, 3))
                        + (yl - mui) * (_rpow_int(betai, 2) - _rpow_int(betai, 3))
                    )
                    + (-4.0 / _rpow_int(si, 4))
                    * (
                        _rpow_int(yr - mui, 2)
                        * (2.0 * alphai - 3.0 * _rpow_int(alphai, 2))
                        * (alphai - _rpow_int(alphai, 2))
                        + _rpow_int(yl - mui, 2)
                        * (2.0 * betai - 3.0 * _rpow_int(betai, 2))
                        * (betai - _rpow_int(betai, 2))
                    )
                )

    if il.size:  # left censored
        si = r_exp(theta) / np.sqrt(wt[il])
        yr = y[il]
        mui = mu[il]
        with np.errstate(**_es):
            alphai = 1.0 / (2.0 + r_expm1(-(yr - mui) / si))
            Dmui = 2.0 / si * (1.0 - alphai)
            Dmu[il] = Dmui
            Dmu2i = 2.0 / _rpow_int(si, 2) * (alphai - _rpow_int(alphai, 2))
            Dmu2[il] = Dmu2i
            if level > 0:
                Dmuthi = -Dmui + (yr - mui) * Dmu2i
                Dmuth[il] = Dmuthi
                Dth[il] = (yr - mui) * Dmui
                Dmu3i = (1.0 / si) * (2.0 * alphai - 1.0) * Dmu2i
                Dmu3[il] = Dmu3i
                Dmu2thi = (
                    -2.0 * Dmu2i
                    + (1.0 / si) * (yr - mui) * (2.0 * alphai - 1.0) * Dmu2i
                )
                Dmu2th[il] = Dmu2thi
            if level > 1:
                Dth2[il] = (yr - mui) * Dmuthi
                Dmuth2[il] = -Dmuthi + (yr - mui) * Dmu2thi
                Dmu4[il] = (
                    -_rpow_int(Dmu2i, 2) + (1.0 / si) * (2.0 * alphai - 1.0) * Dmu3i
                )
                Dmu3th[il] = -(yr - mui) * _rpow_int(Dmu2i, 2) + (1.0 / si) * (
                    2.0 * alphai - 1.0
                ) * (Dmu2thi - Dmu2i)
                Dmu2th2[il] = (
                    -2.0 * Dmu2thi
                    - _rpow_int(yr - mui, 2) * _rpow_int(Dmu2i, 2)
                    + (1.0 / si) * (yr - mui) * (2.0 * alphai - 1.0) * (Dmu2thi - Dmu2i)
                )

    if ir.size:  # right censored
        si = r_exp(theta) / np.sqrt(wt[ir])
        yl = y[ir]
        mui = mu[ir]
        with np.errstate(**_es):
            betai = 1.0 / (2.0 + r_expm1(-(yl - mui) / si))
            Dmui = -(2.0 / si) * betai
            Dmu[ir] = Dmui
            Dmu2i = 2.0 / _rpow_int(si, 2) * (betai - _rpow_int(betai, 2))
            Dmu2[ir] = Dmu2i
            if level > 0:
                Dmuthi = -Dmui + (yl - mui) * Dmu2i
                Dmuth[ir] = Dmuthi
                Dth[ir] = (yl - mui) * Dmui
                Dmu3i = (-1.0 / si) * (1.0 - 2.0 * betai) * Dmu2i
                Dmu3[ir] = Dmu3i
                Dmu2thi = -(2.0 + (1.0 / si) * (yl - mui) * (1.0 - 2.0 * betai)) * Dmu2i
                Dmu2th[ir] = Dmu2thi
            if level > 1:
                Dth2[ir] = (yl - mui) * Dmuthi
                Dmuth2i = -Dmuthi + (yl - mui) * Dmu2thi
                Dmuth2[ir] = Dmuth2i
                Dmu4[ir] = (
                    -_rpow_int(Dmu2i, 2) + (-1.0 / si) * (1.0 - 2.0 * betai) * Dmu3i
                )
                Dmu3th[ir] = (1.0 / si) * (1.0 - 2.0 * betai) * (Dmu2i - Dmu2thi) - (
                    yl - mui
                ) * _rpow_int(Dmu2i, 2)
                Dmu2th2[ir] = (
                    (1.0 / si) * (yl - mui) * (1.0 - 2.0 * betai) * (Dmu2i - Dmu2thi)
                    + -_rpow_int(yl - mui, 2) * _rpow_int(Dmu2i, 2)
                    - 2.0 * Dmu2thi
                )

    EDmu2t = Dmu2.copy()
    EDmu2t[Dmu2 < 0] = 0.0

    r = {"Dmu": Dmu, "Dmu2": Dmu2, "EDmu2": EDmu2t}
    if level > 0:
        r["Dth"] = Dth
        r["Dmuth"] = Dmuth
        r["Dmu3"] = Dmu3
        r["Dmu2th"] = Dmu2th
        r["EDmu2th"] = Dmu2th
    if level > 1:
        r["Dmu4"] = Dmu4
        r["Dth2"] = Dth2
        r["Dmuth2"] = Dmuth2
        r["Dmu2th2"] = Dmu2th2
        r["Dmu3th"] = Dmu3th
    return r


def _clog_aic(y, wt, theta, censor):
    """mgcv clog ``aic`` (efam.r:2462-2515): the slot contains ONLY the
    saturated −2logLik pieces (μ never enters!) — that is literally what
    mgcv reports as the model AIC contribution (gam.fit4.r:794 uses the
    slot verbatim; estimate.gam adds 2·edf). Replicated bug-for-bug."""
    y = np.asarray(y, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = float(theta)
    th = theta - 0.5 * np.log(wt)
    yat, iu, ii, il, ir = _cnorm_cases(y, censor)
    a = np.zeros(y.shape[0])
    if iu.size:
        si = r_exp(theta) / np.sqrt(wt[iu])
        lm = -r_log1p(si - 1.0) - 2.0 * _M_LN2_CLOG
        a[iu] = -2.0 * lm + 2.0 * th[iu]
    if ii.size:
        si = r_exp(theta) / np.sqrt(wt[ii])
        yl = np.minimum(y[ii], yat[ii])
        yr = np.maximum(y[ii], yat[ii])
        lm = (
            ((yr - yl) / (2.0 * si))
            + _clog_log1mexp((yr - yl) / (2.0 * si))
            - _clog_log1pexp((yr - yl) / (2.0 * si))
        )
        a[ii] = -2.0 * lm + 2.0 * th[ii]
    if il.size:
        a[il] = 2.0 * th[il]
    if ir.size:
        a[ir] = 2.0 * th[ir]
    return _rsum(a)


def _clog_ls(y, wt, theta, censor):
    """mgcv clog ``ls`` (efam.r:2517-2564): saturated log-lik with
    NONZERO θ-derivatives (uncensored rows: ∂l_sat/∂θ = −1; interval
    rows the lmth/lmth2 machinery). Left/right rows are zero."""
    y = np.asarray(y, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = float(theta)
    yat, iu, ii, _il, _ir = _cnorm_cases(y, censor)
    n = y.shape[0]
    l0 = np.zeros(n)
    l1 = np.zeros(n)
    l2 = np.zeros(n)
    if iu.size:
        si = r_exp(theta) / np.sqrt(wt[iu])
        l0[iu] = -r_log1p(si - 1.0) - 2.0 * _M_LN2_CLOG
        l1[iu] = -1.0
    if ii.size:
        si = r_exp(theta) / np.sqrt(wt[ii])
        yl = np.minimum(y[ii], yat[ii])
        yr = np.maximum(y[ii], yat[ii])
        l0[ii] = (
            ((yr - yl) / (2.0 * si))
            + _clog_log1mexp((yr - yl) / (2.0 * si))
            - _clog_log1pexp((yr - yl) / (2.0 * si))
        )
        lmth = (
            (yr - yl)
            * (1.0 / si)
            * (
                1.0
                / (r_expm1(-(yr - yl) / (2.0 * si)) - r_expm1((yr - yl) / (2.0 * si)))
            )
        )
        l1[ii] = lmth
        lmth2 = -lmth - (1.0 / 2.0) * _rpow_int(yr - yl, 2) * (
            1.0 / _rpow_int(si, 2)
        ) * _rpow_int(
            1.0 / (r_expm1(-(yr - yl) / (2.0 * si)) + -r_expm1((yr - yl) / (2.0 * si))),
            2,
        ) * (2.0 + r_expm1(-(yr - yl) / (2.0 * si)) + r_expm1((yr - yl) / (2.0 * si)))
        l2[ii] = lmth2
    return (_rsum(l0), _rsum(l1), l1, _rsum(l2))


class clog(Family):
    """Censored logistic extended family — port of mgcv ``clog()``
    (efam.r:2192-2612).

    The single linear predictor ``μ`` is the logistic location; the
    log-scale ``θ`` (σ = e^θ, per-datum s_i = σ/√wt_i) is estimated
    jointly with the smoothing parameters (``clog(theta=σ)`` with σ > 0
    fixes it; σ < 0 supplies |σ| as the starting value). The response is
    the 2-column ``cbind(y, yat)`` censor encoding shared with
    :class:`cnorm` / :class:`cpois`. ``dev_resids`` is the proper
    deviance and ``ls`` a nonzero saturated log-lik with nonzero
    θ-derivatives. mgcv exports no variance/rd/qf slots. okLinks:
    identity (default), log, sqrt.
    """

    name = "clog"
    canonical_link_name = "identity"
    _newton_canonical = "none"
    scale_known = True
    is_extended = True
    n_theta = 1
    _OK_LINKS = ("log", "identity", "sqrt")

    def __init__(self, theta=None, link: str = "identity"):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for clog family; available '
                f"links are {self._OK_LINKS}"
            )
        # mgcv θ intake (efam.r:2213-2221): θ>0 fixed (store log θ,
        # n_theta=0); θ<0 an initial value (store log(−θ)); 0/None → 0.
        if theta is not None and float(theta) != 0.0:
            t = float(theta)
            if t > 0:
                ini = float(np.log(t))
                self.n_theta = 0
            else:
                ini = float(np.log(-t))
        else:
            ini = 0.0
        self._theta = np.array([ini], dtype=float)
        # bam's bgam.fit θ-update gate (bam.r:1204-1206): estimate.theta
        # runs between PIRLS iters whenever the extended family has free
        # θ (``family$n.theta>0``; the ``scale<0`` leg never fires here —
        # the censored families carry no ``scale`` slot, so bgam.fit's
        # scale resolves to 1, bam.r:924).
        self.estimate_theta_callback = self.n_theta > 0
        self._censor = None
        self._censorfull = None
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape[0] != 1:
            raise ValueError(
                f"clog.set_theta expects 1 param (log σ); got shape {v.shape}"
            )
        self._theta = v.copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        return r_exp(th) if trans else th

    def set_censor(self, censor) -> None:
        """Stash the censoring bound (column 1 of the ``cbind(y, yat)``
        response). ``None`` ⇒ all uncensored."""
        self._censor = None if censor is None else np.asarray(censor, dtype=float)
        self._censorfull = None

    def set_ind(self, ind) -> None:
        """mgcv ``subsety`` (efam.r:2595): window the censor bound to the
        bam chunk rows; ``ind=None`` restores (see cnorm.set_ind)."""
        if self._censorfull is None:
            if ind is None or self._censor is None:
                return
            self._censorfull = self._censor
        self._censor = (
            self._censorfull
            if ind is None
            else self._censorfull[np.asarray(ind, dtype=int)]
        )

    def dev_resids(self, y, mu, wt, theta=None):
        th = float(
            self._theta[0]
            if theta is None
            else np.asarray(theta, dtype=float).reshape(-1)[0]
        )
        return _clog_dev_resids(y, mu, wt, th, self._censor)

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        return _clog_Dd(y, mu, theta, wt, self._censor, level=level)

    def aic(self, y, mu, dev, wt, n, theta=None) -> float:
        th = float(
            self._theta[0]
            if theta is None
            else np.asarray(theta, dtype=float).reshape(-1)[0]
        )
        return _clog_aic(y, wt, th, self._censor)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        th = float(
            self._theta[0]
            if theta is None
            else np.asarray(theta, dtype=float).reshape(-1)[0]
        )
        ls0, lsth1, l1_vec, lsth2 = _clog_ls(y, wt, th, self._censor)
        return {
            "ls": ls0,
            "lsth1": np.array([lsth1]),
            "lsth2": np.array([[lsth2]]),
            "LSTH1": l1_vec.reshape(-1, 1),
        }

    def ls(self, y, wt, scale):
        ls0, _, _, _ = _clog_ls(y, wt, float(self._theta[0]), self._censor)
        return np.array([ls0, 0.0, 0.0])

    def initialize(self, y, wt):
        # mgcv clog initialize (efam.r:2566-2573): mustart = y (identity)
        # or pmax(y, min(y>0)) — the LOGICAL min, as in cnorm/cpois.
        y = np.asarray(y, dtype=float)
        if self.link.name == "identity":
            return y.copy()
        return np.maximum(y, float(np.min(y > 0)))

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu, dtype=float)
        if self.link.name == "identity":
            return bool(np.all(np.isfinite(mu)))
        return bool(np.all(mu > 0))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # mgcv clog postproc (efam.r:2575-2585): null deviance via
        # find.null.dev; family relabel "clog(σ)".
        null_dev = find_null_dev(
            self, y, eta=linear_predictors, offset=offset, weights=prior_weights
        )
        sig = _paste_round(self.get_theta(True)[0], 3)
        return {"null_deviance": null_dev, "family_name": f"clog({sig})"}

    def __repr__(self):
        return f"clog(theta={self._theta}, link={self.link.name})"


# ---------------------------------------------------------------------------
# bcg (censored Box-Cox Gaussian) — mgcv ``bcg()`` (efam.r:1477-2170).
#
# Two θ parameters: the Box-Cox λ (natural scale) and log σ; the working
# model is z = bc(y, λ) ~ N(μ, s_i²) with s_i = e^θ₂/√wt_i. The censor
# encoding differs from cnorm: LEFT censoring is ``yat ≤ 0`` (bcg is for
# non-negative responses; y is censored below at 0), interval requires
# ``yat > 0``; right stays ``yat == +∞``. mgcv quirks preserved
# bit-for-bit (all live-R verified):
# * fixed θ (θ₂ > 0) stores ``c(θ₁, log(θ))`` — a LENGTH-3 .Theta whose
#   working log σ is log λ, not log σ (the requested σ is ignored);
# * θ₂ < 0 keeps the RAW (λ, θ₂) as the starting value — the
#   ``theta[2] <- log(-theta[2])`` line runs after iniTheta was taken
#   and is dead;
# * ``bc()``'s ``(y==Inf & λ<0)|(y==0 & λ>0)`` z-branch computes
#   ``z[ii] - 1/l[ii]`` and DISCARDS it (a bare expression, not an
#   assignment) — those rows keep the main-branch value;
# * dev.resids carries mgcv's ``attr(d,"sign") = sign(bc(y,λ)−μ)`` —
#   surfaced through ``residuals_extended`` (residuals.gam's reader).
# pnorm/dnorm/dpnorm are R's nmath ports (pnorm5_vec/dnorm5_vec).
# ---------------------------------------------------------------------------


def _bcg_bc_z(y, la, ls_variant=False):
    """bcg's ``bc(y, λ)`` VALUE — the dev.resids/aic variant (zero-y
    masks use ``y == 0``; efam.r:1513-1534) or the ls variant
    (``y <= 0``; efam.r:2081-2103). λ is scalar in every live call.
    The ``(y==Inf & λ<0)|(y==0 & λ>0)`` branch is mgcv's dead bare
    expression — no assignment happens."""
    y = np.asarray(y, dtype=float)
    la = float(la)
    z = y.copy()
    nina = ~np.isnan(y)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logy = np.where(nina, np.log(y), y)
        if abs(la) < 1e-7:
            ylly = _rpow(y, la) * logy
            yl2 = ylly * logy
            z = np.where(nina, ylly - yl2 * la / 2.0 + yl2 * logy * (la * la) / 6.0, z)
        else:
            z = np.where(nina, (_rpow(y, la) - 1.0) / la, z)
        z[nina & (y == np.inf) & (la >= 0.0)] = np.inf
        low = (y <= 0.0) if ls_variant else (y == 0.0)
        z[nina & low & (la <= 0.0)] = -np.inf
    return z


def _bcg_bc(y, la, deriv=0):
    """bcg Dd's ``bc(y, λ, deriv)`` (efam.r:1597-1644): the Box-Cox
    value z plus ∂z/∂λ (z1) and ∂²z/∂λ² (z2). The z-branch switches to
    the series at |λ| < 1e-7, the DERIVATIVE branch at |λ| < 1e-4 —
    mgcv mixes exact z with series z1 in the band between. λ scalar."""
    y = np.asarray(y, dtype=float)
    la = float(la)
    z = y.copy()
    nina = ~np.isnan(y)
    z1 = np.full(y.shape, np.nan)
    z2 = np.full(y.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logy = np.where(nina, np.log(y), y)
        ylly = logy * _rpow(y, la)
        if abs(la) < 1e-7:
            yl2 = ylly * logy
            z = np.where(nina, ylly - yl2 * la / 2.0 + yl2 * logy * (la * la) / 6.0, z)
        else:
            z = np.where(nina, (_rpow(y, la) - 1.0) / la, z)
        z[nina & (y == np.inf) & (la >= 0.0)] = np.inf
        z[nina & (y == 0.0) & (la <= 0.0)] = -np.inf

        if deriv > 0:
            if abs(la) < 1e-4:
                c0 = ylly * logy
                c1 = c0 * logy
                z1 = np.where(nina, c0 / 2.0 - c1 * la / 6.0, z1)
                if deriv > 1:
                    c2 = c1 * logy
                    z2 = np.where(nina, c1 / 3.0 - c2 * la / 12.0, z2)
            else:
                z1 = np.where(nina, ylly / la - z / la, z1)
                if deriv > 1:
                    z2 = np.where(
                        nina, ylly * (logy - 2.0 / la) / la + 2.0 * z / (la * la), z2
                    )
            ii = nina & (((y == np.inf) & (la < 0.0)) | ((y == 0.0) & (la > 0.0)))
            z1[ii] = 1.0 / (la * la)
            if deriv > 1:
                z2[ii] = -2.0 * z1[ii] / la
            ii = nina & (y == np.inf) & (la >= 0.0)
            z1[ii] = np.inf
            if deriv > 1:
                z2[ii] = np.inf
            ii = nina & (y == 0.0) & (la <= 0.0)
            z1[ii] = np.inf
            if deriv > 1:
                z2[ii] = -np.inf
    return z, z1, z2


def _bcg_ddnorm(x0, x1, a0=0.0, a1=0.0, s0=1.0, s1=1.0):
    """bcg's local ``ddnorm`` (efam.r:1577-1594): log|s1·e^{a1}·φ(x1) −
    s0·e^{a0}·φ(x0)| and its sign. UNLIKE cnorm's ddnorm there is no
    s==0 special-casing — zero-sign rows ride the opposite-sign
    ``logexp1`` branch (s0·s1 = 0 → not ``> 0``), exactly as in mgcv."""
    x0 = np.asarray(x0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    shape = np.broadcast(x0, x1, a0, a1, s0, s1).shape
    a0 = np.broadcast_to(np.asarray(a0, dtype=float), shape)
    a1 = np.broadcast_to(np.asarray(a1, dtype=float), shape)
    s0 = np.broadcast_to(np.asarray(s0, dtype=float), shape).astype(float)
    s1 = np.broadcast_to(np.asarray(s1, dtype=float), shape).astype(float)
    with np.errstate(invalid="ignore"):
        p0 = dnorm5_vec(x0, give_log=True) + a0
        p1 = dnorm5_vec(x1, give_log=True) + a1
    dp = p0.copy()
    sgn = np.ones(shape)
    flip = (
        ((s1 < 0) & (s0 > 0))
        | ((s1 > 0) & (s0 > 0) & (p1 < p0))
        | ((s1 < 0) & (s0 < 0) & (p1 > p0))
    )
    sgn[flip] = -1.0
    swap = p0 > p1
    p0 = p0.copy()
    p1 = p1.copy()
    tmp = p1[swap].copy()
    p1[swap] = p0[swap]
    p0[swap] = tmp
    with np.errstate(invalid="ignore"):
        same = (s0 * s1) > 0
        dp[same] = p0[same] + _logexm1(p1[same] - p0[same])
        dp[~same] = p0[~same] + _cnorm_logexp1(p1[~same] - p0[~same])
    return dp, sgn


def _bcg_cases(y, censor):
    """bcg's censoring index sets (efam.r:1543-1556 / 1658-1662):
    uncensored yat==y; interval finite & yat>0 & yat≠y; LEFT yat ≤ 0
    (bcg censors below at 0, not −∞); right yat==+∞. A y==0==yat row is
    in BOTH iu and il — mgcv's later block overwrites, so keep order."""
    y = np.asarray(y, dtype=float)
    yat = y if censor is None else np.asarray(censor, dtype=float)
    iu = np.where(yat == y)[0]
    ii = np.where(np.isfinite(yat) & (yat > 0) & (yat != y))[0]
    il = np.where(yat <= 0)[0]
    ir = np.where(yat == np.inf)[0]
    return yat, iu, ii, il, ir


def _bcg_dev_resids(y, mu, wt, theta, censor):
    """mgcv bcg ``dev.resids`` (efam.r:1511-1558): −2·(logLik − l_sat)
    per datum on the bc scale; returns ``(d, sign)`` with sign =
    sign(bc(y,λ) − μ) (mgcv's attr)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    th = theta[1] - np.log(wt) / 2.0
    la = float(theta[0])
    yat, iu, ii, il, ir = _bcg_cases(y, censor)
    d = np.zeros(y.shape[0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if iu.size:
            d[iu] = _rpow_int(_bcg_bc_z(y[iu], la) - mu[iu], 2) * r_exp(-2.0 * th[iu])
        if ii.size:
            y1 = np.maximum(yat[ii], y[ii])
            y0 = np.minimum(yat[ii], y[ii])
            ethi = r_exp(-th[ii])
            zz = (_bcg_bc_z(y1, la) - _bcg_bc_z(y0, la)) * ethi / 2.0
            d[ii] = 2.0 * _dpnorm(-zz, zz, log_p=True) - 2.0 * _dpnorm(
                (_bcg_bc_z(y0, la) - mu[ii]) * ethi,
                (_bcg_bc_z(y1, la) - mu[ii]) * ethi,
                log_p=True,
            )
        if il.size:
            d[il] = -2.0 * pnorm5_vec(
                (_bcg_bc_z(y[il], la) - mu[il]) * r_exp(-th[il]), log_p=True
            )
        if ir.size:
            d[ir] = -2.0 * pnorm5_vec(
                -(_bcg_bc_z(y[ir], la) - mu[ir]) * r_exp(-th[ir]), log_p=True
            )
        sgn = np.sign(_bcg_bc_z(y, la) - mu)
    return d, sgn


def _bcg_aic(y, mu, wt, theta, censor):
    """mgcv bcg ``aic`` (efam.r:2031-2075): the full −2·logLik (a clone
    of dev.resids without the saturated reference)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    th = theta[1] - np.log(wt) / 2.0
    la = float(theta[0])
    yat, iu, ii, il, ir = _bcg_cases(y, censor)
    d = np.zeros(y.shape[0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if iu.size:
            d[iu] = -2.0 * dnorm5_vec(
                (_bcg_bc_z(y[iu], la) - mu[iu]) * r_exp(-th[iu]), give_log=True
            )
        if ii.size:
            y1 = np.maximum(yat[ii], y[ii])
            y0 = np.minimum(yat[ii], y[ii])
            ethi = r_exp(-th[ii])
            d[ii] = -2.0 * _dpnorm(
                (_bcg_bc_z(y0, la) - mu[ii]) * ethi,
                (_bcg_bc_z(y1, la) - mu[ii]) * ethi,
                log_p=True,
            )
        if il.size:
            d[il] = -2.0 * pnorm5_vec(
                (_bcg_bc_z(y[il], la) - mu[il]) * r_exp(-th[il]), log_p=True
            )
        if ir.size:
            d[ir] = -2.0 * pnorm5_vec(
                -(_bcg_bc_z(y[ir], la) - mu[ir]) * r_exp(-th[ir]), log_p=True
            )
    return _rsum(d)


def _bcg_ls(y, wt, theta, censor):
    """mgcv bcg ``ls`` (efam.r:2077-2124): the saturated log-lik VALUE
    — uncensored rows carry the Box-Cox Jacobian (λ−1)·log y − th −
    log(2π)/2, interval rows the half-width dpnorm; all θ-derivatives
    are zero. Uses the ls-variant bc (``y ≤ 0`` masks)."""
    y = np.asarray(y, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    th = theta[1] - np.log(wt) / 2.0
    la = float(theta[0])
    yat, iu, ii, _il, _ir = _bcg_cases(y, censor)
    ls = 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if iu.size:
            ls = ls + _rsum((la - 1.0) * np.log(y[iu]) - th[iu] - _LOG2PI / 2.0)
        if ii.size:
            y1 = np.maximum(yat[ii], y[ii])
            y0 = np.minimum(yat[ii], y[ii])
            zz = (
                (
                    _bcg_bc_z(y1, la, ls_variant=True)
                    - _bcg_bc_z(y0, la, ls_variant=True)
                )
                * r_exp(-th[ii])
                / 2.0
            )
            ls = ls + _rsum(_dpnorm(-zz, zz, log_p=True))
    return ls


def _bcg_Dd(y, mu, theta, wt, censor, level=0):
    """mgcv bcg ``Dd`` (efam.r:1559-2029): derivatives of the bcg
    deviance w.r.t. μ and (λ, log σ), by censoring case. Verbatim port;
    θ-matrix layout is mgcv's — D*th (n,2) columns [λ, t], D*th2 (n,3)
    columns [λλ, λt, tt] (= hea's packed upper-triangle for nt=2).
    ``^`` sites ride :func:`_rpow_int`; cancellation control through
    :func:`_bcg_ddnorm` / :func:`_dpnorm`."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    wt = np.asarray(wt, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    th = theta[1] - np.log(wt) / 2.0
    th2 = 2.0 * th
    th3 = 3.0 * th
    la = float(theta[0])
    eth = r_exp(-th)
    e2th = eth * eth
    yat, iu, ii, il, ir = _bcg_cases(y, censor)

    with np.errstate(divide="ignore"):
        logy = np.log(y)

    n = mu.shape[0]
    Dmu = np.zeros(n)
    Dmu2 = np.zeros(n)
    if level > 0:
        Dth = np.zeros((n, 2))  # col order l, t
        Dmuth = np.zeros((n, 2))
        Dmu2th = np.zeros((n, 2))
        Dmu3 = np.zeros(n)
    if level > 1:
        Dth2 = np.zeros((n, 3))  # col order ll, lt, tt
        Dmuth2 = np.zeros((n, 3))
        Dmu2th2 = np.zeros((n, 3))
        Dmu4 = np.zeros(n)
        Dmu3th = np.zeros((n, 2))

    _es = {"divide": "ignore", "invalid": "ignore", "over": "ignore"}

    if iu.size:  # uncensored
        ethi = eth[iu]
        e2thi = e2th[iu]
        with np.errstate(**_es):
            bz, bly, blly = _bcg_bc(y[iu], la, level)
            z = (bz - mu[iu]) * ethi
            Dmui = -2.0 * z * ethi
            Dmu[iu] = Dmui
            Dmu2[iu] = 2.0 * e2thi
            if level > 0:
                Dth[iu, 0] = -2.0 * (logy[iu] - ethi * z * bly)
                Dth[iu, 1] = -2.0 * (_rpow_int(z, 2) - 1.0)
                Dmuth[iu, 0] = -2.0 * e2thi * bly
                Dmuth[iu, 1] = -2.0 * Dmui
                Dmu3[iu] = 0.0
                Dmu2th[iu, 0] = 0.0
                Dmu2th[iu, 1] = -4.0 * e2thi
            if level > 1:
                Dmu4[iu] = 0.0
                Dmu3th[iu, :] = 0.0
                Dth2[iu, 0] = 2.0 * (e2thi * _rpow_int(bly, 2) + ethi * z * blly)
                Dth2[iu, 1] = -4.0 * ethi * z * bly
                Dth2[iu, 2] = 4.0 * _rpow_int(z, 2)
                Dmuth2[iu, 0] = -2.0 * e2thi * blly
                Dmuth2[iu, 1] = 4.0 * e2thi * bly
                Dmuth2[iu, 2] = 4.0 * Dmui
                Dmu2th2[iu, 0] = 0.0
                Dmu2th2[iu, 1] = 0.0
                Dmu2th2[iu, 2] = 8.0 * e2thi

    if ii.size:  # interval censored
        y0 = np.minimum(y[ii], yat[ii])
        y1 = np.maximum(y[ii], yat[ii])
        ethi = eth[ii]
        e2thi = e2th[ii]
        thi = th[ii]
        th3i = th3[ii]
        th2i = th2[ii]
        with np.errstate(**_es):
            bz0, bly0, blly0 = _bcg_bc(y0, la, level)
            z0 = (bz0 - mu[ii]) * ethi
            bz1, bly1, blly1 = _bcg_bc(y1, la, level)
            z1 = (bz1 - mu[ii]) * ethi

            ldp = _dpnorm(z0, z1, log_p=True)
            ldd, sdd = _bcg_ddnorm(z0, z1)
            ldzdz, szdz = _bcg_ddnorm(
                z0, z1, np.log(np.abs(z0)), np.log(np.abs(z1)), np.sign(z0), np.sign(z1)
            )
            Dmui = 2.0 * sdd * r_exp(-thi + ldd - ldp)
            Dmu[ii] = Dmui
            Dt = 2.0 * szdz * r_exp(ldzdz - ldp)
            Dmu2i = _rpow_int(Dmui, 2) / 2.0 + e2thi * Dt
            Dmu2[ii] = Dmu2i
            if level > 0:
                ldz2, sz2 = _bcg_ddnorm(
                    z0, z1, np.log(_rpow_int(z0, 2)), np.log(_rpow_int(z1, 2))
                )
                ldz3, sz3 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(_rpow_int(z0, 3))),
                    np.log(np.abs(_rpow_int(z1, 3))),
                    np.sign(z0),
                    np.sign(z1),
                )
                ldb, sb = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(bly0)),
                    np.log(np.abs(bly1)),
                    np.sign(bly0),
                    np.sign(bly1),
                )
                ldbz, sbz = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(bly0 * z0)),
                    np.log(np.abs(bly1 * z1)),
                    np.sign(bly0 * z0),
                    np.sign(bly1 * z1),
                )
                ldbz2, sbz2 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(bly0 * _rpow_int(z0, 2))),
                    np.log(np.abs(bly1 * _rpow_int(z1, 2))),
                    np.sign(bly0),
                    np.sign(bly1),
                )

                z12 = _rpow_int(z1, 2)
                z02 = _rpow_int(z0, 2)
                z13 = z12 * z1
                z03 = z02 * z0
                Dmu3i = Dmui * (
                    3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0 - e2thi
                ) + 2.0 * sz2 * r_exp(ldz2 - ldp - th3i)
                Dmu3[ii] = Dmu3i
                Dl = -2.0 * sb * r_exp(ldb - ldp - thi)
                Dth[ii, 0] = Dl
                Dth[ii, 1] = Dt
                Dml = Dl * Dmui / 2.0 - 2.0 * sbz * r_exp(ldbz - ldp - th2i)
                Dmuth[ii, 0] = Dml
                Dmt = Dmui * Dt / 2.0 - Dmui + 2.0 * sz2 * r_exp(ldz2 - ldp - thi)
                Dmuth[ii, 1] = Dmt
                Dtt = _rpow_int(Dt, 2) / 2.0 - Dt + 2.0 * sz3 * r_exp(ldz3 - ldp)
                Dlt = Dl * Dt / 2.0 - Dl - 2.0 * sbz2 * r_exp(ldbz2 - ldp - thi)
                Dmu2th[ii, 0] = Dmui * Dml + e2thi * Dlt
                Dmu2th[ii, 1] = Dmui * Dmt + e2thi * (Dtt - 2.0 * Dt)
            if level > 1:
                z14 = z13 * z1
                z04 = z03 * z0
                th4i = 4.0 * thi
                Dmu2t = Dmu2th[ii, 1]
                Dmu2l = Dmu2th[ii, 0]
                a1 = 2.0 * z13 * ethi + Dmui * z12 - 4.0 * z1 * ethi
                a0 = 2.0 * z03 * ethi + Dmui * z02 - 4.0 * z0 * ethi
                lda1, sa1 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(a0)),
                    np.log(np.abs(a1)),
                    np.sign(a0),
                    np.sign(a1),
                )
                Dmu4[ii] = (
                    Dmu2i * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0 - e2thi)
                    + Dmui * (3.0 * Dmu3i - Dmui * Dmu2i) / 2.0
                    + sa1 * r_exp(lda1 - ldp - th3i)
                )
                a1 = bly1 * z1 * (2.0 - z12)
                a0 = bly0 * z0 * (2.0 - z02)
                lda2, sa2 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(a0)),
                    np.log(np.abs(a1)),
                    np.sign(a0),
                    np.sign(a1),
                )
                Dmu3th[ii, 0] = (
                    Dml * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0)
                    + Dmui * (3.0 * Dmu2l - Dmui * Dml) / 2.0
                    - e2thi * Dml
                    + Dl * sz2 * r_exp(ldz2 - ldp - th3i)
                    + 2.0 * sa2 * r_exp(lda2 - ldp - th4i)
                )
                ldz4, sz4 = _bcg_ddnorm(
                    z0, z1, np.log(_rpow_int(z0, 4)), np.log(_rpow_int(z1, 4))
                )
                Dmu3th[ii, 1] = (
                    Dmt * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0)
                    + Dmui * (3.0 * Dmu2t - Dmui * Dmt) / 2.0
                    + e2thi * (2.0 * Dmui - Dmt)
                    + (Dt - 10.0) * sz2 * r_exp(ldz2 - ldp - th3i)
                    + 2.0 * sz4 * r_exp(ldz4 - ldp - th3i)
                )
                a1 = _rpow_int(bly1, 2) * z1 * ethi - blly1
                a0 = _rpow_int(bly0, 2) * z0 * ethi - blly0
                lda3, sa3 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(a0)),
                    np.log(np.abs(a1)),
                    np.sign(a0),
                    np.sign(a1),
                )
                Dll = _rpow_int(Dl, 2) / 2.0 + 2.0 * sa3 * r_exp(lda3 - ldp - thi)
                Dth2[ii, 0] = Dll
                Dth2[ii, 1] = Dlt
                Dth2[ii, 2] = Dtt
                a1 = _rpow_int(bly1, 2) * (z12 - 1.0) * ethi - blly1 * z1
                a0 = _rpow_int(bly0, 2) * (z02 - 1.0) * ethi - blly0 * z0
                lda4, sa4 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(a0)),
                    np.log(np.abs(a1)),
                    np.sign(a0),
                    np.sign(a1),
                )
                Dmll = (
                    (Dl * Dml + Dmui * Dll) / 2.0
                    - Dl * sbz * r_exp(ldbz - ldp - th2i)
                    + 2.0 * sa4 * r_exp(lda4 - ldp - th2i)
                )
                Dmuth2[ii, 0] = Dmll
                ldbz3, sbz3 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(bly0 * z03)),
                    np.log(np.abs(bly1 * z13)),
                    np.sign(bly0 * z0),
                    np.sign(bly1 * z1),
                )
                Dmlt = (
                    (Dl * Dmt + Dmui * Dlt) / 2.0
                    + (6.0 - Dt) * sbz * r_exp(ldbz - ldp - th2i)
                    - 2.0 * sbz3 * r_exp(ldbz3 - ldp - th2i)
                )
                Dmuth2[ii, 1] = Dmlt
                Dmtt = (
                    (Dmt * Dt + Dmui * Dtt) / 2.0
                    - Dmt
                    + (Dt - 6.0) * sz2 * r_exp(ldz2 - ldp - thi)
                    + 2.0 * sz4 * r_exp(ldz4 - ldp - thi)
                )
                Dmuth2[ii, 2] = Dmtt
                a1 = z1 * (_rpow_int(bly1, 2) * (z12 - 2.0) * ethi - blly1 * z1)
                a0 = z0 * (_rpow_int(bly0, 2) * (z02 - 2.0) * ethi - blly0 * z0)
                lda5, sa5 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(a0)),
                    np.log(np.abs(a1)),
                    np.sign(a0),
                    np.sign(a1),
                )
                Dllt = (
                    (Dl * Dlt + Dt * Dll) / 2.0
                    - Dll
                    - Dl * sbz2 * r_exp(ldbz2 - ldp - thi)
                    + 2.0 * sa5 * r_exp(lda5 - ldp - thi)
                )
                ldbz4, sbz4 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(bly0 * z04)),
                    np.log(np.abs(bly1 * z14)),
                    np.sign(bly0),
                    np.sign(bly1),
                )
                Dltt = (
                    (Dl * Dtt + Dt * Dlt) / 2.0
                    - Dlt
                    + (6.0 - Dt) * sbz2 * r_exp(ldbz2 - ldp - thi)
                    - 2.0 * sbz4 * r_exp(ldbz4 - ldp - thi)
                )
                a1 = z13 * (z12 - 3.0)
                a0 = z03 * (z02 - 3.0)
                lda6, sa6 = _bcg_ddnorm(
                    z0,
                    z1,
                    np.log(np.abs(a0)),
                    np.log(np.abs(a1)),
                    np.sign(a0),
                    np.sign(a1),
                )
                Dttt = (
                    Dtt * (Dt - 1.0)
                    + Dt * sz3 * r_exp(ldz3 - ldp)
                    + 2.0 * sa6 * r_exp(lda6 - ldp)
                )
                Dmu2th2[ii, 0] = _rpow_int(Dml, 2) + Dmui * Dmll + e2thi * Dllt
                Dmu2th2[ii, 1] = Dml * Dmt + Dmui * Dmlt + e2thi * (Dltt - 2.0 * Dlt)
                Dmu2th2[ii, 2] = (
                    _rpow_int(Dmt, 2)
                    + Dmui * Dmtt
                    + e2thi * (Dttt - 4.0 * Dtt + 4.0 * Dt)
                )

    if il.size:  # left censoring (y0 = 0, z0 = -Inf, basically)
        y1 = y[il]
        ethi = eth[il]
        e2thi = e2th[il]
        thi = th[il]
        th3i = th3[il]
        th2i = th2[il]
        with np.errstate(**_es):
            bz1, bly1, blly1 = _bcg_bc(y1, la, level)
            z1 = (bz1 - mu[il]) * ethi
            ldp = pnorm5_vec(z1, log_p=True)
            ldn = dnorm5_vec(z1, give_log=True)
            Dmui = 2.0 * r_exp(-thi + ldn - ldp)
            Dmu[il] = Dmui
            Dt = 2.0 * np.sign(z1) * r_exp(ldn + np.log(np.abs(z1)) - ldp)
            Dmu2i = _rpow_int(Dmui, 2) / 2.0 + e2thi * Dt
            Dmu2[il] = Dmu2i
            if level > 0:
                z12 = _rpow_int(z1, 2)
                z13 = z12 * z1
                Dmu3i = Dmui * (
                    3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0 - e2thi
                ) + 2.0 * np.sign(z12) * r_exp(ldn + np.log(np.abs(z12)) - ldp - th3i)
                Dmu3[il] = Dmu3i
                Dl = (
                    -2.0 * np.sign(bly1) * r_exp(ldn + np.log(np.abs(bly1)) - ldp - thi)
                )
                Dth[il, 0] = Dl
                Dth[il, 1] = Dt
                a1 = bly1 * z1
                Dml = Dl * Dmui / 2.0 - 2.0 * np.sign(a1) * r_exp(
                    ldn + np.log(np.abs(a1)) - ldp - th2i
                )
                Dmuth[il, 0] = Dml
                Dmt = (
                    Dmui * Dt / 2.0
                    - Dmui
                    + 2.0 * np.sign(z12) * r_exp(ldn + np.log(np.abs(z12)) - ldp - thi)
                )
                Dmuth[il, 1] = Dmt
                Dtt = (
                    _rpow_int(Dt, 2) / 2.0
                    - Dt
                    + 2.0 * np.sign(z13) * r_exp(ldn + np.log(np.abs(z13)) - ldp)
                )
                a1 = bly1 * z12
                Dlt = (
                    Dl * Dt / 2.0
                    - Dl
                    - 2.0 * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - thi)
                )
                Dmu2th[il, 0] = Dmui * Dml + e2thi * Dlt
                Dmu2th[il, 1] = Dmui * Dmt + e2thi * (Dtt - 2.0 * Dt)
            if level > 1:
                z14 = z13 * z1
                th4i = 4.0 * thi
                Dmu2t = Dmu2th[il, 1]
                Dmu2l = Dmu2th[il, 0]
                a1 = 2.0 * z13 * ethi + Dmui * z12 - 4.0 * z1 * ethi
                Dmu4[il] = (
                    Dmu2i * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0 - e2thi)
                    + Dmui * (3.0 * Dmu3i - Dmui * Dmu2i) / 2.0
                    + np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th3i)
                )
                a1 = bly1 * z1 * (2.0 - z12)
                Dmu3th[il, 0] = (
                    Dml * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0)
                    + Dmui * (3.0 * Dmu2l - Dmui * Dml) / 2.0
                    - e2thi * Dml
                    + Dl * np.sign(z12) * r_exp(ldn + np.log(np.abs(z12)) - ldp - th3i)
                    + 2.0 * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th4i)
                )
                Dmu3th[il, 1] = (
                    Dmt * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0)
                    + Dmui * (3.0 * Dmu2t - Dmui * Dmt) / 2.0
                    + e2thi * (2.0 * Dmui - Dmt)
                    + (Dt - 10.0) * r_exp(ldn + np.log(z12) - ldp - th3i)
                    + 2.0 * r_exp(ldn + np.log(z14) - ldp - th3i)
                )
                a1 = _rpow_int(bly1, 2) * z1 * ethi - blly1
                Dll = _rpow_int(Dl, 2) / 2.0 + 2.0 * np.sign(a1) * r_exp(
                    ldn + np.log(np.abs(a1)) - ldp - thi
                )
                Dth2[il, 0] = Dll
                Dth2[il, 1] = Dlt
                Dth2[il, 2] = Dtt
                a2 = _rpow_int(bly1, 2) * (z12 - 1.0) * ethi - blly1 * z1
                a1 = bly1 * z1
                Dmll = (
                    (Dl * Dml + Dmui * Dll) / 2.0
                    - Dl * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th2i)
                    + 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - th2i)
                )
                Dmuth2[il, 0] = Dmll
                a2 = bly1 * z13
                Dmlt = (
                    (Dl * Dmt + Dmui * Dlt) / 2.0
                    + (6.0 - Dt)
                    * np.sign(a1)
                    * r_exp(ldn + np.log(np.abs(a1)) - ldp - th2i)
                    - 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - th2i)
                )
                Dmuth2[il, 1] = Dmlt
                Dmtt = (
                    (Dmt * Dt + Dmui * Dtt) / 2.0
                    - Dmt
                    + (Dt - 6.0) * r_exp(ldn + np.log(z12) - ldp - thi)
                    + 2.0 * np.sign(z14) * r_exp(ldn + np.log(np.abs(z14)) - ldp - thi)
                )
                Dmuth2[il, 2] = Dmtt
                a2 = z1 * (_rpow_int(bly1, 2) * (z12 - 2.0) * ethi - blly1 * z1)
                a1 = bly1 * z12
                Dllt = (
                    (Dl * Dlt + Dt * Dll) / 2.0
                    - Dll
                    - Dl * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - thi)
                    + 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - thi)
                )
                a1 = bly1 * z12
                a2 = bly1 * z14
                Dltt = (
                    (Dl * Dtt + Dt * Dlt) / 2.0
                    - Dlt
                    + (6.0 - Dt)
                    * np.sign(a1)
                    * r_exp(ldn + np.log(np.abs(a1)) - ldp - thi)
                    - 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - thi)
                )
                a1 = z13 * (z12 - 3.0)
                Dttt = (
                    Dtt * (Dt - 1.0)
                    + Dt * np.sign(z13) * r_exp(ldn + np.log(np.abs(z13)) - ldp)
                    + 2.0 * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp)
                )
                Dmu2th2[il, 0] = _rpow_int(Dml, 2) + Dmui * Dmll + e2thi * Dllt
                Dmu2th2[il, 1] = Dml * Dmt + Dmui * Dmlt + e2thi * (Dltt - 2.0 * Dlt)
                Dmu2th2[il, 2] = (
                    _rpow_int(Dmt, 2)
                    + Dmui * Dmtt
                    + e2thi * (Dttt - 4.0 * Dtt + 4.0 * Dt)
                )

    if ir.size:  # right censoring - basically y1 = Inf
        y0 = y[ir]
        ethi = eth[ir]
        e2thi = e2th[ir]
        thi = th[ir]
        th3i = th3[ir]
        th2i = th2[ir]
        with np.errstate(**_es):
            bz0, bly0, blly0 = _bcg_bc(y0, la, level)
            z0 = (bz0 - mu[ir]) * ethi
            ldp = pnorm5_vec(-z0, log_p=True)
            ldn = dnorm5_vec(z0, give_log=True)
            Dmui = -2.0 * r_exp(-thi + ldn - ldp)
            Dmu[ir] = Dmui
            Dt = -2.0 * np.sign(z0) * r_exp(ldn + np.log(np.abs(z0)) - ldp)
            Dmu2i = _rpow_int(Dmui, 2) / 2.0 + e2thi * Dt
            Dmu2[ir] = Dmu2i
            if level > 0:
                z02 = _rpow_int(z0, 2)
                z03 = z02 * z0
                Dmu3i = Dmui * (
                    3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0 - e2thi
                ) - 2.0 * np.sign(z02) * r_exp(ldn + np.log(np.abs(z02)) - ldp - th3i)
                Dmu3[ir] = Dmu3i
                Dl = 2.0 * np.sign(bly0) * r_exp(ldn + np.log(np.abs(bly0)) - ldp - thi)
                Dth[ir, 0] = Dl
                Dth[ir, 1] = Dt
                a1 = bly0 * z0
                Dml = Dl * Dmui / 2.0 + 2.0 * np.sign(a1) * r_exp(
                    ldn + np.log(np.abs(a1)) - ldp - th2i
                )
                Dmuth[ir, 0] = Dml
                Dmt = (
                    Dmui * Dt / 2.0
                    - Dmui
                    - 2.0 * np.sign(z02) * r_exp(ldn + np.log(np.abs(z02)) - ldp - thi)
                )
                Dmuth[ir, 1] = Dmt
                Dtt = (
                    _rpow_int(Dt, 2) / 2.0
                    - Dt
                    - 2.0 * np.sign(z03) * r_exp(ldn + np.log(np.abs(z03)) - ldp)
                )
                a1 = bly0 * z02
                Dlt = (
                    Dl * Dt / 2.0
                    - Dl
                    + 2.0 * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - thi)
                )
                Dmu2th[ir, 0] = Dmui * Dml + e2thi * Dlt
                Dmu2th[ir, 1] = Dmui * Dmt + e2thi * (Dtt - 2.0 * Dt)
            if level > 1:
                z04 = z03 * z0
                th4i = 4.0 * thi
                Dmu2t = Dmu2th[ir, 1]
                Dmu2l = Dmu2th[ir, 0]
                a1 = 2.0 * z03 * ethi + Dmui * z02 - 4.0 * z0 * ethi
                Dmu4[ir] = (
                    Dmu2i * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0 - e2thi)
                    + Dmui * (3.0 * Dmu3i - Dmui * Dmu2i) / 2.0
                    - np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th3i)
                )
                a1 = bly0 * z0 * (2.0 - z02)
                Dmu3th[ir, 0] = (
                    Dml * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0)
                    + Dmui * (3.0 * Dmu2l - Dmui * Dml) / 2.0
                    - e2thi * Dml
                    - Dl * np.sign(z02) * r_exp(ldn + np.log(np.abs(z02)) - ldp - th3i)
                    - 2.0 * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th4i)
                )
                Dmu3th[ir, 1] = (
                    Dmt * (3.0 * Dmu2i / 2.0 - _rpow_int(Dmui, 2) / 4.0)
                    + Dmui * (3.0 * Dmu2t - Dmui * Dmt) / 2.0
                    + e2thi * (2.0 * Dmui - Dmt)
                    - (Dt - 10.0) * r_exp(ldn + np.log(z02) - ldp - th3i)
                    - 2.0 * r_exp(ldn + np.log(z04) - ldp - th3i)
                )
                a1 = _rpow_int(bly0, 2) * z0 * ethi - blly0
                Dll = _rpow_int(Dl, 2) / 2.0 - 2.0 * np.sign(a1) * r_exp(
                    ldn + np.log(np.abs(a1)) - ldp - thi
                )
                Dth2[ir, 0] = Dll
                Dth2[ir, 1] = Dlt
                Dth2[ir, 2] = Dtt
                a2 = _rpow_int(bly0, 2) * (z02 - 1.0) * ethi - blly0 * z0
                a1 = bly0 * z0
                Dmll = (
                    (Dl * Dml + Dmui * Dll) / 2.0
                    + Dl * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - th2i)
                    - 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - th2i)
                )
                Dmuth2[ir, 0] = Dmll
                a2 = bly0 * z03
                Dmlt = (
                    (Dl * Dmt + Dmui * Dlt) / 2.0
                    - (6.0 - Dt)
                    * np.sign(a1)
                    * r_exp(ldn + np.log(np.abs(a1)) - ldp - th2i)
                    + 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - th2i)
                )
                Dmuth2[ir, 1] = Dmlt
                Dmtt = (
                    (Dmt * Dt + Dmui * Dtt) / 2.0
                    - Dmt
                    - (Dt - 6.0) * r_exp(ldn + np.log(z02) - ldp - thi)
                    - 2.0 * r_exp(ldn + np.log(z04) - ldp - thi)
                )
                Dmuth2[ir, 2] = Dmtt
                a2 = z0 * (_rpow_int(bly0, 2) * (z02 - 2.0) * ethi - blly0 * z0)
                a1 = bly0 * z02
                Dllt = (
                    (Dl * Dlt + Dt * Dll) / 2.0
                    - Dll
                    + Dl * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp - thi)
                    - 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - thi)
                )
                a2 = bly0 * z04
                Dltt = (
                    (Dl * Dtt + Dt * Dlt) / 2.0
                    - Dlt
                    - (6.0 - Dt)
                    * np.sign(a1)
                    * r_exp(ldn + np.log(np.abs(a1)) - ldp - thi)
                    + 2.0 * np.sign(a2) * r_exp(ldn + np.log(np.abs(a2)) - ldp - thi)
                )
                a1 = z03 * (z02 - 3.0)
                Dttt = (
                    Dtt * (Dt - 1.0)
                    - Dt * np.sign(z03) * r_exp(ldn + np.log(np.abs(z03)) - ldp)
                    - 2.0 * np.sign(a1) * r_exp(ldn + np.log(np.abs(a1)) - ldp)
                )
                Dmu2th2[ir, 0] = _rpow_int(Dml, 2) + Dmui * Dmll + e2thi * Dllt
                Dmu2th2[ir, 1] = Dml * Dmt + Dmui * Dmlt + e2thi * (Dltt - 2.0 * Dlt)
                Dmu2th2[ir, 2] = (
                    _rpow_int(Dmt, 2)
                    + Dmui * Dmtt
                    + e2thi * (Dttt - 4.0 * Dtt + 4.0 * Dt)
                )

    r = {"Dmu": Dmu, "Dmu2": Dmu2, "EDmu2": Dmu2}
    if level > 0:
        r["Dth"] = Dth
        r["Dmuth"] = Dmuth
        r["Dmu3"] = Dmu3
        r["Dmu2th"] = Dmu2th
        r["EDmu2th"] = Dmu2th
    if level > 1:
        r["Dmu4"] = Dmu4
        r["Dth2"] = Dth2
        r["Dmuth2"] = Dmuth2
        r["Dmu2th2"] = Dmu2th2
        r["Dmu3th"] = Dmu3th
    return r


class bcg(Family):
    """Censored Box-Cox Gaussian extended family — port of mgcv ``bcg()``
    (efam.r:1477-2170).

    ``bc(y, λ) ~ N(μ, σ²/wt)`` with both θ = (λ, log σ) estimated
    jointly by default. The response is non-negative with the
    2-column ``cbind(y, yat)`` censor encoding, but the LEFT-censor
    marker is ``yat ≤ 0`` (censored below at zero) and interval bounds
    must be positive; ``yat == +∞`` is right-censoring as usual.

    θ intake replicates mgcv exactly, quirks included (live-R
    verified): ``theta=c(λ,σ)`` with σ > 0 stores the LENGTH-3
    ``c(λ, log λ, log σ)`` with ``n_theta = 0`` — the working log σ is
    ``log λ``, so the requested σ is ignored; σ < 0 keeps the raw
    ``(λ, σ)`` as the starting value (σ becomes the starting LOG scale);
    σ = 0 or ``theta=None`` starts at (1, 0). ``dev_resids`` is the
    proper deviance on the bc scale; deviance-residual signs come from
    ``sign(bc(y,λ) − μ)`` via :meth:`residuals_extended` (mgcv's
    ``attr(d,"sign")``). mgcv exports no variance/rd/qf slots.
    okLinks: identity (default), log, sqrt.
    """

    name = "bcg"
    canonical_link_name = "identity"
    _newton_canonical = "none"
    scale_known = True
    is_extended = True
    n_theta = 2
    _OK_LINKS = ("log", "identity", "sqrt")

    def __init__(self, theta=None, link: str = "identity"):
        if link not in self._OK_LINKS:
            raise ValueError(
                f'link "{link}" not available for bcg family; available '
                f"links are {self._OK_LINKS}"
            )
        if theta is not None:
            t = np.asarray(theta, dtype=float).reshape(-1)
            if t.shape[0] != 2:
                raise ValueError("theta should be length 2")
            if t[1] <= 0:
                ini = t.copy()
            else:
                with np.errstate(invalid="ignore", divide="ignore"):
                    ini = np.concatenate([t[:1], np.log(t)])
                self.n_theta = 0
        else:
            ini = np.array([1.0, 0.0])
        self._theta = np.asarray(ini, dtype=float)
        # bam's bgam.fit θ-update gate (bam.r:1204-1206): estimate.theta
        # runs between PIRLS iters whenever the extended family has free
        # θ (``family$n.theta>0``; the ``scale<0`` leg never fires here —
        # the censored families carry no ``scale`` slot, so bgam.fit's
        # scale resolves to 1, bam.r:924).
        self.estimate_theta_callback = self.n_theta > 0
        self._censor = None
        self._censorfull = None
        super().__init__(link=link)

    def set_theta(self, values) -> None:
        self._theta = np.asarray(values, dtype=float).reshape(-1).copy()

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        if trans:
            th[1] = r_exp(th[1])
        return th

    def set_censor(self, censor) -> None:
        """Stash the censoring bound (column 1 of ``cbind(y, yat)``)."""
        self._censor = None if censor is None else np.asarray(censor, dtype=float)
        self._censorfull = None

    def set_ind(self, ind) -> None:
        """mgcv ``subsety`` (efam.r:2154): window the censor bound to the
        bam chunk rows; ``ind=None`` restores (see cnorm.set_ind)."""
        if self._censorfull is None:
            if ind is None or self._censor is None:
                return
            self._censorfull = self._censor
        self._censor = (
            self._censorfull
            if ind is None
            else self._censorfull[np.asarray(ind, dtype=int)]
        )

    def dev_resids(self, y, mu, wt, theta=None):
        th = (
            self._theta if theta is None else np.asarray(theta, dtype=float).reshape(-1)
        )
        d, sgn = _bcg_dev_resids(y, mu, wt, th, self._censor)
        self._dev_sign = sgn
        return d

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        return _bcg_Dd(y, mu, theta, wt, self._censor, level=level)

    def aic(self, y, mu, dev, wt, n, theta=None) -> float:
        th = (
            self._theta if theta is None else np.asarray(theta, dtype=float).reshape(-1)
        )
        return _bcg_aic(y, mu, wt, th, self._censor)

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        th = (
            self._theta if theta is None else np.asarray(theta, dtype=float).reshape(-1)
        )
        ls = _bcg_ls(y, wt, th, self._censor)
        n = np.asarray(y).shape[0]
        return {
            "ls": ls,
            "lsth1": np.zeros(2),
            "lsth2": np.zeros((2, 2)),
            "LSTH1": np.zeros((n, 2)),
        }

    def ls(self, y, wt, scale):
        return np.array([_bcg_ls(y, wt, self._theta, self._censor), 0.0, 0.0])

    def residuals_extended(self, y, mu, wt, type: str = "deviance"):
        """Deviance residuals with mgcv's ``attr(d,"sign")`` — the sign
        lives on the bc scale (``sign(bc(y,λ)−μ)``); the raw
        ``sign(y−μ)`` default would compare y to a bc-scale μ."""
        if type != "deviance":
            raise NotImplementedError(f"bcg residuals: type {type!r} not implemented")
        d, sgn = _bcg_dev_resids(
            np.asarray(y, dtype=float),
            np.asarray(mu, dtype=float),
            np.asarray(wt, dtype=float),
            self._theta,
            self._censor,
        )
        return np.sqrt(np.maximum(d, 0.0)) * sgn

    def initialize(self, y, wt):
        # mgcv bcg initialize (efam.r:2127-2134): negative responses
        # stop; mustart = y (identity) or pmax(y, min(y>0)).
        y = np.asarray(y, dtype=float)
        if np.any(y < 0):
            raise ValueError("response must be non-negative")
        if self.link.name == "identity":
            return y.copy()
        return np.maximum(y, float(np.min(y > 0)))

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu, dtype=float)
        if self.link.name == "identity":
            return bool(np.all(np.isfinite(mu)))
        return bool(np.all(mu > 0))

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        # mgcv bcg postproc (efam.r:2136-2147): null deviance via
        # find.null.dev; relabel "bcg(λ,σ)" (all getTheta(TRUE) elements
        # — three for the fixed-θ quirk case).
        null_dev = find_null_dev(
            self, y, eta=linear_predictors, offset=offset, weights=prior_weights
        )
        lab = _paste_round(self.get_theta(True), 3)
        return {"null_deviance": null_dev, "family_name": f"bcg({lab})"}

    def __repr__(self):
        return f"bcg(theta={self._theta}, link={self.link.name})"


# ---------------------------------------------------------------------------
# gfam (grouped families) — mgcv ``gfam()`` (gfam.r:3-604): one response
# vector drawn from several distributions, supplied as a two-column
# ``cbind(y, index)`` where column 2 indexes the family list (1-based).
# Always an ``extended.family`` with the overall scale fixed at 1;
# component scale parameters (gaussian σ², Gamma φ, tw φ, …) join the
# θ vector as log-scales and are estimated by REML alongside component
# family parameters. Regular exponential members are adapted on the fly
# (fix.family.var derivatives + the raw fix.family.ls table below).
# ---------------------------------------------------------------------------


def _gfam_exp_ls(fam, y, w, scale):
    """Raw ``fix.family.ls`` saturated log-likelihood for an exponential
    family member (gam.fit3.r:2497-2548): ``c(ls, dls/dφ, d²ls/dφ²)`` —
    derivatives w.r.t. the SCALE itself, not log scale (gfam's ls does
    its own chain rule on these, gfam.r:347-350). ``Family.ls`` can't be
    reused here: it returns log-scale derivatives, and re-dividing would
    change mgcv's rounding order.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    name = fam.name
    if name == "gaussian":
        good = w > 0
        nobs = float(np.sum(good))
        with np.errstate(divide="ignore"):
            lw = np.log(w[good])
        return np.array(
            [
                -nobs * math.log(2.0 * math.pi * scale) / 2.0 + _rsum(lw) / 2.0,
                -nobs / (2.0 * scale),
                nobs / (2.0 * scale * scale),
            ]
        )
    if name == "poisson":
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = _nmath._disp("dpois", _nmath.dpois, [y, y], (True,))
        return np.array([_rsum(logp * w), 0.0, 0.0])
    if name == "binomial":
        m = w
        good = m > 0
        weight = np.where(good, w / np.where(good, m, 1.0), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = _dbinom_raw_disp(np.rint(m * y), np.rint(m), y, 1.0 - y, True)
        return np.array([-(-2.0 * _rsum(weight * logp)) / 2.0, 0.0, 0.0])
    if name == "Gamma":
        good = w > 0
        y = y[good]
        w = w[good]
        sw = scale / w
        isw = 1.0 / sw
        lsw = np.log(sw)
        k1 = -_lgammafn_arr(isw) - lsw / sw - isw
        ls0 = _rsum(k1 - np.log(y))
        k2 = (_nmath.psigamma_vec(isw, 0) + lsw) / (sw * sw)
        d1 = _rsum(k2 / w)
        k3 = (
            -_nmath.psigamma_vec(isw, 1) / sw
            + (1.0 - 2.0 * lsw - 2.0 * _nmath.psigamma_vec(isw, 0))
        ) / _rpow_int(sw, 3)
        d2 = _rsum(k3 / _rpow_int(w, 2))
        return np.array([ls0, d1, d2])
    if name in ("quasi", "quasipoisson", "quasibinomial"):
        good = w > 0
        nobs = float(np.sum(good))
        with np.errstate(divide="ignore"):
            lw = np.log(w[good])
        return np.array(
            [
                -nobs * math.log(scale) / 2.0 + _rsum(lw) / 2.0,
                -nobs / (2.0 * scale),
                nobs / (2.0 * scale * scale),
            ]
        )
    if name == "inverse.gaussian":
        good = w > 0
        nobs = float(np.sum(good))
        with np.errstate(divide="ignore"):
            lw = np.log(w[good])
        return np.array(
            [
                -_rsum(np.log(2.0 * math.pi * scale * _rpow_int(y[good], 3))) / 2.0
                + _rsum(lw) / 2.0,
                -nobs / (2.0 * scale),
                nobs / (2.0 * scale * scale),
            ]
        )
    raise ValueError("family not recognised")


def _gfam_is_ext(f: Family) -> bool:
    """mgcv's ``inherits(fam, "extended.family")`` for gfam member
    classification. hea's ``Family.is_extended`` flag serves bam's
    Newton-branch gating and is False on ``tw`` (which the engine
    special-cases by type — gam.py ``_family_mgcv_extended``); mgcv's
    tw IS an extended family, so test both."""
    return isinstance(f, tw) or f.is_extended


def _gfam_kj(j, n):
    """gfam.r:115 ``kj(j,n) = (2n-j+1)j/2`` — packed row-major
    upper-triangle offsets: elements in the first ``j`` rows of an
    ``n×n`` symmetric upper triangle. Vector-safe on ``j``."""
    return (2 * n - j + 1) * j // 2


def _gfam_filth(n, j, nth):
    """gfam.r:116-122 ``filth``: 0-based positions, in the total packed
    θ² vector (n total θs, row-major upper triangle), of the θ²-block of
    a family whose ``nth`` θs start at 1-based position ``j``. Order
    matches the family's own packed Dth2 columns."""
    a = np.concatenate([np.arange(1, nth - c + 1) for c in range(nth)])
    reps = np.repeat(_gfam_kj(np.arange(nth), n - j + 1), np.arange(nth, 0, -1))
    return (reps + a + _gfam_kj(j - 1, n)) - 1


def _gfam_filsc(n, j, nth):
    """gfam.r:123-129 ``filsc``: 0-based positions of the (θ_k, ρ) and
    (ρ, ρ) pairs for a family with ``nth`` θs plus a trailing log-scale
    ρ, the block starting at 1-based position ``j``."""
    k = np.arange(nth + 1)
    return (_gfam_kj(k, n - j + 1) + np.arange(nth + 1, 0, -1) + _gfam_kj(j - 1, n)) - 1


class _GfamLink(Link):
    """Per-observation dispatching link for :class:`gfam` — the port of
    gfam's linkfun/linkinv/mu.eta/g2g/g3g/g4g/valideta slots
    (gfam.r:235-314), each looping the family list over ``fi == i``
    subsets. ``name`` is the brace-joined link string, never
    "identity", so ``Family.dDeta`` always takes its general branch —
    exactly as mgcv's dDeta does for gfam (``family$link != "identity"``
    even when every member link is identity)."""

    def __init__(self, fam: gfam):
        self._fam = fam
        self.name = "{" + ",".join(f.link.name for f in fam._fl) + "}"

    def _dispatch(self, x, method):
        x = np.asarray(x, dtype=float)
        out = x.copy()
        fi = self._fam._fi_checked(x.shape[0])
        for i, f in enumerate(self._fam._fl):
            ii = np.where(fi == i + 1)[0]
            if ii.size:
                out[ii] = getattr(f.link, method)(x[ii])
        return out

    def link(self, mu):
        return self._dispatch(mu, "link")

    def linkinv(self, eta):
        return self._dispatch(eta, "linkinv")

    def mu_eta(self, eta):
        return self._dispatch(eta, "mu_eta")

    def g2g(self, mu):
        return self._dispatch(mu, "g2g")

    def g3g(self, mu):
        return self._dispatch(mu, "g3g")

    def g4g(self, mu):
        return self._dispatch(mu, "g4g")

    def valideta(self, eta) -> bool:
        eta = np.asarray(eta, dtype=float)
        fi = self._fam._fi_checked(eta.shape[0])
        for i, f in enumerate(self._fam._fl):
            ii = np.where(fi == i + 1)[0]
            if ii.size and not f.link.valideta(eta[ii]):
                return False
        return True


# Member intake for R-style name strings (gfam.r:23 eval(parse(text=)));
# values are the hea constructors.
_GFAM_MEMBER_NAMES: dict = {}


def _gfam_member(spec) -> Family:
    """Normalize one ``fl`` entry (gfam.r:23-25): a name string, a
    constructor/callable, or a Family instance."""
    if isinstance(spec, str):
        ctor = _GFAM_MEMBER_NAMES.get(spec)
        if ctor is None:
            raise ValueError("family not recognized")
        spec = ctor
    if isinstance(spec, Family):
        return spec
    if callable(spec):
        out = spec()
        if isinstance(out, Family):
            return out
    raise ValueError("family not recognized")


class gfam(Family):
    """Grouped families — mechanical port of mgcv ``gfam(fl)``
    (gfam.r:3-604).

    The response is ``cbind(y, index)``: column 1 the observation,
    column 2 the 1-based index into ``fl`` of the family it follows.
    Members may be exponential families (adapted on the fly; scale
    fixed at 1 for poisson/binomial, otherwise a free log-scale θ) or
    extended families (tw additionally gets a free log-scale θ). The
    grouped family is itself extended with overall scale 1; general
    (multi-LP) members are not supported, as in mgcv.
    """

    canonical_link_name = "identity"  # never used; link is _GfamLink
    _newton_canonical = "none"  # gfam.r:603 canonical="none"
    scale_known = True  # overall scale fixed at 1
    is_extended = True

    def __init__(self, fl):
        fl = [_gfam_member(f) for f in fl]
        if not fl:
            raise ValueError("family not recognized")
        n_theta = 0
        theta_parts = []
        need_rsd = False
        names = []
        for f in fl:
            if isinstance(f, GeneralFamily):
                # gfam.r:55 (fam_class check), message verbatim.
                raise NotImplementedError("general familes not implemented so far")
            if not _gfam_is_ext(f):
                # gfam.r:29-30: fix.family.ls(fix.family.var(fam)) — the
                # derivative slots are already on every hea family; the
                # fix.family.ls table membership check fires here (its
                # "family not recognised" stop is what rejects e.g. a
                # fixed-p Tweedie member, exactly as in mgcv).
                _gfam_exp_ls(f, np.ones(1), np.ones(1), 1.0)
            names.append(f.name)
            scale = self._member_scale(f)
            if _gfam_is_ext(f):
                if scale < 0:
                    n_theta += f.n_theta + 1
                    theta_parts.append(
                        np.concatenate(
                            [np.asarray(f.get_theta(), dtype=float).reshape(-1), [0.0]]
                        )
                    )
                else:
                    n_theta += f.n_theta
                    theta_parts.append(
                        np.asarray(f.get_theta(), dtype=float).reshape(-1)
                    )
            else:
                if scale < 0:
                    n_theta += 1
                    theta_parts.append(np.zeros(1))
            if getattr(f, "residual_types", None) is not None:
                need_rsd = True
        self._fl = fl
        self.name = "gfam{" + ",".join(names) + "}"
        self.n_theta = int(n_theta)
        # bam bgam.fit θ-update gate (bam.r:1204-1206): gfam's composite
        # θ (member θs + exponential-member log scales) is free whenever
        # any slot exists.
        self.estimate_theta_callback = self.n_theta > 0
        self._theta = np.concatenate(theta_parts) if theta_parts else np.zeros(0)
        if self._theta.shape[0] != self.n_theta:
            # A fixed-θ extended member (nb(theta=2), clog(theta=σ), …)
            # contributes getTheta() entries to the initial .Theta but 0
            # to n.theta (gfam.r:36-49), leaving mgcv's .Theta walk
            # misaligned with every dev.resids/Dd/ls consumer. Refuse
            # rather than replicate an inconsistent state.
            raise NotImplementedError(
                "gfam with a fixed-theta extended member: mgcv's initial "
                ".Theta length differs from n.theta (gfam.r:36-50) and "
                "the downstream walks misread it; not supported"
            )
        self._fi: np.ndarray | None = None
        self._fifull: np.ndarray | None = None
        self.link = _GfamLink(self)
        # gfam.r:51,460: gfam has its own residuals only when a member has
        # them (ocat, betar, ziP); the model computes them per member
        self.need_rsd = need_rsd

    @staticmethod
    def _member_scale(f: Family) -> float:
        """The mgcv ``fl[[i]]$scale`` after gfam's normalization
        (gfam.r:28-31): exponential members 1 for poisson/binomial else
        -1; extended members their own slot (tw: -1, efam.r:3263) with
        NULL → 1."""
        if _gfam_is_ext(f):
            return -1.0 if isinstance(f, tw) else 1.0
        return 1.0 if f.name in ("poisson", "binomial") else -1.0

    def set_fi(self, fi) -> None:
        """Stash the family-index column (the ``attr(fl,"fi")`` write in
        gfam's preinitialize, gfam.r:391). Called by the gam intake once
        the two-column response is split; must precede any fitting."""
        self._fi = np.asarray(fi, dtype=float)
        self._fifull = None

    def set_ind(self, ind) -> None:
        """gfam.r:78-86 ``setInd``: subset ``fi`` by ``ind`` (prediction
        blocks, bam chunks), restore with ``ind=None``."""
        if self._fifull is None:
            if ind is None:
                return
            self._fifull = self._fi
        self._fi = (
            self._fifull if ind is None else self._fifull[np.asarray(ind, dtype=int)]
        )

    def get_fl(self) -> list:
        """gfam.r:60 ``getfl``."""
        return self._fl

    def _fi_checked(self, n: int) -> np.ndarray:
        if self._fi is None:
            raise ValueError(
                "gfam requires a two-column response cbind(y, index); "
                "no family index has been set"
            )
        if self._fi.shape[0] != n:
            raise ValueError("no family index")
        return self._fi

    def _blocks(self, n: int):
        """Iterate ``(member, ii, nth, scale, i0)`` over the family list
        with mgcv's θ walk: ``i0`` is the 0-based position of the
        member's block in θ; the walk advances by ``nth + (scale<0)``."""
        fi = self._fi_checked(n)
        i0 = 0
        for i, f in enumerate(self._fl):
            ii = np.where(fi == i + 1)[0]
            nth = f.n_theta if _gfam_is_ext(f) else 0
            scale = self._member_scale(f)
            yield f, ii, nth, scale, i0
            i0 += nth + (1 if scale < 0 else 0)

    # ----- θ accessors (gfam.r:63-75) -------------------------------------

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return self._theta.copy()

    def set_theta(self, values) -> None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.shape[0] != self.n_theta:
            raise ValueError(f"gfam expects {self.n_theta} params; got {v.shape[0]}")
        self._theta = v.copy()
        # putTheta's component propagation (gfam.r:66-74). QUIRK kept:
        # the R loop is `for (i in ...) if (extended) { ... i0 <- i0+nth }`
        # so an exponential member's log-scale slot does NOT advance i0 —
        # a later extended member's stored θ is then set from the wrong
        # positions. Harmless for fitting (dev.resids/Dd/ls slice θ with
        # their own correct walks) but visible wherever a member reads
        # its OWN stored θ (tw postproc's "Tweedie(p=…)" label).
        i0 = 0
        for f in self._fl:
            if not _gfam_is_ext(f):
                continue
            scale = self._member_scale(f)
            nth = f.n_theta + (1 if scale < 0 else 0)
            if f.n_theta > 0:
                f.set_theta(v[i0 : i0 + f.n_theta])
            i0 += nth

    def dev_resids(self, y, mu, wt, theta=None) -> np.ndarray:
        """gfam.r:88-109: member deviances, each divided by its
        ``exp(θ_scale)`` when the member scale is free."""
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        theta = (
            self._theta if theta is None else np.asarray(theta, dtype=float).reshape(-1)
        )
        r = mu.copy()
        for f, ii, nth, scale, i0 in self._blocks(y.shape[0]):
            if _gfam_is_ext(f):
                th = theta[i0 : i0 + nth] if nth else None
                r[ii] = f.dev_resids(y[ii], mu[ii], wt[ii], th)
            else:
                r[ii] = f.dev_resids(y[ii], mu[ii], wt[ii])
            if scale < 0:
                r[ii] = r[ii] / r_exp(theta[i0 + nth])
        return r

    def Dd(self, y, mu, theta, wt, level: int = 0) -> dict:
        """gfam.r:111-232: scaled-deviance derivatives; component scale
        parameters are θ entries (log scale), the overall scale is 1."""
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        theta = np.asarray(theta, dtype=float).reshape(-1)
        n_theta = theta.shape[0]
        n = mu.shape[0]
        r: dict = {"Dmu": y.copy(), "Dmu2": y.copy(), "EDmu2": y.copy()}
        if level > 0:
            r["EDmu2th"] = np.zeros((n, n_theta))
            r["Dmu2th"] = np.zeros((n, n_theta))
            r["Dth"] = np.zeros((n, n_theta))
            r["Dmuth"] = np.zeros((n, n_theta))
            r["Dmu3"] = y.copy()
        if level > 1:
            npair = n_theta * (n_theta + 1) // 2
            r["Dth2"] = np.zeros((n, npair))
            r["Dmuth2"] = np.zeros((n, npair))
            r["Dmu2th2"] = np.zeros((n, npair))
            r["Dmu3th"] = np.zeros((n, n_theta))
            r["Dmu4"] = y.copy()
        for f, ii, nth, fscale, i0 in self._blocks(n):
            ith = np.arange(i0, i0 + nth)
            th = theta[ith] if nth else None
            if fscale < 0:
                rho = theta[i0 + nth]
                isc = i0 + nth
                its = np.concatenate([ith, [isc]]) if nth else np.array([isc])
            else:
                rho = 0.0
            scale = r_exp(rho)
            if _gfam_is_ext(f):
                ri = f.Dd(y[ii], mu[ii], th, wt[ii], level=level)
                r["Dmu"][ii] = ri["Dmu"] / scale
                r["Dmu2"][ii] = ri["Dmu2"] / scale
                r["EDmu2"][ii] = ri["EDmu2"] / scale
                if level > 0:
                    if nth:
                        r["Dth"][np.ix_(ii, ith)] = (
                            ri["Dth"].reshape(ii.size, nth) / scale
                        )
                        r["Dmuth"][np.ix_(ii, ith)] = (
                            ri["Dmuth"].reshape(ii.size, nth) / scale
                        )
                        r["Dmu2th"][np.ix_(ii, ith)] = (
                            ri["Dmu2th"].reshape(ii.size, nth) / scale
                        )
                        r["EDmu2th"][np.ix_(ii, ith)] = (
                            ri["EDmu2th"].reshape(ii.size, nth) / scale
                        )
                    r["Dmu3"][ii] = ri["Dmu3"] / scale
                    if fscale < 0:
                        D = f.dev_resids(y[ii], mu[ii], wt[ii], th)
                        r["Dth"][ii, isc] = -D / scale
                        r["Dmuth"][ii, isc] = -ri["Dmu"] / scale
                        r["Dmu2th"][ii, isc] = -ri["Dmu2"] / scale
                        r["EDmu2th"][ii, isc] = -ri["EDmu2"] / scale
                if level > 1:
                    r["Dmu4"][ii] = ri["Dmu4"] / scale
                    if nth > 0:
                        ijth = _gfam_filth(n_theta, i0 + 1, nth)
                        r["Dmu3th"][np.ix_(ii, ith)] = (
                            ri["Dmu3th"].reshape(ii.size, nth) / scale
                        )
                        npr = nth * (nth + 1) // 2
                        r["Dth2"][np.ix_(ii, ijth)] = (
                            ri["Dth2"].reshape(ii.size, npr) / scale
                        )
                        r["Dmuth2"][np.ix_(ii, ijth)] = (
                            ri["Dmuth2"].reshape(ii.size, npr) / scale
                        )
                        r["Dmu2th2"][np.ix_(ii, ijth)] = (
                            ri["Dmu2th2"].reshape(ii.size, npr) / scale
                        )
                    if fscale < 0:
                        ijsc = _gfam_filsc(n_theta, i0 + 1, nth)
                        r["Dmu3th"][ii, isc] = -ri["Dmu3"] / scale
                        r["Dth2"][np.ix_(ii, ijsc)] = -r["Dth"][np.ix_(ii, its)]
                        r["Dmuth2"][np.ix_(ii, ijsc)] = -r["Dmuth"][np.ix_(ii, its)]
                        r["Dmu2th2"][np.ix_(ii, ijsc)] = -r["Dmu2th"][np.ix_(ii, its)]
            else:  # exponential families (gfam.r:198-228)
                vi = f.variance(mu[ii])
                dv = f.dvar(mu[ii])
                ri = y[ii] - mu[ii]
                r["Dmu"][ii] = -2.0 * ri / (vi * scale)
                r["Dmu2"][ii] = 2.0 * (1.0 + ri * dv / vi) / (vi * scale)
                r["EDmu2"][ii] = 2.0 / (vi * scale)
                if level > 0:
                    d2v = f.d2var(mu[ii])
                    r["Dmu3"][ii] = -r["Dmu2"][ii] * dv / vi + 2.0 * (
                        ri * (d2v / vi - _rpow_int(dv / vi, 2)) - dv / vi
                    ) / (vi * scale)
                    if fscale < 0:
                        D = f.dev_resids(y[ii], mu[ii], wt[ii])
                        r["Dth"][ii, isc] = -D / scale
                        r["Dmuth"][ii, isc] = -r["Dmu"][ii]
                        r["Dmu2th"][ii, isc] = -r["Dmu2"][ii]
                        r["EDmu2th"][ii, isc] = -r["EDmu2"][ii]
                if level > 1:
                    d3v = f.d3var(mu[ii])
                    r["Dmu4"][ii] = (
                        -r["Dmu2"][ii] * d2v / vi
                        - 2.0 * r["Dmu3"][ii] * dv / vi
                        + 2.0
                        * (
                            2.0 * (_rpow_int(dv / vi, 2) - d2v / vi)
                            + ri
                            * (
                                d3v / vi
                                - 3.0 * dv * d2v / _rpow_int(vi, 2)
                                + 2.0 * _rpow_int(dv / vi, 3)
                            )
                        )
                        / (vi * scale)
                    )
                    if fscale < 0:
                        ijsc = _gfam_filsc(n_theta, i0 + 1, nth)
                        r["Dmu3th"][ii, isc] = -r["Dmu3"][ii]
                        r["Dth2"][np.ix_(ii, ijsc)] = -r["Dth"][ii, isc].reshape(-1, 1)
                        r["Dmuth2"][np.ix_(ii, ijsc)] = -r["Dmuth"][ii, isc].reshape(
                            -1, 1
                        )
                        r["Dmu2th2"][np.ix_(ii, ijsc)] = -r["Dmu2th"][ii, isc].reshape(
                            -1, 1
                        )
        return r

    # ----- saturated log-likelihood (gfam.r:317-356) -----------------------

    def ls_extended(self, y, wt, theta=None, scale: float = 1.0) -> dict:
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        theta = (
            self._theta if theta is None else np.asarray(theta, dtype=float).reshape(-1)
        )
        n_theta = self.n_theta
        ls0 = 0.0
        lsth1 = np.zeros(n_theta)
        LSTH1 = np.zeros((y.shape[0], n_theta))
        lsth2 = np.zeros((n_theta, n_theta))
        for f, ii, nth, fscale, i0 in self._blocks(y.shape[0]):
            if _gfam_is_ext(f):
                th = theta[i0 : i0 + nth] if nth > 0 else 0.0
                sca = r_exp(theta[i0 + nth]) if fscale < 0 else 1.0
                li = f.ls_extended(y[ii], wt[ii], theta=th, scale=sca)
                ls0 += float(li["ls"])
                nth1 = nth + 1 if fscale < 0 else nth
                ith = np.arange(i0, i0 + nth1)
                if nth1 > 0:
                    lsth1[ith] = np.asarray(li["lsth1"], dtype=float).reshape(-1)
                    LSTH1[np.ix_(ii, ith)] = np.asarray(
                        li["LSTH1"], dtype=float
                    ).reshape(ii.size, nth1)
                    lsth2[np.ix_(ith, ith)] = np.asarray(
                        li["lsth2"], dtype=float
                    ).reshape(nth1, nth1)
            else:
                if fscale < 0:
                    sca = r_exp(theta[i0])
                else:
                    sca = 1.0
                li = _gfam_exp_ls(f, y[ii], wt[ii], sca)
                ls0 += float(li[0])
                if fscale < 0:
                    # derivs w.r.t. log scale from the raw d/dφ form
                    # (gfam.r:347-350)
                    lsth1[i0] = li[1] * sca
                    lsth2[i0, i0] = li[2] * (sca * sca) + li[1] * sca
                    w01 = (wt[ii] > 0).astype(float)
                    LSTH1[ii, i0] = (sca * w01) * li[1] / float(np.sum(wt[ii] > 0))
        return {"ls": ls0, "lsth1": lsth1, "LSTH1": LSTH1, "lsth2": lsth2}

    def ls(self, y, wt, scale):
        le = self.ls_extended(y, wt)
        return np.array([le["ls"], 0.0, 0.0])

    # ----- aic (gfam.r:358-378) --------------------------------------------

    def aic(self, y, mu, dev, wt, n, theta=None) -> float:
        """The ``dev`` argument is ignored and recomputed per member
        (mgcv's comment verbatim: "note dev has to be ignored and
        re-computed component wise here")."""
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        theta = (
            self._theta if theta is None else np.asarray(theta, dtype=float).reshape(-1)
        )
        n1 = np.ones(y.shape[0])
        aic = 0.0
        for f, ii, nth, fscale, i0 in self._blocks(y.shape[0]):
            if _gfam_is_ext(f):
                # gfam.r:367 `ith <- 1:nth-1+i0`: for nth==0 this is the
                # R vector c(i0, i0-1) with 1-based 0s dropped — a stale
                # 0-2 element slice passed as θ. Members with n_theta==0
                # here are parameter-free (cpois) and ignore it, but the
                # indexing is mgcv's, kept as is.
                if nth > 0:
                    th = theta[i0 : i0 + nth]
                else:
                    idx = [k for k in (i0 + 1, i0) if k >= 1]
                    th = theta[np.asarray(idx, dtype=int) - 1]
                dev_i = _rsum(f.dev_resids(y[ii], mu[ii], wt[ii], th))
                aic += float(f.aic(y[ii], mu[ii], dev_i, wt[ii], n1[ii], theta=th))
            else:
                dev_i = _rsum(f.dev_resids(y[ii], mu[ii], wt[ii]))
                aic += float(f.aic(y[ii], mu[ii], dev_i, wt[ii], n1[ii]))
        return aic

    def preinitialize(self, y) -> dict | None:
        """gfam.r:380-418: validate the family index, run member
        preinitializes (may modify y and θ), assemble the initial θ.
        The two-column split itself happens at the gam intake, which
        calls :meth:`set_fi` first."""
        y = np.asarray(y, dtype=float).copy()
        fi = self._fi_checked(y.shape[0])
        nf = len(self._fl)
        ui = np.unique(fi)
        ok = (
            np.isin(ui, np.arange(1, nf + 1)).all()
            and np.isin(np.arange(1, nf + 1), ui).all()
        )
        if not ok:
            raise ValueError("family index does not match family list")
        Theta = np.zeros(self.n_theta)
        theta_mod = False
        for f, ii, nth, fscale, i0 in self._blocks(y.shape[0]):
            if _gfam_is_ext(f) and (type(f).preinitialize is not Family.preinitialize):
                pri = f.preinitialize(y[ii]) or {}
                if pri.get("y") is not None:
                    y[ii] = np.asarray(pri["y"], dtype=float)
                if pri.get("Theta") is None:
                    Theta[i0 : i0 + nth] = np.asarray(
                        f.get_theta(), dtype=float
                    ).reshape(-1)[:nth]
                else:
                    theta_mod = True
                    Theta[i0 : i0 + nth] = np.asarray(
                        pri["Theta"], dtype=float
                    ).reshape(-1)
        ret: dict = {"y": y}
        if theta_mod:
            ret["Theta"] = Theta
        return ret

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """gfam.r:420-458: assemble null deviance (per-member intercept
        models), the relabelled family string, and — when any member
        postproc modifies its deviance (betar) — the total deviance."""
        y = np.asarray(y, dtype=float)
        pw = np.asarray(prior_weights, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        lp = np.asarray(linear_predictors, dtype=float)
        off = np.asarray(offset, dtype=float)
        dev_mod = False
        dev = 0.0
        nulldev = 0.0
        names = []
        for f, ii, nth, fscale, i0 in self._blocks(y.shape[0]):
            if _gfam_is_ext(f):
                pp = f.postproc(
                    y[ii],
                    prior_weights=pw[ii],
                    fitted=fitted[ii],
                    linear_predictors=lp[ii],
                    offset=off[ii],
                    intercept=intercept,
                )
                nulldev += float(pp["null_deviance"])
                names.append(pp.get("family_name", f.name))
                if pp.get("deviance") is None:
                    dev += _rsum(f.dev_resids(y[ii], fitted[ii], pw[ii]))
                else:
                    dev_mod = True
                    dev += float(pp["deviance"])
            else:
                names.append(f.name)
                dev += _rsum(f.dev_resids(y[ii], fitted[ii], pw[ii]))
                # gfam.r:450 calls the GROUPED linkinv on the subsetted
                # offset in the no-intercept case (an R quirk — the
                # grouped slot indexes with full-length fi); the member
                # linkinv is what that line can only have meant.
                wtdmu = (
                    float(_rsum(pw[ii] * y[ii]) / _rsum(pw[ii]))
                    if intercept
                    else f.link.linkinv(off[ii])
                )
                nulldev += _rsum(
                    f.dev_resids(
                        y[ii],
                        np.full(ii.size, wtdmu) if np.isscalar(wtdmu) else wtdmu,
                        pw[ii],
                    )
                )
        out = {"family_name": "gfam{" + ",".join(names) + "}", "null_deviance": nulldev}
        if dev_mod:
            out["deviance"] = dev
        return out

    # ----- prediction (gfam.r:484-544) --------------------------------------

    def predict(
        self, se=False, X=None, beta=None, off=None, Vb=None, eta=None, y=None, lpi=None
    ) -> dict:
        """Response-scale prediction. ``y`` carries the family index for
        new data — a 2-column array (column 2 the index, as at fitting)
        or a bare index vector; ``None`` falls back to the stored fi
        (training-data prediction), which must match the prediction
        length."""
        if eta is None:
            n = X.shape[0]
        else:
            eta = np.asarray(eta, dtype=float)
            n = eta.shape[0]
        if y is None:
            fi = self._fi
            if fi is None or fi.shape[0] != n:
                raise ValueError("no family index")
        else:
            y = np.asarray(y, dtype=float)
            if y.ndim == 2:
                if y.shape[1] != 2:
                    raise ValueError("if response is a matrix it must have 2 columns")
                fi = y[:, 1]
            else:
                fi = y
        nf = len(self._fl)
        if not np.isin(np.unique(fi), np.arange(1, nf + 1)).all():
            raise ValueError("family index does not match list of families")
        fit = np.zeros(n)
        se_fit = np.zeros(n) if se else None
        if eta is not None:
            for i, f in enumerate(self._fl):
                ii = np.where(fi == i + 1)[0]
                if ii.size:
                    fit[ii] = f.link.linkinv(eta[ii])
            return {"fit": fit}
        off = np.zeros(n) if off is None else np.asarray(off, dtype=float)
        y_col = (
            y[:, 0] if (y is not None and y.ndim == 2) else y
        )  # R's y[ii] linear-indexes column 1
        for i, f in enumerate(self._fl):
            ii = np.where(fi == i + 1)[0]
            if ii.size == 0:
                continue
            f_pred = getattr(f, "predict", None)
            if f_pred is None:
                fit[ii] = _lp_off(X[ii], beta, off[ii])
                if se:
                    se_fit[ii] = _lp_se(X[ii], Vb)
                    se_fit[ii] = se_fit[ii] * np.abs(f.link.mu_eta(fit[ii]))
                fit[ii] = f.link.linkinv(fit[ii])
            elif se:
                pr = f_pred(
                    se=True,
                    X=X[ii],
                    beta=beta,
                    off=off[ii],
                    Vb=Vb,
                    eta=None,
                    y=None if y_col is None else y_col[ii],
                    lpi=None,
                )
                pf = np.asarray(pr["fit"])
                if pf.ndim > 1:
                    raise ValueError(
                        "gfam mixed response scale prediction not possible here"
                    )
                se_fit[ii] = np.asarray(pr["se_fit"], dtype=float)
                fit[ii] = pf
            else:
                fit[ii] = _lp_off(X[ii], beta, off[ii])
                pr = f_pred(se=False, eta=fit[ii])
                pf = np.asarray(pr["fit"])
                if pf.ndim > 1:
                    raise ValueError(
                        "gfam mixed response scale prediction not possible here"
                    )
                fit[ii] = pf
        out = {"fit": fit}
        if se:
            out["se_fit"] = se_fit
        return out

    # ----- initialize / null model (gfam.r:548-587) --------------------------

    def initialize(self, y, wt) -> np.ndarray:
        """gfam.r:548-567: member mustarts on their subsets. Members see
        their STOCK initialize (fix.family's gam patches key on the
        family name and never match "gfam{…}", so they are not applied
        inside the group — mgcv.r:1916)."""
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        mustart = y.copy()
        fi = self._fi_checked(y.shape[0])
        for i, f in enumerate(self._fl):
            ii = np.where(fi == i + 1)[0]
            if ii.size:
                mustart[ii] = f.initialize(y[ii], wt[ii])
        return mustart

    def gam_initialize(self, y, wt, n=None) -> np.ndarray:
        return self.initialize(y, wt)

    def validmu(self, mu) -> bool:
        mu = np.asarray(mu, dtype=float)
        fi = self._fi_checked(mu.shape[0])
        for i, f in enumerate(self._fl):
            ii = np.where(fi == i + 1)[0]
            if ii.size and not f.validmu(mu[ii]):
                return False
        return True

    def get_null_coef(self, X, y, wt, offset) -> tuple[np.ndarray, float]:
        """gfam.r:569-587 ``get.null.coef``: a per-member-constant null
        model — mean(y) within each family, linked member-wise — instead
        of the single mean of the default. Returns ``(null_coef,
        null_scale)``; the coefficients are ``qr.coef(qr(X), etam)`` (R's
        LINPACK QR) with NA set to 0. As in mgcv, the offset plays no part
        in the projection (the caller adds it back when forming μ_null)."""
        del offset
        y = np.asarray(y, dtype=float)
        wt = np.asarray(wt, dtype=float)
        mum = np.empty(y.shape[0])
        etam = np.empty(y.shape[0])
        fi = self._fi_checked(y.shape[0])
        for i, f in enumerate(self._fl):
            ii = np.where(fi == i + 1)[0]
            if ii.size:
                mum[ii] = r_mean(y[ii]) + 0 * ii
                etam[ii] = f.link.link(mum[ii])
        null_coef = r_qr_coef(r_qr(np.asarray(X, dtype=float)), etam)
        null_coef[np.isnan(null_coef)] = 0.0
        null_scale = float(_rsum(self.dev_resids(y, mum, wt)) / X.shape[0])
        return null_coef, null_scale

    def __repr__(self):
        return f"gfam({[f.name for f in self._fl]})"


_GFAM_MEMBER_NAMES.update(
    {
        "gaussian": Gaussian,
        "poisson": Poisson,
        "binomial": Binomial,
        "Gamma": Gamma,
        "inverse.gaussian": InverseGaussian,
        "quasi": Quasi,
        "quasipoisson": QuasiPoisson,
        "quasibinomial": QuasiBinomial,
        "nb": nb,
        "tw": tw,
        "scat": Scat,
        "ocat": ocat,
        "ziP": ziP,
        "betar": betar,
        "cnorm": cnorm,
        "cpois": cpois,
        "clog": clog,
        "bcg": bcg,
    }
)


def trind_generator(
    K: int = 2, ifunc: bool = False, reverse: bool | None = None
) -> dict:
    """mgcv ``trind.generator`` (gamlss.r:20-112): index lookups for
    upper-triangular packed storage of symmetric derivative arrays up to
    order 4. ``i4[i,j,k,l]`` (0-based everywhere) gives the packed column
    holding the derivative w.r.t. parameters i,j,k,l in any order;
    ``i3``/``i2`` likewise.

    ``ifunc=True`` returns closed-form index *functions* instead of
    arrays (mgcv's storage saver for large K) — same 0-based in/out
    convention, mgcv's exact 1-based algebra inside. ``reverse``
    (default ``not ifunc``, mgcv's coupling) adds ``i2r``/``i3r``/
    ``i4r``: flat indices extracting the unique elements of a full
    symmetric K^d array in packing order. Values are exactly mgcv's
    minus one: mgcv's 1-based column-major ``l + (k-1)*K + …`` of the
    reversed tuple equals the 0-based C-order offset of ``[i,j,k,l]``
    (the digit sum commutes), so ``arr.ravel()[i4r]`` reads the same
    cells R does."""
    if reverse is None:
        reverse = not ifunc
    if ifunc:

        def i2(i: int, j: int) -> int:
            i, j = sorted((i + 1, j + 1))
            return round((i - 1) * (2 * K + 2 - i) / 2 + j - i + 1) - 1

        def i3(i: int, j: int, k: int) -> int:
            i, j, k = sorted((i + 1, j + 1, k + 1))
            return (
                round(
                    (i - 1) * (3 * K * (K + 1) + (i - 2) * (i - 3 * (K + 1))) / 6
                    + (j - i) * (2 * K + 3 - i - j) / 2
                    + k
                    - j
                    + 1
                )
                - 1
            )

        def i4(i: int, j: int, k: int, ll_: int) -> int:
            i, j, k, ll_ = sorted((i + 1, j + 1, k + 1, ll_ + 1))
            i1 = i - 1
            i1i2 = i1 * (i - 2) / 2
            return (
                round(
                    ll_
                    - k
                    + 1
                    + (k - j) * (2 * K + 3 - j - k) / 2
                    + (j - i)
                    * (
                        3 * (K + 1 - i) ** 2
                        + 3 * (K + 1 - i)
                        + (j - i - 1) * (j + 2 * i - 3 * K - 5)
                    )
                    / 6
                    + (
                        i1 * (K**3 + 3 * K**2 + 2 * K)
                        + i1i2 * ((K + 1) * (2 * i - 3) - (3 * K**2 + 6 * K + 2) - i1i2)
                    )
                    / 6
                )
                - 1
            )
    else:
        i4 = np.zeros((K, K, K, K), dtype=int)
        m = 0
        for i in range(K):
            for j in range(i, K):
                for k in range(j, K):
                    for ll_ in range(k, K):
                        for perm in itertools.permutations((i, j, k, ll_)):
                            i4[perm] = m
                        m += 1
        i3 = np.zeros((K, K, K), dtype=int)
        m = 0
        for j in range(K):
            for k in range(j, K):
                for ll_ in range(k, K):
                    for perm in itertools.permutations((j, k, ll_)):
                        i3[perm] = m
                    m += 1
        i2 = np.zeros((K, K), dtype=int)
        m = 0
        for k in range(K):
            for ll_ in range(k, K):
                i2[k, ll_] = i2[ll_, k] = m
                m += 1
    i2r = i3r = i4r = None
    if reverse:
        i4r = np.array(
            [
                ((i * K + j) * K + k) * K + ll_
                for i in range(K)
                for j in range(i, K)
                for k in range(j, K)
                for ll_ in range(k, K)
            ],
            dtype=int,
        )
        i3r = np.array(
            [
                (j * K + k) * K + ll_
                for j in range(K)
                for k in range(j, K)
                for ll_ in range(k, K)
            ],
            dtype=int,
        )
        i2r = np.array(
            [k * K + ll_ for k in range(K) for ll_ in range(k, K)], dtype=int
        )
    return {"i2": i2, "i3": i3, "i4": i4, "i2r": i2r, "i3r": i3r, "i4r": i4r}


def _deriv_orders(idx: tuple[int, ...]) -> np.ndarray:
    """mgcv's ``ordf`` (gamlss.r:254-278): differentiation order carried
    by each slot of a 2-4 index tuple (repeats accumulate on the first
    occurrence, later slots zero out)."""
    idx = tuple(idx)
    d = len(idx)
    ord_ = np.ones(d, dtype=int)
    if d >= 2 and idx[0] == idx[1]:
        ord_[0] += 1
        ord_[1] = 0
    if d >= 3:
        if idx[0] == idx[2]:
            ord_[0] += 1
            ord_[2] = 0
        if ord_[1] and idx[1] == idx[2]:
            ord_[1] += 1
            ord_[2] = 0
    if d == 4:
        if idx[0] == idx[3]:
            ord_[0] += 1
            ord_[3] = 0
        if ord_[1] and idx[1] == idx[3]:
            ord_[1] += 1
            ord_[3] = 0
        if ord_[2] and idx[2] == idx[3]:
            ord_[2] += 1
            ord_[3] = 0
    return ord_


def gamlss_etamu(
    l1,
    l2,
    l3=None,
    l4=None,
    ig1=None,
    g2=None,
    g3=None,
    g4=None,
    i2=None,
    i3=None,
    i4=None,
    deriv: int = 0,
) -> dict:
    """mgcv ``gamlss.etamu`` (gamlss.r:231-584), complete-array paths:
    transform packed log-likelihood derivatives w.r.t. the distribution
    parameters (μ₁..μ_K) into derivatives w.r.t. the linear predictors
    (η₁..η_K). ``ig1[:,k]`` = 1/g'(μ_k) (= dμ_k/dη_k), ``g2``-``g4`` the
    per-LP link derivatives d²g/dμ²… evaluated at μ_k. ``deriv``: 0 →
    l1,l2 only; >0 adds l3; >2 adds l4 (mgcv's convention — it is the
    ll-level deriv minus one)."""
    l1 = np.asarray(l1, dtype=float)
    l2 = np.asarray(l2, dtype=float)
    K = l1.shape[1]
    d1 = l1 * ig1

    d2 = np.array(l2, dtype=float, copy=True)
    k = 0
    for i in range(K):
        for j in range(i, K):
            ord_ = _deriv_orders((i, j))
            if ord_.max() == 2:
                d2[:, k] = (l2[:, k] - l1[:, i] * g2[:, i] * ig1[:, i]) * ig1[:, i] ** 2
            else:
                d2[:, k] = l2[:, k] * ig1[:, i] * ig1[:, j]
            k += 1

    d3 = l3
    if deriv > 0:
        l3 = np.asarray(l3, dtype=float)
        d3 = np.array(l3, dtype=float, copy=True)
        k = 0
        for i in range(K):
            for j in range(i, K):
                for ll_ in range(j, K):
                    ord_ = _deriv_orders((i, j, ll_))
                    ii = np.array((i, j, ll_))
                    mo = int(ord_.max())
                    if mo == 3:
                        mind = i2[i, i]
                        d3[:, k] = (
                            l3[:, k]
                            - 3.0 * l2[:, mind] * g2[:, i] * ig1[:, i]
                            + l1[:, i]
                            * (
                                3.0 * g2[:, i] ** 2 * ig1[:, i] ** 2
                                - g3[:, i] * ig1[:, i]
                            )
                        ) * _rpow(ig1[:, i], 3.0)
                    elif mo == 1:
                        d3[:, k] = l3[:, k] * ig1[:, i] * ig1[:, j] * ig1[:, ll_]
                    else:
                        k1 = int(ii[ord_ == 1][0])
                        k2 = int(ii[ord_ == 2][0])
                        mind = i2[k2, k1]
                        d3[:, k] = (
                            (l3[:, k] - l2[:, mind] * g2[:, k2] * ig1[:, k2])
                            * ig1[:, k1]
                            * ig1[:, k2] ** 2
                        )
                    k += 1

    d4 = l4
    if deriv > 2:
        l4 = np.asarray(l4, dtype=float)
        d4 = np.array(l4, dtype=float, copy=True)
        k = 0
        for i in range(K):
            for j in range(i, K):
                for ll_ in range(j, K):
                    for m_ in range(ll_, K):
                        ord_ = _deriv_orders((i, j, ll_, m_))
                        ii = np.array((i, j, ll_, m_))
                        mo = int(ord_.max())
                        if mo == 4:
                            mi2 = i2[i, i]
                            mi3 = i3[i, i, i]
                            d4[:, k] = (
                                l4[:, k]
                                - 6.0 * l3[:, mi3] * g2[:, i] * ig1[:, i]
                                + l2[:, mi2]
                                * (
                                    15.0 * g2[:, i] ** 2 * ig1[:, i] ** 2
                                    - 4.0 * g3[:, i] * ig1[:, i]
                                )
                                - l1[:, i]
                                * (
                                    15.0 * _rpow(g2[:, i], 3.0) * _rpow(ig1[:, i], 3.0)
                                    - 10.0 * g2[:, i] * g3[:, i] * ig1[:, i] ** 2
                                    + g4[:, i] * ig1[:, i]
                                )
                            ) * _rpow(ig1[:, i], 4.0)
                        elif mo == 1:
                            d4[:, k] = (
                                l4[:, k]
                                * ig1[:, i]
                                * ig1[:, j]
                                * ig1[:, ll_]
                                * ig1[:, m_]
                            )
                        elif mo == 3:
                            k1 = int(ii[ord_ == 1][0])
                            k3 = int(ii[ord_ == 3][0])
                            mi2 = i2[k3, k1]
                            mi3 = i3[k3, k3, k1]
                            d4[:, k] = (
                                (
                                    l4[:, k]
                                    - 3.0 * l3[:, mi3] * g2[:, k3] * ig1[:, k3]
                                    + l2[:, mi2]
                                    * (
                                        3.0 * g2[:, k3] ** 2 * ig1[:, k3] ** 2
                                        - g3[:, k3] * ig1[:, k3]
                                    )
                                )
                                * ig1[:, k1]
                                * _rpow(ig1[:, k3], 3.0)
                            )
                        elif int(np.sum(ord_ == 2)) == 2:
                            two = ii[ord_ == 2]
                            k2a, k2b = int(two[0]), int(two[1])
                            mi2 = i2[k2a, k2b]
                            mi3 = i3[k2a, k2b, k2b]
                            mi3a = i3[k2a, k2a, k2b]
                            d4[:, k] = (
                                (
                                    l4[:, k]
                                    - l3[:, mi3] * g2[:, k2a] * ig1[:, k2a]
                                    - l3[:, mi3a] * g2[:, k2b] * ig1[:, k2b]
                                    + l2[:, mi2]
                                    * g2[:, k2a]
                                    * g2[:, k2b]
                                    * ig1[:, k2a]
                                    * ig1[:, k2b]
                                )
                                * ig1[:, k2a] ** 2
                                * ig1[:, k2b] ** 2
                            )
                        else:
                            k2 = int(ii[ord_ == 2][0])
                            ones = ii[ord_ == 1]
                            k1a, k1b = int(ones[0]), int(ones[1])
                            mi3 = i3[k2, k1a, k1b]
                            d4[:, k] = (
                                (l4[:, k] - l3[:, mi3] * g2[:, k2] * ig1[:, k2])
                                * ig1[:, k1a]
                                * ig1[:, k1b]
                                * ig1[:, k2] ** 2
                            )
                        k += 1

    return {"l1": d1, "l2": d2, "l3": d3, "l4": d4}


class DiscreteX:
    """The list-form design mgcv's general-family ``ll``/``gamlss.gH``
    consume on the discrete path — hea's analog of the bundle
    ``list(Xd=..., kd=..., ks=..., ts=..., dt=..., v=..., qc=...,
    drop=..., lpid=...)`` (bam.r:1996). ``design`` is the compressed
    :class:`hea.models.bam.DiscreteDesign` (≡ Xd/kd/ks/ts/dt/v/qc —
    hea's terms carry constraints and coefficient slices themselves);
    ``lpid[j]`` lists LP j's 0-based term indices in ascending
    coefficient order (≡ ``X$lpid``, bam.r:2550-2553). The per-LP
    coefficient index arrays (mgcv's ``attr(X, "lpi")``) stay the
    explicit ``lpi`` argument hea families already take."""

    __slots__ = ("design", "lpid")

    def __init__(self, design, lpid):
        self.design = design
        self.lpid = [list(ix) for ix in lpid]


def _discrete_kernels():
    """Deferred import of the compressed-design kernels (family.py loads
    before hea.models.bam; call-time import mirrors ``_pen_reg``)."""
    from .models.bam import Xbd, XWXd, XWyd

    return Xbd, XWXd, XWyd


class _DiscreteLPSolve:
    """The gamlss discrete-``initialize`` solve, repeated verbatim per
    family/LP in mgcv (gamlss.r:1035-1046 and its twins :1368-1378,
    :2323-2331, :2872-2882, :3201-3211): factor ``mchol(XWXd(…, lt) +
    crossprod(E_cols))`` once — pivoted Cholesky with mgcv's rank
    truncation — then pivot-backsolve right-hand sides against it.
    Kept as factor + :meth:`solve` because gumbls' mean pass 2 (:3233)
    and gevlss' ξ line-search (:2359) re-solve the SAME factor with
    fresh rhs vectors (``Xty*m`` scaled AFTER assembly there, so
    :meth:`xty` is exposed separately too)."""

    def __init__(self, design, lt, E_cols, ones_n):
        from .models.gam import _pivoted_chol

        _, _XWXd, self._XWyd = _discrete_kernels()
        self._design = design
        self._lt = lt
        self._ones_n = ones_n
        A = _XWXd(design, ones_n, lt=lt) + E_cols.T @ E_cols
        U, piv, rrank = _pivoted_chol(A)
        self._p = A.shape[0]
        self._U = U[:rrank, :rrank]
        self._piv = piv[:rrank]

    def xty(self, target):
        """``XWyd(Xd, 1, target, lt)`` — the rhs assembly (:1039)."""
        return self._XWyd(self._design, self._ones_n, target, lt=self._lt)

    def solve(self, Xty):
        """``startji[piv] <- backsolve(R, forwardsolve(t(R), Xty[piv]))``
        on the truncated factor (:1041-1045), each solve R's ``dtrsm``
        (``forwardsolve(t(R), .)`` on the transpose R forms); the caller
        applies (or, where mgcv omits it, skips) the non-finite→0 guard."""

        startji = np.zeros(self._p)
        z = r_backsolve(np.ascontiguousarray(self._U.T), Xty[self._piv], upper=False)
        startji[self._piv] = r_backsolve(self._U, z)
        return startji

    def solve_target(self, target):
        return self.solve(self.xty(target))


def gamlss_gH(
    X,
    jj,
    l1,
    l2,
    i2,
    l3=None,
    i3=None,
    l4=None,
    i4=None,
    d1b=None,
    d2b=None,
    deriv: int = 0,
    fh=None,
    D=None,
    sandwich: bool = False,
) -> dict:
    """mgcv ``gamlss.gH`` (gamlss.r:587-857): coefficient-space
    quantities from η-space derivative arrays — dense complete-array
    paths, plus the discrete branch (mgcv's ``is.list(X)``,
    gamlss.r:604-711) when ``X`` is a :class:`DiscreteX`: gradient
    blocks via ``XWyd(…, lt=lpid[i])`` (:625), Hessian LP-block pairs
    via ``XWXd(…, lt=lpid[i], rt=lpid[j])`` (:656), ``d1eta`` via
    ``Xbd(…, lt=lpid[i])`` (:683) and the ``deriv==1`` trace
    accumulation (:700-734); ``deriv>1`` stops exactly like mgcv
    (:777) — the n×p design is never materialised.

    ``jj[i]`` = LP i's column indices into X (0-based). ``deriv``:
      0 — ``lb`` (gradient) and ``lbb`` (Hessian) only;
      1 — + ``d1H`` as the vector tr(Hp⁻¹·∂H/∂ρ_l) (``fh`` must be the
          INVERSE penalized Hessian);
      2 — + ``d1H`` as the list of full ∂H/∂ρ_l matrices;
      3 — + ``trHid2H`` (``fh`` the pivoted Cholesky of the diagonally
          preconditioned Hp, ``D`` the preconditioner — gam.fit5's
          convention; or an eigendecomposition dict {values, vectors}).

    ``sandwich=True`` (gamlss.r:643-649) replaces ``l2`` so the assembled
    ``lbb`` becomes the per-observation gradient outer-product sum — the
    "filling" of the robust sandwich covariance — instead of the Hessian.
    """
    discrete = isinstance(X, DiscreteX)
    if discrete:
        _Xbd, _XWXd, _XWyd = _discrete_kernels()
        design = X.design
        lpid = X.lpid
        n = design.n
        p = design.p
    else:
        X = np.asarray(X, dtype=float)
        n, p = X.shape
    K = len(jj)
    l1 = np.asarray(l1, dtype=float)
    l2 = np.asarray(l2, dtype=float)
    lb = np.zeros(p)
    if discrete:
        ones_n = np.ones(n)
        for i in range(K):
            lb[jj[i]] += _XWyd(design, ones_n, l1[:, i], lt=lpid[i])
    else:
        for i in range(K):
            # colSums((wbs*l1[,i])*X[,jj[[i]]]), gamlss.r:628
            lb[jj[i]] = lb[jj[i]] + r_colsums(l1[:, i][:, None] * X[:, jj[i]])

    if sandwich:
        # mgcv gamlss.r:643-649: reset l2 so the "Hessian" becomes the
        # sandwich filling, l2[, i2[i,j]] = l1[,i]·l1[,j]. mgcv writes the
        # pair-counter column k, which equals i2[i,j] in trind's (i, j≥i)
        # packing — indexed here explicitly.
        if deriv > 0:
            import warnings

            warnings.warn("sandwich requested with higher derivatives", stacklevel=2)
        l2 = l2.copy()
        for i in range(K):
            for j in range(i, K):
                l2[:, i2[i, j]] = l1[:, i] * l1[:, j]

    # crossprod(X_i, (w·l2)·X_j) per LP block, R's crossprod (gamlss.r:653-660);
    # each LP's columns are taken once, column-major as the BLAS reads them,
    # and one test of X passes R's operand test for every subset of them
    if not discrete:
        Xj = [np.asfortranarray(X[:, jj[i]]) for i in range(K)]
        x_ok = r_matprod_safe(X)
    lbb = np.zeros((p, p))
    for i in range(K):
        for j in range(i, K):
            if discrete:
                # gamlss.r:656-659: the (i,j) LP block straight off the
                # compressed design; XWXd's lt/rt returns exactly the
                # |jj[i]| × |jj[j]| block in coefficient order.
                A = _XWXd(design, l2[:, i2[i, j]], lt=lpid[i], rt=lpid[j])
            else:
                A = r_crossprod(Xj[i], l2[:, i2[i, j]][:, None] * Xj[j], x_finite=x_ok)
            lbb[np.ix_(jj[i], jj[j])] += A
            if j > i:
                lbb[np.ix_(jj[j], jj[i])] += A.T

    d1H = None
    trHid2H = None
    if deriv > 0:
        l3 = np.asarray(l3, dtype=float)
        d1b = np.asarray(d1b, dtype=float)
        m = d1b.shape[1]
        # Stacked per-LP derivative of η w.r.t. each ρ (gamlss.r:680-686);
        # discrete: Xbd of the FULL d1b restricted to LP i's terms (:683).
        d1eta = np.zeros((n * K, m))
        for i in range(K):
            d1eta[i * n : (i + 1) * n, :] = (
                _Xbd(design, d1b, lt=lpid[i])
                if discrete
                else r_matprod(X[:, jj[i]], d1b[jj[i], :])
            )

    if deriv == 1:
        # tr(Hp⁻¹ ∂H/∂ρ_l) accumulation; fh is the inverse penalized
        # Hessian. Discrete: gamlss.r:700-734 — form the (i,j) block of
        # ∂H/∂ρ_l as XWXd(v) and trace against the matching fh block
        # (Wood's :701 note confirms jj, not lpi, indexes fh here).
        # Dense: gamlss.r:735-773.
        fh = np.asarray(fh, dtype=float)
        d1H = np.zeros(m)
        if discrete:
            for i in range(K):
                for j in range(i, K):
                    mult = 1.0 if i == j else 2.0
                    for ll_ in range(m):
                        v = np.zeros(n)
                        for q in range(K):
                            v += l3[:, i3[i, j, q]] * d1eta[q * n : (q + 1) * n, ll_]
                        XVX = _XWXd(design, v, lt=lpid[i], rt=lpid[j])
                        d1H[ll_] += mult * float(r_sum(XVX * fh[np.ix_(jj[i], jj[j])]))
        else:
            for i in range(K):
                for j in range(i, K):
                    Hpi = fh[np.ix_(jj[i], jj[j])]
                    a = r_rowsums_prod(r_matprod(X[:, jj[i]], Hpi), X[:, jj[j]])
                    mult = 1.0 if i == j else 2.0
                    for ll_ in range(m):
                        v = np.zeros(n)
                        for q in range(K):
                            v += l3[:, i3[i, j, q]] * d1eta[q * n : (q + 1) * n, ll_]
                        d1H[ll_] += mult * float(r_sum(a * v))

    if deriv > 1 and discrete:
        # mgcv gamlss.r:777 stops the discrete path at first-order Hessian
        # derivatives; the trace form above is all the discrete REML
        # machinery gets (sp selection runs EFS/BFGS, never full Newton).
        raise NotImplementedError("er... no discrete methods for higher derivatives")

    if deriv > 1:
        # Full ∂H/∂ρ_l matrices (gamlss.r:776-796).
        d1H = []
        for ll_ in range(m):
            Hl = np.zeros((p, p))
            for i in range(K):
                for j in range(i, K):
                    v = np.zeros(n)
                    for q in range(K):
                        v += l3[:, i3[i, j, q]] * d1eta[q * n : (q + 1) * n, ll_]
                    A = r_crossprod(Xj[i], v[:, None] * Xj[j], x_finite=x_ok)
                    Hl[np.ix_(jj[i], jj[j])] += A
                    if j > i:
                        Hl[np.ix_(jj[j], jj[i])] += A.T
            d1H.append(Hl)

    if deriv > 2:
        # tr(Hp⁻¹ ∂²H/∂ρ_k∂ρ_l) (gamlss.r:798-855).
        l4 = np.asarray(l4, dtype=float)
        d2b = np.asarray(d2b, dtype=float)
        Xe = np.zeros((K * n, p))
        for i in range(K):
            Xe[i * n : (i + 1) * n, jj[i]] = X[:, jj[i]]
        if isinstance(fh, dict):
            dvals = np.asarray(fh["values"], dtype=float).copy()
            dvals[dvals > 0] = 1.0 / dvals[dvals > 0]
            dvals[dvals <= 0] = 0.0
            V = np.asarray(fh["vectors"], dtype=float)
            Hinv = r_matprod(V, dvals[:, None] * np.ascontiguousarray(V.T))
            Xe_solved = (D[:, None] * r_matprod(Hinv, D[:, None] * Xe.T)).T
        else:
            R_f, piv = fh
            DXt = (D[:, None] * Xe.T)[piv, :]
            tmp = r_backsolve(np.ascontiguousarray(R_f.T), DXt, upper=False)
            sol = r_backsolve(R_f, tmp)
            ipiv = np.empty_like(piv)
            ipiv[piv] = np.arange(p)
            Xe_solved = (D[:, None] * sol[ipiv, :]).T
        d2eta = np.zeros((n * K, d2b.shape[1]))
        for i in range(K):
            d2eta[i * n : (i + 1) * n, :] = r_matprod(X[:, jj[i]], d2b[jj[i], :])
        n2 = d2b.shape[1]
        trHid2H = np.zeros(n2)
        VX = np.zeros((K * n, p))
        kk = 0
        for k_ in range(m):
            for ll_ in range(k_, m):
                VX[:] = 0.0
                for i in range(K):
                    for j in range(K):
                        v = np.zeros(n)
                        for q in range(K):
                            v += d2eta[q * n : (q + 1) * n, kk] * l3[:, i3[i, j, q]]
                            for s in range(K):
                                v += (
                                    d1eta[q * n : (q + 1) * n, k_]
                                    * d1eta[s * n : (s + 1) * n, ll_]
                                    * l4[:, i4[i, j, q, s]]
                                )
                        VX[j * n : (j + 1) * n, jj[i]] = v[:, None] * X[:, jj[i]]
                trHid2H[kk] = r_sum(Xe_solved * VX)
                kk += 1

    return {"lb": lb, "lbb": lbb, "d1H": d1H, "trHid2H": trHid2H}


def _pen_reg(x: np.ndarray, e: np.ndarray, y: np.ndarray) -> np.ndarray:
    """mgcv ``pen.reg`` (gamlss.r:1415-1453): coefficients of the regression
    of ``y`` on ``x`` with the square-root penalty ``e`` used mainly as a
    regularizer. With ``qrx = qr(x, LAPACK=TRUE)`` and ``R = qr.R(qrx)``
    unpivoted, the penalty weight starts at ``k = 0.01 norm(R)/norm(e)`` and
    is multiplied by 10 while the edf of ``qrr = qr(rbind(R, e*k))``
    (``sum(qr.Q(qrr)[1:r,]^2)``) exceeds ``Rrank(R) - 0.1 re``, then divided
    by 5 while it is below ``0.85 Rrank(R)``; the result is
    ``qr.coef(qrr, c(qr.qty(qrx, y)[1:r], 0))``, non-finite entries zeroed.
    An all-zero ``e`` gives ``qr.coef(qr(x), y)``. Every QR, product and
    norm is R's (LAPACK ``dgeqp3``/``dormqr``, LINPACK ``dqrdc2``/``dqrsl``,
    ``norm``, in-order ``sum``)."""
    from .models.gam import _R_rank

    x = np.asarray(x, dtype=float)
    e = np.asarray(e, dtype=float)
    y = np.asarray(y, dtype=float)
    if r_sum(np.abs(e)) == 0.0:
        b = r_qr_coef(r_qr(x), y)
        b[~np.isfinite(b)] = 0.0
        return b
    qrx = r_qr_lapack(x)
    R = r_qr_R(qrx)
    r = R.shape[1]
    rr = _R_rank(R)
    unpiv = np.empty_like(R)
    unpiv[:, np.asarray(qrx["pivot"]) - 1] = R
    R = unpiv
    qty = r_qr_qy_lapack(qrx, y, transpose=True)[:, 0]
    Qy = (
        qty[:r]
        if r <= qty.size
        else np.concatenate([qty, np.full(r - qty.size, np.nan)])
    )

    def edf_of(k: float):
        qrr = r_qr(np.vstack([R, e * k]))
        nq, pq = qrr["qr"].shape
        ncols = min(nq, pq)
        D = np.zeros((nq, ncols))
        D[np.arange(ncols), np.arange(ncols)] = 1.0
        Q = r_qr_qy(qrr, D)
        return r_sum(Q[:r, :] ** 2), qrr

    k = 0.01 * r_norm(R, "O") / r_norm(e, "O")
    edf, qrr = edf_of(k)
    re = (
        min(int(np.sum(np.abs(e).sum(axis=0) != 0)), e.shape[0])
        - _R_rank(r_qr_R(qrr))
        + rr
    )
    while edf > rr - 0.1 * re:  # increase penalization
        k = k * 10
        edf, qrr = edf_of(k)
    while edf < 0.85 * rr:  # reduce penalization
        k = k / 5
        edf, qrr = edf_of(k)
    b = r_qr_coef(qrr, np.concatenate([Qy, np.zeros(e.shape[0])]))
    b[~np.isfinite(b)] = 0.0
    return b


def _init_reg(x1, e1, target, use_unscaled: bool) -> np.ndarray:
    """The regression step of mgcv's general-family ``initialize``
    expressions: with ``use.unscaled`` (the penalty root gam.fit5 passes)
    ``qr.coef(qr(rbind(x1, e1)), c(target, rep(0, nrow(e1))))`` with
    non-finite coefficients zeroed, else ``pen.reg(x1, e1, target)``
    (initial.spg's balanced root)."""
    x1 = np.asarray(x1, dtype=float)
    e1 = np.asarray(e1, dtype=float)
    target = np.asarray(target, dtype=float)
    if use_unscaled:
        b = r_qr_coef(
            r_qr(np.vstack([x1, e1])), np.concatenate([target, np.zeros(e1.shape[0])])
        )
        b[~np.isfinite(b)] = 0.0
        return b
    return _pen_reg(x1, e1, target)


def _lp_eta(x1, b) -> np.ndarray:
    """``x[, jj, drop = FALSE] %*% b`` as R's ``matprod`` computes it, as a
    vector."""
    x1 = np.asarray(x1, dtype=float)
    return r_matprod(x1, np.asarray(b, dtype=float).reshape(-1, 1))[:, 0]


class LogbLink(Link):
    """mgcv's ``logb`` link for gaulss's precision LP (gamlss.r:887-900):
    η = log(1/μ − b) so μ = 1/(exp(η) + b) stays below 1/b (τ = 1/σ
    bounded away from ∞ ⇒ σ > b)."""

    name = "logb"

    def __init__(self, b: float = 0.01):
        self.b = float(b)

    def link(self, mu):
        return np.log(1.0 / np.asarray(mu, dtype=float) - self.b)

    def linkinv(self, eta):
        return 1.0 / (r_exp(np.asarray(eta, dtype=float)) + self.b)

    def mu_eta(self, eta):
        ee = r_exp(np.asarray(eta, dtype=float))
        return -ee / (ee + self.b) ** 2

    def _mub(self, mu):
        return np.maximum(
            1.0 - np.asarray(mu, dtype=float) * self.b, np.finfo(float).eps
        )

    def d2link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mub = self._mub(mu)
        return (2.0 * mub - 1.0) / (mub * mu) ** 2

    def d3link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mub = self._mub(mu)
        return ((1.0 - mub) * mub * 6.0 - 2.0) / _rpow(mub * mu, 3.0)

    def d4link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mub = self._mub(mu)
        return (((24.0 * mub - 36.0) * mub + 24.0) * mub - 6.0) / _rpow(mub * mu, 4.0)


def _r_xb(X: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``X %*% b`` for a coefficient vector ``b``: R's ``matprod``, one
    column-major ``dgemv``."""
    return r_matprod(
        np.asarray(X, dtype=float), np.asarray(b, dtype=float).reshape(-1, 1)
    )[:, 0]


class GeneralFamily(Family):
    """Base for mgcv "general families" (gam.fit5): several linear
    predictors, the likelihood supplied directly via :meth:`ll` instead
    of a deviance/PIRLS interface.

    **Authoring contract.** This is hea's public extension API for
    new general families (mgcv's ``general.family`` analog), frozen by
    ``test_general_family_authoring_contract`` (tests/test_gam.py).

    Attributes a subclass declares:

    - ``n_lp`` — number of linear predictors; ``gam`` takes a list of
      exactly ``n_lp`` formulas, one per LP.
    - ``links`` — list of ``n_lp`` :class:`Link` objects (set via
      ``__init__``); custom subclasses welcome. Each implements
      ``link``/``linkinv``/``mu_eta`` plus ``d2link``..``d4link`` up
      to the order ``available_derivs`` implies (the chain rule runs
      through :func:`gamlss_etamu`); clamp ``linkinv`` inside open
      supports and floor ``mu_eta`` like mgcv's links do.
    - ``available_derivs`` — 2: full outer Newton, :meth:`ll` must
      answer every ``deriv`` ≤ 4. 0: extended Fellner-Schall;
      :meth:`ll` is only ever called with ``deriv`` ≤ 1, on every
      path (free, fixed and absent sp). 1: reserved for the unported
      bfgs route — fitting refuses unless ``optimizer="efs"`` is
      passed (mgcv.r:1907).
    - ``discrete_ok`` — mgcv's ``discrete.ok``: declare ``True`` only
      when :meth:`ll` and :meth:`initialize_coef` dispatch on a
      :class:`DiscreteX` design (per-LP ``Xbd`` linear predictors and
      the ``mchol``-solve initializer, gamlss.r:936/1033 pattern);
      ``bam(list-of-formulas, discrete=True)`` refuses families
      without it.
    - conventional flags, as on :class:`gaulss`: ``scale_known =
      True``, ``n_theta = 0``; ``name`` is what summaries print.

    Engine call protocol (signatures are the contract):

    - ``ll(y, X, coef, wt, *, lpi, offset=None, deriv=0, d1b=None,
      d2b=None, fh=None, D=None)`` — ``lpi`` is a list of ``n_lp``
      0-based integer column-index arrays into the stacked ``X``;
      ``offset`` a per-LP list (entries ``None`` for offset-free
      formulas) or ``None``; ``wt`` the (n,) prior weights, forwarded
      by the engine — note mgcv's own general families (gaulss,
      twlss) leave the likelihood unweighted and consume prior
      weights only in residuals/postproc; follow your reference.
      Deriv levels: :meth:`ll`.
    - ``initialize_coef(y, X, lpi, E=None, offset=None,
      use_unscaled=False)`` — called with ``use_unscaled=True`` from
      gam.fit5 (E = the ldetS root, gam.fit4.r:974) and with the
      default ``False`` from the initial.spg seed (E = the balanced
      root, pen.reg semantics).
    - ``postproc(y, prior_weights, fitted, linear_predictors, offset,
      intercept)`` — mgcv's 6-argument form (unified 2026-06-11),
      keyword-called once on the converged fit; see :meth:`postproc`.
    - ``residuals(y, fitted, type="deviance")`` — REQUIRED for
      general families: the fit stores ``residuals(y, fitted)`` and
      ``residuals_of(type=)``/qq dispatch through it (mgcv.r:3429);
      ``fitted`` is the (n, n_lp) inverse-linked matrix. A hook MAY
      additionally declare an optional ``prior_weights`` keyword —
      the engine passes the fit's prior weights when it is declared
      (twlss's deviance residuals carry mgcv's
      ``object$prior.weights``).
    - ``rd(rng, mu, wt, scale)`` — optional; enables qq.gam's
      simulation path (``mu`` = the fitted matrix, like
      :class:`gaulss`).

    Almost always :meth:`ll` is implemented by filling the packed
    per-datum arrays l1..l4 of log-density derivatives w.r.t. the
    distribution parameters and delegating to :func:`gamlss_etamu` +
    :func:`gamlss_gH` exactly like :class:`gaulss` does
    (:func:`trind_generator` supplies the packed index tables).
    """

    is_general = True
    n_lp: int = 2
    available_derivs: int = 2
    canonical_link_name = "none"

    @property
    def r_link(self) -> list[str]:
        """The family list's ``link``, the words ``print.gam`` writes after
        "Link function:": the links' names."""
        return [lk.name for lk in self.links]

    # mgcv ``family$discrete.ok`` (gamlss.r:1102/1409/2444/2978/3327 —
    # set on gaulss/multinom/gevlss/gammals/gumbls and consumed nowhere
    # in mgcv itself; hea's discrete general-family bam is the first
    # consumer). True declares that :meth:`ll` and
    # :meth:`initialize_coef` accept a :class:`DiscreteX` design, i.e.
    # the family carries the per-LP ``Xbd``/``mchol`` discrete branches
    # (gamlss.r:936/1033 pattern). ``bam(list-of-formulas,
    # discrete=True)`` refuses families without it.
    discrete_ok: bool = False
    # mgcv ``family$sandwich`` availability: True on the families whose
    # constructors define the slot (gaulss/gammals/gumbls/shash/gevlss/
    # twlss/multinom/ziplss); False ⇒ vcov(sandwich=True) raises exactly
    # like mgcv's ``is.null(family$sandwich)`` stop (mgcv.r:4381 — e.g.
    # cox.ph, mvn). Subclasses setting True must accept ``sandwich=`` in
    # their ``ll`` and thread it to :func:`gamlss_gH`.
    has_sandwich: bool = False

    def __init__(self, links: list[Link]):
        self.links = links
        self.link = links[0]

    def ll(
        self,
        y,
        X,
        coef,
        wt,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
    ) -> dict:
        """Log-likelihood + coefficient-space derivatives at ``coef``.

        ``deriv``: 0 value only; 1 + lb/lbb; 2 + d1H trace vector (fh =
        Hp⁻¹); 3 + d1H matrix list; 4 + trHid2H (fh/D = gam.fit5's
        preconditioned Cholesky pieces). Returns a dict with keys
        ``l`` (+ ``lb``, ``lbb``, ``d1H``, ``trHid2H`` as available).
        """
        raise NotImplementedError

    def sandwich(self, y, X, coef, wt, *, lpi, offset=None):
        """mgcv ``family$sandwich`` (e.g. gaulss, gamlss.r:1011-1014): the
        filling of the robust sandwich covariance — ``ll(deriv=1,
        sandwich=TRUE)$lbb``, the per-observation gradient outer-product
        sum in coefficient space. mgcv defines the slot with an identical
        body on each of the 8 ``has_sandwich`` families; its slot passes
        ``offset=NULL`` to ll regardless of the offset argument (quirk
        mirrored)."""
        if not self.has_sandwich:
            # mgcv gam.sandwich: is.null(family$sandwich) → stop (mgcv.r:4381).
            raise NotImplementedError("no sandwich estimate available for this model")
        return self.ll(y, X, coef, wt, lpi=lpi, offset=None, deriv=1, sandwich=True)[
            "lbb"
        ]

    @staticmethod
    def _apply_prior_weights(wt, l1, l2, l3=None, l4=None):
        """Scale the packed per-datum derivative blocks by ``wt`` for a
        *weighted* log-likelihood (``Σ wt_i·l0_i``).
        """
        w = wt[:, None]
        l1 = l1 * w
        l2 = l2 * w
        if l3 is not None:
            l3 = l3 * w
        if l4 is not None:
            l4 = l4 * w
        return l1, l2, l3, l4

    def initialize_x_attributes(self, x_attr: dict, rp: list) -> dict:
        """What gam.fit5's ``eval(family$initialize)`` (gam.fit4.r:983) does
        to the attributes the family's ``preinitialize`` attached to the
        model matrix, once gam.fit5 has applied ldetS's reparameterization
        ``rp`` to it: nothing here."""
        return x_attr

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """Starting coefficients (mgcv ``family$initialize``).

        ``use_unscaled`` mirrors mgcv's ``attr(E, "use.unscaled")``:
        gam.fit5 passes its ldetS penalty root with the attribute set
        (E used as-is in a stacked least squares); initial.spg passes
        the balanced root WITHOUT it, and the initializer then adjusts
        the penalty weight itself (``pen.reg``)."""
        raise NotImplementedError

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """mgcv ``family$postproc`` analog: family-specific deviance /
        null-deviance overrides, evaluated on the converged fit.
        Returns a dict with optional ``deviance`` / ``null_deviance``
        keys; absent keys fall back to estimate.gam's generics
        (deviance = Σ deviance-residuals², mgcv.r:2429). ``fitted`` is
        the (n, n_lp) fitted matrix for general families."""
        return {}


class gaulss(GeneralFamily):
    """Gaussian location-scale general family — mgcv ``gaulss()``
    (gamlss.r:862-1106). LP1 models μ (links: identity/log/inverse/sqrt);
    LP2 models τ = 1/σ through the ``logb`` link (σ > b > 0).

        log f = −½(y−μ)²τ² − ½log(2π) + log τ
    """

    name = "gaulss"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 2
    available_derivs = 2
    discrete_ok = True  # gamlss.r:1102

    _OK_MU_LINKS = ("identity", "log", "inverse", "sqrt")

    def __init__(self, link: tuple[str, str] = ("identity", "logb"), b: float = 0.01):
        mu_link, tau_link = link
        if mu_link not in self._OK_MU_LINKS:
            raise ValueError(
                f'link "{mu_link}" not available for the mu parameter of '
                f"gaulss; available links are {self._OK_MU_LINKS}"
            )
        if tau_link != "logb":
            raise ValueError(
                'only the "logb" link is available for the precision '
                "parameter of gaulss"
            )
        links = [
            {
                "identity": IdentityLink,
                "log": LogLink,
                "inverse": InverseLink,
                "sqrt": SqrtLink,
            }[mu_link](),
            LogbLink(b=b),
        ]
        self.b = float(b)
        self.tri = trind_generator(2)
        super().__init__(links)

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            # gamlss.r:936-938: per-LP η off the compressed design —
            # Xbd of the FULL coef restricted to the LP's terms.
            _Xbd, _, _ = _discrete_kernels()
            eta = _Xbd(X.design, coef, lt=X.lpid[0])
            eta1 = _Xbd(X.design, coef, lt=X.lpid[1])
        else:
            X = np.asarray(X, dtype=float)
            eta = _r_xb(X[:, jj[0]], coef[jj[0]])
            eta1 = _r_xb(X[:, jj[1]], coef[jj[1]])
        if offset is not None:
            if offset[0] is not None:
                eta = eta + offset[0]
            if len(offset) > 1 and offset[1] is not None:
                eta1 = eta1 + offset[1]
        mu = self.links[0].linkinv(eta)
        tau = self.links[1].linkinv(eta1)

        n = y.shape[0]
        wt = np.ones(n) if wt is None else np.asarray(wt, dtype=float).ravel()
        ymu = y - mu
        ymu2 = ymu * ymu
        tau2 = tau * tau
        l0 = -0.5 * ymu2 * tau2 - 0.5 * np.log(2.0 * np.pi) + np.log(tau)
        ret: dict = {"l": r_sum(wt * l0), "l0": l0}
        if deriv == 0:
            return ret

        l1 = np.column_stack([tau2 * ymu, 1.0 / tau - tau * ymu2])
        l2 = np.column_stack([-tau2, 2.0 * l1[:, 0] / tau, -ymu2 - 1.0 / tau2])
        ig1 = np.column_stack([self.links[0].mu_eta(eta), self.links[1].mu_eta(eta1)])
        g2 = np.column_stack([self.links[0].d2link(mu), self.links[1].d2link(tau)])
        l3 = l4 = g3 = g4 = None
        if deriv > 1:
            zeros = np.zeros(n)
            l3 = np.column_stack([zeros, -2.0 * tau, 2.0 * ymu, 2.0 / _rpow(tau, 3.0)])
            g3 = np.column_stack([self.links[0].d3link(mu), self.links[1].d3link(tau)])
        if deriv > 3:
            zeros = np.zeros(n)
            l4 = np.column_stack(
                [zeros, zeros, np.full(n, -2.0), zeros, -6.0 / (tau2 * tau2)]
            )
            g4 = np.column_stack([self.links[0].d4link(mu), self.links[1].d4link(tau)])

        tri = self.tri
        l1, l2, l3, l4 = self._apply_prior_weights(wt, l1, l2, l3, l4)
        de = gamlss_etamu(
            l1, l2, l3, l4, ig1, g2, g3, g4, tri["i2"], tri["i3"], tri["i4"], deriv - 1
        )
        gh = gamlss_gH(
            X,
            jj,
            de["l1"],
            de["l2"],
            tri["i2"],
            l3=de["l3"],
            i3=tri["i3"],
            l4=de["l4"],
            i4=tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=deriv - 1,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """gaulss ``initialize`` (gamlss.r:1016-1086): regress g(y) on
        LP1's columns, then the log absolute residuals on LP2's, with
        the penalty root ``E`` as a regularizer.
        ``use_unscaled`` (mgcv's ``attr(E,"use.unscaled")``, set by
        gam.fit5 on its ldetS root): stacked least squares with E
        as-is; otherwise (initial.spg's balanced root) ``pen.reg``
        adjusts the penalty weight to an edf target. A :class:`DiscreteX`
        design takes the discrete branch (gamlss.r:1033-1062): per LP
        solve ``(X'X + E'E)β = X'target`` through the pivoted Cholesky
        (``mchol``, rank-truncated) — E enters as a plain crossprod
        regularizer regardless of ``use_unscaled`` there."""
        y = np.asarray(y, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            return self._initialize_coef_discrete(y, X, jj, E, offset)
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)
        if self.links[0].name == "identity":
            yt1 = y.copy()
        else:
            yt1 = self.links[0].link(np.abs(y) + float(np.max(y)) * 1e-7)
        if offset is not None and offset[0] is not None:
            yt1 = yt1 - offset[0]

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        b1 = _reg(jj[0], yt1)
        start[jj[0]] = b1
        lres1 = np.log(np.abs(y - self.links[0].linkinv(_lp_eta(X[:, jj[0]], b1))))
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            lres1 = lres1 - offset[1]
        start[jj[1]] = _reg(jj[1], lres1)
        return start

    def _initialize_coef_discrete(self, y, X: DiscreteX, jj, E, offset) -> np.ndarray:
        """gaulss ``initialize``'s discrete branch (gamlss.r:1033-1062):
        per LP the :class:`_DiscreteLPSolve` factor-and-backsolve with
        non-finite entries zeroed; LP1's residuals via
        ``Xbd(…, lt=lpid[0])`` (:1048)."""
        _Xbd, _, _ = _discrete_kernels()
        design = X.design
        lpid = X.lpid
        n = y.shape[0]
        p = design.p
        if E is None:
            E = np.zeros((0, p))
        E = np.asarray(E, dtype=float)
        ones_n = np.ones(n)

        def _solve_lp(i: int, target: np.ndarray) -> np.ndarray:
            lp = _DiscreteLPSolve(design, lpid[i], E[:, jj[i]], ones_n)
            startji = lp.solve_target(target)
            startji[~np.isfinite(startji)] = 0.0
            return startji

        start = np.zeros(p)
        if self.links[0].name == "identity":
            yt1 = y.copy()
        else:
            yt1 = self.links[0].link(np.abs(y) + float(np.max(y)) * 1e-7)
        if offset is not None and offset[0] is not None:
            yt1 = yt1 - offset[0]
        start[jj[0]] = _solve_lp(0, yt1)
        eta1 = _Xbd(design, start, lt=lpid[0])
        lres1 = np.log(np.abs(y - self.links[0].linkinv(eta1)))
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            lres1 = lres1 - offset[1]
        start[jj[1]] = _solve_lp(1, lres1)
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """gaulss postproc (gamlss.r:910-918): null deviance only —
        ``Σ((y − ȳ)·τ̂)²`` (the fitted-precision-weighted null SS);
        the deviance itself falls back to estimate.gam's generic
        Σ deviance-residuals² (mgcv.r:2429)."""
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        return {"null_deviance": float(r_sum(((y - r_mean(y)) * fitted[:, 1]) ** 2))}

    def rd(self, rng, mu, wt, scale):
        """gaulss rd (gamlss.r:1089): ``rnorm(n, mu[,1],
        sqrt(scale/wt)/mu[,2])`` — μ is the (n, 2) fitted matrix
        (mean, τ = 1/σ); scale ≡ 1 for gaulss fits. Drives qq.gam's
        simulation path (mgcv does NOT qqnorm-fallback for gaulss)."""
        mu = np.asarray(mu, dtype=float)
        wt = np.asarray(wt, dtype=float)
        sd = np.sqrt(float(scale) / wt) / mu[:, 1]
        return rng.normal(mu[:, 0], sd)

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """gaulss residuals (gamlss.r:903-908): response = y − μ̂;
        deviance/pearson = (y − μ̂)·τ̂ = (y − μ̂)/σ̂. ``fitted`` is the
        (n, 2) matrix of (μ̂, τ̂)."""
        type = match_arg(type, ("deviance", "pearson", "response"))
        fitted = np.asarray(fitted, dtype=float)
        rsd = np.asarray(y, dtype=float) - fitted[:, 0]
        if type == "response":
            return rsd
        return rsd * fitted[:, 1]

    def __repr__(self):
        return f"gaulss(link=({self.links[0].name!r}, 'logb'), b={self.b:g})"


class twlss(GeneralFamily):
    """Tweedie location-scale-shape general family — mgcv ``twlss()``
    (gamlss.r:2493-2662). Three linear predictors: LP1 the mean μ
    (links: log/identity/sqrt), LP2 the transformed index θ with
    p = (a + b·e^θ)/(1 + e^θ) ∈ (a, b) (identity link), LP3
    ρ = log scale (identity link).

    ``available_derivs = 0``: mgcv supplies no third/fourth
    log-likelihood derivatives, so fitting always runs the extended
    Fellner-Schall loop (mgcv.r:1907-1908's automatic optimizer
    switch). Like mgcv, the likelihood itself ignores prior weights
    (gamlss.r:2556 — ``wt`` unread, same as gaulss); they enter the
    deviance residuals and null deviance only.
    """

    name = "twlss"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 3
    available_derivs = 0

    _OK_MU_LINKS = ("log", "identity", "sqrt")

    def __init__(
        self,
        link: tuple[str, str, str] = ("log", "identity", "identity"),
        a: float = 1.01,
        b: float = 1.99,
    ):
        mu_link, th_link, rho_link = link
        if mu_link not in self._OK_MU_LINKS:
            raise ValueError(
                f'link "{mu_link}" not available for the mu parameter '
                f"of twlss; available links are {self._OK_MU_LINKS}"
            )
        if th_link != "identity" or rho_link != "identity":
            raise ValueError(
                'only the "identity" link is available for the theta '
                "and rho parameters of twlss"
            )
        if not (1.0 < a < b < 2.0):
            raise ValueError("1<a<b<2 (strict) required")
        self.a = float(a)
        self.b = float(b)
        links = [
            {"log": LogLink, "identity": IdentityLink, "sqrt": SqrtLink}[mu_link](),
            IdentityLink(),
            IdentityLink(),
        ]
        super().__init__(links)
        self.tri = trind_generator(3)

    def _p_of_theta(self, theta):
        """p(θ) with the ±θ-stable branches (gamlss.r:2528-2532)."""
        theta = np.asarray(theta, dtype=float)
        eth = r_exp(-np.abs(theta))
        return np.where(
            theta > 0,
            (self.b + self.a * eth) / (1.0 + eth),
            (self.b * eth + self.a) / (eth + 1.0),
        )

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        eta = _r_xb(X[:, jj[0]], coef[jj[0]])
        theta = _r_xb(X[:, jj[1]], coef[jj[1]])
        rho = _r_xb(X[:, jj[2]], coef[jj[2]])
        if offset is not None:
            if offset[0] is not None:
                eta = eta + offset[0]
            if len(offset) > 1 and offset[1] is not None:
                theta = theta + offset[1]
            if len(offset) > 2 and offset[2] is not None:
                rho = rho + offset[2]
        mu = self.links[0].linkinv(eta)

        # ldTweedie columns: l; ρ, ρρ; θ, θθ, θρ; μ, μμ, μθ, μρ —
        # reordered into the packed (μ, θ, ρ) layout (gamlss.r:2575-2580)
        ld = _ld_tweedie_work(y, mu, theta, rho, a=self.a, b=self.b)
        wt = np.ones(y.shape[0]) if wt is None else np.asarray(wt, dtype=float).ravel()
        l0 = ld[:, 0]
        ret: dict = {"l": r_sum(wt * l0), "l0": l0}
        if deriv == 0:
            return ret
        l1 = ld[:, [6, 3, 1]]
        l2 = ld[:, [7, 8, 9, 4, 5, 2]]
        ig1 = np.column_stack(
            [
                self.links[0].mu_eta(eta),
                self.links[1].mu_eta(theta),
                self.links[2].mu_eta(rho),
            ]
        )
        g2 = np.column_stack(
            [
                self.links[0].d2link(mu),
                self.links[1].d2link(theta),
                self.links[2].d2link(rho),
            ]
        )
        # no l3/l4 for this family: etamu/gH run at deriv 0 whenever
        # any derivative is requested (gamlss.r:2592-2599)
        tri = self.tri
        l1, l2, _, _ = self._apply_prior_weights(wt, l1, l2)
        de = gamlss_etamu(
            l1, l2, None, None, ig1, g2, None, None, tri["i2"], tri["i3"], tri["i4"], 0
        )
        gh = gamlss_gH(
            X,
            jj,
            de["l1"],
            de["l2"],
            tri["i2"],
            l3=de["l3"],
            i3=tri["i3"],
            l4=de["l4"],
            i4=tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=0,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """twlss ``initialize`` (gamlss.r:2609-2649): regress g(y) on
        LP1's columns, the log absolute scaled residuals
        ``log|((y−μ₁)/μ₁^1.5)|`` on LP3's (the log-scale predictor),
        and start the θ predictor at zero (p = (a+b)/2). E is a
        regularizer; mgcv's expression never references offsets here —
        ported as-is."""
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)
        if self.links[0].name == "identity":
            yt1 = y.copy()
        else:
            yt1 = self.links[0].link(np.abs(y) + float(np.max(y)) * 1e-7)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        b1 = _reg(jj[0], yt1)
        start[jj[0]] = b1
        mu1 = self.links[0].linkinv(_lp_eta(X[:, jj[0]], b1))
        lres1 = np.log(np.abs((y - mu1) / _rpow(mu1, 1.5)))
        start[jj[2]] = _reg(jj[2], lres1)
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """twlss ``postproc`` (gamlss.r:2545-2554): null deviance from
        the intercept-only Tweedie MLE — mgcv calls ``tw.null.fit(y)``
        with ITS defaults a=1.001/b=1.999 even when the family was
        built with other (a, b); ported bug-for-bug — scaled by the
        FITTED per-observation e^ρ."""
        y = np.asarray(y, dtype=float)
        pw = np.asarray(prior_weights, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        mu0, p0, _phi0 = _tw_null_fit(y)
        y1 = y + (y == 0.0)
        th0 = (_rpow(y1, 1.0 - p0) - _rpow(mu0, 1.0 - p0)) / (1.0 - p0)
        ka0 = (_rpow(y, 2.0 - p0) - _rpow(mu0, 2.0 - p0)) / (2.0 - p0)
        nd = r_sum(r_pmax(2.0 * (y * th0 - ka0) * pw / r_exp(fitted[:, 2]), 0.0))
        return {"null_deviance": float(nd)}

    def residuals(
        self, y, fitted, type: str = "deviance", prior_weights=None
    ) -> np.ndarray:
        """twlss residuals (gamlss.r:2522-2543): ``fitted`` is the
        (n, 3) matrix (μ, θ, ρ). Deviance residuals carry mgcv's
        ``object$prior.weights`` — the engine passes them through the
        optional ``prior_weights`` keyword."""
        type = match_arg(type, ("deviance", "pearson", "response"))
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        mu = fitted[:, 0]
        p = self._p_of_theta(fitted[:, 1])
        phi = r_exp(fitted[:, 2])
        if type == "pearson":
            return (y - mu) / np.sqrt(phi * _rpow_ew(mu, p))
        if type == "response":
            return y - mu
        pw = (
            np.ones_like(y)
            if prior_weights is None
            else np.asarray(prior_weights, dtype=float)
        )
        y1 = y + (y == 0.0)
        th = (_rpow_ew(y1, 1.0 - p) - _rpow_ew(mu, 1.0 - p)) / (1.0 - p)
        ka = (_rpow_ew(y, 2.0 - p) - _rpow_ew(mu, 2.0 - p)) / (2.0 - p)
        return np.sign(y - mu) * np.sqrt(r_pmax(2.0 * (y * th - ka) * pw / phi, 0.0))

    def __repr__(self):
        return (
            f"twlss(link=({self.links[0].name!r}, 'identity', "
            f"'identity'), a={self.a:g}, b={self.b:g})"
        )


class LogebLink(Link):
    """shash's ``logeb`` link for τ = log σ (gamlss.r:3356-3371):
    η = log(e^τ − b), τ = log(e^η + b) — keeps σ = e^τ > b > 0. mgcv
    writes ``b`` into each function's source with ``paste`` and parses it
    back, so the ``b`` they use is ``as.character(b)``'s 15 significant
    digits read as a double."""

    name = "logeb"

    def __init__(self, b: float = 1e-2):
        self.b = float(r_as_character_double(float(b)))

    def link(self, mu):
        return np.log(r_exp(np.asarray(mu, dtype=float)) - self.b)

    def linkinv(self, eta):
        return np.log(r_exp(np.asarray(eta, dtype=float)) + self.b)

    def mu_eta(self, eta):
        ee = r_exp(np.asarray(eta, dtype=float))
        return ee / (ee + self.b)

    def d2link(self, mu):
        em = r_exp(np.asarray(mu, dtype=float))
        fr = em / (em - self.b)
        return fr * (1.0 - fr)

    def d3link(self, mu):
        em = r_exp(np.asarray(mu, dtype=float))
        fr = em / (em - self.b)
        oo = fr * (1.0 - fr)
        return oo - 2.0 * oo * fr

    def d4link(self, mu):
        em = r_exp(np.asarray(mu, dtype=float))
        b = self.b
        return -b * em * (b * b + 4.0 * b * em + em * em) / _rpow_int(em - b, 4)


class shash(GeneralFamily):
    """Sinh-arcsinh location-scale-shape general family — mgcv
    ``shash()`` (gamlss.r:3334-4080). Four linear predictors: LP1 the
    location μ (identity), LP2 τ = log σ through the ``logeb`` link
    (σ > b > 0), LP3 the skewness ε (identity), LP4 the log-kurtosis
    φ (identity; δ = e^φ).

        z = (y − μ)/(σδ),  l = −τ − ½log 2π + log cosh(δ·asinh z − ε)
            − ½log(1 + z²) − ½sinh²(δ·asinh z − ε) − phiPen·φ²

    The phiPen·φ² ridge is part of the LIKELIHOOD itself (mgcv's
    light regularization of the kurtosis direction). Full analytic
    derivatives to order 4 (``available_derivs = 2`` — outer Newton);
    no postproc (mgcv's is commented out, so null deviance is NaN
    like mgcv's NULL); formula offsets are rejected exactly like
    mgcv's ll (gamlss.r:3470). The ``cdf`` hook is ported for surface
    parity (mgcv consumes it only in unported NCV machinery).
    """

    name = "shash"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 4
    available_derivs = 2

    def __init__(
        self,
        link: tuple = ("identity", "logeb", "identity", "identity"),
        b: float = 1e-2,
        phiPen: float = 1e-3,
    ):
        mu_link, tau_link, eps_link, phi_link = link
        if mu_link != "identity" or eps_link != "identity" or phi_link != "identity":
            raise ValueError(
                'only the "identity" link is available for the mu, eps '
                "and phi parameters of shash"
            )
        if tau_link != "logeb":
            raise ValueError(
                'only the "logeb" link is available for the scale parameter of shash'
            )
        self.b = float(b)
        self.phiPen = float(phiPen)
        super().__init__([IdentityLink(), LogebLink(b), IdentityLink(), IdentityLink()])
        self.tri = trind_generator(4)

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        # mgcv's shash ll rejects offsets outright (gamlss.r:3470)
        if offset is not None and any(
            o is not None and np.any(np.asarray(o) != 0.0) for o in offset
        ):
            raise NotImplementedError(
                "offset not still available for this family (mgcv shash, gamlss.r:3470)"
            )
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        etas = [_r_xb(X[:, jj[k]], coef[jj[k]]) for k in range(4)]
        mu = self.links[0].linkinv(etas[0])
        tau = self.links[1].linkinv(etas[1])
        eps = self.links[2].linkinv(etas[2])
        phi = self.links[3].linkinv(etas[3])

        l0, L1, L2, L3, L4 = _shash_derivs(y, mu, tau, eps, phi, self.phiPen, deriv)
        wt = np.ones(y.shape[0]) if wt is None else np.asarray(wt, dtype=float).ravel()
        ret: dict = {"l": r_sum(wt * l0), "l0": l0}
        if deriv == 0:
            return ret
        params = (mu, tau, eps, phi)
        ig1 = np.column_stack([lnk.mu_eta(eta) for lnk, eta in zip(self.links, etas)])
        g2 = np.column_stack([lnk.d2link(par) for lnk, par in zip(self.links, params)])
        g3 = g4 = None
        if deriv > 1:
            g3 = np.column_stack(
                [lnk.d3link(par) for lnk, par in zip(self.links, params)]
            )
        if deriv > 3:
            g4 = np.column_stack(
                [lnk.d4link(par) for lnk, par in zip(self.links, params)]
            )
        tri = self.tri
        L1, L2, L3, L4 = self._apply_prior_weights(wt, L1, L2, L3, L4)
        de = gamlss_etamu(
            L1, L2, L3, L4, ig1, g2, g3, g4, tri["i2"], tri["i3"], tri["i4"], deriv - 1
        )
        gh = gamlss_gH(
            X,
            jj,
            de["l1"],
            de["l2"],
            tri["i2"],
            l3=de["l3"],
            i3=tri["i3"],
            l4=de["l4"],
            i4=tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=deriv - 1,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """shash ``initialize`` (gamlss.r:3973-4024): regress y on
        LP1's columns and the log absolute residuals on LP2's (the
        log-scale predictor), both E-regularized; the skewness and
        log-kurtosis predictors target the constant linkfun(0) = 0
        through plain least squares (Gaussian start)."""
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        b1 = _reg(jj[0], y)
        start[jj[0]] = b1
        lres1 = np.log(np.abs(y - self.links[0].linkinv(_lp_eta(X[:, jj[0]], b1))))
        start[jj[1]] = _reg(jj[1], lres1)
        for k in (2, 3):
            target = np.full(X.shape[0], float(self.links[k].link(np.array(0.0))))
            bvec = r_qr_coef(r_qr(X[:, jj[k]]), target)
            bvec[~np.isfinite(bvec)] = 0.0
            start[jj[k]] = bvec
        return start

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """shash residuals (gamlss.r:3377-3411): ``fitted`` is the
        (n, 4) matrix (μ, τ, ε, φ). The raw residual subtracts the
        sinh-arcsinh mean (Bessel-K form); deviance residuals use the
        plain log-likelihood against a zero saturated reference
        (mgcv sets ls = 0 — no phiPen term here)."""
        type = match_arg(type, ("deviance", "response"))
        from scipy.special import kv

        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        mu, tau, eps, phi = (fitted[:, 0], fitted[:, 1], fitted[:, 2], fitted[:, 3])
        sig = r_exp(tau)
        delta = r_exp(phi)
        rsd = (
            y
            - mu
            - sig
            * delta
            * r_exp(0.25)
            * (
                kv((1.0 / delta + 1.0) / 2.0, 0.25)
                + kv((1.0 / delta - 1.0) / 2.0, 0.25)
            )
            / np.sqrt(8.0 * np.pi)
        )
        if type == "response":
            return rsd
        sgn = np.sign(rsd)
        z = (y - mu) / (sig * delta)
        dTasMe = delta * r_asinh(z) - eps
        ll = (
            -tau
            - 0.5 * np.log(2.0 * np.pi)
            + np.log(r_cosh(dTasMe))
            - 0.5 * r_log1p(z**2)
            - 0.5 * r_sinh(dTasMe) ** 2
        )
        return np.sqrt(np.maximum(0.0, 2.0 * (0.0 - ll))) * sgn

    def rd(self, rng, mu, wt, scale):
        """shash ``rd`` (gamlss.r:4026-4039): deviates via the quantile
        transform of uniforms — R's ``qnorm(runif(n))`` (one uniform per draw).
        Uses the bit-exact ``_qnorm5`` (AS-241), so given R-stream uniforms the
        deviates are 0-ulp to R."""
        from .R.rng import _qnorm5

        mu = np.asarray(mu, dtype=float)
        mu_e = mu[:, 0]
        sig_e = r_exp(mu[:, 1])
        eps_e = mu[:, 2]
        del_e = r_exp(mu[:, 3])
        n = mu_e.shape[0]
        u = np.array([_qnorm5(float(v)) for v in rng.uniform(size=n)])
        return mu_e + (del_e * sig_e) * r_sinh(
            (1.0 / del_e) * r_asinh(u) + eps_e / del_e
        )

    def qf(self, p, mu, wt, scale):
        """shash quantile function (gamlss.r:4041-4053)."""
        mu = np.asarray(mu, dtype=float)
        p = np.asarray(p, dtype=float)
        mu_e = mu[:, 0]
        sig_e = r_exp(mu[:, 1])
        eps_e = mu[:, 2]
        del_e = r_exp(mu[:, 3])
        return mu_e + (del_e * sig_e) * r_sinh(
            (1.0 / del_e) * r_asinh(_nmath.qnorm5_vec(p)) + eps_e / del_e
        )

    def cdf(self, q, mu, wt, scale, logp: bool = False):
        """shash cdf (gamlss.r:4055-4067). Ported for surface parity —
        mgcv consumes family$cdf only in (unported) NCV machinery."""
        mu = np.asarray(mu, dtype=float)
        q = np.asarray(q, dtype=float)
        mu_e = mu[:, 0]
        sig_e = r_exp(mu[:, 1])
        eps_e = mu[:, 2]
        del_e = r_exp(mu[:, 3])
        s = r_sinh((r_asinh((q - mu_e) / (del_e * sig_e)) - eps_e / del_e) * del_e)
        return _nmath.pnorm5_vec(s, log_p=True) if logp else _nmath.pnorm5_vec(s)

    def __repr__(self):
        return (
            f"shash(link=('identity', 'logeb', 'identity', "
            f"'identity'), b={self.b:g}, phiPen={self.phiPen:g})"
        )


class BoundedLogLink(Link):
    """mgcv's bounded "log" link for the log-scale LP of the location-
    scale families ``gammals``/``gumbls`` (gamlss.r:2689-2718).

    (Despite the softplus *form* of its inverse, this is mgcv's bounded
    **log** link — ``name="log"`` — distinct from :class:`BoundedLogLink`, the
    genuine softplus *mean* link for `Poisson()`.)

    Inverse ``g⁻¹(η) = b + log(1 + exp(η − b))`` keeps the (already
    log-scale) parameter strictly above ``b`` — the smooth softplus
    floor mgcv substitutes for a plain ``log`` link when the user asks
    for ``link="log"`` on the scale LP. The display ``name`` is ``"log"``
    (mgcv stores the user's ``paste(link)`` string, so summaries print
    ``log``), exactly as in mgcv. ``d2link``..``d4link`` are mgcv's
    verbatim η-derivative forms; ``mu_eta`` is the logistic
    ``σ(η − b)``."""

    name = "log"

    def __init__(self, b: float = -7.0):
        self.b = float(b)

    def link(self, mu):
        # inverse of the softplus: η = b + log(exp(μ−b) − 1), with the
        # μ−b→0 floor and the μ−b→∞ linear asymptote (gamlss.r:2692-2695).
        mu = np.asarray(mu, dtype=float)
        eps = np.finfo(float).eps
        mub = mu - self.b
        eta = mub.copy()
        ii = mub < eps
        eta[ii] = np.log(eps) + self.b
        jj = mub > -np.log(eps)
        eta[jj] = mub[jj] + self.b
        kk = ~jj & ~ii
        eta[kk] = np.log(r_exp(mub[kk]) - 1.0) + self.b
        return eta

    def linkinv(self, eta):
        eta = np.asarray(eta, dtype=float)
        mu = eta.copy()
        ii = eta - self.b < -np.log(np.finfo(float).eps)
        mu[ii] = self.b + r_log1p(r_exp(eta[ii] - self.b))
        return mu

    def mu_eta(self, eta):
        # dμ/dη = σ(η − b) as gamlss.r:2697-2701 computes it: e/(1+e) below
        # 0, 1/(1+e) from 0, with e = exp(-|η − b|)
        eta = np.asarray(eta, dtype=float) - self.b
        ii = eta < 0
        e = r_exp(-eta * np.sign(eta))
        return np.where(ii, e / (1.0 + e), 1.0 / (1.0 + e))

    def d2link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mub = mu - self.b
        mub = r_exp(-mub * np.sign(mub))
        return -mub / (mub - 1.0) ** 2

    def d3link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mub = mu - self.b
        sm = -np.sign(mub)
        mub = r_exp(mub * sm)
        return sm * (mub + mub * mub) / _rpow_int(mub - 1.0, 3)

    def d4link(self, mu):
        mu = np.asarray(mu, dtype=float)
        mub = mu - self.b
        sm = -np.sign(mub)
        mub = r_exp(mub * sm)
        return (
            sm * (mub + 4.0 * (mub * mub) + _rpow_int(mub, 3)) / _rpow_int(mub - 1.0, 4)
        )


class gammals(GeneralFamily):
    """Gamma location-scale general family — mgcv ``gammals()``
    (gamlss.r:2664-2980). Two linear predictors, parameterized in **log
    mean** and **log scale**: LP1 is ``log μ`` (identity link only,
    so η₁ ≡ log μ); LP2 is ``log σ`` through the bounded
    :class:`BoundedLogLink` (``link="log"``, σ > exp(b)) or identity.

        log f = (log y − μ − θ)/e^θ − log y − y·e^{−θ−μ} − log Γ(e^{−θ})

    where ``μ = η₁`` (log mean) and ``θ = η₂`` (log scale); the gamma
    has shape ``1/φ`` and scale ``mean·φ`` with ``φ = e^θ`` (so
    Var = mean²·φ). The fitted matrix is reported as ``(mean, log σ)``
    — :meth:`postproc` exponentiates the mean column, mirroring mgcv's
    in-place ``fitted.values[,1] <- exp(...)``.
    """

    name = "gammals"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 2
    available_derivs = 2
    discrete_ok = True  # gamlss.r:2978

    def __init__(self, link: tuple[str, str] = ("identity", "log"), b: float = -7.0):
        mu_link, scale_link = link
        if mu_link != "identity":
            raise ValueError(
                'only the "identity" link is available for the mean '
                "parameter of gammals"
            )
        if scale_link not in ("identity", "log"):
            raise ValueError(
                f'link "{scale_link}" not available for the scale '
                "parameter of gammals; available links are "
                "('identity', 'log')"
            )
        links = [
            IdentityLink(),
            BoundedLogLink(b=b) if scale_link == "log" else IdentityLink(),
        ]
        self.b = float(b)
        self._scale_link_name = scale_link
        self.tri = trind_generator(2)
        super().__init__(links)

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            # gamlss.r:2761-2764: per-LP η off the compressed design.
            _Xbd, _, _ = _discrete_kernels()
            eta = _Xbd(X.design, coef, lt=X.lpid[0])
            etat = _Xbd(X.design, coef, lt=X.lpid[1])
        else:
            X = np.asarray(X, dtype=float)
            eta = _r_xb(X[:, jj[0]], coef[jj[0]])
            etat = _r_xb(X[:, jj[1]], coef[jj[1]])
        if offset is not None:
            if offset[0] is not None:
                eta = eta + offset[0]
            if len(offset) > 1 and offset[1] is not None:
                etat = etat + offset[1]
        mu = self.links[0].linkinv(eta)  # log mean
        th = self.links[1].linkinv(etat)  # log sigma

        eth = r_exp(-th)
        logy = np.log(y)
        ethmu = r_exp(-th - mu)
        ethmuy = ethmu * y
        etlymt = eth * (logy - mu - th)

        wt = np.ones(y.shape[0]) if wt is None else np.asarray(wt, dtype=float).ravel()
        l0 = etlymt - logy - ethmuy - _r_lgamma(eth)
        ret: dict = {"l": r_sum(wt * l0), "l0": l0}
        if deriv == 0:
            return ret

        digeth = _r_digamma(eth)
        l1 = np.column_stack(
            [
                ethmuy - eth,  # lm
                -etlymt + ethmuy + eth * digeth - eth,  # lt
            ]
        )
        eth2 = eth * eth
        treth = _polygamma(1, eth)  # trigamma
        l2 = np.column_stack(
            [
                -ethmuy,  # lmm
                eth - ethmuy,  # lmt
                etlymt - ethmuy - treth * eth2 - eth * digeth + 2.0 * eth,  # ltt
            ]
        )
        ig1 = np.column_stack([self.links[0].mu_eta(eta), self.links[1].mu_eta(etat)])
        g2 = np.column_stack([self.links[0].d2link(mu), self.links[1].d2link(th)])
        l3 = l4 = g3 = g4 = None
        g3eth = None
        if deriv > 1:
            eth3 = eth2 * eth
            g3eth = _polygamma(2, eth)
            l3 = np.column_stack(
                [
                    ethmuy,  # lmmm
                    ethmuy,  # lmmt
                    ethmuy - eth,  # lmtt
                    (
                        -etlymt
                        + ethmuy
                        + g3eth * eth3
                        + 3.0 * treth * eth2
                        + eth * digeth
                        - 3.0 * eth
                    ),  # lttt
                ]
            )
            g3 = np.column_stack([self.links[0].d3link(mu), self.links[1].d3link(th)])
        if deriv > 3:
            eth4 = eth3 * eth
            l4 = np.column_stack(
                [
                    -ethmuy,  # lmmmm
                    -ethmuy,  # lmmmt
                    -ethmuy,  # lmmtt
                    eth - ethmuy,  # lmttt
                    (
                        etlymt
                        - ethmuy
                        - _polygamma(3, eth) * eth4
                        - 6.0 * g3eth * eth3
                        - 7.0 * treth * eth2
                        - eth * digeth
                        + 4.0 * eth
                    ),  # ltttt
                ]
            )
            g4 = np.column_stack([self.links[0].d4link(mu), self.links[1].d4link(th)])

        tri = self.tri
        l1, l2, l3, l4 = self._apply_prior_weights(wt, l1, l2, l3, l4)
        de = gamlss_etamu(
            l1, l2, l3, l4, ig1, g2, g3, g4, tri["i2"], tri["i3"], tri["i4"], deriv - 1
        )
        gh = gamlss_gH(
            X,
            jj,
            de["l1"],
            de["l2"],
            tri["i2"],
            l3=de["l3"],
            i3=tri["i3"],
            l4=de["l4"],
            i4=tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=deriv - 1,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """gammals ``initialize`` (gamlss.r:2855-2920): regress
        ``log(y + max(y)·eps^0.75)`` on LP1's columns, then the
        link-transformed log absolute residuals on LP2's, with ``E`` as
        regularizer (``use_unscaled`` ⇒ stacked LS, else ``pen.reg``).
        A :class:`DiscreteX` design takes the discrete branch
        (:2870-2897): the per-LP ``mchol`` solve, E as a plain
        crossprod regularizer regardless of ``use_unscaled``."""
        y = np.asarray(y, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            return self._initialize_coef_discrete(y, X, jj, E, offset)
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        yt1 = np.log(y + float(np.max(y)) * np.finfo(float).eps ** 0.75)
        if offset is not None and offset[0] is not None:
            yt1 = yt1 - offset[0]
        b1 = _reg(jj[0], yt1)
        start[jj[0]] = b1
        lres1 = self.links[1].link(
            np.log(np.abs(y - self.links[0].linkinv(_lp_eta(X[:, jj[0]], b1))))
        )
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            lres1 = lres1 - offset[1]
        start[jj[1]] = _reg(jj[1], lres1)
        return start

    def _initialize_coef_discrete(self, y, X: DiscreteX, jj, E, offset) -> np.ndarray:
        """gammals ``initialize``'s discrete branch (gamlss.r:2870-2897):
        the per-LP ``mchol`` solves; LP1's fitted mean via
        ``Xbd(…, lt=lpid[0])`` (:2885). mgcv guards LP1's solution
        against non-finite entries (:2883) but NOT LP2's (:2896-2897)
        — asymmetry mirrored."""
        _Xbd, _, _ = _discrete_kernels()
        design = X.design
        lpid = X.lpid
        p = design.p
        if E is None:
            E = np.zeros((0, p))
        E = np.asarray(E, dtype=float)
        ones_n = np.ones(y.shape[0])

        start = np.zeros(p)
        yt1 = np.log(y + float(np.max(y)) * np.finfo(float).eps ** 0.75)
        if offset is not None and offset[0] is not None:
            yt1 = yt1 - offset[0]
        startji = _DiscreteLPSolve(design, lpid[0], E[:, jj[0]], ones_n).solve_target(
            yt1
        )
        startji[~np.isfinite(startji)] = 0.0
        start[jj[0]] = startji
        eta1 = _Xbd(design, start, lt=lpid[0])
        lres1 = self.links[1].link(np.log(np.abs(y - self.links[0].linkinv(eta1))))
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            lres1 = lres1 - offset[1]
        start[jj[1]] = _DiscreteLPSolve(
            design, lpid[1], E[:, jj[1]], ones_n
        ).solve_target(lres1)
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """gammals postproc (gamlss.r:2737-2742): exponentiate the mean
        column of the fitted matrix (LP1 carries log μ) and compute the
        null deviance ``2·Σ((y−ȳ)/ȳ − log(y/ȳ))·e^{−θ̂}``."""
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        my = float(np.mean(y))
        nd = 2.0 * float(r_sum(((y - my) / my - np.log(y / my)) * r_exp(-fitted[:, 1])))
        new_fitted = fitted.copy()
        new_fitted[:, 0] = r_exp(fitted[:, 0])
        return {"null_deviance": nd, "fitted": new_fitted}

    def rd(self, rng, mu, wt, scale):
        """gammals rd (gamlss.r:2922-2926): ``rgamma(n, 1/φ, mean·φ)``
        with ``φ = e^{θ̂}``. ``mu`` is the (n, 2) fitted matrix
        (mean, log σ); the mean column is already exponentiated by
        :meth:`postproc`."""
        mu = np.asarray(mu, dtype=float)
        phi = r_exp(mu[:, 1])
        return rng.gamma(1.0 / phi, mu[:, 0] * phi)

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """gammals residuals (gamlss.r:2721-2735). ``fitted`` is the
        (n, 2) matrix (mean, log σ) — col 0 already exponentiated by
        :meth:`postproc`."""
        type = match_arg(type, ("deviance", "pearson", "response"))
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        mu = fitted[:, 0]
        rho = fitted[:, 1]
        if type == "response":
            return y - mu
        if type == "pearson":
            return (y - mu) / (r_exp(rho * 0.5) * mu)
        rsd = 2.0 * ((y - mu) / mu - np.log(y / mu)) * r_exp(-rho)
        return np.sqrt(np.maximum(0.0, rsd)) * np.sign(y - mu)

    def predict(
        self,
        *,
        se: bool = False,
        eta=None,
        y=None,
        X=None,
        beta=None,
        off=None,
        Vb=None,
        lpi=None,
    ) -> dict:
        """gammals ``family$predict`` (gamlss.r:2928-2969): response-scale
        fit ``(mean, σ) = (e^{η₁}, g₂⁻¹(η₂))`` with delta-method SEs.
        Either ``eta`` (the (n, 2) linear-predictor matrix) or
        ``{X, beta, off, Vb, lpi}`` is supplied; returns ``{"fit": (n, 2)
        [, "se_fit": (n, 2)]}``."""
        if eta is None:
            X = np.asarray(X, dtype=float)
            beta = np.asarray(beta, dtype=float)
            nobs = X.shape[0]
            eta = np.zeros((nobs, 2))
            ve = np.zeros((nobs, 2))
            for i in range(2):
                cols = np.asarray(lpi[i], dtype=int)
                Xi = X[:, cols]
                eta[:, i] = r_matvec(Xi, beta[cols])
                if off is not None and off[i] is not None:
                    eta[:, i] = eta[:, i] + off[i]
                if se:
                    ve[:, i] = _lp_var(Xi, Vb[np.ix_(cols, cols)], Xi)
        else:
            eta = np.asarray(eta, dtype=float)
            se = False
        gamma = np.column_stack([r_exp(eta[:, 0]), self.links[1].linkinv(eta[:, 1])])
        if se:
            vp = np.column_stack(
                [
                    np.abs(gamma[:, 0]) * np.sqrt(ve[:, 0]),
                    np.abs(self.links[1].mu_eta(eta[:, 1])) * np.sqrt(ve[:, 1]),
                ]
            )
            return {"fit": gamma, "se_fit": vp}
        return {"fit": gamma}

    def __repr__(self):
        return f"gammals(link=('identity', {self._scale_link_name!r}), b={self.b:g})"


_EULER = 0.5772156649015328606065121  # Euler-Mascheroni constant (gumbls)


class gumbls(GeneralFamily):
    """Gumbel location-scale general family — mgcv ``gumbls()``
    (gamlss.r:2985-3329). Two linear predictors: LP1 the Gumbel
    **location** μ (identity link only, η₁ ≡ μ); LP2 ``log β`` (the
    Gumbel scale) through the bounded :class:`BoundedLogLink`
    (``link="log"``) or identity.

        log f = −β − z − e^{−z},   z = (y − μ)·e^{−β}

    where ``β = η₂`` is log-scale. The fitted matrix is reported as
    ``(mean, log β)`` with ``mean = μ + e^{β}·γ`` (γ = Euler's constant)
    — :meth:`postproc` adds the correction in place, mirroring mgcv's
    ``fitted.values[,1] <- ... + exp(...)·.euler``. Null deviance is NA
    (mgcv leaves it undefined for gumbls).
    """

    name = "gumbls"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 2
    available_derivs = 2
    discrete_ok = True  # gamlss.r:3327

    def __init__(self, link: tuple[str, str] = ("identity", "log"), b: float = -7.0):
        mu_link, scale_link = link
        if mu_link != "identity":
            raise ValueError(
                'only the "identity" link is available for the location '
                "parameter of gumbls"
            )
        if scale_link not in ("identity", "log"):
            raise ValueError(
                f'link "{scale_link}" not available for the scale '
                "parameter of gumbls; available links are "
                "('identity', 'log')"
            )
        links = [
            IdentityLink(),
            BoundedLogLink(b=b) if scale_link == "log" else IdentityLink(),
        ]
        self.b = float(b)
        self._scale_link_name = scale_link
        self.tri = trind_generator(2)
        super().__init__(links)

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            # gamlss.r:3092-3096: per-LP η off the compressed design.
            _Xbd, _, _ = _discrete_kernels()
            eta = _Xbd(X.design, coef, lt=X.lpid[0])
            etab = _Xbd(X.design, coef, lt=X.lpid[1])
        else:
            X = np.asarray(X, dtype=float)
            eta = _r_xb(X[:, jj[0]], coef[jj[0]])
            etab = _r_xb(X[:, jj[1]], coef[jj[1]])
        if offset is not None:
            if offset[0] is not None:
                eta = eta + offset[0]
            if len(offset) > 1 and offset[1] is not None:
                etab = etab + offset[1]
        mu = self.links[0].linkinv(eta)  # Gumbel location
        beta = self.links[1].linkinv(etab)  # log scale

        eb = r_exp(-beta)
        z = (y - mu) * eb
        ez = r_exp(-z)
        wt = np.ones(y.shape[0]) if wt is None else np.asarray(wt, dtype=float).ravel()
        l0 = -beta - z - ez
        ret: dict = {"l": r_sum(wt * l0), "l0": l0}
        if deriv == 0:
            return ret

        lz = ez - 1.0
        zm = -eb
        zb = -z
        l1 = np.column_stack([lz * zm, lz * zb - 1.0])
        lzz = -ez
        zmb = eb
        zbb = z
        l2 = np.column_stack(
            [
                lzz * zm**2,
                lzz * zm * zb + lz * zmb,
                lzz * zb**2 + lz * zbb,
            ]
        )
        ig1 = np.column_stack([self.links[0].mu_eta(eta), self.links[1].mu_eta(etab)])
        g2 = np.column_stack([self.links[0].d2link(mu), self.links[1].d2link(beta)])
        l3 = l4 = g3 = g4 = None
        if deriv > 1:
            lzzz = ez
            zbbb = -z
            zmbb = -eb
            l3 = np.column_stack(
                [
                    lzzz * _rpow_int(zm, 3),
                    lzzz * zm**2 * zb + 2.0 * lzz * zm * zmb,
                    (
                        lzzz * zb**2 * zm
                        + 2.0 * lzz * zb * zmb
                        + lzz * zbb * zm
                        + lz * zmbb
                    ),
                    lzzz * _rpow_int(zb, 3) + 3.0 * lzz * zb * zbb + lz * zbbb,
                ]
            )
            g3 = np.column_stack([self.links[0].d3link(mu), self.links[1].d3link(beta)])
        if deriv > 3:
            lzzzz = -ez
            zbbbb = z
            zmbbb = eb
            l4 = np.column_stack(
                [
                    lzzzz * _rpow_int(zm, 4),
                    lzzzz * _rpow_int(zm, 3) * zb + 3.0 * lzzz * zm**2 * zmb,
                    (
                        lzzzz * zm**2 * zb**2
                        + 4.0 * lzzz * zm * zb * zmb
                        + lzzz * zm**2 * zbb
                        + 2.0 * lzz * zmb**2
                        + 2.0 * lzz * zm * zmbb
                    ),
                    (
                        lzzzz * _rpow_int(zb, 3) * zm
                        + 3.0 * lzzz * zb**2 * zmb
                        + 3.0 * lzzz * zm * zb * zbb
                        + 3.0 * lzz * zmb * zbb
                        + 3.0 * lzz * zb * zmbb
                        + lzz * zm * zbbb
                        + lz * zmbbb
                    ),
                    (
                        lzzzz * _rpow_int(zb, 4)
                        + 6.0 * lzzz * zb**2 * zbb
                        + 3.0 * lzz * zbb**2
                        + 4.0 * lzz * zb * zbbb
                        + lz * zbbbb
                    ),
                ]
            )
            g4 = np.column_stack([self.links[0].d4link(mu), self.links[1].d4link(beta)])

        tri = self.tri
        l1, l2, l3, l4 = self._apply_prior_weights(wt, l1, l2, l3, l4)
        de = gamlss_etamu(
            l1, l2, l3, l4, ig1, g2, g3, g4, tri["i2"], tri["i3"], tri["i4"], deriv - 1
        )
        gh = gamlss_gH(
            X,
            jj,
            de["l1"],
            de["l2"],
            tri["i2"],
            l3=de["l3"],
            i3=tri["i3"],
            l4=de["l4"],
            i4=tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=deriv - 1,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """gumbls ``initialize`` (gamlss.r:3184-3264): two passes —
        regress y on LP1, then ``g₂(½log((y−μ̂)²) − ¼)`` on LP2, then
        re-regress ``y − 0.57721·e^{η₂}`` on LP1. A :class:`DiscreteX`
        design takes the discrete branch (:3199-3235): the per-LP
        ``mchol`` solves, pass 2 re-solving LP1's factor."""
        y = np.asarray(y, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            return self._initialize_coef_discrete(y, X, jj, E, offset)
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        yt1 = y.copy()
        if offset is not None and offset[0] is not None:
            yt1 = yt1 - offset[0]
        start[jj[0]] = _reg(jj[0], yt1)
        lres1 = self.links[1].link(
            np.log((y - self.links[0].linkinv(_lp_eta(X[:, jj[0]], start[jj[0]]))) ** 2)
            / 2.0
            - 0.25
        )
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            lres1 = lres1 - offset[1]
        start[jj[1]] = _reg(jj[1], lres1)
        eta2 = _lp_eta(X[:, jj[1]], start[jj[1]])
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            eta2 = eta2 + offset[1]
        yt1 = yt1 - 0.57721 * r_exp(self.links[1].linkinv(eta2))
        start[jj[0]] = _reg(jj[0], yt1)
        return start

    def _initialize_coef_discrete(self, y, X: DiscreteX, jj, E, offset) -> np.ndarray:
        """gumbls ``initialize``'s discrete branch (gamlss.r:3199-3235):
        the per-LP ``mchol`` solves with the mean pass 2 (:3228-3235)
        re-solving LP1's factor on ``yt1 − 0.57721·e^{η₂}``. mgcv
        guards LP1's solutions against non-finite entries (:3212,
        :3234) but NOT LP2's (:3226-3227) — asymmetry mirrored. (mgcv
        recycles LP2's ``startji`` vector into pass 2, relying on R's
        assignment-extension; in the full-rank regime every LP1
        position is overwritten, which is the fresh-vector semantics
        used here.)"""
        _Xbd, _, _ = _discrete_kernels()
        design = X.design
        lpid = X.lpid
        p = design.p
        if E is None:
            E = np.zeros((0, p))
        E = np.asarray(E, dtype=float)
        ones_n = np.ones(y.shape[0])

        start = np.zeros(p)
        yt1 = y.copy()
        if offset is not None and offset[0] is not None:
            yt1 = yt1 - offset[0]
        lp1 = _DiscreteLPSolve(design, lpid[0], E[:, jj[0]], ones_n)
        startji = lp1.solve_target(yt1)
        startji[~np.isfinite(startji)] = 0.0
        start[jj[0]] = startji
        eta1 = _Xbd(design, start, lt=lpid[0])
        lres1 = self.links[1].link(
            np.log((y - self.links[0].linkinv(eta1)) ** 2) / 2.0 - 0.25
        )
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            lres1 = lres1 - offset[1]
        start[jj[1]] = _DiscreteLPSolve(
            design, lpid[1], E[:, jj[1]], ones_n
        ).solve_target(lres1)
        eta2 = _Xbd(design, start, lt=lpid[1])
        if offset is not None and len(offset) > 1 and offset[1] is not None:
            eta2 = eta2 + offset[1]
        yt1 = yt1 - 0.57721 * r_exp(self.links[1].linkinv(eta2))
        startji = lp1.solve_target(yt1)
        startji[~np.isfinite(startji)] = 0.0
        start[jj[0]] = startji
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """gumbls postproc (gamlss.r:3063-3073): convert the location
        column to the **mean** ``μ + e^{β}·γ`` in place; null deviance
        is left undefined (NA)."""
        fitted = np.asarray(fitted, dtype=float)
        new_fitted = fitted.copy()
        new_fitted[:, 0] = fitted[:, 0] + r_exp(fitted[:, 1]) * _EULER
        return {"fitted": new_fitted}

    def rd(self, rng, mu, wt, scale):
        """gumbls rd (gamlss.r:3268-3275): inverse-CDF Gumbel draws
        ``mean − β·(γ + log(−log U))`` with ``β = e^{fitted[:,1]}``;
        ``mu[:,0]`` is the mean (post-:meth:`postproc`)."""
        mu = np.asarray(mu, dtype=float)
        u = rng.uniform(size=mu.shape[0])
        beta = r_exp(mu[:, 1])
        return mu[:, 0] - beta * (_EULER + np.log(-np.log(u)))

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """gumbls residuals (gamlss.r:3043-3061). ``fitted`` is the
        (n, 2) matrix (mean, log β); the location is recovered as
        ``mean − e^{β}·γ``."""
        type = match_arg(type, ("deviance", "pearson", "response"))
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        mean = fitted[:, 0]
        beta = r_exp(fitted[:, 1])
        mu = mean - beta * _EULER
        if type == "response":
            return y - mean
        if type == "pearson":
            return (y - mean) / (np.pi * beta / np.sqrt(6.0))
        z = (y - mu) / beta
        rsd = 2.0 * (z + r_exp(-z) - 1.0)
        return np.sqrt(np.maximum(0.0, rsd)) * np.sign(y - mu)

    def predict(
        self,
        *,
        se: bool = False,
        eta=None,
        y=None,
        X=None,
        beta=None,
        off=None,
        Vb=None,
        lpi=None,
    ) -> dict:
        """gumbls ``family$predict`` (gamlss.r:3277-3318): returns the
        (Gumbel **location**, log β) — mgcv does NOT add the Euler mean
        correction here, so the response ``fit`` differs from the mean
        column of ``fitted_values`` (a deliberate mgcv asymmetry). SEs
        are delta-method; mgcv's gumbls uses ``ve[2]`` (a scalar-index
        typo) for the scale SE — hea uses the correct per-row
        ``ve[:,2]``."""
        if eta is None:
            X = np.asarray(X, dtype=float)
            beta = np.asarray(beta, dtype=float)
            nobs = X.shape[0]
            eta = np.zeros((nobs, 2))
            ve = np.zeros((nobs, 2))
            for i in range(2):
                cols = np.asarray(lpi[i], dtype=int)
                Xi = X[:, cols]
                eta[:, i] = r_matvec(Xi, beta[cols])
                if off is not None and off[i] is not None:
                    eta[:, i] = eta[:, i] + off[i]
                if se:
                    ve[:, i] = _lp_var(Xi, Vb[np.ix_(cols, cols)], Xi)
        else:
            eta = np.asarray(eta, dtype=float)
            se = False
        gamma = np.column_stack([eta[:, 0], self.links[1].linkinv(eta[:, 1])])
        if se:
            vp = np.column_stack(
                [
                    np.sqrt(ve[:, 0]),
                    np.abs(self.links[1].mu_eta(eta[:, 1])) * np.sqrt(ve[:, 1]),
                ]
            )
            return {"fit": gamma, "se_fit": vp}
        return {"fit": gamma}

    def __repr__(self):
        return f"gumbls(link=('identity', {self._scale_link_name!r}), b={self.b:g})"


class ShiftedLogitLink(Link):
    """mgcv's shifted-logit link for gevlss's shape LP (gamlss.r:
    1970-1978): ``g⁻¹(η) = 1.5·logistic(η) − 1`` confines ξ to
    (−1, 0.5) (Smith 1985 — the −1 bound is needed for MLE
    consistency). Display ``name`` is ``"logit"`` (mgcv's link string).
    The d2link..d4link are the plain logit-link η-derivatives of
    ``m = (ξ+1)/1.5`` scaled by ``1.5^{−k}``."""

    name = "logit"

    @staticmethod
    def _clamp_eta(eta):
        thr = -np.log(np.finfo(float).eps)
        return np.clip(np.asarray(eta, dtype=float), -thr, thr)

    def link(self, mu):
        return logit((np.asarray(mu, dtype=float) + 1.0) / 1.5)

    def linkinv(self, eta):
        e = self._clamp_eta(eta)
        return 1.5 * (r_exp(e) / (1.0 + r_exp(e))) - 1.0

    def mu_eta(self, eta):
        e = self._clamp_eta(eta)
        return r_exp(e) / (1.0 + r_exp(e)) ** 2 * 1.5

    def d2link(self, mu):
        m = (np.asarray(mu, dtype=float) + 1.0) / 1.5
        return (1.0 / (1.0 - m) ** 2 - 1.0 / m**2) / 1.5**2

    def d3link(self, mu):
        m = (np.asarray(mu, dtype=float) + 1.0) / 1.5
        return (2.0 / _rpow_int(1.0 - m, 3) + 2.0 / _rpow_int(m, 3)) / 1.5**3

    def d4link(self, mu):
        m = (np.asarray(mu, dtype=float) + 1.0) / 1.5
        return (6.0 / _rpow_int(1.0 - m, 4) - 6.0 / _rpow_int(m, 4)) / 1.5**4


def _gevlss_derivs(y, mu, rho, xi, deriv):
    """gevlss log-density + packed parameter-space derivatives — mgcv's
    gevlss ``ll`` body (gamlss.r:2060-2278), the generated Maxima code
    statement for statement, dotted names underscored, with R's arithmetic:
    ``x^2`` is ``x*x``, ``x^3`` and ``x^4`` R_pow's products, and any other
    power — ``exp1^rho`` with ``exp1 <- exp(1)`` included — R_pow element
    by element. A power the code takes more than once is computed once, as
    a ``pw_`` temporary. ``xi`` is pre-clamped away from 0 by the caller.
    Returns ``(l0, l1, l2, l3, l4)``; higher orders are ``None`` below the
    requested ``deriv``.
    """
    n = y.shape[0]
    exp1 = r_exp(1.0)
    ymu = y - mu
    pw_exp1_rho = _rpow_ew(exp1, rho)
    aa0 = (xi * ymu) / pw_exp1_rho
    log_aa1 = r_log1p(aa0)
    aa1 = aa0 + 1.0
    aa2 = 1.0 / xi
    l0 = (-aa2 * (1.0 + xi) * log_aa1) - 1.0 / _rpow_ew(aa1, aa2) - rho
    if deriv == 0:
        return l0, None, None, None, None
    l1 = np.zeros((n, 3))
    bb1 = 1.0 / pw_exp1_rho
    bb2 = bb1 * xi * ymu + 1.0
    l1[:, 0] = (bb1 * (xi + 1.0)) / bb2 - bb1 * _rpow_ew(bb2, ((-1.0 / xi) - 1.0))
    cc2 = ymu
    cc0 = bb1 * xi * cc2
    log_cc3 = r_log1p(cc0)
    cc3 = cc0 + 1.0
    l1[:, 1] = (
        (-bb1 * cc2 * _rpow_ew(cc3, ((-1.0 / xi) - 1.0)))
        + (bb1 * (xi + 1.0) * cc2) / cc3
        - 1.0
    )
    dd3 = xi + 1.0
    dd6 = 1.0 / cc3
    dd7 = log_cc3
    dd8 = 1.0 / xi**2
    pw_cc3_aa2 = _rpow_ew(cc3, aa2)
    l1[:, 2] = (
        (-(dd8 * dd7 - bb1 * aa2 * cc2 * dd6) / pw_cc3_aa2)
        + dd8 * dd3 * dd7
        - aa2 * dd7
        - bb1 * aa2 * dd3 * cc2 * dd6
    )
    l2 = np.zeros((n, 6))
    ee1 = 1.0 / _rpow_ew(exp1, (2.0 * rho))
    ee3 = -1.0 / xi
    l2[:, 0] = (
        ee1 * (ee3 - 1.0) * xi * _rpow_ew(aa1, (ee3 - 2.0))
        + (ee1 * xi * (xi + 1.0)) / aa1**2
    )
    ff7 = ee3 - 1.0
    pw_cc3_ff7 = _rpow_ew(cc3, ff7)
    pw_cc3_ee3m2 = _rpow_ew(cc3, (ee3 - 2.0))
    l2[:, 1] = (
        bb1 * pw_cc3_ff7
        + ee1 * ff7 * xi * cc2 * pw_cc3_ee3m2
        - (bb1 * dd3) / cc3
        + (ee1 * xi * dd3 * cc2) / cc3**2
    )
    gg7 = -aa2
    pw_cc3_gg7m1 = _rpow_ew(cc3, (gg7 - 1.0))
    pw_cc3_gg7m2 = _rpow_ew(cc3, (gg7 - 2.0))
    l2[:, 2] = (
        (-bb1 * pw_cc3_gg7m1 * (log_cc3 / xi**2 - bb1 * aa2 * cc2 * dd6))
        + ee1 * cc2 * pw_cc3_gg7m2
        + bb1 * dd6
        - (ee1 * (xi + 1.0) * cc2) / cc3**2
    )
    hh4 = cc2**2
    l2[:, 3] = (
        bb1 * cc2 * pw_cc3_ff7
        + ee1 * ff7 * xi * hh4 * pw_cc3_ee3m2
        - (bb1 * dd3 * cc2) / cc3
        + (ee1 * xi * dd3 * hh4) / cc3**2
    )
    l2[:, 4] = (
        (-bb1 * cc2 * pw_cc3_gg7m1 * (log_cc3 / xi**2 - bb1 * aa2 * cc2 * dd6))
        + ee1 * hh4 * pw_cc3_gg7m2
        + bb1 * cc2 * dd6
        - (ee1 * (xi + 1.0) * hh4) / cc3**2
    )
    jj08 = 1.0 / cc3**2
    pw_xi_3 = _rpow_int(xi, 3)
    jj12 = 1.0 / pw_xi_3
    jj13 = 1.0 / pw_cc3_aa2
    l2[:, 5] = (
        (-jj13 * (dd8 * dd7 - bb1 * aa2 * cc2 * dd6) ** 2)
        - jj13
        * (ee1 * aa2 * hh4 * jj08 + 2.0 * bb1 * dd8 * cc2 * dd6 - 2.0 * jj12 * dd7)
        - 2.0 * jj12 * dd3 * dd7
        + 2.0 * dd8 * dd7
        + 2.0 * bb1 * dd8 * dd3 * cc2 * dd6
        - 2.0 * bb1 * aa2 * cc2 * dd6
        + ee1 * aa2 * dd3 * hh4 * jj08
    )
    l3 = l4 = None
    if deriv > 1:
        l3 = np.zeros((n, 10))
        pw_exp1_3rho = _rpow_ew(exp1, (3.0 * rho))
        kk1 = 1.0 / pw_exp1_3rho
        kk2 = xi**2
        l3[:, 0] = (2.0 * kk1 * kk2 * (xi + 1.0)) / _rpow_int(aa1, 3) - kk1 * (
            ee3 - 2.0
        ) * (ee3 - 1.0) * kk2 * _rpow_ew(aa1, (ee3 - 3.0))
        ll5 = (xi * cc2) / pw_exp1_rho + 1.0
        ll8 = ee3 - 2.0
        pw_ll5_3 = _rpow_int(ll5, 3)
        pw_ll5_ll8 = _rpow_ew(ll5, ll8)
        l3[:, 1] = (
            (-2.0 * ee1 * ff7 * xi * pw_ll5_ll8)
            - kk1 * ll8 * ff7 * kk2 * cc2 * _rpow_ew(ll5, (ee3 - 3.0))
            - (2.0 * ee1 * xi * dd3) / ll5**2
            + (2.0 * kk1 * kk2 * dd3 * cc2) / pw_ll5_3
        )
        mm10 = _rpow_ew(cc3, (gg7 - 3.0))
        mm11 = gg7 - 2.0
        mm12 = _rpow_ew(cc3, mm11)
        pw_cc3_3 = _rpow_int(cc3, 3)
        l3[:, 2] = (
            ee1 * (gg7 - 1.0) * xi * mm12 * (log_cc3 / xi**2 - (bb1 * aa2 * cc2) / cc3)
            - ee1 * mm12
            - kk1 * mm11 * xi * cc2 * mm10
            + kk1 * cc2 * mm10
            + ee1 * dd3 * jj08
            + ee1 * xi * jj08
            - (2.0 * kk1 * xi * dd3 * cc2) / pw_cc3_3
        )
        pw_cc3_ll8 = _rpow_ew(cc3, ll8)
        pw_cc3_ee3m3 = _rpow_ew(cc3, (ee3 - 3.0))
        l3[:, 3] = (
            (-bb1 * pw_cc3_ff7)
            - 3.0 * ee1 * ff7 * xi * cc2 * pw_cc3_ll8
            - kk1 * ll8 * ff7 * kk2 * hh4 * pw_cc3_ee3m3
            + (bb1 * dd3) / cc3
            - (3.0 * ee1 * xi * dd3 * cc2) / cc3**2
            + (2.0 * kk1 * kk2 * dd3 * hh4) / pw_cc3_3
        )
        oo10 = gg7 - 1.0
        oo13 = log_cc3 / xi**2
        pw_cc3_oo10 = _rpow_ew(cc3, oo10)
        l3[:, 4] = (
            bb1 * pw_cc3_oo10 * (bb1 * oo10 * cc2 * dd6 + oo13)
            + ee1 * oo10 * xi * cc2 * mm12 * (bb1 * mm11 * cc2 * dd6 + oo13)
            + ee1 * aa2 * cc2 * mm12
            + ee1 * oo10 * cc2 * mm12
            - bb1 * dd6
            + 2.0 * ee1 * dd3 * cc2 * jj08
            + ee1 * xi * cc2 * jj08
            - (2.0 * xi * dd3 * cc2**2) / (pw_exp1_3rho * pw_cc3_3)
        )
        pp07 = (-1.0 / xi) - 1.0
        pp08 = _rpow_ew(cc3, pp07)
        l3[:, 5] = (
            (-bb1 * pp08 * (bb1 * pp07 * cc2 * dd6 + dd8 * dd7) ** 2)
            - bb1
            * pp08
            * (
                (-ee1 * pp07 * hh4 * jj08)
                + 2.0 * bb1 * dd8 * cc2 * dd6
                - (2.0 * dd7) / pw_xi_3
            )
            - 2.0 * ee1 * cc2 * jj08
            + (2.0 * (xi + 1.0) * hh4) / (pw_exp1_3rho * pw_cc3_3)
        )
        pw_cc2_3 = _rpow_int(cc2, 3)
        qq05 = pw_cc2_3
        l3[:, 6] = (
            (-bb1 * cc2 * pw_cc3_ff7)
            - 3.0 * ee1 * ff7 * xi * hh4 * pw_cc3_ll8
            - kk1 * ll8 * ff7 * kk2 * qq05 * pw_cc3_ee3m3
            + (bb1 * dd3 * cc2) / cc3
            - (3.0 * ee1 * xi * dd3 * hh4) / cc3**2
            + (2.0 * kk1 * kk2 * dd3 * qq05) / pw_cc3_3
        )
        rr17 = log_cc3 / xi**2 - bb1 * aa2 * cc2 * dd6
        l3[:, 7] = (
            bb1 * cc2 * pw_cc3_oo10 * rr17
            + ee1 * oo10 * xi * hh4 * mm12 * rr17
            - 2.0 * ee1 * hh4 * mm12
            - kk1 * mm11 * xi * qq05 * mm10
            + kk1 * qq05 * mm10
            - bb1 * cc2 * dd6
            + 2.0 * ee1 * dd3 * hh4 * jj08
            + ee1 * xi * hh4 * jj08
            - (2.0 * kk1 * xi * dd3 * qq05) / pw_cc3_3
        )
        l3[:, 8] = (
            (-bb1 * cc2 * pp08 * (bb1 * pp07 * cc2 * dd6 + dd8 * dd7) ** 2)
            - bb1
            * cc2
            * pp08
            * (
                (-ee1 * pp07 * hh4 * jj08)
                + 2.0 * bb1 * dd8 * cc2 * dd6
                - (2.0 * dd7) / pw_xi_3
            )
            - 2.0 * ee1 * hh4 * jj08
            + (2.0 * (xi + 1.0) * pw_cc2_3) / (pw_exp1_3rho * pw_cc3_3)
        )
        tt08 = 1.0 / pw_cc3_3
        pw_xi_4 = _rpow_int(xi, 4)
        tt16 = 1.0 / pw_xi_4
        tt18 = dd8 * dd7 - bb1 * aa2 * cc2 * dd6
        l3[:, 9] = (
            (-jj13 * _rpow_int(tt18, 3))
            - 3.0
            * jj13
            * (ee1 * aa2 * hh4 * jj08 + 2.0 * bb1 * dd8 * cc2 * dd6 - 2.0 * jj12 * dd7)
            * tt18
            - jj13
            * (
                (-2.0 * kk1 * aa2 * qq05 * tt08)
                - 3.0 * ee1 * dd8 * hh4 * jj08
                - 6.0 * bb1 * jj12 * cc2 * dd6
                + 6.0 * tt16 * dd7
            )
            + 6.0 * tt16 * dd3 * dd7
            - 6.0 * jj12 * dd7
            - 6.0 * bb1 * jj12 * dd3 * cc2 * dd6
            + 6.0 * bb1 * dd8 * cc2 * dd6
            - 3.0 * ee1 * dd8 * dd3 * hh4 * jj08
            + 3.0 * ee1 * aa2 * hh4 * jj08
            - 2.0 * kk1 * aa2 * dd3 * qq05 * tt08
        )
    if deriv > 3:
        l4 = np.zeros((n, 15))
        pw_exp1_4rho = _rpow_ew(exp1, (4.0 * rho))
        uu1 = 1.0 / pw_exp1_4rho
        uu2 = pw_xi_3
        l4[:, 0] = uu1 * (ee3 - 3.0) * (ee3 - 2.0) * (ee3 - 1.0) * uu2 * _rpow_ew(
            aa1, (ee3 - 4.0)
        ) + (6.0 * uu1 * uu2 * (xi + 1.0)) / _rpow_int(aa1, 4)
        vv09 = ee3 - 3.0
        pw_ll5_4 = _rpow_int(ll5, 4)
        pw_ll5_vv09 = _rpow_ew(ll5, vv09)
        pw_ll5_ee3m4 = _rpow_ew(ll5, (ee3 - 4.0))
        l4[:, 1] = (
            3.0 * kk1 * ll8 * ff7 * kk2 * pw_ll5_vv09
            + uu1 * vv09 * ll8 * ff7 * uu2 * cc2 * pw_ll5_ee3m4
            - (6.0 * kk1 * kk2 * dd3) / pw_ll5_3
            + (6.0 * uu1 * uu2 * dd3 * cc2) / pw_ll5_4
        )
        ww11 = gg7 - 3.0
        ww12 = _rpow_ew(cc3, (gg7 - 4.0))
        ww15 = _rpow_ew(cc3, ww11)
        pw_cc3_4 = _rpow_int(cc3, 4)
        l4[:, 2] = (
            (
                -kk1
                * mm11
                * oo10
                * kk2
                * ww15
                * (log_cc3 / kk2 - (bb1 * aa2 * cc2) / cc3)
            )
            + 2.0 * kk1 * mm11 * xi * ww15
            - kk1 * ww15
            + uu1 * ww11 * mm11 * kk2 * cc2 * ww12
            - uu1 * oo10 * xi * cc2 * ww12
            - uu1 * ww11 * xi * cc2 * ww12
            + 2.0 * kk1 * kk2 * tt08
            + 4.0 * kk1 * xi * dd3 * tt08
            - (6.0 * uu1 * kk2 * dd3 * cc2) / pw_cc3_4
        )
        l4[:, 3] = (
            4.0 * ee1 * ff7 * xi * pw_ll5_ll8
            + 5.0 * kk1 * ll8 * ff7 * kk2 * cc2 * pw_ll5_vv09
            + uu1 * vv09 * ll8 * ff7 * uu2 * hh4 * pw_ll5_ee3m4
            + (4.0 * ee1 * xi * dd3) / ll5**2
            - (10.0 * kk1 * kk2 * dd3 * cc2) / pw_ll5_3
            + (6.0 * uu1 * uu2 * dd3 * hh4) / pw_ll5_4
        )
        yy18 = log_cc3 / kk2
        l4[:, 4] = (
            (-2.0 * ee1 * oo10 * xi * mm12 * (bb1 * mm11 * cc2 * dd6 + yy18))
            - kk1 * mm11 * oo10 * kk2 * cc2 * ww15 * (bb1 * ww11 * cc2 * dd6 + yy18)
            - 2.0 * ee1 * aa2 * mm12
            - 2.0 * ee1 * oo10 * mm12
            - 2.0 * kk1 * mm11 * oo10 * xi * cc2 * ww15
            - kk1 * oo10 * cc2 * ww15
            - kk1 * mm11 * cc2 * ww15
            - 2.0 * ee1 * dd3 * jj08
            - 2.0 * ee1 * xi * jj08
            + 2.0 * kk1 * kk2 * cc2 * tt08
            + 8.0 * kk1 * xi * dd3 * cc2 * tt08
            - (6.0 * kk2 * dd3 * cc2**2) / (pw_exp1_4rho * pw_cc3_4)
        )
        l4[:, 5] = (
            ee1 * oo10 * xi * mm12 * tt18**2
            - 2.0 * ee1 * mm12 * tt18
            - 2.0 * kk1 * mm11 * xi * cc2 * ww15 * tt18
            + 2.0 * kk1 * cc2 * ww15 * tt18
            + ee1
            * oo10
            * xi
            * mm12
            * (
                ee1 * aa2 * hh4 * jj08
                + 2.0 * bb1 * dd8 * cc2 * dd6
                - (2.0 * dd7) / pw_xi_3
            )
            + 4.0 * kk1 * cc2 * ww15
            + 2.0 * uu1 * ww11 * xi * hh4 * ww12
            - 4.0 * uu1 * hh4 * ww12
            + 2.0 * ee1 * jj08
            - 4.0 * kk1 * dd3 * cc2 * tt08
            - 4.0 * kk1 * xi * cc2 * tt08
            + (6.0 * uu1 * xi * dd3 * hh4) / pw_cc3_4
        )
        pw_cc3_vv09 = _rpow_ew(cc3, vv09)
        pw_cc3_ee3m4 = _rpow_ew(cc3, (ee3 - 4.0))
        l4[:, 6] = (
            bb1 * pw_cc3_ff7
            + 7.0 * ee1 * ff7 * xi * cc2 * pw_cc3_ll8
            + 6.0 * kk1 * ll8 * ff7 * kk2 * hh4 * pw_cc3_vv09
            + uu1 * vv09 * ll8 * ff7 * uu2 * qq05 * pw_cc3_ee3m4
            - (bb1 * dd3) / cc3
            + (7.0 * ee1 * xi * dd3 * cc2) / cc3**2
            - (12.0 * kk1 * kk2 * dd3 * hh4) / pw_cc3_3
            + (6.0 * uu1 * uu2 * dd3 * qq05) / pw_cc3_4
        )
        l4[:, 7] = (
            (-bb1 * pw_cc3_oo10 * (bb1 * oo10 * cc2 * dd6 + yy18))
            - 3.0 * ee1 * oo10 * xi * cc2 * mm12 * (bb1 * mm11 * cc2 * dd6 + yy18)
            - kk1 * mm11 * oo10 * kk2 * hh4 * ww15 * (bb1 * ww11 * cc2 * dd6 + yy18)
            - 3.0 * ee1 * aa2 * cc2 * mm12
            - 3.0 * ee1 * oo10 * cc2 * mm12
            - 2.0 * kk1 * mm11 * oo10 * xi * hh4 * ww15
            - kk1 * oo10 * hh4 * ww15
            - kk1 * mm11 * hh4 * ww15
            + bb1 * dd6
            - 4.0 * ee1 * dd3 * cc2 * jj08
            - 3.0 * ee1 * xi * cc2 * jj08
            + 2.0 * kk1 * kk2 * hh4 * tt08
            + 10.0 * kk1 * xi * dd3 * hh4 * tt08
            - (6.0 * kk2 * dd3 * pw_cc2_3) / (pw_exp1_4rho * pw_cc3_4)
        )
        ad17 = 2.0 * bb1 * dd8 * cc2 * dd6
        ad19 = -(2.0 * dd7) / pw_xi_3
        ad20 = pw_cc3_oo10
        ad21 = dd8 * dd7
        ad22 = ad21 + bb1 * mm11 * cc2 * dd6
        l4[:, 8] = (
            bb1 * ad20 * (bb1 * oo10 * cc2 * dd6 + ad21) ** 2
            + ee1 * oo10 * xi * cc2 * mm12 * ad22**2
            + 2.0 * ee1 * aa2 * cc2 * mm12 * ad22
            + 2.0 * ee1 * oo10 * cc2 * mm12 * ad22
            + bb1 * ad20 * ((-ee1 * oo10 * hh4 * jj08) + ad17 + ad19)
            + ee1 * oo10 * xi * cc2 * mm12 * ((-ee1 * mm11 * hh4 * jj08) + ad17 + ad19)
            + 4.0 * ee1 * cc2 * jj08
            - 6.0 * kk1 * dd3 * hh4 * tt08
            - 4.0 * kk1 * xi * hh4 * tt08
            + (6.0 * xi * dd3 * pw_cc2_3) / (pw_exp1_4rho * pw_cc3_4)
        )
        ae16 = dd8 * dd7 + bb1 * pp07 * cc2 * dd6
        pw_ae16_3 = _rpow_int(ae16, 3)
        l4[:, 9] = (
            (-bb1 * pp08 * pw_ae16_3)
            - 3.0
            * bb1
            * pp08
            * (
                (-ee1 * pp07 * hh4 * jj08)
                + 2.0 * bb1 * dd8 * cc2 * dd6
                - 2.0 * jj12 * dd7
            )
            * ae16
            - bb1
            * pp08
            * (
                2.0 * kk1 * pp07 * qq05 * tt08
                - 3.0 * ee1 * dd8 * hh4 * jj08
                - 6.0 * bb1 * jj12 * cc2 * dd6
                + (6.0 * dd7) / pw_xi_4
            )
            + 6.0 * kk1 * hh4 * tt08
            - (6.0 * (xi + 1.0) * qq05) / (pw_exp1_4rho * pw_cc3_4)
        )
        pw_cc2_4 = _rpow_int(cc2, 4)
        af05 = pw_cc2_4
        l4[:, 10] = (
            bb1 * cc2 * pw_cc3_ff7
            + 7.0 * ee1 * ff7 * xi * hh4 * pw_cc3_ll8
            + 6.0 * kk1 * ll8 * ff7 * kk2 * qq05 * pw_cc3_vv09
            + uu1 * vv09 * ll8 * ff7 * uu2 * af05 * pw_cc3_ee3m4
            - (bb1 * dd3 * cc2) / cc3
            + (7.0 * ee1 * xi * dd3 * hh4) / cc3**2
            - (12.0 * kk1 * kk2 * dd3 * qq05) / pw_cc3_3
            + (6.0 * uu1 * uu2 * dd3 * af05) / pw_cc3_4
        )
        ag23 = log_cc3 / kk2 - bb1 * aa2 * cc2 * dd6
        l4[:, 11] = (
            (-bb1 * cc2 * pw_cc3_oo10 * ag23)
            - 3.0 * ee1 * oo10 * xi * hh4 * mm12 * ag23
            - kk1 * mm11 * oo10 * kk2 * qq05 * ww15 * ag23
            + 4.0 * ee1 * hh4 * mm12
            + 5.0 * kk1 * mm11 * xi * qq05 * ww15
            - 4.0 * kk1 * qq05 * ww15
            + uu1 * ww11 * mm11 * kk2 * af05 * ww12
            - uu1 * oo10 * xi * af05 * ww12
            - uu1 * ww11 * xi * af05 * ww12
            + bb1 * cc2 * dd6
            - 4.0 * ee1 * dd3 * hh4 * jj08
            - 3.0 * ee1 * xi * hh4 * jj08
            + 2.0 * kk1 * kk2 * qq05 * tt08
            + 10.0 * kk1 * xi * dd3 * qq05 * tt08
            - (6.0 * uu1 * kk2 * dd3 * af05) / pw_cc3_4
        )
        ah24 = (
            (-(2.0 * dd7) / pw_xi_3)
            + 2.0 * bb1 * dd8 * cc2 * dd6
            + ee1 * aa2 * hh4 * jj08
        )
        ah27 = tt18**2
        l4[:, 12] = (
            bb1 * cc2 * ad20 * ah27
            + ee1 * oo10 * xi * hh4 * mm12 * ah27
            - 4.0 * ee1 * hh4 * mm12 * tt18
            - 2.0 * kk1 * mm11 * xi * qq05 * ww15 * tt18
            + 2.0 * kk1 * qq05 * ww15 * tt18
            + bb1 * cc2 * ad20 * ah24
            + ee1 * oo10 * xi * hh4 * mm12 * ah24
            + 6.0 * kk1 * qq05 * ww15
            + 2.0 * uu1 * ww11 * xi * af05 * ww12
            - 4.0 * uu1 * af05 * ww12
            + 4.0 * ee1 * hh4 * jj08
            - 6.0 * kk1 * dd3 * qq05 * tt08
            - 4.0 * kk1 * xi * qq05 * tt08
            + (6.0 * uu1 * xi * dd3 * af05) / pw_cc3_4
        )
        l4[:, 13] = (
            (-bb1 * cc2 * pp08 * pw_ae16_3)
            - 3.0
            * bb1
            * cc2
            * pp08
            * (
                (-ee1 * pp07 * hh4 * jj08)
                + 2.0 * bb1 * dd8 * cc2 * dd6
                - 2.0 * jj12 * dd7
            )
            * ae16
            - bb1
            * cc2
            * pp08
            * (
                2.0 * kk1 * pp07 * qq05 * tt08
                - 3.0 * ee1 * dd8 * hh4 * jj08
                - 6.0 * bb1 * jj12 * cc2 * dd6
                + (6.0 * dd7) / pw_xi_4
            )
            + 6.0 * kk1 * qq05 * tt08
            - (6.0 * (xi + 1.0) * pw_cc2_4) / (pw_exp1_4rho * pw_cc3_4)
        )
        aj08 = 1.0 / pw_cc3_4
        aj20 = 1.0 / _rpow(xi, 5.0)
        aj23 = (
            (-2.0 * jj12 * dd7) + 2.0 * bb1 * dd8 * cc2 * dd6 + ee1 * aa2 * hh4 * jj08
        )
        l4[:, 14] = (
            (-jj13 * _rpow_int(tt18, 4))
            - 6.0 * jj13 * aj23 * tt18**2
            - 3.0 * jj13 * aj23**2
            - 4.0
            * jj13
            * (
                (-2.0 * kk1 * aa2 * qq05 * tt08)
                - 3.0 * ee1 * dd8 * hh4 * jj08
                - 6.0 * bb1 * jj12 * cc2 * dd6
                + 6.0 * tt16 * dd7
            )
            * tt18
            - jj13
            * (
                6.0 * uu1 * aa2 * af05 * aj08
                + 8.0 * kk1 * dd8 * qq05 * tt08
                + 12.0 * ee1 * jj12 * hh4 * jj08
                + 24.0 * bb1 * tt16 * cc2 * dd6
                - 24.0 * aj20 * dd7
            )
            - 24.0 * aj20 * dd3 * dd7
            + 24.0 * tt16 * dd7
            + 24.0 * bb1 * tt16 * dd3 * cc2 * dd6
            - 24.0 * bb1 * jj12 * cc2 * dd6
            + 12.0 * ee1 * jj12 * dd3 * hh4 * jj08
            - 12.0 * ee1 * dd8 * hh4 * jj08
            + 8.0 * kk1 * dd8 * dd3 * qq05 * tt08
            - 8.0 * kk1 * aa2 * qq05 * tt08
            + 6.0 * uu1 * aa2 * dd3 * af05 * aj08
        )
    return l0, l1, l2, l3, l4


class gevlss(GeneralFamily):
    """Generalized extreme value location-scale-shape general family —
    mgcv ``gevlss()`` (gamlss.r:1945-2446). Three linear predictors:
    LP1 the location μ (identity/log), LP2 ``ρ = log σ`` (identity),
    LP3 the shape ξ through the :class:`ShiftedLogitLink` (ξ∈(−1,.5))
    or identity. The GEV has **parameter-dependent support** — the
    log-likelihood is −∞ wherever ``1 + ξ(y−μ)/σ ≤ 0`` — so this family
    is hea's fixture for gam.fit5's robustness protocols (non-finite-ll
    step rejection, step-halving → steepest-ascent, saddle
    perturbation). No ``predict`` hook (response = per-LP linkinv);
    null deviance is NA.
    """

    name = "gevlss"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 3
    available_derivs = 2
    discrete_ok = True  # gamlss.r:2444

    def __init__(self, link: tuple[str, str, str] = ("identity", "identity", "logit")):
        if len(link) != 3:
            raise ValueError("gevlss requires 3 links")
        ok = [("log", "identity"), ("identity",), ("identity", "logit")]
        names = ("location", "log-scale", "shape")
        for i in range(3):
            if link[i] not in ok[i]:
                raise ValueError(
                    f'link "{link[i]}" not available for the {names[i]} '
                    f"parameter of gevlss; available links are {ok[i]}"
                )
        loc = {"identity": IdentityLink, "log": LogLink}[link[0]]()
        scale = IdentityLink()
        shape = ShiftedLogitLink() if link[2] == "logit" else IdentityLink()
        self._link_names = tuple(link)
        self.tri = trind_generator(3)
        super().__init__([loc, scale, shape])

    @staticmethod
    def _clamp_xi(xi):
        eps = 1e-7
        xi = np.asarray(xi, dtype=float).copy()
        xi[(xi >= 0) & (xi < eps)] = eps
        xi[(xi < 0) & (xi > -eps)] = -eps
        return xi

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            # gamlss.r:2026-2030: per-LP η off the compressed design.
            _Xbd, _, _ = _discrete_kernels()
            eta = _Xbd(X.design, coef, lt=X.lpid[0])
            etar = _Xbd(X.design, coef, lt=X.lpid[1])
            etax = _Xbd(X.design, coef, lt=X.lpid[2])
        else:
            X = np.asarray(X, dtype=float)
            eta = _r_xb(X[:, jj[0]], coef[jj[0]])
            etar = _r_xb(X[:, jj[1]], coef[jj[1]])
            etax = _r_xb(X[:, jj[2]], coef[jj[2]])
        if offset is not None:
            if offset[0] is not None:
                eta = eta + offset[0]
            if len(offset) > 1 and offset[1] is not None:
                etar = etar + offset[1]
            if len(offset) > 2 and offset[2] is not None:
                etax = etax + offset[2]
        mu = self.links[0].linkinv(eta)
        rho = self.links[1].linkinv(etar)
        xi = self._clamp_xi(self.links[2].linkinv(etax))

        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            l0, l1, l2, l3, l4 = _gevlss_derivs(y, mu, rho, xi, deriv)
        wt = np.ones(y.shape[0]) if wt is None else np.asarray(wt, dtype=float).ravel()
        ret: dict = {"l": r_sum(wt * l0), "l0": l0}
        if deriv == 0:
            return ret

        ig1 = np.column_stack(
            [
                self.links[0].mu_eta(eta),
                self.links[1].mu_eta(etar),
                self.links[2].mu_eta(etax),
            ]
        )
        g2 = np.column_stack(
            [
                self.links[0].d2link(mu),
                self.links[1].d2link(rho),
                self.links[2].d2link(xi),
            ]
        )
        g3 = g4 = None
        if deriv > 1:
            g3 = np.column_stack(
                [
                    self.links[0].d3link(mu),
                    self.links[1].d3link(rho),
                    self.links[2].d3link(xi),
                ]
            )
        if deriv > 3:
            g4 = np.column_stack(
                [
                    self.links[0].d4link(mu),
                    self.links[1].d4link(rho),
                    self.links[2].d4link(xi),
                ]
            )

        tri = self.tri
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            l1, l2, l3, l4 = self._apply_prior_weights(wt, l1, l2, l3, l4)
            de = gamlss_etamu(
                l1,
                l2,
                l3,
                l4,
                ig1,
                g2,
                g3,
                g4,
                tri["i2"],
                tri["i3"],
                tri["i4"],
                deriv - 1,
            )
            gh = gamlss_gH(
                X,
                jj,
                de["l1"],
                de["l2"],
                tri["i2"],
                l3=de["l3"],
                i3=tri["i3"],
                l4=de["l4"],
                i4=tri["i4"],
                d1b=d1b,
                d2b=d2b,
                deriv=deriv - 1,
                fh=fh,
                D=D,
                sandwich=sandwich,
            )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """gevlss ``initialize`` (gamlss.r:2301-2425): regress g₁(y) on
        LP1, log|residuals| on LP2, then seed ξ near 0 (``g₃(1e-3)``)
        and run mgcv's crude ll line-search over a scaling ``m`` of the
        ξ-start to escape the non-finite regime. A :class:`DiscreteX`
        design takes the discrete branch (:2318-2377): the per-LP
        ``mchol`` solves, the line-search re-solving LP3's factor on
        ``Xty·m`` and evaluating ``ll`` through the compressed design
        (unlike the dense branch's plain-LS ξ seed, the discrete LP3
        solve is E-regularized — mgcv's own asymmetry, :2350)."""
        y = np.asarray(y, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            return self._initialize_coef_discrete(y, X, jj, E, offset)
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        if self._link_names[0] == "identity":
            yt1 = y.copy()
        else:
            yt1 = self.links[0].link(np.abs(y) + float(np.max(y)) * 1e-7)
        start[jj[0]] = _reg(jj[0], yt1)
        lres1 = np.log(
            np.abs(y - self.links[0].linkinv(_lp_eta(X[:, jj[0]], start[jj[0]])))
        )
        start[jj[1]] = _reg(jj[1], lres1)

        x1 = X[:, jj[2]]
        yt3 = np.full(x1.shape[0], self.links[2].link(np.array(1e-3)))

        qrx1 = r_qr(x1)

        def fob(m=1.0):
            bji = r_qr_coef(qrx1, yt3 * m)
            bji[~np.isfinite(bji)] = 0.0
            st = start.copy()
            st[jj[2]] = bji
            return self.ll(y, X, st, lpi=lpi, offset=offset)["l"], st

        f0l, f0s = fob()
        dm = 0.2
        mm = 1.0
        up = False
        f1l = f0l
        while -4.2 < mm < 4.2:
            f1l, f1s = fob(mm + dm)
            if np.isfinite(f1l) and f1l > f0l:
                up = True
                f0l, f0s = f1l, f1s
                mm = mm + dm
            elif up:
                break
            elif dm > 0:
                dm = -dm
            else:
                break
        if not np.isfinite(f1l):
            f1l, f1s = fob(mm - dm)
            if np.isfinite(f1l):
                f0l, f0s = f1l, f1s
        return f0s

    def _initialize_coef_discrete(self, y, X: DiscreteX, jj, E, offset) -> np.ndarray:
        """gevlss ``initialize``'s discrete branch (gamlss.r:2318-2377):
        ``mchol`` solves for LP1 (g₁(y) target) and LP2
        (log|residuals| via ``Xbd``), then the ξ line-search re-solves
        LP3's factor on the once-assembled ``Xty`` scaled by ``m``
        (:2358-2363), scoring ``ll`` through the compressed design."""
        _Xbd, _, _ = _discrete_kernels()
        design = X.design
        lpid = X.lpid
        p = design.p
        if E is None:
            E = np.zeros((0, p))
        E = np.asarray(E, dtype=float)
        ones_n = np.ones(y.shape[0])

        def _guarded(lp, target):
            startji = lp.solve_target(target)
            startji[~np.isfinite(startji)] = 0.0
            return startji

        start = np.zeros(p)
        if self._link_names[0] == "identity":
            yt1 = y.copy()
        else:
            yt1 = self.links[0].link(np.abs(y) + float(np.max(y)) * 1e-7)
        start[jj[0]] = _guarded(
            _DiscreteLPSolve(design, lpid[0], E[:, jj[0]], ones_n), yt1
        )
        lres1 = _Xbd(design, start, lt=lpid[0])
        lres1 = np.log(np.abs(y - self.links[0].linkinv(lres1)))
        start[jj[1]] = _guarded(
            _DiscreteLPSolve(design, lpid[1], E[:, jj[1]], ones_n), lres1
        )

        yt3 = np.full(y.shape[0], self.links[2].link(np.array(1e-3)))
        lp3 = _DiscreteLPSolve(design, lpid[2], E[:, jj[2]], ones_n)
        Xty3 = lp3.xty(yt3)

        def fob(m=1.0):
            bji = lp3.solve(Xty3 * m)
            bji[~np.isfinite(bji)] = 0.0
            st = start.copy()
            st[jj[2]] = bji
            return self.ll(y, X, st, lpi=jj, offset=offset)["l"], st

        f0l, f0s = fob()
        dm = 0.2
        mm = 1.0
        up = False
        f1l = f0l
        while -4.2 < mm < 4.2:
            f1l, f1s = fob(mm + dm)
            if np.isfinite(f1l) and f1l > f0l:
                up = True
                f0l, f0s = f1l, f1s
                mm = mm + dm
            elif up:
                break
            elif dm > 0:
                dm = -dm
            else:
                break
        if not np.isfinite(f1l):
            f1l, f1s = fob(mm - dm)
            if np.isfinite(f1l):
                f0l, f0s = f1l, f1s
        return f0s

    def rd(self, rng, mu, wt, scale):
        """gevlss rd (gamlss.r:2427-2434): GEV inverse-CDF draws
        ``μ + ((−log U)^{−ξ} − 1)·σ/ξ`` with ``σ = e^{fitted[:,1]}``,
        ``ξ`` clamped away from 0."""
        mu = np.asarray(mu, dtype=float)
        z = rng.uniform(size=mu.shape[0])
        loc = mu[:, 0]
        sigma = r_exp(mu[:, 1])
        xi = mu[:, 2].copy()
        xi[np.abs(xi) < 1e-8] = 1e-8
        return loc + (_rpow_ew(-np.log(z), -xi) - 1.0) * sigma / xi

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """gevlss residuals (gamlss.r:1981-2000). ``fitted`` is the
        (n, 3) matrix (μ, ρ=log σ, ξ); the GEV mean is
        ``fv = μ + e^ρ·(Γ(1−ξ)−1)/ξ``."""
        type = match_arg(type, ("deviance", "pearson", "response"))
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        mu = fitted[:, 0]
        rho = fitted[:, 1]
        xi = fitted[:, 2].copy()
        fv = mu + r_exp(rho) * (_gamma_fn(1.0 - xi) - 1.0) / xi
        eps = 1e-7
        xi[(xi >= 0) & (xi < eps)] = eps
        xi[(xi < 0) & (xi > -eps)] = -eps
        if type == "response":
            return y - fv
        if type == "pearson":
            sd = (
                r_exp(rho)
                / xi
                * np.sqrt(
                    np.maximum(
                        0.0, _gamma_fn(1.0 - 2.0 * xi) - _gamma_fn(1.0 - xi) ** 2
                    )
                )
            )
            return (y - fv) / sd
        ymr = (y - mu) * r_exp(-rho) * xi
        rsd = (
            (xi + 1.0) / xi * np.log(1.0 + ymr)
            + _rpow_ew(1.0 + ymr, -1.0 / xi)
            + (1.0 + xi) * np.log(1.0 + xi)
            - (1.0 + xi)
        )
        return np.sqrt(np.maximum(0.0, rsd)) * np.sign(y - fv)

    def __repr__(self):
        return f"gevlss(link={self._link_names!r})"


def _cox_sort(X, d, time):
    """Descending-time sort structure for ``_coxlpl``: ``(order, r, nt, X,
    d)`` with ``order`` R's ``order(y, decreasing = TRUE)`` (stable), or
    ``None`` when the rows are already in that order, ``r`` the 0-based
    unique-time group of each sorted row, and ``X``/``d`` the sorted,
    contiguous design and event codes."""
    time = np.asarray(time, float)
    if time.size < 2 or bool(np.all(time[:-1] >= time[1:])):
        order = None
        ts = -time
        Xc = np.ascontiguousarray(X)
        dc = np.ascontiguousarray(np.asarray(d, np.int64))
    else:
        order = np.argsort(-time, kind="stable")
        ts = -time[order]  # ascending
        Xc = np.ascontiguousarray(X[order])
        dc = np.ascontiguousarray(np.asarray(d, np.int64)[order])
    tr = np.unique(ts)
    nt = tr.size
    r = np.ascontiguousarray(np.searchsorted(tr, ts).astype(np.int64))
    return order, r, nt, Xc, dc


def _r_as_integer(x) -> np.ndarray:
    """R's ``as.integer`` of a double vector: truncation toward zero."""
    return np.trunc(np.asarray(x, dtype=float)).astype(np.int64)


def _r_unique(v) -> np.ndarray:
    """R's ``unique`` of a double vector: its distinct values in order of
    first appearance."""
    v = np.asarray(v, dtype=float)
    _, first = np.unique(v, return_index=True)
    return v[np.sort(first)]


def _r_match(x, table) -> np.ndarray:
    """R's ``match(x, table)`` for values all present in the distinct
    ``table``, 0-based."""
    table = np.asarray(table, dtype=float)
    st = np.argsort(table, kind="stable")
    return st[np.searchsorted(table[st], np.asarray(x, dtype=float))].astype(np.int64)


def _coxlpl_eigenbasis(Xf, d1b, d2b, D, eigen):
    """What R's ``ll`` does before its ``deriv = 4`` ``coxlpl`` calls
    (R/coxph.r:284-292, 336-339): the design and the coefficient
    derivatives in the eigenbasis of the preconditioned penalized
    Hessian, ``X %*% (ev$vectors*D)``, ``t(ev$vectors) %*% (d1b/D)`` and
    ``t(ev$vectors) %*% (d2b/D)`` through R's matprod, and ``d``, each
    positive eigenvalue inverted and the rest 0. ``Xf`` is the design
    column-major."""
    val = np.asarray(eigen["values"], float)
    vec = np.asarray(eigen["vectors"], float)
    D = np.asarray(D, float)
    Xp = r_matprod(Xf, vec * D[:, None])
    d1bp = r_matprod(vec.T, np.asarray(d1b, float) / D[:, None])
    d2bp = r_matprod(vec.T, np.asarray(d2b, float) / D[:, None])
    dvec = np.where(val > 0, 1.0 / np.where(val > 0, val, 1.0), 0.0)
    return Xp, d1bp, d2bp, dvec


def _cox_l_py(eta, d, r, nt):
    """``cox_l``'s twin, coxph.c:266-321 with ``deriv < 0``: the running
    ``gamma_p`` back in time and each unique time's ``eta_sum - dr *
    log(gamma_p)`` contracted, added to ``lpl``."""
    n = eta.size
    lpl = 0.0
    gamma_p = 0.0
    i = 0
    for j in range(nt):
        eta_sum = 0.0
        dr = 0.0
        while i < n and r[i] == j:
            gamma_p += math.exp(eta[i])
            if d[i] == 1:
                dr += 1.0
                eta_sum += eta[i]
            i += 1
        lpl += _rfma(-dr, math.log(gamma_p), eta_sum)
    return lpl


def _cox_sym_upper(A):
    """Each strict lower-triangle entry of the last two axes set from its
    upper-triangle mirror, as coxph.c:372-377 completes ``H`` and ``d1H``."""
    il = np.tril_indices(A.shape[-1], -1)
    A[..., il[0], il[1]] = A[..., il[1], il[0]]
    return A


def _cox_lpl0_py(eta, X, d, r, nt):
    """``cox_lpl0``'s twin, coxph.c:266-327 and 372 with ``deriv = 0``:
    ``lpl``, ``g`` and ``H`` from the running risk-set sums ``gamma_p``,
    ``b_p`` and ``A_p``, rows in decreasing time. Each ``b_p += gamma*X``
    and ``A_p += (gamma*X_k)*X_m`` is one contracted multiply-add, as
    ``g += -dr/gamma_p*b_p``; ``H``'s update divides after multiplying, in
    the C's order. Only the upper triangle is accumulated into ``H``'s
    result; the lower is its mirror."""
    n, p = X.shape
    gamma = np.exp(eta)
    lpl = 0.0
    gamma_p = 0.0
    b_p = np.zeros(p)
    A_p = np.zeros((p, p))
    g = np.zeros(p)
    H = np.zeros((p, p))
    i = 0
    for j in range(nt):
        eta_sum = 0.0
        dr = 0.0
        while i < n and r[i] == j:
            gi = gamma[i]
            gamma_p += gi
            xi = X[i]
            if d[i] == 1:
                dr += 1.0
                eta_sum += eta[i]
                g += xi
            b_p = _rfma_vec(gi, xi, b_p)
            A_p = _rfma_vec((gi * xi)[:, None], xi[None, :], A_p)
            i += 1
        lpl += _rfma(-dr, math.log(gamma_p), eta_sum)
        g = _rfma_vec(-(dr / gamma_p), b_p, g)
        H += -dr * A_p / gamma_p + dr * b_p[:, None] * b_p[None, :] / (
            gamma_p * gamma_p
        )
    return lpl, g, _cox_sym_upper(H)


def _cox_lpl_d1_py(eta, X, d, r, nt, d1gamma):
    """``cox_lpl_d1``'s twin, coxph.c:266-340 and 372-377 with ``deriv``
    1 or 2: :func:`_cox_lpl0_py`'s ``lpl``, ``g`` and ``H`` and the
    derivatives ``d1H`` (p, p, M) of ``H`` from the running ``d1gamma_p``,
    ``d1b_p`` and ``d1A_p``, each accumulated as one contracted
    multiply-add. Each unique time's ``d1H`` term is evaluated as clang
    contracts coxph.c:337-338 on arm64: the left product of each sum fused,
    the right one rounded as its addend, the rest chained."""
    n, p = X.shape
    M = d1gamma.shape[1]
    gamma = np.exp(eta)
    lpl = 0.0
    gamma_p = 0.0
    b_p = np.zeros(p)
    A_p = np.zeros((p, p))
    g = np.zeros(p)
    H = np.zeros((p, p))
    d1gamma_p = np.zeros(M)
    d1b_p = np.zeros((p, M))
    d1A_p = np.zeros((M, p, p))
    d1H = np.zeros((p, p, M))
    i = 0
    for j in range(nt):
        eta_sum = 0.0
        dr = 0.0
        while i < n and r[i] == j:
            gi = gamma[i]
            gamma_p += gi
            xi = X[i]
            d1i = d1gamma[i]
            if d[i] == 1:
                dr += 1.0
                eta_sum += eta[i]
                g += xi
            b_p = _rfma_vec(gi, xi, b_p)
            A_p = _rfma_vec((gi * xi)[:, None], xi[None, :], A_p)
            d1gamma_p += d1i
            d1b_p = _rfma_vec(d1i[None, :], xi[:, None], d1b_p)
            d1A_p = _rfma_vec(
                (d1i[:, None] * xi[None, :])[:, :, None], xi[None, None, :], d1A_p
            )
            i += 1
        lpl += _rfma(-dr, math.log(gamma_p), eta_sum)
        g = _rfma_vec(-(dr / gamma_p), b_p, g)
        H += -dr * A_p / gamma_p + dr * b_p[:, None] * b_p[None, :] / (
            gamma_p * gamma_p
        )
        xx0 = dr / gamma_p
        for m in range(M):
            xx = d1gamma_p[m] * xx0 / gamma_p
            xx1 = xx0 / gamma_p
            xx2 = xx1 * 2.0 * d1gamma_p[m] / gamma_p
            pin = _rfma_vec(
                d1b_p[:, m][:, None], b_p[None, :], b_p[:, None] * d1b_p[:, m][None, :]
            )
            v = _rfma_vec(xx1, pin, -(xx2 * b_p[:, None] * b_p[None, :]))
            v = _rfma_vec(xx, A_p, v)
            v = _rfma_vec(-xx0, d1A_p[m], v)
            d1H[:, :, m] += v
    _cox_sym_upper(H)
    _cox_sym_upper(np.moveaxis(d1H, 2, 0))
    return lpl, g, H, d1H


def _cox_d2h_py(X, d, r, nt, eta, d1gamma, d2gamma):
    """``cox_d2h``'s twin, coxph.c:266-368 with ``deriv = 3``: the second
    derivatives ``d2H`` (p, M(M+1)/2) of ``H``'s leading diagonal, from the
    running ``b_p``, ``A_p``'s and ``d1A_p``'s diagonals, ``d1b_p``,
    ``d2b_p`` and ``d2ldA_p``, each accumulated as one contracted
    multiply-add. Each unique time's term is evaluated as clang contracts
    coxph.c:351-362 on arm64."""
    n, p = X.shape
    M = d1gamma.shape[1]
    nhh = d2gamma.shape[1]
    gamma = np.exp(eta)
    gamma_p = 0.0
    b_p = np.zeros(p)
    adiag = np.zeros(p)
    d1gamma_p = np.zeros(M)
    d1b_p = np.zeros((p, M))
    d1adiag = np.zeros((p, M))
    d2gamma_p = np.zeros(nhh)
    d2b_p = np.zeros((p, nhh))
    d2lda_p = np.zeros((p, nhh))
    d2H = np.zeros((p, nhh))
    i = 0
    for j in range(nt):
        dr = 0.0
        while i < n and r[i] == j:
            gi = gamma[i]
            gamma_p += gi
            xi = X[i]
            d1i = d1gamma[i]
            d2i = d2gamma[i]
            if d[i] == 1:
                dr += 1.0
            b_p = _rfma_vec(gi, xi, b_p)
            adiag = _rfma_vec(gi * xi, xi, adiag)
            d1gamma_p += d1i
            d1b_p = _rfma_vec(d1i[None, :], xi[:, None], d1b_p)
            d1adiag = _rfma_vec(d1i[None, :] * xi[:, None], xi[:, None], d1adiag)
            d2gamma_p += d2i
            d2b_p = _rfma_vec(d2i[None, :], xi[:, None], d2b_p)
            d2lda_p = _rfma_vec(d2i[None, :] * xi[:, None], xi[:, None], d2lda_p)
            i += 1
        xx = dr / gamma_p
        xx0 = xx / gamma_p
        xx1 = xx0 / gamma_p
        xx2 = xx1 / gamma_p
        bl = b_p
        off = 0
        for m in range(M):
            xx3 = -2.0 * xx1 * d1gamma_p[m]
            for k in range(m, M):
                inner1 = _rfma_vec(adiag, d1gamma_p[k], (2.0 * d1b_p[:, k]) * bl)
                big5 = _rfma_vec(d1adiag[:, m], d1gamma_p[k], adiag * d2gamma_p[off])
                big5 = _rfma_vec(d2b_p[:, off], bl, big5)
                big5 = _rfma_vec(2.0 * d1b_p[:, k], d1b_p[:, m], big5)
                big5 = _rfma_vec(bl, d2b_p[:, off], big5)
                inner6 = _rfma_vec(
                    (2.0 * d1b_p[:, m]) * bl, d1gamma_p[k], (bl * bl) * d2gamma_p[off]
                )
                v = _rfma_vec(xx3, inner1, xx0 * big5)
                v = _rfma_vec(xx0 * d1gamma_p[m], d1adiag[:, k], v)
                v = _rfma_vec(-xx, d2lda_p[:, off], v)
                t5 = (((6.0 * xx2) * d1gamma_p[m]) * bl) * bl
                v = _rfma_vec(t5, d1gamma_p[k], v)
                v = _rfma_vec(-(2.0 * xx1), inner6, v)
                d2H[:, off] += v
                off += 1
    return d2H


def _coxlpl_c(eta, X, Xf, d, r, nt, deriv, d1b=None, d2b=None):
    """mgcv's ``coxlpl`` C kernel (src/coxph.c:141-394): the Cox log
    PARTIAL likelihood (Peto/Breslow tie handling) of one stratum's rows
    in decreasing time, and its coefficient- and smoothing-parameter
    derivatives, on what R's ``ll`` hands the C: ``eta`` the linear
    predictor, ``X`` the design C-contiguous and ``Xf`` the same rows
    column-major (for ``deriv`` 3 the eigenbasis design, with ``d1b`` and
    ``d2b`` in that basis), ``d`` the event codes, ``r`` each row's 0-based
    unique-time group and ``nt`` the number of groups. Returns ``l``; for
    ``deriv`` 0-2 also ``lb`` and ``lbb``, and for 1-2 ``d1H`` (p, p, M);
    for 3 ``d2H`` (p, M(M+1)/2) alone, since the C's ``l``, ``g`` and ``H``
    of that call, in the eigenbasis, go unread (gam.fit5 takes only
    ``trHid2H`` from it, gam.fit4.r:1282,1374).

    The products are the C's: ``d1eta = X %*% d1beta`` and ``d2eta``
    through ``mgcv_mmult``'s dgemm, ``d1gamma = d1eta*gamma`` and
    ``d2gamma = gamma*(d2eta + d1eta_j*d1eta_k)``, its inner multiply-add
    contracted (coxph.c:209-238). The risk-set sweep (coxph.c:266-368) is
    one pass back in time keeping running sums, with no (n, p, p[, M])
    temporaries.
    """
    from ._rblas import dgemm

    eta = np.ascontiguousarray(eta, dtype=float)
    X = np.ascontiguousarray(X, dtype=float)
    d = np.ascontiguousarray(d, dtype=np.int64)
    r = np.ascontiguousarray(r, dtype=np.int64)
    nt = int(nt)
    if deriv < 0:  # the many line-search l evals
        return {"l": float((_rs_cox_l or _cox_l_py)(eta, d, r, nt))}
    if deriv == 0:
        lpl, g, H = (_rs_cox_lpl0 or _cox_lpl0_py)(eta, X, d, r, nt)
        return {"l": float(lpl), "lb": np.asarray(g), "lbb": np.asarray(H)}
    gamma = np.exp(eta)
    if Xf is None:
        Xf = np.asfortranarray(X)
    d1eta = dgemm(1.0, Xf, np.asarray(d1b, float))
    d1gamma = np.ascontiguousarray(d1eta * gamma[:, None])
    if deriv <= 2:  # with the dH/drho matrices
        lpl, g, H, d1H = (_rs_cox_lpl_d1 or _cox_lpl_d1_py)(eta, X, d, r, nt, d1gamma)
        return {
            "l": float(lpl),
            "lb": np.asarray(g),
            "lbb": np.asarray(H),
            "d1H": np.asarray(d1H),
        }
    M = d1gamma.shape[1]
    d2eta = dgemm(1.0, Xf, np.asarray(d2b, float))
    pairs = [(a, b) for a in range(M) for b in range(a, M)]
    d2gamma = np.empty((eta.size, len(pairs)))
    for off, (a, b) in enumerate(pairs):
        d2gamma[:, off] = gamma * _rfma_vec(d1eta[:, a], d1eta[:, b], d2eta[:, off])
    d2H = (_rs_cox_d2h or _cox_d2h_py)(
        X, d, r, nt, eta, d1gamma, np.ascontiguousarray(d2gamma)
    )
    return {"d2H": np.asarray(d2H)}


def _coxlpl(
    eta,
    X,
    d,
    time,
    deriv,
    d1b=None,
    d2b=None,
    D=None,
    eigen=None,
    srt=None,
    Xf=None,
):
    """mgcv's ``coxlpl`` on one stratum in any row order: the rows sorted
    by :func:`_cox_sort` (``srt`` when the caller has it, with ``Xf`` its
    design column-major), then :func:`_coxlpl_c`; for ``deriv`` 3 the
    design first moves to the eigenbasis ``D`` and ``eigen`` give, as
    R's ``ll`` moves it, and ``trHid2H`` is ``colSums(d2H*d)``.
    """
    X = np.asarray(X, float)
    order, r, nt, Xc, dc = (
        _cox_sort(X, np.asarray(d, int), np.asarray(time, float))
        if srt is None
        else srt
    )
    eta = np.asarray(eta, float)
    eta = eta if order is None else eta[order]
    if Xf is None:
        Xf = np.asfortranarray(Xc)
    if deriv == 3:
        Xp, d1bp, d2bp, dvec = _coxlpl_eigenbasis(Xf, d1b, d2b, D, eigen)
        res = _coxlpl_c(eta, Xp, Xp, dc, r, nt, 3, d1bp, d2bp)
        res["trHid2H"] = r_colsums(res.pop("d2H") * dvec[:, None])
        return res
    return _coxlpl_c(eta, Xc, Xf, dc, r, nt, deriv, d1b)


def _coxpp(eta, X, d, r, nt):
    """mgcv's ``coxpp`` C kernel (src/coxph.c:61-137) on rows in decreasing
    time: ``r`` the 0-based unique-time group of each row (non-decreasing),
    ``d`` the event codes (``as.integer(wt)``, counted per group as the C
    counts them). Returns the cumulative hazard ``h``, its variance ``q``,
    the Kaplan-Meier hazard ``km`` and the ``a`` vectors, one row per unique
    time. ``gamma`` is ``exp(eta)``, or 1 when ``X`` has no columns; each
    ``b += X*gamma`` and ``a = a_next + b*x`` is one contracted multiply-add
    in the C's order, and ``q`` accumulates ``(dc/gamma_p)/gamma_p``."""
    eta = np.ascontiguousarray(eta, dtype=float)
    X = np.ascontiguousarray(X, dtype=float)
    d = np.ascontiguousarray(d, dtype=np.int64)
    r = np.ascontiguousarray(r, dtype=np.int64)
    n, p = X.shape
    nt = int(nt)
    if _rs_cox_pp is not None:
        h, q, km, a = _rs_cox_pp(eta, X, d, r, nt)
        return {
            "h": np.asarray(h),
            "q": np.asarray(q),
            "km": np.asarray(km),
            "a": np.asarray(a),
        }
    gamma = np.exp(eta) if p > 0 else np.ones(n)
    last = np.searchsorted(r, np.arange(nt), side="right") - 1
    gamma_p = np.cumsum(gamma)[last]
    gamma_np = (last + 1).astype(float)
    dc = np.zeros(nt, dtype=np.int64)
    np.add.at(dc, r, d)
    b = np.zeros((nt, p))
    bj = np.zeros(p)
    for i in range(n):
        bj = _rfma_vec(X[i], gamma[i], bj)
        b[r[i]] = bj
    x = dc / gamma_p
    h = np.cumsum(x[::-1])[::-1]
    km = np.cumsum((dc / gamma_np)[::-1])[::-1]
    x = x / gamma_p
    q = np.cumsum(x[::-1])[::-1]
    a = np.zeros((nt, p))
    if nt:
        a[nt - 1] = b[nt - 1] * x[nt - 1]
        for j in range(nt - 2, -1, -1):
            a[j] = _rfma_vec(b[j], x[j], a[j + 1])
    return {"h": h, "q": q, "km": km, "a": a}


def _cox_hazard(y, X, beta, wt, offset=0.0):
    """mgcv cox.ph's ``hazard`` (coxph.r:80-162) on rows in decreasing time
    (with strata, by decreasing stratum and then decreasing time): ``eta
    <- X %*% beta + offset`` and the ``coxpp`` pieces with ``d =
    as.integer(wt)``, per stratum when ``y`` is the two-column ``cbind(time,
    stratum)`` response. ``tr``, ``h``, ``q``, ``km`` and ``a`` run over
    the unique times of each stratum in turn, ``tr_strat`` naming each
    time's stratum. ``r`` is R's 0-based ``match(y, tr)``, which with
    strata indexes the stratum's own times; ``rg`` indexes each row's time
    in ``tr`` itself. Also returns ``eta`` and ``strat``, from which
    :func:`_cox_residual_matrices` forms ``hazard``'s ``Rs`` and ``Rc``."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    wt = np.asarray(wt, dtype=float)
    strat = None
    if y.ndim == 2:
        y, strat = y[:, 0], y[:, 1]
    n, p = X.shape
    if p:
        eta = r_matvec(np.asfortranarray(X), np.asarray(beta, dtype=float))
        eta = eta + np.broadcast_to(np.asarray(offset, dtype=float), (n,))
    else:
        eta = np.zeros(n)
    d = _r_as_integer(wt)
    if strat is None:
        tr = _r_unique(y)
        nt = tr.size
        r = _r_match(y, tr)
        out = _coxpp(eta, X, d, r, nt)
        out.update(tr=tr, nt=nt, r=r, rg=r, eta=eta, strat=None, tr_strat=None)
        return out
    levs = _r_unique(strat)
    trs = [_r_unique(y[strat == lev]) for lev in levs]
    tr = np.concatenate(trs)
    tr_strat = np.concatenate([np.full(t.size, lev) for lev, t in zip(levs, trs)])
    nt = tr.size
    h, q, km = np.zeros(nt), np.zeros(nt), np.zeros(nt)
    a = np.zeros((nt, p))
    r = np.zeros(n, dtype=np.int64)
    rg = np.zeros(n, dtype=np.int64)
    for lev in levs:
        ind = np.flatnonzero(strat == lev)
        trind = np.flatnonzero(tr_strat == lev)
        r0 = _r_match(y[ind], tr[trind])
        oo = _coxpp(eta[ind], X[ind], d[ind], r0, trind.size)
        h[trind], q[trind], km[trind] = oo["h"], oo["q"], oo["km"]
        a[trind] = oo["a"]
        r[ind] = r0
        rg[ind] = trind[r0]
    return {
        "tr": tr,
        "h": h,
        "q": q,
        "a": a,
        "nt": nt,
        "r": r,
        "rg": rg,
        "km": km,
        "eta": eta,
        "strat": strat,
        "tr_strat": tr_strat,
    }


def _cox_residual_block(X, gamma, wt, drift_guard):
    """One stratum of ``hazard``'s residual matrices (coxph.r:115-125,
    145-155): Schoenfeld ``(X - apply(gamma*X, 2, cumsum)/cumsum(gamma))
    *wt`` and score the reverse column cumulative sums of that, less the
    penalization drift ``drift[i]*R[1, ]``, ``drift`` the constant
    interpolation (``approx(rule = 2)``) of ``seq(1, 0, length =
    sum(wt != 0))`` at the rows with ``wt != 0``. With ``drift_guard`` (the
    stratified branch) a stratum without events keeps its sums; without it
    ``approx`` stops, as unstratified R does."""
    cg = r_cumsum(gamma[:, None] * X, axis=0)
    S = (X - cg / r_cumsum(gamma)[:, None]) * wt[:, None]
    R = r_cumsum(S[::-1], axis=0)[::-1]
    n = X.shape[0]
    x = np.flatnonzero(wt != 0) + 1
    m = x.size
    if m == 0:
        if drift_guard:
            return S, R
        raise ValueError("zero non-NA points")
    # seq.default(1, 0, length.out = m): c(from, from + seq_len(m - 2) *
    # (del/n1), to), each operation rounded as R's vector arithmetic rounds it
    if m == 1:
        dx = np.array([1.0])
    else:
        n1 = m - 1
        dx = np.concatenate([[1.0], 1.0 + np.arange(1, n1) * (-1.0 / n1), [0.0]])
    # approx(x, dx, xout = 1:n, method = "constant", rule = 2): dx at the
    # last x at or below each point, dx[1] below x[1]
    pos = np.maximum(np.searchsorted(x, np.arange(1, n + 1), side="right") - 1, 0)
    drift = dx[pos]
    return S, R - drift[:, None] * R[0, :][None, :]


def _cox_residual_matrices(X, eta, wt, strat=None):
    """The Schoenfeld and score residual matrices of mgcv cox.ph's
    ``hazard`` (coxph.r:115-125, 145-158), on rows in decreasing time (by
    stratum when ``strat`` is given) with ``eta`` the linear predictor:
    :func:`_cox_residual_block` over the whole fit, or over each stratum,
    with the Schoenfeld rows NA where ``wt == 0``. The cumulative sums are
    R's ``cumsum``."""
    X = np.asarray(X, dtype=float)
    if X.shape[1] == 0:
        return X.copy(), X.copy()
    wt = np.asarray(wt, dtype=float)
    gamma = r_exp(np.asarray(eta, dtype=float))
    if strat is None:
        S, R = _cox_residual_block(X, gamma, wt, drift_guard=False)
    else:
        S, R = X.copy(), X.copy()
        for lev in _r_unique(strat):
            ind = np.flatnonzero(strat == lev)
            S[ind], R[ind] = _cox_residual_block(
                X[ind], gamma[ind], wt[ind], drift_guard=True
            )
    S[wt == 0, :] = NA_REAL
    return S, R


def _coxpred(Xnew, tnew, beta, off, Vb, a, h, q, tr):
    """mgcv's ``coxpred`` C kernel (src/coxph.c:20-59): predicted survivor
    function and its s.e. for new ``(Xnew, tnew)`` given the fitted
    baseline-hazard pieces (``a``, ``h``, ``q``, unique times ``tr``).
    New data must arrive in DESCENDING time order (the interval pointer
    advances monotonically); the caller sorts and unsorts.

    Each row's ``eta += x*beta``, ``v = a - x*h`` and ``vVv += x*v`` is
    one contracted multiply-add as R's build compiles the C, accumulated in
    the C's order. ``x += v*Vb`` runs over contiguous memory, so clang
    vectorizes it: for ``p >= 8`` the first ``8 floor(p/8)`` products
    rounded and added in order, the rest fused. The rows are independent,
    so they run together."""
    Xnew = np.asarray(Xnew, float)
    n, p = Xnew.shape
    nt = tr.size
    beta = np.asarray(beta, float)
    Vb = np.asarray(Vb, float)
    ir = np.empty(n, dtype=int)
    k = 0
    for i in range(n):
        while k < nt and tnew[i] < tr[k]:
            k += 1
        ir[i] = k
    s = np.ones(n)
    se = np.zeros(n)
    rows = np.flatnonzero(ir < nt)
    if rows.size == 0:
        return s, se
    X = Xnew[rows]
    hi = np.asarray(h, float)[ir[rows]]
    eta = np.zeros(rows.size)
    for j in range(p):
        eta = _rfma_vec(X[:, j], beta[j], eta)
    v = _rfma_vec(-X, hi[:, None], np.asarray(a, float)[ir[rows]])
    exp_eta = np.exp(eta + np.asarray(off, float)[rows])
    s[rows] = np.exp(-hi * exp_eta)
    vVv = np.zeros(rows.size)
    nv = p // 8 * 8
    for c in range(p):
        x = np.zeros(rows.size)
        for r in range(nv):
            x = x + v[:, r] * Vb[r, c]
        for r in range(nv, p):
            x = _rfma_vec(v[:, r], Vb[r, c], x)
        vVv = _rfma_vec(x, v[:, c], vVv)
    with np.errstate(invalid="ignore"):
        se[rows] = exp_eta * s[rows] * np.sqrt(np.asarray(q, float)[ir[rows]] + vVv)
    return s, se


class cox_ph(GeneralFamily):
    """Cox proportional-hazards general family — mgcv ``cox.ph()``
    (coxph.r). A SINGLE linear predictor (``n_lp == 1``), the intercept
    dropped (the baseline hazard absorbs it), fit by partial likelihood
    over risk sets. The response is the event time, or for a stratified
    fit ``cbind(time, stratum)`` with a numeric stratum code, each stratum
    with its own baseline hazard; the prior ``weights`` are the censoring
    indicator (1 = event, 0 = censored).

    Unlike the gamlss families the likelihood is supplied directly by
    :func:`_coxlpl_c` (its own gradient/Hessian and smoothing-parameter
    derivatives), not through :func:`gamlss_gH`. ``ll`` reconstructs the
    raw penalized Hessian from gam.fit5's preconditioned Cholesky pieces
    (``fh``/``D``) at deriv 4 to match mgcv's own eigen-decomposition of
    ``Hp``.
    """

    name = "Cox PH"
    scale_known = True
    n_theta = 0
    n_lp = 1
    available_derivs = 2
    drop_intercept = True
    # a cbind(time, stratum) response arrives as R's two-column G$y
    cbind_response = True

    def __init__(self, link="identity"):
        if link != "identity":
            raise ValueError(
                f"{link!r} link not available for cox.ph family; the only "
                "available link is 'identity'"
            )
        super().__init__([IdentityLink()])
        self._fit_ctx = None
        self._cox_data = None
        self._ll_sort_ctx = None

    def _ll_sort(self, y, strat, X, wt, d):
        """The sort structure of this fit's rows, kept between ``ll`` calls:
        a fit evaluates ``ll`` many times on one response and one set of
        weights, and on each design array many times in a row. One block
        per stratum (one for an unstratified fit): its rows ``ind`` (None
        for all), :func:`_cox_sort` of them, and their design column-major
        (``Xf``, formed when first needed); also the whole design
        column-major and whether R's matprod takes its BLAS path on it. The
        time order is formed again only for a different response, strata or
        weights, the designs only for a different design array."""

        def same(a, b):
            if a is None or b is None:
                return a is b
            return a is b or np.array_equal(a, b)

        c = self._ll_sort_ctx
        if c is None or not (
            same(c["y"], y) and same(c["strat"], strat) and same(c["wt"], wt)
        ):
            inds = (
                [None]
                if strat is None
                else [np.flatnonzero(strat == lev) for lev in _r_unique(strat)]
            )
            blocks = [
                {
                    "ind": ind,
                    "srt": _cox_sort(X, d, y)
                    if ind is None
                    else _cox_sort(X[ind], d[ind], y[ind]),
                }
                for ind in inds
            ]
            c = self._ll_sort_ctx = {"blocks": blocks, "X": None, "fresh": True}
        c.update(y=y, strat=strat, wt=wt)
        if c["X"] is not X:
            fresh = c.pop("fresh", False)
            Xf = np.asfortranarray(X)
            for b in c["blocks"]:
                order, r, nt, Xc, dc = b["srt"]
                if not fresh:
                    Xi = X if b["ind"] is None else X[b["ind"]]
                    Xc = np.ascontiguousarray(Xi if order is None else Xi[order])
                    b["srt"] = (order, r, nt, Xc, dc)
                b["Xf"] = Xf if b["ind"] is None and order is None else None
            c.update(X=X, Xf=Xf, finite=not r_may_have_nan_or_inf(Xf))
        return c

    def ll(
        self,
        y,
        X,
        coef,
        wt,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
    ) -> dict:
        """mgcv cox.ph's ``ll`` (coxph.r:247-345): the log partial
        likelihood, summed over strata when ``y`` is the two-column
        ``cbind(time, stratum)`` response, on rows in decreasing time
        within each stratum. ``deriv`` 0 gives ``l``; 1 adds ``lb`` and
        ``lbb``; 2 adds ``d1H``, ``tr(fh dH/drho_i)`` for ``fh`` the
        inverse penalized Hessian and ``d1b`` the coefficient derivatives;
        3 adds ``d1H`` as the matrices ``dH/drho_i``; 4 gives ``trHid2H``,
        ``tr(Hp^-1 d2H/drho drho')``, from ``d2b`` and the
        eigen-decomposition ``fh`` gives (or that of ``Hp``, rank
        ``rank``) with ``D`` its preconditioning, and nothing else: R's
        ``l``, ``lb`` and ``lbb`` there are in the eigenbasis, and gam.fit5
        reads only ``trHid2H`` from that call."""
        y = np.asarray(y, float)
        X = np.asarray(X, float)
        coef = np.asarray(coef, float)
        wt = np.asarray(wt, float)
        strat = None
        if y.ndim == 2:
            y, strat = y[:, 0], y[:, 1]
        # as.integer(wt), as coxlpl receives it (coxph.r:302)
        d = _r_as_integer(wt)
        c = self._ll_sort(y, strat, X, wt, d)
        # mu <- X %*% coef + offset (coxph.r:274)
        mu = r_matvec(c["Xf"], coef, x_finite=c["finite"])
        if offset is not None and offset[0] is not None:
            mu = mu + np.broadcast_to(np.asarray(offset[0], float), (mu.size,))
        cderiv = deriv - 1
        d1bk, d2bk = d1b, None
        if cderiv > 2:
            # coxph.r:284-290: the eigen-decomposition gam.fit5 may supply,
            # or that of the preconditioned Hp with values past the rank
            # zeroed
            if isinstance(fh, dict):
                eigen = fh
            else:
                val, vec = r_eigen_sym(np.asarray(Hp, float))
                if rank < X.shape[1]:
                    val[rank:] = 0.0
                eigen = {"values": val, "vectors": vec}
            Xp, d1bk, d2bk, dvec = _coxlpl_eigenbasis(c["Xf"], d1b, d2b, D, eigen)
        M = 0 if d1b is None else np.shape(d1b)[1]
        lp = lb = lbb = d1Ho = d2Ho = None
        for j, b in enumerate(c["blocks"]):
            ind = b["ind"]
            order, r, nt, Xc, dc = b["srt"]
            eta = mu if ind is None else mu[ind]
            eta = eta if order is None else eta[order]
            Xj_f = None
            if cderiv > 2:
                Xj = Xp if ind is None else Xp[ind]
                Xj = Xj if order is None else Xj[order]
                Xc, Xj_f = np.ascontiguousarray(Xj), np.asfortranarray(Xj)
            elif cderiv >= 1:
                if b["Xf"] is None:
                    b["Xf"] = np.asfortranarray(Xc)
                Xj_f = b["Xf"]
            # cderiv <- if (deriv==1) 2 else deriv (coxph.r:299)
            oo = _coxlpl_c(
                eta, Xc, Xj_f, dc, r, nt, 2 if cderiv == 1 else cderiv, d1bk, d2bk
            )
            # lp <- oo$lp + lp, and likewise g and H (coxph.r:306-316)
            if cderiv <= 2:
                lp = oo["l"] if j == 0 else oo["l"] + lp
            if 0 <= cderiv <= 2:
                if j == 0:
                    lb, lbb = oo["lb"], oo["lbb"]
                else:
                    lb, lbb = oo["lb"] + lb, oo["lbb"] + lbb
            if cderiv == 1:
                # d1Ho[i] + sum(fh*matrix(d1H, p, p)), the sum column-major
                # (coxph.r:317-324)
                fh_ = np.asarray(fh, float)
                if j == 0:
                    d1Ho = np.zeros(M)
                for i in range(M):
                    d1Ho[i] = d1Ho[i] + float(
                        r_sum((fh_ * oo["d1H"][:, :, i]).ravel(order="F"))
                    )
            elif cderiv == 2:  # coxph.r:325-331
                mats = [oo["d1H"][:, :, i] for i in range(M)]
                d1Ho = mats if j == 0 else [m + o for m, o in zip(mats, d1Ho)]
            elif cderiv > 2:  # coxph.r:332-334
                d2Ho = oo["d2H"] if j == 0 else d2Ho + oo["d2H"]
        if cderiv < 0:
            return {"l": lp}
        if cderiv > 2:
            # trHid2H <- colSums(d2Ho*d) (coxph.r:336-340)
            return {"trHid2H": r_colsums(d2Ho * dvec[:, None])}
        out = {"l": lp, "lb": lb, "lbb": lbb}
        if cderiv in (1, 2):
            out["d1H"] = d1Ho
        return out

    def fit_row_order(self, y) -> np.ndarray:
        """The rows the fit runs on: preinitialize's ``y.order``
        (coxph.r:35-36), decreasing time with ties in data order, and for a
        matrix response with the stratum in its second column, decreasing
        stratum first."""
        y = np.asarray(y, float)
        if y.ndim == 2:
            return np.lexsort((-y[:, 0], -y[:, 1]))
        return np.argsort(-y, kind="stable")

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        # mgcv: start <- rep(0, ncol(x))  (coxph.r:76)
        return np.zeros(np.asarray(X, float).shape[1])

    def set_fit_context(self, *, X, coef, offset, X_fit=None, unrepara=None):
        """Stash what :meth:`postproc` needs beyond its arguments: the
        model matrix ``X`` and coefficients ``coef`` (original basis, data
        row order), the offset, the design ``X_fit`` the fit used and
        ``unrepara``, mgcv's ``Sl.initial.repara(Sl, ., inverse = TRUE, cov
        = FALSE, both.sides = FALSE)``, which cox.ph's postproc applies to
        the fit's design (coxph.r:51)."""
        self._fit_ctx = {
            "X": np.asarray(X, float),
            "coef": np.asarray(coef, float),
            "offset": offset,
            "X_fit": X_fit,
            "unrepara": unrepara,
        }

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """cox.ph postproc (coxph.r:48-72) on the rows in preinitialize's
        decreasing-time order (``y.order``): the baseline hazard and the
        residual matrices from ``hazard`` on the fit's design taken back to
        the original basis, the survivor function as the fitted values, and
        the null deviance from the no-covariate baseline survival, summed in
        that order. The fitted values and residual matrices come back in
        data order."""
        eps = float(np.finfo(float).eps)
        y = np.asarray(y, float)
        w = np.asarray(prior_weights, float)
        n = y.shape[0]
        lp = np.asarray(linear_predictors, float)
        lp = lp[:, 0] if lp.ndim == 2 else lp
        order = self.fit_row_order(y)
        ctx = self._fit_ctx
        if ctx is None:
            Xs, coef, off = np.zeros((n, 0)), np.zeros(0), 0.0
        else:
            if ctx["X_fit"] is not None and ctx["unrepara"] is not None:
                Xs = ctx["unrepara"](np.asarray(ctx["X_fit"], float)[order])
            else:
                Xs = ctx["X"][order]
            coef = ctx["coef"]
            off = 0.0 if ctx["offset"] is None else ctx["offset"]
            off = np.broadcast_to(np.asarray(off, float), (n,))[order]
        ys, ws = y[order], w[order]
        hz = _cox_hazard(ys, Xs, coef, ws, off)
        hz0 = _cox_hazard(ys, np.zeros((n, 0)), coef, ws)
        # each row's cumulative hazard at its own time in its own stratum:
        # R indexes h with r, which with strata counts the stratum's own
        # times, so every stratum after the first takes the first's hazard
        s0 = r_exp(-hz0["h"][hz0["rg"]])
        s0[s0 >= 1] = 1.0 - 2.0 * eps
        fit_s = r_exp(-hz["h"][hz["rg"]] * r_exp(lp[order]))
        with np.errstate(divide="ignore", invalid="ignore"):
            null_dev = 2.0 * float(
                r_sum(np.abs(ws + np.log(s0) + ws * np.log(-np.log(s0))))
            )
        fitted_v = np.empty(n)
        fitted_v[order] = fit_s
        hz.update(order=order, Xs=Xs, ws=ws)
        self._cox_data = hz
        self._ll_sort_ctx = None
        return {"fitted": fitted_v, "null_deviance": null_dev}

    def _residual_matrices(self):
        """``hazard``'s Schoenfeld and score residual matrices of the fit
        (``Rs``, ``Rc``), in data order; formed on first use from the
        sorted design and linear predictor postproc keeps."""
        cd = self._cox_data
        if "Rs" not in cd:
            Rs, Rc = _cox_residual_matrices(cd["Xs"], cd["eta"], cd["ws"], cd["strat"])
            for k, v in (("Rs", Rs), ("Rc", Rc)):
                m = np.empty_like(v)
                m[cd["order"]] = v
                cd[k] = m
        return cd["Rs"], cd["Rc"]

    def residuals(
        self, y, fitted, type: str = "deviance", prior_weights=None, model=None
    ):
        """cox.ph residuals (coxph.r:165-196). ``fitted`` is the (n,)
        survivor function and ``prior_weights`` the event indicator, as the
        engine passes them. ``"martingale"`` is ``w + log(fitted)`` and
        ``"deviance"`` its signed square-root deviance (NaN, with R's
        warning, where the deviance is negative). ``"score"`` and
        ``"schoenfeld"`` are the fit's residual matrices, one column per
        coefficient (``model`` supplies the fit): Schoenfeld NA at censored
        rows; score with the parametric columns scaled by their standard
        errors and each smooth's columns multiplied by ``t(chol(Vp))`` of
        its block, so that each term's columns have identity covariance.
        The columns of term ``k`` are R's ``attr(res, "term")[[k]]``: the
        parametric coefficients, then each smooth's."""
        type = match_arg(type, ("deviance", "martingale", "score", "schoenfeld"))
        if type in ("score", "schoenfeld"):
            if model is None or self._cox_data is None:
                raise ValueError(f"cox.ph {type} residuals need the fitted model")
            names = list(model.column_names)
            Rs, Rc = self._residual_matrices()
            if type == "schoenfeld":
                return pl.DataFrame(dict(zip(names, Rs.T)))
            res = np.array(Rc, dtype=float)
            Vp = np.asarray(model.Vp, float)
            ii = np.asarray(model._param_idx, dtype=int)
            if ii.size:
                sd = np.sqrt(np.diag(Vp)[ii])
                res[:, ii] = res[:, ii] * sd[None, :]
            for a, b in model._block_col_ranges:
                R = r_chol(Vp[a:b, a:b])
                res[:, a:b] = r_matprod(res[:, a:b], R.T)
            return pl.DataFrame(dict(zip(names, res.T)))
        w = np.asarray(prior_weights, float)
        log_s = np.log(np.asarray(fitted, float))
        res = w + log_s  # martingale residuals
        if type == "martingale":
            return res
        log_s = np.minimum(log_s, -1e-50)
        dev = -2.0 * (res + w * np.log(-log_s))
        if np.any(dev < 0):
            warnings.warn("NaNs produced", stacklevel=2)
        with np.errstate(invalid="ignore"):
            return np.sign(res) * np.sqrt(dev)

    def predict(self, *, se, y, X, beta, off, Vb, lpi, eta=None):
        """cox.ph survivor-function prediction (coxph.r:199-245) at the NEW
        event times ``y`` (predict.gam supplies them for cox.ph), or for a
        stratified fit at ``cbind(time, stratum)``, each row from its
        stratum's baseline hazard. Rows go to ``coxpred`` in decreasing time
        (by decreasing stratum first), their offsets with them. Returns
        survival probabilities (and their s.e.)."""
        if self._cox_data is None:
            raise RuntimeError("cox.ph predict needs a fitted model")
        if y is None:
            raise ValueError(
                "cox.ph response-scale prediction needs the event time "
                "column in newdata"
            )
        cd = self._cox_data
        t = np.asarray(y, float)
        strat = None
        if t.ndim == 2:
            t, strat = t[:, 0], t[:, 1]
            if cd["strat"] is None:
                raise ValueError("something wrong with stratified prediction")
            # order(strat, y, decreasing = TRUE)
            order = np.lexsort((-t, -strat))
            strat = strat[order]
        else:
            order = np.argsort(-t, kind="stable")
        if np.isnan(t).any():
            raise ValueError("NA times supplied for cox.ph prediction")
        X = np.asarray(X, float)
        n = X.shape[0]
        if isinstance(off, (list, tuple)):  # per-LP list (n_lp == 1)
            off = off[0]
        off = np.zeros(n) if off is None else np.asarray(off, float)
        off = np.broadcast_to(off, (n,))[order]
        Xs, ts = X[order], t[order]
        beta = np.asarray(beta, float)
        Vb = np.asarray(Vb, float)
        if strat is None:
            s_o, se_o = _coxpred(
                Xs, ts, beta, off, Vb, cd["a"], cd["h"], cd["q"], cd["tr"]
            )
        else:
            s_o, se_o = np.zeros(n), np.zeros(n)
            for lev in _r_unique(strat):
                ind = np.flatnonzero(strat == lev)
                trind = np.flatnonzero(cd["tr_strat"] == lev)
                s_o[ind], se_o[ind] = _coxpred(
                    Xs[ind],
                    ts[ind],
                    beta,
                    off[ind],
                    Vb,
                    cd["a"][trind],
                    cd["h"][trind],
                    cd["q"][trind],
                    cd["tr"][trind],
                )
        s, sef = np.zeros(n), np.zeros(n)
        s[order] = s_o
        sef[order] = se_o
        return {"fit": s, "se_fit": sef if se else None}

    def __repr__(self):
        return "cox_ph(link='identity')"


# --- zero-inflated Poisson (ziplss, gamlss.r:1455-1939) --------------------
# Robustified scalar helpers behind the ziplss likelihood: l1ee/lee1 evaluate
# log(1-e^{-e^x}) / log(e^{e^x}-1) accurately into the tails; ldg/lde give the
# y>0 log-likelihood derivatives w.r.t. gamma = log(Poisson mean) and the
# presence linear predictor eta.


def _l1ee(x):
    """``log(1 - exp(-exp(x)))`` (mgcv l1ee, gamlss.r:1483-1492)."""
    x = np.asarray(x, dtype=float)
    eps = np.finfo(float).eps
    xmax = np.finfo(float).max
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ex = r_exp(x)
        l = np.log(1.0 - r_exp(-ex))
        ind = x < np.log(eps) / 3.0
        exi = ex[ind]
        l[ind] = np.log(exi - exi**2 / 2.0 + _rpow_int(exi, 3) / 6.0)
        ind = x < -np.log(xmax)
        l[ind] = x[ind]
    return l


def _lee1(x):
    """``log(exp(exp(x)) - 1)`` (mgcv lee1, gamlss.r:1494-1505)."""
    x = np.asarray(x, dtype=float)
    eps = np.finfo(float).eps
    xmax = np.finfo(float).max
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ex = r_exp(x)
        l = np.log(r_exp(ex) - 1.0)
        ind = x < np.log(eps) / 3.0
        exi = ex[ind]
        l[ind] = np.log(exi + exi**2 / 2.0 + _rpow_int(exi, 3) / 6.0)
        ind = x < -np.log(xmax)
        l[ind] = x[ind]
        ind = x > np.log(np.log(xmax))
        l[ind] = ex[ind]
    return l


def _ldg(g, deriv=4):
    """Derivatives of the y>0 ziplss log-lik w.r.t. gamma = log(Poisson
    mean), robustified in both tails (mgcv ldg, gamlss.r:1507-1550).
    Returns ``(l1, l2, l3, l4)`` with l3/l4 = ``None`` below the requested
    order."""
    g = np.asarray(g, dtype=float)
    eps = np.finfo(float).eps
    xmax = np.finfo(float).max
    lo = np.log(eps) / 3.0

    def alpha(gg):
        a = gg.copy()
        m = gg > lo
        eg = r_exp(gg)
        a[m] = eg[m] / (1.0 - r_exp(-eg[m]))
        nm = ~m
        a[nm] = 1.0 + eg[nm] / 2.0 + eg[nm] ** 2 / 12.0
        return a

    with np.errstate(over="ignore", invalid="ignore"):
        ind = g < lo
        ghi = np.log(np.log(xmax)) + 1.0
        ii = g > ghi
        a = alpha(g)
        eg = r_exp(g)
        l2 = a * (a - eg - 1.0)
        egi = eg[ind]
        b = egi * (1.0 + egi / 6.0) / 2.0
        l2[ind] = a[ind] * (b - egi)
        l2[ii] = -r_exp(g[ii])
        l3 = l4 = None
        if deriv > 1:
            l3 = a * (a * (-2.0 * a + 3.0 * (eg + 1.0)) - 3.0 * eg - eg**2 - 1.0)
            l3[ind] = a[ind] * (-b - 2.0 * b**2 + 3.0 * b * egi - egi**2)
            l3[ii] = -r_exp(g[ii])
        if deriv > 2:
            l4 = a * (
                6.0 * _rpow_int(a, 3)
                - 12.0 * (eg + 1.0) * a**2
                + 4.0 * eg * a
                + 7.0 * (eg + 1.0) ** 2 * a
                - (4.0 + 3.0 * eg) * eg
                - _rpow_int(eg + 1.0, 3)
            )
            l4[ind] = a[ind] * (
                6.0 * b * (3.0 + 3.0 * b + b**2)
                - 12.0 * egi * (1.0 + 2.0 * b + b**2)
                - 12.0 * b * (2.0 - b)
                + 4.0 * egi * (1.0 + b)
                + 7.0 * (egi**2 + 2.0 * egi + b * egi**2 + 2.0 * b * egi + b)
                - (4.0 + 3.0 * egi) * egi
                - egi * (3.0 + 3.0 * egi + egi**2)
            )
            l4[ii] = -r_exp(g[ii])
        l1 = -a
        # final overflow guard: above log(xmax)/5 every order saturates to
        # -exp of that threshold (mgcv gamlss.r:1544-1548).
        ghi2 = np.log(xmax) / 5.0
        ii2 = g > ghi2
        if np.any(ii2):
            clamp = -r_exp(ghi2)
            l1[ii2] = clamp
            l2[ii2] = clamp
            if l3 is not None:
                l3[ii2] = clamp
            if l4 is not None:
                l4[ii2] = clamp
    return l1, l2, l3, l4


def _lde(eta, deriv=4):
    """Derivatives of the y>0 ziplss presence log-lik ``log(1-e^{-e^eta})``
    w.r.t. eta, robustified (mgcv lde, gamlss.r:1552-1583)."""
    eta = np.asarray(eta, dtype=float)
    eps = np.finfo(float).eps
    xmax = np.finfo(float).max
    lo = np.log(eps) / 3.0
    lxmax = np.log(xmax)
    with np.errstate(over="ignore", invalid="ignore"):
        ind = eta < lo
        ii = eta > lxmax
        et = r_exp(eta)
        l1 = et.copy()
        eti = et[ind]
        nm = ~ind
        l1[nm] = et[nm] / (r_exp(et[nm]) - 1.0)
        b = -eti * (1.0 + eti / 6.0) / 2.0
        l1[ind] = 1.0 + b
        l1[ii] = 0.0
        l2 = l1 * ((1.0 - et) - l1)
        l2[ind] = -b * (1.0 + eti + b) - eti
        l2[ii] = 0.0
        l3 = l4 = None
        if deriv > 1:
            ii2 = eta > lxmax / 2.0
            l3 = l1 * ((1.0 - et) ** 2 - et - 3.0 * (1.0 - et) * l1 + 2.0 * l1**2)
            l3[ind] = l1[ind] * (
                -3.0 * eti + eti**2 - 3.0 * (-eti + b - eti * b) + 2.0 * b * (2.0 + b)
            )
            l3[ii2] = 0.0
        if deriv > 2:
            ii3 = eta > lxmax / 3.0
            l4 = l1 * (
                (3.0 * et - 4.0) * et
                + 4.0 * et * l1
                + _rpow_int(1.0 - et, 3)
                - 7.0 * (1.0 - et) ** 2 * l1
                + 12.0 * (1.0 - et) * l1**2
                - 6.0 * _rpow_int(l1, 3)
            )
            l4[ii3] = 0.0
            l4[ind] = l1[ind] * (
                4.0 * l1[ind] * eti
                - _rpow_int(eti, 3)
                - b
                - 7.0 * b * eti**2
                - eti**2
                - 5.0 * eti
                - 10.0 * b * eti
                - 12.0 * eti * b**2
                - 6.0 * b**2
                - 6.0 * _rpow_int(b, 3)
            )
    return l1, l2, l3, l4


def _zipll(y, g, eta, deriv=0):
    """Zero-inflated Poisson log-likelihood and its derivatives w.r.t.
    gamma = log(Poisson mean) (=``g``) and the presence LP ``eta``, where
    1-p = exp(-exp(eta)), lambda = exp(g) (mgcv zipll, gamlss.r:1586-1640).
    Packed columns follow mgcv: l1 (g, e); l2 (gg, ge, ee); l3 (ggg, gge,
    gee, eee); l4 (gggg, ggge, ggee, geee, eeee). The expected Hessian
    ``El2`` (cols gg, ge, ee) is consumed by the single-formula ``ziP``
    family's ``EDmu2`` (Fisher weight); the ``ziplss`` ``ll`` hook ignores
    it (it uses the observed ``l2``)."""
    y = np.asarray(y, dtype=float)
    g = np.asarray(g, dtype=float)
    eta = np.asarray(eta, dtype=float)
    n = y.shape[0]
    zind = y == 0
    nz = ~zind
    yp = y[nz]
    with np.errstate(over="ignore", invalid="ignore"):
        et = r_exp(eta)
        l = et.copy()
        l[zind] = -et[zind]
        l[nz] = _l1ee(eta[nz]) + yp * g[nz] - _lee1(g[nz]) - _r_lgamma(yp + 1.0)
    ret = {"l": l}
    if not deriv:
        return ret
    le = _lde(eta, deriv)
    lg = _ldg(g, deriv)
    l1 = np.zeros((n, 2))
    l1[nz, 0] = yp + lg[0][nz]  # l_gamma, y>0
    l1[zind, 1] = l[zind]  # l_eta, y==0 (all e-derivs = -exp(eta))
    l1[nz, 1] = le[0][nz]  # l_eta, y>0
    l2 = np.zeros((n, 3))  # order gg, ge, ee
    l2[nz, 0] = lg[1][nz]
    l2[nz, 2] = le[1][nz]
    l2[zind, 2] = l[zind]
    # Expected Hessian (mgcv El2, gamlss.r:1620-1621): E[l_gg] = p·lg2,
    # E[l_ee] = −(1−p)·e^eta + p·le2 (cols gg, ge≡0, ee). p = 1 − e^{−e^eta}.
    with np.errstate(over="ignore", invalid="ignore"):
        p = 1.0 - r_exp(-et)
        El2 = np.zeros((n, 3))
        El2[:, 0] = p * lg[1]
        El2[:, 2] = -(1.0 - p) * et + p * le[1]
    ret["l1"] = l1
    ret["l2"] = l2
    ret["El2"] = El2
    if deriv > 1:  # order ggg, gge, gee, eee
        l3 = np.zeros((n, 4))
        l3[nz, 0] = lg[2][nz]
        l3[nz, 3] = le[2][nz]
        l3[zind, 3] = l[zind]
        ret["l3"] = l3
    if deriv > 3:  # order gggg, ggge, ggee, geee, eeee
        l4 = np.zeros((n, 5))
        l4[nz, 0] = lg[3][nz]
        l4[nz, 4] = le[3][nz]
        l4[zind, 4] = l[zind]
        ret["l4"] = l4
    return ret


# lambda maximizing the zero-truncated Poisson likelihood for y=2..17
# (mgcv ziplss residuals/postproc, gamlss.r:1670-1672); above y=17 the
# maximizer is essentially y, and y<2 contributes 0.
_ZIPLSS_GLO = np.array(
    [
        1.593624,
        2.821439,
        3.920690,
        4.965114,
        5.984901,
        6.993576,
        7.997309,
        8.998888,
        9.999546,
        10.999816,
        11.999926,
        12.999971,
        13.999988,
        14.999995,
        15.999998,
        16.999999,
    ]
)


def _ziplss_ls(y):
    """ziplss saturated (per-datum max) log-likelihood (gamlss.r:1665-1678
    / 1772-1785): the maximizing lambda is tabulated for 2≤y≤17, ≈y above,
    and y<2 contributes 0 (the zero-truncated Poisson is degenerate there).
    Evaluated at presence eta=1e10 (always present)."""
    y = np.asarray(y, dtype=float)
    l = y.copy()
    l[y < 2] = 0.0
    g = y.copy()
    ind = (y > 1) & (y < 18)
    g[ind] = _ZIPLSS_GLO[y[ind].astype(int) - 2]
    ind2 = y > 1
    l[ind2] = _zipll(y[ind2], np.log(g[ind2]), np.full(int(ind2.sum()), 1e10))["l"]
    return l


class ziplss(GeneralFamily):
    """Zero-inflated Poisson location-scale general family — mgcv
    ``ziplss()`` (gamlss.r:1643-1939). Two identity-linked linear
    predictors: LP1 is gamma = log(Poisson mean) given presence
    (lambda = e^{η₁}); LP2 sets the probability of presence through
    1 − p = exp(−exp(η₂)). The response is non-negative integer counts.

        log f = −e^{η₂}                                       (y = 0)
        log f = log(1−e^{−e^{η₂}}) + y·η₁ − log(e^{e^{η₁}}−1) − log y!  (y > 0)

    ``available_derivs = 2``: full Newton. Like mgcv's other general
    families the likelihood ignores prior weights (gamlss.r:1814 — ``wt``
    unread); they enter neither the deviance nor the null deviance here.
    The fitted matrix stays (gamma, presence-eta) — ziplss does not rewrite
    it in :meth:`postproc`.
    """

    name = "ziplss"
    has_sandwich = True
    scale_known = True
    n_theta = 0
    n_lp = 2
    available_derivs = 2

    def __init__(self, link: tuple[str, str] = ("identity", "identity")):
        la, lb = link
        if la != "identity" or lb != "identity":
            raise ValueError(
                'only the "identity" link is available for both parameters of ziplss'
            )
        self.tri = trind_generator(2)
        super().__init__([IdentityLink(), IdentityLink()])

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        eta = _r_xb(X[:, jj[0]], coef[jj[0]])
        eta1 = _r_xb(X[:, jj[1]], coef[jj[1]])
        if offset is not None:
            if offset[0] is not None:
                eta = eta + offset[0]
            if len(offset) > 1 and offset[1] is not None:
                eta1 = eta1 + offset[1]
        lam = self.links[0].linkinv(eta)  # gamma = log Poisson mean
        p = self.links[1].linkinv(eta1)  # presence LP
        zl = _zipll(y, lam, p, deriv)
        wt = np.ones(y.shape[0]) if wt is None else np.asarray(wt, dtype=float).ravel()
        ret: dict = {"l": r_sum(wt * zl["l"]), "l0": zl["l"]}
        if deriv == 0:
            return ret
        ig1 = np.column_stack([self.links[0].mu_eta(eta), self.links[1].mu_eta(eta1)])
        g2 = np.column_stack([self.links[0].d2link(lam), self.links[1].d2link(p)])
        g3 = g4 = None
        if deriv > 1:
            g3 = np.column_stack([self.links[0].d3link(lam), self.links[1].d3link(p)])
        if deriv > 3:
            g4 = np.column_stack([self.links[0].d4link(lam), self.links[1].d4link(p)])
        tri = self.tri
        l1, l2, l3, l4 = self._apply_prior_weights(
            wt, zl["l1"], zl["l2"], zl.get("l3"), zl.get("l4")
        )
        de = gamlss_etamu(
            l1, l2, l3, l4, ig1, g2, g3, g4, tri["i2"], tri["i3"], tri["i4"], deriv - 1
        )
        gh = gamlss_gH(
            X,
            jj,
            de["l1"],
            de["l2"],
            tri["i2"],
            l3=de["l3"],
            i3=tri["i3"],
            l4=de["l4"],
            i4=tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=deriv - 1,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """ziplss ``initialize`` (gamlss.r:1882-1929): regress the binarized
        response on LP2's columns (the presence model), down-weight the
        zeros whose fitted presence < 0.5, then regress
        ``log(|y| + 0.2·(y==0))`` on LP1's columns under those weights.
        Validates integer, non-binary counts. mgcv's ziplss initialize
        ignores ``offset`` — so does this. ``E``/``use_unscaled`` as in
        :meth:`gaulss.initialize_coef`."""
        y = np.asarray(y, dtype=float)
        if not np.allclose(y, np.round(y)):
            raise ValueError("non-integer response values are not allowed with ziplss")
        if y.min() == 0 and y.max() == 1:
            raise ValueError("using ziplss for binary data makes no sense")
        X = np.asarray(X, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        p = X.shape[1]
        n = X.shape[0]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(xx, cols, target):
            return _init_reg(xx, E[:, cols], target, use_unscaled)

        yt = (y != 0).astype(float)
        b2 = _reg(X[:, jj[1]], jj[1], yt)
        start[jj[1]] = b2
        pres = _lp_eta(X[:, jj[1]], b2)
        w = np.ones(n)
        w[(y == 0) & (pres < 0.5)] = 0.1
        yt2 = self.links[0].link(np.log(np.abs(y) + (y == 0) * 0.2)) * w
        x1 = w[:, None] * X[:, jj[0]]
        start[jj[0]] = _reg(x1, jj[0], yt2)
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """ziplss postproc (gamlss.r:1769-1807): null deviance from a
        two-parameter null model — the zero/non-zero part ``fp`` maximized
        over p and the y>0 Poisson part ``flam`` maximized over lambda by
        R's 1-D ``optimize`` (Brent), reproduced via :func:`_brent_fmin`.
        No fitted rewrite."""
        y = np.asarray(y, dtype=float)
        nz = int(np.sum(y == 0))
        npos = int(np.sum(y > 0))
        eps_h = np.sqrt(np.finfo(float).eps)

        def fp(pp):
            l1p = np.log(1.0 - pp) if pp > eps_h else -pp - pp * pp / 2.0
            return l1p * nz + np.log(pp) * npos

        ypos = y[y > 0]

        def flam(lam):
            return float(
                r_sum(
                    ypos * np.log(lam)
                    - np.log(r_exp(lam) - 1.0)
                    - _r_lgamma(ypos + 1.0)
                )
            )

        tol = np.finfo(float).eps ** 0.25  # R optimize() default
        _, neg1 = _brent_fmin(lambda v: -fp(v), 1e-60, 1.0 - 1e-10, tol)
        my = float(np.mean(ypos))
        _, neg2 = _brent_fmin(lambda v: -flam(v), my / 2.0, my * 2.0, tol)
        lnull = -neg1 - neg2
        nd = 2.0 * (float(r_sum(_ziplss_ls(y))) - lnull)
        return {"null_deviance": nd}

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """ziplss residuals (gamlss.r:1664-1696): response = y − E(y) with
        E(y) = p·λ/(1−e^{−λ}) (→ p as λ→0); deviance =
        sign(y−E(y))·√(2(ls−ll̂)). ``fitted`` is the (n, 2) matrix
        (gamma, presence-eta). Only ``deviance``/``response`` (mgcv's two
        types)."""
        type = match_arg(type, ("deviance", "response"))
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            p = 1.0 - r_exp(-r_exp(fitted[:, 1]))
            lam = r_exp(fitted[:, 0])
            ind = lam > np.sqrt(np.finfo(float).eps)
            ey = p.copy()
            ey[ind] = p[ind] * lam[ind] / (1.0 - r_exp(-lam[ind]))
        rsd = y - ey
        if type == "response":
            return rsd
        d = np.maximum(
            0.0, 2.0 * (_ziplss_ls(y) - _zipll(y, fitted[:, 0], fitted[:, 1])["l"])
        )
        return np.sqrt(d) * np.sign(rsd)

    def rd(self, rng, mu, wt, scale):
        """ziplss rd (gamlss.r:1747-1767): draw presence ~ Bernoulli(p),
        then a zero-truncated Poisson(λ) for the present rows by inverse
        CDF. ``mu`` is the (n, 2) fitted matrix (gamma, presence-eta)."""
        from scipy.stats import poisson as _poisson

        mu = np.asarray(mu, dtype=float)
        gamma = mu[:, 0]
        eta = mu[:, 1]
        n = gamma.shape[0]
        lam = r_exp(gamma)
        p = 1.0 - r_exp(-r_exp(eta))
        y = np.zeros(n)
        ind = p > rng.uniform(0.0, 1.0, n)
        m = int(np.sum(ind))
        if m:
            lo = r_exp(-lam[ind])  # dpois(0, lambda)
            u = rng.uniform(lo, 1.0, m)
            one_eps = 1.0 - np.finfo(float).eps ** 0.75
            u[u > one_eps] = one_eps
            y[ind] = _poisson.ppf(u, lam[ind])
        return y

    def predict(
        self,
        *,
        se: bool = False,
        eta=None,
        y=None,
        X=None,
        beta=None,
        off=None,
        Vb=None,
        lpi=None,
    ) -> dict:
        """ziplss ``family$predict`` (gamlss.r:1698-1744): response-scale
        fit E(y) = p·μ with μ the zero-truncated Poisson mean (→ 1 as
        λ→0). Returns a single ``fit`` column (mgcv emits one column for
        ziplss, not n_lp). With ``se`` a delta-method SE; mgcv reuses
        gamma's variance for the eta term ``v.e`` (gamlss.r:1718 — a
        copy-paste of the line above), reproduced bug-for-bug so the SE
        matches ``predict.gam``."""
        if eta is None:
            X = np.asarray(X, dtype=float)
            beta = np.asarray(beta, dtype=float)
            c1 = np.asarray(lpi[0], dtype=int)
            c2 = np.asarray(lpi[1], dtype=int)
            X1 = X[:, c1]
            X2 = X[:, c2]
            o1 = None if off is None else off[0]
            o2 = None if off is None or len(off) < 2 else off[1]
            gamma = r_matvec(X1, beta[c1]) + (0.0 if o1 is None else o1)
            eta_p = r_matvec(X2, beta[c2]) + (0.0 if o2 is None else o2)
            if se:
                v_g = _lp_var(X1, Vb[np.ix_(c1, c1)], X1)
                v_e = v_g  # mgcv copy-paste (gamlss.r:1718 reuses X1/lpi1)
                v_eg = _lp_var(X1, Vb[np.ix_(c1, c2)], X2)
        else:
            eta = np.asarray(eta, dtype=float)
            se = False
            gamma = eta[:, 0]
            eta_p = eta[:, 1]
        with np.errstate(over="ignore", invalid="ignore"):
            et = r_exp(eta_p)
            p = 1.0 - r_exp(-et)
            lam = r_exp(gamma)
            mu = np.where(
                gamma < np.log(np.finfo(float).eps) / 2.0,
                1.0,
                lam / (1.0 - r_exp(-lam)),
            )
            ey = p * mu
        if not se:
            return {"fit": ey}
        with np.errstate(over="ignore", invalid="ignore"):
            df_de = (
                np.where(
                    eta_p < np.log(np.finfo(float).max) / 2.0, r_exp(-et) * et, 0.0
                )
                * mu
            )
            df_dg = ((lam + 1.0) * mu - mu**2) * p
            se_fit = np.sqrt(
                df_dg**2 * v_g + df_de**2 * v_e + 2.0 * df_de * df_dg * v_eg
            )
        return {"fit": ey, "se_fit": se_fit}

    def __repr__(self):
        return "ziplss(link=('identity', 'identity'))"


# --- multinomial logistic (multinom, gamlss.r:1107-1411) -------------------


def _multinom_derivs(y, eta, tri, deriv):
    """Dense l0..l4 log-likelihood derivatives for the multinomial logistic
    model (mgcv multinom ll, gamlss.r:1246-1330). ``eta`` is the (n, K)
    matrix of the K real linear predictors (category 0 is the reference,
    η₀ ≡ 0); ``y`` integer classes 0..K. The packed l1..l4 arrays follow
    mgcv exactly (NO remap — every column dense) and feed gamlss_gH with no
    etamu transform (the links are identity, so ∂/∂η ≡ ∂/∂μ)."""
    y = np.round(np.asarray(y, dtype=float)).astype(int)
    eta = np.asarray(eta, dtype=float)
    n, K = eta.shape
    ee = r_exp(eta)  # (n, K) = exp of the real LPs
    beta = 1.0 + r_rowsums(ee)  # normalizer 1 + Σ exp(η_j)
    alpha = np.log(beta)
    eta_full = np.column_stack([np.ones(n), eta])
    l0 = eta_full[np.arange(n), y] - alpha
    out = {"l0": l0, "l": r_sum(l0)}
    if not deriv:
        return out
    i2 = tri["i2"]
    i3 = tri["i3"]
    b2 = beta * beta
    alpha1 = ee / beta[:, None]  # ee_i / beta
    l2 = np.zeros((n, K * (K + 1) // 2))
    for i in range(K):
        for j in range(i, K):
            col = i2[i, j]
            if i == j:
                l2[:, col] = -alpha1[:, i] + ee[:, i] ** 2 / b2
            else:
                l2[:, col] = ee[:, i] * ee[:, j] / b2
    l1 = np.zeros((n, K))
    for i in range(K):
        l1[:, i] = (y == i + 1).astype(float) - alpha1[:, i]
    out["l1"] = l1
    out["l2"] = l2
    if deriv > 1:  # third derivatives (packed i<=j<=k)
        b3 = b2 * beta
        l3 = np.zeros((n, int(i3.max()) + 1))
        for i in range(K):
            for j in range(i, K):
                for k in range(j, K):
                    col = i3[i, j, k]
                    eijk = ee[:, i] * ee[:, j] * ee[:, k]
                    if i == j == k:
                        l3[:, col] = (
                            l2[:, i2[i, i]]
                            + 2.0 * ee[:, i] ** 2 / b2
                            - 2.0 * _rpow_int(ee[:, i], 3) / b3
                        )
                    elif i != j and j != k and i != k:
                        l3[:, col] = -2.0 * eijk / b3
                    else:  # two equal, one different
                        kk = k if i == j else j
                        l3[:, col] = l2[:, i2[i, kk]] - 2.0 * eijk / b3
        out["l3"] = l3
    if deriv > 3:  # fourth derivs (packed i<=j<=k<=l)
        i4 = tri["i4"]
        b3 = b2 * beta
        b4 = b3 * beta
        l3 = out["l3"]
        l4 = np.zeros((n, int(i4.max()) + 1))
        for i in range(K):
            for j in range(i, K):
                for k in range(j, K):
                    for m in range(k, K):
                        col = i4[i, j, k, m]
                        # R's 6*ee[,i]*ee[,j]*ee[,k]*ee[,l]: the 6 first
                        e6 = 6.0 * ee[:, i] * ee[:, j] * ee[:, k] * ee[:, m]
                        uni = np.unique([i, j, k, m])  # sorted (= 1st-seen)
                        nun = uni.size
                        if nun == 1:
                            l4[:, col] = (
                                l3[:, i3[i, i, i]]
                                + 4.0 * ee[:, i] ** 2 / b2
                                - 10.0 * _rpow_int(ee[:, i], 3) / b3
                                + 6.0 * _rpow_int(ee[:, i], 4) / b4
                            )
                        elif nun == 4:
                            l4[:, col] = e6 / b4
                        elif nun == 3:
                            l4[:, col] = l3[:, i3[uni[0], uni[1], uni[2]]] + e6 / b4
                        else:  # nun == 2: split 2+2 or 3+1
                            cnt0 = int(np.sum(np.array([i, j, k, m]) == uni[0]))
                            if cnt0 == 2:
                                l4[:, col] = (
                                    l3[:, i3[uni[0], uni[1], uni[1]]]
                                    - 2.0 * ee[:, uni[0]] ** 2 * ee[:, uni[1]] / b3
                                    + e6 / b4
                                )
                            else:  # 3 of one, 1 of the other
                                u = uni if cnt0 == 3 else uni[::-1]
                                l4[:, col] = (
                                    l3[:, i3[u[0], u[0], u[1]]]
                                    - 4.0 * ee[:, u[0]] ** 2 * ee[:, u[1]] / b3
                                    + e6 / b4
                                )
        out["l4"] = l4
    return out


class multinom(GeneralFamily):
    """Multinomial logistic regression general family — mgcv ``multinom(K)``
    (gamlss.r:1107-1411). The only **variable-K** family: K linear
    predictors for K+1 categories coded ``0..K``, category 0 the reference
    (η₀ ≡ 0), all identity-linked.

        P(y = j) = e^{η_j} / (1 + Σ_{m=1}^K e^{η_m}),  j = 1..K;
        P(y = 0) = 1 / (1 + Σ_{m=1}^K e^{η_m}).

    ``gam`` takes K formulas (the first carries the integer-class response).
    ``available_derivs = 2``: full Newton. The likelihood derivatives are
    built as DENSE packed tensors exactly as mgcv does (no ``remap``
    sparsity — dormant in shipped mgcv) and passed straight to
    :func:`gamlss_gH` (identity links ⇒ no :func:`gamlss_etamu` step)."""

    name = "multinom"
    # link = NULL in the family list (gamlss.r:1401)
    r_link = ()
    has_sandwich = True
    scale_known = True
    n_theta = 0
    available_derivs = 2
    discrete_ok = True  # gamlss.r:1409

    def __init__(self, K: int = 1):
        if K < 1:
            raise ValueError(
                "number of categories must be at least 2 (multinom K must be >= 1)"
            )
        self.n_lp = int(K)
        self.tri = trind_generator(int(K))
        super().__init__([IdentityLink() for _ in range(int(K))])

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        sandwich: bool = False,
    ) -> dict:
        y = np.asarray(y, dtype=float)
        coef = np.asarray(coef, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        K = len(jj)
        n = y.shape[0]
        discrete = isinstance(X, DiscreteX)
        if discrete:
            _Xbd, _, _ = _discrete_kernels()
        else:
            X = np.asarray(X, dtype=float)
        eta = np.zeros((n, K))
        for i in range(K):
            # gamlss.r:1256: per-LP η off the compressed design.
            eta[:, i] = (
                _Xbd(X.design, coef, lt=X.lpid[i])
                if discrete
                else _r_xb(X[:, jj[i]], coef[jj[i]])
            )
            if offset is not None and i < len(offset) and offset[i] is not None:
                eta[:, i] = eta[:, i] + offset[i]
        d = _multinom_derivs(y, eta, self.tri, deriv)
        wt = np.ones(n) if wt is None else np.asarray(wt, dtype=float).ravel()
        ret: dict = {"l": r_sum(wt * d["l0"]), "l0": d["l0"]}
        if deriv == 0:
            return ret
        l1, l2, l3, l4 = self._apply_prior_weights(
            wt, d["l1"], d["l2"], d.get("l3"), d.get("l4")
        )
        gh = gamlss_gH(
            X,
            jj,
            l1,
            l2,
            self.tri["i2"],
            l3=l3,
            i3=self.tri["i3"],
            l4=l4,
            i4=self.tri["i4"],
            d1b=d1b,
            d2b=d2b,
            deriv=deriv - 1,
            fh=fh,
            D=D,
            sandwich=sandwich,
        )
        ret.update(gh)
        return ret

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """multinom ``initialize`` (gamlss.r:1356-1399): for each LP k
        regress the binarized signal ``6·(y==k) − 3`` on that LP's columns
        with the penalty root ``E`` as a regularizer. Validates the integer
        class coding 0..K. mgcv's multinom initialize ignores ``offset`` —
        so does this. A :class:`DiscreteX` design takes the discrete
        branch (:1364-1382): the per-LP ``mchol`` solve."""
        y = np.round(np.asarray(y, dtype=float)).astype(int)
        K = len(lpi)
        if y.min() < 0 or y.max() > K:
            raise ValueError(
                f"multinom response must be integer classes in 0..{K} "
                f"(K={K} linear predictors); got range "
                f"{int(y.min())}..{int(y.max())}"
            )
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        if isinstance(X, DiscreteX):
            return self._initialize_coef_discrete(y, X, jj, E, offset)
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        for k in range(K):
            yt = 6.0 * (y == k + 1).astype(float) - 3.0
            start[jj[k]] = _reg(jj[k], yt)
        return start

    def _initialize_coef_discrete(self, y, X: DiscreteX, jj, E, offset) -> np.ndarray:
        """multinom ``initialize``'s discrete branch (gamlss.r:
        1364-1382): per category k the ``mchol`` solve on the
        binarized ``6·(y==k) − 3`` target."""
        design = X.design
        lpid = X.lpid
        p = design.p
        if E is None:
            E = np.zeros((0, p))
        E = np.asarray(E, dtype=float)
        ones_n = np.ones(y.shape[0])
        start = np.zeros(p)
        for k in range(len(jj)):
            yt = 6.0 * (y == k + 1).astype(float) - 3.0
            startji = _DiscreteLPSolve(
                design, lpid[k], E[:, jj[k]], ones_n
            ).solve_target(yt)
            startji[~np.isfinite(startji)] = 0.0
            start[jj[k]] = startji
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """multinom postproc (gamlss.r:1219-1231): null deviance from the
        class-frequency null model — ``n_j = tabulate(y + 1)``, so ``K`` is
        the largest class observed; R's ``solve`` of ``(diag(n/n_j) − 1)·γ
        = 1`` for the K non-reference categories, normalize to
        probabilities, then ``−2·Σ_i log P̂(y_i)``."""
        y = np.round(np.asarray(y, dtype=float)).astype(int)
        nbins = max(1, int(y.max()) + 1) if y.size else 1
        nj = np.bincount(y[y >= 0], minlength=nbins).astype(float)
        K = nj.size - 1
        ntot = float(nj.sum())
        with np.errstate(divide="ignore"):
            A = np.diag(ntot / nj[1:]).reshape(K, K) - np.ones((K, K))
        gamma = np.concatenate([[1.0], r_solve(A, np.ones(K))])
        gamma = np.log(gamma / r_sum(gamma))
        return {"null_deviance": -2.0 * float(r_sum(gamma[y]))}

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """multinom residuals (gamlss.r:1133-1146): deviance only, signed +
        when the most-probable category equals the observed class, − else,
        magnitude ``√(−2 log P̂(y))``. ``fitted`` is the (n, K) η matrix."""
        type = match_arg(type, ("deviance",))
        y = np.round(np.asarray(y, dtype=float)).astype(int)
        p = self.predict(eta=np.asarray(fitted, dtype=float))["fit"]
        n = y.shape[0]
        pc = np.argmax(p, axis=1)
        sgn = np.where(pc == y, 1.0, -1.0)
        py = p[np.arange(n), y]
        return sgn * np.sqrt(-2.0 * np.log(np.maximum(np.finfo(float).eps, py)))

    def rd(self, rng, mu, wt, scale):
        """multinom rd (gamlss.r:1348-1354): sample a category by inverse
        CDF of the softmax probabilities (category 0 the reference, η₀ ≡ 0).
        ``mu`` is the (n, K) η matrix."""
        mu = np.asarray(mu, dtype=float)
        n = mu.shape[0]
        p = r_exp(np.column_stack([np.zeros(n), mu]))
        p = p / p.sum(axis=1, keepdims=True)
        cp = np.cumsum(p, axis=1)
        u = rng.uniform(0.0, 1.0, n)
        return (cp > u[:, None]).argmax(axis=1).astype(float)

    def predict(
        self,
        *,
        se: bool = False,
        eta=None,
        y=None,
        X=None,
        beta=None,
        off=None,
        Vb=None,
        lpi=None,
    ) -> dict:
        """multinom ``family$predict`` (gamlss.r:1148-1217): the (n, K+1)
        matrix of category probabilities (more columns than ``n_lp``), with
        delta-method SEs over the full η covariance when ``se``."""
        if eta is None:
            X = np.asarray(X, dtype=float)
            beta = np.asarray(beta, dtype=float)
            K = len(lpi)
            n = X.shape[0]
            eta = np.zeros((n, K))
            ve = np.zeros((n, K))
            ce = np.zeros((n, K * (K - 1) // 2))
            ii = 0
            for i in range(K):
                ci = np.asarray(lpi[i], dtype=int)
                Xi = X[:, ci]
                eta[:, i] = r_matvec(Xi, beta[ci])
                if off is not None and i < len(off) and off[i] is not None:
                    eta[:, i] = eta[:, i] + off[i]
                if se:
                    ve[:, i] = _lp_var(Xi, Vb[np.ix_(ci, ci)], Xi)
                    for k in range(i + 1, K):
                        ck = np.asarray(lpi[k], dtype=int)
                        ce[:, ii] = _lp_var(Xi, Vb[np.ix_(ci, ck)], X[:, ck])
                        ii += 1
        else:
            eta = np.asarray(eta, dtype=float)
            se = False
        n, K = eta.shape
        gamma = np.column_stack([np.ones(n), r_exp(eta)])
        bb = r_rowsums(gamma)
        gamma = gamma / bb[:, None]
        if not se:
            return {"fit": gamma}
        vp = np.zeros((n, K + 1))
        for jcat in range(K + 1):
            if jcat == 0:
                dp = -gamma[:, 1:] / bb[:, None]
            else:
                dp = -gamma[:, jcat : jcat + 1] * gamma[:, 1:]
                dp[:, jcat - 1] = gamma[:, jcat] * (1.0 - gamma[:, jcat])
            vj = r_rowsums(dp**2 * ve)
            ii = 0
            for i in range(K):
                for k in range(i + 1, K):
                    vj = vj + 2.0 * dp[:, i] * dp[:, k] * ce[:, ii]
                    ii += 1
            vp[:, jcat] = np.sqrt(np.maximum(0.0, vj))
        return {"fit": gamma, "se_fit": vp}

    def __repr__(self):
        return f"multinom(K={self.n_lp})"


_rs_mvn_ll = _rs_fn("mvn_ll")


def _mvn_ll_c(y, X, XX, beta, n, lpi, dbeta, nsp):
    """mgcv's C ``mvn_ll`` (mvn.c:15-268) with one thread, in the
    arithmetic of mgcv.so on arm64: every ``x += a*b*c`` is
    ``_rfma(a*b, c, x)``, ``x -= a*b`` is ``_rfma(-a, b, x)``, the mean
    block's ``rip`` is ``_mgcv_strict8_dot``, and the products are mgcv's
    BLAS calls (``dgemv`` per linear predictor, ``dgemm`` for
    ``mgcv_pmmult``, ``dsyrk`` for ``getXXt``). ``y`` is ``t(y)``
    (``m x n``), ``X`` the ``n``-row model matrix, ``XX`` the
    ``ncoef x ncoef`` cross product, ``lpi`` the zero-based ends of the
    linear predictors' column blocks, ``dbeta`` the ``nb x nsp``
    derivatives of ``beta``. Returns ``(ll, lb, lbb, dH)``, ``dH`` a list
    of ``nsp`` matrices."""
    from ._rblas import dgemm, dgemv, dsyrk

    m = len(lpi)
    ntheta = m * (m + 1) // 2
    ncoef = int(lpi[m - 1])
    nb = ncoef + ntheta
    y = np.array(y, dtype=float, order="F")
    X = np.asfortranarray(X, dtype=float)
    XX = np.asarray(XX, dtype=float)

    # the Choleski factor of the precision matrix (mvn.c:39-54)
    R = np.zeros((m, m))
    theta = beta[ncoef:]
    ldetR = 0.0
    rri = np.zeros(ntheta, dtype=int)
    rci = np.zeros(ntheta, dtype=int)
    dt = np.zeros(ntheta)
    k = 0
    for i in range(m):
        dt[k] = math.exp(theta[k])
        R[i, i] = dt[k]
        ldetR += theta[k]
        rri[k] = rci[k] = i
        k += 1
        for j in range(i + 1, m):
            R[i, j] = theta[k]
            dt[k] = 1.0
            rri[k] = i
            rci[k] = j
            k += 1

    def block(l):
        c0 = 0 if l == 0 else int(lpi[l - 1])
        return c0, int(lpi[l]) - c0

    # y - mu (mvn.c:56-64)
    mu = np.zeros(n)
    for l in range(m):
        c0, pl = block(l)
        if pl > 0:
            mu = np.asarray(dgemv(1.0, X[:, c0 : c0 + pl], beta[c0 : c0 + pl]))
        y[l, :] -= mu

    # R(y - mu) (mvn.c:67-68)
    Rymu = np.zeros((m, n), order="F")
    if n > 0:
        Rymu = np.asarray(dgemm(1.0, np.asfortranarray(R), y), order="F")

    # the log likelihood (mvn.c:70-71)
    rv = Rymu.ravel(order="F")
    ll = _rfma(ldetR, float(n), _rfma_dot(rv, rv) * -0.5)

    # the gradient: the coefficients of the linear predictors (mvn.c:75-87)
    lb = np.zeros(nb)
    p = 0
    for l in range(m):
        c0, pl = block(l)
        for i in range(pl):
            a = (X[:, c0 + i, None] * R[None, : l + 1, l]).ravel()
            lb[p] = _rfma_dot(a, Rymu[: l + 1, :].T.ravel())
            p += 1
    # the parameters of R (mvn.c:90-108)
    k = 0
    for i in range(m):
        lb[p] += float(n)
        lb[p] -= _rfma_dot(Rymu[i, :] * y[i, :], np.full(n, dt[k]))
        k += 1
        p += 1
        for j in range(i + 1, m):
            k += 1
            lb[p] -= _rfma_dot(Rymu[i, :], y[j, :])
            p += 1

    # the linear predictor of each coefficient (mvn.c:112-116)
    din = np.zeros(ncoef, dtype=int)
    kk = 0
    for i in range(ncoef):
        if i == lpi[kk]:
            kk += 1
        din[i] = kk

    # the Hessian: the mean coefficients' block (mvn.c:118-124)
    lbb = np.zeros((nb, nb))
    for i in range(ncoef):
        for j in range(i + 1):
            l, k = din[i], din[j]
            rip = _mgcv_strict8_dot(R[: k + 1, l], R[: k + 1, k])
            lbb[i, j] = lbb[j, i] = -(XX[i, j] * rip)
    # the mixed blocks (mvn.c:126-141)
    for i in range(ncoef):
        for j in range(ntheta):
            ri, rj, l = rri[j], rci[j], din[i]
            zz = dt[j]
            xx = _rfma_dot(X[:, i], Rymu[ri, :]) if l == rj else 0.0
            xx = zz * xx
            if ri <= l:
                yy = _rfma_dot(X[:, i], y[rj, :])
                xx = _rfma(yy * R[ri, l], zz, xx)
            lbb[i, j + ncoef] = lbb[j + ncoef, i] = xx
    # the theta block (mvn.c:143-166)
    for k in range(ntheta):
        for l in range(k + 1):
            xx = 0.0
            if k == l and rri[k] == rci[k]:
                ri = rri[k]
                xx = _rfma(-_rfma_dot(Rymu[ri, :], y[ri, :]), dt[k], xx)
            ril, rjl, rik, rjk = rri[l], rci[l], rri[k], rci[k]
            if ril == rik:
                yy = dt[k] * _rfma_dot(y[rjl, :], y[rjk, :])
                if ril == rjl:
                    yy = yy * dt[l]
                xx = xx - yy
            lbb[k + ncoef, l + ncoef] = lbb[l + ncoef, k + ncoef] = xx

    # the Hessian's derivatives in the log smoothing parameters
    # (mvn.c:170-262)
    dH = []
    if nsp > 0:
        yX = np.zeros((m, ncoef))
        yRX = np.zeros((m, ncoef))
        yty = np.zeros((m, m))
        if ncoef > 0 and n > 0:
            yX = np.asarray(dgemm(1.0, y, X[:, :ncoef]))
            yRX = np.asarray(dgemm(1.0, Rymu, X[:, :ncoef]))
        if n > 0:
            yty = np.array(dsyrk(1.0, y, lower=1))
            up = np.triu_indices(m, 1)
            yty[up] = yty.T[up]
        for r in range(nsp):
            db = dbeta[:, r]
            dtheta = db[ncoef:]
            dh = np.zeros((nb, nb))
            # the mean coefficients' block (mvn.c:183-196)
            for i in range(ncoef):
                for j in range(i + 1):
                    l, k = din[i], din[j]
                    xx = 0.0
                    for q in range(ntheta):
                        ri, rj = rri[q], rci[q]
                        if rj == l:
                            xx = _rfma(R[ri, k] * dt[q], dtheta[q], xx)
                        if rj == k:
                            xx = _rfma(R[ri, l] * dt[q], dtheta[q], xx)
                    dh[i, j] = dh[j, i] = -(xx * XX[i, j])
            # the mixed blocks (mvn.c:198-228)
            for i in range(ncoef):
                for j in range(ntheta):
                    l = din[i]
                    xx = 0.0
                    ri, rj, zz = rri[j], rci[j], dt[j]
                    for q in range(ncoef):
                        k = din[q]
                        if rj == l:
                            xx = _rfma(-(R[ri, k] * zz) * XX[i, q], db[q], xx)
                        if rj == k:
                            xx = _rfma(-(R[ri, l] * zz) * XX[i, q], db[q], xx)
                    rij, rjj = ri, rj
                    for k in range(ntheta):
                        zz = 0.0
                        rik, rjk = rri[k], rci[k]
                        if rij == rik and (l in (rjj, rjk)):
                            if l == rjj:
                                zz = _rfma(yX[rjk, i] * dt[j], dt[k], zz)
                            if l == rjk:
                                zz = _rfma(yX[rjj, i] * dt[j], dt[k], zz)
                            if k == j and rik == rjk:
                                zz = _rfma(dt[k], yRX[rjj, i], zz)
                            xx = _rfma(zz, dtheta[k], xx)
                        if k == j and rik == rjk:
                            xx = _rfma(dtheta[k] * dt[k] * R[rjj, l], yX[rjj, i], xx)
                    dh[i, j + ncoef] = dh[j + ncoef, i] = xx
            # the theta block (mvn.c:231-260)
            for j in range(ntheta):
                for k in range(j, ntheta):
                    rij, rjj, rik, rjk = rri[j], rci[j], rri[k], rci[k]
                    xx = 0.0
                    for i in range(ncoef):
                        zz = 0.0
                        l = din[i]
                        if rij == rik and (l in (rjj, rjk)):
                            if l == rjj:
                                zz = _rfma(yX[rjk, i] * dt[j], dt[k], zz)
                            if l == rjk:
                                zz = _rfma(yX[rjj, i] * dt[j], dt[k], zz)
                            if k == j and rik == rjk and l == rjj:
                                zz = _rfma(dt[k], yRX[rjj, i], zz)
                            xx = _rfma(zz, db[i], xx)
                        if k == j and rij == rjj:
                            xx = _rfma(db[i] * dt[k] * R[rjj, l], yX[rjj, i], xx)
                    for i in range(ntheta):
                        ri, rj = rri[i], rci[i]
                        zz = 0.0
                        if j == k and ri == rij and rjk == rik:
                            zz = _rfma(dt[j] * dt[i], yty[rjj, rj], zz)
                        if i == k and rik == rij and rj == ri:
                            zz = _rfma(dt[j] * dt[i], yty[rjj, rjk], zz)
                        if i == j and rik == rij and rj == ri:
                            zz = _rfma(dt[k] * dt[i], yty[rj, rjk], zz)
                        if i == j and j == k and ri == rj:
                            zz = _rfma(dt[k], _rfma_dot(Rymu[ri, :], y[ri, :]), zz)
                        xx = _rfma(-zz, dtheta[i], xx)
                    dh[k + ncoef, j + ncoef] = dh[j + ncoef, k + ncoef] = xx
            dH.append(dh)
    return ll, lb, lbb, dH


def _lpi_expand(X, lpi, trailing: bool = True):
    """mgcv ``lpi.expand`` (mvam.r:4-24): with ``lpi``'s ``overlap`` set,
    ``X`` with each linear predictor's columns as one block in turn,
    columns shared by several repeated, any columns no linear predictor
    holds kept at the end; returns ``(X, lpi)`` with ``lpi`` indexing the
    blocks. Without ``overlap``, ``X`` and ``lpi`` unchanged."""
    if not getattr(lpi, "overlap", False):
        return X, lpi
    ip = np.concatenate([np.asarray(ix, dtype=int) for ix in lpi])
    if trailing and ip.max() + 1 < X.shape[1]:
        X = np.concatenate([X[:, ip], X[:, ip.max() + 1 :]], axis=1)
    else:
        X = X[:, ip]
    blocks, k = [], 0
    for ix in lpi:
        blocks.append(np.arange(k, k + len(ix)))
        k += len(ix)
    return X, type(lpi)(blocks, True)


def _lpi_contract(x, lpi, kind: str = "rc", trailing: bool = True):
    """mgcv ``lpi.contract`` (mvam.r:26-75): the inverse of
    :func:`_lpi_expand` on a gradient or Hessian, each block's entries
    added onto the columns (``kind`` ``"c"``), rows (``"r"``) or both
    (``"rc"``) its linear predictor takes, in linear-predictor order; a
    trailing block no linear predictor holds is carried across."""
    x = np.asarray(x, dtype=float)
    lpi = [np.asarray(ix, dtype=int) for ix in lpi]
    ip = np.concatenate(lpi)
    if trailing:
        lip = ip.size
        nt = 0
        if x.ndim == 2:
            if kind == "r" and x.shape[0] > lip:
                nt = x.shape[0] - lip
            elif x.shape[1] > lip:
                nt = x.shape[1] - lip
        elif x.size > lip:
            nt = x.size - lip
        if nt > 0:
            lpi.append(ip.max() + 1 + np.arange(nt))
            ip = np.concatenate(lpi)
    p = int(ip.max()) + 1
    if x.ndim == 2:
        if kind in ("c", "rc"):
            z = np.zeros((x.shape[0], p))
            k = 0
            for ix in lpi:
                z[:, ix] = z[:, ix] + x[:, k : k + ix.size]
                k += ix.size
            if kind == "rc":
                x = z
        if kind in ("r", "rc"):
            z = np.zeros((p, x.shape[1]))
            k = 0
            for ix in lpi:
                z[ix, :] = z[ix, :] + x[k : k + ix.size, :]
                k += ix.size
        return z
    z = np.zeros(p)
    k = 0
    for ix in lpi:
        z[ix] = z[ix] + x[k : k + ix.size]
        k += ix.size
    return z


def _mvn_ll(y, X, coef, lpi, XX, *, deriv=0, d1b=None, fh=None) -> dict:
    """The body of mgcv's mvn ``ll`` (mvam.r:168-247): the C ``mvn_ll`` at
    ``nsp > 0`` exactly when ``deriv >= 2``, then ``d1H`` as ``tr(fh dH)``
    for ``deriv == 2`` (``sum(fh*dH)``) or the ``dH`` matrices for
    ``deriv == 3``. ``y`` is the ``n x m`` response, ``X`` the model
    matrix with the covariance parameters' columns last, ``XX`` mgcv's
    ``attr(X, "XX")``. When linear predictors share columns (``lpi``'s
    ``overlap``) the kernel runs on the expanded model matrix, ``XX``,
    coefficients and ``d1b``, and the gradient, Hessian and ``dH`` are
    contracted back."""
    y = np.asarray(y, dtype=float)
    coef = np.asarray(coef, dtype=float)
    m = len(lpi)
    n = y.shape[0]
    lpi0 = None
    if getattr(lpi, "overlap", False):
        ip = np.concatenate([np.asarray(ix, dtype=int) for ix in lpi])
        XX = np.asarray(XX, dtype=float)[np.ix_(ip, ip)]
        lpi0 = lpi
        X, lpi = _lpi_expand(np.asarray(X, dtype=float), lpi)
        ind = np.arange(ip.max() + 1, coef.size)
        if ind.size != m * (m + 1) // 2:
            raise ValueError("mvn dimension error")
        coef = np.concatenate([coef[ip], coef[ind]])
        if d1b is not None:
            d1b = np.asarray(d1b, dtype=float)
            d1b = np.concatenate([d1b[ip], d1b[ind]], axis=0)
    # lpstart (mvam.r:206-208), zero-based
    lp = np.array(
        [int(lpi[i + 1][0]) for i in range(m - 1)] + [int(lpi[m - 1][-1]) + 1],
        dtype=np.int32,
    )
    nb = coef.size
    nsp = 0 if deriv < 2 else int(d1b.shape[1])
    dbeta = (
        np.zeros((nb, 0)) if nsp == 0 else np.asarray(d1b, dtype=float).reshape(nb, nsp)
    )
    if _rs_mvn_ll is not None:
        ll, lb, lbb, dh = _rs_mvn_ll(
            np.ascontiguousarray(y).ravel(),
            np.asfortranarray(X, dtype=float).ravel(order="F"),
            np.asfortranarray(XX, dtype=float).ravel(order="F"),
            np.ascontiguousarray(coef),
            n,
            lp,
            np.asfortranarray(dbeta).ravel(order="F"),
            nsp,
        )
        lbb = np.asarray(lbb).reshape(nb, nb, order="F")
        dh = np.asarray(dh)
        dH = [
            dh[r * nb * nb : (r + 1) * nb * nb].reshape(nb, nb, order="F")
            for r in range(nsp)
        ]
    else:
        ll, lb, lbb, dH = _mvn_ll_c(y.T, X, XX, coef, n, lp, dbeta, nsp)
    if lpi0 is not None:
        lb = _lpi_contract(lb, lpi0)
        lbb = _lpi_contract(lbb, lpi0)
        dH = [_lpi_contract(d, lpi0) for d in dH]
    out = {"l": float(ll), "lb": np.asarray(lb), "lbb": lbb, "d1H": None}
    if nsp > 0:
        if deriv == 2:
            fh = np.asarray(fh, dtype=float)
            out["d1H"] = np.array([float(r_sum(fh * d)) for d in dH])
        else:
            out["d1H"] = dH
    return out


class mvn(GeneralFamily):
    """Multivariate normal additive model — mgcv ``mvn(d)`` (mvam.r).

    A d-dimensional Gaussian response with a per-row mean from d linear
    predictors (all identity-linked) and a SHARED covariance, parameterized
    by the upper-triangular Choleski factor ``R`` of the precision matrix
    (``Σ⁻¹ = RᵀR``). ``gam`` takes d formulas, each carrying its own
    dimension's response (``gam(list(y0~s(x), y1~s(z)), family=mvn(2))``);
    the responses stack into the (n, d) matrix response.

    ``available_derivs = 1`` — the ll supplies the gradient/Hessian of the
    log-lik and its first ρ-derivative (``∂H/∂ρ``) but NOT ``∂²H/∂ρ²``, so
    the smoothing parameters are estimated by the **BFGS** outer optimizer
    (mgcv.r:1907), not Newton. The d(d+1)/2 covariance params ride the
    coefficient vector as unpenalized "dummy" columns appended to the
    design (``n_extra_coef``, mgcv's ``preinitialize``)."""

    name = "Multivariate normal"
    scale_known = True
    n_theta = 0
    available_derivs = 1
    matrix_response = True
    # the family list has no link (mvam.r:262-273)
    r_link = ()

    def __init__(self, d: int = 2):
        if d < 2:
            raise ValueError("mvn requires 2 or more dimensional data")
        self.d = int(d)
        self.n_lp = int(d)
        self.n_extra_coef = int(d) * (int(d) + 1) // 2
        self._R = None
        self._ibeta = None
        super().__init__([IdentityLink() for _ in range(int(d))])

    def preinitialize_general(self, *, y, X, lpi, slots) -> dict:
        """mgcv mvn ``preinitialize`` (mvam.r:92-131). Returns the attribute
        it attaches to the model matrix, ``XX <- crossprod(G$X)`` taken
        before the covariance parameters' columns are appended, which the
        engine hands to every ``ll`` call as R hands ``attr(X, "XX")``.

        The coefficient seeding (mvam.r:115-125):
        per response dimension k, ``magic(y[,k], X[,lpi[[k]]], rep(-1,·),
        S_k, off_k)`` — a GCV fit of LP k's columns with LP k's own
        penalties, all sp estimated — seeds the mean coefficients
        (``um$b``) and the k-th DIAGONAL θ at ``−½·log(um$scale)`` (the
        initial log root precision); off-diagonal θ start at 0. Stored as
        ``family$ibeta``; mgcv's ``initialize`` expression (mvam.r:152-155,
        run in gam.fit5 AND initial.spg) returns it as-is —
        :meth:`initialize_coef` mirrors that. The engine calls this hook
        once with the INITIAL-REPARA'D design and the ORIGINAL-gauge
        penalties: mgcv reparas ``G$X`` (mgcv.r:1902) before
        preinitialize runs (mgcv.r:1985), so the seed fit's gauge mix is
        mgcv's own, and the stored ibeta is in the irp gauge gam.fit5
        consumes."""
        from types import SimpleNamespace

        from .models._magic import magic

        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        p = X.shape[1]
        m = self.d
        ncoef = p - self.n_extra_coef
        ibeta = np.zeros(p)
        kdiag = 0
        for kdim in range(m):
            cols = jj[kdim]
            pos = {int(c): i for i, c in enumerate(cols)}
            # penalties belonging to LP k: mgcv ``sin <- G$off %in%
            # lpi[[k]]`` with local offsets ``match(G$off[sin], lpi[[k]])``
            # (mvam.r:117-120).
            sub = []
            for sl_ in slots:
                if int(sl_.col_start) in pos:
                    a = pos[int(sl_.col_start)]
                    sub.append(
                        SimpleNamespace(
                            col_start=a,
                            col_end=a + (sl_.col_end - sl_.col_start),
                            S=np.asarray(sl_.S, dtype=float),
                        )
                    )
            um = magic(y[:, kdim], X[:, cols], np.full(len(sub), -1.0), sub)
            ibeta[cols] = um["b"]
            ibeta[ncoef + kdiag] = -0.5 * np.log(um["scale"])
            kdiag += m - kdim  # next diagonal θ slot (mvam.r:124)
        self._ibeta = ibeta
        return {"XX": r_crossprod(X[:, :ncoef])}

    def initialize_x_attributes(self, x_attr: dict, rp: list) -> dict:
        """mvn ``initialize`` (mvam.r:155-156): ``attr(x, "XX") <-
        Sl.repara(rp$rp, t(Sl.repara(rp$rp, attr(x, "XX"))))``, the cross
        product in the basis gam.fit5 reparameterized ``x`` to."""
        if not rp or x_attr.get("XX") is None:
            return x_attr
        from .models.gam import _sl_repara

        XX = _sl_repara(rp, _sl_repara(rp, x_attr["XX"]).T)
        return {**x_attr, "XX": XX}

    def ll(
        self,
        y,
        X,
        coef,
        wt=None,
        *,
        lpi,
        offset=None,
        deriv: int = 0,
        d1b=None,
        d2b=None,
        Hp=None,
        rank=0,
        fh=None,
        D=None,
        XX=None,
        drop=None,
    ) -> dict:
        """mgcv mvn ``ll`` (mvam.r:168-247). ``XX`` is ``attr(X, "XX")``,
        the cross product of the linear predictors' columns that
        :meth:`preinitialize_general` returns and gam.fit5
        reparameterizes; a direct call without it takes
        ``crossprod`` of ``X``'s mean columns. ``drop`` is
        ``attr(X, "drop")``, the zero-based columns gam.fit5 dropped as
        unidentifiable, whose rows and columns of ``XX`` go too."""
        if offset is not None and any(
            o is not None and np.any(np.asarray(o) != 0) for o in offset
        ):
            raise ValueError("mvn does not yet handle offsets")
        if deriv >= 4:
            raise NotImplementedError(
                "mvn supplies ll only to deriv 3 (available_derivs=1); "
                "the smoothing parameters are estimated by bfgs, which "
                "never asks for trHid2H."
            )
        X = np.asarray(X, dtype=float)
        if XX is None:
            XX = r_crossprod(X[:, : X.shape[1] - self.n_extra_coef])
        if drop is not None:
            keep = np.setdiff1d(np.arange(XX.shape[0]), np.asarray(drop))
            XX = XX[np.ix_(keep, keep)]
        return _mvn_ll(y, X, coef, lpi, XX, deriv=deriv, d1b=d1b, fh=fh)

    def _R_from_coef(self, coef) -> np.ndarray:
        """The precision matrix's Choleski factor from the trailing θ
        coefficients, as mvn's ``postproc`` builds it (mvam.r:137-142):
        ``exp(θ)`` (R's, :func:`hea._rmath1.r_exp`) on the diagonal, ``θ``
        above it."""
        coef = np.asarray(coef, dtype=float)
        m = self.d
        theta = coef[coef.size - self.n_extra_coef :]
        R = np.zeros((m, m))
        k = 0
        for i in range(m):
            for j in range(i, m):
                R[i, j] = float(r_exp(theta[k])) if i == j else theta[k]
                k += 1
        return R

    def set_fit_context(self, *, X=None, coef=None, offset=None) -> None:
        """Stash the converged R factor so postproc/residuals can use it
        (the 6-arg postproc signature lacks the coefficient vector)."""
        self._R = self._R_from_coef(coef)

    def initialize_coef(
        self, y, X, lpi, E=None, offset=None, use_unscaled: bool = False
    ) -> np.ndarray:
        """mvn ``initialize`` (mvam.r:152-155): ``start <- family$ibeta``
        — the magic-GCV seed stored by :meth:`preinitialize_general`,
        returned as-is on every call (gam.fit5 and initial.spg alike;
        mgcv does not re-parameterize it). The no-preinit fallback (a
        direct family use outside the gam engine) penalized-regresses
        each LP with ``E`` and seeds the diagonal θ from the residual
        scale."""
        if self._ibeta is not None:
            return self._ibeta.copy()
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        jj = [np.asarray(ix, dtype=int) for ix in lpi]
        p = X.shape[1]
        m = self.d
        if E is None:
            E = np.zeros((0, p))
        start = np.zeros(p)

        def _reg(cols, target):
            return _init_reg(X[:, cols], E[:, cols], target, use_unscaled)

        ntheta = self.n_extra_coef
        ncoef = p - ntheta
        kdiag = 0
        for kdim in range(m):
            bk = _reg(jj[kdim], y[:, kdim])
            start[jj[kdim]] = bk
            resid = y[:, kdim] - _lp_eta(X[:, jj[kdim]], bk)
            df = max(len(jj[kdim]), 1)
            scale = max(float(resid @ resid) / max(len(resid) - df, 1), 1e-8)
            start[ncoef + kdiag] = -0.5 * np.log(scale)
            kdiag += m - kdim  # advance to next diagonal θ slot
        return start

    def postproc(
        self, y, prior_weights, fitted, linear_predictors, offset, intercept
    ) -> dict:
        """mvn postproc (mvam.r:134-150): ``sum(rsd^2)`` with ``rsd <-
        R %*% t(y - fitted)`` for the deviance and ``rsd <- R %*% (t(y) -
        colMeans(y))`` for the null deviance, R the fitted precision
        matrix's Choleski factor."""
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        R = self._R if self._R is not None else self._R_from_coef(np.zeros(self.d))
        rsd = r_matprod(R, np.ascontiguousarray((y - fitted).T))
        dev = float(r_sum(rsd * rsd))
        rsd0 = r_matprod(R, np.ascontiguousarray((y - r_colsums(y, mean=True)).T))
        return {"deviance": dev, "null_deviance": float(r_sum(rsd0 * rsd0))}

    def residuals(self, y, fitted, type: str = "deviance") -> np.ndarray:
        """mvn residuals (mvam.r:160-165): ``response`` = ``y − μ̂``;
        ``deviance`` = ``res %*% t(R)`` (the whitened residual)."""
        type = match_arg(type, ("response", "deviance"))
        y = np.asarray(y, dtype=float)
        fitted = np.asarray(fitted, dtype=float)
        res = y - fitted
        if type == "response":
            return res
        R = self._R if self._R is not None else self._R_from_coef(np.zeros(self.d))
        return r_matprod(res, np.ascontiguousarray(R.T))

    def __repr__(self):
        return f"mvn(d={self.d})"


def _response_levels(y_series: pl.Series) -> list | None:
    """The levels of a factor (text) response column after the model
    frame's ``drop.unused.levels``: an ``Enum``'s categories in their order,
    else the sorted values, those present; ``None`` for any other type."""
    dt = y_series.dtype
    if not (dt == pl.String or isinstance(dt, (pl.Categorical, pl.Enum))):
        return None
    if isinstance(dt, pl.Enum):
        declared = list(dt.categories)
    else:
        declared = sorted(y_series.drop_nulls().unique().to_list())
    present = set(y_series.drop_nulls().unique().to_list())
    return [lvl for lvl in declared if lvl in present]


def _coerce_response(y_series: pl.Series, family: Family) -> np.ndarray:
    """Cast the response column to a numeric float array, with R's
    factor-response convention for :class:`Binomial` (``binomInitialize``'s
    ``y != levels(y)[1]``: the first level is failure, every other one
    success).
    """
    dt = y_series.dtype
    if isinstance(family, (Binomial, QuasiBinomial)):
        if dt == pl.Boolean:
            return y_series.to_numpy().astype(float)
        levels = _response_levels(y_series)
        if levels is not None:
            return (y_series.to_numpy() != levels[0]).astype(float)
    return y_series.to_numpy().astype(float).flatten()


gaussian = Gaussian
poisson = Poisson
binomial = Binomial
inverse_gaussian = InverseGaussian
quasi = Quasi
quasipoisson = QuasiPoisson
quasibinomial = QuasiBinomial
scat = Scat  # mgcv-style lowercase alias


def _r_family_lookup(name: str):
    """The family function R finds under ``name``, or ``None``. hea writes
    R's dotted names (``inverse.gaussian``, ``cox.ph``) with an underscore."""
    import sys

    mod = sys.modules[__name__]
    for nm in (name, name.replace(".", "_")):
        obj = None if nm.startswith("_") else getattr(mod, nm, None)
        if callable(obj):
            return obj
    return None


def _r_get_family(name: str):
    """``get(family, mode = "function")`` (glm, lme4's glmer): the family
    function called ``name``; R stops when there is none."""
    fn = _r_family_lookup(name)
    if fn is None:
        raise ValueError(f"object '{name}' of mode 'function' was not found")
    return fn


def _r_eval_family(text: str):
    """``eval(parse(text = family))`` (mgcv's gam and bam) for what a family
    string holds: a family function's name, or a call to one with literal
    arguments (``binomial(link = "probit")``, ``nb(theta = 3)``). A bare
    name as an argument is the string the family's ``substitute(link)``
    deparses it to; ``NULL`` is ``None``."""
    from .formula import Call, Literal, Name, UnaryOp, parse

    def value(a):
        if isinstance(a, Literal):
            return float(a.value) if a.kind == "num" else a.value
        if (
            isinstance(a, UnaryOp)
            and a.op in ("-", "+")
            and isinstance(a.operand, Literal)
            and a.operand.kind == "num"
        ):
            v = float(a.operand.value)
            return -v if a.op == "-" else v
        if isinstance(a, Name):
            return None if a.ident == "NULL" else a.ident
        raise ValueError(f"family {text!r}: only literal arguments are evaluated")

    node = parse(text).rhs
    if isinstance(node, Name):
        fn = _r_family_lookup(node.ident)
        if fn is None:
            raise ValueError(f"object '{node.ident}' not found")
        return fn
    if isinstance(node, Call):
        fn = _r_family_lookup(node.fn)
        if fn is None:
            raise ValueError(f'could not find function "{node.fn}"')
        return fn(
            *[value(a) for a in node.args],
            **{k: value(v) for k, v in node.kwargs.items()},
        )
    raise ValueError(f"family {text!r} is not a family function or a call to one")


__all__ = [
    "Binomial",
    "BoundedLogLink",
    "CauchitLink",
    "CloglogLink",
    "DiscreteX",
    "Family",
    "Gamma",
    "Gaussian",
    "GeneralFamily",
    "IdentityLink",
    "InverseGaussian",
    "InverseLink",
    "InverseSquareLink",
    "Link",
    "LogLink",
    "LogebLink",
    "LogitLink",
    "Poisson",
    "PowerLink",
    "ProbitLink",
    "Quasi",
    "QuasiBinomial",
    "QuasiPoisson",
    "Scat",
    "ShiftedLogitLink",
    "SoftplusLink",
    "SqrtLink",
    "Tweedie",
    "betar",
    "binomial",
    "cnorm",
    "cox_ph",
    "gamlss_etamu",
    "gamlss_gH",
    "gammals",
    "gaulss",
    "gaussian",
    "gevlss",
    "gumbls",
    "inverse_gaussian",
    "multinom",
    "mvn",
    "nb",
    "ocat",
    "poisson",
    "power",
    "quasi",
    "quasibinomial",
    "quasipoisson",
    "scat",
    "shash",
    "trind_generator",
    "tw",
    "twlss",
    "ziP",
    "ziplss",
]

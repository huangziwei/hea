"""lme4's GLMM kernel on ``merPredD``/``glmResp`` state: ``glmerLaplace``,
``pwrssUpdate`` and ``internal_glmerWrkIter`` (``external.cpp``), the
``merPredD`` methods they call (``predModule.cpp``), ``glmResp``
(``respModule.cpp``) and the C++ families of ``glmFamily.cpp``.

Every step is the one lme4's compiled code takes, with its order and
roundings, through the dense kernels of :mod:`hea.models._lmer` (lme4 builds
Eigen with ``-DEIGEN_DONT_VECTORIZE``). An elementwise Eigen expression is
evaluated per element through inlined functors, so clang does not contract
it; a one-statement ``x += a*b`` (the families' ``aic`` loops, the sparse
products) and a ``return a*b + c`` are contracted, which :func:`_rfma`
reproduces per architecture.

``glmFamily`` replaces R's family closures with C++ for the links
``logit``, ``probit``, ``cloglog``, ``cauchit``, ``log``, ``identity`` and
``inverse`` and the distributions ``binomial``, ``poisson``, ``Gamma``,
``gaussian``, ``inverse.gaussian`` and negative binomial; any other link or
distribution is evaluated through the family object's R closures, as lme4
does.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import sys

import numpy as np
from scipy.sparse import csc_array, eye_array

from hea._dispatch import rs_fn
from hea._libm import c_div, c_log
from hea._rfma import _rfma
from hea.models._lmer import (
    _gemv_col,
    _gemv_row_t,
    _ldet_a,
    _llt_blocked,
    _rank_update_upper,
    _seq_sum,
    _sum_sq,
    _trsv_lower,
    _trsv_upper_of_lower,
    _unsc,
    lamtut_pattern,
    lmer_factor,
)
from hea.R import nmath as _nmath

__all__ = [
    "GlmFamilyCxx",
    "GlmRespPy",
    "MerPredPy",
    "agq_deviance",
    "glmer_agq",
    "glmer_laplace",
    "make_glmer_pred",
    "make_glmer_resp",
    "pwrss_update",
    "wrk_iter",
]

_MerPredDRs = rs_fn("MerPredD")
_GlmRespRs = rs_fn("GlmResp")
_glmer_pwrss_rs = rs_fn("glmer_pwrss")
_glmer_agq_deviance_rs = rs_fn("glmer_agq_deviance")

_EPS = float(np.finfo(float).eps)
_ONE_M_EPS = 1.0 - _EPS
_LINKS = ("cauchit", "cloglog", "identity", "inverse", "log", "logit", "probit")
_DISTS = ("binomial", "Gamma", "gaussian", "inverse.gaussian", "poisson")

# Python's max(a, b) and min(a, b) are std::max and std::min: the first
# argument unless the second compares greater (less), NaN and ties included.
_libm = ctypes.CDLL(ctypes.util.find_library("m"))
_libm.lgamma.restype = ctypes.c_double
_libm.lgamma.argtypes = [ctypes.c_double]


def _log_n0(x):
    """``logN0``: ``x ? log(x) : 0``."""
    return c_log(x) if x else 0.0


def _c_exp(x):
    """C ``exp``: Inf on overflow, where ``math.exp`` raises."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _map(f, *arrays):
    return np.array([f(*v) for v in zip(*(a.tolist() for a in arrays))], dtype=float)


class GlmFamilyCxx:
    """``glmFamily``: the C++ link and distribution where lme4 has one, the
    family object's R closures otherwise. ``family`` is a
    :class:`hea.family.Family`, ``name`` the ``family$family`` lme4 sees when
    it is not ``family.name``, and ``theta`` the negative binomial's."""

    def __init__(self, family, theta=None, name=None):
        self.family = family
        name = family.name if name is None else name
        self.dist = (
            "negbin"
            if name.startswith("Negative Binomial(")
            else (name if name in _DISTS else None)
        )
        link = family.link.name
        self.link = link if link in _LINKS else None
        self.theta = None if theta is None else float(theta)

    def link_inv(self, eta):
        """``linkInv``."""
        lk = self.link
        if lk == "logit":
            return _map(lambda x: max(_EPS, min(_ONE_M_EPS, _nmath.plogis(x))), eta)
        if lk == "probit":
            return _map(
                lambda x: min(_ONE_M_EPS, _nmath.pnorm5(x, 0.0, 1.0, True, False)),
                eta,
            )
        if lk == "cloglog":
            return _map(
                lambda x: max(
                    _EPS, min(_ONE_M_EPS, -math.expm1(-_c_exp((x - 0.0) / 1.0)))
                ),
                eta,
            )
        if lk == "cauchit":
            return _map(
                lambda x: min(_ONE_M_EPS, _nmath.pcauchy(x, 0.0, 1.0, True, False)),
                eta,
            )
        if lk == "log":
            return _map(lambda x: max(_EPS, _c_exp(x)), eta)
        if lk == "identity":
            return np.array(eta, dtype=float)
        if lk == "inverse":
            return 1.0 / eta
        return np.asarray(self.family.link.linkinv(eta), dtype=float)

    def mu_eta(self, eta):
        """``muEta``."""
        lk = self.link
        if lk == "logit":
            return _map(lambda x: max(_EPS, _nmath.dlogis(x)), eta)
        if lk == "probit":
            return _map(lambda x: _nmath.dnorm5(x, 0.0, 1.0, False), eta)
        if lk == "cloglog":

            def dgumbel2(x):
                xx = (x - 0.0) / 1.0
                xx = xx - _c_exp(xx) - math.log(1.0)
                return max(_EPS, _c_exp(xx))

            return _map(dgumbel2, eta)
        if lk == "cauchit":
            return _map(lambda x: _nmath.dcauchy(x, 0.0, 1.0, False), eta)
        if lk == "log":
            return _map(lambda x: max(_EPS, _c_exp(x)), eta)
        if lk == "identity":
            return np.ones(eta.size)
        if lk == "inverse":
            t = 1.0 / eta
            return -(t * t)
        return np.asarray(self.family.link.mu_eta(eta), dtype=float)

    def variance(self, mu):
        """``variance``."""
        d = self.dist
        if d == "binomial":
            return _map(lambda x: max(_EPS, x * (1 - x)), mu)
        if d == "Gamma":
            return mu * mu
        if d == "gaussian":
            return np.ones(mu.size)
        if d == "inverse.gaussian":
            return mu * mu * mu
        if d == "negbin":
            return mu + mu * mu / self.theta
        if d == "poisson":
            return np.array(mu, dtype=float)
        return np.asarray(self.family.variance(mu), dtype=float)

    def dev_resid(self, y, mu, wt):
        """``devResid``."""
        d = self.dist
        if d == "binomial":
            ylogy = _map(lambda a, m: a * _log_n0(a / m), y, mu)
            cy, cm = 1.0 - y, 1.0 - mu
            cylogy = _map(lambda a, m: a * _log_n0(a / m), cy, cm)
            return 2.0 * wt * (ylogy + cylogy)
        if d == "Gamma":
            return (
                -2.0 * wt * (_map(lambda a, m: _log_n0(a / m), y, mu) - (y - mu) / mu)
            )
        if d == "gaussian":
            r = y - mu
            return wt * (r * r)
        if d == "inverse.gaussian":
            r = y - mu
            return wt * (r * r) / (y * (mu * mu))
        if d == "negbin":
            th = self.theta
            ylogy = _map(lambda a, m: a * _log_n0(a / m), y, mu)
            yt = y + th
            return 2.0 * wt * (ylogy - yt * _map(c_log, yt / (mu + th)))
        if d == "poisson":
            ylogy = _map(lambda a, m: a * _log_n0(a / m), y, mu)
            return 2.0 * wt * (ylogy - (y - mu))
        return np.asarray(self.family.dev_resids(y, mu, wt), dtype=float)

    def aic(self, y, n, mu, wt, dev):
        """``aic``."""
        d = self.dist
        if d == "binomial":
            m = n if bool(np.any(n > 1)) else wt
            yy = np.rint(m * y)
            m = np.rint(m)
            ans = 0.0
            for yi, mi, mui, wi in zip(
                yy.tolist(), m.tolist(), mu.tolist(), wt.tolist()
            ):
                ans = _rfma(
                    0.0 if mi <= 0.0 else wi / mi,
                    _nmath.dbinom(yi, mi, mui, True),
                    ans,
                )
            return -2.0 * ans
        if d == "Gamma":
            nn = _seq_sum(wt[0], wt[1:]) if wt.size else 0.0
            disp = dev / nn
            invdisp = 1.0 / disp
            ans = 0.0
            for yi, mui, wi in zip(y.tolist(), mu.tolist(), wt.tolist()):
                ans = _rfma(wi, _nmath.dgamma(yi, invdisp, mui * disp, True), ans)
            return _rfma(-2.0, ans, 2.0)
        if d == "gaussian":
            nn = float(mu.size)
            lw = _map(c_log, wt)
            s = _seq_sum(lw[0], lw[1:]) if lw.size else 0.0
            return _rfma(nn, c_log(2.0 * math.pi * dev / nn) + 1.0, 2.0) - s
        if d == "inverse.gaussian":
            wtsum = _seq_sum(wt[0], wt[1:]) if wt.size else 0.0
            ly = _map(c_log, y) * wt
            s = _seq_sum(ly[0], ly[1:]) if ly.size else 0.0
            lnum = c_log(dev / wtsum * 2.0 * math.pi) + 1.0
            return _rfma(wtsum, lnum, 3.0 * s) + 2.0
        if d == "negbin":
            th = self.theta
            c1 = th * c_log(th)
            c2 = _libm.lgamma(th)
            t = (
                wt * (y + th) * _map(c_log, mu + th)
                - y * _map(c_log, mu)
                + _map(_libm.lgamma, y + 1)
                - c1
                + c2
                - _map(_libm.lgamma, th + y)
            )
            return 2.0 * (_seq_sum(t[0], t[1:]) if t.size else 0.0)
        if d == "poisson":
            ans = 0.0
            for yi, mui, wi in zip(y.tolist(), mu.tolist(), wt.tolist()):
                ans = _rfma(_nmath.dpois(yi, mui, True), wi, ans)
            return -2.0 * ans
        return float(self.family.aic(y, mu, dev, wt, n))


class GlmRespPy:
    """``glmResp``: the response module of a GLMM."""

    def __init__(self, fam, y, weights, offset, n, eta, mu, sqrtrwt, sqrtxwt):
        self.fam = fam
        self.y = np.array(y, dtype=float)
        self.weights = np.array(weights, dtype=float)
        self.offset = np.array(offset, dtype=float)
        self.n = np.array(n, dtype=float)
        self.eta = np.array(eta, dtype=float)
        self.mu = np.array(mu, dtype=float)
        self.sqrtrwt = np.array(sqrtrwt, dtype=float)
        self.sqrtxwt = np.array(sqrtxwt, dtype=float)
        self.wtres = self.sqrtrwt * (self.y - self.mu)
        self.wrss = _sum_sq(self.wtres)

    def update_wrss(self):
        """``lmResp::updateWrss``."""
        self.wtres = self.sqrtrwt * (self.y - self.mu)
        self.wrss = _sum_sq(self.wtres)
        return self.wrss

    def update_mu(self, gamma):
        """``glmResp::updateMu``: ``eta = offset + gamma``, ``mu = linkInv``."""
        self.eta = self.offset + gamma
        self.mu = self.fam.link_inv(self.eta)
        return self.update_wrss()

    def update_wts(self):
        """``glmResp::updateWts``."""
        self.sqrtrwt = np.sqrt(self.weights / self.fam.variance(self.mu))
        self.sqrtxwt = self.fam.mu_eta(self.eta) * self.sqrtrwt
        return self.update_wrss()

    def sqrt_wrk_wt(self):
        """``sqrtWrkWt``: ``muEta * sqrt(weights / variance)``."""
        return self.fam.mu_eta(self.eta) * np.sqrt(
            self.weights / self.fam.variance(self.mu)
        )

    def wrk_resp(self):
        """``wrkResp``: ``(eta - offset) + wrkResids``."""
        return (self.eta - self.offset) + self.wrk_resids()

    def wt_wrk_resp(self):
        """``wtWrkResp``: ``wrkResp * sqrtWrkWt``."""
        return self.wrk_resp() * self.sqrt_wrk_wt()

    def wrk_resids(self):
        """``wrkResids``: ``(y - mu) / muEta``."""
        return (self.y - self.mu) / self.fam.mu_eta(self.eta)

    def dev_resid(self):
        return self.fam.dev_resid(self.y, self.mu, self.weights)

    def res_dev(self):
        """``resDev``: Eigen's sequential ``sum()`` of the deviance residuals."""
        d = self.dev_resid()
        return _seq_sum(d[0], d[1:]) if d.size else 0.0

    def aic(self):
        return self.fam.aic(self.y, self.n, self.mu, self.weights, self.res_dev())

    def laplace(self, ldl2, ldrx2, sqrl):
        """``glmResp::Laplace``: ``ldL2 + sqrL + aic()``."""
        return ldl2 + sqrl + self.aic()


class _MerPredViews:
    """The predictor's state in the forms the fitted model reads, for either
    backend: ``LamtUt`` and ``Lambdat`` as CSC arrays, the factor ``F``."""

    def sqr_l_u(self, f=1.0):
        return self.sqr_l(f)

    @property
    def lamt_ut(self):
        """``LamtUt`` as a CSC array."""
        return csc_array(
            (np.array(self.lu_x), self.lu_i, self.lu_p), shape=(self.q, self.n)
        )

    @property
    def lambdat_sp(self):
        """``Lambdat`` as a CSC array."""
        return csc_array(
            (np.array(self.lt_x), self.lt_i, self.lt_p), shape=(self.q, self.q)
        )

    @property
    def chol_factor(self):
        """``L``: the factor of ``LamtUt LamtUt' + I`` from the last ``updateL``."""
        return self.F

    @property
    def log_det_l_sq(self):
        return self.ldl2

    @property
    def log_det_rx_sq(self):
        return self.ldrx2

    @property
    def _eye_q_sp(self):
        return eye_array(self.q, format="csc")


class MerPredPy(_MerPredViews):
    """``merPredD`` for a GLMM: the state lme4's predictor module keeps, from
    ``X`` (dense, ``n``-by-``p``), ``Zt`` and ``Lambdat`` (CSC arrays, 0-based)
    and ``Lind`` (0-based ``theta`` index of each of ``Lambdat``'s entries),
    as ``merPredD$new`` leaves it: ``V``, ``VtV``, ``RZX``, ``Vtr``, ``Utr``,
    ``beta0``, ``u0``, ``delb``, ``delu`` zero, ``Xwts`` one, ``Ut = Zt``."""

    def __init__(self, X, zt_p, zt_i, zt_x, lt_p, lt_i, lind, theta, factor=None):
        self.X = np.asarray(X, dtype=float)
        self.n, self.p = self.X.shape
        self.q = len(lt_p) - 1
        self.zt_p = np.asarray(zt_p, dtype=np.int64)
        self.zt_i = np.asarray(zt_i, dtype=np.int64)
        self.zt_x = np.asarray(zt_x, dtype=float)
        self.lt_p = np.asarray(lt_p, dtype=np.int64)
        self.lt_i = np.asarray(lt_i, dtype=np.int64)
        self.lind = np.asarray(lind, dtype=np.int64)
        self.lu_p, self.lu_i = lamtut_pattern(
            self.lt_p, self.lt_i, self.zt_p, self.zt_i, self.q
        )
        self.F = (
            lmer_factor(self.lu_p, self.lu_i, self.q, self.n)
            if factor is None
            else factor
        )
        self._col_of = np.repeat(np.arange(self.n), np.diff(self.zt_p))
        self.ut_x = self.zt_x.copy()
        self.lu_x = np.zeros(self.lu_i.size)
        self.theta = np.zeros(np.asarray(theta).size)
        self.lt_x = np.zeros(self.lind.size)
        self.set_theta(theta)
        self.xwts = np.ones(self.n)
        self.V = np.zeros((self.n, self.p))
        self.VtV = np.zeros((self.p, self.p))
        self.RZX = np.zeros((self.q, self.p))
        self.RX = np.zeros((self.p, self.p))
        self.Vtr = np.zeros(self.p)
        self.Utr = np.zeros(self.q)
        self.beta0 = np.zeros(self.p)
        self.delb = np.zeros(self.p)
        self.u0 = np.zeros(self.q)
        self.delu = np.zeros(self.q)
        self.ldl2 = 0.0
        self.ldrx2 = 0.0
        self.cc_numer = 0.0
        self._update_lamtut()

    def set_theta(self, theta):
        """``setTheta``: ``theta`` and ``Lambdat``'s values from it. A
        ``theta`` whose length is not the module's is an error, after
        ``Rcout`` gets both lengths."""
        theta = np.array(theta, dtype=float)
        if theta.size != self.theta.size:
            sys.stdout.write(f"({theta.size}!={self.theta.size})\n")
            raise ValueError("theta size mismatch")
        self.theta = theta
        self.lt_x = self.theta[self.lind]

    def _update_lamtut(self):
        """``updateLamtUt``: ``LamtUt[i, j] += Lambdat[i, k] * Ut[k, j]``
        fused, walking ``LamtUt``'s column from its start for every entry of
        ``Ut``'s column."""
        self.lu_x[:] = 0.0
        for j in range(self.n):
            lo, hi = self.lu_p[j], self.lu_p[j + 1]
            for pk in range(self.zt_p[j], self.zt_p[j + 1]):
                y = self.ut_x[pk]
                k = self.zt_i[pk]
                prd = lo
                for pl in range(self.lt_p[k], self.lt_p[k + 1]):
                    i = self.lt_i[pl]
                    while prd < hi and self.lu_i[prd] != i:
                        prd += 1
                    if prd == hi:
                        raise RuntimeError("logic error in updateLamtUt")
                    self.lu_x[prd] = _rfma(self.lt_x[pl], y, self.lu_x[prd])

    def update_l(self):
        """``updateL``: ``LamtUt``, its factor (``beta = 1``) and ``ldL2``."""
        self._update_lamtut()
        LU = csc_array((self.lu_x, self.lu_i, self.lu_p), shape=(self.q, self.n))
        self.F.factorize(LU, 1.0, sym_kind="row")
        self.ldl2 = _ldet_a(self.F)

    def update_xwts(self, sqrt_xwt):
        """``updateXwts`` for a diagonal ``W``: ``V``, ``Ut`` and ``VtV`` from
        the new square-root weights, then ``updateL``."""
        self.xwts = np.array(sqrt_xwt, dtype=float)
        if self.xwts.size != self.n:
            raise ValueError("updateXwts: dimension mismatch")
        self.V = self.xwts[:, None] * self.X
        self.ut_x = self.zt_x * self.xwts[self._col_of]
        if self.p > 0:
            vtv = np.zeros((self.p, self.p))
            _rank_update_upper(vtv, self.V, 1.0)
            self.VtV = np.triu(vtv) + np.triu(vtv, 1).T
        self.update_l()

    def update_decomp(self):
        """``updateDecomp``: ``updateL``, ``RZX``, ``RX`` and ``ldRX2``."""
        self.update_l()
        n, p, q = self.n, self.p, self.q
        rzx = np.zeros((q, p))
        for c in range(p):
            col = rzx[:, c]
            for j in range(n):
                rhs_j = 1.0 * self.V[j, c]
                for k in range(self.lu_p[j], self.lu_p[j + 1]):
                    i = self.lu_i[k]
                    col[i] = _rfma(self.lu_x[k], rhs_j, col[i])
        if p > 0:
            rzx = self.F.solve(self.F.solve(rzx, system="P"), system="L")
            down = self.VtV.copy()
            _rank_update_upper(down, rzx, -1.0)
            m = np.triu(down) + np.triu(down, 1).T
            if _llt_blocked(m) >= 0:
                raise ValueError("Downdated VtV is not positive definite")
            self.RX = np.tril(m)
            logs = np.array([c_log(abs(v)) for v in np.diag(m).tolist()])
            self.ldrx2 = 2.0 * _seq_sum(logs[0], logs[1:])
        self.RZX = rzx

    def unsc(self):
        """``merPredD::unsc()``: ``tcrossprod(RXi)``, the unscaled covariance
        of the fixed effects (:func:`hea.models._lmer._unsc`)."""
        return _unsc(np.asarray(self.RX, dtype=float))

    def update_res(self, wtres):
        """``updateRes``: ``Vtr = V' wtres`` and ``Utr = LamtUt wtres``."""
        wtres = np.asarray(wtres, dtype=float)
        vtr = np.zeros(self.p)
        _gemv_row_t(self.V, wtres, vtr, 1.0)
        utr = np.zeros(self.q)
        for j in range(self.n):
            rhs_j = 1.0 * wtres[j]
            for k in range(self.lu_p[j], self.lu_p[j + 1]):
                i = self.lu_i[k]
                utr[i] = _rfma(self.lu_x[k], rhs_j, utr[i])
        self.Vtr, self.Utr = vtr, utr

    def solve(self):
        """``solve``: ``delu`` and ``delb``; returns ``CcNumer``."""
        delu = self.F.solve(self.F.solve(self.Utr - self.u0, system="P"), system="L")
        cc = _sum_sq(delu)
        delb = np.zeros(self.p)
        if self.p > 0:
            tmp = np.zeros(self.p)
            _gemv_row_t(self.RZX, delu, tmp, 1.0)
            delb = self.Vtr - tmp
            _trsv_lower(self.RX, delb)
            cc += _sum_sq(delb)
            _trsv_upper_of_lower(self.RX, delb)
            tmp2 = np.zeros(self.q)
            _gemv_col(self.RZX, delb, tmp2, 1.0, self.q)
            delu = delu - tmp2
        self.delu = self.F.solve(self.F.solve(delu, system="Lt"), system="Pt")
        self.delb = delb
        self.cc_numer = cc
        return cc

    def solve_u(self):
        """``solveU``: ``delu`` with ``delb`` zero; returns ``CcNumer``."""
        self.delb = np.zeros(self.p)
        delu = self.F.solve(self.F.solve(self.Utr - self.u0, system="P"), system="L")
        cc = _sum_sq(delu)
        self.delu = self.F.solve(self.F.solve(delu, system="Lt"), system="Pt")
        self.cc_numer = cc
        return cc

    def beta(self, f=1.0):
        """``beta(f) = beta0 + f * delb``."""
        return self.beta0 + f * self.delb

    def u(self, f=1.0):
        """``u(f) = u0 + f * delu``."""
        return self.u0 + f * self.delu

    def b(self, f=1.0):
        """``b(f) = Lambdat' u(f)``, one column of ``Lambdat`` per entry."""
        u = self.u(f)
        out = np.zeros(self.q)
        for j in range(self.q):
            tmp = 0.0
            for k in range(self.lt_p[j], self.lt_p[j + 1]):
                tmp = _rfma(self.lt_x[k], u[self.lt_i[k]], tmp)
            out[j] = _rfma(1.0, tmp, out[j])
        return out

    def lin_pred(self, f=1.0):
        """``linPred(f) = X beta(f) + Zt' b(f)``."""
        n = self.n
        xb = np.zeros(n)
        _gemv_col(self.X, self.beta(f), xb, 1.0, n)
        b = self.b(f)
        zb = np.zeros(n)
        for j in range(n):
            tmp = 0.0
            for k in range(self.zt_p[j], self.zt_p[j + 1]):
                tmp = _rfma(self.zt_x[k], b[self.zt_i[k]], tmp)
            zb[j] = _rfma(1.0, tmp, 0.0)
        return xb + zb

    def sqr_l(self, f=1.0):
        """``sqrL(f)``: ``u(f)``'s squared norm."""
        return _sum_sq(self.u(f))

    def install_pars(self, f=1.0):
        """``installPars``: ``u0 = u(f)``, ``beta0 = beta(f)``, steps zero."""
        self.u0 = self.u(f)
        self.beta0 = self.beta(f)
        self.delb = np.zeros(self.p)
        self.delu = np.zeros(self.q)


if _MerPredDRs is not None:

    class MerPredRs(_MerPredDRs, _MerPredViews):
        """:class:`hea._rs.MerPredD`, the compiled :class:`MerPredPy`; ``F`` is
        the :class:`hea.sparse.Factor` whose CHOLMOD factor it refactorizes."""

else:
    MerPredRs = None


def wrk_iter(pp, rp, u_only):
    """``internal_glmerWrkIter``: one PIRLS step; returns the penalized
    deviance ``resDev + sqrL(1)``."""
    pp.update_xwts(rp.sqrt_wrk_wt())
    pp.update_decomp()
    pp.update_res(rp.wt_wrk_resp())
    if u_only:
        pp.solve_u()
    else:
        pp.solve()
    rp.update_mu(pp.lin_pred(1.0))
    return rp.res_dev() + pp.sqr_l(1.0)


def _compiled(pp, rp):
    return (
        MerPredRs is not None
        and isinstance(pp, MerPredRs)
        and isinstance(rp, _GlmRespRs)
    )


def pwrss_update(pp, rp, u_only, tol, maxit, trace=None):
    """``pwrssUpdate``: PIRLS to a relative change in the penalized deviance
    below ``tol``, halving a step that raises it or makes it NaN; returns the
    last penalized deviance. ``trace``, when given, is called with ``(event,
    i, pdev)`` before each step (``"begin"``, ``pdev`` ``None``), after it
    (``"step"``), on entering the halving (``"enter_halving"``) and after each
    halving (``"halve"``). The compiled modules run the loop in the extension
    unless there is a trace to call."""
    if trace is None and _compiled(pp, rp):
        return _glmer_pwrss_rs(pp, rp, bool(u_only), float(tol), int(maxit))
    oldpdev = float(np.finfo(float).max)
    pdev = oldpdev
    cvgd = False
    for i in range(maxit):
        if trace is not None:
            trace("begin", i, None)
        olddelu, olddelb = pp.delu.copy(), pp.delb.copy()
        pdev = wrk_iter(pp, rp, u_only)
        if trace is not None:
            trace("step", i, pdev)
        if abs(c_div(oldpdev - pdev, pdev)) < tol:
            cvgd = True
            break
        if math.isnan(pdev) or pdev > oldpdev:
            if trace is not None:
                trace("enter_halving", i, pdev)
            for k in range(20):
                if not (math.isnan(pdev) or pdev > oldpdev):
                    break
                pp.delu = (olddelu + pp.delu) / 2.0
                if not u_only:
                    pp.delb = (olddelb + pp.delb) / 2.0
                rp.update_mu(pp.lin_pred(1.0))
                pdev = rp.res_dev() + pp.sqr_l(1.0)
                if trace is not None:
                    trace("halve", k, pdev)
            if math.isnan(pdev):
                raise RuntimeError("PIRLS loop resulted in NaN value")
            if (pdev - oldpdev) > tol:
                raise RuntimeError(
                    "(maxstephalfit) PIRLS step-halvings failed to reduce "
                    "deviance in pwrssUpdate"
                )
        oldpdev = pdev
    if not cvgd:
        raise RuntimeError("pwrssUpdate did not converge in (maxit) iterations")
    return pdev


def glmer_laplace(pp, rp, u_only, tol, maxit, trace=None):
    """``glmerLaplace``: :func:`pwrss_update`, then the Laplace deviance
    ``ldL2 + sqrL(1) + aic``."""
    pwrss_update(pp, rp, u_only, tol, maxit, trace)
    return rp.laplace(pp.ldl2, pp.ldrx2, pp.sqr_l(1.0))


_SQRT2PI = math.sqrt(2.0 * math.pi)


def _devc_col(fac, u, dev_res):
    """``devcCol``: per level, ``u^2`` plus the level's deviance residuals,
    added in order."""
    ans = u * u
    for i, d in zip(fac.tolist(), dev_res.tolist()):
        ans[i] += d
    return ans


def agq_deviance(pp, rp, gqmat, fac):
    """``glmerAGQ`` after its PIRLS: the adaptive Gauss-Hermite deviance of a
    model with one scalar random-effects term, from the conditional modes
    ``pp`` and ``rp`` hold. ``gqmat`` is ``GHrule``'s ``(z, w, ldnorm)``
    matrix and ``fac`` the 0-based level of each observation."""
    fac = np.asarray(fac, dtype=np.int64)
    if _compiled(pp, rp):
        return _glmer_agq_deviance_rs(
            pp, rp, np.ascontiguousarray(gqmat, dtype=float), fac
        )
    devc0 = _devc_col(fac, pp.u(1.0), rp.dev_resid())
    q = pp.u0.size
    lx = np.asarray(pp.F.L.data, dtype=float)
    if lx.size != q:
        raise ValueError("AGQ only defined for a single scalar random-effects term")
    sd = 1.0 / lx
    mult = np.zeros(q)
    for zknot, w, ldnorm in np.asarray(gqmat, dtype=float).tolist():
        if zknot == 0:
            mult = mult + w
        else:
            pp.u0 = zknot * sd
            rp.update_mu(pp.lin_pred(1.0))
            devc = _devc_col(fac, pp.u(1.0), rp.dev_resid())
            mult = mult + np.exp(-0.5 * (devc - devc0) - ldnorm) * w / _SQRT2PI
    pp.u0 = np.zeros(q)
    rp.update_mu(pp.lin_pred(1.0))
    prod = 1.0
    for m in mult.tolist():
        prod = prod * m
    s = _seq_sum(devc0[0], devc0[1:]) if devc0.size else 0.0
    return _rfma(math.log(prod), -2.0, s + pp.ldl2)


def glmer_agq(pp, rp, tol, maxit, gqmat, fac, trace=None):
    """``glmerAGQ``: :func:`pwrss_update` over ``u``, then
    :func:`agq_deviance`."""
    if np.asarray(fac).size != rp.mu.size:
        raise ValueError("size of fac must match dimension of response vector")
    pwrss_update(pp, rp, True, tol, maxit, trace)
    return agq_deviance(pp, rp, gqmat, fac)


def _use_rs(backend):
    if backend is None:
        return MerPredRs is not None
    if backend == "rs" and MerPredRs is None:
        raise RuntimeError("the compiled extension is not available")
    return backend == "rs"


def make_glmer_pred(X, Zt, lt_p, lt_i, lind, theta, *, backend=None):
    """``merPredD$new`` for a GLMM from the model matrix ``X``, ``Zt``
    (sparse, ``q``-by-``n``), ``Lambdat``'s CSC pattern and ``lind``, the
    0-based ``theta`` index of each of its entries. ``backend`` pins ``"rs"``
    or ``"py"``; by default the extension runs when it is there, and the
    response from :func:`make_glmer_resp` must use the same one."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    Zt = csc_array(Zt)
    Zt.sort_indices()
    zt_p = np.ascontiguousarray(Zt.indptr, dtype=np.int64)
    zt_i = np.ascontiguousarray(Zt.indices, dtype=np.int64)
    zt_x = np.ascontiguousarray(Zt.data, dtype=float)
    lt_p = np.ascontiguousarray(lt_p, dtype=np.int64)
    lt_i = np.ascontiguousarray(lt_i, dtype=np.int64)
    lind = np.ascontiguousarray(lind, dtype=np.int64)
    theta = np.ascontiguousarray(theta, dtype=float)
    if not _use_rs(backend):
        return MerPredPy(X, zt_p, zt_i, zt_x, lt_p, lt_i, lind, theta)
    q = len(lt_p) - 1
    lu_p, lu_i = lamtut_pattern(lt_p, lt_i, zt_p, zt_i, q)
    F = lmer_factor(lu_p, lu_i, q, n)
    pp = MerPredRs(
        np.ascontiguousarray(X.ravel(order="F")),
        n,
        p,
        zt_p,
        zt_i,
        zt_x,
        lt_p,
        lt_i,
        lind,
        np.ascontiguousarray(lu_p, dtype=np.int64),
        np.ascontiguousarray(lu_i, dtype=np.int64),
        theta,
        F._F,
    )
    pp.F = F
    return pp


def make_glmer_resp(fam, y, weights, offset, n, *, backend=None):
    """``glmResp$new`` as ``mkRespMod`` leaves it before ``updateMu``: ``mu``
    and ``eta`` zero and both square-root weights ``sqrt(weights)``. ``fam``
    is the :class:`GlmFamilyCxx`, ``n`` the binomial trials; ``backend`` as
    for :func:`make_glmer_pred`."""
    y = np.ascontiguousarray(y, dtype=float)
    weights = np.ascontiguousarray(weights, dtype=float)
    zero = np.zeros(y.size)
    sw = np.sqrt(weights)
    args = (
        fam,
        y,
        weights,
        np.ascontiguousarray(offset, dtype=float),
        np.ascontiguousarray(n, dtype=float),
        zero,
        zero.copy(),
        sw,
        sw.copy(),
    )
    return _GlmRespRs(*args) if _use_rs(backend) else GlmRespPy(*args)

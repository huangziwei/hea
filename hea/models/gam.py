"""Generalized additive model — a port of mgcv's ``gam()``.

Built on hea.formula's ``parse → expand → materialize / materialize_smooths``
pipeline: the parametric side comes from ``materialize`` (R-canonical
column names); each smooth call (``s``/``te``/``ti``/``t2``) is passed to
``materialize_smooths`` which mirrors mgcv's ``smoothCon(..., absorb.cons=
TRUE, scale.penalty=TRUE)``. Identifiability across nested smooths
(``s(x1) + te(x1, x2)``) is handled by a port of mgcv's ``gam.side`` /
``fixDependence``; rank-deficient designs are dropped to identifiability
like mgcv's ``pls_fit1`` (coef 0 / SE 0 reporting).

Fitting follows gam.fit3/gdi: an inner PIRLS loop (Fisher for canonical
links, full Newton otherwise) whose every solve is the QR of the
augmented matrix ``[√|W|·X; E]`` — ``E`` being ``gam.reparam``'s stable
penalty square root — with gdiPK's SVD correction for negative Newton
weights; an outer analytical-Newton optimization of REML/ML (default)
or GCV/UBRE over ``ρ = log λ`` (plus log φ and family θ for tw()),
seeded at ``initial.spg`` and using ``get_stableS`` for log|Sλ|₊ and
its derivatives. Smooths sharing ``id=`` are linked through mgcv's
L-matrix working parameterization.

Post-fit mirrors mgcv's reporting: Vp/Ve/Vc (sp-uncertainty corrected,
optionally ``edge_correct``-ed), edf/edf1/edf2, the testStat/reTest
smooth p-values (Wood 2013), Fletcher or exp(φ̂) scale by family class,
``predict``/``summary``/``check``/``vcomp``/plotting.

References
----------
Wood (2011), "Fast stable REML and ML estimation of semiparametric GLMs",
JRSS B 73(1), §3-4.
Wood (2013), "On p-values for smooth components of an extended
generalized additive model", Biometrika 100(1).
Wood (2017), *Generalized Additive Models* (2nd ed.), ch. 6.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import math
import warnings
from typing import ClassVar, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.transforms import blended_transform_factory
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.lapack import dgeqrf, dormqr

from .._dispatch import rs_fn
from .._libm import c_div, c_exp, c_log1p
from .._rcall import call_arg_names
from .._rfma import _rfma, _rfma_dot, _rfma_vec
from .._rformat import (
    NA_REAL,
    r_as_character_double,
    r_print_coefmat,
    r_sprintf_g,
)
from .._rlinalg import (
    r_backsolve,
    r_chol,
    r_chol2inv,
    r_crossprod,
    r_matprod,
    r_matprod_safe,
    r_matvec,
    r_norm,
    r_qr,
    r_qr_coef,
    r_qr_fitted,
    r_qr_lapack,
    r_qr_qy,
    r_qr_qy_lapack,
    r_qr_R,
    r_rowsums_xvx,
    r_solve,
    r_svd,
    r_tcrossprod,
)
from .._rpow import _r_pow_scalar, _rpow, r_pmax
from .._rquantile import r_quantile
from .._rsort import revsort
from .._rsum import r_all_equal, r_colsums, r_mean, r_mean_int, r_rowsums, r_sum, r_var
from ..family import (
    Binomial,
    Family,
    Gaussian,
    GeneralFamily,
    Quasi,
    QuasiBinomial,
    _coerce_response,
    _r_eval_family,
)
from ..family import (
    DiscreteX as _DiscreteX,
)
from ..family import (
    bcg as _bcg_family,
)
from ..family import (
    clog as _clog_family,
)
from ..family import (
    cnorm as _cnorm_family,
)
from ..family import (
    cpois as _cpois_family,
)
from ..family import (
    gfam as _gfam_family,
)
from ..family import (
    negbin as _negbin_family,
)
from ..family import (
    tw as _tw_family,
)
from ..family import (
    ziP as _ziP_family,
)
from ..formula import (
    Call,
    SmoothBlock,
    _eval_atom,
    _eval_lhs_series,
    deparse_lines,
    interpret_gam_literals,
    is_matrix_col,
    materialize_smooths,
    normalize_data,
    parse,
    prepare_design,
)
from ..R import distributions as _dist
from ..R import nmath as _nmath
from ..R._shared import match_arg
from ..R.linalg import kappa as _r_kappa
from ..R.rng import RMersenneTwister
from .lm import (
    _NA_ACTIONS,
    _label_top_n,
    _lowess,
    _model_frame_keep_mask,
    _qq_plot,
    _resolve_subset,
    _subset_keep,
)
from .lm import lm as _lm

_pls_fit1_rs = rs_fn("pls_fit1")
_PLS_EMPTY = np.empty(0, dtype=np.float64)
_PLS_RS_MIN_N = 1024

# plot.gam's 1-D confidence-band multiplier. mgcv sets ``clev <- .95`` for a
# 1-D term (plots.r:952) and widens by ``se.mult <- -qnorm((1-clev)/2)``
# (plots.r:1417) — 1.959964, not 2.
_SE_MULT_1D = -float(_nmath.qnorm5((1.0 - 0.95) / 2.0))

__all__ = ["gam", "gam_control"]


def gam_control(
    *,
    epsilon: float = 1e-7,
    maxit: int = 200,
    irls_reg: float = 0.0,
    mgcv_tol: float = 1e-7,
    mgcv_half: int = 15,
    rank_tol: float | None = None,
    newton: dict | None = None,
    nlm: dict | None = None,
    optim: dict | None = None,
    scale_est: str = "fletcher",
    edge_correct: bool | float = False,
    efs_lspmax: float = 15.0,
    efs_tol: float = 0.1,
    efs_maxit: int = 200,
    idLinksBases: bool = True,
    scalePenalty: bool = True,
    nthreads: int = 1,
    keepData: bool = False,
    trace: bool = False,
) -> dict:
    """mgcv's ``gam.control`` (mgcv.r:2476-2533) for ``gam(control=)``.

    Names follow the dots→underscores convention (``scale.est`` →
    ``scale_est``; the ``newton`` sublist keys are ``conv_tol``,
    ``maxNstep``, ``maxSstep``, ``maxHalf``). A plain dict
    with these keys works too — ``gam()`` revalidates through here.

    Wired knobs: ``epsilon``/``maxit`` (inner PIRLS — newton caps the
    effective ε at conv_tol/100, gam.fit3.r:1308), the ``newton`` step
    controls, ``scale_est`` ("fletcher"/"pearson"/"deviance",
    gam.fit3.r:596-606), ``edge_correct`` (was a gam() argument;
    mgcv keeps it in control), ``efs_lspmax``/``efs_tol`` (general-
    family EFS). ``efs_maxit`` caps the EFS outer loop (mgcv's
    ``efsud`` hard-codes ``for (iter in 1:200)``, gam.fit4.r:1493);
    it defaults to **200 to preserve mgcv parity** and is a hea-only
    knob for native fits of hard multi-LP families (≥2 flat shape
    directions) that genuinely need more iterations to satisfy
    ``efs_tol`` — raising it makes hea diverge from mgcv, which still
    stops at 200, so leave it at 200 for cross-engine work.
    ``irls_reg``, ``mgcv_tol``, ``mgcv_half`` and ``rank_tol`` are
    ``magic``'s ridge parameter, convergence tolerance, step-halving limit
    and rank tolerance on the Gaussian additive GCV/UBRE path (``am.fit``,
    mgcv.r:2620); gam.fit3 takes its rank tolerance as eps·100 whatever
    ``rank_tol`` says (gam.fit3.r:133). ``idLinksBases=False`` sets each
    smooth with an ``id`` up on its own data, linking only its smoothing
    parameters. ``nthreads``/``keepData``/``trace`` are accepted no-ops.
    ``scalePenalty=False`` is unported and raises.
    """
    if scale_est not in ("fletcher", "pearson", "deviance"):
        raise ValueError(
            "scale_est must be one of 'fletcher', 'pearson', 'deviance'; "
            f"got {scale_est!r}"
        )
    if not isinstance(edge_correct, bool) and (
        not isinstance(edge_correct, (int, float)) or edge_correct < 0
    ):
        raise ValueError("edge_correct must be logical or a positive number")
    if not (np.isscalar(epsilon) and epsilon > 0):
        raise ValueError("value of epsilon must be > 0")
    if not (np.isscalar(maxit) and maxit > 0):
        raise ValueError("maximum number of iterations must be > 0")
    if not (np.isscalar(irls_reg) and irls_reg >= 0):
        raise ValueError("IRLS regularizing parameter must be a non-negative number.")
    if rank_tol is None:
        rank_tol = float(np.finfo(float).eps ** 0.5)
    elif rank_tol < 0 or rank_tol > 1:
        import warnings

        warnings.warn(
            "silly value supplied for rank_tol: reset to "
            "square root of machine precision.",
            stacklevel=2,
        )
        rank_tol = float(np.finfo(float).eps ** 0.5)
    if scalePenalty is not True:
        raise NotImplementedError(
            "scalePenalty=FALSE is not ported; penalties are always "
            "rescaled like mgcv's default."
        )
    if efs_tol <= 0:
        efs_tol = 0.1  # mgcv's silent reset
    if not (np.isscalar(efs_maxit) and efs_maxit > 0):
        raise ValueError("efs_maxit (EFS iteration cap) must be > 0")
    nt = dict(newton or {})
    newton_full = {
        "conv_tol": float(nt.pop("conv_tol", 1e-6)),
        "maxNstep": float(nt.pop("maxNstep", 5.0)),
        "maxSstep": float(nt.pop("maxSstep", 2.0)),
        "maxHalf": int(nt.pop("maxHalf", 30)),
    }
    if nt:
        raise ValueError(
            f"unknown newton control entries: {sorted(nt)} (accepted: "
            "conv_tol, maxNstep, maxSstep, maxHalf)"
        )
    # nlm defaults (gam.control, mgcv.r:2500-2517): ndigit from epsilon
    # (capped at the IEEE 15), gradtol = 10*epsilon, stepmax 2 (nlm
    # aborts after hitting stepmax 5 consecutive times, so not too
    # small), steptol 1e-4, iterlim 200, no analytic-derivative checks.
    nl = dict(nlm or {})
    ndigit = nl.pop("ndigit", None)
    if ndigit is None or ndigit < 2:
        ndigit = max(2, int(np.ceil(-np.log10(epsilon))))
    ndigit = round(ndigit)
    ndigit_max = int(np.floor(-np.log10(np.finfo(float).eps)))
    ndigit = min(ndigit, ndigit_max)
    stepmax = abs(float(nl.pop("stepmax", 2.0)))
    if stepmax == 0.0:
        stepmax = 2.0
    nlm_full = {
        "ndigit": ndigit,
        "gradtol": abs(float(nl.pop("gradtol", epsilon * 10))),
        "stepmax": stepmax,
        "steptol": abs(float(nl.pop("steptol", 1e-4))),
        "iterlim": abs(int(nl.pop("iterlim", 200))),
        "check_analyticals": bool(nl.pop("check_analyticals", False)),
    }
    if nl:
        raise ValueError(
            f"unknown nlm control entries: {sorted(nl)} (accepted: "
            "ndigit, gradtol, stepmax, steptol, iterlim, "
            "check_analyticals)"
        )
    # optim defaults (gam.control, mgcv.r:2526-2528)
    om = dict(optim or {})
    optim_full = {"factr": abs(float(om.pop("factr", 1e7)))}
    if om:
        raise ValueError(
            f"unknown optim control entries: {sorted(om)} (accepted: factr)"
        )
    return {
        "epsilon": float(epsilon),
        "maxit": int(maxit),
        "irls_reg": float(irls_reg),
        "mgcv_tol": float(mgcv_tol),
        "mgcv_half": int(mgcv_half),
        "rank_tol": float(rank_tol),
        "newton": newton_full,
        "nlm": nlm_full,
        "optim": optim_full,
        "scale_est": scale_est,
        "edge_correct": edge_correct,
        "efs_lspmax": float(efs_lspmax),
        "efs_tol": float(efs_tol),
        "efs_maxit": int(efs_maxit),
        "idLinksBases": bool(idLinksBases),
        "scalePenalty": True,
        "nthreads": int(nthreads),
        "keepData": bool(keepData),
        "trace": bool(trace),
    }


_GAM_CONTROL_DEFAULTS = gam_control()


# ---------------------------------------------------------------------------
# psum.chisq — distribution of a linear combination of chi-squared variables.
#
# mgcv's ``psum.chisq`` (mgcv.r:3466) and its two engines:
# - Davies, R. B. (1980) "The Distribution of a Linear Combination of chi^2
#   Random Variables", AS 155, JRSS-C 29, 323-333, as mgcv's davies.c
#   computes it (Rust kernel ``davies``; the functions below are its twin).
#   Each ``a*b + c`` that clang contracts in R's build of davies.c is one
#   ``_rfma``, the ``pow(2, x)`` it rewrites is ``exp2``, and ``|lb|`` is
#   ordered by R's heapsort ``revsort``, whose tie order ``cfe`` sees.
# - Liu, H., Tang, Y., Zhang, H. H. (2009) "A new chi-square approximation
#   to the distribution of non-negative definite quadratic forms in
#   non-central normal variables", CSDA 53, 853-856 (``liu2``), the
#   fallback when Davies fails.
#
# It is the engine behind ``reTest`` (Wood 2013) and the fractional-rank
# correction inside ``testStat``.
# ---------------------------------------------------------------------------

_davies_rs = rs_fn("davies")
_DAVIES_PI = math.asin(1.0) * 2.0


def _ln1(x: float, first: bool) -> float:
    """davies.c ``ln1``: ``log1p(x)``, or R's ``log1pmx(x)``."""
    return c_log1p(x) if first else _nmath._log1pmx(x)


def _errbd(u: float, sigsq: float, n: list, lb: list, nc: list) -> tuple[float, float]:
    """davies.c ``errbd``: a bound on the tail probability, and the cutoff it
    leaves in ``cx``. Returns ``(bound, cx)``."""
    cx = u * sigsq
    sum1 = u * cx
    u = u * 2.0
    for j in range(len(lb) - 1, -1, -1):
        nj = n[j]
        lj = lb[j]
        ncj = nc[j]
        x = u * lj
        y = 1.0 - x
        cx += c_div(lj * (c_div(ncj, y) + nj), y)
        xy = c_div(x, y)
        sum1 = _rfma(nj, _rfma(x, xy, _ln1(-x, False)), _rfma(ncj * xy, xy, sum1))
    return c_exp(-0.5 * sum1), cx


def _ctff(
    accx: float,
    upn: float,
    mean: float,
    lmin: float,
    lmax: float,
    sigsq: float,
    n: list,
    lb: list,
    nc: list,
) -> tuple[float, float]:
    """davies.c ``ctff``: the cutoff with ``Pr(Q > ctff) < accx`` when
    ``upn > 0``, else ``Pr(Q < ctff) < accx``. Returns ``(ctff, upn)``."""
    u2 = upn
    u1 = 0.0
    c1 = mean
    rb = 2.0 * lmax if u2 > 0 else 2.0 * lmin
    while True:
        eb, c2 = _errbd(u2 / _rfma(u2, rb, 1.0), sigsq, n, lb, nc)
        if eb <= accx:
            break
        u1 = u2
        c1 = c2
        u2 = u2 * 2.0
    while True:
        if c_div(c1 - mean, c2 - mean) >= 0.9:
            break
        u = (u1 + u2) * 0.5
        eb, cst = _errbd(u / _rfma(u, rb, 1.0), sigsq, n, lb, nc)
        if eb > accx:
            u1 = u
            c1 = cst
        else:
            u2 = u
            c2 = cst
    return c2, u2


def _truncation(
    u: float, tausq: float, sigsq: float, n: list, lb: list, nc: list
) -> float:
    """davies.c ``truncation``: a bound on the integration error from
    truncating at ``u``."""
    pi = _DAVIES_PI
    sum1 = 0.0
    prod2 = 0.0
    prod3 = 0.0
    s = 0
    sum2 = (sigsq + tausq) * u * u
    prod1 = 2.0 * sum2
    u = 2.0 * u
    for j in range(len(lb)):
        lj = lb[j]
        ncj = nc[j]
        nj = n[j]
        x = u * lj
        x = x * x
        sum1 += ncj * x / (1.0 + x)
        if x > 1.0:
            prod2 = _rfma(nj, math.log(x), prod2)
            prod3 = _rfma(nj, _ln1(x, True), prod3)
            s = s + int(nj)
        else:
            prod1 = _rfma(nj, _ln1(x, True), prod1)
    sum1 = sum1 * 0.5
    prod2 += prod1
    prod3 += prod1
    x = c_exp(_rfma(prod2, -0.25, -sum1)) / pi
    y = c_exp(_rfma(prod3, -0.25, -sum1)) / pi
    err1 = 1.0 if s == 0 else 2.0 * x / s
    err2 = 2.5 * y if prod3 > 1.0 else 1.0
    err1 = min(err1, err2)
    x = 0.5 * sum2
    err2 = 1.0 if x <= y else c_div(y, x)
    return min(err2, err1)


def _findu(utx: float, accx: float, sigsq: float, n: list, lb: list, nc: list) -> float:
    """davies.c ``findu``: ``u`` with ``truncation(u) < accx`` and
    ``truncation(u / 1.2) > accx``."""
    ut = utx
    u = ut * 0.25
    if _truncation(u, 0.0, sigsq, n, lb, nc) > accx:
        while _truncation(ut, 0.0, sigsq, n, lb, nc) > accx:
            ut = ut * 4.0
    else:
        ut = u
        u = u / 4.0
        while _truncation(u, 0.0, sigsq, n, lb, nc) <= accx:
            ut = u
            u = u / 4.0
    for ai in (2.0, 1.4, 1.2, 1.1):
        u = ut / ai
        if _truncation(u, 0.0, sigsq, n, lb, nc) <= accx:
            ut = u
    return ut


def _integrate(
    nterm: int,
    interv: float,
    tausq: float,
    main: bool,
    c: float,
    sigsq: float,
    n: list,
    lb: list,
    nc: list,
    intl: float,
    ersm: float,
) -> tuple[float, float]:
    """davies.c ``integrate``: ``nterm + 1`` terms at step ``interv`` added
    to ``intl`` and ``ersm``; unless ``main``, the integrand is multiplied by
    ``1 - exp(-tausq u^2 / 2)``."""
    inpi = interv / _DAVIES_PI
    r = len(lb)
    for k in range(nterm, -1, -1):
        u = (k + 0.5) * interv
        sum1 = -2.0 * u * c
        sum2 = abs(sum1)
        sum3 = -0.5 * sigsq * u * u
        for j in range(r - 1, -1, -1):
            nj = n[j]
            x = 2.0 * lb[j] * u
            y = x * x
            sum3 = _rfma(nj * -0.25, _ln1(y, True), sum3)
            y = nc[j] * x / (1.0 + y)
            z = _rfma(nj, math.atan(x), y)
            sum1 += z
            sum2 += abs(z)
            sum3 = _rfma(x * -0.5, y, sum3)
        x = inpi * c_exp(sum3) / u
        if not main:
            x = x * (1.0 - c_exp(-0.5 * tausq * u * u))
        sum1 = math.sin(0.5 * sum1) * x
        sum2 = 0.5 * sum2 * x
        intl += sum1
        ersm += sum2
    return intl, ersm


def _cfe(
    x: float, th: list, ln28: float, n: list, lb: list, nc: list
) -> tuple[float, bool]:
    """davies.c ``cfe``: the coefficient of ``tausq`` in the error of the
    convergence factor at ``x``. Returns ``(coef, fail)``; ``fail`` when its
    exponent passes 100."""
    axl = abs(x)
    sxl = -1.0 if x < 0 else 1.0
    sum1 = 0.0
    for j in range(len(th) - 1, -1, -1):
        t = th[j]
        if lb[t] * sxl > 0.0:
            lj = abs(lb[t])
            axl1 = _rfma(-lj, n[t] + nc[t], axl)
            axl2 = lj / ln28
            if axl1 > axl2:
                axl = axl1
            else:
                axl = min(axl, axl2)
                sum1 = (axl - axl1) / lj
                for k in range(j - 1, -1, -1):
                    sum1 += n[th[k]] + nc[th[k]]
                break
    if sum1 > 100.0:
        return 1.0, True
    return c_div(math.exp2(sum1 * 0.25), _DAVIES_PI * axl * axl), False


def _c_floor_int(x: float) -> int:
    """C's ``(int) floor(x)`` on arm64 (``fcvtzs``): saturating at the
    32-bit range, NaN to 0."""
    if math.isnan(x):
        return 0
    if x >= 2147483647.0:
        return 2147483647
    if x <= -2147483648.0:
        return -2147483648
    return math.floor(x)


def _i32(v: int) -> int:
    """``v`` wrapped to C's 32-bit ``int``, as arm64's integer add wraps."""
    return (v + 2147483648) % 4294967296 - 2147483648


def _davies_py(
    lb: list, nc: list, n: list, sigma: float, c: float, lim: int, acc: float
) -> tuple[float, int]:
    """davies.c ``davies``, the twin of the Rust kernel: ``(c, ifault)`` as it
    leaves them (an invalid parameter leaves ``c`` as given)."""
    ln28 = math.log(2.0) / 8.0
    pi = _DAVIES_PI
    intl = 0.0
    ersm = 0.0
    acc1 = acc
    fail = False
    r = len(lb)
    alb = [abs(v) for v in lb]
    th = list(range(r))
    revsort(alb, th)

    sd = sigsq = sigma * sigma
    lmax = lmin = 0.0
    mean = 0.0
    for j in range(r):
        nj = n[j]
        lj = lb[j]
        ncj = nc[j]
        if nj < 0 or ncj < 0:
            return c, 3
        sd = _rfma(lj * lj, _rfma(nj, 2.0, 4.0 * ncj), sd)
        mean = _rfma(lj, nj + ncj, mean)
        if lmax < lj:
            lmax = lj
        elif lmin > lj:
            lmin = lj
    if sd == 0.0:
        return (1.0 if c > 0.0 else 0.0), 0
    if lmin == 0.0 and lmax == 0.0 and sigma == 0.0:
        return c, 3
    sd = math.sqrt(sd)
    almx = max(lmax, -lmin)

    utx = 16.0 / sd
    up = 4.5 / sd
    un = -up
    utx = _findu(utx, 0.5 * acc1, sigsq, n, lb, nc)
    if c != 0.0 and almx > 0.07 * sd:
        cf, fail = _cfe(c, th, ln28, n, lb, nc)
        tausq = 0.25 * acc1 / cf
        if not fail and _truncation(utx, tausq, sigsq, n, lb, nc) < 0.2 * acc1:
            sigsq = sigsq + tausq
            utx = _findu(utx, 0.25 * acc1, sigsq, n, lb, nc)
    acc1 = 0.5 * acc1

    while True:
        cu, up = _ctff(acc1, up, mean, lmin, lmax, sigsq, n, lb, nc)
        d1 = cu - c
        if d1 < 0.0:
            return 1.0, 0
        cl, un = _ctff(acc1, un, mean, lmin, lmax, sigsq, n, lb, nc)
        d2 = c - cl
        if d2 < 0.0:
            return 0.0, 0
        intv = c_div(2.0 * pi, max(d2, d1))
        x = c_div(utx, intv)
        nt = _c_floor_int(x)
        if x - nt > 0.5:
            nt = _i32(nt + 1)
        x = c_div(3.0, math.sqrt(acc1))
        ntm = _c_floor_int(x)
        if x - ntm > 0.5:
            ntm = _i32(ntm + 1)
        if not nt > ntm * 1.5:
            break
        intv1 = c_div(utx, ntm)
        x = c_div(2.0 * pi, intv1)
        if x <= abs(c):
            break
        cf1, _ = _cfe(c - x, th, ln28, n, lb, nc)
        cf2, fail = _cfe(c + x, th, ln28, n, lb, nc)
        tausq = 0.33 * acc1 / (1.1 * (cf1 + cf2))
        if fail:
            break
        acc1 = acc1 * 0.67
        if ntm > lim:
            return -1.0, 0
        intl, ersm = _integrate(
            ntm, intv1, tausq, False, c, sigsq, n, lb, nc, intl, ersm
        )
        lim = _i32(lim - ntm)
        sigsq = sigsq + tausq
        utx = _findu(utx, 0.25 * acc1, sigsq, n, lb, nc)
        acc1 = 0.75 * acc1

    if nt > lim:
        return -1.0, 1
    intl, ersm = _integrate(nt, intv, 0.0, True, c, sigsq, n, lb, nc, intl, ersm)
    c = 0.5 - intl
    x = ersm + acc / 10.0
    ifault = 0
    j = 1
    for _ in range(4):
        if j * x == j * ersm:
            ifault = 2
        j = j * 2
    return c, ifault


def _r_as_integer(x: float) -> int:
    """R's ``as.integer`` of a double: toward zero, NA (``INT_MIN``) outside
    the ``int`` range or for NaN."""
    if math.isnan(x) or x >= 2147483648.0 or x <= -2147483649.0:
        return -2147483648
    return int(x)


def _davies(
    lb: np.ndarray,
    nc: np.ndarray | None,
    n: np.ndarray | None,
    sigma: float,
    c: float,
    lim: int,
    acc: float,
) -> tuple[float, int]:
    """mgcv's ``.C(C_davies, ...)`` for one ``c``: ``Pr(Q < c)`` with
    ``Q = sum_j lb[j] X_j + sigma X_0``, ``X_j ~ chi^2_{n[j]}(nc[j])``,
    ``X_0 ~ N(0, 1)``, and the fault code. ``n`` holds R's doubles, to which
    ``as.integer`` applies; ``nc = None`` is 0 and ``n = None`` is 1 for every
    term. Returns ``(c, ifault)``."""
    lb = np.ascontiguousarray(lb, dtype=float)
    if nc is not None:
        nc = np.ascontiguousarray(nc, dtype=float)
    if n is not None:
        n = np.ascontiguousarray(n, dtype=float)
    if _davies_rs is not None:
        return _davies_rs(lb, nc, n, sigma, c, lim, acc)
    r = lb.size
    return _davies_py(
        lb.tolist(),
        [0.0] * r if nc is None else nc.tolist(),
        [1.0] * r if n is None else [float(_r_as_integer(v)) for v in n.tolist()],
        sigma,
        c,
        lim,
        acc,
    )


def _liu2(x: float, lam: np.ndarray, h: np.ndarray, lower_tail: bool = False) -> float:
    """mgcv's ``liu2`` (mgcv.r:3500) at one ``x``: Pearson's (Liu et al.
    2009) three-moment chi-squared approximation to
    ``Pr[sum_i lam_i chi^2_{h_i} > x]`` (``< x`` with ``lower_tail``)."""
    lam = np.asarray(lam, dtype=float)
    lh = lam * np.asarray(h, dtype=float)
    muQ = r_sum(lh)
    lh = lh * lam
    c2 = r_sum(lh)
    lh = lh * lam
    c3 = r_sum(lh)
    res = 1.0 + 0.0 * x
    if not x > 0 or c2 <= 0:
        return res
    s1 = c3 / _r_pow_scalar(c2, 1.5)
    s2 = r_sum(lh * lam) / (c2 * c2)
    sigQ = math.sqrt(2.0 * c2)
    t = (x - muQ) / sigQ
    if s1 * s1 > s2:
        a = 1.0 / (s1 - math.sqrt(s1 * s1 - s2))
        delta = s1 * _r_pow_scalar(a, 3.0) - a * a
        l_df = a * a - 2.0 * delta
    else:
        a = c_div(1.0, s1)
        delta = 0.0
        if c3 == 0:
            return res
        l_df = _r_pow_scalar(c2, 3.0) / (c3 * c3)
    muX = l_df + delta
    sigX = math.sqrt(2.0) * a
    return float(
        _dist.pchisq(t * sigX + muX, df=l_df, ncp=delta, lower_tail=lower_tail)
    )


def psum_chisq(
    q: float,
    lb: np.ndarray,
    df: np.ndarray | None = None,
    nc: np.ndarray | None = None,
    sigma: float = 0.0,
    lower_tail: bool = False,
    tol: float = 2e-5,
    nlim: int = 100_000,
) -> float:
    """mgcv's ``psum.chisq`` (mgcv.r:3466) at one ``q``: ``Pr(Q > q)``, or
    ``Pr(Q < q)`` with ``lower_tail``, for ``Q = sum_j lb[j] X_j + sigma Z``
    with ``X_j ~ chi^2_{df[j]}(nc[j])`` and ``Z ~ N(0, 1)``, by Davies'
    method. Its round-off fault (``ifault`` 2) warns and keeps the value;
    any other fault warns and falls back on ``liu2`` when every ``nc`` is 0,
    else NaN. The fallback is in the tail asked for, where mgcv's call takes
    ``liu2``'s upper tail whatever ``lower.tail`` says."""
    lb = np.ascontiguousarray(lb, dtype=float).ravel()
    r = lb.size
    if df is not None:
        df = np.asarray(df, dtype=float).ravel()
        if df.size == 1:
            df = np.repeat(df, r)
    if nc is not None:
        nc = np.asarray(nc, dtype=float).ravel()
        if nc.size == 1:
            nc = np.repeat(nc, r)
    if (df is not None and df.size != r) or (nc is not None and nc.size != r):
        raise ValueError("lengths of lb, df and nc must match")
    if df is not None:
        df = np.rint(df)
        if (df < 1).any():
            raise ValueError("df must be positive integers")
    if np.count_nonzero(lb) == 0:
        raise ValueError("at least one element of lb must be non-zero")
    sigma = 0.0 if sigma < 0 else float(sigma)
    c, ifault = _davies(lb, nc, df, sigma, float(q), int(nlim), float(tol))
    if ifault != 0:
        if ifault == 2:
            warnings.warn("danger of round-off error", stacklevel=2)
            return c if lower_tail else 1.0 - c
        warnings.warn(
            "failure of Davies method, falling back on Liu et al approximtion",
            stacklevel=2,
        )
        if nc is None or not nc.any():
            return _liu2(float(q), lb, np.ones(r) if df is None else df, lower_tail)
        return math.nan
    return c if lower_tail else 1.0 - c


def _r_cat_num(x: float) -> str:
    """R's ``cat(x)`` default scalar formatting: ``getOption("digits")`` = 7
    significant figures with trailing zeros dropped. Used for print.gam's
    ``total =`` and ``{method} score:`` values (which mgcv emits via ``cat``)."""
    return f"{float(x):.7g}"


def _sigfig_decimals(v: float, digits: int) -> int:
    """Decimal places in the ``digits``-significant-figure rendering of ``|v|``
    (R ``scientific()``'s ``nsig - kpower - 1``, floored at 0). ``%.*g`` already
    rounds to ``digits`` sig figs and drops trailing zeros, so its fractional
    width is exactly that count."""
    if v == 0:
        return 0
    s = f"{abs(v):.{digits}g}"
    if "e" in s or "E" in s:  # below 1e-4 / very large
        mant, _, exp = s.partition("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return max(dec - int(exp), 0)
    return len(s.split(".")[1]) if "." in s else 0


def _format_edf_vector(vals: list[float]) -> list[str]:
    """mgcv print.gam's ``format(round(edf, 4), digits = 3, scientific = FALSE)``
    (mgcv.r:2457). R's vector ``format`` picks one decimal count — the most any
    element needs to show 3 significant figures — applies it to all, and
    right-aligns to a common width. So large elements can show >3 sig figs
    (``123.456`` → ``123.5`` when a sibling forces one decimal)."""
    rounded = [round(float(v), 4) for v in vals]
    rgt = max((_sigfig_decimals(v, 3) for v in rounded), default=0)
    strs = [f"{v:.{rgt}f}" for v in rounded]
    width = max((len(s) for s in strs), default=0)
    return [s.rjust(width) for s in strs]


def _pls_qr(
    X: np.ndarray,
    lwork: dict,
    w: np.ndarray,
    z: np.ndarray,
    E_aug: np.ndarray,
    Xtwz: np.ndarray | None = None,
):
    """Penalized least-squares solve via QR of the augmented matrix —
    mgcv's ``pls_fit1`` (gdi.c): never forms X'WX, so the working
    condition number is κ([√W·X; E]) rather than its square.

        min ‖√W(z − Xβ)‖² + β'Sλβ,   E'E = Sλ

    Returns ``(beta, R_upper, log_det, ok)`` with ``R_upper`` a p×p
    triangular factor satisfying ``R'R = X'WX + Sλ`` (a drop-in
    Cholesky-factor replacement, ``lower=False``) and
    ``log_det = log|X'WX + Sλ|``.

    ``Xtwz``: pls_fit1's ``use.wy`` mode (gam.fit4.r:378-390) — the
    rhs formed directly from the finite vector ``wz = W·z`` as
    ``X'wz``, for extended-family rows where ``w ≈ 0`` makes ``z``
    itself non-finite. Algebraically ``Q₁'(√w·z) = R⁻ᵀ·X'Wz``, so it
    substitutes one triangular solve for the orthogonal projection;
    everything downstream (factor, determinant, SVD correction) is
    unchanged.

    Negative Newton weights are handled by gdiPK's SVD correction
    (gdi.c:1816-1901): with ``Q₁`` the data-rows orthogonal factor of
    ``[√|W|·X; E]`` and ``Ĩ Q₁ = U D V'`` its negative-w rows,

        X'WX + Sλ = R'V(I − 2D²)V'R,

    solved through ``(I − 2D²)⁻¹`` and refactored triangular via a
    small QR of ``(I − 2D²)^{1/2}V'R``. Any ``1 − 2d² ≤ 0`` means the
    penalized Hessian is indefinite — return ``ok=False``, mirroring
    pls_fit1's ``n<0`` signal (gam.fit3.r:341 retries the step with
    Fisher weights; gam.fit4.r:392 retries with positive weights).
    """
    pcol = X.shape[1]
    if _pls_fit1_rs is not None and X.shape[0] >= _PLS_RS_MIN_N:
        if Xtwz is not None:
            ok, beta, R_out, ld = _pls_fit1_rs(X, w, E_aug, _PLS_EMPTY, Xtwz, True)
        else:
            ok, beta, R_out, ld = _pls_fit1_rs(X, w, E_aug, z, _PLS_EMPTY, False)
        if not ok:
            return None, None, float("nan"), False
        return beta, R_out, ld, True
    neg = w < 0.0
    any_neg = bool(np.any(neg))
    sqw = np.sqrt(np.abs(w))
    aug = np.vstack([X * sqw[:, None], E_aug])
    if lwork.get("g") is None:
        _, _, wq, _ = dgeqrf(aug, lwork=-1)
        lwork["g"] = int(wq[0])
    qr_f, tau, _, info = dgeqrf(aug, lwork=lwork["g"], overwrite_a=True)
    R = np.triu(qr_f[:pcol])
    diag_R = np.diag(R)
    if info != 0 or (not np.all(np.isfinite(R))) or np.any(diag_R == 0.0):
        return None, None, float("nan"), False

    if not any_neg:
        if Xtwz is not None:
            c = solve_triangular(R, Xtwz, lower=False, trans="T")
        else:
            b_aug = np.concatenate([sqw * z, np.zeros(E_aug.shape[0])])
            if lwork.get("o") is None:
                _, wq, _ = dormqr("L", "T", qr_f, tau, b_aug[:, None], lwork=-1)
                lwork["o"] = int(wq[0])
            cqv, _, _ = dormqr("L", "T", qr_f, tau, b_aug[:, None], lwork=lwork["o"])
            c = cqv[:pcol, 0]
        beta = solve_triangular(R, c, lower=False)
        log_det = 2.0 * float(np.sum(np.log(np.abs(diag_R))))
        if not np.all(np.isfinite(beta)):
            return None, None, float("nan"), False
        sgn = np.where(diag_R < 0, -1.0, 1.0)
        return beta, R * sgn[:, None], log_det, True
    # --- negative Newton weights: eigen determinant correction ------
    # X'WX + Sλ = R'(I − 2·IQ'IQ)R = R'V(I − 2D²)V'R, IQ = Q₁[neg]. Since
    # [√|W|X; E] = QR ⇒ Q₁ = √|W|X·R⁻¹, so IQ'IQ = R⁻ᵀ·(X[neg]'diag|w_neg|·
    # X[neg])·R⁻¹: form the p×p weighted gram and eigendecompose it
    # (V diag(d²) V') directly — never the (n+e)×p economic Q (dorgqr) nor
    # the n_neg×p IQ/SVD. The gauss/log & ig/log pathology takes this path
    # every PIRLS step with n_neg ≫ p; eigh of the p×p gram is ~2.5× the
    # SVD's speed, and U / the SVD's full_matrices padding are never used.
    # The correction V(I−2D²)⁻¹V' is invariant to eigenvector order/sign,
    # so this matches the formed-Q SVD path to ~1e-15 (the rhs uses mgcv's
    # own R⁻ᵀX'Wz use_wy-stable form, gdi.c:3132).
    A = sqw[neg][:, None] * X[neg]  # √|w_neg| · X[neg]
    Y = solve_triangular(R, A.T @ A, lower=False, trans="T")  # R⁻ᵀ·G
    Z = solve_triangular(R, Y.T, lower=False, trans="T").T  # R⁻ᵀGR⁻¹
    evals, V = np.linalg.eigh(0.5 * (Z + Z.T))
    d2 = 1.0 - 2.0 * evals  # eigenvalues of I − 2D²
    if np.any(d2 <= 0.0):
        return None, None, float("nan"), False
    Vt = V.T
    XWz = Xtwz if Xtwz is not None else X.T @ (w * z)
    c = Vt @ solve_triangular(R, XWz, lower=False, trans="T")
    beta = solve_triangular(
        R,
        Vt.T @ (c / d2),
        lower=False,
    )
    if not np.all(np.isfinite(beta)):
        return None, None, float("nan"), False
    M = np.sqrt(d2)[:, None] * (Vt @ R)
    R_corr = np.linalg.qr(M, mode="r")
    dR = np.diag(R_corr)
    if (not np.all(np.isfinite(R_corr))) or np.any(dR == 0.0):
        return None, None, float("nan"), False
    sgn = np.where(dR < 0, -1.0, 1.0)
    R_corr = R_corr * sgn[:, None]
    log_det = 2.0 * float(np.sum(np.log(np.abs(diag_R)))) + float(np.sum(np.log(d2)))
    return beta, R_corr, log_det, True


def _s_lambda(
    slots, p: int, rho: np.ndarray, H_fixed: np.ndarray | None = None
) -> np.ndarray:
    """Assemble the p×p total penalty Sλ = Σ exp(ρᵢ)·S_i (+ the fixed
    penalty ``H_fixed`` when supplied — mgcv's ``totalPenalty``,
    gam.fit3.r:2646, ``St = H + Σ exp(θ_i) S_i``). ``H_fixed`` carries
    the ``min.sp``/``H=`` lower-bound block (mgcv.r:1483-1508); it has no
    smoothing parameter, so it enters the penalty matrix but not its
    ρ-derivatives (those ride the reparam's fixed_penalty root instead).
    Free-function form; ``gam._build_S_lambda`` is a thin bind over the
    model's slots.
    ``gam.reparam`` (gam.fit3.r:9) and gam.fit3's setup; hea factors
    """
    S = np.zeros((p, p))
    for rho_i, slot in zip(rho, slots):
        lam = float(np.exp(rho_i))
        a, b = slot.col_start, slot.col_end
        S[a:b, a:b] += lam * slot.S
    if H_fixed is not None:
        S += H_fixed
    return S


def _reparam_eval(UrS, cache: dict, rho: np.ndarray):
    """gam.reparam at ρ (log|Sλ|+ det/det1/det2 on the fixed range space),
    memoized on ``cache`` for the repeated same-ρ hits within one outer
    evaluation. None ⇔ no reparam basis (UrS is None)."""
    if UrS is None:
        return None
    rho = np.asarray(rho, dtype=float)
    key = rho.tobytes()
    if cache.get("key") == key:
        return cache["val"]
    # ``fixed_penalty`` (min.sp/H=): the LAST UrS entry is the fixed
    # penalty's root (mgcv.r:1928), carried with sp≡1 and no ρ-derivative
    # (get_stableS's M excludes it). Flag stored on the cache at setup.
    out = _gam_reparam(
        UrS, rho, deriv=2, fixed_penalty=cache.get("fixed_penalty", False)
    )
    cache["key"] = key
    cache["val"] = out
    return out


def _penalty_root_of(
    slots,
    p: int,
    UrS,
    reparam_Y,
    keep_cols,
    cache: dict,
    rho: np.ndarray,
    H_fixed: np.ndarray | None = None,
) -> np.ndarray:
    """Square root E (e×p) of Sλ, ``E'E = Sλ`` (mgcv's ``Sr``). Primary
    source is gam.reparam's leakage-free root mapped back to the original
    basis (which already carries the fixed penalty via its last UrS root);
    falls back to an eigen root of the assembled Sλ (+ ``H_fixed``)."""
    if not slots and H_fixed is None:
        return np.zeros((0, p))
    rp = _reparam_eval(UrS, cache, rho)
    if rp is not None and reparam_Y is not None:
        E_full = rp.get("E_orig")
        if E_full is None:
            E_full = rp["E"] @ rp["Qs"].T @ reparam_Y.T
            if keep_cols is not None:
                E_full = E_full[:, keep_cols]
            rp["E_orig"] = E_full
        return E_full
    Sλ = _s_lambda(slots, p, rho, H_fixed=H_fixed)
    Sλ = 0.5 * (Sλ + Sλ.T)
    wv, V = np.linalg.eigh(Sλ)
    w_max = float(wv.max()) if wv.size else 0.0
    if w_max <= 0:
        return np.zeros((0, p))
    keep = wv > w_max * float(np.finfo(float).eps)
    return (V[:, keep] * np.sqrt(wv[keep])).T


def _fit3_no_sps(g3, rho, family) -> dict:
    """gam.outer's fit when nothing is optimized (``gam2objective`` at
    ``L %*% lsp + lsp0``, gam.fit3.r:2166): one deriv-0 gam.fit3 call at the
    fixed log smoothing parameters, from the user's start, with
    ``control$epsilon`` as given; gam.fit4 for an extended family, as
    gam.fit3 hands it over (gam.fit3.r:106)."""
    from ._fit3 import gam_fit3 as _fit3_port

    sname = g3["sname"]
    if g3.get("fit4"):
        from ._fit4 import gam_fit4

        fit = gam_fit4(
            g3["X"],
            g3["y"],
            np.asarray(rho, dtype=float),
            g3["Eb"],
            g3["UrS"],
            family=family,
            weights=g3["weights"],
            start=g3["start"],
            etastart=g3["etastart"],
            mustart=g3["mustart"],
            offset=g3["offset"],
            U1=g3["U1"],
            Mp=g3["Mp"],
            epsilon=g3["epsilon"],
            maxit=g3["maxit"],
            deriv=0,
            gamma=g3["gamma"],
            scale=g3["scale"],
            score_type=g3["score_type"],
            null_coef=g3["null_coef"],
            use_wz=g3["use_wz"],
        )
        fit["score"] = float(fit[sname])
        return fit
    fit = _fit3_port(
        g3["X"],
        g3["y"],
        np.asarray(rho, dtype=float),
        g3["Eb"],
        g3["UrS"],
        family=family,
        weights=g3["weights"],
        start=g3["start"],
        etastart=g3["etastart"],
        mustart=g3["mustart"],
        offset=g3["offset"],
        U1=g3["U1"],
        Mp=g3["Mp"],
        epsilon=g3["epsilon"],
        maxit=g3["maxit"],
        scale_est=g3["scale_est"],
        deriv=0,
        gamma=g3["gamma"],
        scale=g3["scale"],
        score_type=g3["score_type"],
        null_coef=g3["null_coef"],
        n_true=g3["n_true"],
        binom_n=g3["binom_n"],
        x_finite=g3["x_finite"],
        cache=g3["cache"],
    )
    fit["score"] = float(fit[sname])
    return fit


def _np_dev(family, y, mu, wt) -> float:
    """``sum(dev.resids(y, mu, wt))`` by numpy's sum; a mean outside the
    family's range gives NaN, which the caller's step halving handles."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.sum(family.dev_resids(y, mu, wt)))


def _gam_fit3(
    x,
    y,
    rho,
    *,
    slots,
    UrS,
    reparam_Y,
    keep_cols,
    reparam_cache,
    weights,
    start,
    etastart,
    mustart,
    offset,
    family,
    control,
    null_coef,
    binom_n,
    warm_eta,
    scale_fixed_value,
    scale_known,
    pls_lwork,
    H_fixed=None,
):
    """mgcv ``gam.fit3`` (gam.fit3.r:67) — penalized IRLS at log-sp ρ for
    ordinary exponential families. Free monolithic fitter; the extended
    (gam.fit4) and general (gam.fit5) dispatch lives in the caller until
    those fold in. ``null_coef`` is mgcv's get.null.coef baseline; the
    converged predictor is returned in ``eta`` for the caller's warm
    start (gam.fit3.r:1366). ``H_fixed`` is the min.sp/H= fixed penalty
    (already reduced to the kept columns)."""
    link = family.link
    X = x
    off = offset
    n, p = x.shape
    wt = weights
    Sλ = _s_lambda(slots, p, rho, H_fixed=H_fixed)
    Sλ = 0.5 * (Sλ + Sλ.T)
    E_aug = _penalty_root_of(
        slots, p, UrS, reparam_Y, keep_cols, reparam_cache, rho, H_fixed=H_fixed
    )

    mu = (
        family.gam_initialize(y, wt, n=binom_n)
        if binom_n is not None
        else family.gam_initialize(y, wt)
    )
    # User starting values (gam(start=/etastart=/mustart=)) —
    # gam.fit3.r:259-272 precedence: etastart > start > (user
    # mustart, kept past initialize). The null baseline below stays
    # user-independent like get.null.coef's mean(y) (mgcv.r:1863).
    if warm_eta is not None:
        # Warm start from the previous score-eval's converged predictor
        # (mgcv gam.fit3.r:1366) — takes precedence over the user seed,
        # which only seeds the first fit. The null baseline below stays
        # ρ-independent (from null_coef, mgcv get.null.coef).
        eta_warm = warm_eta
        eta = eta_warm - off  # β-only η
        mu = link.linkinv(eta_warm)
    elif mustart is not None:
        mu = np.asarray(mustart, dtype=float)
        if etastart is not None:
            eta_user = np.asarray(etastart, dtype=float)
            eta = eta_user - off  # R's η includes the offset
            mu = link.linkinv(eta_user)
        elif start is not None:
            eta = X @ start  # β-only η
            mu = link.linkinv(eta + off)
        else:
            eta = link.link(mu) - off  # β-only η
    elif etastart is not None:
        eta_user = np.asarray(etastart, dtype=float)
        eta = eta_user - off  # R's η includes the offset
        mu = link.linkinv(eta_user)
    elif start is not None:
        eta = X @ start  # β-only η
        mu = link.linkinv(eta + off)
    else:
        eta = link.link(mu) - off  # β-only η
    beta = np.zeros(p)

    # Null baseline coefficients (mgcv get.null.coef, passed in as
    # null_coef); η_null/μ_null follow (gam.fit3.r:283-285).
    eta_null = X @ null_coef
    mu_null = link.linkinv(eta_null + off)
    # gam.fit3.r:286-292: shrink invalid starting values toward the
    # null η (20 tries, then R's exact refusal). Only reachable with
    # user-supplied values — family mustarts are valid by design.
    if mustart is not None or etastart is not None or start is not None:
        ii = 0
        while not (
            family.validmu(mu)
            and link.valideta(eta + off)
            and bool(np.all(np.isfinite(eta)))
        ):
            ii += 1
            if ii > 20:
                raise ValueError(
                    "Can't find valid starting values: please specify some"
                )
            eta = 0.9 * eta + 0.1 * eta_null
            mu = link.linkinv(eta + off)
    beta_old = null_coef.copy()
    eta_old = eta_null.copy()
    dev = float(np.sum(family.dev_resids(y, mu, wt)))
    old_pdev = float(np.sum(family.dev_resids(y, mu_null, wt))) + float(
        null_coef @ Sλ @ null_coef
    )

    ii = 0
    while not (link.valideta(eta + off) and family.validmu(mu)):
        ii += 1
        if ii > 20:
            raise FloatingPointError("PIRLS init: cannot find valid starting μ̂")
        eta = 0.9 * eta + 0.1 * eta_old
        mu = link.linkinv(eta + off)

    # gam.fit3.r:118: Fisher scoring iff the link is canonical; for
    # non-canonical links the inner loop takes full-Newton (α-weighted)
    # steps, falling back to Fisher for any step where the Newton
    # weights make the penalized Hessian indefinite (gam.fit3.r:341).
    # Both weightings solve the same penalized score equation, so β̂ is
    # invariant — but the iteration path (and step-halving behaviour)
    # follows mgcv's.
    fisher = family.is_canonical
    # control$epsilon with newton()'s conv.tol/100 cap
    # (gam.fit3.r:1308); defaults: min(1e-7, 1e-8) = 1e-8.
    ctrl = control or _GAM_CONTROL_DEFAULTS
    eps = min(ctrl["epsilon"], ctrl["newton"]["conv_tol"] / 100.0)
    max_it = ctrl["maxit"]  # gam.control(maxit = 200)
    scale_abs = scale_fixed_value if scale_known else 1.0
    # gam.fit3.r:227: Gaussian-identity needs exactly one penalized LS
    # solve; mgcv breaks before the pdev bookkeeping ("strictly.additive").
    strictly_additive = isinstance(family, Gaussian) and link.name == "identity"

    conv = False
    boundary = False
    warn_msgs: list[str] = []
    for it in range(1, max_it + 1):
        eta_full = eta + off
        mu_eta_v = link.mu_eta(eta_full)
        V = family.variance(mu)
        if np.any(np.isnan(V)):
            raise FloatingPointError("NAs in V(mu) in PIRLS")
        if np.any(V == 0):
            raise FloatingPointError("0s in V(mu) in PIRLS")
        if np.any(np.isnan(mu_eta_v)):
            raise FloatingPointError("NAs in d(mu)/d(eta) in PIRLS")
        # gam.fit3.r:308 drops zero-weight rows and rows with μ'(η)=0
        # from the working model (`good <- (weights > 0) & (mu.eta.val
        # != 0)`). Vectorized equivalent: w = 0 *and* z = 0 (so w·z is
        # 0, not 0·inf) — identical X'WX and X'Wz.
        good = (wt > 0.0) & (mu_eta_v != 0.0)
        if not np.any(good):
            warn_msgs.append(f"PIRLS: no informative observations at iteration {it}")
            beta = beta_old
            eta = eta_old
            mu = link.linkinv(eta + off)
            break
        safe_mu_eta = np.where(good, mu_eta_v, 1.0)
        if fisher:
            z = np.where(good, eta + (y - mu) / safe_mu_eta, 0.0)
            w = np.where(good, wt * mu_eta_v**2 / V, 0.0)
        else:
            alpha_it = 1.0 + (y - mu) * (
                family.dvar(mu) / V + link.d2link(mu) * mu_eta_v
            )
            alpha_it = np.where(alpha_it == 0.0, np.finfo(float).eps, alpha_it)
            z = np.where(good, eta + (y - mu) / (safe_mu_eta * alpha_it), 0.0)
            w = np.where(good, wt * alpha_it * mu_eta_v**2 / V, 0.0)

        start, _R_it, _ld_it, ok = _pls_qr(X, pls_lwork, w, z, E_aug)
        if (not ok) and not fisher:
            # Newton weights made X'WX+Sλ indefinite — pls_fit1
            # signals this (oo$n<0) and gam.fit3 redoes the step with
            # Fisher weights (gam.fit3.r:341-352).
            z = np.where(good, eta + (y - mu) / safe_mu_eta, 0.0)
            w = np.where(good, wt * mu_eta_v**2 / V, 0.0)
            start, _R_it, _ld_it, ok = _pls_qr(X, pls_lwork, w, z, E_aug)
        if not ok:
            A = (X.T * w) @ X + Sλ
            A = 0.5 * (A + A.T)
            ridge = 1e-8 * np.trace(A) / p
            A_chol_r, lower_r = cho_factor(
                A + ridge * np.eye(p),
                lower=True,
                overwrite_a=False,
            )
            start = cho_solve((A_chol_r, lower_r), X.T @ (w * z))
        if np.any(~np.isfinite(start)):
            # mgcv warns and bails out of the main loop with conv=FALSE
            # (gam.fit3.r:358-363). Keep the last consistent iterate so
            # the outer Newton sees a finite (rejectable) score.
            warn_msgs.append(f"PIRLS: non-finite coefficients at iteration {it}")
            break
        eta_new = X @ start  # β-only η
        mu_new = link.linkinv(eta_new + off)
        dev_new = _np_dev(family, y, mu_new, wt)
        pen_new = float(start @ Sλ @ start)

        # "inner loop 1" (gam.fit3.r:372-396): non-finite deviance →
        # halve toward the previous iterate until finite.
        if not np.isfinite(dev_new):
            warn_msgs.append("PIRLS: step size truncated due to divergence")
            ii = 0
            while not np.isfinite(dev_new):
                ii += 1
                if ii > max_it:
                    raise FloatingPointError("inner loop 1; can't correct step size")
                start = 0.5 * (start + beta_old)
                eta_new = 0.5 * (eta_new + eta_old)
                mu_new = link.linkinv(eta_new + off)
                dev_new = _np_dev(family, y, mu_new, wt)
            boundary = True
            pen_new = float(start @ Sλ @ start)

        # "inner loop 2" (gam.fit3.r:397-413): η/μ left the valid
        # region → halve toward the previous iterate.
        if not (link.valideta(eta_new + off) and family.validmu(mu_new)):
            warn_msgs.append("PIRLS: step size truncated: out of bounds")
            ii = 0
            while not (link.valideta(eta_new + off) and family.validmu(mu_new)):
                ii += 1
                if ii > max_it:
                    raise FloatingPointError("inner loop 2; can't correct step size")
                start = 0.5 * (start + beta_old)
                eta_new = 0.5 * (eta_new + eta_old)
                mu_new = link.linkinv(eta_new + off)
            boundary = True
            pen_new = float(start @ Sλ @ start)
            dev_new = _np_dev(family, y, mu_new, wt)

        pdev_new = dev_new + pen_new

        # "inner loop 3" (gam.fit3.r:421-443): penalized deviance rose
        # above the divergence threshold → halve until it comes back.
        div_thresh = 10.0 * (0.1 + abs(old_pdev)) * (np.finfo(float).eps ** 0.5)
        if pdev_new - old_pdev > div_thresh:
            if it == 1:
                # Immediate divergence: shrink toward the null baseline
                # (gam.fit3.r:427-429). A no-op unless a start= arrives
                # (Tier 3): beta_old/eta_old are initialized at null.
                beta_old = null_coef.copy()
                eta_old = eta_null.copy()
            ii = 0
            while pdev_new - old_pdev > div_thresh:
                ii += 1
                if ii > 100:
                    raise FloatingPointError("inner loop 3; can't correct step size")
                start = 0.5 * (start + beta_old)
                eta_new = 0.5 * (eta_new + eta_old)
                mu_new = link.linkinv(eta_new + off)
                if not (link.valideta(eta_new + off) and family.validmu(mu_new)):
                    continue
                dev_new = _np_dev(family, y, mu_new, wt)
                pen_new = float(start @ Sλ @ start)
                pdev_cand = dev_new + pen_new
                pdev_new = pdev_cand if np.isfinite(pdev_cand) else np.inf

        beta = start
        eta = eta_new
        mu = mu_new
        dev = dev_new
        pen = pen_new

        if strictly_additive:
            conv = True
            break

        # Convergence (gam.fit3.r:447-462): small pdev change, then
        # confirm with the penalized-deviance gradient at the new β —
        # the implicit differentiation in the score derivatives needs
        # the inner problem solved to gradient-level accuracy, and pdev
        # can stall one halving short of that.
        if abs(pdev_new - old_pdev) < eps * (scale_abs + abs(pdev_new)):
            grad = 2.0 * (X.T @ (w * (eta_new - z))) + 2.0 * (Sλ @ start)
            if float(np.max(np.abs(grad))) > eps * (abs(pdev_new) + scale_abs):
                old_pdev = pdev_new
                beta_old = start.copy()
                eta_old = eta_new.copy()
            else:
                conv = True
                break
        else:
            old_pdev = pdev_new
            beta_old = start.copy()
            eta_old = eta_new.copy()

    if not conv:
        warn_msgs.append("PIRLS algorithm did not converge")
    if boundary:
        warn_msgs.append("PIRLS algorithm stopped at boundary value")

    # Final consistent state (recompute w, z, alpha at converged β̂ for
    # downstream derivative routines — they expect these exact values).
    # PIRLS inner loop above used Fisher W (matches mgcv gam.fit3.r:270).
    # For the analytical score (REML / GCV) and its ρ-derivatives we use
    # the Newton-form "exact" W = α · μ_η² / V (Wood 2011). At the
    # PIRLS-converged β̂ both Fisher and Newton solve the same penalized-
    # score equation (so β̂ is invariant), but the log|X'WX + Sλ| term
    # and the chain-rule ingredients (dw/dη, d²w/dη²) depend on which
    # W enters. mgcv's score computation uses Newton W; we evaluate α
    # at the Fisher-converged β̂ here so downstream code sees Newton W.
    eta_full = eta + off
    mu_eta_v = link.mu_eta(eta_full)
    V = family.variance(mu)
    d2g = link.d2link(mu)
    good = (wt > 0.0) & (mu_eta_v != 0.0)
    safe_mu_eta = np.where(good, mu_eta_v, 1.0)
    alpha = 1.0 + (y - mu) * (family.dvar(mu) / V + d2g * mu_eta_v)
    alpha = np.where(alpha == 0.0, np.finfo(float).eps, alpha)
    # offset-stripped working response; w = wf·α with the Fisher part
    # wf = wt·μ'²/V carrying the prior weights (gam.fit3.r:512-515).
    z = np.where(good, eta + (y - mu) / (safe_mu_eta * alpha), 0.0)
    w = np.where(good, wt * alpha * mu_eta_v**2 / V, 0.0)
    # mgcv keeps the *signed* Newton weights in the score machinery —
    # gam.fit3.r:505-515 passes w = wf·α (negatives included) to gdi1,
    # which handles them via gdiPK's SVD determinant correction
    # (gdi.c:1816-1901). ``_pls_qr`` is that machinery: the factor is
    # built from the augmented QR of [√|W|·X; E] (κ, not κ²) with the
    # (I−2D²) correction for negative rows, and
    # log|X'WX+S| = 2Σlog|R_ii| + log|I−2D²| exactly. The *indefinite*
    # corner (some 1−2d² ≤ 0, where gdi clamps to a pseudo-determinant
    # basis) is still not carried through the derivative chain — that
    # rare corner falls back to Fisher weights (a deliberate residual).
    is_fisher_fallback = False
    _b_fin, R_fin, log_det_A, ok = _pls_qr(X, pls_lwork, w, z, E_aug)
    if (not ok) and np.any(w < 0):
        alpha = np.ones(n)
        z = np.where(good, eta + (y - mu) / safe_mu_eta, 0.0)
        w = np.where(good, wt * mu_eta_v**2 / V, 0.0)
        is_fisher_fallback = True
        _b_fin, R_fin, log_det_A, ok = _pls_qr(X, pls_lwork, w, z, E_aug)
    if ok:
        A_chol, lower = R_fin, False
    else:
        A = (X.T * w) @ X + Sλ
        A = 0.5 * (A + A.T)
        ridge = 1e-8 * np.trace(A) / p
        A_chol, lower = cho_factor(
            A + ridge * np.eye(p),
            lower=True,
            overwrite_a=False,
        )
        log_det_A = 2.0 * float(np.log(np.abs(np.diag(A_chol))).sum())

    eta_full = eta + off
    return _FitState(
        beta=beta,
        dev=dev,
        pen=pen,
        A_chol=A_chol,
        A_chol_lower=lower,
        S_full=Sλ,
        log_det_A=log_det_A,
        eta=eta_full,
        mu=mu,
        w=w,
        z=z,
        alpha=alpha,
        is_fisher_fallback=is_fisher_fallback,
        converged=conv,
        boundary=boundary,
        warn=warn_msgs,
        E_aug=E_aug,
    )


def _S_pinv(S_full, penalty_rank):
    """Pseudo-inverse of Sλ on its fixed range space.

    mgcv's ``gam.reparam`` (gam.fit3.r:9) returns the penalty
    log-determinant and its ρ-derivatives as ``det``/``det1``/``det2``;
    this computes them from the eigen-reduced Sλ.
    """
    r = penalty_rank
    if r <= 0:
        return np.zeros_like(S_full)
    Sλ = 0.5 * (S_full + S_full.T)
    w, V = np.linalg.eigh(Sλ)
    order = np.argsort(w)[::-1]
    w_top = np.clip(w[order[:r]], 1e-300, None)
    V_top = V[:, order[:r]]
    return (V_top / w_top) @ V_top.T


def _make_K(A_chol, A_chol_lower, X):
    """K (n × p) such that ``K K' = X · A⁻¹ · X'`` — the n × p factor
    of the unweighted hat matrix. Mirrors mgcv's ``K = Q1`` from
    ``gdiPK`` (gdi.c:1691): the n-rows of the orthogonal factor of
    the augmented QR ``[√W X; rt(Sλ)] = Q R``, satisfying
    ``R'R = X'WX + Sλ`` and ``K K' = √W X (X'WX+Sλ)⁻¹ X' √W``.
    """
    if A_chol_lower:
        K_T = solve_triangular(A_chol, X.T, lower=True)
    else:
        K_T = solve_triangular(A_chol, X.T, lower=False, trans="T")
    return K_T.T


def _dbeta_drho(fit, rho, slots, p):
    """Implicit-function-theorem derivative ∂β̂/∂ρ_k at PIRLS-converged β̂.

    Differentiating the penalized score ``∂ℓ/∂β − Sλ β̂ = 0`` in ρ_k gives
    ``∂β̂/∂ρ_k = −λ_k H⁻¹ S_k β̂`` with ``H = X'WX + Sλ`` (Newton weights).
    Returns a (p, n_sp) array. mgcv computes this inside the single
    ``gdi1`` C call (gdi.c) that ``gam.fit3`` makes at gam.fit3.r:550.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((p, 0))
    sp = np.exp(rho)
    out = np.empty((p, n_sp))
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        Sk_beta_full = np.zeros(p)
        Sk_beta_full[a:b] = slot.S @ fit.beta[a:b]
        Ainv_Skb = cho_solve((fit.A_chol, fit.A_chol_lower), Sk_beta_full)
        out[:, k] = -sp[k] * Ainv_Skb
    return out


def _fit_link_derivs(fit, family):
    """``(μ_eta, V, V', V'', V''', g'', g''', g'''')`` at the converged
    (μ, η), computed ONCE and cached on the fit. The Newton weight-
    derivative chain (``_dw_deta``/``_d2w_deta2``) otherwise recomputes
    these family/link derivatives independently each call though they
    depend only on the shared converged predictor — mgcv evaluates them
    once per ``gam.fit3`` (gdi1). Bit-identical to the separate calls
    (``d234link``'s g'',g''' equal ``d23link``'s for every link)."""
    c = fit._lderivs
    if c is None:
        link = family.link
        mu = fit.mu
        mu_eta = link.mu_eta(fit.eta)
        g2, g3, g4 = link.d234link(mu)
        c = fit._lderivs = (
            mu_eta,
            family.variance(mu),
            family.dvar(mu),
            family.d2var(mu),
            family.d3var(mu),
            g2,
            g3,
            g4,
        )
    return c


def _ml_logdet_adj(fit, Mp):
    """Adjustment to convert log|H+S| (REML) → log|H_pp+S_pp| (ML).
    Direct port of mgcv ``MLpenalty1`` (gdi.c:1532-1680): for ML the
    Laplace approximation marginalises only over the range of Sλ,
    dropping the Mp null-space columns of the QR factor R before the
    log-determinant; REML uses the full Hessian.
    """
    Mp = int(Mp)  # null-space dim (a count); callers may pass float
    if Mp == 0:
        return 0.0, None, None
    Sλ_sym = 0.5 * (fit.S_full + fit.S_full.T)
    _w, V = np.linalg.eigh(Sλ_sym)
    U_n = V[:, :Mp]
    B = cho_solve((fit.A_chol, fit.A_chol_lower), U_n)
    M = U_n.T @ B
    sign, logdet_M = np.linalg.slogdet(M)
    if sign <= 0 or not np.isfinite(logdet_M):
        return 0.0, None, None
    M_inv = np.linalg.inv(M)
    return float(logdet_M), M_inv, B


def _profile_log_phi_fixed_sp(fit, log_phi0, Mp, gamma, wt, y, family, reml_ind):
    """Minimize the (RE)ML criterion over log φ at fixed ρ — the 1-D
    analogue of mgcv's newton() run when every sp is user-fixed and
    the scale is free (the lsp vector is then just [log φ],
    gam.fit3.r:121-123).
    Its gradient and curvature are gam.fit3.r:629-631's
    dlr.dlphi/d2lr.d2lphi rows after the φ ↔ log φ chain rule. Newton
    steps are clamped to mgcv's maxNstep = 5 and halved while the
    criterion rises, with a gradient step where the φ-curvature is not
    convex (Tweedie series tails).
    """
    Dp = float(fit.dev + fit.pen)
    Mp = float(Mp)

    def score_g_h(lp: float):
        phi = float(np.exp(lp))
        ls0, ls1, ls2 = (float(v) for v in family.ls(y, wt, phi)[:3])
        v2 = (Dp / phi - 2.0 * ls0) / gamma - reml_ind * Mp * float(
            np.log(2.0 * np.pi * phi)
        )
        g = (-Dp / phi - 2.0 * ls1) / gamma - reml_ind * Mp
        h = (Dp / phi - 2.0 * ls2) / gamma
        return v2, g, h

    lp = float(log_phi0)
    v2, g, h = score_g_h(lp)
    for _ in range(100):
        if abs(g) <= 1e-9 * (1.0 + abs(v2)):
            break
        step = (-g / h) if h > 0.0 else (-np.sign(g))
        step = float(np.clip(step, -5.0, 5.0))  # newton maxNstep
        lp_new = lp + step
        v2_new, g_new, h_new = score_g_h(lp_new)
        ii = 0
        while (not np.isfinite(v2_new)) or v2_new > v2:
            ii += 1
            if ii > 30:
                break
            step *= 0.5
            lp_new = lp + step
            v2_new, g_new, h_new = score_g_h(lp_new)
        if (not np.isfinite(v2_new)) or v2_new > v2:
            break  # no improving step
        if abs(v2 - v2_new) <= 1e-12 * (1.0 + abs(v2)):
            lp, v2, g, h = lp_new, v2_new, g_new, h_new
            break
        lp, v2, g, h = lp_new, v2_new, g_new, h_new
    return lp


def _dDp_drho(fit, rho, slots):
    """∂Dp/∂ρ_k at PIRLS-converged β̂. Length-n_sp.

    mgcv computes this inside the single ``gdi1`` C call (gdi.c) that
    ``gam.fit3`` makes at gam.fit3.r:550; ``deriv = 2`` adds the
    second-derivative block.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros(0)
    sp = np.exp(rho)
    out = np.empty(n_sp)
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        beta_k = fit.beta[a:b]
        out[k] = sp[k] * float(beta_k @ slot.S @ beta_k)
    return out


def _db_drho(rho, beta, A_chol, A_chol_lower, slots, p):
    """Analytical ∂β/∂ρ_k = -exp(ρ_k)·A⁻¹ S_k β, returned as (p, n_sp).

    mgcv computes this inside the single ``gdi1`` C call (gdi.c) that
    ``gam.fit3`` makes at gam.fit3.r:550; ``deriv = 2`` adds the
    second-derivative block.
    """
    n_sp = len(slots)
    db = np.zeros((p, n_sp))
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        sp_k = float(np.exp(rho[k]))
        v = np.zeros(p)
        v[a:b] = -sp_k * (slot.S @ beta[a:b])
        db[:, k] = cho_solve((A_chol, A_chol_lower), v)
    return db


def _dlog_det_S_drho(rho, S_pinv=None, S_full=None, *, slots, p, penalty_rank):
    """∂log|Sλ|+/∂ρ_k = λ_k · tr(S⁺ S_k). Length-n_sp.

    mgcv's ``gam.reparam`` (gam.fit3.r:9) returns the penalty
    log-determinant and its ρ-derivatives as ``det``/``det1``/``det2``;
    this computes them from the eigen-reduced Sλ.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros(0)
    if S_pinv is None:
        if S_full is None:
            S_full = _s_lambda(slots, p, rho)
        S_pinv = _S_pinv(S_full, penalty_rank)
    sp = np.exp(rho)
    out = np.empty(n_sp)
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        tr_SpinvSk = float(np.einsum("ij,ji->", S_pinv[a:b, a:b], slot.S))
        out[k] = sp[k] * tr_SpinvSk
    return out


def _d2log_det_S_drho_drho(rho, S_pinv=None, S_full=None, *, slots, p, penalty_rank):
    """∂²log|Sλ|+/∂ρ_i∂ρ_j Hessian. Shape ``(n_sp, n_sp)``.

    mgcv's ``gam.reparam`` (gam.fit3.r:9) returns the penalty
    log-determinant and its ρ-derivatives as ``det``/``det1``/``det2``;
    this computes them from the eigen-reduced Sλ.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((0, 0))
    if S_pinv is None:
        if S_full is None:
            S_full = _s_lambda(slots, p, rho)
        S_pinv = _S_pinv(S_full, penalty_rank)
    sp = np.exp(rho)
    SpinvS_block: list[np.ndarray] = []
    tr_SpinvS = np.zeros(n_sp)
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        SpinvS_block.append(S_pinv[:, a:b] @ slot.S)
        tr_SpinvS[k] = float(np.einsum("ij,ji->", S_pinv[a:b, a:b], slot.S))
    H = np.zeros((n_sp, n_sp))
    for i in range(n_sp):
        a_i, b_i = slots[i].col_start, slots[i].col_end
        for j in range(i, n_sp):
            a_j, b_j = slots[j].col_start, slots[j].col_end
            tr_SpSiSpSj = float(
                np.einsum(
                    "ab,ba->",
                    SpinvS_block[i][a_j:b_j, :],
                    SpinvS_block[j][a_i:b_i, :],
                )
            )
            H[i, j] = H[j, i] = -sp[i] * sp[j] * tr_SpSiSpSj
        H[i, i] += sp[i] * tr_SpinvS[i]
    return H


def _pearson_and_deriv(rho, fit, deriv=True, *, family, wt, y, slots, X, p):
    """Raw Pearson statistic ``P = Σ wᵢ(yᵢ−μᵢ)²/V(μᵢ)`` and (when
    ``deriv``) its ρ-gradient ``∂P/∂ρ`` (length n_sp), at PIRLS-
    converged β̂.
    mgcv's ``oo$P``/``oo$P1`` from ``pearson2`` (gdi.c:1207-1255). For
    the GCV/GACV path this is the raw statistic; the P-REML/P-ML scale is
    ``P/(n−Mp)`` (gdi.c:2696-2703, unpenalized ``i=0``), see
    ``_phi_pearson``.
    """
    n_sp = len(slots)
    if fit.is_working_gaussian:
        # bam reduced fit: on the gaussian working problem (V ≡ 1, prior
        # w absorbed into R) the Pearson statistic IS the working RSS —
        # gam.fit3's gaussian pearson ≡ dev, and bam threads the same
        # rss.extra into both (bam.r:1270-1271), so P = fit.dev exactly.
        # Its ρ-derivative is the deviance derivative: at the normal
        # equations R'(f−Rβ̂) = Sλβ̂, so ∂P/∂ρ_k = −2·(Sλβ̂)'·∂β̂/∂ρ_k —
        # all p-space (the length-n response quantities do not exist on
        # the reduced problem).
        P = float(fit.dev)
        if not deriv or n_sp == 0:
            return P, (np.zeros(n_sp) if deriv else None)
        db_drho = _dbeta_drho(fit, rho, slots, p)  # (p, n_sp)
        Slb = fit.S_full @ fit.beta  # (p,)
        return P, -2.0 * (Slb @ db_drho)  # (n_sp,)
    mu = fit.mu
    V = family.variance(mu)
    r = y - mu
    P = float(np.sum(wt * r * r / V))
    if not deriv or n_sp == 0:
        return P, (np.zeros(n_sp) if deriv else None)
    Vp = family.dvar(mu)
    me = family.link.mu_eta(fit.eta)
    dP_deta = -(wt * r / V) * (2.0 + r * Vp / V) * me  # (n,)
    dP_deta = np.where(np.isfinite(dP_deta), dP_deta, 0.0)
    db_drho = _dbeta_drho(fit, rho, slots, p)  # (p, n_sp)
    deta_drho = X @ db_drho  # (n, n_sp)
    return P, dP_deta @ deta_drho  # (n_sp,)


def _fisher_view(fit, *, family, family_mgcv_extended, y, wt, X, pls_lwork, n):
    """Return a Fisher-W view of a PIRLS-converged fit.
    ``W_F = μ_η²/V`` (gam.fit3.r:644), while the REML log|H+S| term
    """
    eta = fit.eta
    mu = fit.mu
    if fit.is_fisher_fallback:
        return fit
    if family_mgcv_extended:
        # gam.fit4.r:564: wf = pmax(0, ½·EDeta2) — the expected
        # deviance curvature. For exponential-family deviances this
        # equals wt·μ'²/V; for scat it does not.
        dd = family.dDeta(y, mu, wt, family.get_theta(), level=0)
        W_F = np.maximum(0.0, 0.5 * np.asarray(dd["EDeta2"], dtype=float))
        W_F = np.where(np.isfinite(W_F) & (wt > 0.0), W_F, 0.0)
    else:
        mu_eta = family.link.mu_eta(eta)
        V = family.variance(mu)
        # wf = wt·μ'²/V (gam.fit3.r:512/644) — prior weights included;
        # zero-weight rows stay excluded (μ'=0 rows zero out by
        # algebra).
        W_F = np.where(wt > 0.0, wt * mu_eta**2 / V, 0.0)
    if np.allclose(W_F, fit.w):
        return fit
    if fit.E_aug is not None:
        _b, A_F_chol, log_det_A_F, ok = _pls_qr(
            X,
            pls_lwork,
            W_F,
            fit.z,
            fit.E_aug,
        )
        lower = False
    else:
        ok = False
    if not ok:
        sqW_F = np.sqrt(W_F)
        Xw = X * sqW_F[:, None]
        A_F = Xw.T @ Xw + fit.S_full
        A_F = 0.5 * (A_F + A_F.T)
        A_F_chol, lower = cho_factor(A_F, lower=False)
        log_det_A_F = 2.0 * float(np.sum(np.log(np.abs(np.diag(A_F_chol)))))
    return _FitState(
        beta=fit.beta,
        dev=fit.dev,
        pen=fit.pen,
        A_chol=A_F_chol,
        A_chol_lower=lower,
        S_full=fit.S_full,
        log_det_A=log_det_A_F,
        eta=eta,
        mu=mu,
        w=W_F,
        z=fit.z,
        alpha=np.ones(n),
        is_fisher_fallback=True,
        converged=fit.converged,
        boundary=fit.boundary,
        warn=fit.warn,
        E_aug=fit.E_aug,
    )


def _Dd(fit, level, *, family, y, wt):
    """Cached raw ``family.Dd`` (μ-space deviance table) at the converged
    fit. Shared by :meth:`_dDeta` (passed in as ``dd=``) and the raw-``Dd``
    consumer :meth:`_db_dtheta_fam` so the per-obs ``Dd`` is computed ONCE
    per (fit, level) — a cached higher level is a superset → serves
    lower-level reads. Pure function of the converged fit ⇒ 0-ulp. (``Dd``
    takes ``(y, mu, θ, wt)`` — note the order differs from ``dDeta``.)
    Keyed on the EXACT level (a higher level is NOT a safe substitute — e.g.
    ziP's ``Dd`` omits ``EDmu2th`` and has level-dependent keys), which still
    """
    cache = fit._ddraw
    if cache is None:
        cache = fit._ddraw = {}
    elif cache.get(level) is not None:
        return cache[level]
    res = family.Dd(y, fit.mu, family.get_theta(), wt, level=level)
    cache[level] = res
    return res


def _dDeta(fit, level, *, family, y, wt):
    """Cached ``family.dDeta`` at the converged fit. The REML grad/Hessian,
    ``db.drho``/``d2b.drho`` and ``_dw_deta``/``_d2w_deta2`` each call
    ``dDeta`` with the SAME ``(y, fit.mu, wt, θ)`` — recomputing the per-obs
    ``Dd`` table (the extended-family #1 cost). Profiling a tw fit found 62%
    of the ``Dd`` calls were redundant repeats; memoising on the FitState by
    level removes them (a cached higher level is a superset → serves
    lower-level reads). Computes via the shared raw-``Dd`` cache so a single
    ``Dd`` feeds both the η-transform and raw-``Dd`` consumers. Pure
    function of the converged fit ⇒ 0-ulp; the gam.fit4 analog of the
    ``_dwdeta``/``_lderivs`` caches. Keyed on the EXACT level (see
    """
    cache = fit._ddeta
    if cache is None:
        cache = fit._ddeta = {}
    elif cache.get(level) is not None:
        return cache[level]
    res = family.dDeta(
        y,
        fit.mu,
        wt,
        family.get_theta(),
        level,
        dd=_Dd(fit, level, family=family, y=y, wt=wt),
    )
    cache[level] = res
    return res


def _dw_deta(fit, *, y, family_mgcv_extended, family, wt):
    """∂w_i/∂η_i at PIRLS-converged β̂. Length-n.

    mgcv computes this inside the single ``gdi1`` C call (gdi.c) that
    ``gam.fit3`` makes at gam.fit3.r:550; ``deriv = 2`` adds the
    second-derivative block.
    """
    if fit._dwdeta is not None:
        return fit._dwdeta
    if fit.is_working_gaussian:
        # bam reduced fit: the working family is gaussian-identity
        # (bam.r:932), so dW/dη ≡ 0 exactly. Length-p (= len(beta), the
        # compressed row count) so consumers broadcasting against the
        # p×p reduced design line up — same rationale as bam's
        # `_dw_deta` method override.
        res = np.zeros(len(fit.beta))
        fit._dwdeta = res
        return res
    mu = fit.mu
    w = fit.w
    alpha = fit.alpha

    if family_mgcv_extended:
        dd = _dDeta(fit, 1, family=family, y=y, wt=wt)
        d3 = 0.5 * np.asarray(dd["Deta3"], dtype=float)
        res = np.where((w != 0.0) & np.isfinite(d3), d3, 0.0)
        fit._dwdeta = res
        return res

    mu_eta, V, Vp, Vpp, _Vppp, g2, g3, _g4 = _fit_link_derivs(fit, family)

    if fit.is_fisher_fallback:
        alpha_prime_over_alpha = np.zeros_like(mu)
    else:
        B = Vp / V + g2 * mu_eta
        Bp = Vpp / V - (Vp / V) ** 2 + g3 * mu_eta - g2**2 * mu_eta**2
        alpha_prime = -B + (y - mu) * Bp
        alpha_prime_over_alpha = alpha_prime / alpha

    dlogw_dmu = alpha_prime_over_alpha - 2.0 * g2 * mu_eta - Vp / V
    res = w * mu_eta * dlogw_dmu
    fit._dwdeta = res
    return res


def _d2beta_drho_drho(
    fit,
    rho,
    db_drho=None,
    dw_deta=None,
    *,
    slots,
    p,
    X,
    y,
    family_mgcv_extended,
    family,
    wt,
):
    """∂²β̂/∂ρ_l∂ρ_k at PIRLS-converged β̂. Returns a (p, n_sp, n_sp) array.

    mgcv computes this inside the single ``gdi1`` C call (gdi.c) that
    ``gam.fit3`` makes at gam.fit3.r:550; ``deriv = 2`` adds the
    second-derivative block.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((p, 0, 0))
    if db_drho is None:
        db_drho = _dbeta_drho(fit, rho, slots, p)
    sp = np.exp(rho)
    v = X @ db_drho  # (n, n_sp): v_l = X·dβ_l

    if dw_deta is None:
        dw_deta = _dw_deta(
            fit, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
        )

    Skdb_full = np.zeros((n_sp, p, n_sp))
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        for ll in range(n_sp):
            Skdb_full[k, a:b, ll] = slot.S @ db_drho[a:b, ll]

    out = np.empty((p, n_sp, n_sp))
    for k in range(n_sp):
        for m in range(k, n_sp):
            rhs_W = X.T @ (dw_deta * v[:, m] * v[:, k])
            rhs = rhs_W + sp[m] * Skdb_full[m, :, k] + sp[k] * Skdb_full[k, :, m]
            d2 = -cho_solve((fit.A_chol, fit.A_chol_lower), rhs)
            if m == k:
                d2 = d2 + db_drho[:, k]
            out[:, m, k] = d2
            if m != k:
                out[:, k, m] = d2
    return out


def _d2w_deta2(fit, *, y, family_mgcv_extended, family, wt):
    """∂²w_i/∂η_i² at PIRLS-converged β̂. Length-n.

    mgcv computes this inside the single ``gdi1`` C call (gdi.c) that
    ``gam.fit3`` makes at gam.fit3.r:550; ``deriv = 2`` adds the
    second-derivative block.
    """
    if fit._d2wdeta2 is not None:
        return fit._d2wdeta2
    if fit.is_working_gaussian:
        res = np.zeros(len(fit.beta))
        fit._d2wdeta2 = res
        return res
    mu = fit.mu
    w = fit.w
    alpha = fit.alpha

    if family_mgcv_extended:
        dd = _dDeta(fit, 2, family=family, y=y, wt=wt)
        d4 = 0.5 * np.asarray(dd["Deta4"], dtype=float)
        res = np.where((w != 0.0) & np.isfinite(d4), d4, 0.0)
        fit._d2wdeta2 = res
        return res

    mu_eta, V, Vp, Vpp, Vppp, g2, g3, g4 = _fit_link_derivs(fit, family)

    Vp_V = Vp / V
    Vpp_V = Vpp / V

    Bp = Vpp_V - Vp_V**2 + g3 * mu_eta - g2**2 * mu_eta**2
    Bpp = (
        Vppp / V
        - 3.0 * Vp * Vpp / (V * V)
        + 2.0 * Vp**3 / V**3
        + g4 * mu_eta
        - 3.0 * g2 * g3 * mu_eta**2
        + 2.0 * g2**3 * mu_eta**3
    )

    if fit.is_fisher_fallback:
        alpha_prime_over_alpha = np.zeros_like(mu)
        alpha_pp_over_alpha = np.zeros_like(mu)
    else:
        B = Vp_V + g2 * mu_eta
        alpha_prime = -B + (y - mu) * Bp
        alpha_prime_over_alpha = alpha_prime / alpha
        alpha_pp = -2.0 * Bp + (y - mu) * Bpp
        alpha_pp_over_alpha = alpha_pp / alpha

    D = alpha_prime_over_alpha - 2.0 * g2 * mu_eta - Vp_V
    Dp = (
        alpha_pp_over_alpha
        - alpha_prime_over_alpha**2
        - 2.0 * g3 * mu_eta
        + 2.0 * g2**2 * mu_eta**2
        - Vpp_V
        + Vp_V**2
    )
    res = w * mu_eta**2 * (D**2 + Dp - D * g2 * mu_eta)
    fit._d2wdeta2 = res
    return res


def _log_det_S_pos(rho, *, penalty_rank, slots, p):
    """log|Sλ|_+ — log-determinant of Sλ on its fixed range space.

    mgcv's ``gam.reparam`` (gam.fit3.r:9) returns the penalty
    log-determinant and its ρ-derivatives as ``det``/``det1``/``det2``;
    this computes them from the eigen-reduced Sλ.
    """
    r = penalty_rank
    if r <= 0:
        return 0.0
    Sλ = _s_lambda(slots, p, rho)
    Sλ = 0.5 * (Sλ + Sλ.T)
    w = np.linalg.eigvalsh(Sλ)
    w_sorted = np.sort(w)[::-1]
    top = w_sorted[:r]
    top = np.clip(top, 1e-300, None)
    return float(np.sum(np.log(top)))


def _dlog_det_H_drho(
    fit, rho, db_drho=None, *, X, slots, p, y, family_mgcv_extended, family, wt
):
    """∂log|H|/∂ρ_k where H = X'WX + Sλ at converged β̂. Length-n_sp.

    mgcv computes this inside the single ``gdi1`` C call (gdi.c) that
    ``gam.fit3`` makes at gam.fit3.r:550; ``deriv = 2`` adds the
    second-derivative block.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros(0)
    sp = np.exp(rho)

    Hinv_Xt = cho_solve((fit.A_chol, fit.A_chol_lower), X.T)
    d = np.einsum("ij,ji->i", X, Hinv_Xt)  # diag(X H⁻¹ X'), shape (n,)

    dw_deta = _dw_deta(
        fit, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
    )

    if db_drho is None:
        db_drho = _dbeta_drho(fit, rho, slots, p)

    deta_drho = X @ db_drho  # (n, n_sp)
    dw_drho = dw_deta[:, None] * deta_drho  # (n, n_sp)

    A_inv = cho_solve((fit.A_chol, fit.A_chol_lower), np.eye(p))
    out = np.empty(n_sp)
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        tr_Hinv_Sk = float(np.einsum("ij,ji->", A_inv[a:b, a:b], slot.S))
        out[k] = float(np.sum(d * dw_drho[:, k])) + sp[k] * tr_Hinv_Sk
    return out


def _fisher_edf(fit, *, X, XtX, p, family, family_mgcv_extended, y, wt, pls_lwork, n):
    """τ = tr(A_F⁻¹ X'W_F X), the Fisher-weight effective degrees of
    freedom — mgcv's ``oo$trA`` for the GCV/UBRE/GACV criteria
    (gam.fit3.r:644). Shared by `_gcv`, `_gcv_grad_pieces`, `_gacv`."""
    fit_F = _fisher_view(
        fit,
        family=family,
        family_mgcv_extended=family_mgcv_extended,
        y=y,
        wt=wt,
        X=X,
        pls_lwork=pls_lwork,
        n=n,
    )
    if fit_F.w is None or np.allclose(fit_F.w, 1.0):
        XtWX = XtX
    else:
        Xw = X * np.sqrt(fit_F.w)[:, None]
        XtWX = Xw.T @ Xw
    A_inv = cho_solve((fit_F.A_chol, fit_F.A_chol_lower), np.eye(p))
    return float(np.trace(A_inv @ XtWX))


# ---- magic: mgcv's performance-iteration GCV/UBRE optimizer ----------
# For a Gaussian-identity additive model under GCV.Cp (the default
# ``gam()`` call) mgcv does NOT run the outer Newton over gam.fit3 — it
# dispatches to ``am.fit`` → the C routine ``magic`` (mgcv.r:1932-2002,
# 2580-2640). magic QR-decomposes the n×q design ONCE, then optimizes the
# GCV/UBRE score over log-sp entirely on the q×q *reduced* system (each
# trial augments ``[R; St^½]`` and SVDs it — magic.c fit_magic), instead
# of re-fitting the full (n+e)×q system per score-eval as the Newton path
# does. That single reuse is the whole speedup (constant weights ⇒ the QR
# is valid for every sp). Ported mechanically from src/magic.c; the GCV
# score is bit-identical to ``_gcv`` (separately validated).


def _phi_pearson(fit, *, Mp, n, family, wt, y, slots, X, p):
    """The Pearson-Laplace ("REMLish") scale φ = P/(n−Mp) for the
    P-REML/P-ML criteria (gam.fit3.r:641, with pearson.extra=0 and
    n.true=nobs for standard families). P is the *unpenalized* Pearson
    statistic; Mp is the penalty null-space dimension."""
    P, _ = _pearson_and_deriv(
        None, fit, deriv=False, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    denom = float(n - Mp)
    return P / denom if denom > 0 else P


def _fit3_scale_est(fit, *, family, y, wt, n, X, control, fisher_view_fn):
    """gam.fit3's ``scale.est`` for unknown-scale standard families
    (gam.fit3.r:594-607): the weighted Pearson statistic over (n − τ)
    with mgcv's default Fletcher (2012) correction, or the raw Pearson /
    deviance estimators per ``gam.control(scale.est=)``. τ = tr(A⁻¹X'WX)
    at the Fisher weights (gdi's ``oo$trA``), via the triangular factor.
    Read by newton's score.scale and by efsudr's scale-slot refresh
    (mgcv ``lsp[length(lsp)] <- log(fit$scale)``, gam.fit4.r:845)."""
    if fit.is_working_gaussian:
        # bam reduced fit: the working-gaussian Pearson ≡ dev (the full
        # working RSS with rss.extra absorbed — mgcv's
        # (pearson+pearson.extra) at gam.fit3.r:598), and the Fletcher
        # s̄-correction is identically zero (gaussian V' ≡ 0), so all
        # three scale.est kinds coincide at dev/(n − τ).
        fit_F = fisher_view_fn(fit)
        w_F = fit_F.w
        if w_F is None or np.allclose(w_F, 1.0):
            Xw = X
        else:
            Xw = X * np.sqrt(np.maximum(w_F, 0.0))[:, None]
        if fit_F.A_chol_lower:
            Kw = solve_triangular(fit_F.A_chol, Xw.T, lower=True)
        else:
            Kw = solve_triangular(fit_F.A_chol, Xw.T, lower=False, trans="T")
        tau = float(np.sum(Kw * Kw))
        return float(fit.dev) / max(n - tau, 1.0)
    mu_arr = fit.mu
    V_arr = family.variance(mu_arr)
    # Weighted Pearson — gam.fit3.r:597 sum(weights*(y-mu)^2/V).
    pearson = float(np.sum(wt * (y - mu_arr) ** 2 / V_arr))
    fit_F = fisher_view_fn(fit)
    w_F = fit_F.w
    if w_F is None or np.allclose(w_F, 1.0):
        Xw = X
    else:
        Xw = X * np.sqrt(np.maximum(w_F, 0.0))[:, None]
    if fit_F.A_chol_lower:
        Kw = solve_triangular(fit_F.A_chol, Xw.T, lower=True)
    else:
        Kw = solve_triangular(fit_F.A_chol, Xw.T, lower=False, trans="T")
    tau = float(np.sum(Kw * Kw))
    df_resid = max(n - tau, 1.0)
    scale_est = pearson / df_resid
    se_kind = (control or _GAM_CONTROL_DEFAULTS)["scale_est"]
    if se_kind == "deviance":
        # gam.fit3.r:606 — deviance estimator replaces the Pearson one
        # entirely.
        scale_est = float(fit.dev) / df_resid
    elif se_kind == "fletcher":
        s_bar = max(-0.9, float(np.mean(family.dvar(mu_arr) * (y - mu_arr) / V_arr)))
        if np.isfinite(s_bar):
            scale_est = scale_est / (1.0 + s_bar)
    return scale_est


def _gcv_grad_pieces(
    rho, fit, *, X, XtX, slots, family, n, p, y, family_mgcv_extended, wt, pls_lwork
):
    """Shared first-derivative ingredients for the GCV/UBRE *and* GACV
    gradients — ``(dev, trA, ∂D/∂ρ, ∂τ/∂ρ)`` at PIRLS-converged β̂.
    (gam.fit3.r:769) reuses the exact same deviance/trace derivatives
    """
    fit_F = _fisher_view(
        fit,
        family=family,
        family_mgcv_extended=family_mgcv_extended,
        y=y,
        wt=wt,
        X=X,
        pls_lwork=pls_lwork,
        n=n,
    )
    n_sp = len(slots)
    if n_sp == 0:
        return float(fit.dev), 0.0, np.zeros(0), np.zeros(0)
    sp = np.exp(rho)

    w_F = fit_F.w if fit_F.w is not None else np.ones(n)
    if np.allclose(w_F, 1.0):
        XtWX_F = XtX
    else:
        Xw = X * np.sqrt(w_F)[:, None]
        XtWX_F = Xw.T @ Xw

    A_F_inv = cho_solve((fit_F.A_chol, fit_F.A_chol_lower), np.eye(p))
    F_F = A_F_inv @ XtWX_F
    edf_total = float(np.trace(F_F))

    db_drho = _dbeta_drho(fit, rho, slots, p)  # (p, n_sp)
    Sλ_beta = fit.S_full @ fit.beta  # (p,)
    dD_drho = -2.0 * (Sλ_beta @ db_drho)  # (n_sp,)

    # ∂τ/∂ρ_k pieces. The n × n hat matrix ``P_F = X·A_F⁻¹·X'`` is
    # NOT formed — at n=54k that's 23 GB. n-side quantities are
    # built from ``K_F`` (n × p) with ``K_F K_F' = P_F`` (mgcv
    # gdi.c:952). For Gaussian-identity / Gamma+log (``dW_F/dη ≡ 0``)
    # the ``w_piece`` consumer of those n-side quantities is
    # identically zero, so we skip the K_F build there entirely.
    # Penalty piece: −λ_k · tr(A_F⁻¹·S_k·F_F).  No n-side quantities.
    pen_piece = np.empty(n_sp)
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        AinvSk = A_F_inv[:, a:b] @ slot.S
        pen_piece[k] = -sp[k] * float(np.einsum("ij,ji->", AinvSk, F_F[a:b, :]))

    # W_F-deriv piece: (d − s)' hv_F,k. dW_F/dη = 0 for Gaussian-identity
    # and for Gamma+log (W_F ≡ 1). When zero we skip building K_F entirely.
    # bam's reduced working fits are gaussian-identity by construction
    # (bam.r:932) whatever the response family — same skip.
    if (
        family.name == "gaussian" and family.link.name == "identity"
    ) or fit.is_working_gaussian:
        w_piece = np.zeros(n_sp)
    else:
        dw_deta = _dw_deta(
            fit_F, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
        )  # (n,) — Fisher form
        v = X @ db_drho  # (n, n_sp)
        hv = dw_deta[:, None] * v  # (n, n_sp)
        K_F = _make_K(fit_F.A_chol, fit_F.A_chol_lower, X)  # (n, p)
        d_diag = np.einsum("ij,ij->i", K_F, K_F)  # (n,) diag(P_F)
        M_w = (K_F * w_F[:, None]).T @ K_F  # (p, p) K' diag(w) K
        KM_w = K_F @ M_w  # (n, p)
        s = np.einsum("ij,ij->i", KM_w, K_F)  # (n,) diag(K·M_w·K')
        w_piece = (d_diag - s) @ hv  # (n_sp,)

    return float(fit.dev), edf_total, dD_drho, w_piece + pen_piece


def _reml(
    rho,
    log_phi=0.0,
    fit=None,
    *,
    Mp,
    wt,
    y,
    binom_n,
    gamma,
    family,
    family_mgcv_extended,
    use_ml_proj,
    pearson_scale_criterion,
    reml_ind,
    penalty_rank,
    slots,
    p,
    UrS,
    reparam_cache,
):
    """Laplace-approximate (RE)ML in 2·V units, family/link-agnostic.
    Direct port of mgcv's gam.fit3.r:616 with `remlInd ∈ {1, 0}`:
    ``MLpenalty1`` in gdi.c:1532-1680. We compute the range-space
    Wood 2017 §6.6.
    """
    Dp = fit.dev + fit.pen
    if not np.isfinite(Dp):
        return 1e15
    if Dp <= 0 and not family.scale_known:
        return 1e15
    Mp = float(Mp)
    phi = float(np.exp(log_phi))
    if not (np.isfinite(phi) and phi > 0):
        return 1e15
    # ``family.ls`` returns (ls0, d_ls/d_log_φ, d²_ls/d_log_φ²) at the
    # prior weights — only ls0 enters the criterion; the derivatives
    # feed the (ρ, log φ) gradient/Hessian rows. Extended families
    # carry θ in their saturated log-lik (gam.fit4.r:730 calls the
    # 4-arg ls(y, w, θ, scale)) — dispatch through ls_extended.
    if family_mgcv_extended:
        ls0 = float(
            family.ls_extended(
                y,
                wt,
                theta=family.get_theta(),
                scale=phi,
            )["ls"]
        )
    elif binom_n is not None:
        # cbind responses: fix.family.ls's binomial ls is
        # -aic(y, n, y, w, 0)/2 with n = trials (gam.fit3.r:614 passes
        # n separately from the prior weights).
        ls0 = float(family.ls(y, wt, phi, n=binom_n)[0])
    else:
        ls0 = float(family.ls(y, wt, phi)[0])
    rp = _reparam_eval(UrS, reparam_cache, rho)
    log_det_S = (
        rp["det"]
        if rp is not None
        else _log_det_S_pos(rho, penalty_rank=penalty_rank, slots=slots, p=p)
    )
    log_det_H = fit.log_det_A
    if use_ml_proj:
        adj, _, _ = _ml_logdet_adj(fit, Mp)
        log_det_H = log_det_H + adj
    # mgcv (gam.fit3.r:622): ``gamma`` divides the data-fit piece
    # (Dp/φ − 2·ls0) and adds a +Mp·log(γ) constant to compensate the
    # −Mp·log(2πφ) prior-rank term so the criterion stays consistent
    # with the partially-profiled likelihood interpretation. For
    # method="ML", remlInd=0 drops both Mp pieces — β is treated as
    # deterministic, so there is no fixed-effect prior to integrate out.
    # The Pearson-Laplace criteria (P-REML/P-ML) have no γ at all
    # (gam.fit3.r:652) — γ≡1 there; ``_reml`` is then called with
    # φ = Pearson/(n−Mp) plugged in, reproducing mgcv's P-REML value.
    gamma = 1.0 if pearson_scale_criterion else gamma
    return (
        (Dp / phi - 2.0 * ls0) / gamma
        + log_det_H
        - log_det_S
        - reml_ind * (Mp * float(np.log(2.0 * np.pi * phi)) - Mp * float(np.log(gamma)))
    )


def _gcv(
    rho,
    fit=None,
    *,
    gamma,
    n,
    scale_fixed_value,
    scale_known,
    X,
    XtX,
    p,
    family,
    family_mgcv_extended,
    y,
    wt,
    pls_lwork,
):
    """GCV (scale-unknown) or UBRE/Mallows-Cp (scale-known). Wood 2017 §4.4.
    in ``gam.fit3``'s score tail (gam.fit3.r:590-640) from the gdi1 trA
    """
    edf_total = _fisher_edf(
        fit,
        X=X,
        XtX=XtX,
        p=p,
        family=family,
        family_mgcv_extended=family_mgcv_extended,
        y=y,
        wt=wt,
        pls_lwork=pls_lwork,
        n=n,
    )
    if scale_known:
        # mgcv (gam.fit3.r:753): UBRE = dev/n − s + 2γ·τ·s/n at the
        # known scale s (1 on the poisson/binomial defaults — the
        # ``·s`` keeps those bit-identical; gam(scale=) sets s).
        s_phi = scale_fixed_value
        return fit.dev / n + 2.0 * gamma * edf_total * s_phi / n - s_phi
    denom = n - gamma * edf_total
    if denom <= 0:
        return 1e15
    return n * fit.dev / (denom * denom)


def _gacv(
    rho,
    fit=None,
    *,
    gamma,
    n,
    X,
    XtX,
    p,
    family,
    family_mgcv_extended,
    y,
    wt,
    pls_lwork,
    slots,
):
    """GACV (generalized approximate cross-validation, scale-unknown).
    mgcv gam.fit3.r:751:
    `_gcv` instead (mgcv.r:1956).
    """
    trA = _fisher_edf(
        fit,
        X=X,
        XtX=XtX,
        p=p,
        family=family,
        family_mgcv_extended=family_mgcv_extended,
        y=y,
        wt=wt,
        pls_lwork=pls_lwork,
        n=n,
    )
    P, _ = _pearson_and_deriv(
        None, fit, deriv=False, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    delta = n - gamma * trA
    if delta <= 0:
        return 1e15
    return fit.dev / n + P * 2.0 * gamma * trA / (delta * n)


def _pearson_hess(
    fit,
    rho,
    *,
    db_drho=None,
    d2b=None,
    X,
    slots,
    wt,
    y,
    family,
    p,
    family_mgcv_extended,
):
    """Pearson statistic ρ-Hessian ``P2 = ∂²P/∂ρ_m∂ρ_k`` (n_sp × n_sp) at
    PIRLS-converged β̂ — mechanical port of mgcv ``pearson2`` (gdi.c:1207-
    1273), the ``deriv2`` branch. With ``Pe1 = ∂P_i/∂η`` (the
    `_pearson_and_deriv` per-obs term) and ``Pe2 = ∂²P_i/∂η²``:
    ``g2/g1 = g''/g'²`` (= ``link.g2g``) before pearson2 (gam.fit3.r:534-
    535); pearson2's Pe2 (gdi.c:1232-1233) becomes, in those units with
    ``me = μ_η = 1/g'``::

        Pe2 = −Pe1·g2g + me²·(2w/V + 2·xx·V1) − me·Pe1·V1 − me²·xx·r·(V2 − V1²)

    with ``xx = r·w/V``, ``r = y − μ̂``. β̂'s ρ-derivatives use the Newton
    IFT (`_dbeta_drho` / `_d2beta_drho_drho`), as `_pearson_and_deriv` does.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((0, 0))
    if fit.is_working_gaussian:
        if db_drho is None:
            db_drho = _dbeta_drho(fit, rho, slots, p)
        if d2b is None:
            d2b = _d2beta_drho_drho(
                fit,
                rho,
                db_drho=db_drho,
                slots=slots,
                p=p,
                X=X,
                y=y,
                family_mgcv_extended=family_mgcv_extended,
                family=family,
                wt=wt,
            )
        v = X @ db_drho  # (p, n_sp)
        Slb = fit.S_full @ fit.beta  # (p,)
        P2 = np.empty((n_sp, n_sp))
        for m in range(n_sp):
            for k in range(m, n_sp):
                val = float(-2.0 * (Slb @ d2b[:, m, k]) + 2.0 * (v[:, m] @ v[:, k]))
                P2[m, k] = P2[k, m] = val
        return P2
    mu = fit.mu
    V = family.variance(mu)
    Vp = family.dvar(mu)
    Vpp = family.d2var(mu)
    me = family.link.mu_eta(fit.eta)
    g2g = family.link.g2g(mu)
    r = y - mu
    V1n = Vp / V
    V2n = Vpp / V
    xx = r * wt / V
    Pe1 = -xx * (2.0 + r * V1n) * me
    Pe2 = (
        -Pe1 * g2g
        + me * me * (2.0 * wt / V + 2.0 * xx * V1n)
        - me * Pe1 * V1n
        - me * me * xx * r * (V2n - V1n * V1n)
    )
    Pe1 = np.where(np.isfinite(Pe1), Pe1, 0.0)
    Pe2 = np.where(np.isfinite(Pe2), Pe2, 0.0)
    if db_drho is None:
        db_drho = _dbeta_drho(fit, rho, slots, p)
    if d2b is None:
        d2b = _d2beta_drho_drho(
            fit,
            rho,
            db_drho=db_drho,
            slots=slots,
            p=p,
            X=X,
            y=y,
            family_mgcv_extended=family_mgcv_extended,
            family=family,
            wt=wt,
        )
    v = X @ db_drho  # (n, n_sp)
    P2 = np.empty((n_sp, n_sp))
    for m in range(n_sp):
        for k in range(m, n_sp):
            Xd2b = X @ d2b[:, m, k]
            val = float(np.sum(Pe1 * Xd2b + Pe2 * v[:, m] * v[:, k]))
            P2[m, k] = P2[k, m] = val
    return P2


def _gacv_grad(
    rho,
    fit=None,
    *,
    gamma,
    slots,
    n,
    X,
    XtX,
    family,
    p,
    y,
    family_mgcv_extended,
    wt,
    pls_lwork,
):
    """Analytical gradient of `_gacv` (mgcv gam.fit3.r:769)::

        GACV1_k = D1_k/n + 2P/δ²·trA1_k + 2γ·trA·P1_k/(δ·n)

    reusing `_gcv_grad_pieces` for D1 = ∂dev/∂ρ and trA1 = ∂τ/∂ρ, plus the
    Pearson statistic P and its derivative P1.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros(0)
    _dev, trA, dD_drho, dtau_drho = _gcv_grad_pieces(
        rho,
        fit,
        X=X,
        XtX=XtX,
        slots=slots,
        family=family,
        n=n,
        p=p,
        y=y,
        family_mgcv_extended=family_mgcv_extended,
        wt=wt,
        pls_lwork=pls_lwork,
    )
    P, P1 = _pearson_and_deriv(
        rho, fit, deriv=True, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    delta = n - gamma * trA
    if delta <= 0:
        return np.zeros(n_sp)
    return (
        dD_drho / n
        + 2.0 * P / (delta * delta) * dtau_drho
        + 2.0 * gamma * trA * P1 / (delta * n)
    )


def _gcv_grad(
    rho,
    fit=None,
    *,
    gamma,
    slots,
    n,
    scale_fixed_value,
    scale_known,
    X,
    XtX,
    family,
    p,
    y,
    family_mgcv_extended,
    wt,
    pls_lwork,
):
    """Analytical gradient of `_gcv`. Length n_sp. Wood 2008 §4.
    (Fisher; mgcv gam.fit3.r:644).
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros(0)
    dev, edf_total, dD_drho, dtau_drho = _gcv_grad_pieces(
        rho,
        fit,
        X=X,
        XtX=XtX,
        slots=slots,
        family=family,
        n=n,
        p=p,
        y=y,
        family_mgcv_extended=family_mgcv_extended,
        wt=wt,
        pls_lwork=pls_lwork,
    )

    if scale_known:
        s_phi = scale_fixed_value
        return dD_drho / n + 2.0 * gamma * dtau_drho * s_phi / n
    denom = n - gamma * edf_total
    if denom <= 0:
        return np.zeros(n_sp)
    return n * dD_drho / (denom * denom) + 2.0 * n * gamma * dev * dtau_drho / (
        denom**3
    )


def _gcv_hessian(
    rho,
    fit=None,
    *,
    return_pieces=False,
    X,
    XtX,
    gamma,
    slots,
    n,
    p,
    scale_fixed_value,
    scale_known,
    y,
    family_mgcv_extended,
    family,
    wt,
    pls_lwork,
):
    """Analytic Hessian of :func:`_gcv` in the log smoothing parameters,
    (n_sp, n_sp) (Wood 2008 §4). The deviance's second derivative is

        ∂²D/∂ρ_l∂ρ_k = 2 λ_l λ_k β̂' S_l A_N⁻¹ S_k β̂
                       − 2 (∂β̂/∂ρ_l)' Sλ (∂β̂/∂ρ_k)
                       − 2 (Sλβ̂)' ∂²β̂/(∂ρ_l ∂ρ_k),

    every coefficient derivative from the Newton ``A_N = X'W_N X + Sλ``.
    The edf's, ∂²τ/∂ρ_l∂ρ_k, uses the Fisher ``A_F``,
    ``F_F = A_F⁻¹ X'W_F X`` and the Fisher weight derivatives dW_F/dη,
    d²W_F/dη² (mgcv gam.fit3.r:644). The term
    d²w_lk = d²W_F/dη² · v_l v_k + dW_F/dη · X·∂²β̂/(∂ρ_l ∂ρ_k) combines
    the Fisher weight derivatives with the Newton ∂²β̂/∂ρ², each in its own
    role. For Gaussian-identity hv ≡ 0 and d²w ≡ 0, so Q_k ≡ 0 and the
    W-derivative terms reduce to
    ``2 λ_l λ_k tr[A⁻¹ S_l A⁻¹ S_k F] − δ_lk·λ_k·tr[A⁻¹ S_k F]``.

    With ``return_pieces`` it returns instead the pieces the GCV/UBRE
    Hessian is composed from, as a dict: ``D1``, ``trA1``, ``trA``,
    ``D2``, ``trA2``, ``db_drho`` and ``d2b``, which the GACV Hessian
    composes its own way (mgcv gdi1's ``oo$D2`` and ``oo$trA2``,
    gam.fit3.r:773-775).
    """
    fit_F = _fisher_view(
        fit,
        family=family,
        family_mgcv_extended=family_mgcv_extended,
        y=y,
        wt=wt,
        X=X,
        pls_lwork=pls_lwork,
        n=n,
    )
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((0, 0))

    sp = np.exp(rho)

    w_F = fit_F.w if fit_F.w is not None else np.ones(n)
    if np.allclose(w_F, 1.0):
        XtWX_F = XtX
    else:
        Xw = X * np.sqrt(w_F)[:, None]
        XtWX_F = Xw.T @ Xw

    # Fisher precomputations for τ. The n × n hat matrix
    # ``P_F = X·A_F⁻¹·X'`` is NOT formed (~23 GB at n=54k). n-side
    # quantities are built from ``K_F`` (n × p) with
    # ``K_F K_F' = P_F`` (mgcv gdi.c:952). The (p × n) ``M_F`` and
    # its derived ``MhX_k`` builds in the d2tau loop are also
    # gated behind ``needs_w`` — for Gaussian-identity / Gamma+log
    # they multiply by zero ``hv`` and the W-deriv contributions
    # collapse to a closed-form sparse-block expression that
    # touches only ``AinvS_block`` and ``F_F`` (both p-sized).
    A_F_inv = cho_solve((fit_F.A_chol, fit_F.A_chol_lower), np.eye(p))
    F_F = A_F_inv @ XtWX_F  # (p, p)
    edf_total = float(np.trace(F_F))

    db_drho = _dbeta_drho(fit, rho, slots, p)  # (p, n_sp)
    Sλβ = fit.S_full @ fit.beta  # (p,)
    dD_drho = -2.0 * (Sλβ @ db_drho)  # (n_sp,)

    dw_deta_F = _dw_deta(
        fit_F, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
    )  # (n,) Fisher
    d2w_deta2_F = _d2w_deta2(
        fit_F, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
    )  # (n,) Fisher
    dw_deta_N = _dw_deta(
        fit, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
    )  # (n,) Newton
    v = X @ db_drho  # (n, n_sp)
    hv = dw_deta_F[:, None] * v  # (n, n_sp)

    # ``d_diag = diag(P_F)`` and ``s = (P_F⊙P_F)·w_F`` are needed by
    # ``w_piece`` (gradient) and ``T6_minus_T3B`` (Hessian). For
    # families with dW_F/dη ≡ 0 and d²W_F/dη² ≡ 0 (Gaussian-identity,
    # Gamma+log) both consumers multiply by ``hv`` or ``d2w_lk`` and
    # vanish identically, so the K_F build is skipped — keeping the
    # n × n hat matrix off the heap. Mirrors mgcv gdi.c:952.
    needs_w = bool(np.any(hv)) or bool(np.any(d2w_deta2_F))
    if needs_w:
        M_F = cho_solve((fit_F.A_chol, fit_F.A_chol_lower), X.T)
        K_F = _make_K(fit_F.A_chol, fit_F.A_chol_lower, X)  # (n, p)
        d_diag = np.einsum("ij,ij->i", K_F, K_F)  # (n,) diag(K_F K_F') = diag(P_F)
        M_w = (K_F * w_F[:, None]).T @ K_F  # (p, p) K_F' diag(w_F) K_F
        KM_w = K_F @ M_w  # (n, p)
        s = np.einsum("ij,ij->i", KM_w, K_F)  # (n,) diag(K_F·M_w·K_F') = (P_F⊙P_F)·w_F
        d_minus_s = d_diag - s
    else:
        M_F = None
        d_minus_s = None

    AinvS_block: list[np.ndarray] = []
    Sbeta_full = np.zeros((n_sp, p))
    AinvSbeta = np.empty((n_sp, p))
    tr_AinvSk_F = np.zeros(n_sp)
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        AinvS_block.append(A_F_inv[:, a:b] @ slot.S)
        beta_k = fit.beta[a:b]
        Sb = slot.S @ beta_k
        Sbeta_full[k, a:b] = Sb
        AinvSbeta[k] = cho_solve((fit.A_chol, fit.A_chol_lower), Sbeta_full[k])
        tr_AinvSk_F[k] = float(np.einsum("ij,ji->", AinvS_block[k], F_F[a:b, :]))

    pen_piece = -sp * tr_AinvSk_F  # (n_sp,)
    if d_minus_s is not None:
        w_piece = d_minus_s @ hv  # (n_sp,)
    else:
        w_piece = np.zeros(n_sp)
    dtau_drho = w_piece + pen_piece

    bSAS_b = Sbeta_full @ AinvSbeta.T  # (n_sp, n_sp)
    Sλ_db = fit.S_full @ db_drho  # (p, n_sp)
    db_Sλ_db = db_drho.T @ Sλ_db  # (n_sp, n_sp)
    d2b = _d2beta_drho_drho(
        fit,
        rho,
        db_drho=db_drho,
        dw_deta=dw_deta_N,
        slots=slots,
        p=p,
        X=X,
        y=y,
        family_mgcv_extended=family_mgcv_extended,
        family=family,
        wt=wt,
    )  # (p, n_sp, n_sp)
    Sλβ_d2b = np.einsum("p,pij->ij", Sλβ, d2b)  # (n_sp, n_sp)

    sp_outer = np.outer(sp, sp)
    d2D = 2.0 * sp_outer * bSAS_b - 2.0 * db_Sλ_db - 2.0 * Sλβ_d2b
    d2D = 0.5 * (d2D + d2D.T)

    # ---- ∂²τ/∂ρ_l∂ρ_k — Fisher A_F, F_F, dW_F. ----------------------
    # Two paths:
    #
    # * needs_w=True (general families): build the dense Y_k = A_F⁻¹·P_F,k
    #   and U_k = M_F·diag(hv_k)·X (each p × p, n_sp of them) and pair
    #   them through F_F. This is the literal Wood 2008 §4 form.
    #
    # * needs_w=False (Gaussian-identity / Gamma+log): hv = 0 and
    #   d²W_F/dη² = 0, so U_k ≡ 0 and Y_k = sp[k]·AinvS_block[k]
    #   embedded sparsely in cols (a_k:b_k). The d²τ formula collapses
    #   (per the docstring) to
    #     d²τ_lk = 2·sp[l]·sp[k]·tr(A_F⁻¹·S_l·A_F⁻¹·S_k·F_F)
    #            − δ_lk·sp[k]·tr(A_F⁻¹·S_k·F_F)
    #   We compute the doubly-traced piece block-locally on
    #   AinvS_block (p × k_size) without ever materializing Y_k as a
    #   dense p × p matrix or running an O(p³) p × p matmul. Mirrors
    #   mgcv ``get_trA2`` (gdi.c:1132-1158), which uses the
    #   pre-reduced PtSP / PtSPKtK p × p arrays through ``diagABt``.
    d2tau = np.zeros((n_sp, n_sp))
    if needs_w:
        Y_full = np.empty((n_sp, p, p))
        U_full = np.empty((n_sp, p, p))
        for k in range(n_sp):
            a, b = slots[k].col_start, slots[k].col_end
            MhX_k = M_F @ (hv[:, k : k + 1] * X)
            U_full[k] = MhX_k
            Y_k = MhX_k.copy()
            Y_k[:, a:b] += sp[k] * AinvS_block[k]
            Y_full[k] = Y_k

        for ll in range(n_sp):
            for k in range(ll, n_sp):
                YlYk = Y_full[ll] @ Y_full[k]
                T_a = float(np.einsum("ij,ji->", YlYk, F_F))
                if ll == k:
                    T_b = T_a
                else:
                    YkYl = Y_full[k] @ Y_full[ll]
                    T_b = float(np.einsum("ij,ji->", YkYl, F_F))
                T1_T2 = T_a + T_b

                T4 = float(np.einsum("ij,ji->", Y_full[k], U_full[ll]))
                T5 = float(np.einsum("ij,ji->", Y_full[ll], U_full[k]))

                Xd2b_lk = X @ d2b[:, ll, k]
                d2w_lk = d2w_deta2_F * v[:, ll] * v[:, k] + dw_deta_F * Xd2b_lk
                T6_minus_T3B = float(d_minus_s @ d2w_lk)
                delta_S = -sp[k] * tr_AinvSk_F[k] if ll == k else 0.0

                val = T1_T2 - T4 - T5 + T6_minus_T3B + delta_S
                d2tau[ll, k] = val
                if ll != k:
                    d2tau[k, ll] = val
    else:
        for ll in range(n_sp):
            a_ll, b_ll = slots[ll].col_start, slots[ll].col_end
            for k in range(ll, n_sp):
                a_k, b_k = slots[k].col_start, slots[k].col_end
                M_lk = AinvS_block[ll] @ AinvS_block[k][a_ll:b_ll, :]  # (p, k_k)
                T_a = (
                    sp[ll] * sp[k] * float(np.einsum("rc,cr->", M_lk, F_F[a_k:b_k, :]))
                )
                if ll == k:
                    T_b = T_a
                else:
                    M_kl = AinvS_block[k] @ AinvS_block[ll][a_k:b_k, :]  # (p, k_ll)
                    T_b = (
                        sp[k]
                        * sp[ll]
                        * float(np.einsum("rc,cr->", M_kl, F_F[a_ll:b_ll, :]))
                    )
                delta_S = -sp[k] * tr_AinvSk_F[k] if ll == k else 0.0
                val = T_a + T_b + delta_S
                d2tau[ll, k] = val
                if ll != k:
                    d2tau[k, ll] = val

    d2tau = 0.5 * (d2tau + d2tau.T)

    if return_pieces:
        return {
            "D1": dD_drho,
            "trA1": dtau_drho,
            "trA": edf_total,
            "D2": d2D,
            "trA2": d2tau,
            "db_drho": db_drho,
            "d2b": d2b,
        }

    if scale_known:
        s_phi = scale_fixed_value
        return d2D / n + 2.0 * gamma * d2tau * s_phi / n

    denom = n - gamma * edf_total
    if denom <= 0:
        return np.full((n_sp, n_sp), 1e15)

    Dn = float(fit.dev)
    dD_dτ = np.outer(dD_drho, dtau_drho)
    dτ_dτ = np.outer(dtau_drho, dtau_drho)
    H = (
        n * d2D / (denom * denom)
        + 2.0 * n * gamma * (dD_dτ + dD_dτ.T) / (denom**3)
        + 2.0 * n * gamma * Dn * d2tau / (denom**3)
        + 6.0 * n * (gamma**2) * Dn * dτ_dτ / (denom**4)
    )
    return H


def _gacv_hessian(
    rho,
    fit=None,
    *,
    gamma,
    slots,
    n,
    X,
    XtX,
    p,
    scale_fixed_value,
    scale_known,
    y,
    family_mgcv_extended,
    family,
    wt,
    pls_lwork,
):
    """Analytic GACV Hessian ``GACV2`` (n_sp × n_sp), a mechanical port of
    mgcv gam.fit3.r:786-790::

        GACV2 = D2/n + outer(trA1,trA1)·4P/δ³ + 2P·trA2/δ²
              + 2·outer(trA1,P1)/δ² + 2·outer(P1,trA1)·(1/(δn)+trA/(nδ²))
              + 2·trA·P2/(δn);   GACV2 = (GACV2+GACV2ᵀ)/2

    with δ = n − γ·trA. D2 (deviance Hessian) and trA2 (edf Hessian) come
    from the shared `_gcv_hessian` pieces; P/P1/P2 are the raw Pearson
    statistic and its ρ-derivatives.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((0, 0))
    pc = _gcv_hessian(
        rho,
        fit,
        return_pieces=True,
        X=X,
        XtX=XtX,
        gamma=gamma,
        slots=slots,
        n=n,
        p=p,
        scale_fixed_value=scale_fixed_value,
        scale_known=scale_known,
        y=y,
        family_mgcv_extended=family_mgcv_extended,
        family=family,
        wt=wt,
        pls_lwork=pls_lwork,
    )
    trA1, trA, trA2 = pc["trA1"], pc["trA"], pc["trA2"]
    D2 = pc["D2"]
    P, P1 = _pearson_and_deriv(
        rho, fit, deriv=True, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    P2 = _pearson_hess(
        fit,
        rho,
        db_drho=pc["db_drho"],
        d2b=pc["d2b"],
        X=X,
        slots=slots,
        wt=wt,
        y=y,
        family=family,
        p=p,
        family_mgcv_extended=family_mgcv_extended,
    )
    delta = n - gamma * trA
    if delta <= 0:
        return np.full((n_sp, n_sp), 1e15)
    d2 = delta * delta
    d3 = delta * d2
    G = (
        D2 / n
        + np.outer(trA1, trA1) * 4.0 * P / d3
        + 2.0 * P * trA2 / d2
        + 2.0 * np.outer(trA1, P1) / d2
        + 2.0 * np.outer(P1, trA1) * (1.0 / (delta * n) + trA / (n * d2))
        + 2.0 * trA * P2 / (delta * n)
    )
    return 0.5 * (G + G.T)


def _as_n_nt(arr, nt):
    """Normalise a per-θ family derivative (``Detath``/``Deta2th``/…) to
    shape (n, nt). hea families return (n,) for n_theta==1 and either
    (n, nt) or (nt, n) otherwise."""
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        return a[:, None]
    if a.shape[1] == nt:
        return a
    return a.T


def _theta2_arr(arr, nt, n):
    """Normalise a θ-θ second-derivative family array (``Dth2``,
    ``Detath2``, ``Deta2th2``) to shape (n, nt, nt). For n_theta==1 it is
    the single (n,) array; otherwise mgcv packs the upper-triangular
    (i≤k) θ-pairs in column order — unpack to the symmetric (n,nt,nt)."""
    a = np.asarray(arr, dtype=float)
    if nt == 1:
        return a.reshape(n, 1, 1)
    out = np.zeros((n, nt, nt))
    if a.ndim == 3:  # already (n, nt, nt)
        return a
    if a.shape[0] != n:
        a = a.T
    col = 0
    for i in range(nt):
        for k in range(i, nt):
            out[:, i, k] = out[:, k, i] = a[:, col]
            col += 1
    return out


def _dbeta_dp_tw(fit, *, X, wt, y, family):
    """``dβ̂/dp`` for Tweedie at PIRLS-converged β̂ (Fisher score IFT)."""
    mu = fit.mu
    eta = fit.eta
    mu_eta = family.link.mu_eta(eta)
    V = family.variance(mu)
    log_mu = np.log(mu)
    duf_dp = -wt * mu_eta * (y - mu) * log_mu / V
    rhs = X.T @ duf_dp
    return cho_solve((fit.A_chol, fit.A_chol_lower), rhs)


def _db_dtheta_fam(fit, *, X, family, y, wt):
    """∂β̂/∂θ_fam, the family-θ columns of mgcv's ``db.drho`` (gdi computes
    them through the same Dd chain). Implicit differentiation of the
    penalized score at fixed ρ::

        0 = X'(Dmu·μ'(η))/2 + Sλβ̂   ⇒
        ∂β̂/∂θ_j = −A⁻¹ · X'(Dmuth_j·μ'(η))/2

    with ``A = X'WX + Sλ`` the converged penalized Newton Hessian from
    PIRLS (``fit.A_chol``) and ``Dmuth = ∂²D/∂μ∂θ`` from
    ``family.Dd(level=1)`` (shared via the per-fit ``_Dd`` cache).
    """
    dd = _Dd(fit, 1, family=family, y=y, wt=wt)
    mu_eta = family.link.mu_eta(fit.eta)
    dmuth = np.asarray(dd["Dmuth"], dtype=float)
    if dmuth.ndim == 1:
        dmuth = dmuth[None, :]  # (1, n) for n_theta=1
    elif dmuth.shape[0] != family.n_theta:
        dmuth = dmuth.T  # (n, nt) → (nt, n)
    rhs = X.T @ (dmuth * mu_eta).T / 2.0  # (p, n_theta)
    return -cho_solve((fit.A_chol, fit.A_chol_lower), rhs)


def _compute_Vc2(rho, fit, Vr, sigma_squared, *, L_pen, slots, p):
    """Cholesky-derivative correction Vc2 = σ² Σ_{i,j} Vr[i,j] M_i M_j^T,
    where M_k = ∂L^{-T}/∂ρ_k and A = L L^T is hea's lower-Cholesky of
    ``X'X + Sλ``.
    Fisher-type working weights there (gam.fit4.r:798 "note that
    these are Fisher type weights"; wf = pmax(0, ½·EDeta2) for extended
    families). Callers therefore pass the ``_fisher_view`` fit (or fit5's
    own lbb-root), not the PIRLS Newton factor.
    """
    n_sp = len(slots)
    if n_sp == 0 or sigma_squared <= 0 or not np.isfinite(sigma_squared):
        return np.zeros((p, p))
    if fit.A_chol_lower:
        L = np.tril(fit.A_chol)
    else:
        L = np.triu(fit.A_chol).T

    M = np.empty((n_sp, p, p))
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        sp_k = float(np.exp(rho[k]))
        dA = np.zeros((p, p))
        dA[a:b, a:b] = sp_k * slot.S
        Y = solve_triangular(L, dA, lower=True)
        X = solve_triangular(L, Y.T, lower=True).T
        Phi = np.tril(X, -1)
        np.fill_diagonal(Phi, 0.5 * np.diag(X))
        dL = L @ Phi
        G = solve_triangular(L, dL, lower=True).T
        M[k] = solve_triangular(L.T, -G, lower=False)

    # Working-space contraction: M_k is linear in dA_k, and the dA per
    # working θ_j is the L-weighted sum of per-penalty dA's — mgcv
    # Vb.corr's ``dH[[j]] <- Σ_i L[i,j]·dH1[[i]]`` reweighting
    # (gam.fit3.r:915-925). Vr is the working-space covariance.
    if L_pen is not None:
        M = np.einsum("kj,kab->jab", L_pen, M)

    Vc2 = np.einsum("ij,iac,jbc->ab", Vr, M, M)
    return sigma_squared * Vc2


def _dW_dtheta_total(fit, dd1=None, *, X, family, y, wt, family_mgcv_extended):
    """Total ∂W/∂θ for an extended family at the converged fit, shape
    (n, n_theta): the direct fixed-β̂ piece ½·Deta2th plus the β̂(θ)-coupled
    piece (∂w/∂η)·(X·∂β̂/∂θ). For Tweedie the Dd tables give the same values
    as the exponential-family formula.

    mgcv computes the family-parameter (θ for nb/scat, p for tw)
    derivatives of W and log|H+S| in ``gam.fit4``'s gdi block (gam.fit4.r)
    from the family's ``Dd`` θ-derivatives (Dth/Deta2th).
    """
    if dd1 is None:
        dd1 = _dDeta(fit, 1, family=family, y=y, wt=wt)
    Deta2th = np.asarray(dd1["Deta2th"], dtype=float)
    if Deta2th.ndim == 1:
        Deta2th = Deta2th[:, None]
    dW_direct = 0.5 * Deta2th  # (n, nt)
    db_dth = _db_dtheta_fam(fit, X=X, family=family, y=y, wt=wt)  # (p, nt)
    deta_dth = X @ db_dth  # (n, nt)
    dw_deta = _dw_deta(
        fit, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
    )  # (n,)
    total = dW_direct + dw_deta[:, None] * deta_dth
    keep = (fit.w != 0.0)[:, None] & np.isfinite(total)
    return np.where(keep, total, 0.0)


def _d2beta_theta(fit, rho, *, db_drho, db_dtheta, dd2, X, slots, family, p):
    """∂²β̂/∂θ_a∂ρ_b and ∂²β̂/∂θ_a∂θ_c at PIRLS-converged β̂ — the
    family-θ rows of mgcv's ``b2`` (gdi.c ``ift2``:1412-1457).
    """
    nt = family.n_theta
    n_sp = len(slots)
    n = X.shape[0]
    sp = np.exp(rho)
    chol = (fit.A_chol, fit.A_chol_lower)
    v = X @ db_drho  # (n, n_sp) η₁_ρ
    eta1_th = X @ db_dtheta  # (n, nt)   η₁_θ
    Deta3 = np.asarray(dd2["Deta3"], dtype=float)
    Deta2th = _as_n_nt(dd2["Deta2th"], nt)  # (n, nt)
    Detath2 = _theta2_arr(dd2["Detath2"], nt, n)  # (n, nt, nt)

    def Sk_dot(vec_full: np.ndarray, k: int) -> np.ndarray:
        """sp_k·S_k·vec embedded back into the full p-vector."""
        a, b = slots[k].col_start, slots[k].col_end
        out = np.zeros(p)
        out[a:b] = sp[k] * (slots[k].S @ vec_full[a:b])
        return out

    d2b_thr = np.empty((p, nt, n_sp))
    for a in range(nt):
        for b in range(n_sp):
            Db = X.T @ (-eta1_th[:, a] * v[:, b] * Deta3)  # first term
            Db -= 2.0 * Sk_dot(db_dtheta[:, a], b)  # t2 (k sp)
            Db -= X.T @ (Deta2th[:, a] * v[:, b])  # t3 (i θ)
            d2b_thr[:, a, b] = cho_solve(chol, 0.5 * Db)

    d2b_thth = np.empty((p, nt, nt))
    for a in range(nt):
        for c in range(a, nt):
            Db = X.T @ (-eta1_th[:, a] * eta1_th[:, c] * Deta3)
            Db -= X.T @ (Deta2th[:, c] * eta1_th[:, a])  # t2 (k θ)
            Db -= X.T @ (Deta2th[:, a] * eta1_th[:, c])  # t3 (i θ)
            Db -= X.T @ Detath2[:, a, c]  # t4 (both θ)
            sol = cho_solve(chol, 0.5 * Db)
            d2b_thth[:, a, c] = sol
            if c != a:
                d2b_thth[:, c, a] = sol
    return d2b_thr, d2b_thth


def _dW_dp_tw_total(fit, db_dp=None, *, X, wt, y, family, family_mgcv_extended):
    """Total ∂W/∂p for Tweedie at the converged fit: the direct
    fixed-β̂ piece plus the β̂(p)-coupled piece (see
    ``_dlog_det_H_dp_tw``). Shared by the unprojected log|H+S| θ
    """
    mu = fit.mu
    eta = fit.eta
    mu_eta = family.link.mu_eta(eta)
    V = family.variance(mu)
    log_mu = np.log(mu)
    muV = wt * mu_eta**2 / V

    if fit.is_fisher_fallback:
        dW_dp_direct = -log_mu * muV
    else:
        alpha = fit.alpha
        dW_dp_direct = muV * ((y - mu) / mu - alpha * log_mu)

    if db_dp is None:
        db_dp = _dbeta_dp_tw(fit, X=X, wt=wt, y=y, family=family)
    deta_dp = X @ db_dp
    dw_deta = _dw_deta(
        fit, y=y, family_mgcv_extended=family_mgcv_extended, family=family, wt=wt
    )
    return dW_dp_direct + dw_deta * deta_dp


def _dlog_det_H_dtheta(fit, dd1=None, *, X, family, y, wt, family_mgcv_extended):
    """∂log|H+S|/∂θ for an extended family, shape (n_theta,):
    tr(A⁻¹·X'·diag(∂W/∂θ_j)·X) = Σᵢ dᵢ·(∂W/∂θ_j)ᵢ with
    dᵢ = (X·A⁻¹·X')ᵢᵢ — the family-generic version of the old
    """
    dW_dth = _dW_dtheta_total(
        fit,
        dd1=dd1,
        X=X,
        family=family,
        y=y,
        wt=wt,
        family_mgcv_extended=family_mgcv_extended,
    )  # (n, nt)
    Hinv_Xt = cho_solve((fit.A_chol, fit.A_chol_lower), X.T)
    d = np.einsum("ij,ji->i", X, Hinv_Xt)
    return dW_dth.T @ d


def _dlog_det_H_dp_tw(fit, db_dp=None, *, X, wt, y, family, family_mgcv_extended):
    """``∂log|H+S|/∂p`` for Tweedie, from two pieces::

        direct, at fixed β̂:
            ∂W_i/∂p|_{β̂} = (μ_η_i²/V_i) · [(y_i - μ_i)/μ_i - α_i·log(μ_i)]
        indirect, via β̂(p):
            ∂W_i/∂p|_{β̂(p)} = (∂W/∂η)_i · (X · dβ̂/dp)_i

    Then tr(H⁻¹ · X'·diag(total)·X) = Σ d_i · total_i with
    ``d_i = (X · A⁻¹ · X')_{ii}`` (the diagonal used for the ρ derivative).
    For Fisher-fallback fits (α ≡ 1, no Newton corrections) the direct piece
    is ``-log(μ)·μ_η²/V``, since ∂α/∂p = (y-μ)/μ is zeroed with the rest of
    the Newton α terms.

    mgcv computes the family-parameter (θ for nb/scat, p for tw)
    derivatives of W and log|H+S| in ``gam.fit4``'s gdi block (gam.fit4.r)
    from the family's ``Dd`` θ-derivatives (Dth/Deta2th).
    """
    dW_dp_total = _dW_dp_tw_total(
        fit,
        db_dp=db_dp,
        X=X,
        wt=wt,
        y=y,
        family=family,
        family_mgcv_extended=family_mgcv_extended,
    )

    Hinv_Xt = cho_solve((fit.A_chol, fit.A_chol_lower), X.T)
    d = np.einsum("ij,ji->i", X, Hinv_Xt)
    return float(np.sum(d * dW_dp_total))


def _reml_grad(
    rho,
    log_phi=0.0,
    fit=None,
    include_log_phi=False,
    include_family_theta=False,
    *,
    Mp,
    X,
    gamma,
    slots,
    wt,
    y,
    family,
    pearson_scale_criterion,
    reml_ind,
    use_ml_proj,
    p,
    family_mgcv_extended,
    penalty_rank,
    UrS,
    reparam_cache,
    dw_deta,
):
    """Analytical gradient of `_reml` (2·V_R units).
    Wood 2011 §4 + mgcv gam.fit3.r:622, 630:
    (hea convention, see family.py:338 docstring).
    """
    n_sp = len(slots)
    phi = float(np.exp(log_phi))
    if not (np.isfinite(phi) and phi > 0):
        size = n_sp + (1 if include_log_phi else 0)
        return np.full(size, 1e15)

    gamma = 1.0 if pearson_scale_criterion else gamma
    if n_sp == 0:
        grad_rho = np.zeros(0)
    else:
        dDp = _dDp_drho(fit, rho, slots)
        dlog_H = _dlog_det_H_drho(
            fit,
            rho,
            X=X,
            slots=slots,
            p=p,
            y=y,
            family_mgcv_extended=family_mgcv_extended,
            family=family,
            wt=wt,
        )
        rp = _reparam_eval(UrS, reparam_cache, rho)
        dlog_S = (
            rp["det1"].copy()
            if rp is not None
            else _dlog_det_S_drho(
                rho, S_full=fit.S_full, slots=slots, p=p, penalty_rank=penalty_rank
            )
        )
        if use_ml_proj:
            _, M_inv, B = _ml_logdet_adj(fit, Mp)
            if M_inv is not None:
                sp = np.exp(rho)
                Y = X @ B  # (n, Mp)
                Y_Minv = Y @ M_inv  # (n, Mp)
                q = np.einsum("ij,ij->i", Y, Y_Minv)  # (n,) y_i' M⁻¹ y_i
                db_drho = _dbeta_drho(fit, rho, slots, p)
                deta_drho = X @ db_drho  # (n, n_sp)
                dw_drho = dw_deta[:, None] * deta_drho  # (n, n_sp)
                for k, slot in enumerate(slots):
                    a, b = slot.col_start, slot.col_end
                    Bk = B[a:b, :]
                    Pk = Bk.T @ slot.S @ Bk
                    dlog_H[k] += -float(np.sum(dw_drho[:, k] * q)) - sp[k] * float(
                        np.einsum("ij,ji->", M_inv, Pk)
                    )
        grad_rho = dDp / (phi * gamma) + dlog_H - dlog_S

    if not include_log_phi and not include_family_theta:
        return grad_rho

    out = grad_rho
    Dp = fit.dev + fit.pen
    if include_log_phi:
        Mp = float(Mp)
        ls = np.asarray(family.ls(y, wt, phi), dtype=float)
        ls1 = float(ls[1])  # d ls / d(log φ), already chain-ruled
        # Data-fit pieces (-Dp/φ - 2·ls1) divide by γ; the -Mp piece
        # comes from -Mp·log(2πφ) (γ-independent) and is REML-only —
        # under method="ML" remlInd=0 drops it (gam.fit3.r:628).
        d_logphi = (-Dp / phi - 2.0 * ls1) / gamma - reml_ind * Mp
        out = np.concatenate([out, [d_logphi]])

    if include_family_theta and family.n_theta > 0:
        # Family-generic θ block (gam.fit4.r:744 in 2·V_R units):
        #   ∂(2V_R)/∂θ_j = (Σᵢ Dthᵢⱼ)/(φγ) − 2·lsth1_j/γ
        #                  + ∂log|H+S|/∂θ_j
        # The Dp piece is the envelope theorem at PIRLS-converged β̂
        # (∂(D+β'Sβ)/∂β = 0 kills the β-coupled chain); lsth1 comes
        # from the family's extended ls; the log|H+S| piece is the
        # Dd-based dW/dθ trace (direct ½·Deta2th + indirect via
        # ∂β̂/∂θ); tw's Dd already carries dp/dθ.
        nt = family.n_theta
        theta = family.get_theta()
        dd1 = _dDeta(fit, 1, family=family, y=y, wt=wt)
        Dth = np.asarray(dd1["Dth"], dtype=float)
        if Dth.ndim == 1:
            Dth = Dth[:, None]
        dDp_dth = Dth.sum(axis=0)  # (nt,)
        ls_ext = family.ls_extended(y, wt, theta=theta, scale=phi)
        lsth1 = np.asarray(ls_ext["lsth1"], dtype=float).reshape(-1)[:nt]
        dlogH_dth = _dlog_det_H_dtheta(
            fit,
            dd1=dd1,
            X=X,
            family=family,
            y=y,
            wt=wt,
            family_mgcv_extended=family_mgcv_extended,
        )
        if use_ml_proj:
            _, M_inv, B = _ml_logdet_adj(fit, Mp)
            if M_inv is not None:
                Y = X @ B
                q = np.einsum("ij,ij->i", Y, Y @ M_inv)
                dW_dth = _dW_dtheta_total(
                    fit,
                    dd1=dd1,
                    X=X,
                    family=family,
                    y=y,
                    wt=wt,
                    family_mgcv_extended=family_mgcv_extended,
                )  # (n, nt)
                dlogH_dth = dlogH_dth - dW_dth.T @ q
        d_theta = dDp_dth / (phi * gamma) - 2.0 * lsth1 / gamma + dlogH_dth
        out = np.concatenate([out, d_theta])

    return out


def _reml_hessian(
    rho,
    log_phi=0.0,
    fit=None,
    include_log_phi=False,
    include_family_theta=False,
    *,
    X,
    gamma,
    slots,
    wt,
    y,
    family,
    p,
    pearson_scale_criterion,
    use_ml_proj,
    penalty_rank,
    family_mgcv_extended,
    Mp,
    UrS,
    reparam_cache,
    dw_deta,
    d2w_deta2,
):
    """Analytical Hessian of `_reml` (2·V_R units).

    Returns ((n_sp+1) × (n_sp+1)) when ``include_log_phi=True``, else
    (n_sp × n_sp). With ``include_family_theta``, the Hessian is further
    augmented by ``family.n_theta`` rows/columns computed analytically: the
    family-θ rows of mgcv's REML2 (``gam.fit4.r:748``:
    ``REML2 = ((D2+bSb2)/(2φ) − ls2)/γ + ldet2/2``) over the joint (θ,ρ)
    space, with the log φ row from ``gam.fit4.r:756-762``. ``D2`` (the
    deviance Hessian, ``gdi.c`` ``gdi2``:2145-2166), ``bSb2``/``P2`` (the
    penalty Hessian, ``get_bSb`` gdi.c:159-188) and ``ldet2`` (the
    ``log|H|`` Hessian, ``get_ddetXWXpS`` gdi.c:911-940) are assembled from
    the per-obs ``family.dDeta(level=2)`` tables and the IFT β-derivatives
    (:meth:`_d2beta_theta`). In 2·V_R units
    ``H = (D2+bSb2)/(φγ) − 2·ls2/γ + ldet2``.

    Wood 2011 §4 for non-Gaussian, with Newton-form W::

      ∂²(2·V_R)/∂ρ_l∂ρ_k = (1/φ)·∂²Dp/∂ρ_l∂ρ_k
                          + ∂²log|H|/∂ρ_l∂ρ_k
                          − ∂²log|S|+/∂ρ_l∂ρ_k

      ∂²Dp/∂ρ_l∂ρ_k      = δ_lk·g_k − 2·λ_l·λ_k·β̂' S_l A⁻¹ S_k β̂
      ∂²log|S|+/∂ρ_l∂ρ_k = δ_lk·λ_k·tr(S⁺ S_k) − λ_l·λ_k·tr(S⁺ S_l S⁺ S_k)
      ∂²log|H|/∂ρ_l∂ρ_k  = −tr(H⁻¹·∂H/∂ρ_l·H⁻¹·∂H/∂ρ_k) + tr(H⁻¹·∂²H/∂ρ_l∂ρ_k)

    with ``∂H/∂ρ_l = X' diag(h'·v_l) X + λ_l S_l`` (``v_l := X·dβ_l``) and
    ``∂²H/∂ρ_l∂ρ_k = X' diag(h''·v_l·v_k + h'·X·d²β_lk) X + δ_lk·λ_l·S_l``.
    Cross-derivatives with log φ: ``∂²(2·V_R)/∂ρ_k∂log φ = −g_k/φ`` and
    ``∂²(2·V_R)/∂log φ² = Dp/φ − 2·ls'_2``, ``ls'_2 = family.ls(y, wt, φ)[2]``
    chain-ruled to log φ.

    Under ``method="ML"`` the log-determinant is the projected
    ``log|U_rᵀ(H+S)U_r|``; the extra ∂²log|M_proj| term (``M_proj =
    U_nᵀA⁻¹U_n``) is added in the loop, matching the gradient correction
    in ``_reml_grad`` and mgcv's ``MLpenalty1`` → ``get_ddetXWXpS`` (gdi.c),
    which fills ``det2`` on the post-drop K, P. For Gaussian-identity
    (h' ≡ h'' ≡ 0) only the SS Wood block and the Gaussian Dp/log|S|+
    pieces survive.
    """
    n_sp = len(slots)
    phi = float(np.exp(log_phi))
    size = n_sp + (1 if include_log_phi else 0)
    if not (np.isfinite(phi) and phi > 0):
        return np.full((size, size), 1e15)
    gamma = 1.0 if pearson_scale_criterion else gamma
    if n_sp == 0:
        H = np.zeros((size, size))
        if include_log_phi:
            Dp0 = fit.dev + fit.pen
            ls = np.asarray(family.ls(y, wt, phi))
            H[0, 0] = (Dp0 / phi - 2.0 * float(ls[2])) / gamma
        return H

    sp = np.exp(rho)
    rp = _reparam_eval(UrS, reparam_cache, rho)
    S_pinv = None if rp is not None else _S_pinv(fit.S_full, penalty_rank)

    # Common precomputations. The n × n hat matrix ``P = X H⁻¹ X'``
    # and its elementwise square ``Rsq = P*P`` are NOT formed — at
    # large n that's tens of GB. We mirror mgcv (gdi.c:952
    # ``get_trA2``) and operate on ``K`` (n × p) with ``K K' = P``;
    # the bilinear form ``hv_i' Rsq hv_j`` (the only Rsq consumer)
    # equals ``Σ_{p,q} G_i[p,q]·G_j[p,q]`` with ``G_k = K' diag(hv_k) K``.
    # ``M = H⁻¹ X'`` is also gated — it's only needed to feed
    # ``diag_MtSM`` (the WS / SW trace pieces), and those vanish for
    # families with ``dw/dη ≡ 0``. See the ``needs_w`` branch below.

    db_drho = _dbeta_drho(fit, rho, slots, p)  # (p, n_sp)
    d2b = _d2beta_drho_drho(
        fit,
        rho,
        db_drho=db_drho,
        dw_deta=dw_deta,
        slots=slots,
        p=p,
        X=X,
        y=y,
        family_mgcv_extended=family_mgcv_extended,
        family=family,
        wt=wt,
    )  # (p, n_sp, n_sp)
    v = X @ db_drho  # (n, n_sp)
    hv = dw_deta[:, None] * v  # h'·v_l, shape (n, n_sp)

    needs_w = bool(np.any(hv)) or bool(np.any(d2w_deta2))
    if needs_w:
        M = cho_solve((fit.A_chol, fit.A_chol_lower), X.T)  # (p, n) = H⁻¹ X'
        K = _make_K(fit.A_chol, fit.A_chol_lower, X)  # (n, p)
        d_diag = np.einsum("ij,ij->i", K, K)  # (n,) diag(KK') = diag(P)
        G_arr = np.empty((n_sp, p, p))
        for k in range(n_sp):
            Khv = K * hv[:, k : k + 1]  # (n, p)
            Gk = K.T @ Khv  # (p, p)
            G_arr[k] = 0.5 * (Gk + Gk.T)  # enforce symmetry
    else:
        K = None  # θ-rows below rebuild K/d_diag when a family with
        M = None  # dw/dη ≡ 0 still carries free θ (uncensored bcg).
        d_diag = None
        G_arr = None

    AinvS_block: list[np.ndarray] = []
    SpinvS_block: list[np.ndarray] = []
    Sbeta_full = np.zeros((n_sp, p))
    AinvSbeta = np.empty((n_sp, p))
    diag_MtSM: list[np.ndarray] | None = (
        [] if needs_w else None
    )  # diag(M' S_k_full M) = (n,) per k; only needed for tr_WS / tr_SW.
    g = np.zeros(n_sp)
    tr_AinvS = np.zeros(n_sp)
    tr_SpinvS = np.zeros(n_sp)
    A_inv = cho_solve((fit.A_chol, fit.A_chol_lower), np.eye(p))
    for k, slot in enumerate(slots):
        a, b = slot.col_start, slot.col_end
        beta_k = fit.beta[a:b]
        Sb = slot.S @ beta_k
        Sbeta_full[k, a:b] = Sb
        AinvSbeta[k] = cho_solve((fit.A_chol, fit.A_chol_lower), Sbeta_full[k])
        g[k] = sp[k] * float(beta_k @ Sb)
        AinvS_block.append(A_inv[:, a:b] @ slot.S)
        tr_AinvS[k] = float(np.einsum("ij,ji->", A_inv[a:b, a:b], slot.S))
        if S_pinv is not None:
            SpinvS_block.append(S_pinv[:, a:b] @ slot.S)
            tr_SpinvS[k] = float(np.einsum("ij,ji->", S_pinv[a:b, a:b], slot.S))
        if diag_MtSM is not None:
            SkM = slot.S @ M[a:b, :]  # (m_k, n)
            diag_MtSM.append(np.einsum("ji,ji->i", M[a:b, :], SkM))

    ml_active = False
    if use_ml_proj:
        _, M_proj_inv, B_proj = _ml_logdet_adj(fit, Mp)
        if M_proj_inv is not None:
            ml_active = True
            Mp_dim = M_proj_inv.shape[0]
            Y_proj = X @ B_proj  # (n, Mp)
            Y_proj_Minv = Y_proj @ M_proj_inv  # (n, Mp)
            q_vec = np.einsum("ij,ij->i", Y_proj, Y_proj_Minv)  # (n,)
            Yk_arr = np.zeros((n_sp, p, Mp_dim))
            Zk_arr = np.zeros((n_sp, p, Mp_dim))
            Pk_M_arr = np.zeros(n_sp)
            Minv_dMk_arr = np.zeros((n_sp, Mp_dim, Mp_dim))
            for kk, slot_kk in enumerate(slots):
                a_k, b_k = slot_kk.col_start, slot_kk.col_end
                Yk_ = X.T @ (hv[:, kk : kk + 1] * Y_proj)
                Yk_[a_k:b_k, :] += sp[kk] * (slot_kk.S @ B_proj[a_k:b_k, :])
                Yk_arr[kk] = Yk_
                Zk_arr[kk] = cho_solve((fit.A_chol, fit.A_chol_lower), Yk_)
                Minv_dMk_arr[kk] = M_proj_inv @ (-B_proj.T @ Yk_)
                Bk_proj = B_proj[a_k:b_k, :]
                Pk_M_arr[kk] = float(
                    np.einsum("ij,ji->", M_proj_inv, Bk_proj.T @ slot_kk.S @ Bk_proj)
                )

    H2 = np.zeros((n_sp, n_sp))
    for i in range(n_sp):
        a_i, b_i = slots[i].col_start, slots[i].col_end
        for j in range(i, n_sp):
            a_j, b_j = slots[j].col_start, slots[j].col_end

            bSiAinvSj_b = float(Sbeta_full[i] @ AinvSbeta[j])
            d2Dp = -2.0 * sp[i] * sp[j] * bSiAinvSj_b

            # tr(H⁻¹·∂H/∂ρ_i·H⁻¹·∂H/∂ρ_j) — four pieces.
            # WW: (h'·v_i)' · Rsq · (h'·v_j) where Rsq = P⊙P, P = KK'.
            # Identity: hv_i' (KK' ⊙ KK') hv_j = Σ_{p,q} G_i[p,q]·G_j[p,q]
            # with G_k = K' diag(hv_k) K (Wood 2008 §4 + mgcv gdi.c:952).
            # WS / SW: tr(H⁻¹·A_i·H⁻¹·S_j) = (h'·v_i)' · diag_MtSM[j].
            # All three are zero when ``hv ≡ 0`` (Gaussian-identity etc.).
            if G_arr is not None:
                tr_WW = float(np.sum(G_arr[i] * G_arr[j]))
                tr_WS = float(hv[:, i] @ diag_MtSM[j])
                tr_SW = float(hv[:, j] @ diag_MtSM[i])
            else:
                tr_WW = 0.0
                tr_WS = 0.0
                tr_SW = 0.0
            tr_SS = float(
                np.einsum(
                    "ab,ba->",
                    AinvS_block[i][a_j:b_j, :],
                    AinvS_block[j][a_i:b_i, :],
                )
            )
            tr_HinvHpHinvHp = (
                tr_WW + sp[j] * tr_WS + sp[i] * tr_SW + sp[i] * sp[j] * tr_SS
            )

            Xd2b = X @ d2b[:, i, j]  # (n,)
            if d_diag is not None:
                tr_d2H = float(np.sum(d_diag * d2w_deta2 * v[:, i] * v[:, j])) + float(
                    np.sum(d_diag * dw_deta * Xd2b)
                )
            else:
                tr_d2H = 0.0
            d2logH_ij = -tr_HinvHpHinvHp + tr_d2H

            if ml_active:
                T1_ml = -float(np.einsum("ab,ba->", Minv_dMk_arr[i], Minv_dMk_arr[j]))
                T2_mixed = 2.0 * float(
                    np.einsum("ab,ba->", M_proj_inv, Yk_arr[i].T @ Zk_arr[j])
                )
                D_ij_diag = d2w_deta2 * v[:, i] * v[:, j] + dw_deta * Xd2b
                T2_d2A = float(np.sum(D_ij_diag * q_vec))
                if i == j:
                    T2_d2A += sp[i] * Pk_M_arr[i]
                d2logH_ij += T1_ml + T2_mixed - T2_d2A

            if rp is not None:
                cross_2VR = d2Dp / (phi * gamma) + d2logH_ij - rp["det2"][i, j]
                if i == j:
                    H2[i, i] = cross_2VR + g[i] / (phi * gamma) + sp[i] * tr_AinvS[i]
                else:
                    H2[i, j] = H2[j, i] = cross_2VR
            else:
                tr_SpSiSpSj = float(
                    np.einsum(
                        "ab,ba->",
                        SpinvS_block[i][a_j:b_j, :],
                        SpinvS_block[j][a_i:b_i, :],
                    )
                )
                d2logS_ij = -sp[i] * sp[j] * tr_SpSiSpSj

                cross_2VR = d2Dp / (phi * gamma) + d2logH_ij - d2logS_ij
                if i == j:
                    H2[i, i] = (
                        cross_2VR
                        + g[i] / (phi * gamma)
                        + sp[i] * tr_AinvS[i]
                        - sp[i] * tr_SpinvS[i]
                    )
                else:
                    H2[i, j] = H2[j, i] = cross_2VR

    if not include_log_phi and not include_family_theta:
        return H2

    if include_log_phi:
        H_aug = np.zeros((n_sp + 1, n_sp + 1))
        H_aug[:n_sp, :n_sp] = H2
        for k in range(n_sp):
            cross = -g[k] / (phi * gamma)
            H_aug[k, n_sp] = cross
            H_aug[n_sp, k] = cross
        Dp = fit.dev + fit.pen
        ls = np.asarray(family.ls(y, wt, phi))
        H_aug[n_sp, n_sp] = (Dp / phi - 2.0 * float(ls[2])) / gamma
    else:
        H_aug = H2

    if not include_family_theta or family.n_theta == 0:
        return H_aug

    # Family-θ rows/cols — analytic port of mgcv's gam.fit4.r:748 REML2
    # θ-rows: REML2 = ((D2+bSb2)/(2φ) − ls2)/γ + ldet2/2 over the joint
    # (θ,ρ) space, with the log φ row/col bolted on (gam.fit4.r:756-762).
    # D2 (gdi.c:2145-2166), bSb2/P2 (get_bSb gdi.c:159-188) and ldet2
    # (get_ddetXWXpS gdi.c:911-940) are computed from the per-obs Dd
    # tables + the IFT β-derivatives. hea works in 2·V_R units, so
    # hea_H = (D2+bSb2)/(φγ) − 2·ls2/γ + ldet2. Replaces the former
    # central-difference of _reml_grad (a non-mechanical FD shortcut).
    n_extra = family.n_theta
    base_size = n_sp + (1 if include_log_phi else 0)
    new_size = base_size + n_extra
    H_full = np.zeros((new_size, new_size))
    H_full[:base_size, :base_size] = H_aug
    nt = n_extra

    dd2 = _dDeta(fit, 2, family=family, y=y, wt=wt)
    Deta = np.asarray(dd2["Deta"], dtype=float)
    Deta2 = np.asarray(dd2["Deta2"], dtype=float)
    Deta3 = np.asarray(dd2["Deta3"], dtype=float)
    Deta4 = np.asarray(dd2["Deta4"], dtype=float)
    Detath = _as_n_nt(dd2["Detath"], nt)  # (n, nt)
    Deta3th = _as_n_nt(dd2["Deta3th"], nt)  # (n, nt)
    Dth = _as_n_nt(dd2["Dth"], nt)  # (n, nt)
    Dth2 = _theta2_arr(dd2["Dth2"], nt, X.shape[0])  # (n,nt,nt)
    Deta2th2 = _theta2_arr(dd2["Deta2th2"], nt, X.shape[0])

    db_dtheta = _db_dtheta_fam(fit, X=X, family=family, y=y, wt=wt)  # (p, nt)
    eta1_th = X @ db_dtheta  # (n, nt) η₁_θ
    dW_dth = _dW_dtheta_total(
        fit, X=X, family=family, y=y, wt=wt, family_mgcv_extended=family_mgcv_extended
    )  # (n, nt) ∂w/∂θ
    d2b_thr, d2b_thth = _d2beta_theta(
        fit,
        rho,
        db_drho=db_drho,
        db_dtheta=db_dtheta,
        dd2=dd2,
        X=X,
        slots=slots,
        family=family,
        p=p,
    )
    eta2_thr = np.einsum("ij,jab->iab", X, d2b_thr)  # (n, nt, n_sp)
    eta2_thth = np.einsum("ij,jac->iac", X, d2b_thth)  # (n, nt, nt)

    S_beta = (sp[:, None] * Sbeta_full).sum(axis=0)  # Σ sp_k S_k β

    def _S_total_dot(vec_full: np.ndarray) -> np.ndarray:
        out = np.zeros(p)
        for kk, slot_kk in enumerate(slots):
            aa, bb = slot_kk.col_start, slot_kk.col_end
            out[aa:bb] += sp[kk] * (slot_kk.S @ vec_full[aa:bb])
        return out

    if K is None:
        K = _make_K(fit.A_chol, fit.A_chol_lower, X)
        d_diag = np.einsum("ij,ij->i", K, K)
    if M is None:
        M = cho_solve((fit.A_chol, fit.A_chol_lower), X.T)
    if G_arr is None:
        G_arr = np.zeros((n_sp, p, p))
    if diag_MtSM is None:
        diag_MtSM = []
        for kk, slot_kk in enumerate(slots):
            aa, bb = slot_kk.col_start, slot_kk.col_end
            SkM = slot_kk.S @ M[aa:bb, :]
            diag_MtSM.append(np.einsum("ji,ji->i", M[aa:bb, :], SkM))
    Gth = np.empty((nt, p, p))
    for a in range(nt):
        G_a = K.T @ (K * dW_dth[:, a : a + 1])
        Gth[a] = 0.5 * (G_a + G_a.T)

    if ml_active:
        Mp_dim = M_proj_inv.shape[0]
        Yth_arr = np.zeros((nt, p, Mp_dim))
        Zth_arr = np.zeros((nt, p, Mp_dim))
        Minv_dMth_arr = np.zeros((nt, Mp_dim, Mp_dim))
        for a in range(nt):
            Yth = X.T @ (dW_dth[:, a : a + 1] * Y_proj)
            Yth_arr[a] = Yth
            Zth_arr[a] = cho_solve((fit.A_chol, fit.A_chol_lower), Yth)
            Minv_dMth_arr[a] = M_proj_inv @ (-B_proj.T @ Yth)

    ls_ext = family.ls_extended(y, wt, theta=family.get_theta(), scale=phi)
    lsth2 = np.asarray(ls_ext["lsth2"], dtype=float)  # (nt+1, nt+1)

    for a in range(nt):
        col_idx = base_size + a
        for i in range(n_sp):
            d2_dev = float(
                np.sum(
                    Deta2 * eta1_th[:, a] * v[:, i]
                    + Deta * eta2_thr[:, a, i]
                    + Detath[:, a] * v[:, i]
                )
            )
            d2_pen = (
                2.0 * float(d2b_thr[:, a, i] @ S_beta)
                + 2.0 * float(db_drho[:, i] @ _S_total_dot(db_dtheta[:, a]))
                + 2.0 * float(db_dtheta[:, a] @ (sp[i] * Sbeta_full[i]))
            )
            d2w = 0.5 * (
                Deta4 * eta1_th[:, a] * v[:, i]
                + Deta3 * eta2_thr[:, a, i]
                + Deta3th[:, a] * v[:, i]
            )
            d2logH = -(
                float(np.sum(Gth[a] * G_arr[i]))
                + sp[i] * float(dW_dth[:, a] @ diag_MtSM[i])
            ) + float(np.sum(d_diag * d2w))
            if ml_active:
                T1 = -float(np.einsum("ab,ba->", Minv_dMth_arr[a], Minv_dMk_arr[i]))
                T2 = 2.0 * float(
                    np.einsum("ab,ba->", M_proj_inv, Yth_arr[a].T @ Zk_arr[i])
                )
                d2logH += T1 + T2 - float(np.sum(d2w * q_vec))
            val = (d2_dev + d2_pen) / (phi * gamma) + d2logH
            H_full[i, col_idx] = H_full[col_idx, i] = val
        # θ_a × log φ row (gam.fit4.r:756-757, 2·V_R units).
        if include_log_phi:
            val = -float(np.sum(Dth[:, a])) / (phi * gamma) - 2.0 * lsth2[a, nt] / gamma
            H_full[n_sp, col_idx] = H_full[col_idx, n_sp] = val
        for c in range(a, nt):
            d2_dev = float(
                np.sum(
                    Deta2 * eta1_th[:, a] * eta1_th[:, c]
                    + Deta * eta2_thth[:, a, c]
                    + Dth2[:, a, c]
                    + Detath[:, a] * eta1_th[:, c]
                    + Detath[:, c] * eta1_th[:, a]
                )
            )
            # ∂²(β'Sβ)/∂θ_a∂θ_c = 2·(∂²β)'Sβ + 2·(∂β/∂θ_c)'S(∂β/∂θ_a)
            # (get_bSb gdi.c:167-172). NO diagonal `+bSb1` term for θ:
            # bSb1[θ]=0 during get_bSb's Hessian loop (gdi.c:156; the
            # `2·b1'Sb` augmentation at gdi.c:194 runs *after*), and S
            # carries no θ-dependence so there is no penalty-curvature term.
            d2_pen = 2.0 * float(d2b_thth[:, a, c] @ S_beta) + 2.0 * float(
                db_dtheta[:, c] @ _S_total_dot(db_dtheta[:, a])
            )
            d2w = 0.5 * (
                Deta4 * eta1_th[:, a] * eta1_th[:, c]
                + Deta3 * eta2_thth[:, a, c]
                + Deta3th[:, a] * eta1_th[:, c]
                + Deta3th[:, c] * eta1_th[:, a]
                + Deta2th2[:, a, c]
            )
            d2logH = -float(np.sum(Gth[a] * Gth[c])) + float(np.sum(d_diag * d2w))
            if ml_active:
                T1 = -float(np.einsum("ab,ba->", Minv_dMth_arr[a], Minv_dMth_arr[c]))
                T2 = 2.0 * float(
                    np.einsum("ab,ba->", M_proj_inv, Yth_arr[a].T @ Zth_arr[c])
                )
                d2logH += T1 + T2 - float(np.sum(d2w * q_vec))
            val = (d2_dev + d2_pen) / (phi * gamma) - 2.0 * lsth2[a, c] / gamma + d2logH
            ci = base_size + c
            H_full[col_idx, ci] = H_full[ci, col_idx] = val
    return H_full


def _preml_grad(
    rho,
    fit,
    *,
    slots,
    Mp,
    n,
    y,
    wt,
    family,
    reml_ind,
    X,
    p,
    gamma,
    pearson_scale_criterion,
    use_ml_proj,
    family_mgcv_extended,
    penalty_rank,
    UrS,
    reparam_cache,
    dw_deta,
):
    """Gradient of the P-REML/P-ML criterion in hea's 2·V units
    (length n_sp), mgcv gam.fit3.r:656 (×2).
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros(0)
    phi = _phi_pearson(
        fit, Mp=Mp, n=n, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    log_phi = float(np.log(max(phi, 1e-300)))
    base = _reml_grad(
        rho,
        log_phi,
        fit=fit,
        include_log_phi=False,
        Mp=Mp,
        X=X,
        gamma=gamma,
        slots=slots,
        wt=wt,
        y=y,
        family=family,
        pearson_scale_criterion=pearson_scale_criterion,
        reml_ind=reml_ind,
        use_ml_proj=use_ml_proj,
        p=p,
        family_mgcv_extended=family_mgcv_extended,
        penalty_rank=penalty_rank,
        UrS=UrS,
        reparam_cache=reparam_cache,
        dw_deta=dw_deta,
    )
    Dp = float(fit.dev + fit.pen)
    Mp = float(Mp)
    denom = float(n - Mp)
    _, P1 = _pearson_and_deriv(
        rho, fit, deriv=True, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    phi1 = (P1 / denom) if denom > 0 else P1
    ls1 = float(family.ls(y, wt, phi)[1])
    ls_dphi = ls1 / phi  # mgcv's ls[2] = dls/dφ
    corr = phi1 * (Dp / (phi * phi) + Mp / phi * reml_ind + 2.0 * ls_dphi)
    return base - corr


def _preml_hessian(
    rho,
    fit=None,
    *,
    slots,
    Mp,
    n,
    family,
    wt,
    y,
    X,
    p,
    gamma,
    pearson_scale_criterion,
    use_ml_proj,
    penalty_rank,
    family_mgcv_extended,
    UrS,
    reparam_cache,
    reml_ind,
    dw_deta,
    d2w_deta2,
):
    """Analytic P-REML / P-ML Hessian ``REML2`` (n_sp × n_sp, mgcv's
    V-scale), equal to mgcv gam.fit3.r:658-664.
    """
    n_sp = len(slots)
    if n_sp == 0:
        return np.zeros((0, 0))
    phi = _phi_pearson(
        fit, Mp=Mp, n=n, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    log_phi = float(np.log(max(phi, 1e-300)))
    H_full = _reml_hessian(
        rho,
        log_phi,
        fit=fit,
        include_log_phi=True,
        X=X,
        gamma=gamma,
        slots=slots,
        wt=wt,
        y=y,
        family=family,
        p=p,
        pearson_scale_criterion=pearson_scale_criterion,
        use_ml_proj=use_ml_proj,
        penalty_rank=penalty_rank,
        family_mgcv_extended=family_mgcv_extended,
        Mp=Mp,
        UrS=UrS,
        reparam_cache=reparam_cache,
        dw_deta=dw_deta,
        d2w_deta2=d2w_deta2,
    )
    g_full = _reml_grad(
        rho,
        log_phi,
        fit=fit,
        include_log_phi=True,
        Mp=Mp,
        X=X,
        gamma=gamma,
        slots=slots,
        wt=wt,
        y=y,
        family=family,
        pearson_scale_criterion=pearson_scale_criterion,
        reml_ind=reml_ind,
        use_ml_proj=use_ml_proj,
        p=p,
        family_mgcv_extended=family_mgcv_extended,
        penalty_rank=penalty_rank,
        UrS=UrS,
        reparam_cache=reparam_cache,
        dw_deta=dw_deta,
    )
    Hrr = H_full[:n_sp, :n_sp]
    Hrf = H_full[:n_sp, n_sp]
    Hff = float(H_full[n_sp, n_sp])
    gf = float(g_full[n_sp])
    P, P1 = _pearson_and_deriv(
        rho, fit, deriv=True, family=family, wt=wt, y=y, slots=slots, X=X, p=p
    )
    P2 = _pearson_hess(
        fit,
        rho,
        X=X,
        slots=slots,
        wt=wt,
        y=y,
        family=family,
        p=p,
        family_mgcv_extended=family_mgcv_extended,
    )
    u1 = P1 / P  # ∂log φ_P/∂ρ
    u2 = P2 / P - np.outer(P1, P1) / (P * P)  # ∂²log φ_P/∂ρ²
    REML2_2V = (
        Hrr + np.outer(Hrf, u1) + np.outer(u1, Hrf) + Hff * np.outer(u1, u1) + gf * u2
    )
    return 0.5 * (REML2_2V + REML2_2V.T) / 2.0


def _gam_fit3_score(
    rho,
    log_phi,
    fit,
    deriv,
    scoreType,
    *,
    T_work,
    include_log_phi,
    include_family_theta,
    dw_deta,
    d2w_deta2,
    Mp,
    wt,
    y,
    binom_n,
    gamma,
    family,
    family_mgcv_extended,
    use_ml_proj,
    pearson_scale_criterion,
    reml_ind,
    penalty_rank,
    slots,
    p,
    UrS,
    reparam_cache,
    X,
    XtX,
    n,
    scale_fixed_value,
    scale_known,
    pls_lwork,
):
    """mgcv ``gam.fit3`` score tail (gam.fit3.r:538-864) — assemble the
    smoothness-selection criterion and its ρ-derivatives from a converged
    PIRLS fit, dispatched on ``scoreType`` exactly as mgcv's ``scoreType``
    branch. Returns ``{"score", "grad", "hess"}`` with grad/hess already in
    WORKING coords (``T'g`` / ``T'HT``, ``T`` = blockdiag(L, I_extra)).
    """

    def _tw(g):
        return g if T_work is None else T_work.T @ g

    def _twh(H):
        return H if T_work is None else T_work.T @ H @ T_work

    grad = hess = None
    if scoreType == "REML":
        score = 0.5 * _reml(
            rho,
            log_phi,
            fit,
            Mp=Mp,
            wt=wt,
            y=y,
            binom_n=binom_n,
            gamma=gamma,
            family=family,
            family_mgcv_extended=family_mgcv_extended,
            use_ml_proj=use_ml_proj,
            pearson_scale_criterion=pearson_scale_criterion,
            reml_ind=reml_ind,
            penalty_rank=penalty_rank,
            slots=slots,
            p=p,
            UrS=UrS,
            reparam_cache=reparam_cache,
        )
        if deriv >= 1:
            grad = _tw(
                0.5
                * _reml_grad(
                    rho,
                    log_phi,
                    fit,
                    include_log_phi,
                    include_family_theta,
                    Mp=Mp,
                    X=X,
                    gamma=gamma,
                    slots=slots,
                    wt=wt,
                    y=y,
                    family=family,
                    pearson_scale_criterion=pearson_scale_criterion,
                    reml_ind=reml_ind,
                    use_ml_proj=use_ml_proj,
                    p=p,
                    family_mgcv_extended=family_mgcv_extended,
                    penalty_rank=penalty_rank,
                    UrS=UrS,
                    reparam_cache=reparam_cache,
                    dw_deta=dw_deta,
                )
            )
        if deriv >= 2:
            hess = _twh(
                0.5
                * _reml_hessian(
                    rho,
                    log_phi,
                    fit,
                    include_log_phi,
                    include_family_theta,
                    X=X,
                    gamma=gamma,
                    slots=slots,
                    wt=wt,
                    y=y,
                    family=family,
                    p=p,
                    pearson_scale_criterion=pearson_scale_criterion,
                    use_ml_proj=use_ml_proj,
                    penalty_rank=penalty_rank,
                    family_mgcv_extended=family_mgcv_extended,
                    Mp=Mp,
                    UrS=UrS,
                    reparam_cache=reparam_cache,
                    dw_deta=dw_deta,
                    d2w_deta2=d2w_deta2,
                )
            )
    elif scoreType == "GCV":
        score = _gcv(
            rho,
            fit,
            gamma=gamma,
            n=n,
            scale_fixed_value=scale_fixed_value,
            scale_known=scale_known,
            X=X,
            XtX=XtX,
            p=p,
            family=family,
            family_mgcv_extended=family_mgcv_extended,
            y=y,
            wt=wt,
            pls_lwork=pls_lwork,
        )
        if deriv >= 1:
            grad = _tw(
                _gcv_grad(
                    rho,
                    fit,
                    gamma=gamma,
                    slots=slots,
                    n=n,
                    scale_fixed_value=scale_fixed_value,
                    scale_known=scale_known,
                    X=X,
                    XtX=XtX,
                    family=family,
                    p=p,
                    y=y,
                    family_mgcv_extended=family_mgcv_extended,
                    wt=wt,
                    pls_lwork=pls_lwork,
                )
            )
        if deriv >= 2:
            hess = _twh(
                _gcv_hessian(
                    rho,
                    fit,
                    X=X,
                    XtX=XtX,
                    gamma=gamma,
                    slots=slots,
                    n=n,
                    p=p,
                    scale_fixed_value=scale_fixed_value,
                    scale_known=scale_known,
                    y=y,
                    family_mgcv_extended=family_mgcv_extended,
                    family=family,
                    wt=wt,
                    pls_lwork=pls_lwork,
                )
            )
    elif scoreType == "GACV":
        score = _gacv(
            rho,
            fit,
            gamma=gamma,
            n=n,
            X=X,
            XtX=XtX,
            p=p,
            family=family,
            family_mgcv_extended=family_mgcv_extended,
            y=y,
            wt=wt,
            pls_lwork=pls_lwork,
            slots=slots,
        )
        if deriv >= 1:
            grad = _tw(
                _gacv_grad(
                    rho,
                    fit,
                    gamma=gamma,
                    slots=slots,
                    n=n,
                    X=X,
                    XtX=XtX,
                    family=family,
                    p=p,
                    y=y,
                    family_mgcv_extended=family_mgcv_extended,
                    wt=wt,
                    pls_lwork=pls_lwork,
                )
            )
        if deriv >= 2:
            hess = _twh(
                _gacv_hessian(
                    rho,
                    fit,
                    gamma=gamma,
                    slots=slots,
                    n=n,
                    X=X,
                    XtX=XtX,
                    p=p,
                    scale_fixed_value=scale_fixed_value,
                    scale_known=scale_known,
                    y=y,
                    family_mgcv_extended=family_mgcv_extended,
                    family=family,
                    wt=wt,
                    pls_lwork=pls_lwork,
                )
            )
    elif scoreType == "PREML":
        phi = _phi_pearson(
            fit, Mp=Mp, n=n, family=family, wt=wt, y=y, slots=slots, X=X, p=p
        )
        score = 0.5 * _reml(
            rho,
            float(np.log(max(phi, 1e-300))),
            fit,
            Mp=Mp,
            wt=wt,
            y=y,
            binom_n=binom_n,
            gamma=gamma,
            family=family,
            family_mgcv_extended=family_mgcv_extended,
            use_ml_proj=use_ml_proj,
            pearson_scale_criterion=pearson_scale_criterion,
            reml_ind=reml_ind,
            penalty_rank=penalty_rank,
            slots=slots,
            p=p,
            UrS=UrS,
            reparam_cache=reparam_cache,
        )
        if deriv >= 1:
            grad = _tw(
                0.5
                * _preml_grad(
                    rho,
                    fit,
                    slots=slots,
                    Mp=Mp,
                    n=n,
                    y=y,
                    wt=wt,
                    family=family,
                    reml_ind=reml_ind,
                    X=X,
                    p=p,
                    gamma=gamma,
                    pearson_scale_criterion=pearson_scale_criterion,
                    use_ml_proj=use_ml_proj,
                    family_mgcv_extended=family_mgcv_extended,
                    penalty_rank=penalty_rank,
                    UrS=UrS,
                    reparam_cache=reparam_cache,
                    dw_deta=dw_deta,
                )
            )
        if deriv >= 2:
            hess = _twh(
                _preml_hessian(
                    rho,
                    fit,
                    slots=slots,
                    Mp=Mp,
                    n=n,
                    family=family,
                    wt=wt,
                    y=y,
                    X=X,
                    p=p,
                    gamma=gamma,
                    pearson_scale_criterion=pearson_scale_criterion,
                    use_ml_proj=use_ml_proj,
                    penalty_rank=penalty_rank,
                    family_mgcv_extended=family_mgcv_extended,
                    UrS=UrS,
                    reparam_cache=reparam_cache,
                    reml_ind=reml_ind,
                    dw_deta=dw_deta,
                    d2w_deta2=d2w_deta2,
                )
            )
    else:
        raise ValueError(f"_gam_fit3_score: unknown scoreType {scoreType!r}")
    return {"score": float(score), "grad": grad, "hess": hess}


def _gam_fit4(
    x,
    y,
    rho,
    *,
    slots,
    UrS,
    reparam_Y,
    keep_cols,
    reparam_cache,
    weights,
    start,
    etastart,
    mustart,
    offset,
    family,
    control,
    null_coef,
    warm_eta,
    pls_lwork,
    efs_scale=None,
    H_fixed=None,
):
    """Penalized IRLS for mgcv-extended families — gam.fit4's inner
    loop (gam.fit4.r:340-548), line-by-line.
    zeroed — gam.fit4.r:392-416's "positive weights" retry, NOT
    gradient ``X'Deta + 2Sλβ`` (gam.fit4.r:523-537).
    ``estimate.theta`` at the current μ (gam.fit4.r:507-515), recomputes
    (gam.fit4.r:543-546), and enters the ε-gradient test as mgcv's
    ``scale`` (gam.fit4.r:527). The final local scale is returned as
    ``scale_est`` (mgcv ``scale.est=scale``, gam.fit4.r:807).
    """
    link = family.link
    X = x
    off = offset
    n, p = x.shape
    wt = weights
    theta = family.get_theta()
    scale_cur = efs_scale
    efs_family_scale = (
        -1.0 if (efs_scale is not None and not family.scale_known) else None
    )
    Sλ = _s_lambda(slots, p, rho, H_fixed=H_fixed)
    Sλ = 0.5 * (Sλ + Sλ.T)
    E_aug = _penalty_root_of(
        slots, p, UrS, reparam_Y, keep_cols, reparam_cache, rho, H_fixed=H_fixed
    )

    mu = family.gam_initialize(y, wt)
    if warm_eta is not None:
        # Warm start from the previous score-eval's converged predictor.
        # mgcv carries etastart<-b$linear.predictors across the outer
        # Newton (gam.fit3.r:1366-1367) and passes it straight into
        # gam.fit4 (gam.fit3.r:111-113), so each penalized IRLS starts near
        # its solution. Takes precedence over the user seed (which only
        # seeds the first fit); the null baseline below stays ρ-independent
        # (from null_coef). Mirrors _fit_given_rho's gam.fit3 warm start.
        eta_warm = warm_eta
        eta = eta_warm - off
        mu = link.linkinv(eta_warm)
    else:
        if mustart is not None:
            mu = np.asarray(mustart, dtype=float)
        if etastart is not None:
            eta_user = np.asarray(etastart, dtype=float)
            eta = eta_user - off
            mu = link.linkinv(eta_user)
        elif start is not None:
            eta = X @ start
            mu = link.linkinv(eta + off)
        else:
            eta = link.link(mu) - off  # β-only η

    # Null baseline coefficients (mgcv get.null.coef, passed in as
    # null_coef); η_null/μ_null follow (gam.fit4.r:283-285). Same
    # constant-η projection as gam.fit3 — a model is fit3 XOR fit4.
    eta_null = X @ null_coef
    mu_null = link.linkinv(eta_null + off)
    if mustart is not None or etastart is not None or start is not None:
        ii = 0
        while not (
            family.validmu(mu)
            and link.valideta(eta + off)
            and bool(np.all(np.isfinite(eta)))
        ):
            ii += 1
            if ii > 20:
                raise ValueError(
                    "Can't find valid starting values: please specify some"
                )
            eta = 0.9 * eta + 0.1 * eta_null
            mu = link.linkinv(eta + off)
    beta = null_coef.copy()
    beta_old = null_coef.copy()
    eta_old = eta_null.copy()
    old_pdev = float(np.sum(family.dev_resids(y, mu_null, wt))) + float(
        null_coef @ Sλ @ null_coef
    )

    ctrl = control or _GAM_CONTROL_DEFAULTS
    # control$epsilon under newton()'s conv.tol/100 cap (gam.fit3.r:1308)
    eps = min(ctrl["epsilon"], ctrl["newton"]["conv_tol"] / 100.0)
    max_it = ctrl["maxit"]
    # mgcv's grad test uses control$epsilon*(abs(pdev)+scale)
    # (gam.fit4.r:527) — EFS threads the live trial scale; the newton
    # path keeps hea's established 1.0 convention.
    scale_abs = 1.0 if scale_cur is None else float(scale_cur)

    def _work(mu_c, eta_c):
        # weights/pseudodata at the current iterate (gam.fit4.r:367-371).
        dd_c = family.dDeta(y, mu_c, wt, theta, level=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            w_c = 0.5 * np.asarray(dd_c["Deta2"], dtype=float)
            wz_c = w_c * eta_c - 0.5 * np.asarray(dd_c["Deta"], dtype=float)
            z_c = eta_c - np.asarray(dd_c["Deta.Deta2"], dtype=float)
        good_c = np.isfinite(z_c) & np.isfinite(w_c)
        return dd_c, w_c, wz_c, z_c, good_c

    dd, w, wz, z, good = _work(mu, eta)
    conv = False
    boundary = False
    posdef = True
    warn_msgs: list[str] = []
    dev = float(np.sum(family.dev_resids(y, mu, wt)))

    def _solve(w_c, wz_c, z_c, good_c):
        # Masked pls_fit1 call: zero-weight rows drop out of X'WX and
        # X'Wz identically to mgcv's x[good,] subsetting. use.wy
        # whenever any z is non-finite (gam.fit4.r:377-381).
        w_m = np.where(good_c, w_c, 0.0)
        if np.all(good_c):
            return _pls_qr(X, pls_lwork, w_m, z_c, E_aug)
        good_w = np.isfinite(w_c) & np.isfinite(wz_c)
        w_m = np.where(good_w, w_c, 0.0)
        wz_m = np.where(good_w, wz_c, 0.0)
        return _pls_qr(X, pls_lwork, w_m, np.zeros(n), E_aug, Xtwz=X.T @ wz_m)

    for it in range(1, max_it + 1):
        if not np.any(good):
            warn_msgs.append(f"PIRLS(extended): no good data at iteration {it}")
            break
        start, _R_it, _ld_it, ok = _solve(w, wz, z, good)
        posdef = ok
        if not ok:
            # Indefinite penalized Hessian → positive-weights retry
            # (gam.fit4.r:392-416).
            pos = np.isfinite(np.asarray(dd["Deta2"], dtype=float))
            pos &= np.where(pos, np.asarray(dd["Deta2"]) > 0.0, False)
            w = np.where(pos, w, 0.0)
            wz = w * eta - 0.5 * np.asarray(dd["Deta"], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = eta - np.asarray(dd["Deta.Deta2"], dtype=float)
            good = np.isfinite(z) & np.isfinite(w)
            start, _R_it, _ld_it, ok = _solve(w, wz, z, good)
        if not ok:
            w_m = np.where(good & (w > 0), w, 0.0)
            A = (X.T * w_m) @ X + Sλ
            A = 0.5 * (A + A.T)
            ridge = 1e-8 * np.trace(A) / p
            A_chol_r, lower_r = cho_factor(
                A + ridge * np.eye(p),
                lower=True,
                overwrite_a=False,
            )
            wz_m = np.where(good, wz, 0.0)
            start = cho_solve((A_chol_r, lower_r), X.T @ wz_m)
        if np.any(~np.isfinite(start)):
            warn_msgs.append(
                f"PIRLS(extended): non-finite coefficients at iteration {it}"
            )
            break
        eta_new = X @ start
        mu_new = link.linkinv(eta_new + off)
        dev_new = _np_dev(family, y, mu_new, wt)
        pen_new = float(start @ Sλ @ start)

        # inner loop 1 (gam.fit4.r:433-458): non-finite deviance.
        if not np.isfinite(dev_new):
            boundary = True
            ii = 0
            while not np.isfinite(dev_new):
                ii += 1
                if ii > max_it:
                    raise FloatingPointError("inner loop 1; can't correct step size")
                start = 0.5 * (start + beta_old)
                eta_new = 0.5 * (eta_new + eta_old)
                mu_new = link.linkinv(eta_new + off)
                dev_new = _np_dev(family, y, mu_new, wt)
            pen_new = float(start @ Sλ @ start)

        # inner loop 2 (gam.fit4.r:461-477): invalid η/μ.
        if not (link.valideta(eta_new + off) and family.validmu(mu_new)):
            boundary = True
            ii = 0
            while not (link.valideta(eta_new + off) and family.validmu(mu_new)):
                ii += 1
                if ii > max_it:
                    raise FloatingPointError("inner loop 2; can't correct step size")
                start = 0.5 * (start + beta_old)
                eta_new = 0.5 * (eta_new + eta_old)
                mu_new = link.linkinv(eta_new + off)
            dev_new = _np_dev(family, y, mu_new, wt)
            pen_new = float(start @ Sλ @ start)

        pdev_new = dev_new + pen_new

        # inner loop 3 (gam.fit4.r:486-505): pdev divergence.
        div_thresh = 10.0 * (0.1 + abs(old_pdev)) * (np.finfo(float).eps ** 0.5)
        if pdev_new - old_pdev > div_thresh:
            if it == 1:
                beta_old = null_coef.copy()
                eta_old = eta_null.copy()
            ii = 0
            while pdev_new - old_pdev > div_thresh:
                ii += 1
                if ii > 100:
                    raise FloatingPointError("inner loop 3; can't correct step size")
                start = 0.5 * (start + beta_old)
                eta_new = 0.5 * (eta_new + eta_old)
                mu_new = link.linkinv(eta_new + off)
                if not (link.valideta(eta_new + off) and family.validmu(mu_new)):
                    continue
                dev_new = _np_dev(family, y, mu_new, wt)
                pen_new = float(start @ Sλ @ start)
                pdev_cand = dev_new + pen_new
                pdev_new = pdev_cand if np.isfinite(pdev_cand) else np.inf

        beta = start
        eta = eta_new
        mu = mu_new
        dev = dev_new

        if efs_scale is not None and family.n_theta > 0:
            # EFS θ-estimation at the accepted μ (gam.fit4.r:507-515):
            # estimate.theta at scale1 = family$scale (tw: -1 → joint
            # (θ, log φ) Newton) or the current trial scale; for
            # family$scale < 0 the trailing slot updates the local scale.
            from .bam import _estimate_theta

            scale1 = (
                efs_family_scale if efs_family_scale is not None else float(scale_cur)
            )
            theta = _estimate_theta(family, y, mu, scale=scale1, wt=wt, tol=1e-7)
            if efs_family_scale is not None and efs_family_scale < 0:
                scale_cur = float(np.exp(theta[family.n_theta]))
                scale_abs = scale_cur
                theta = theta[: family.n_theta]
            family.set_theta(theta)

        # Fresh weights/pseudodata at the accepted iterate — needed
        # both for the gradient confirmation and the next step
        # (gam.fit4.r:517-521).
        dd, w, wz, z, good = _work(mu, eta)

        # Convergence (gam.fit4.r:523-537): pdev change relative to
        # (0.1 + |pdev|), then gradient confirmation. Note w·η − wz
        # = ½·Deta on good rows, so the grad is X'Deta + 2Sλβ.
        if posdef and (abs(pdev_new - old_pdev) / (0.1 + abs(pdev_new)) < eps):
            w_m = np.where(good, w, 0.0)
            wz_m = np.where(good, wz, 0.0)
            grad = 2.0 * (X.T @ (w_m * eta - wz_m)) + 2.0 * (Sλ @ beta)
            if float(np.max(np.abs(grad))) > eps * (abs(pdev_new) + scale_abs):
                old_pdev = pdev_new
                beta_old = beta.copy()
                eta_old = eta.copy()
            else:
                conv = True
                break
        else:
            old_pdev = pdev_new
            beta_old = beta.copy()
            eta_old = eta.copy()
        if efs_scale is not None and family.n_theta > 0:
            # gam.fit4.r:543-546: recompute pdev under the new θ so the
            # next iteration's step control has a consistent baseline.
            dev = float(np.sum(family.dev_resids(y, mu, wt)))
            old_pdev = dev + pen_new

    if not conv:
        warn_msgs.append("PIRLS algorithm did not converge")
    if boundary:
        warn_msgs.append("PIRLS algorithm stopped at boundary value")

    # Final consistent state at converged β̂ (gam.fit4.r:561-572):
    # signed w = ½Deta2, z with non-finite→0, wz finite everywhere.
    is_fisher_fallback = False
    good_f = np.isfinite(wz) & np.isfinite(w)
    w_f = np.where(good_f, w, 0.0)
    wz_f = np.where(good_f, wz, 0.0)
    z_f = np.where(np.isfinite(z), z, 0.0)
    use_wy = not np.all(np.isfinite(z) | ~good_f)
    if use_wy:
        _b_fin, R_fin, log_det_A, ok = _pls_qr(
            X,
            pls_lwork,
            w_f,
            np.zeros(n),
            E_aug,
            Xtwz=X.T @ wz_f,
        )
    else:
        _b_fin, R_fin, log_det_A, ok = _pls_qr(
            X,
            pls_lwork,
            w_f,
            np.where(good_f, z_f, 0.0),
            E_aug,
        )
    if not ok:
        pos = w_f > 0.0
        w_f = np.where(pos, w_f, 0.0)
        wz_f = np.where(pos, wz_f, 0.0)
        is_fisher_fallback = True
        _b_fin, R_fin, log_det_A, ok = _pls_qr(
            X,
            pls_lwork,
            w_f,
            np.zeros(n),
            E_aug,
            Xtwz=X.T @ wz_f,
        )
    if ok:
        A_chol, lower = R_fin, False
    else:
        A = (X.T * w_f) @ X + Sλ
        A = 0.5 * (A + A.T)
        ridge = 1e-8 * np.trace(A) / p
        A_chol, lower = cho_factor(
            A + ridge * np.eye(p),
            lower=True,
            overwrite_a=False,
        )
        log_det_A = 2.0 * float(np.log(np.abs(np.diag(A_chol))).sum())

    eta_full = eta + off
    return _FitState(
        beta=beta,
        dev=dev,
        pen=float(beta @ Sλ @ beta),
        A_chol=A_chol,
        A_chol_lower=lower,
        S_full=Sλ,
        log_det_A=log_det_A,
        eta=eta_full,
        mu=mu,
        w=w_f,
        z=z_f,
        alpha=None,
        is_fisher_fallback=is_fisher_fallback,
        converged=conv,
        boundary=boundary,
        warn=warn_msgs,
        E_aug=E_aug,
        scale_est=(float(scale_cur) if scale_cur is not None else None),
    )


def newton(
    theta0,
    *,
    include_log_phi,
    criterion="REML",
    include_family_theta=False,
    max_iter=200,
    conv_tol=1e-6,
    max_step=5.0,
    max_sd_step=2.0,
    max_half=30,
    qerror_thresh=0.8,
    family,
    work_dim,
    X,
    y,
    wt,
    n,
    scale_fixed_value,
    control,
    g5,
    edge_correct,
    fit_fn,
    score_fn,
    fisher_view_fn,
    rho_full_fn,
    T_working_fn,
    g3=None,
):
    """Unified analytical Newton on V_R(ρ, log φ[, θ_fam]) or V_g/V_u(ρ)
    — mgcv's gam.outer, extended with a family-θ slot for ``tw()``.

    Direct port of mgcv's ``newton`` (gam.fit3.r:1290-1719). Each
    outer iteration:

    1. Eigendecompose H, flag ``pdef`` (no negative or floor-clamped
       eigenvalues) and ``indef`` (any meaningfully negative one,
       threshold ``|λ_max|·√eps``). Set ``d ← |λ|`` then floor at
       ``max(d)·eps^0.7`` (Gill-Murray-Wright, gam.fit3.r:1447-1453).
    2. Newton direction ``Nstep = −V·diag(1/d)·V'·grad`` (using
       clamped d), capped to ``max_step``.
    3. Accept Nstep at α=1 only if ``score_change < 0`` AND ``pdef``
       AND quadratic-error gate ``qerror < qerror_thresh`` with
       ``qerror = |pred − actual| / (max(|pred|,|actual|) + score_scale·conv_tol)``.
       Otherwise step-halve: at the 4th halving (and ``it<10``)
       switch to the steepest-descent direction at the same length;
       after ``max_half/2`` halvings drop the qerror requirement
       (gam.fit3.r:1518-1572).
    4. If ``!pdef`` AND SD not yet tried, run a separate SD line
       search (start at ``2·max_sd_step``, halve up to 40 times,
       keep best descent that satisfies qerror) and replace the
       accepted step with SD-best if it scored lower
       (gam.fit3.r:1580-1641). This is what stops Newton from
       sliding into UBRE/GCV saturation tails on flat smooths when
       the seed Hessian is fully indefinite.

    Convergence (gam.fit3.r:1646-1658) requires ``!indef``,
    ``max(|grad|) ≤ score_scale·conv_tol·5``, AND
    ``|Δscore| ≤ score_scale·conv_tol``, with
    ``score_scale = |scale.est| + |score|`` (GCV/UBRE) or
    ``|log(scale.est)| + |score|`` (REML).

    ``theta`` layout: ρ first, then a single log φ column when
    ``include_log_phi`` is set (unknown-scale REML), then
    ``family.n_theta`` extra columns when ``include_family_theta`` is
    set. For known-scale REML (Poisson, Binomial) log φ is fixed at 0;
    for GCV.Cp log φ and family θ are always off the outer vector.

    Each ``_eval`` calls ``family.set_theta(t[base:])`` so the family's
    internal state (e.g. ``family.p`` for tw) tracks the current outer
    iterate before PIRLS is run.

    ``criterion`` selects the objective:
    - ``"REML"``: minimizes V_R via ``_reml`` (returns 2·V_R, hence
      the 0.5 scaling), ``_reml_grad``, ``_reml_hessian``.
    - ``"GCV"``: minimizes V_g (scale-unknown) or V_u (scale-known)
      via ``_gcv``, ``_gcv_grad``, ``_gcv_hessian``. ``include_log_phi``
      and ``include_family_theta`` must both be False (GCV does not
      put log φ or family θ in the outer vector — φ̂ is the Pearson
      estimate post-fit, not optimized; family θ has no GCV path).
    """
    edge_theta1 = None
    if criterion not in ("REML", "GCV", "REML5", "GACV", "PREML", "REML3"):
        raise ValueError(
            "criterion must be 'REML', 'GCV', 'REML5', 'GACV', 'PREML' or "
            f"'REML3', got {criterion!r}"
        )
    if criterion in ("GCV", "GACV", "PREML") and include_log_phi:
        raise ValueError(f"{criterion} path does not include log φ in outer θ.")
    if criterion in ("GCV", "GACV", "PREML") and include_family_theta:
        raise ValueError(f"{criterion} path does not include family θ in outer θ.")
    if criterion == "REML5" and (include_log_phi or include_family_theta):
        raise ValueError("REML5 (gam.fit5) outer θ is ρ-only.")

    n_work = work_dim
    n_theta_fam = family.n_theta if include_family_theta else 0
    theta = np.asarray(theta0, dtype=float).copy()
    T_work = T_working_fn((1 if include_log_phi else 0) + n_theta_fam)

    def _to_working(g):
        return g if T_work is None else T_work.T @ g

    def _to_working_hess(H):
        return H if T_work is None else T_work.T @ H @ T_work

    def _split(t):
        rho_t = rho_full_fn(t[:n_work])
        lp_t = float(t[n_work]) if include_log_phi else float(np.log(scale_fixed_value))
        return rho_t, lp_t

    def _apply_family_theta(t):
        if n_theta_fam > 0:
            base = n_work + (1 if include_log_phi else 0)
            family.set_theta(t[base : base + n_theta_fam])

    def _mk_score_closures(sType):
        def _eval(t, deriv=2):  # deriv: REML5-only hint, ignored here
            rho_t, lp_t = _split(t)
            _apply_family_theta(t)
            fit_t = fit_fn(rho_t)
            return score_fn(
                rho_t,
                lp_t,
                fit_t,
                0,
                sType,
                include_log_phi=include_log_phi,
                include_family_theta=include_family_theta,
                T_work=T_work,
            )["score"], fit_t

        def _grad(rho, log_phi, fit):
            return score_fn(
                rho,
                log_phi,
                fit,
                1,
                sType,
                include_log_phi=include_log_phi,
                include_family_theta=include_family_theta,
                T_work=T_work,
            )["grad"]

        def _hess(rho, log_phi, fit):
            return score_fn(
                rho,
                log_phi,
                fit,
                2,
                sType,
                include_log_phi=include_log_phi,
                include_family_theta=include_family_theta,
                T_work=T_work,
            )["hess"]

        return _eval, _grad, _hess

    if criterion == "REML":
        _eval, _grad, _hess = _mk_score_closures("REML")
    elif criterion == "REML5":
        # general families: the criterion and its ρ-derivatives come
        # straight from gam.fit5 (REML/REML1/REML2). mgcv's newton
        # carries coefficient start values forward across EVERY
        # evaluation (gam.fit3.r newton, "carries start values
        # forward...", incl. rejected trials) — the carry lives in
        # the pre-rp basis, exactly what _gam_fit5 returns/expects.
        # mgcv evaluates the first Newton trial at deriv = pdef·2
        # (gam.fit3.r:1486): when the Hessian is +def it gets the score
        # AND grad/hess from ONE fit and reuses them on accept (no second
        # fit per iterate); only step-halving / SD trials run deriv=0,
        # with one deriv=2 refit on the accepted halving (gam.fit3.r:1531,
        # 1544). The newton below passes that `deriv` hint through `_eval`;
        # `_grad`/`_hess` reuse the fit's REML1/REML2 when present and only
        # refit when the accepted point came from a deriv=0 trial. Inner
        # epsilon: newton caps control$epsilon at conv.tol/100
        # (gam.fit3.r:1308).
        eps5 = min(float(g5["epsilon"]), conv_tol / 100.0)

        def _fit5_at(rho_t, d):
            fit_t = _gam_fit5(
                g5["X"],
                g5["y"],
                rho_t,
                g5["sl"],
                family=family,
                lpi=g5["lpi"],
                weights=g5["weights"],
                offset=g5["offsets"],
                Mp=g5["Mp"],
                deriv=d,
                start=g5["start"],
                gamma=g5["gamma"],
                epsilon=eps5,
                maxit=g5["maxit"],
                x_attr=g5.get("x_attr"),
            )
            return fit_t

        def _eval(t, deriv=2):
            rho_t, _ = _split(t)
            fit_t = _fit5_at(rho_t, deriv)
            return float(fit_t["REML"]), fit_t

        def _grad(rho, log_phi, fit):
            # newton calls this on the fit it accepts: refit at deriv=2 from
            # the current start when needed, then carry its coefficients as
            # the next start (gam.fit3.r:1368/1503/1551/1627) - rejected
            # trials leave the start alone.
            if fit.get("REML2") is None:
                fit.update(_fit5_at(rho, 2))
            g5["fit"] = fit
            g5["start"] = fit["coefficients"]
            return _to_working(np.asarray(fit["REML1"], dtype=float))

        def _hess(rho, log_phi, fit):
            return _to_working_hess(np.asarray(fit["REML2"], dtype=float))
    elif criterion == "REML3":
        # ordinary families through the gam.fit3 port: the score and its
        # derivatives come with each fit, named as newton names them (REML
        # for (P-)REML/(P-)ML, else the score type, gam.fit3.r:1312-1313);
        # an accepted fit's coefficients and fitted values start the next
        # (gam.fit3.r:1366-1368, 1503-1505, 1551-1553).
        sname3 = g3["sname"]
        eps3 = min(float(g3["epsilon"]), conv_tol / 100.0)
        # bam's compressed refits are Gaussian whatever the response family
        # (bam.r:932)
        fam3 = g3.get("family")
        if fam3 is None:
            fam3 = family
        # an extended family's estimated parameters lead (estimate.gam,
        # mgcv.r:2040-2057): t = [theta, working log sp, log scale], and L
        # gains an identity block for theta
        fit4 = bool(g3.get("fit4"))
        nth3 = int(g3.get("nth", 0)) if fit4 else 0
        T3 = T_work
        if fit4 and nth3 and T_work is not None:
            T3 = np.zeros((T_work.shape[0] + nth3, T_work.shape[1] + nth3))
            T3[:nth3, :nth3] = np.eye(nth3)
            T3[nth3:, nth3:] = T_work

        def _to_w3(g):
            # t(L) %*% grad (gam.fit3.r:1371)
            if T3 is None:
                return g
            return r_matprod(np.ascontiguousarray(T3.T), g.reshape(-1, 1))[:, 0]

        def _to_w3_hess(H):
            # t(L) %*% hess %*% L (gam.fit3.r:1372)
            if T3 is None:
                return H
            return r_matprod(r_matprod(np.ascontiguousarray(T3.T), H), T3)

        def _fit3_at(t, d):
            sp_t = _g3_sp(t, g3, rho_full_fn, n_work, include_log_phi)
            return _g3_fit(g3, family, fam3, sp_t, d, g3["start"], g3["mustart"], eps3)

        def _eval(t, deriv=2):
            fit_t = _fit3_at(t, deriv)
            fit_t["theta"] = np.asarray(t, dtype=float).copy()
            return float(fit_t[sname3]), fit_t

        def _grad(rho, log_phi, fit):
            if fit.get(sname3 + "2") is None:
                fit.update(_fit3_at(fit["theta"], 2))
            g3["fit"] = fit
            g3["start"] = fit["coefficients"]
            g3["mustart"] = fit["fitted.values"]
            return _to_w3(np.asarray(fit[sname3 + "1"], dtype=float))

        def _hess(rho, log_phi, fit):
            return _to_w3_hess(np.asarray(fit[sname3 + "2"], dtype=float))
    elif criterion == "GACV":
        # GACV (gam.fit3.r:751): a GCV sibling for scale-unknown standard
        # families. ρ-only; analytic gradient + Hessian.
        _eval, _grad, _hess = _mk_score_closures("GACV")
    elif criterion == "PREML":
        # P-REML / P-ML (gam.fit3.r:640-665): the Laplace (RE)ML criterion
        # with the Pearson-Laplace scale φ = P/(n−Mp) plugged in (γ≡1),
        # ρ-only. `_gam_fit3_score` profiles φ_P internally for the value
        # (via `_phi_pearson`) and uses `_preml_grad`/`_preml_hessian`.
        _eval, _grad, _hess = _mk_score_closures("PREML")
    else:  # GCV
        _eval, _grad, _hess = _mk_score_closures("GCV")

    is_reml = criterion in ("REML", "REML5", "PREML") or (
        criterion == "REML3" and g3["sname"] == "REML"
    )

    def _score_scale(fit_, val):
        # mgcv's score.scale: |scale.est| + |score| (GCV/UBRE) or
        # |log(scale.est)| + |score| (REML). scale.est is gam.fit3's
        # estimator — Pearson with the Fletcher (2012) correction
        # (gam.fit3.r:596-603, mgcv's default scale.est); for
        # known-scale families it is 1.
        if criterion == "REML3":
            scale_est = float(fit_["scale.est"])
        elif family.scale_known:
            scale_est = 1.0
        else:
            scale_est = _fit3_scale_est(
                fit_,
                family=family,
                y=y,
                wt=wt,
                n=n,
                X=X,
                control=control,
                fisher_view_fn=fisher_view_fn,
            )
        if is_reml:
            scale_est_safe = max(scale_est, 1e-300)
            return abs(np.log(scale_est_safe)) + abs(val)
        return abs(scale_est) + abs(val)

    # None of newton's fits is guarded: an error in the first one
    # (gam.fit3.r:1360) or in any trial (1485, 1530, 1590, ...) ends the
    # fit, as in mgcv. A trial that returns a non-finite score is halved.
    f_prev, fit = _eval(theta)

    # Initial grad/hess at θ₀ and starting active set
    # (gam.fit3.r:1383-1385). Dimensions whose gradient is already
    # below ``score_scale·conv_tol`` start out inactive (excluded
    # from the Newton step). If everything is below threshold, mark
    # all active so the iter has something to move.
    rho0, log_phi0 = _split(theta)
    grad = _grad(rho0, log_phi0, fit)
    # t(L) %*% hess %*% L as formed, its triangles possibly an ulp apart:
    # eigen() reads the lower one (gam.fit3.r:1372, 1438)
    H = _hess(rho0, log_phi0, fit)
    score_scale = _score_scale(fit, f_prev)
    uconv_ind = np.abs(grad) > score_scale * conv_tol
    if not np.any(uconv_ind):
        uconv_ind = np.ones_like(uconv_ind, dtype=bool)

    conv_text = "iteration limit reached"
    last_grad = grad
    last_hess = H
    it_done = 0
    for it in range(max_iter):
        score_scale = _score_scale(fit, f_prev)

        # Active-set masking (gam.fit3.r:1430-1436). Exclude
        # apparently-converged dims from the Newton step. mgcv also
        # computes a tighter ``uconv.ind1`` mask there but never
        # uses it; we follow suit. Safety net: if everything is
        # marked inactive, force the largest-|grad| dim active so
        # the iter still has something to move.
        if not np.any(uconv_ind):
            j = int(np.argmax(np.abs(grad))) if grad.size > 0 else 0
            uconv_ind = np.zeros_like(uconv_ind, dtype=bool)
            if grad.size > 0:
                uconv_ind[j] = True
        if H.size > 0:
            H1 = H[np.ix_(uconv_ind, uconv_ind)]
            grad1 = grad[uconv_ind]
        else:
            H1 = H
            grad1 = grad

        # Eigen analysis on the active subblock with mgcv's
        # pdef/indef flags (gam.fit3.r:1438-1455). ``indef``
        # triggers the SD-fallback; ``pdef`` False blocks
        # immediate-step acceptance.
        if H1.size > 0:
            d, U = _r_eigen_sym(H1)
            sqrt_eps = float(np.finfo(float).eps ** 0.5)
            indef = bool(np.any(-d > abs(float(d[0])) * sqrt_eps))
            if indef and d.size == 1:
                indef = bool(d[0] < -score_scale * sqrt_eps)
            neg = d < 0
            pdef = not bool(np.any(neg))
            d = np.where(neg, -d, d)
            low_d = float(d.max()) * float(np.finfo(float).eps ** 0.7)
            clamp_mask = d < low_d
            if np.any(clamp_mask):
                pdef = False
            d = np.where(clamp_mask, low_d, d)
            nz = d != 0
            d = np.where(nz, 1.0 / np.where(nz, d, 1.0), d)
            Ut_g = r_matprod(np.ascontiguousarray(U.T), grad1.reshape(-1, 1))[:, 0]
            Nstep_active = -r_matprod(U, (d * Ut_g).reshape(-1, 1))[:, 0]
            Nstep = np.zeros_like(grad)
            Nstep[uconv_ind] = Nstep_active
        else:
            Nstep = np.zeros_like(grad)
            pdef = True
            indef = False

        ms = float(np.abs(Nstep).max()) if Nstep.size else 0.0
        if ms > max_step:
            Nstep = max_step * Nstep / ms  # mns * Nstep/ms

        gmax = float(np.abs(grad).max()) if grad.size else 0.0
        Sstep = (-grad / gmax) if gmax > 0 else np.zeros_like(grad)

        def _qerror(step, score_change, *, grad=grad, H=H, score_scale=score_scale):
            if step.size == 0:
                return 0.0
            # sum(grad*step) + 0.5*t(step) %*% hess %*% step
            pred = r_sum(grad * step) + 0.5 * _r_quad(step, H)
            denom = max(abs(pred), abs(score_change)) + score_scale * conv_tol
            # an infinite trial score gives NaN here, as in R; every test that
            # reads qerror checks the score's finiteness first
            with np.errstate(invalid="ignore", over="ignore"):
                return float(abs(pred - score_change) / denom) if denom > 0 else 0.0

        # ----- step acceptance (gam.fit3.r:1486-1641) -----
        # mgcv evaluates the first trial at deriv = pdef·2 (gam.fit3.r:1486)
        # and keeps it as ``b``; ``lsp1``/``score1`` track the latest trial.
        accepted_step = None
        accepted_f = float("inf")
        accepted_fit = None
        sd_unused = True
        f_try, fit_try = _eval(theta + Nstep, deriv=2 if pdef else 0)
        first_fit = fit_try
        cand_step, cand_f, cand_fit = Nstep.copy(), f_try, fit_try
        score_change = f_try - f_prev
        qerror = _qerror(Nstep, score_change)
        ii = 0
        sd_cand = None
        if np.isfinite(f_try) and score_change < 0 and pdef and qerror < qerror_thresh:
            accepted_step, accepted_f, accepted_fit = Nstep.copy(), f_try, fit_try
        elif (not np.isfinite(f_try)) or f_try >= f_prev or qerror >= qerror_thresh:
            step = Nstep.copy()
            score1 = f_try
            while (
                (not np.isfinite(score1)) or score1 >= f_prev or qerror >= qerror_thresh
            ) and ii < max_half:
                if ii == 3 and it < 9:
                    # Newton failing: switch to the SD direction at the
                    # current step length (gam.fit3.r:1521; mgcv's i<10
                    # with 1-based iterations is it<9 here).
                    # s.length <- min(sum(step^2)^.5, maxSstep);
                    # step <- Sstep*s.length/sum(Sstep^2)^.5
                    s_length = min(float(_rpow(r_sum(step * step), 0.5)), max_sd_step)
                    sd_norm = float(_rpow(r_sum(Sstep * Sstep), 0.5))
                    if sd_norm > 0:
                        step = Sstep * s_length / sd_norm
                    sd_unused = False
                else:
                    step = step / 2
                f1, fit1 = _eval(theta + step, deriv=0)
                cand_step, cand_f, cand_fit = step.copy(), f1, fit1
                score1 = f1
                score_change = f1 - f_prev
                if ii > min(4, max_half // 2):
                    qerror = qerror_thresh / 2  # drop the qerror requirement
                else:
                    qerror = _qerror(step, score_change)
                if np.isfinite(f1) and score_change < 0 and qerror < qerror_thresh:
                    if pdef or not sd_unused:
                        accepted_step, accepted_f, accepted_fit = step.copy(), f1, fit1
                    else:
                        # still to be compared with the steepest-descent trial
                        sd_cand = (step.copy(), f1, fit1)
                    score1 = f_prev - abs(f_prev) - 1.0  # leave the loop
                if (
                    (not np.isfinite(score1))
                    or score1 >= f_prev
                    or qerror >= qerror_thresh
                ):
                    ii += 1
            if (not pdef) and sd_unused and ii < max_half and sd_cand is not None:
                cand_step, cand_f, cand_fit = sd_cand

        # ----- indefinite SD trial (gam.fit3.r:1580-1641) -----
        # With an indefinite Hessian and no SD step tried yet, mgcv line-searches
        # the steepest-descent direction and moves to the better of that and
        # the Newton-side candidate (lsp1, score1) — unconditionally, even when
        # neither improves on the current score.
        if (not pdef) and sd_unused and Sstep.size > 0:
            sd_best_step = None
            sd_best_f = float("nan")
            sd_best_fit = None
            sd_step = Sstep * 2  # the first halving gives Sstep itself
            for kk in range(1, 41):
                sd_step = sd_step / 2
                f_sd, fit_sd = _eval(theta + sd_step, deriv=0)
                score_change_sd = f_sd - f_prev
                qerror_sd = _qerror(sd_step, score_change_sd)
                if (not np.isfinite(sd_best_f)) or (
                    np.isfinite(f_sd)
                    and f_sd <= sd_best_f
                    and qerror_sd < qerror_thresh
                ):
                    sd_best_step = sd_step.copy()
                    sd_best_f, sd_best_fit = f_sd, fit_sd
                if (
                    np.isfinite(sd_best_f)
                    and np.isfinite(f_sd)
                    and sd_best_f < f_prev
                    and f_sd > sd_best_f
                ):
                    break
            if np.isfinite(sd_best_f) and sd_best_f < cand_f:
                cand_step, cand_f, cand_fit = sd_best_step, sd_best_f, sd_best_fit
            accepted_step, accepted_f, accepted_fit = cand_step, cand_f, cand_fit

        step_failed = ii == max_half
        if accepted_step is None:
            # Every trial failed (ii == maxHalf, gam.fit3.r:1657): mgcv stops
            # with "step failed" at the current ρ and returns ``b``, the fit of
            # the rejected first trial (gam.fit3.r:1486).
            fit = first_fit
            conv_text = "step failed"
            it_done = it + 1
            break
        theta = theta + accepted_step
        df = abs(accepted_f - f_prev)
        f_prev = accepted_f
        fit = accepted_fit
        it_done = it + 1

        # Recompute grad/hess at the new θ (gam.fit3.r:1505-1508).
        # The convergence test and active-set update use these
        # post-step values, mirroring mgcv's gam.fit3 deriv=2 refit.
        # The family θ state must be re-pinned to the ACCEPTED point:
        # _eval mutates it at every trial candidate, and the accepted
        # candidate is not necessarily the last one evaluated
        # (step-halving / SD line searches probe past it).
        _apply_family_theta(theta)
        rho_n, log_phi_n = _split(theta)
        grad = _grad(rho_n, log_phi_n, fit)
        H = _hess(rho_n, log_phi_n, fit)
        last_grad, last_hess = grad, H

        # mgcv's outer convergence test (gam.fit3.r:1646-1658):
        # require non-indefinite Hessian, max(|grad|) ≤ 5·score_scale·conv_tol,
        # AND |Δscore| ≤ score_scale·conv_tol.
        score_scale = _score_scale(fit, f_prev)
        converged = not indef
        # Refresh active set from new grad/hess (gam.fit3.r:1650-1651).
        diag_H = np.diag(H) if H.size > 0 else np.array([])
        uconv_ind = (np.abs(grad) > score_scale * conv_tol * 0.1) | (
            np.abs(diag_H) > score_scale * conv_tol * 0.1
        )
        if grad.size > 0 and float(np.abs(grad).max()) > score_scale * conv_tol * 5.0:
            converged = False
        if df > score_scale * conv_tol:
            if converged:
                # Otherwise can't progress (gam.fit3.r:1654).
                uconv_ind = np.ones_like(uconv_ind, dtype=bool)
            converged = False
        if step_failed:
            # The indefinite SD move above was taken after the halving loop
            # ran out; mgcv then stops on step failure (gam.fit3.r:1657).
            conv_text = "step failed"
            break
        if converged:
            conv_text = "full convergence"
            break

    # mgcv's newton warns the user when the outer optimizer terminates on a
    # step failure or the iteration cap rather than full convergence
    # (gam.fit3.r:1660-1666) — surface the same "check results carefully" so an
    # unreliable fit is never silent (the indefinite-Hessian / Fisher-fallback
    # corner reaches this exactly when mgcv itself does).
    if conv_text == "step failed":
        import warnings as _warnings

        _warnings.warn(
            "Fitting terminated with step failure - check results carefully",
            stacklevel=2,
        )
    elif conv_text == "iteration limit reached":
        import warnings as _warnings

        _warnings.warn(
            "Iteration limit reached without full convergence - check carefully",
            stacklevel=2,
        )

    outer_info = {
        "conv": conv_text,
        "iter": it_done,
        "grad": last_grad,
        "hess": last_hess,
        "score": float(f_prev),
        "score_scale": float(_score_scale(fit, f_prev)),
    }

    # gam.control(edge.correct=) — mgcv newton(), gam.fit3.r:1670-1700:
    # smoothing parameters at "working infinity" (Hessian-flat
    # directions) get walked back toward the seed in unit log steps
    # until the RE/ML criterion has risen by α (default 0.02) per
    # parameter; derivative quantities recomputed there feed a better
    # Vc (post.proc's k=2 pass). Only the corrected θ is stored here;
    # the constructor recomputes the Vc pieces from it.
    edge_theta1 = None
    if edge_correct and is_reml and theta.size > 0:
        grad2 = np.diag(last_hess) if last_hess.size else np.zeros(0)
        flat = np.where(np.abs(grad2) < np.abs(last_grad) * 100.0)[0]
        alpha_ec = 0.02 if edge_correct is True else float(abs(edge_correct))
        theta1 = theta.copy()
        # mgcv passes the SAME carried `start` (the converged fit's
        # coefficients) to every walk refit and to the final deriv-2
        # b1 refit (gam.fit3.r:1676-1692 — `start` is never
        # reassigned inside the edge block). The REML5 _eval chains
        # its warm start through g5["start"]; pin it so each walk
        # fit — and the caller's k=2 refit — starts from the
        # converged coefficients like mgcv's.
        start_ec = g5["start"] if g5 is not None else None
        if criterion == "REML3":
            start_ec3 = (g3["start"], g3["mustart"])
        if flat.size:
            step_dir = (np.asarray(theta0, dtype=float) > theta) * 2.0 - 1.0
            f1 = f_prev
            for i in flat:
                target = f1 + alpha_ec
                for _ in range(100):
                    if f1 >= target:
                        break
                    theta1[i] = theta1[i] + step_dir[i]
                    if g5 is not None:
                        g5["start"] = start_ec
                    if criterion == "REML3":
                        g3["start"], g3["mustart"] = start_ec3
                    f1_new, _fit1 = _eval(theta1, deriv=0)
                    if not np.isfinite(f1_new):
                        theta1[i] = theta1[i] - step_dir[i]
                        break
                    f1 = f1_new
            _apply_family_theta(theta)
        if g5 is not None:
            g5["start"] = start_ec
        edge_theta1 = theta1
        if criterion == "REML3":
            # the deriv-2 fit at the walked-back point, from the converged
            # start (gam.fit3.r:1686-1700); its Hessian and derivatives ride
            # on outer.info's hess as attributes in mgcv
            g3["start"], g3["mustart"] = start_ec3
            b1 = _fit3_at(theta1, 2)
            outer_info["edge"] = {
                "hess1": _to_w3_hess(np.asarray(b1[sname3 + "2"], dtype=float)),
                "db.drho1": b1["db.drho"],
                "dw.drho1": b1["dw.drho"],
                "lsp1": theta1.copy(),
            }
    outer_fit = fit
    return {
        "theta": theta,
        "outer_info": outer_info,
        "outer_fit": outer_fit,
        "edge_theta1": edge_theta1,
    }


# the outer optimizers gam.outer runs on gam.fit3 (mgcv.r:1665-1717)
_OUTER_FIT3 = (
    ("outer", "newton"),
    ("outer", "bfgs"),
    ("outer", "nlm"),
    ("outer", "optim"),
)


def _g3_sp(t, g3, rho_full_fn, n_work, include_log_phi):
    """``L %*% lsp + lsp0`` for gam.fit3/gam.fit4 from the outer vector
    ``t``: an extended family's estimated parameters first, then the
    smoothing parameters, then the log scale when (RE)ML estimates it
    (estimate.gam, mgcv.r:2025-2057)."""
    t = np.asarray(t, dtype=float)
    nth = int(g3.get("nth", 0)) if g3.get("fit4") else 0
    sp_t = np.concatenate(
        [t[:nth], np.asarray(rho_full_fn(t[nth : nth + n_work]), dtype=float)]
    )
    if include_log_phi:
        sp_t = np.append(sp_t, t[-1])
    return sp_t


def _g3_fit(g3, family, fam3, sp, deriv, start, mustart, epsilon):
    """One gam.fit3 call as the outer optimizers make it, gam.fit4 for an
    extended family (gam.fit3.r:106); ``fam3`` is the family gam.fit3
    fits (bam's compressed refits are Gaussian, bam.r:932)."""
    if g3.get("fit4"):
        from ._fit4 import gam_fit4 as _fit4_port

        return _fit4_port(
            g3["X"],
            g3["y"],
            sp,
            g3["Eb"],
            g3["UrS"],
            family=family,
            weights=g3["weights"],
            start=start,
            etastart=g3["etastart"],
            mustart=mustart,
            offset=g3["offset"],
            U1=g3["U1"],
            Mp=g3["Mp"],
            epsilon=epsilon,
            maxit=g3["maxit"],
            deriv=deriv,
            gamma=g3["gamma"],
            scale=g3["scale"],
            score_type=g3["score_type"],
            null_coef=g3["null_coef"],
            use_wz=g3["use_wz"],
        )
    from ._fit3 import gam_fit3 as _fit3_port

    return _fit3_port(
        g3["X"],
        g3["y"],
        np.asarray(sp, dtype=float),
        g3["Eb"],
        g3["UrS"],
        family=fam3,
        weights=g3["weights"],
        start=start,
        etastart=g3["etastart"],
        mustart=mustart,
        offset=g3["offset"],
        U1=g3["U1"],
        Mp=g3["Mp"],
        epsilon=epsilon,
        maxit=g3["maxit"],
        scale_est=g3["scale_est"],
        deriv=deriv,
        gamma=g3["gamma"],
        scale=g3["scale"],
        score_type=g3["score_type"],
        null_coef=g3["null_coef"],
        pearson_extra=g3.get("pearson_extra", 0.0),
        dev_extra=g3.get("dev_extra", 0.0),
        n_true=g3["n_true"],
        binom_n=g3["binom_n"],
        x_finite=g3["x_finite"],
        cache=g3["cache"],
    )


def bfgs3(
    lsp,
    *,
    conv_tol=1e-6,
    maxNstep=3.0,
    g3,
    family,
    rho_full_fn,
    n_work,
    T_work,
    include_log_phi,
):
    """mgcv ``bfgs`` (gam.fit3.r:1722-2141) over gam.fit3, or gam.fit4 for
    an extended family, on the outer vector ``lsp`` (estimated family
    parameters, working log smoothing parameters, log scale). ``T_work``
    is mgcv's ``L`` without the family parameters' block (``None`` for the
    identity). See :func:`_bfgs_core`."""
    fam3 = g3.get("family")
    if fam3 is None:
        fam3 = family
    # if (control$epsilon>conv.tol/100) control$epsilon <- conv.tol/100
    epsilon = min(float(g3["epsilon"]), conv_tol / 100.0)
    nth = int(g3.get("nth", 0)) if g3.get("fit4") else 0
    L = T_work
    if L is not None and nth:
        La = np.zeros((L.shape[0] + nth, L.shape[1] + nth))
        La[:nth, :nth] = np.eye(nth)
        La[nth:, nth:] = L
        L = La

    def _fit(t, d, start, mustart):
        sp_t = _g3_sp(t, g3, rho_full_fn, n_work, include_log_phi)
        return _g3_fit(g3, family, fam3, sp_t, d, start, mustart, epsilon)

    return _bfgs_core(
        lsp,
        fit=_fit,
        L=L,
        nth=nth,
        sname=g3["sname"],
        reml=g3["score_type"] in ("REML", "P-REML", "ML", "P-ML"),
        conv_tol=conv_tol,
        maxNstep=maxNstep,
        start=g3["start"],
        mustart=g3["mustart"],
    )


def _bfgs_core(
    lsp,
    *,
    fit,
    L,
    nth,
    sname,
    reml,
    conv_tol,
    maxNstep,
    start,
    mustart,
    max_step=200,
):
    """The body of mgcv's ``bfgs`` (gam.fit3.r:1722-2141). BFGS on the
    outer vector ``lsp`` with step lengths meeting the Wolfe conditions by
    Nocedal and Wright's algorithms 3.5 and 3.6 (``zoom``), the initial
    inverse Hessian from a finite difference of the gradient made positive
    definite, and the roll back of working-infinite smoothing parameters.
    ``fit(lsp, deriv, start, mustart)`` is gam.fit3 at ``L %*% lsp +
    lsp0``, returning the score ``sname``, its gradient ``sname1``,
    ``dVkk``, ``coefficients``, ``fitted.values`` and ``scale.est``; ``L``
    is ``None`` for the identity and ``nth`` counts the family parameters
    leading ``lsp``. The score scale is ``1 + |score|`` under (RE)ML
    (``reml``), else ``|scale.est| + |score|``. Returns the converged
    ``lsp`` as ``theta``, the final deriv-1 fit as ``object`` and
    ``outer_info`` (``conv``, ``iter``, ``grad``, ``hess``, the inverse of
    the BFGS Hessian, ``score.hist``, ``score``)."""
    sname1 = sname + "1"
    lsp = np.asarray(lsp, dtype=float).copy()
    k = lsp.size
    Lm = np.eye(k) if L is None else L
    _fit = fit

    def _tL(g):
        # t(L) %*% b[[sname1]]
        g = np.asarray(g, dtype=float)
        if L is None:
            return g.copy()
        return r_matprod(np.ascontiguousarray(L.T), g.reshape(-1, 1))[:, 0]

    initial_lsp = lsp.copy()
    ilsp = lsp.copy()
    b = _fit(ilsp, 1, start, mustart)
    initial = {
        "alpha": 0.0,
        "mustart": b["fitted.values"],
        "start": b["coefficients"],
    }
    score = float(b[sname])
    grad = _tL(b[sname1])

    # dVkk refers to the smoothing parameters only: L reduced to them
    nr_dv = np.asarray(b["dVkk"]).shape[0]
    if nth > 0:
        nind = Lm.shape[1] - nth - (1 if nth + nr_dv < Lm.shape[0] else 0)
        spind = nth + np.arange(nind) if nind > 0 else np.zeros(0, dtype=int)
        rspind = nth + np.arange(nr_dv)
    else:
        nind = Lm.shape[1] - (1 if nr_dv < Lm.shape[0] else 0)
        spind = np.arange(nind) if nind > 0 else np.zeros(0, dtype=int)
        rspind = np.arange(nr_dv)
    L0 = np.ascontiguousarray(Lm[np.ix_(rspind, spind)])

    def _dvkk(fit):
        # diag(t(L0) %*% b$dVkk %*% L0)
        if spind.size == 0:
            return np.zeros(0)
        dV = np.asarray(fit["dVkk"], dtype=float)
        return np.diag(r_matprod(r_matprod(np.ascontiguousarray(L0.T), dV), L0))

    initial["dVkk"] = _dvkk(b)
    initial["score"] = score
    initial["grad"] = grad
    initial["scale.est"] = float(b["scale.est"])
    if reml:
        score_scale = 1.0 + abs(initial["score"])
    else:
        score_scale = abs(initial["scale.est"]) + abs(initial["score"])
    start0 = b["coefficients"]
    mustart0 = b["fitted.values"]

    B = np.eye(k)
    feps = 1e-4
    for i in range(k):
        jlsp = lsp.copy()
        jlsp[i] = jlsp[i] + feps
        bi = _fit(jlsp, 1, start0, mustart0)
        grad1 = _tL(bi[sname1])
        B[i, :] = (grad1 - grad) / feps
    # force the initial Hessian positive definite, and invert
    B = (B + B.T) / 2.0
    ev, V = _r_eigen_sym(B)
    ev = np.abs(ev)
    thresh = float(np.max(ev)) * 1e-4
    ev[ev < thresh] = thresh
    B = r_matprod(V, np.ascontiguousarray(V.T) / ev[:, None])
    ilsp = lsp.copy()
    c1, c2 = 1e-4, 0.9
    score_hist = [initial["score"]]
    uconv = np.ones(k, dtype=bool)
    rolled_back = False
    step = np.zeros(k)

    def zoom(lo, hi):
        for _ in range(40):
            tr = {"alpha": (lo["alpha"] + hi["alpha"]) / 2.0}
            lsp_z = ilsp + step * tr["alpha"]
            bz = _fit(lsp_z, 0, initial["start"], initial["mustart"])
            tr["mustart"] = bz["fitted.values"]
            tr["scale.est"] = float(bz["scale.est"])
            tr["start"] = bz["coefficients"]
            tr["score"] = float(bz[sname])
            if (
                tr["score"] > initial["score"] + tr["alpha"] * c1 * initial["dscore"]
                or tr["score"] >= lo["score"]
            ):
                hi = tr
            else:
                bz = _fit(lsp_z, 1, initial["start"], initial["mustart"])
                tr["grad"] = _tL(bz[sname1])
                tr["dVkk"] = _dvkk(bz)
                tr["scale.est"] = float(bz["scale.est"])
                tr["dscore"] = r_sum(step * tr["grad"])
                if abs(tr["dscore"]) <= -c2 * initial["dscore"]:
                    return tr
                if tr["dscore"] * (hi["alpha"] - lo["alpha"]) >= 0:
                    hi = lo
                lo = tr
        return None

    it = 0
    trial = None
    converged = False
    for it in range(1, max_step + 1):
        step = np.zeros(k)
        if np.any(uconv):
            step[uconv] = r_matprod(
                np.ascontiguousarray(-B[np.ix_(uconv, uconv)]),
                initial["grad"][uconv].reshape(-1, 1),
            )[:, 0]
        if r_sum(step * initial["grad"]) >= 0:
            # not descending: scaled steepest descent
            step = -np.diag(B) * initial["grad"]
            step[~uconv] = 0.0
        ms = float(np.max(np.abs(step)))
        trial = {}
        if ms > maxNstep:
            trial["alpha"] = maxNstep / ms
            alpha_max = trial["alpha"] * 1.05
        else:
            trial["alpha"] = 1.0
            alpha_max = min(2.0, maxNstep / ms if ms > 0 else math.inf)
        initial["dscore"] = r_sum(step * initial["grad"])
        prev = initial
        deriv = 1
        while True:  # step length control, N&W Alg 3.5
            lsp = ilsp + trial["alpha"] * step
            b = _fit(lsp, deriv, prev["start"], prev["mustart"])
            trial["score"] = float(b[sname])
            if deriv > 0:
                trial["grad"] = _tL(b[sname1])
                trial["dVkk"] = _dvkk(b)
                trial["dscore"] = r_sum(trial["grad"] * step)
                deriv = 0
            else:
                trial.pop("grad", None)
                trial.pop("dscore", None)
            trial["mustart"] = b["fitted.values"]
            trial["start"] = b["coefficients"]
            trial["scale.est"] = float(b["scale.est"])
            # first Wolfe condition, sufficient decrease
            if trial["score"] > initial["score"] + c1 * trial["alpha"] * initial[
                "dscore"
            ] or (deriv == 0 and trial["score"] >= prev["score"]):
                trial = zoom(prev, trial)
                break
            if "dscore" not in trial:
                b = _fit(lsp, 1, trial["start"], trial["mustart"])
                trial["grad"] = _tL(b[sname1])
                trial["dscore"] = r_sum(trial["grad"] * step)
                trial["scale.est"] = float(b["scale.est"])
                trial["dVkk"] = _dvkk(b)
            if abs(trial["dscore"]) <= -c2 * initial["dscore"]:
                break  # second Wolfe condition met
            if trial["dscore"] >= 0:
                trial = zoom(trial, prev)
                break
            prev = trial
            if trial["alpha"] == alpha_max:
                break
            trial = {"alpha": min(prev["alpha"] * 1.3, alpha_max)}

        if trial is None:  # step failed
            lsp = ilsp.copy()
            if rolled_back:
                break
            # working infinite smoothing parameters?
            uconv = np.abs(initial["grad"]) > score_scale * conv_tol * 0.1
            uconv[spind] = uconv[spind] | (
                np.abs(initial["dVkk"]) > score_scale * conv_tol * 0.1
            )
            if np.sum(~uconv) == 0:
                break
            trial = dict(initial)
            converged = True
        else:  # update the inverse Hessian
            yg = trial["grad"] - initial["grad"]
            step = step * trial["alpha"]
            rho = r_sum(yg * step)
            if rho > 0:
                if it == 1:
                    # initial step: scale as the step taken (N&W p143)
                    B = B * trial["alpha"]
                rho = 1.0 / rho
                sc = step.reshape(-1, 1)
                B = B - rho * r_matprod(sc, r_matprod(yg.reshape(1, -1), B))
                B = (
                    B
                    - rho * r_matprod(r_matprod(B, yg.reshape(-1, 1)), sc.T)
                    + rho * r_matprod(sc, sc.T)
                )
            score_hist.append(trial["score"])
            ilsp = ilsp + step
            lsp = ilsp.copy()
            converged = True
            if reml:
                score_scale = 1.0 + abs(trial["score"])
            else:
                score_scale = abs(trial["scale.est"]) + abs(trial["score"])
            uconv = np.abs(trial["grad"]) > score_scale * conv_tol
            if np.sum(uconv):
                converged = False
            # tighter than convergence
            uconv = np.abs(trial["grad"]) > score_scale * conv_tol * 0.1
            uconv[spind] = uconv[spind] | (
                np.abs(trial["dVkk"]) > score_scale * conv_tol * 0.1
            )
            if abs(initial["score"] - trial["score"]) > score_scale * conv_tol:
                if not np.sum(uconv):
                    uconv = np.ones(k, dtype=bool)
                converged = False
        # roll back working infinite smoothing parameters to where the
        # score carries information about them
        if converged:
            if np.sum(~uconv) == 0 or rolled_back:
                break
            rolled_back = True
            counter = 0
            uconv0 = uconv.copy()
            while np.sum(~uconv0) > 0 and counter < 5:
                lsp[~uconv0] = lsp[~uconv0] * 0.8 + initial_lsp[~uconv0] * 0.2
                b = _fit(lsp, 1, trial["start"], trial["mustart"])
                trial["score"] = float(b[sname])
                trial["grad"] = _tL(b[sname1])
                trial["dscore"] = r_sum(trial["grad"] * step)
                trial["scale.est"] = float(b["scale.est"])
                trial["dVkk"] = _dvkk(b)
                counter += 1
                uconv0 = np.abs(trial["grad"]) > score_scale * conv_tol * 20
                uconv0[spind] = uconv0[spind] | (
                    np.abs(trial["dVkk"]) > score_scale * conv_tol * 20
                )
                uconv0 = uconv0 | uconv
            uconv = np.ones(k, dtype=bool)
            ilsp = lsp.copy()
        initial = dict(trial)
        initial["alpha"] = 0.0

    if trial is None:
        ct = "step failed"
        lsp = ilsp.copy()
        trial = initial
    elif it == max_step:
        ct = "iteration limit reached"
    else:
        ct = "full convergence"
    b = _fit(lsp, 1, trial["start"], trial["mustart"])
    score = float(b[sname])
    grad = _tL(b[sname1])
    # the approximate Hessian, the pseudo-inverse of B
    ev, V = _r_eigen_sym(B)
    ind = ev > float(np.max(ev)) * float(np.finfo(float).eps) ** 0.9
    ev = np.where(ind, 1.0 / np.where(ind, ev, 1.0), 0.0)
    hess = r_matprod(V, ev[:, None] * np.ascontiguousarray(V.T))
    for w in b.get("warn") or ():
        warnings.warn(str(w), stacklevel=2)
    return {
        "theta": lsp,
        "object": b,
        "outer_info": {
            "conv": ct,
            "iter": it,
            "grad": grad,
            "hess": hess,
            "score.hist": np.asarray(score_hist, dtype=float),
            "score": score,
        },
    }


def bfgs(
    theta0, *, conv_tol=1e-6, max_Nstep=3.0, max_step=200, g5, family, L, rho_full_fn
):
    """mgcv ``bfgs`` (gam.fit3.r:1722-2141) for general families, whose
    gam.fit3 calls go to gam.fit5 (gam.fit3.r:100-104): the REML score,
    its gradient and ``dVkk`` from fits at ``deriv`` 0 or 1. It is the
    outer optimizer mgcv takes for a family whose likelihood has only
    first derivatives of its Hessian (``available.derivs == 1``,
    mgcv.r:1907), where newton's second derivatives are unavailable, and
    any general family asking for it. See :func:`_bfgs_core`.

    ``theta0`` is the working log smoothing parameters; the returned
    ``theta`` the converged ones. The final deriv-1 fit is left on
    ``g5["fit"]`` and its coefficients on ``g5["start"]``."""
    inner_eps = min(float(g5["epsilon"]), conv_tol / 100.0)

    def _fit(lsp_work, d, start, mustart):
        fit = _gam_fit5(
            g5["X"],
            g5["y"],
            rho_full_fn(np.asarray(lsp_work, dtype=float)),
            g5["sl"],
            family=family,
            lpi=g5["lpi"],
            weights=g5["weights"],
            offset=g5["offsets"],
            Mp=g5["Mp"],
            deriv=d,
            start=start,
            gamma=g5["gamma"],
            epsilon=inner_eps,
            maxit=g5["maxit"],
            x_attr=g5.get("x_attr"),
        )
        fit["fitted.values"] = fit["fitted_values"]
        fit["scale.est"] = fit["scale_est"]
        return fit

    res = _bfgs_core(
        theta0,
        fit=_fit,
        L=L,
        nth=0,
        sname="REML",
        reml=True,
        conv_tol=conv_tol,
        maxNstep=max_Nstep,
        start=g5["start"],
        mustart=None,
        max_step=max_step,
    )
    g5["fit"] = res["object"]
    g5["start"] = res["object"]["coefficients"]
    return {"theta": res["theta"], "outer_info": res["outer_info"]}


def gam_outer(
    theta0,
    *,
    optimizer,
    criterion,
    control,
    include_log_phi=False,
    include_family_theta=False,
    newton_fn=None,
    bfgs_fn=None,
):
    """mgcv ``gam.outer`` (mgcv.r:1634): dispatch the smoothing-parameter
    optimization to the chosen outer optimizer and return the converged
    working log-sp θ̂.

    The seed θ₀ and the post-optimization fit unpacking are estimate.gam's
    job (hea's constructor); the extended-Fellner-Schall (efs) path is
    handled there too, as in mgcv. The optimizer machinery is threaded as
    callables — `newton`/`bfgs` are the free module fns (via the class's
    thin `_outer_*` shims, which source their many data/poly args from
    ``self``) — so the standard, extended (bam) and general-family
    constructors all reuse this one dispatch. Control knobs come from
    ``control["newton"]`` (mgcv's ``G$control``): conv.tol, maxNstep,
    maxSstep, maxHalf."""
    _nt = control["newton"]
    if optimizer == "bfgs":
        return bfgs_fn(theta0, conv_tol=_nt["conv_tol"], max_Nstep=_nt["maxNstep"])
    return newton_fn(
        theta0,
        criterion=criterion,
        include_log_phi=include_log_phi,
        include_family_theta=include_family_theta,
        conv_tol=_nt["conv_tol"],
        max_step=_nt["maxNstep"],
        max_sd_step=_nt["maxSstep"],
        max_half=_nt["maxHalf"],
    )


def gam_outer_nlm_optim(
    theta0,
    *,
    optimizer2,
    criterion,
    fscale,
    control,
    include_log_phi,
    include_family_theta,
    n_work,
    family,
    scale_fixed_value,
    fit_fn,
    score_fn,
    rho_full_fn,
    T_working_fn,
    g3=None,
):
    """mgcv ``gam.outer``'s nlm/optim branch (mgcv.r:1692-1717) with the
    three gam.fit3 objective wrappers it drives — ``gam2objective``
    (deriv-0 score), ``gam2derivative`` (deriv-1 gradient) and
    ``gam4objective`` (score + gradient attribute for nlm), all from
    gam.fit3.r:2145-2211.

    The optimizer sees mgcv's lsp layout ``[θ_fam | ρ_work | log φ?]``
    (estimate.gam prepends family θ, mgcv.r:2040-2057, and appends the
    log-scale slot) so that every dot product and line-search decision
    inside :func:`hea.R.optimize.nlm` / :func:`hea.R.optimize.optim`
    accumulates in exactly R's coordinate order; hea's working layout
    ``[ρ_work | log φ? | θ_fam]`` is recovered by an exact permutation
    at the score boundary. ``L``/``lsp0`` (id-linked / partially fixed
    sp) are supported exactly as in mgcv: the objectives map working →
    full lsp via ``rho_full_fn`` and chain gradients back through
    ``T_work`` (mgcv's ``t(L)%*%ret``).

    nlm is called as mgcv does (mgcv.r:1697-1703): ``typsize = lsp``
    (the *initial* iterate — negative entries are made positive by
    UNCMIN's optchk), ``fscale = null.scale``, and the gam.control nlm
    knobs; optim as mgcv.r:1706-1708: L-BFGS-B with ``fnscale =
    null.scale``, ``factr`` from control and ``lmm = min(5,
    length(lsp))``. When ``lsp`` is empty mgcv coerces the method to
    ``"no.sps"`` (mgcv.r:1646-1648): no optimizer runs and the single
    final ``gam2objective`` fit is returned (``outer_info`` None).

    Like mgcv, the returned object is the FINAL ``gam2objective`` call's
    deriv-0 fit (mgcv.r:1711-1716) — so no ``db.drho``-derived pieces
    (Vc/edf2/sp-uncertainty CIs) exist on this path, exactly as for a
    deriv-0 mgcv fit. Returns ``{"theta", "fit", "outer_info",
    "score"}`` with ``theta`` in hea's working layout.
    """
    from ..R.optimize import nlm as _r_nlm
    from ..R.optimize import optim as _r_optim

    theta0 = np.asarray(theta0, dtype=float)
    n_theta_fam = family.n_theta if include_family_theta else 0
    n_extra = (1 if include_log_phi else 0) + n_theta_fam
    T_work = T_working_fn(n_extra)

    fit4 = g3 is not None and bool(g3.get("fit4"))

    def _to_lsp(t):
        if fit4:  # already mgcv's [theta | log sp | log scale]
            return np.asarray(t, dtype=float)
        base = n_work + (1 if include_log_phi else 0)
        return np.concatenate([t[base : base + n_theta_fam], t[:base]])

    def _to_working(lsp):
        if fit4:
            return np.asarray(lsp, dtype=float)
        return np.concatenate([lsp[n_theta_fam:], lsp[:n_theta_fam]])

    def _eval3(lsp, deriv, start):
        # the objectives on the gam.fit3 port: gam.fit3 at
        # L %*% lsp + lsp0 from the user's start (gam2derivative passes
        # none), control$epsilon as given, the gradient mapped by t(L)
        from ._fit3 import gam_fit3 as _fit3_port

        if fit4:
            # an extended family: gam.fit4 at [theta, L lsp + lsp0, log
            # scale], L carrying an identity block for theta (mgcv.r:
            # 2048-2056)
            from ._fit4 import gam_fit4 as _fit4_port

            nth = int(g3.get("nth", 0))
            la = np.asarray(lsp, dtype=float)
            sp_t = np.concatenate(
                [la[:nth], np.asarray(rho_full_fn(la[nth : nth + n_work]), dtype=float)]
            )
            if include_log_phi:
                sp_t = np.append(sp_t, la[-1])
            fit_t = _fit4_port(
                g3["X"],
                g3["y"],
                sp_t,
                g3["Eb"],
                g3["UrS"],
                family=family,
                weights=g3["weights"],
                start=g3["start"] if start else None,
                etastart=g3["etastart"],
                mustart=g3["mustart"],
                offset=g3["offset"],
                U1=g3["U1"],
                Mp=g3["Mp"],
                epsilon=g3["epsilon"],
                maxit=g3["maxit"],
                deriv=deriv,
                gamma=g3["gamma"],
                scale=g3["scale"],
                score_type=g3["score_type"],
                null_coef=g3["null_coef"],
                use_wz=g3["use_wz"],
            )
            out = {"score": float(fit_t[g3["sname"]])}
            if deriv:
                g = np.asarray(fit_t[g3["sname"] + "1"], dtype=float)
                if T_work is not None:
                    T3 = np.zeros((T_work.shape[0] + nth, T_work.shape[1] + nth))
                    T3[:nth, :nth] = np.eye(nth)
                    T3[nth:, nth:] = T_work
                    g = r_matprod(np.ascontiguousarray(T3.T), g.reshape(-1, 1))[:, 0]
                out["grad"] = g
            return fit_t, out

        t = _to_working(np.asarray(lsp, dtype=float))
        sp_t = np.asarray(rho_full_fn(t[:n_work]), dtype=float)
        if include_log_phi:
            sp_t = np.append(sp_t, t[n_work])
        fit_t = _fit3_port(
            g3["X"],
            g3["y"],
            sp_t,
            g3["Eb"],
            g3["UrS"],
            family=family,
            weights=g3["weights"],
            start=g3["start"] if start else None,
            etastart=g3["etastart"],
            mustart=g3["mustart"],
            offset=g3["offset"],
            U1=g3["U1"],
            Mp=g3["Mp"],
            epsilon=g3["epsilon"],
            maxit=g3["maxit"],
            scale_est=g3["scale_est"],
            deriv=deriv,
            gamma=g3["gamma"],
            scale=g3["scale"],
            score_type=g3["score_type"],
            null_coef=g3["null_coef"],
            n_true=g3["n_true"],
            binom_n=g3["binom_n"],
            x_finite=g3["x_finite"],
            cache=g3["cache"],
        )
        out = {"score": float(fit_t[g3["sname"]])}
        if deriv:
            g = np.asarray(fit_t[g3["sname"] + "1"], dtype=float)
            if T_work is not None:
                g = r_matprod(np.ascontiguousarray(T_work.T), g.reshape(-1, 1))[:, 0]
            out["grad"] = g
        return fit_t, out

    def _eval(lsp, deriv, start=True):
        if g3 is not None:
            return _eval3(lsp, deriv, start)
        t = _to_working(np.asarray(lsp, dtype=float))
        rho_t = rho_full_fn(t[:n_work])
        lp_t = float(t[n_work]) if include_log_phi else float(np.log(scale_fixed_value))
        if n_theta_fam > 0:
            base = n_work + (1 if include_log_phi else 0)
            family.set_theta(t[base : base + n_theta_fam])
        fit_t = fit_fn(rho_t)
        out = score_fn(
            rho_t,
            lp_t,
            fit_t,
            deriv,
            criterion,
            include_log_phi=include_log_phi,
            include_family_theta=include_family_theta,
            T_work=T_work,
        )
        return fit_t, out

    fit_cell = [None]

    def gam2objective(lsp):
        fit_t, out = _eval(lsp, 0)
        fit_cell[0] = fit_t
        return float(out["score"])

    def gam2derivative(lsp):
        _, out = _eval(lsp, 1, start=False)
        return _to_lsp(np.asarray(out["grad"], dtype=float))

    def gam4objective(lsp):
        fit_t, out = _eval(lsp, 1)
        fit_cell[0] = fit_t
        return (float(out["score"]), _to_lsp(np.asarray(out["grad"], dtype=float)))

    ctrl = control or _GAM_CONTROL_DEFAULTS
    lsp = _to_lsp(theta0)
    if lsp.size == 0:
        b = None  # mgcv's "no.sps"
    elif optimizer2 == "nlm":
        cn = ctrl["nlm"]
        b = _r_nlm(
            gam4objective,
            lsp,
            typsize=lsp.copy(),
            fscale=fscale,
            stepmax=cn["stepmax"],
            ndigit=cn["ndigit"],
            gradtol=cn["gradtol"],
            steptol=cn["steptol"],
            iterlim=cn["iterlim"],
            check_analyticals=cn["check_analyticals"],
        )
        lsp = np.asarray(b["estimate"], dtype=float)
    else:
        b = _r_optim(
            lsp,
            gam2objective,
            gam2derivative,
            method="L-BFGS-B",
            control={
                "fnscale": fscale,
                "factr": ctrl["optim"]["factr"],
                "lmm": min(5, lsp.size),
            },
        )
        lsp = np.asarray(b["par"], dtype=float)
    # final model fit, with warnings (mgcv.r:1711)
    score = gam2objective(lsp)
    if g3 is not None:
        fit_cell[0]["score"] = score
    return {
        "theta": _to_working(lsp),
        "fit": fit_cell[0],
        "outer_info": b,
        "score": score,
    }


def efsudr(
    rho0,
    *,
    log_phi0,
    family,
    family_mgcv_extended,
    fit_fn,
    reml_fn,
    scale_est_fn,
    fisher_view_fn,
    UrS,
    reparam_Y,
    reparam_cache,
    p,
    n,
    control,
    scale_fixed_value,
):
    """mgcv ``efsudr`` (gam.fit4.r:822-938): the extended Fellner-Schall
    outer loop for regular AND extended families, PIRLS by
    gam.fit3/gam.fit4 at ``scoreType="EFS"`` (→ REML value at deriv 0,
    plus ``ldetS1 = ∂log|Sλ|₊/∂ρ`` from gam.reparam).

    mgcv threads one ``lsp = [θ_fam | ρ_sp | log φ?]`` vector through the
    fits; hea's fitters read θ from the family state and φ never enters
    PIRLS (regular) / enters as ``efs_scale`` (extended EFS), so this
    port carries the (θ, log φ) slots as explicit state snapshots and
    re-seeds ``family.set_theta`` before every fit — reproducing lsp
    threading exactly, including the re-seed from the pre-trial state on
    step contraction and on a rejected step extension, and mgcv's
    scale-slot quirk on extension (``lsp2[len] <- log(fit$scale)`` reads
    the lsp1-fit, not fit2, gam.fit4.r:900).

    Per-fit REML (mgcv units = hea ``_reml``/2, evaluated by
    ``reml_fn``): regular families at the lsp trial scale
    (gam.fit3.r:121-124); extended families at the fit's own final scale
    (``fit.scale_est`` — gam.fit4's local ``scale``, estimate.theta-
    updated for scale-unknown tw, gam.fit4.r:735). ``gamma`` is 1
    throughout — gam.outer's efs call drops it (mgcv.r:1665) and efsudr
    hard-codes ``gamma=1`` (so a user gamma≠1 is ignored on this path,
    exactly as in mgcv; hea's post-fit ``REML_criterion`` re-evaluates
    with the user gamma and diverges from mgcv's ``gcv.ubre`` only in
    that corner).

    The EFS update per penalty (gam.fit4.r:870-878):

        trVS_j = tr(UrSⱼ'Y'(V/φ)Y·UrSⱼ),  bSbⱼ = ‖β'Y·UrSⱼ‖²,
        a = max(0, ldetS1·e^{−ρ} − trVS),  r = a/max(0,bSb)·φ,
        ρ' = min(ρ + log(r)·mult, efs.lspmax)

    with Y the total-penalty range basis (mgcv ``U1[,1:(p−Mp)]`` =
    ``reparam_Y``), V/φ = (X'W_F·X+Sλ)⁻¹ — mgcv's ``rV`` is built from
    the EXPECTED (Fisher) weights ``wf``, re-factoring when PIRLS ran
    full Newton (gdi.c:2262 "get rV and K using E(W)"; hea's
    ``fisher_view_fn``) — and φ the edf-corrected ``fit$scale·n/(n−edf)``
    for scale-unknown extended families. Step control: ×2 extension when max|Δρ|<.05 improved,
    halving while worse and mult>1; stop when the EFS step is small and
    REML flat over 3 steps (``efs.tol``), or the deviance stalls
    (``100·eps·|dev|`` — mgcv's ``control$eps`` partial-matches
    ``epsilon``), or after ``efs_maxit`` (mgcv hard-codes 200).

    mgcv's efsudr takes NO ``L``/``lsp0`` (gam.outer:1665 never passes
    them) — id-linked or partially-fixed smoothing parameters are
    unsupported upstream; ``estimate_gam`` raises before calling this.
    """
    ctrl = control or _GAM_CONTROL_DEFAULTS
    epsilon = ctrl["epsilon"]
    efs_lspmax = ctrl["efs_lspmax"]
    efs_tol = ctrl["efs_tol"]
    efs_maxit = ctrl["efs_maxit"]
    if UrS is None or reparam_Y is None:
        raise RuntimeError(
            "optimizer='efs' needs the gam.reparam range-space basis "
            "(UrS); this model fell back to the assembled-eigen path."
        )
    estimate_scale = log_phi0 is not None
    nsp = len(UrS)
    rho = np.asarray(rho0, dtype=float) + 2.5  # lsp[spind] + 2.5
    log_phi = log_phi0
    mult = 1.0
    n_theta = int(family.n_theta)

    def _fit_and_score(rho_c, log_phi_c, theta_c):
        if theta_c is not None:
            family.set_theta(theta_c)
        if family_mgcv_extended:
            trial = (
                float(np.exp(log_phi_c)) if estimate_scale else float(scale_fixed_value)
            )
            fit_c = fit_fn(rho_c, efs_scale=trial)
            se_c = float(fit_c.scale_est)
            lp_reml = float(np.log(se_c))
        else:
            fit_c = fit_fn(rho_c)
            se_c = float(scale_est_fn(fit_c)) if estimate_scale else None
            lp_reml = (
                float(log_phi_c) if estimate_scale else float(np.log(scale_fixed_value))
            )
        reml_c = 0.5 * float(reml_fn(rho_c, lp_reml, fit_c))
        return fit_c, reml_c, lp_reml, se_c

    def _get_theta():
        return family.get_theta().copy() if n_theta > 0 else None

    def _refresh_log_phi(se_c):
        # lsp[length(lsp)] <- log(fit$scale) (gam.fit4.r:845/887).
        return float(np.log(se_c)) if estimate_scale else None

    theta_state = _get_theta()
    fit, fit_reml, fit_lp_reml, fit_se = _fit_and_score(rho, log_phi, theta_state)
    theta_state = _get_theta()  # lsp[thind] <- getTheta()
    log_phi = _refresh_log_phi(fit_se)

    score_hist = np.zeros(efs_maxit)
    bSb = np.zeros(nsp)
    trVS = np.zeros(nsp)
    Y = reparam_Y
    old_dev = None
    it = 0
    for it in range(1, efs_maxit + 1):
        beta = np.asarray(fit.beta, dtype=float)
        Yb = Y.T @ beta  # coefs in penalty range space
        fit_F = fisher_view_fn(fit)  # rV is Fisher-weight (gdi2)
        for i in range(nsp):
            M_i = Y @ UrS[i]  # p × k_i, S_i = M_i·M_i'
            Z_i = cho_solve((fit_F.A_chol, fit_F.A_chol_lower), M_i)
            trVS[i] = float(np.sum(M_i * Z_i))  # tr(M_i'(V/φ)M_i)
            xx = Yb @ UrS[i]
            bSb[i] = float(np.sum(xx * xx))  # β'S_iβ
        # φ for the update: mgcv's ``phi <- fit$scale`` — the ACCEPTED
        # fit's scale.est, edf-corrected for scale-unknown extended
        # families (gam.fit4.r:866-871) — or the fixed scale.
        if estimate_scale:
            phi = float(fit_se)
            if family_mgcv_extended:
                edf = float(p) - float(np.sum(trVS * np.exp(rho)))
                phi = phi * n / (n - edf)
        else:
            phi = float(scale_fixed_value)
        det1 = np.asarray(_reparam_eval(UrS, reparam_cache, rho)["det1"], dtype=float)
        a = np.maximum(0.0, det1 * np.exp(-rho) - trVS)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / np.maximum(0.0, bSb) * phi
        r[(a == 0.0) & (bSb == 0.0)] = 1.0
        r[~np.isfinite(r)] = 1e6
        with np.errstate(divide="ignore"):
            log_r = np.log(r)
        rho1 = np.minimum(rho + log_r * mult, efs_lspmax)
        max_step = float(np.max(np.abs(rho1 - rho)))
        old_reml = fit_reml
        fit, fit_reml, fit_lp_reml, fit_se = _fit_and_score(rho1, log_phi, theta_state)
        theta1 = _get_theta()
        log_phi1 = _refresh_log_phi(fit_se)

        if fit_reml <= old_reml:  # improvement
            if max_step < 0.05:  # near optimum: try ×2 step
                rho2 = np.minimum(rho + log_r * mult * 2.0, efs_lspmax)
                fit2, fit2_reml, fit2_lp_reml, fit2_se = _fit_and_score(
                    rho2, log_phi, theta_state
                )
                theta2 = _get_theta()
                log_phi2 = log_phi1  # mgcv quirk: log(fit$scale), not fit2's
                if fit2_reml < fit_reml:  # accept extension
                    fit, fit_reml, fit_lp_reml, fit_se = (
                        fit2,
                        fit2_reml,
                        fit2_lp_reml,
                        fit2_se,
                    )
                    rho, theta_state, log_phi = rho2, theta2, log_phi2
                    mult = mult * 2.0
                else:  # keep the ×1 step; the next
                    rho, theta_state, log_phi = rho1, theta1, log_phi1
            else:
                rho, theta_state, log_phi = rho1, theta1, log_phi1
        else:  # no improvement: contract,
            while fit_reml > old_reml and mult > 1.0:
                mult = mult / 2.0
                rho1 = np.minimum(rho + log_r * mult, efs_lspmax)
                fit, fit_reml, fit_lp_reml, fit_se = _fit_and_score(
                    rho1, log_phi, theta_state
                )
                theta1 = _get_theta()
                log_phi1 = _refresh_log_phi(fit_se)
            rho, theta_state, log_phi = rho1, theta1, log_phi1
            mult = max(mult, 1.0)
        score_hist[it - 1] = fit_reml
        if (
            it > 3
            and max_step < 0.05
            and float(np.max(np.abs(np.diff(score_hist[it - 4 : it])))) < efs_tol
        ):
            break
        if it == 1:
            old_dev = float(fit.dev)
        else:
            if abs(old_dev - float(fit.dev)) < 100.0 * epsilon * abs(float(fit.dev)):
                break
            old_dev = float(fit.dev)

    if n_theta > 0:
        family.set_theta(theta_state)
    outer_info = {
        "conv": ("iteration limit reached" if it == efs_maxit else "full convergence"),
        "iter": it,
        "score_hist": score_hist[:it].copy(),
    }
    return {
        "fit": fit,
        "rho": rho,
        "log_phi_reml": (fit_lp_reml if estimate_scale else None),
        "outer_info": outer_info,
    }


def _am_fit(
    *,
    X,
    y,
    weights,
    offset,
    slots,
    sp,
    L,
    lsp0,
    rank,
    H,
    gamma,
    sig2,
    control,
    intercept,
    family,
) -> dict:
    """mgcv ``am.fit`` (mgcv.r:2580): the Gaussian identity additive model
    fitted by ``magic`` on the rows with positive weight, smoothing
    parameters by GCV (``sig2 < 0``) or by UBRE at the known scale ``sig2``.
    ``sp`` is ``G$sp`` (the free working smoothing parameters, all -1), ``L``
    and ``lsp0`` map them to the per-penalty log smoothing parameters,
    ``rank`` holds the penalty ranks and ``H`` the fixed penalty. Returns
    mgcv's fit list: ``coefficients``, ``fitted`` (= the linear predictor,
    offset included), ``deviance``, ``null_deviance``, ``df_null``,
    ``sig2``, ``edf``, ``edf1``, ``hat`` (rows with positive weight), ``R``,
    ``rV``, ``Ve``, ``Vp``, ``sp``, ``mgcv_conv``, ``gcv_ubre``, ``aic``,
    ``rank``, ``gcv_ubre_dev`` and ``residuals`` (NaN on rows of zero
    weight)."""
    from ._magic import magic, magic_post_proc

    n = y.size
    if X.shape[1] == 0:
        raise ValueError("Model seems to contain no terms")
    n_score = int(np.sum(weights != 0))
    scale = float(sig2)
    good = weights > 0
    yg = y[good] - offset[good]
    Xg = np.ascontiguousarray(X[good])
    wg = np.sqrt(weights[good])
    mr = magic(
        yg,
        Xg,
        sp,
        slots,
        L=L,
        lsp0=lsp0,
        rank=rank,
        H=H,
        C=np.zeros((0, X.shape[1])),
        w=wg,
        gamma=gamma,
        scale=scale,
        gcv=scale < 0,
        ridge_parameter=control["irls_reg"],
        control={
            "tol": control["mgcv_tol"],
            "step_half": control["mgcv_half"],
            "rank_tol": control["rank_tol"],
        },
        n_score=n_score,
    )
    coef = mr["b"]
    mu = r_matprod(X, coef.reshape(-1, 1))[:, 0] + offset
    dev = r_sum(family.dev_resids(y, mu, weights))
    residuals = np.full(n, np.nan)
    residuals[good] = yg - (mu - offset)[good]
    wtdmu = r_sum(weights * y) / r_sum(weights) if intercept else offset
    nulldev = r_sum(family.dev_resids(y, np.broadcast_to(wtdmu, y.shape), weights))
    n_ok = n - int(np.sum(weights == 0))
    mv = magic_post_proc(Xg, mr, w=wg**2)
    edf_sum = r_sum(mv["edf"])
    dev1 = scale * r_sum(weights) if scale > 0 else dev
    aic_model = family.aic(y, mu, dev1, weights, n) + 2 * edf_sum
    if scale < 0:
        den = n_score - gamma * edf_sum
        gcv_ubre_dev = n_score * dev / (den * den)
    else:
        gcv_ubre_dev = dev / n_score + 2 * gamma * edf_sum / n_score - mr["scale"]
    return {
        "coefficients": coef,
        "residuals": residuals,
        "fitted": mu,
        "deviance": dev,
        "null_deviance": nulldev,
        "df_null": n_ok - int(intercept),
        "sig2": mr["scale"],
        "edf": mv["edf"],
        "edf1": mv["edf1"],
        "hat": mv["hat"],
        "R": mr["R"],
        "rV": mr["rV"],
        "Ve": mv["Ve"],
        "Vp": mv["Vb"],
        "sp": mr["sp"],
        "mgcv_conv": mr["gcv_info"],
        "gcv_ubre": mr["score"],
        "aic": aic_model,
        "rank": mr["gcv_info"]["rank"],
        "gcv_ubre_dev": gcv_ubre_dev,
        "good": good,
        "scale_estimated": scale < 0,
    }


def _total_penalty_space(slots, p: int, H=None):
    """mgcv ``totalPenaltySpace(S, H, off, p)`` (gam.fit3.r:2661-2683): the
    balanced total penalty ``St = H/||H|| + sum_i S_i/||S_i||`` (norms
    ``sqrt(sum(S*S))``, H first), ``eigen(St, symmetric = TRUE)``, and with
    ``ind`` the eigenvalues above ``max * eps^0.66`` the range basis ``Y``,
    the null basis ``Z`` and the root ``E = sqrt(values[ind]) * t(Y)``
    (``E'E = St``). Returns ``(Y, Z, E)``."""
    St = np.zeros((p, p))
    if H is not None:
        hscale = math.sqrt(r_sum(H * H))
        if hscale != 0:
            St = np.asarray(H, dtype=float) / hscale
    for s in slots:
        a, b = s.col_start, s.col_end
        nrm = math.sqrt(r_sum(s.S * s.S))
        if nrm > 0:
            St[a:b, a:b] = St[a:b, a:b] + s.S / nrm
    ev, V = _r_eigen_sym(St)
    ind = ev > float(ev.max()) * float(np.finfo(float).eps) ** 0.66
    Y = V[:, ind]
    return Y, V[:, ~ind], np.sqrt(ev[ind])[:, None] * np.ascontiguousarray(Y.T)


def _penalty_rank(S: np.ndarray) -> int:
    """The rank of penalty ``S`` where the model does not supply one: the
    number of eigenvalues above ``eps^0.8`` times the largest. mgcv takes it
    from the smooth constructor; counting it from the penalty gives the
    same number for every smooth class's own penalties."""
    S = np.asarray(S, dtype=float)
    if S.size == 0:
        return 0
    w = np.linalg.eigvalsh(0.5 * (S + S.T))
    return int(np.sum(w > float(np.finfo(float).eps) ** 0.8 * float(w.max())))


def _slot_rank(slot) -> int:
    """``G$rank``'s entry for a penalty slot (mgcv.r:1482, 1498): the rank
    the model supplies, else the counted one."""
    return slot.rank if slot.rank is not None else _penalty_rank(slot.S)


def _null_space_dim(b) -> int:
    """A smooth block's unpenalized dimension, the count summary.gam
    compares with 0 to choose reTest over testStat (mgcv's
    ``null.space.dim``): the constructor's where it declares one (a re
    smooth's 0, whatever penalty it is given), else the columns less the
    rank of the summed penalties, which gives the constructor's value for
    every other smooth class."""
    if getattr(b, "null_space_dim", None) is not None:
        return b.null_space_dim
    p_b = b.X.shape[1]
    if not b.S:
        return p_b
    S = b.S[0].copy()
    for S_i in b.S[1:]:
        S = S + S_i
    return p_b - _penalty_rank(S)


def _lm_on_L(lsp: np.ndarray, L: np.ndarray, lsp0=None) -> np.ndarray:
    """``as.numeric(coef(lm(lsp ~ L - 1 + offset(lsp0))))``: ``lm.fit``'s
    LINPACK ``Cdqrls`` on ``lsp - lsp0`` at tol 1e-7, aliased coefficients
    NA, unpivoted. fast.REML.fit (fast-REML.r:1768) and bgam.fitd
    (bam.r:690) map their initial log smoothing parameters to the working
    space this way."""
    from ..R.linalg import Cdqrls

    L = np.asarray(L, dtype=float)
    y = np.asarray(lsp, dtype=float)
    if lsp0 is not None:
        y = y - np.asarray(lsp0, dtype=float)
    z = Cdqrls(L, y, 1e-7)
    coef = np.array(z["coefficients"], dtype=float)
    coef[z["rank"] :] = np.nan
    if z["pivoted"]:
        unpiv = np.empty_like(coef)
        unpiv[np.asarray(z["pivot"]) - 1] = coef
        coef = unpiv
    return coef


def _lsp_on_L(lsp: np.ndarray, L: np.ndarray, lsp0=None) -> np.ndarray:
    """``initial.spg``'s tail (mgcv.r:4615-4620) with estimate.gam's ``log``
    of its result: :func:`_lm_on_L`, then ``exp`` and ``log`` again."""
    return np.log(np.exp(_lm_on_L(lsp, L, lsp0)))


def _initial_sp(Xw: np.ndarray, slots, *, XX: bool = False) -> np.ndarray:
    """mgcv ``initial.sp(X, S, off, XX = XX)`` (mgcv.r:4626-4673): per
    penalty, the mean penalized diagonal of ``X'X`` over that of ``S``, then
    every value scaled by powers of 10 until the mean of
    ``diag(X'X) / (diag(X'X) + diag(S_lambda))`` crosses 0.4. ``Xw`` is the
    (already weighted, if applicable) design, or ``X'X`` itself when ``XX``
    is true. Returns def.sp (not logged). ``initial.spg`` calls this on
    ``√w·X``, ``magic`` on its X, bam on ``qrx$R`` or the discrete rail's
    ``X'WX``. Where mgcv's ``if``/``while`` meets a missing value (a penalty
    that penalizes no column, or nothing penalized at all) it stops, and so
    does this."""
    ldxx = np.diag(Xw).copy() if XX else r_colsums(Xw * Xw)
    ldss = ldxx * 0
    pen = np.zeros(ldxx.size, dtype=bool)
    n_sp = len(slots)
    def_sp = np.zeros(n_sp)
    for k, slot in enumerate(slots):
        S_k = slot.S
        absS = np.abs(S_k)
        maS = float(absS.max())
        rsS = r_rowsums(absS, mean=True)
        csS = r_colsums(absS, mean=True)
        dS = np.diag(absS)
        thresh = float(np.finfo(float).eps ** 0.8) * maS
        ind = (rsS > thresh) & (csS > thresh) & (dS > thresh)
        ss = np.diag(S_k)[ind]
        sl = slice(slot.col_start, slot.col_end)
        xx = ldxx[sl][ind]
        pen[sl] |= ind
        sizeXX = r_mean(xx)
        sizeS = r_mean(ss)
        if math.isnan(sizeS):
            raise ValueError("missing value where TRUE/FALSE needed")
        if sizeS <= 0:
            raise ValueError(f"S[[{k + 1}]] matrix is not +ve definite.")
        def_sp[k] = sizeXX / sizeS
        ldss[sl] = ldss[sl] + def_sp[k] * np.diag(S_k)
    if n_sp:
        ind = (ldss > 0) & pen & (ldxx > 0)
        lx = ldxx[ind]
        ls = ldss[ind]

        def frac() -> float:
            v = r_mean(lx / (lx + ls))
            if math.isnan(v):
                raise ValueError("missing value where TRUE/FALSE needed")
            return v

        while frac() > 0.4:
            def_sp = def_sp * 10
            ls = ls * 10
        while frac() < 0.4:
            def_sp = def_sp / 10
            ls = ls / 10
    return def_sp


def _magic_fit_state(
    am,
    rho,
    *,
    family,
    X,
    offset,
    y,
    wt,
    slots,
    p,
    UrS,
    reparam_Y,
    keep_cols,
    reparam_cache,
    H_fixed=None,
):
    """The Gaussian identity ``_FitState`` of an ``am.fit`` result ``am`` at
    the per-penalty log smoothing parameters ``rho``: am.fit's coefficients,
    fitted values and deviance, the working quantities of `_fit_given_rho`'s
    Gaussian branch, and a factor of ``X'WX + Sλ`` from the QR of magic's
    ``R`` (``R'R = X'WX``) stacked on the penalty root."""
    link = family.link
    beta = np.asarray(am["coefficients"], dtype=float)
    Sλ = _s_lambda(slots, p, rho, H_fixed=H_fixed)
    Sλ = 0.5 * (Sλ + Sλ.T)
    E_aug = _penalty_root_of(
        slots, p, UrS, reparam_Y, keep_cols, reparam_cache, rho, H_fixed=H_fixed
    )
    R_fin = np.linalg.qr(np.vstack([np.asarray(am["R"], dtype=float), E_aug]), mode="r")
    diag_R = np.diag(R_fin)
    log_det_A = 2.0 * float(np.sum(np.log(np.abs(diag_R))))
    sgn = np.where(diag_R < 0, -1.0, 1.0)
    A_chol = R_fin * sgn[:, None]
    eta_full = np.asarray(am["fitted"], dtype=float)
    eta = eta_full - offset
    mu = link.linkinv(eta_full)
    pen = float(beta @ Sλ @ beta)
    mu_eta_v = link.mu_eta(eta_full)
    V = family.variance(mu)
    d2g = link.d2link(mu)
    good = (wt > 0.0) & (mu_eta_v != 0.0)
    safe_mu_eta = np.where(good, mu_eta_v, 1.0)
    alpha = 1.0 + (y - mu) * (family.dvar(mu) / V + d2g * mu_eta_v)
    alpha = np.where(alpha == 0.0, np.finfo(float).eps, alpha)
    z = np.where(good, eta + (y - mu) / (safe_mu_eta * alpha), 0.0)
    w = np.where(good, wt * alpha * mu_eta_v**2 / V, 0.0)
    return _FitState(
        beta=beta,
        dev=float(am["deviance"]),
        pen=pen,
        A_chol=A_chol,
        A_chol_lower=False,
        S_full=Sλ,
        log_det_A=log_det_A,
        eta=eta_full,
        mu=mu,
        w=w,
        z=z,
        alpha=alpha,
        is_fisher_fallback=False,
        converged=True,
        boundary=False,
        warn=[],
        E_aug=E_aug,
    )


class _G:
    """mgcv's ``G`` setup bundle (``gam.setup`` output, mgcv.r:1096) — the
    subset ``estimate_gam`` reads for the ordinary-family path. mgcv threads
    the full G (design/penalties/…) and calls ``gam.fit3`` BY NAME; hea threads
    this data plus the fitter callables (the same C1 poly seam newton/bfgs
    already use). Extensible to the general-family / bam paths later."""

    def __init__(
        self,
        *,
        n,
        n_sp,
        n_work,
        Mp,
        L,
        lsp0,
        wt,
        y_arr,
        family,
        scale_known_fit,
        pearson_scale_criterion,
        control,
        fixed_lsp0=None,
        null_mean=None,
        g3=None,
    ):
        self.n = n
        # gam.fit3's fixed arguments when newton evaluates the score by the
        # gam.fit3 port (criterion REML3)
        self.g3 = g3
        self.use_fit3 = g3 is not None
        # mean(y) as get.null.coef takes it (integer responses keep R's
        # integer mean)
        self.null_mean = r_mean(y_arr) if null_mean is None else null_mean
        self.n_sp = n_sp
        self.n_work = n_work
        self.Mp = Mp
        self.L = L
        self.lsp0 = lsp0
        self.fixed_lsp0 = fixed_lsp0
        self.wt = wt
        self.y_arr = y_arr
        self.family = family
        self.scale_known_fit = scale_known_fit
        self.pearson_scale_criterion = pearson_scale_criterion
        self.control = control


class _GGeneral:
    """The general-family (``gam.fit5``) slice of ``G`` — present when the
    family is a general.family (Cox/gamlss/multinom/…). mgcv's ``estimate.gam``
    branches internally on ``inherits(G$family,"general.family")`` (mgcv.r:1893/
    1984/2021/2041); hea mirrors that with ``estimate_gam(..., general=...)``.
    Carries the general-path data (reparameterized design ``X``, penalty ``sl``,
    ``lpi``, ``g5`` warm-fit cache) + the shared bits the general branch reads."""

    def __init__(
        self,
        *,
        n_work,
        Mp,
        wt,
        family,
        control,
        gamma,
        X,
        y,
        sl,
        md_L,
        lpi,
        offsets,
        p,
        slots,
        g5,
        optimizer,
        seed_start=None,
    ):
        self.n_work = n_work
        self.Mp = Mp
        self.wt = wt
        self.family = family
        self.control = control
        self.gamma = gamma
        self.X = X
        self.y = y
        self.sl = sl
        self.md_L = md_L
        self.lpi = lpi
        self.offsets = offsets
        self.p = p
        self.slots = slots
        self.g5 = g5
        self.optimizer = optimizer
        # user start= in the basis initial.spg's family calls expect:
        # irp'd beside the irp'd dense X (mgcv.r:1903 → :1998 ordering),
        # MODEL-basis on the discrete rail.
        self.seed_start = seed_start


def estimate_gam(
    G,
    sp,
    method,
    *,
    rho_full,
    outer_newton,
    fit_given_rho=None,
    initial_sp_rho=None,
    use_am=None,
    am_fit=None,
    phi_pearson=None,
    profile_log_phi_fixed_sp=None,
    magic_fit_state=None,
    get_outer_fit=None,
    general=None,
    outer_bfgs=None,
    outer_bfgs3=None,
    get_outer_info=None,
    optimizer=("outer", "newton"),
    outer_efsudr=None,
    outer_nlm_optim=None,
    in_out=None,
):
    """mgcv ``estimate.gam`` (mgcv.r:1872) — smoothness selection + final fit,
    for BOTH ordinary and general families (mgcv branches internally on the
    family class; hea takes the general slice via ``general=``). Ordinary
    returns ``{fit, rho_hat, sp, log_phi_hat, used_magic, tw_info}``
    (``used_magic``: the fit is ``am.fit``'s); general
    returns ``{fit, rho_hat, sp, outer_info, REML_criterion, converged}``. The
    caller (``gam.__init__`` / ``gam._init_general``) assigns these onto ``self``.

    mgcv threads the setup bundle ``G`` (data) and calls ``gam.fit3`` by name
    (it dispatches to fit4/fit5 internally). hea threads ``G`` plus the fitter
    callables — ``fit_given_rho`` (= gam.fit3/gam.fit4 dispatch), ``outer_newton``
    (= newton), ``am_fit`` (= am.fit), etc. This is the same C1
    seam newton/bfgs use one level down; ``fit_given_rho``/``initial_sp_rho`` are
    bam-polymorphic, but ``estimate_gam`` is only ever called on a plain ``gam``
    (bam has its own ``__init__``), so the callables always resolve to gam's.
    ``get_outer_fit`` reads the fit ``outer_newton`` cached as a side effect
    (mgcv reuses newton's last accepted gam.fit3, mgcv.r:1684 / gam.fit3.r:1718).
    """
    if general is not None:
        # ---- general.family branch (gam.fit5 pipeline, mgcv.r:1984+) --------
        gg = general
        n_work = gg.n_work
        family = gg.family
        avail_derivs = int(getattr(family, "available_derivs", 2) or 0)
        if isinstance(gg.X, _DiscreteX) and avail_derivs > 1:
            # discrete rail: gamlss.gH tops out at the deriv-1 trace
            # (gamlss.r:777), so the EFFECTIVE ll order is 1 whatever
            # the family declares — mgcv.r:1907 then coerces the outer
            # optimizer to bfgs (and the fixed-sp refit below to
            # deriv 0) exactly as for a declared available.derivs==1.
            avail_derivs = 1
        efs_forced = gg.optimizer[0] == "efs"
        # mgcv coerces available.derivs==1 → bfgs unless efs requested
        # (mgcv.r:1907): the ll supplies ≤ dH/trace order, so Newton's REML2
        # (needing trHid2H) is unavailable. optimizer=("outer","bfgs") forces
        # bfgs on any general family.
        bfgs_forced = len(gg.optimizer) > 1 and gg.optimizer[1] == "bfgs"
        use_efs = avail_derivs == 0 or efs_forced
        use_bfgs = (avail_derivs == 1 or bfgs_forced) and not efs_forced
        outer_info = None
        if sp is not None:
            sp_arr = np.asarray(sp, dtype=float).flatten()
            if sp_arr.shape != (n_work,):
                raise ValueError(
                    f"sp must have length {n_work} (working smoothing "
                    f"parameters), got {sp_arr.shape}"
                )
            if np.any(sp_arr <= 0) or not np.all(np.isfinite(sp_arr)):
                raise ValueError("sp entries must be positive and finite")
            theta_hat = np.log(sp_arr)
            outer_info = {"conv": "fixed sp", "iter": 0}
        elif n_work == 0:
            theta_hat = np.zeros(0)
            outer_info = {"conv": "no smoothing parameters", "iter": 0}
        elif use_efs:
            # available_derivs == 0 → extended Fellner-Schall (mgcv.r:1907-1908).
            if gg.md_L is not None:
                raise NotImplementedError(
                    "efs (available_derivs=0) with id-linked smoothing "
                    "parameters is not supported."
                )
            sl_setup = _sl_setup(gg.slots, gg.p)
            theta0 = (
                np.log(_check_in_out(in_out, n_work)[0])
                if in_out is not None
                else _initial_sp_general(
                    gg.X,
                    gg.y,
                    family,
                    gg.slots,
                    gg.lpi,
                    weights=gg.wt,
                    offsets=gg.offsets,
                    L=None,
                    start=gg.seed_start,
                    x_attr=gg.g5.get("x_attr"),
                )
            )
            fit_efs, theta_hat, it_efs = _efsud(
                gg.X,
                gg.y,
                theta0,
                gg.sl,
                sl_setup,
                family=family,
                lpi=gg.lpi,
                weights=gg.wt,
                offset=gg.offsets,
                Mp=gg.Mp,
                start=gg.g5["start"],
                control=gg.control,
                x_attr=gg.g5.get("x_attr"),
            )
            gg.g5["fit"] = fit_efs
            gg.g5["start"] = fit_efs["coefficients"]
            outer_info = {
                "conv": (
                    "iteration limit reached"
                    if it_efs == gg.control["efs_maxit"]
                    else "full convergence"
                ),
                "iter": it_efs,
            }
        elif use_bfgs:
            # available_derivs == 1 → BFGS over the REML5 score (mgcv.r:1722).
            # in.out replaces the initial.spg seed (lsp = log(in.out$sp),
            # mgcv.r:2005-2010 — general families included).
            theta0 = (
                np.log(_check_in_out(in_out, n_work)[0])
                if in_out is not None
                else _initial_sp_general(
                    gg.X,
                    gg.y,
                    family,
                    gg.slots,
                    gg.lpi,
                    weights=gg.wt,
                    offsets=gg.offsets,
                    L=gg.md_L,
                    start=gg.seed_start,
                    x_attr=gg.g5.get("x_attr"),
                )
            )
            theta_hat = gam_outer(
                theta0,
                optimizer="bfgs",
                criterion="REML5",
                control=gg.control,
                bfgs_fn=outer_bfgs,
            )
            outer_info = get_outer_info()
        else:
            theta0 = (
                np.log(_check_in_out(in_out, n_work)[0])
                if in_out is not None
                else _initial_sp_general(
                    gg.X,
                    gg.y,
                    family,
                    gg.slots,
                    gg.lpi,
                    weights=gg.wt,
                    offsets=gg.offsets,
                    L=gg.md_L,
                    start=gg.seed_start,
                    x_attr=gg.g5.get("x_attr"),
                )
            )
            theta_hat = gam_outer(
                theta0,
                optimizer="newton",
                criterion="REML5",
                control=gg.control,
                newton_fn=outer_newton,
            )
            outer_info = get_outer_info()

        rho_hat = rho_full(theta_hat)
        sp_out = np.zeros(0) if sp is not None else np.exp(theta_hat)
        # The fitted model is the outer optimizer's last accepted iterate
        # (cached in g5 — mgcv's b; estimate.gam never refits). With fixed or
        # no smoothing parameters gam.outer takes its "no.sps" route:
        # gam2objective calls gam.fit5 at deriv = 0 with gam.control's
        # epsilon, which no Newton loop has capped (gam.fit3.r:2176-2179).
        fit = gg.g5.get("fit")
        if fit is None:
            fit = _gam_fit5(
                gg.X,
                gg.y,
                rho_hat,
                gg.sl,
                family=family,
                lpi=gg.lpi,
                weights=gg.wt,
                offset=gg.offsets,
                Mp=gg.Mp,
                deriv=0,
                start=gg.g5["start"],
                gamma=gg.gamma,
                epsilon=gg.g5["epsilon"],
                maxit=gg.g5["maxit"],
                x_attr=gg.g5.get("x_attr"),
            )
        if fit["warn"]:
            import warnings as _warnings

            for w_msg in fit["warn"]:
                _warnings.warn(w_msg, stacklevel=2)
        # hea stores 2·V_R (single-formula convention: mgcv's printed REML is
        # REML_criterion/2).
        # mgcv never sets $converged on a general-family gam (live 1.9-4
        # receipt: NULL; the user-facing signal is outer.info$conv), so
        # the flag is hea's contract: the inner fit's flag, rescued by a
        # fully-converged outer trajectory — the last accepted refit may
        # legitimately end on gam.fit4.r:1206's step-fail endgame when
        # warm-started at a neighbouring trial's optimum (e.g. a user
        # start= at the converged coefficients).
        conv_flag = bool(fit["converged"])
        if (
            not conv_flag
            and outer_info is not None
            and outer_info.get("conv") == "full convergence"
        ):
            conv_flag = True
        return {
            "fit": fit,
            "rho_hat": rho_hat,
            "sp": sp_out,
            "outer_info": outer_info,
            "REML_criterion": 2.0 * fit["REML"],
            "converged": conv_flag,
        }

    n, n_sp, n_work = G.n, G.n_sp, G.n_work
    family = G.family
    # gam.outer's nbGetTheta stop (mgcv.r:1649-1650): a θ-vector negbin's
    # range search only ever lived in the deprecated performance
    # iteration, so every live path errors here.
    if (
        family.name.startswith("Negative Binomial")
        and np.asarray(family.get_theta()).size > 1
    ):
        raise ValueError(
            "Please provide a single value for theta or use nb to estimate it"
        )
    log_phi_hat = None
    tw_info = None
    used_magic = False
    used_nlm_optim = False
    if use_am is not None and use_am():
        # outer.looping FALSE (mgcv.r:1933): am.fit selects the smoothing
        # parameters by magic and is the fit (mgcv.r:2001-2003).
        am = am_fit(sp)
        return {
            "fit": magic_fit_state(am),
            "rho_hat": am["rho"],
            "sp": np.asarray(am["sp"], dtype=float),
            "log_phi_hat": None,
            "used_magic": True,
            "used_nlm_optim": False,
            "tw_info": None,
        }

    def _fit3_nothing_free(rho_hat):
        # no free smoothing parameter: lsp is empty (mgcv.r:1998). An
        # extended family's estimated parameters (mgcv.r:2040-2057) and an
        # estimated (RE)ML scale (mgcv.r:2025-2038) are still optimized by
        # newton, [theta, log scale]; with neither, gam.outer's "no.sps" fit
        # is one deriv-0 gam.fit3 call (gam2objective, gam.fit3.r:2166),
        # gam.fit4 for an extended family.
        nth = int(G.g3["nth"]) if G.g3.get("fit4") else 0
        est_scale = (not G.scale_known_fit) and method in ("REML", "ML")
        log_phi = None
        tw_info = None
        used_nlm_optim = False
        if nth or est_scale:
            t0 = [np.asarray(family.get_theta(), dtype=float)[:nth]]
            mu_null0 = np.full(n, G.null_mean)
            null_scale = r_sum(family.dev_resids(G.y_arr, mu_null0, G.wt)) / n
            if est_scale:
                t0.append(np.array([np.log(null_scale / 10)]))
            # gam.outer's optimizer over them (mgcv.r:1665-1717); efs falls
            # to newton, where mgcv's efsudr stops on the missing sp
            if optimizer[0] == "outer" and optimizer[1] in ("nlm", "optim"):
                used_nlm_optim = True
                theta_hat = outer_nlm_optim(
                    np.concatenate(t0),
                    optimizer2=optimizer[1],
                    criterion="REML3",
                    include_log_phi=est_scale,
                    include_family_theta=False,
                    fscale=null_scale,
                )
            elif optimizer[0] == "outer" and optimizer[1] == "bfgs":
                theta_hat = outer_bfgs3(
                    np.concatenate(t0),
                    include_log_phi=est_scale,
                    conv_tol=G.control["newton"]["conv_tol"],
                    max_Nstep=G.control["newton"]["maxNstep"],
                )
            else:
                theta_hat = gam_outer(
                    np.concatenate(t0),
                    optimizer="newton",
                    criterion="REML3",
                    control=G.control,
                    include_log_phi=est_scale,
                    newton_fn=outer_newton,
                )
            if est_scale:
                log_phi = float(theta_hat[-1])
            fit = get_outer_fit()
            if fit is None:
                raise RuntimeError("gam.fit3 failed")
            if nth and isinstance(family, _tw_family):
                tw_info = {
                    "theta_hat": float(family.get_theta()[0]),
                    "p_hat": float(family.p),
                    "log_phi_hat": log_phi,
                }
        else:
            fit = _fit3_no_sps(G.g3, rho_hat, family)
        return {
            "fit": fit,
            "rho_hat": rho_hat,
            "sp": np.zeros(0),
            "log_phi_hat": log_phi,
            "used_magic": False,
            "used_nlm_optim": used_nlm_optim,
            "tw_info": tw_info,
        }

    if n_sp == 0:
        sp_out = np.zeros(0)
        rho_hat = np.zeros(0)
        if G.use_fit3:
            return _fit3_nothing_free(rho_hat)
        fit = fit_given_rho(rho_hat)
    elif sp is not None:
        sp_arr = np.asarray(sp, dtype=float)
        if sp_arr.shape != (n_work,):
            raise ValueError(
                f"sp must have length {n_work} (one per estimated "
                f"smoothing parameter; id-linked penalties share one), "
                f"got {sp_arr.shape}"
            )
        if np.any(sp_arr < 0):
            raise ValueError("sp entries must be non-negative")
        rho_hat = np.asarray(G.fixed_lsp0, dtype=float)
        # every parameter fixed: none is estimated, so mgcv's ``sp`` is
        # empty and the values live in ``full.sp`` (gam.outer, mgcv.r:1714)
        sp_out = np.zeros(0)
        if G.use_fit3:
            return _fit3_nothing_free(rho_hat)
        fit = fit_given_rho(rho_hat)
        # Unknown-scale (RE)ML at fixed sp: set log φ̂ to the criterion
        # minimizer over log φ at this ρ (gam.fit3.r:121-123 appends log scale;
        # φ-row grad/Hess gam.fit3.r:629-631). β̂/PIRLS are φ-independent.
        if (not G.scale_known_fit) and G.pearson_scale_criterion:
            # P-REML/P-ML: φ̂ = Pearson-Laplace plug-in P/(n−Mp) (gam.fit3.r:641).
            log_phi_hat = float(np.log(max(phi_pearson(fit), 1e-300)))
        elif (not G.scale_known_fit) and method in ("REML", "ML"):
            Dp = float(fit.dev + fit.pen)
            denom = (
                max(float(n - G.Mp), 1.0) if method == "REML" else max(float(n), 1.0)
            )
            log_phi = float(np.log(max(Dp / denom, 1e-300)))
            if not isinstance(family, (Gaussian, Quasi)):
                log_phi = profile_log_phi_fixed_sp(fit, log_phi)
            log_phi_hat = log_phi
    else:
        include_log_phi = (not G.scale_known_fit) and method in ("REML", "ML")
        include_family_theta = family.n_theta > 0 and method in ("REML", "ML")
        if family.n_theta > 0 and method == "GCV.Cp":
            raise ValueError(
                f"family={family!r} (n_theta={family.n_theta}) requires "
                "method='REML' or 'ML'; got method='GCV.Cp'"
            )
        # Seed at mgcv's ``initial.spg`` balance (estimate.gam mgcv.r:1998:
        # ``lsp <- lsp2`` for REML/ML/GCV alike); id linkage / fixed entries
        # map the full-space seed to working space by least squares
        # (mgcv's ``coef(lm(lsp ~ L - 1 + offset(lsp0)))``, mgcv.r:4617-4618).
        # in.out replaces the seed with the user's WORKING-length sp
        # directly (lsp = log(in.out$sp), mgcv.r:2005-2010 — no lstsq
        # projection; the scale entry is validated even when unused).
        io = _check_in_out(in_out, n_work) if in_out is not None else None
        if io is not None:
            cur_rho = np.log(io[0])
        else:
            rho0_full = initial_sp_rho()
            if G.L is None:
                cur_rho = rho0_full if G.lsp0 is None else rho0_full - G.lsp0
            else:
                cur_rho = _lsp_on_L(rho0_full, G.L, G.lsp0)
        # mgcv's null.scale = Σ dev_resids(y, ȳ)/n from get.null.coef
        # (mgcv.r:1854-1870): the log φ seed (mgcv.r:2027-2029) AND the
        # fscale gam.outer hands nlm/optim (mgcv.r:2062, 1698, 1708).
        # mum = mean(y) unweighted (mgcv.r:1863) but the dev.resids
        # carry the prior weights (mgcv.r:1868).
        mu_null0 = np.full(n, G.null_mean)
        null_scale = r_sum(family.dev_resids(G.y_arr, mu_null0, G.wt)) / n
        if include_log_phi:
            # in.out$scale replaces the null.scale/10 seed (mgcv.r:2028-2032)
            cur_logphi = (
                float(np.log(io[1]))
                if io is not None
                else float(np.log(max(null_scale / 10.0, 1e-12)))
            )
        else:
            cur_logphi = 0.0  # GCV does not put log φ in θ

        if optimizer[0] == "efs":
            if G.L is not None or (
                G.lsp0 is not None and np.any(np.asarray(G.lsp0) != 0.0)
            ):
                raise NotImplementedError(
                    "optimizer='efs' with id-linked or partially-fixed "
                    "smoothing parameters is not supported — mgcv's "
                    "efsudr has no L/lsp0 arguments (gam.outer, "
                    "mgcv.r:1665)."
                )
            res_efs = outer_efsudr(cur_rho, cur_logphi if include_log_phi else None)
            fit = res_efs["fit"]
            theta_sp = np.asarray(res_efs["rho"], dtype=float)
            # log φ at which the final fit's REML was evaluated: the
            # extended fit's own scale (mgcv object$scale <- scale.est,
            # mgcv.r:1722) / the regular trial slot; None ⇔ scale known.
            log_phi_hat = res_efs["log_phi_reml"]
            sp_out = np.exp(theta_sp)
            rho_hat = rho_full(theta_sp)
            if include_family_theta and isinstance(family, _tw_family):
                tw_info = {
                    "theta_hat": float(family.get_theta()[0]),
                    "p_hat": float(family.p),
                    "log_phi_hat": log_phi_hat,
                }
            return {
                "fit": fit,
                "rho_hat": rho_hat,
                "sp": sp_out,
                "log_phi_hat": log_phi_hat,
                "used_magic": False,
                "used_nlm_optim": False,
                "tw_info": tw_info,
            }

        theta0_parts = [cur_rho]
        if include_log_phi:
            theta0_parts.append(np.array([cur_logphi]))
        if include_family_theta:
            theta0_parts.append(np.asarray(family.get_theta(), dtype=float))
        theta0 = np.concatenate(theta0_parts)
        nth4 = 0
        if G.use_fit3 and G.g3.get("fit4"):
            # mgcv's order: the family's estimated parameters first
            # (estimate.gam, mgcv.r:2040-2057)
            nth4 = int(G.g3["nth"])
            theta0_parts = [np.asarray(family.get_theta(), dtype=float)[:nth4], cur_rho]
            if include_log_phi:
                theta0_parts.append(np.array([cur_logphi]))
            theta0 = np.concatenate(theta0_parts)
            include_family_theta = False

        # Map the resolved method onto the outer-Newton criterion (mgcv's
        # scoreType, mgcv.r:1945-1959).
        if G.use_fit3:
            _criterion = "REML3"
        elif method in ("REML", "ML"):
            _criterion = "REML"
        elif method in ("P-REML", "P-ML"):
            _criterion = "PREML"
        elif method == "GACV.Cp" and not G.scale_known_fit:
            _criterion = "GACV"
        else:
            _criterion = "GCV"
        if optimizer[1] in ("nlm", "optim"):
            # gam.outer's "methods calling gam.fit3" branch
            # (mgcv.r:1692-1717): nlm on gam4objective / optim L-BFGS-B
            # on gam2objective+gam2derivative, then one final deriv-0
            # gam2objective fit.
            used_nlm_optim = True
            theta_hat = outer_nlm_optim(
                theta0,
                optimizer2=optimizer[1],
                criterion=_criterion,
                include_log_phi=include_log_phi,
                include_family_theta=include_family_theta,
                fscale=null_scale,
            )
        elif optimizer[1] == "bfgs":
            # gam.outer's bfgs (mgcv.r:1675-1680), on the gam.fit3 port
            theta_hat = outer_bfgs3(
                theta0,
                include_log_phi=include_log_phi,
                conv_tol=G.control["newton"]["conv_tol"],
                max_Nstep=G.control["newton"]["maxNstep"],
            )
        else:
            theta_hat = gam_outer(
                theta0,
                optimizer="newton",
                criterion=_criterion,
                control=G.control,
                include_log_phi=include_log_phi,
                include_family_theta=include_family_theta,
                newton_fn=outer_newton,
            )

        if G.use_fit3 and G.g3.get("fit4"):
            # mgcv's order [theta, log sp, log scale]; gam.fit4 left the
            # family at its last call's parameters
            theta_sp = theta_hat[nth4 : nth4 + n_work]
            log_phi_hat = float(theta_hat[-1]) if include_log_phi else None
            if isinstance(family, _tw_family):
                tw_info = {
                    "theta_hat": float(family.get_theta()[0]),
                    "p_hat": float(family.p),
                    "log_phi_hat": log_phi_hat,
                }
        else:
            theta_sp = theta_hat[:n_work]
            base = n_work
            if include_log_phi:
                log_phi_hat = float(theta_hat[base])
                base += 1
            else:
                log_phi_hat = None
            if include_family_theta:
                family.set_theta(theta_hat[base : base + family.n_theta])
                if isinstance(family, _tw_family):
                    tw_info = {
                        "theta_hat": float(theta_hat[base]),
                        "p_hat": float(family.p),
                        "log_phi_hat": log_phi_hat,
                    }
        sp_out = np.exp(theta_sp)
        rho_hat = rho_full(theta_sp)
        # Build the final fit WITHOUT re-solving PIRLS at ρ̂: mgcv's gam.outer
        # reuses newton's accepted-step fit (object <- b$object, mgcv.r:1684).
        # magic builds from its cached QR; else use newton's cached fit; fall
        # back to a solve only when no outer optimizer cached one.
        outer_fit = get_outer_fit()
        if outer_fit is not None:
            fit = outer_fit
        elif G.use_fit3:
            raise RuntimeError("gam.fit3 failed")
        else:
            fit = fit_given_rho(rho_hat)
        if G.pearson_scale_criterion and not G.use_fit3:
            log_phi_hat = float(np.log(max(phi_pearson(fit), 1e-300)))
    return {
        "fit": fit,
        "rho_hat": rho_hat,
        "sp": sp_out,
        "log_phi_hat": log_phi_hat,
        "used_magic": used_magic,
        "used_nlm_optim": used_nlm_optim,
        "tw_info": tw_info,
    }


def _cbind_response_intake(formula, data, family):
    """Two-column ``cbind(a, b) ~ ...`` response intake — shared by gam
    and bam. mgcv converts the matrix response inside each family's
    ``initialize`` (binomial: proportion + n-weights, gam.fit3.r:219;
    censored families: vector + ``attr(y,"censor")``, efam.r:1117 and
    twins; gfam: ``preinitialize`` index stash, gfam.r:384-392). hea
    rewrites up front instead, stashing both columns as frame columns so
    ``prepare_design``'s NA-omit keeps them row-aligned; the second
    column is re-read post-design by :func:`_cbind_family_stash`.

    The parsed left-hand side decides the route, so the ``[a, b]``
    bracket alias, which lowers to a ``cbind`` call, routes the same way:

    * cnorm/cpois/clog/bcg: censored ``cbind(y, yat)``, the observed
      value then the censoring bound → ``kind="censor"``.
    * gfam: ``cbind(y, index)``, the 1-based family index second
      (gfam.r:5-8) → ``kind="gfam"``; ``fi_expr`` is the index
      expression, which predict evaluates on newdata (mgcv reads the
      response from newdata, mgcv.r:2819).
    * (Quasi)Binomial: R's two-column counts → ``kind="binom"``, the
      proportion as the response and the trials as weights.
    * any other family: ValueError. mgcv stops too, gaussian's ``am.fit``
      with "y must be univariate unless binomial" (mgcv.r:2607), the
      others with "logical subscript too long".

    Returns ``(formula, data, kind, fi_expr)``; ``kind`` is None, and
    ``formula`` and ``data`` come back unchanged, when the response is not
    a ``cbind`` call.
    """
    _cbind = isinstance(formula, str)
    if _cbind:
        lhs = parse(formula).lhs
        _cbind = isinstance(lhs, Call) and lhs.fn == "cbind"
    if not _cbind:
        return formula, data, None, None
    if len(lhs.args) != 2 or lhs.kwargs:
        raise ValueError(
            "cbind() response must have exactly two columns: cbind(successes, failures)"
        )
    if isinstance(family, (_cnorm_family, _cpois_family, _clog_family, _bcg_family)):
        data = normalize_data(data)
        yobs, yat = (
            _eval_lhs_series(a, data, "_v").to_numpy().astype(float) for a in lhs.args
        )
        data = data.with_columns(
            pl.Series("_hea_cnorm_y", yobs),
            pl.Series("_hea_cnorm_yat", yat),
        )
        formula = "`_hea_cnorm_y` ~" + formula.split("~", 1)[1]
        return formula, data, "censor", None
    if isinstance(family, _gfam_family):
        data = normalize_data(data)
        yobs, yfi = (
            _eval_lhs_series(a, data, "_v").to_numpy().astype(float) for a in lhs.args
        )
        data = data.with_columns(
            pl.Series("_hea_gfam_y", yobs),
            pl.Series("_hea_gfam_fi", yfi),
        )
        formula = "`_hea_gfam_y` ~" + formula.split("~", 1)[1]
        return formula, data, "gfam", lhs.args[1]
    if not isinstance(family, (Binomial, QuasiBinomial)):
        raise ValueError(  # noqa: TRY004 - ValueError is the documented API contract
            "cbind(successes, failures) ~ ... requires "
            "family=Binomial() or QuasiBinomial(); got "
            f"{family.name!r}"
        )
    data = normalize_data(data)
    succ, fail = (
        _eval_lhs_series(a, data, "_v").to_numpy().astype(float) for a in lhs.args
    )
    if np.any(succ < 0) or np.any(fail < 0):
        raise ValueError("negative counts in cbind() response")
    if np.any(np.abs(succ - np.rint(succ)) > 0.001) or np.any(
        np.abs(fail - np.rint(fail)) > 0.001
    ):
        import warnings

        warnings.warn("non-integer counts in a binomial glm!", stacklevel=3)
    tot = succ + fail
    pos = tot > 0
    prop = np.where(pos, succ / np.where(pos, tot, 1.0), 0.0)
    prop = np.where(np.isnan(tot), np.nan, prop)
    data = data.with_columns(
        pl.Series("_hea_cbind_p", prop),
        pl.Series("_hea_cbind_n", tot),
    )
    formula = "`_hea_cbind_p` ~" + formula.split("~", 1)[1]
    return formula, data, "binom", None


def _cbind_family_stash(kind, d, family):
    """Post-``prepare_design`` half of the cbind intake: re-read the
    (NA-aligned) stash columns from the design frame and hand them to
    the family — the censoring bound rides ``family.set_censor`` (the
    ``attr(y,"censor")`` of efam.r), the gfam index rides
    ``family.set_fi`` (the ``attr(fl,"fi")`` stash of gfam.r:384-392).
    Returns the binomial trials vector for ``kind="binom"`` (caller
    folds it into the prior weights: weights ← weights·n, R binomial
    initialize), else None."""
    if kind == "censor":
        family.set_censor(d.data["_hea_cnorm_yat"].to_numpy().astype(float))
    elif kind == "gfam":
        family.set_fi(d.data["_hea_gfam_fi"].to_numpy().astype(float))
    elif kind == "binom":
        return d.data["_hea_cbind_n"].to_numpy().astype(float)
    return None


class SummaryGam:
    """R's ``summary.gam`` value (mgcv.r:3858-4068). ``p_table`` is the
    parametric coefficients' table (``Estimate``, ``Std. Error``, then
    ``z value`` and ``Pr(>|z|)``, or ``t value`` and ``Pr(>|t|)`` when the
    scale was estimated) with row names ``p_rows``; ``pTerms_table`` the
    whole-term tests (``df``, ``Chi.sq`` or ``F``, ``p-value``) with row
    names ``pTerms_rows``; ``s_table`` the smooths' (``edf``, ``Ref.df``,
    ``Chi.sq`` or ``F``, ``p-value``) with row names ``s_rows``. ``se`` is
    every coefficient's standard error, ``diag(covmat)^0.5`` with
    ``covmat`` the ``Vp`` (``Ve`` under ``freq``), given a ``dispersion``
    ``dispersion * covmat / sig2``; ``cov_unscaled`` and ``cov_scaled``
    are ``covmat`` before and after the dispersion. ``r_sq`` is None for a
    general family or one without an r-squared, ``method`` the criterion's
    name as print.summary.gam writes it (``-REML``, ``-ML``, ``GCV``, ...)
    and ``sp_criterion`` its value. The repr is ``print.summary.gam``."""

    def __init__(self, m, *, dispersion=None, freq=False, re_test=True, digits=4):
        self._digits = digits
        sig2 = float(m.sigma_squared)
        covmat = np.asarray(m.Ve if freq else m.Vp, dtype=float)
        keep = m._keep_cols
        if keep is not None:
            full = np.zeros((keep.size, keep.size))
            full[np.ix_(keep, keep)] = covmat
            covmat = full
        with np.errstate(divide="ignore", invalid="ignore"):
            self.cov_unscaled = covmat / sig2
        given = dispersion
        est_disp = not bool(m._scale_known_fit)
        if dispersion is not None:
            covmat = float(dispersion) * self.cov_unscaled
            est_disp = False
        else:
            dispersion = sig2
        self.cov_scaled = covmat
        self.dispersion = self.scale = float(dispersion)
        self.se = _rpow(np.diag(covmat), 0.5)
        y = np.asarray(m._y_arr, dtype=float)
        self.residual_df = float(y.size) - r_sum(m.edf)
        par_idx = getattr(m, "_param_idx", None)
        if par_idx is None:
            par_idx = np.arange(len(m.parametric_columns))
        par_idx = np.asarray(par_idx, dtype=int)
        self.p_coeff = np.asarray(m._beta_report, dtype=float)[par_idx]
        self.p_rows = list(m.parametric_columns)
        p_se = self.se[par_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            self.p_t = self.p_coeff / p_se
        if not est_disp:
            self.p_pv = 2 * _nmath.pnorm5_vec(np.abs(self.p_t), lower_tail=False)
            cols = ["Estimate", "Std. Error", "z value", "Pr(>|z|)"]
        else:
            self.p_pv = 2 * np.asarray(
                _dist.pt(np.abs(self.p_t), self.residual_df, lower_tail=False),
                dtype=float,
            )
            cols = ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]
        self.p_table = (
            pl.DataFrame(
                dict(zip(cols, (self.p_coeff, p_se, self.p_t, self.p_pv))),
                schema=dict.fromkeys(cols, pl.Float64),
            )
            if par_idx.size
            else None
        )
        prows = m._pterms_rows(freq=freq, dispersion=given, raw=True)
        self.pTerms_rows = [r[0] for r in prows]
        self.pTerms_df = np.array([r[1] for r in prows], dtype=float)
        self.pTerms_chi_sq = np.array([r[4] for r in prows], dtype=float)
        self.pTerms_pv = np.array([r[3] for r in prows], dtype=float)
        stat = "F" if est_disp else "Chi.sq"
        self.pTerms_table = (
            pl.DataFrame(
                {
                    "df": self.pTerms_df,
                    stat: np.array([r[2] for r in prows], dtype=float),
                    "p-value": self.pTerms_pv,
                }
            )
            if prows
            else None
        )
        self.m = len(m._blocks)
        srows = (
            m._smooth_significance_rows(dispersion=given, re_test=re_test, raw=True)
            if self.m
            else []
        )
        self.s_rows = [r[0] for r in srows]
        self.edf = np.array([r[1] for r in srows], dtype=float)
        self.chi_sq = np.array([r[5] for r in srows], dtype=float)
        self.s_pv = np.array([r[4] for r in srows], dtype=float)
        self.s_table = (
            pl.DataFrame(
                {
                    "edf": self.edf,
                    "Ref.df": np.array([r[2] for r in srows], dtype=float),
                    stat: np.array([r[3] for r in srows], dtype=float),
                    "p-value": self.s_pv,
                }
            )
            if self.m
            else None
        )
        self.n = int(m.n)
        fam = m.family
        if getattr(fam, "is_general", False) or getattr(fam, "no_r_sq", False):
            self.r_sq = None
        else:
            w = np.asarray(m.prior_weights, dtype=float)
            mean_y = r_sum(w * y) / r_sum(w)
            w = np.sqrt(w)
            mu = np.asarray(m.fitted_values, dtype=float).reshape(-1)
            self.r_sq = 1 - r_var(w * (y - mu)) * (self.n - 1) / (
                r_var(w * (y - mean_y)) * self.residual_df
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            self.dev_expl = (m.null_deviance - m.deviance) / m.null_deviance
        method, self.sp_criterion = m._print_score()
        self.method = f"-{method}" if method in ("REML", "ML") else method
        self.rank = m.rank
        self.np = len(m._beta_report)
        self.family = m._family_display_name()
        if getattr(fam, "is_general", False):
            self.link = " ".join(lk.name for lk in fam.links)
        else:
            self.link = fam.link.name
        forms = m.formula if isinstance(m.formula, (list, tuple)) else [m.formula]
        self.formula_lines = [ln for f in forms for ln in deparse_lines(parse(f))]

    def _print_text(self, digits=None, signif_stars: bool = True) -> str:
        """``print.summary.gam`` (mgcv.r:4070-4098)."""
        from .._rformat import r_formatC, r_print_coefmat

        digits = self._digits if digits is None else digits
        out = f"\nFamily: {self.family} \nLink function: {self.link} \n\n"
        out += "Formula:\n" + "".join(f"{ln}\n" for ln in self.formula_lines)
        if self.p_table is not None:
            out += "\nParametric coefficients:\n" + r_print_coefmat(
                self.p_table.to_numpy(),
                self.p_rows,
                self.p_table.columns,
                digits=digits,
                signif_stars=signif_stars,
                na_print="NA",
            )
        out += "\n"
        if self.m > 0:
            # with no row left (re_test=False), R's s.table has no row
            # names, which widens the header by printMatrix's index column
            out += "Approximate significance of smooth terms:\n" + r_print_coefmat(
                self.s_table.to_numpy().reshape(len(self.s_rows), 4),
                self.s_rows or None,
                self.s_table.columns,
                digits=digits,
                signif_stars=signif_stars,
                has_pvalue=True,
                na_print="NA",
                cs_ind=[0],
            )
        out += "\n"
        if self.rank is not None and self.rank < self.np:
            out += f"Rank: {self.rank}/{self.np}\n"
        if self.r_sq is not None:
            out += f"R-sq.(adj) =  {r_formatC([self.r_sq], digits=3, width=5)[0]}   "
        out += (
            "Deviance explained = "
            + r_formatC([self.dev_expl * 100], digits=3, width=4)[0]
            + "%\n"
        )
        if self.sp_criterion is not None and not np.isnan(self.sp_criterion):
            out += f"{self.method} = {r_formatC([self.sp_criterion], digits=5)[0]}"
        out += (
            "  Scale est. = "
            + r_formatC([self.scale], digits=5, width=8, flag="-")[0]
            + f"  n = {self.n}\n"
        )
        return out

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def _r_stream(seed):
    """The R random stream a ``seed`` names: an ``RMersenneTwister`` as
    given (draws continue it), else ``set.seed(seed)``'s, from a fresh seed
    when ``seed`` is None."""
    if isinstance(seed, RMersenneTwister):
        return seed
    if seed is None:
        seed = int(np.random.default_rng().integers(2**31 - 1))
    return RMersenneTwister(int(seed))


class gam:
    """Generalized additive model — mgcv's ``gam()``.

    Parameters
    ----------
    formula : str
        mgcv-style formula, e.g. ``"y ~ x1 + s(x2) + s(x3, bs='cr') +
        te(u, v) + offset(log(e))"``.
    data : polars.DataFrame
        Data table. The model frame is cut from it: ``subset`` keeps rows,
        then ``na_action`` handles rows with an NA in a referenced column,
        weight or offset. ``var_summary`` reads the data as given.
    method : str, default "GCV.Cp"
        Smoothing-parameter selection criterion — one of ``"REML"``,
        ``"ML"``, ``"GCV.Cp"``, ``"GACV.Cp"``, ``"P-REML"``, ``"P-ML"``
        (mgcv's default is ``"GCV.Cp"`` too; prefer ``"REML"`` for most
        work). ``"ML"`` is Laplace marginal likelihood — like REML but
        does not profile out the unpenalized fixed effects; useful for
        ``anova(m1, m2)``-style likelihood-ratio comparisons across
        different fixed-effect structures, where REML scores aren't
        comparable. ``"GACV.Cp"`` is the generalized-ACV sibling of GCV
        (a Pearson-weighted denominator). ``"P-REML"``/``"P-ML"`` are
        the Pearson-Laplace variants — φ estimated from the Pearson
        statistic rather than the deviance — and coincide with
        ``"REML"``/``"ML"`` when the scale is known. mgcv's ``"NCV"``/
        ``"QNCV"`` (neighbourhood cross-validation) are not yet ported
        and raise ``NotImplementedError``.
    optimizer : str or (str, str), default ("outer", "newton")
        mgcv's ``gam(optimizer=)``. ``"efs"`` selects the extended
        Fellner-Schall loop — ``efsudr`` (gam.fit4.r:822) on the
        single-formula path, ``efsud`` for general (formula-list)
        families — coercing ``method`` to REML like mgcv (mgcv.r:1914);
        it is also the automatic choice when
        ``family.available_derivs == 0``. Like mgcv's, efs ignores
        ``gamma`` and computes no smoothing-parameter-uncertainty
        pieces (``Vc``/``edf2``/vcomp CIs). The second element picks
        the outer method: ``"newton"`` (mgcv's default analytic
        Newton), or the derivative-driven quasi-Newton alternatives
        ``"nlm"`` (Dennis-Schnabel UNCMIN on the score + exact
        gradient, mgcv.r:1697) and ``"optim"`` (L-BFGS-B,
        mgcv.r:1706) — both run R's own optimizer algorithms
        (:mod:`hea.R.uncmin` / :mod:`hea.R.lbfgsb`) and, like mgcv,
        finish on a derivative-free fit, so they also report no
        ``Vc``/``edf2``/vcomp CIs. ``"bfgs"`` is mgcv's BFGS
        (gam.fit3.r:1722), whose Hessian, the inverse of its BFGS
        approximation, gives ``Vc``.
    sp : None or array-like, optional
        Supplied smoothing parameters. Non-negative entries are fixed
        at that value; **negative entries are estimated** (mgcv's
        convention), so ``sp=[2, -1]`` fixes the first and optimizes
        the second. Length is the number of *working* smoothing
        parameters — one per penalty slot, except that smooths sharing
        an ``id=`` contribute a single shared parameter (mgcv's
        ``m$sp``). Per-smooth values can be given in the formula
        instead — ``s(x, sp=2)``, ``te(x, z, sp=c(1, -1))`` — and
        override the gam-level vector for that term (mgcv.r:1417-1440).
    family : hea.family.Family, optional
        Response family (Gaussian, Gamma, Poisson, Binomial,
        InverseGaussian, Tweedie, tw, …). Default Gaussian-identity.
    offset : array-like, optional
        Added to the linear predictor (combined with any formula
        ``offset(...)`` terms).
    weights : array-like, optional
        mgcv's prior weights ``w_i``: per-observation multipliers on the
        log-likelihood contribution (frequency/precision weights). For
        ``Binomial()`` this is the trials vector ``m_i`` with ``y`` the
        success *proportion* (R's proportion + ``weights=`` idiom), or
        use the ``cbind(succ, fail) ~ ...`` response form directly —
        like R, it multiplies any ``weights=`` by the per-row trials.
        Zero-weight rows are excluded from fitting (mgcv's ``good`` mask)
        but still get fitted values. Default: ones.
    subset : str, polars expression, bool mask or row indices, optional
        mgcv's ``subset=``: an R expression in the data's columns, a
        boolean mask, or 0-based row indices.
    na_action : {"omit", "exclude", "fail", "pass"}, default "omit"
        mgcv's ``na.action`` (``"na.omit"`` and the like also accepted):
        ``exclude`` drops the rows as ``omit`` does, and residuals, fitted
        values and predictions without new data come back at the frame's
        length with NA at them; ``fail`` stops on one; ``pass`` keeps them.
    gamma : float, default 1.0
        mgcv's smoothing-strength multiplier (Wood §4.6 suggests 1.4 for
        extra over-fitting protection).
    select : bool, default False
        Mirror of mgcv's ``select=TRUE``. When ``True``, an extra penalty
        is added to each smooth term over its null-space directions, so
        the smoothing-parameter selection can shrink any term entirely
        to zero — i.e., perform model selection alongside smoothness
        estimation. Each smooth gains one additional smoothing parameter.
    knots : dict, optional
        Per-covariate knot overrides (mgcv's ``knots=list(...)``).
    xt : dict, optional
        The values of mgcv's ``xt=`` that a formula string cannot carry,
        keyed by the smooth's variable (by its label for a smooth of
        several): ``{"region": {"nb": ...}}`` (or ``"penalty"``,
        ``"polys"``) for ``bs="mrf"``; ``{"g": {"S": [P, ...], "rank":
        [r, ...]}}`` for ``bs="re"``, penalties and their ranks in place
        of the identity. The entry also reaches a tensor product's margin
        of that variable.
    control : dict, optional
        mgcv's ``gam.control()`` — build with :func:`gam_control` or
        pass a plain dict with the same keys (``epsilon``, ``maxit``,
        ``newton={'conv_tol': ..., 'maxNstep': ..., 'maxSstep': ...,
        'maxHalf': ...}``, ``scale_est`` ("fletcher"/"pearson"/
        "deviance"), ``edge_correct``, ``efs_lspmax``, ``efs_tol``, …).
        ``edge_correct`` improves ``Vc`` near smoothing parameters at
        "working infinity" (REML/ML only; a number sets the target
        criterion increase per flat parameter, ``True`` means 0.02).
    scale : float, default 0.0
        mgcv's ``gam(scale=)``: 0 resolves by family (binomial/poisson
        known at 1, everything else estimated); ``> 0`` treats φ as
        KNOWN at that value (REML/ML drop the log φ slot, GCV.Cp
        switches to UBRE at that φ, summary uses z/Chi-sq statistics);
        ``< 0`` forces φ estimation (GCV even for poisson/binomial
        under GCV.Cp, with t/F statistics). Under (RE)ML, binomial/
        poisson are always scale=1 — a user value is silently
        overridden, as in mgcv (mgcv.r:1947).
    start, etastart, mustart : array-like, optional
        glm-style starting values for the inner PIRLS (length-p
        coefficients / length-n linear predictor / length-n means),
        precedence etastart > start > mustart (gam.fit3.r:259-272).
        Invalid values shrink toward the null model (20 tries, then
        R's "Can't find valid starting values" error). hea seeds every
        inner PIRLS restart with them; mgcv seeds the first inner fit
        and then carries coefficients forward between criterion
        evaluations — the converged fit is identical. For formula-list
        (general-family) fits only ``start`` applies.

    Attributes (always set)
    -----------------------
    n, p : int
        Sample size, total # of model coefficients (parametric + smooth).
    p_param : int
        Number of parametric coefficients.
    bhat, se_bhat : polars.DataFrame
        Coefficient estimates / Bayesian SEs (one row each, keyed by
        R-canonical coefficient names ``(Intercept)``, ``MachineB``,
        ``s(x).1``, ``s(x).2``, …).
    t_values, p_values : polars.DataFrame
        Per-coefficient Wald t-stat and p-value — only meaningful for
        *parametric* rows; smooth-basis rows are reported but users
        should interpret via the smooth-level table (``smooth_table``).
    linear_predictors : np.ndarray
        Length-n linear predictor ``η = Xβ̂``.
    fitted_values : np.ndarray
        Length-n fitted mean ``μ̂ = g⁻¹(η)``. For Gaussian-identity, μ = η.
    fitted : np.ndarray
        Alias for ``fitted_values`` (was ``η``; equivalent for Gaussian).
    residuals : np.ndarray
        Length-n response residuals ``y − μ̂``. Use ``residuals_of(type=…)``
        to request deviance/Pearson/working/response variants.
    sigma, sigma_squared : float
        Residual SD and variance (``scale`` in mgcv).
    sp : np.ndarray
        Optimized *working* smoothing parameters (mgcv's ``m$sp``): one per
        estimated parameter - fixed entries are folded out (empty when every
        one is fixed), id-linked penalties share one.
    full_sp : np.ndarray
        Per-penalty expansion ``exp(L·log(sp) + lsp0)`` (mgcv's
        ``m$full.sp``); equals ``sp`` when nothing is linked or fixed.
    edf : np.ndarray
        Per-coefficient effective degrees of freedom, diagonal of the
        influence matrix in coefficient space
        ``F = (XᵀX + Sλ)⁻¹ XᵀX``. Parametric entries are 1.
    edf_by_smooth : dict[str, float]
        Summed edf per smooth label (``"s(x)"``, ``"te(u,v)"``, …).
    edf_total : float
        ``sum(edf)`` — total model degrees of freedom (β + 1 for σ
        is *not* added; use ``npar`` for the MLE parameter count).
    Vp : np.ndarray
        Bayesian posterior covariance ``σ² (XᵀX + Sλ)⁻¹``. Matches
        mgcv's ``$Vp``.
    Ve : np.ndarray
        Frequentist covariance ``σ² (XᵀX + Sλ)⁻¹ XᵀX (XᵀX + Sλ)⁻¹``.
        Matches mgcv's ``$Ve``.
    r_squared, r_squared_adjusted : float
        As mgcv: 1 − rss/tss and the df-adjusted variant.
    deviance : float
        ``rss`` for Gaussian.
    loglike : float
        Unpenalized Gaussian log-likelihood at the fitted β̂.
    AIC, BIC : float
        ``-2·loglike + 2·npar`` (and ``log(n)·npar`` for BIC), where
        ``npar = edf_total + 1`` for the residual variance — matches R's
        ``AIC(gam_fit)``.
    npar : float
        ``edf_total + 1``. Not an integer because edf isn't.
    formula : str
    data : polars.DataFrame

    Attributes (method="REML" only)
    -------------------------------
    REML_criterion : float
        Optimized Laplace-approximate REML criterion, ``-2·V_R(ρ̂)``.

    Attributes (method="ML" only)
    -----------------------------
    ML_criterion : float
        Optimized Laplace-approximate ML criterion, ``-2·V_ML(ρ̂)``.
        Differs from ``REML_criterion`` by a ``Mp·log(2π·φ)`` constant
        — comparable across different fixed-effect structures.

    Attributes (method="GCV.Cp" only)
    ---------------------------------
    GCV_score : float
        Optimized GCV score, ``n · rss / (n − edf_total)²``.
    """

    rank: int | None = None
    _L: np.ndarray | None = None
    # Fixed-sp offset (mgcv's ``lsp0``): ρ_full = L·θ + lsp0. ``None`` ⇔
    # zeros — set only when sp= / s(..., sp=) fixes a strict subset of
    # the smoothing parameters (mgcv.r:1513-1538's fold).
    _lsp0: np.ndarray | None = None
    # mgcv's ``lsp0`` when sp= / s(..., sp=) fixes every smoothing
    # parameter: the per-penalty log sp the fit runs at (mgcv.r:1513-1538).
    _fixed_lsp0: np.ndarray | None = None
    # ``am.fit``'s result on the Gaussian additive GCV/UBRE path.
    _am: dict | None = None
    # magic's ``gcv.info`` (mgcv's ``mgcv.conv``) when magic chose the sp.
    _mgcv_conv: dict | None = None
    _control: dict | None = None
    # Resolved gam(scale=) state (mgcv estimate.gam, mgcv.r:1936-1971):
    # > 0 ⇒ the scale is KNOWN/fixed at that value, < 0 ⇒ estimated.
    # ``None`` (class default, bam fallback) ⇒ resolve from the family
    # (binomial/poisson known at 1, everything else estimated) — the
    # pre-scale= behavior, byte-identical.
    _scale_resolved: float | None = None
    # gam(scale=) as given (estimate.gam passes it on to gam.fit3 for an
    # unknown scale)
    _scale_arg: float = 0.0
    _pirls_start: np.ndarray | None = None
    _pirls_etastart: np.ndarray | None = None
    _pirls_mustart: np.ndarray | None = None
    # PIRLS warm start: the previous score-eval's converged linear predictor,
    # carried across outer-Newton steps so each penalized IRLS starts near its
    # solution (mgcv gam.fit3.r:1366-1368 sets etastart<-b$linear.predictors).
    # ρ-trajectory points are close, so this cuts ~12 PIRLS iters/eval to ~2-3;
    # result-preserving (the PIRLS solution at each ρ is unique).
    _pirls_warm_eta: np.ndarray | None = None
    # The outer optimizer's last accepted-step fit at the converged ρ̂ —
    # mgcv's gam.outer reuses newton's `object=b` as the final fit rather than
    # re-solving (mgcv.r:1684, gam.fit3.r:1718). Cached by `_outer_newton` so
    # the constructor never refits at the optimum. None ⇔ optimizer never ran
    # (magic path).
    _outer_fit: _FitState | None = None
    # The n×q QR factor R of √w₀·X from the design-time structural rank drop,
    # reused by the magic path's getRpqr so √w·X is factored ONCE (magic.c:393).
    _struct_R: np.ndarray | None = None

    @property
    def _scale_known_fit(self) -> bool:
        """Fit-level "is φ known?" — replaces ``family.scale_known`` in
        every dispatch ``gam(scale=)`` can override."""
        if self._scale_resolved is None:
            return bool(self.family.scale_known)
        return self._scale_resolved > 0

    @property
    def _scale_fixed_value(self) -> float:
        """The known φ (only meaningful when ``_scale_known_fit``);
        1.0 on the family-default paths."""
        if self._scale_resolved is None or self._scale_resolved <= 0:
            return 1.0
        return float(self._scale_resolved)

    @property
    def _is_laplace(self) -> bool:
        """Outer Laplace-criterion path (REML/ML/P-REML/P-ML), as opposed to
        the GCV/UBRE/GACV performance-style path."""
        return self.method in ("REML", "ML", "P-REML", "P-ML")

    @property
    def _reml_ind(self) -> float:
        """mgcv's ``remlInd`` (gam.fit3.r:545): 1 for REML/P-REML (profile out
        the Mp fixed-effect prior), 0 for ML/P-ML."""
        return 1.0 if self.method in ("REML", "P-REML") else 0.0

    @property
    def _use_ml_proj(self) -> bool:
        """ML-style range-only log|H| projection (ML and P-ML)."""
        return self.method in ("ML", "P-ML")

    @property
    def _pearson_scale_criterion(self) -> bool:
        """Pearson-Laplace scale criteria (P-REML/P-ML): φ = Pearson/(n−Mp)
        is the analytic plug-in (ρ-only outer problem, γ≡1), not the
        profiled/outer-variable scale of plain REML/ML. (Distinct from the
        instance attribute ``_pearson_scale``, which is the Pearson scale
        *value* reported by every fit.)"""
        return self.method in ("P-REML", "P-ML")

    _edge_correct: bool | float = False
    # gam.fit3's fixed arguments while newton runs on the gam.fit3 port
    # (`_fit3_args`); None otherwise
    _g3: dict | None = None
    _edge_theta1: np.ndarray | None = None
    # mgcv's attr(hess,"hess1")/attr(hess,"lsp1") (gam.fit3.r:1708-1711):
    # the deriv-2 Hessian and working log-sp at the walked-back θ1 —
    # sp_vcov's edge branch reads them.
    _hess1_ec: np.ndarray | None = None
    _lsp1_ec: np.ndarray | None = None
    _n_theta_aug: int = 0
    _UrS: list[np.ndarray] | None = None
    _reparam_cache: ClassVar[dict] = {}
    # min.sp/H= fixed additive penalty (mgcv.r:1465-1508). None ⇔ absent;
    # class default lets shared machinery (bam's rails, _setup_reparam)
    # read it without every __init__ setting it.
    _H_fixed: np.ndarray | None = None
    _min_sp: np.ndarray | None = None
    _H_fixed_fit_cache = False
    _pp: dict | None = None
    # gam(fit=FALSE)/gam(G=) — the setup/fit split (mgcv.r:2384-2387). A
    # prefit stops __init__ after setup with _is_prefit True; the folded
    # working sp is stashed for a later gam(G=<prefit>) fit.
    _is_prefit: bool = False
    _prefit_sp: np.ndarray | None = None
    _keep_cols: np.ndarray | None = None
    _block_keep: list[np.ndarray] | None = None
    _reparam_Y: np.ndarray | None = None

    @property
    def _work_dim(self) -> int:
        """Number of *working* (estimated) smoothing parameters —
        ``ncol(L)``; equals ``len(self._slots)`` when no id linkage."""
        return len(self._slots) if self._L is None else self._L.shape[1]

    _binom_n: np.ndarray | None = None

    @property
    def _family_mgcv_extended(self) -> bool:
        """mgcv's ``extended.family`` set — families whose θ enters the
        outer optimization (``tw`` in any θ mode, Scat). Distinct from
        hea's ``Family.is_extended``, which gates bam's bgam.fitd Newton
        branch (Scat only today). Gates mgcv's extended-family special
        cases: sig2 = exp(φ̂) reporting, Dd-based initial.spg weights,
        and the null-deviance offset-correction exclusion."""
        return isinstance(self.family, _tw_family) or self.family.is_extended

    def __init__(
        self,
        formula: str,
        data,
        *,
        method: str = "GCV.Cp",
        optimizer: str | tuple | list = ("outer", "newton"),
        sp: np.ndarray | None = None,
        family: Family | None = None,
        offset: np.ndarray | list | None = None,
        weights: np.ndarray | list | None = None,
        subset=None,
        na_action: str = "omit",
        gamma: float = 1.0,
        select: bool = False,
        knots: dict | None = None,
        xt: dict | None = None,
        control: dict | None = None,
        scale: float = 0.0,
        start: np.ndarray | list | None = None,
        etastart: np.ndarray | list | None = None,
        mustart: np.ndarray | list | None = None,
        in_out: dict | None = None,
        drop_intercept: bool | None = None,
        min_sp: np.ndarray | list | None = None,
        H: np.ndarray | None = None,
        paraPen: dict | None = None,
        fit: bool = True,
        G: gam | None = None,
    ):
        self._call = {k: v for k, v in locals().items() if k not in ("self", "formula")}
        self._call_args = call_arg_names(data=data, weights=weights, offset=offset)
        formula = interpret_gam_literals(formula)
        # ``data`` may be a polars DataFrame OR a mapping of name → 1-D /
        # 2-D ndarray. 2-D entries become matrix columns
        # (``Array(Float64, m)``) for mgcv's summation-convention smooths
        # (Wood §7.4.1). ``prepare_design`` calls ``normalize_data``
        # internally; we keep the parameter untyped for flexibility.
        #
        # ``in_out``: mgcv's warm start — ``{"sp": <working-length sp>,
        # "scale": <scale>}`` replaces the initial.spg seed (lsp =
        # log(in.out$sp), estimate.gam mgcv.r:2005-2010) and the log
        # scale seed (mgcv.r:2028-2032). Both entries are required and
        # sp must have the working length, like mgcv's checks.
        #
        # gam(G=<prefit>) — reuse a fit=FALSE setup, skipping the whole
        # basis/penalty construction and going straight to estimate.gam
        # (mgcv.r:2267 skips setup when G is supplied; mgcv.r:2384-2387
        # returns the "gam.prefit" G). hea's prefit is a gam instance whose
        # __init__ stopped right after setup; adopt its state and run only
        # the fit. Single-LP dense only, and the prefit's own method/scale
        # config is reused (rebuild the prefit to change method — hea bakes
        # the method-dependent seeds into setup, unlike mgcv's method-free
        # gam.setup).
        if G is not None:
            if not getattr(G, "_is_prefit", False):
                raise ValueError("G= must be a prefit from gam(..., fit=False)")
            self.__dict__.update(G.__dict__)
            # the fit sets theta and the family's per-fit data on its own copy,
            # so two fits from one prefit do not share them
            self.family = copy.deepcopy(G.family)
            self._is_prefit = False
            if not fit:
                self._is_prefit = True
                return
            self._estimate_and_assemble(self._prefit_sp, self.method)
            return
        # mgcv.r:2323-2325: a string is evaluated as R code, a function
        # (gam(family=quasipoisson) passes the constructor) is called, and
        # anything without a $family stops.
        if isinstance(family, str):
            family = _r_eval_family(family)
        if callable(family) and not isinstance(family, Family):
            family = family()
        if family is not None and not isinstance(family, Family):
            raise ValueError("family not recognized")
        # the fitted model owns its family, as R's copy of the argument does:
        # the fit sets theta, the censoring bound and cox.ph's hazard on it,
        # and a family object passed to several fits must not carry them over
        if family is not None:
            family = copy.deepcopy(family)
        # mgcv gam(optimizer=) intake: a 1- or 2-vector; first element
        # "outer"|"efs" (estimate.gam, mgcv.r:1913), second the outer
        # method defaulting to "newton" (gam.outer, mgcv.r:1643-1644).
        # hea validates both elements up front — mgcv's second-element
        # check sits in gam.outer and is skipped only by paths hea does
        # not have (the magic additive-GCV route).
        opt = (
            (optimizer,)
            if isinstance(optimizer, str)
            else tuple(str(o) for o in optimizer)
        )
        if not 1 <= len(opt) <= 2:
            raise ValueError("optimizer must have one or two elements")
        if opt[0] not in ("outer", "efs"):
            raise ValueError("unknown optimizer")
        opt = (opt[0], opt[1] if len(opt) == 2 else "newton")
        self._in_out = in_out
        if opt[1] not in ("newton", "bfgs", "nlm", "optim"):
            raise ValueError("unknown outer optimization method.")
        self.optimizer = opt
        data, _mf, data_given = self._model_frame(
            formula, data, subset, na_action, weights=weights, offset=offset
        )
        weights, offset = _mf["weights"], _mf["offset"]
        if isinstance(formula, (list, tuple)):
            # Multiple linear predictors → general-family fitting via
            # gam.fit5 (estimate.gam's general branch, mgcv.r:1894-1903).
            if not fit:
                raise NotImplementedError(
                    "fit=False is supported for single-formula dense gam "
                    "only (multi-LP / general-family setup is not split)."
                )
            if family is None or not getattr(family, "is_general", False):
                raise NotImplementedError(
                    "gam with a formula list (multiple linear "
                    "predictors) requires a general family — e.g. "
                    "family=gaulss()."
                )
            if etastart is not None or mustart is not None:
                raise NotImplementedError(
                    "etastart/mustart apply to the PIRLS fitters only; "
                    "general-family (formula list) fits take start=."
                )
            self._init_general(
                [str(f) for f in formula],
                data,
                method=method,
                sp=sp,
                family=family,
                offset=offset,
                weights=weights,
                gamma=gamma,
                select=select,
                knots=knots,
                xt=xt,
                control=control,
                start=start,
                optimizer=opt,
                in_out=in_out,
                summary_data=data_given,
            )
            return
        if getattr(family, "is_general", False):
            if family.n_lp == 1:
                # single-formula general entry (cox.ph is nlp=1 with no
                # formula list, coxph.r:349-357): route the bare formula
                # through the general path as a 1-element list.
                if etastart is not None or mustart is not None:
                    raise NotImplementedError(
                        "etastart/mustart apply to the PIRLS fitters "
                        "only; general-family fits take start=."
                    )
                self._init_general(
                    [str(formula)],
                    data,
                    method=method,
                    sp=sp,
                    family=family,
                    offset=offset,
                    weights=weights,
                    gamma=gamma,
                    select=select,
                    knots=knots,
                    xt=xt,
                    control=control,
                    start=start,
                    optimizer=opt,
                    in_out=in_out,
                    summary_data=data_given,
                )
                return
            raise ValueError(
                f"family {family!r} has {family.n_lp} linear predictors"
                " — pass a list of formulas, one per linear predictor."
            )
        if opt[0] == "efs":
            # Single-formula efs → efsudr (gam.fit4.r:822); mgcv coerces
            # the method to REML first (mgcv.r:1914).
            method = "REML"
        if method in ("NCV", "QNCV"):
            raise NotImplementedError(
                "method='NCV'/'QNCV' (neighbourhood cross validation, "
                "mgcv gam.fit3.r:667 + ncv.c) is not yet ported. Use 'REML', "
                "'P-REML', 'ML', 'P-ML', 'GCV.Cp' or 'GACV.Cp'."
            )
        if method not in ("REML", "ML", "GCV.Cp", "GACV.Cp", "P-REML", "P-ML"):
            raise ValueError(
                "method must be one of 'REML', 'ML', 'GCV.Cp', 'GACV.Cp', "
                f"'P-REML', 'P-ML', got {method!r}"
            )
        if not (np.isfinite(gamma) and gamma > 0):
            raise ValueError(f"gamma must be a positive finite number, got {gamma!r}")
        if knots is not None and not isinstance(knots, dict):
            raise TypeError(
                "knots must be a dict mapping covariate name -> knot sequence "
                "(mgcv's knots=list(...)), or None"
            )
        # mgcv's gam.control umbrella — validated/defaulted through
        # ``gam_control`` whether the caller passed its output or a raw
        # dict. ``edge_correct`` lives here like mgcv's edge.correct
        # (gam.fit3.r:1670-1716; REML/ML only).
        self._control = gam_control(**(control or {}))
        self._edge_correct = self._control["edge_correct"]
        self._edge_theta1: np.ndarray | None = None

        self.formula = formula
        self.method = method
        self.knots = knots
        self.xt = xt
        self._select = bool(select)
        # mgcv's smoothing-strength multiplier. ``gamma > 1`` produces
        # smoother fits by inflating the apparent edf cost in the GCV/UBRE
        # criterion, or by dividing the data-fit term in REML. Wood §4.6
        # recommends ``gamma=1.4`` as a reasonable default for over-fitting
        # protection. Stored on self and threaded into the criterion
        # functions (_reml, _gcv, ...) and their gradients/hessians.
        self._gamma = float(gamma)
        # mgcv accepts the family constructor as well as the constructed
        # object — ``if (is.function(family)) family <- family()``
        # (mgcv.r:2324) — so ``family=gaulss`` works like
        # ``family=gaulss()``. Family *instances* are never re-called.
        if not isinstance(family, Family) and callable(family):
            family = family()
        self.family = Gaussian() if family is None else family
        # mgcv coerces extended families onto (RE)ML for any criterion other
        # than REML/ML/NCV — gam.fit4 has no GCV/UBRE/GACV/Pearson-Laplace
        # path (mgcv.r:1892; silent there, so silent here). So GCV.Cp,
        # GACV.Cp, P-REML and P-ML all collapse to REML for tw/scat/nb/...
        if self._family_mgcv_extended and method not in ("REML", "ML"):
            method = "REML"
            self.method = method

        # gam(scale=) resolution (estimate.gam, mgcv.r:1936-1971):
        #   scale = 0  → family default (binomial/poisson known at 1,
        #                everything else estimated) — the historical path;
        #   scale > 0  → φ KNOWN at that value: REML/ML drop the log φ
        #                slot, GCV.Cp switches to UBRE at φ=scale;
        #   scale < 0  → force φ estimation (GCV even for poisson/
        #                binomial under GCV.Cp).
        # Under (RE)ML, binomial/poisson are ALWAYS scale=1 — a user
        # scale= is silently overridden (mgcv.r:1947, same silence).
        if not (np.isscalar(scale) and np.isfinite(scale)):
            raise ValueError(f"scale must be a finite number, got {scale!r}")
        scale = float(scale)
        self._scale_arg = scale
        if self._family_mgcv_extended:
            # mgcv.r:1948-1949: extended families resolve scale from the
            # family when scale≤0 (φ=1 for the tw/nb/scat deviance); a user
            # scale>0 fixes φ at that value.
            if scale > 0.0:
                self._scale_resolved = scale
            else:
                self._scale_resolved = 1.0 if self.family.scale_known else -1.0
        elif method in ("REML", "ML", "P-REML", "P-ML"):
            if self.family.scale_known:
                self._scale_resolved = 1.0  # mgcv.r:1947
            else:
                self._scale_resolved = scale if scale > 0 else -1.0
            # Known scale collapses the Pearson-Laplace criteria onto their
            # plain Laplace siblings (mgcv.r:1968-1970): there is no φ to
            # profile, so P-REML ≡ REML and P-ML ≡ ML.
            if self._scale_resolved > 0:
                if method == "P-REML":
                    method = "REML"
                elif method == "P-ML":
                    method = "ML"
                self.method = method
        else:  # GCV.Cp / GACV.Cp
            if scale == 0.0:
                self._scale_resolved = 1.0 if self.family.scale_known else -1.0
            else:
                self._scale_resolved = scale  # >0 → UBRE at φ; <0 → GCV/GACV
        if isinstance(self.family, _negbin_family):
            # Fixed-θ negbin: "scale <- 1; ## no choice" — estimate.gam
            # overrides whatever scale= said AFTER the branches above
            # (mgcv.r:1963-1966, re-set with G$sig2 at 1975-1979), and
            # GCV.Cp/GACV.Cp become UBRE — delivered by the scale-known
            # criterion dispatch below. (Verified live: scale=-1 and
            # scale=5 fits are identical to the default.)
            self._scale_resolved = 1.0
        self.scale_estimated = not self._scale_known_fit

        formula, data, _cbind_kind, _gfam_expr = _cbind_response_intake(
            formula, data, self.family
        )
        if _gfam_expr is not None:
            # Keep the index expression: predict evaluates it on newdata
            # to recover the family index (mgcv reads the response from
            # newdata, mgcv.r:2819/3174).
            self._gfam_fi_expr = _gfam_expr
        # R's safe-prediction state for the PARAMETRIC part, captured once here
        # and replayed by every predict: ``predvars`` (poly/bs/ns/scale training
        # parameters — lm.R:551 ``fcall$xlev``/predvars) plus ``xlevels`` (the
        # factor levels, lm.R:79). Recomputing either on newdata silently
        # changes the basis: ``poly(x,2)`` re-orthogonalises against whatever
        # rows are handed in, so predicting on a subset of the TRAINING rows
        # disagreed with the in-sample fit.
        self._basis_state: dict = {}
        d = prepare_design(formula, data, basis_state=self._basis_state)
        self._expanded = d.expanded
        from ..formula import _apply_smooth_arg_exprs, _smooth_arg_expr_map

        _vs_names, _vs_para = _summary_vars([self._expanded])
        self.var_summary = _variable_summary(data_given, _vs_names, _vs_para)
        _expr_map = _smooth_arg_expr_map(self._expanded)
        self.data = _apply_smooth_arg_exprs(d.data, _expr_map) if _expr_map else d.data
        X_param_df = d.X
        # gam(drop.intercept=) — mgcv.r:1163-1171: the parametric matrix
        # is built WITH its intercept (factor contrast coding unchanged),
        # then the assign==0 column is DELETED and G$intercept turns
        # FALSE. None resolves to the family's slot (mgcv.r:2333 —
        # FALSE for every ordinary family; cox.ph routes through the
        # general path which handles its own drop).
        self._drop_intercept_param: int | None = None
        _di = (
            bool(getattr(self.family, "drop_intercept", False))
            if drop_intercept is None
            else bool(drop_intercept)
        )
        if _di and "(Intercept)" in X_param_df.columns:
            _ic = X_param_df.columns.index("(Intercept)")
            self._drop_intercept_param = _ic
            X_param_df = X_param_df.drop("(Intercept)")
            if d.param_assign:
                pa = list(d.param_assign)
                del pa[_ic]
                d.param_assign = pa
        y = _coerce_response(d.y, self.family)
        _binom_trials = _cbind_family_stash(_cbind_kind, d, self.family)
        X_param = X_param_df.to_numpy().astype(float)
        if X_param.shape[1] == 0:
            X_param = np.zeros((y.shape[0], 0))
        n, p_param = X_param.shape

        off = (
            np.zeros(n) if offset is None else np.asarray(offset, dtype=float).flatten()
        )
        if off.shape != (n,):
            raise ValueError(f"offset must have length {n}, got {off.shape}")
        for off_node in d.expanded.offsets:
            blk = _eval_atom(off_node, d.data)
            off = off + blk.values.flatten().astype(float)
        self._offset = off

        if weights is None:
            self._wt = np.ones(n)
        else:
            wt_prior = np.asarray(weights, dtype=float).flatten()
            if wt_prior.shape != (n,):
                raise ValueError(f"weights must have length {n}, got {wt_prior.shape}")
            if not np.all(np.isfinite(wt_prior)):
                raise ValueError("missing or non-finite values in weights")
            if np.any(wt_prior < 0):
                raise ValueError("negative weights not allowed")
            self._wt = wt_prior
        if _binom_trials is not None:
            self._binom_n = _binom_trials
            self._wt = self._wt * self._binom_n
        self.prior_weights = self._wt

        # mgcv's extended-family preinitialize hook (mgcv.r:1983-1995):
        # one-shot data-dependent θ start (scat: ν, σ from sd(y)) and/or
        # a response transform, run once before any fitting machinery.
        pre = self.family.preinitialize(y)
        if pre:
            if pre.get("Theta") is not None:
                self.family.set_theta(np.asarray(pre["Theta"], dtype=float))
            if pre.get("y") is not None:
                y = np.asarray(pre["y"], dtype=float).reshape(-1)
        # The response as the family's initialize leaves it, which every
        # fitting routine evaluates before using y and gam.fit3 returns as
        # object$y.
        y = self.family.initialize_y(y, self._wt, _binom_trials)

        sb_lists = (
            materialize_smooths(
                d.expanded,
                d.data,
                knots=knots,
                xt=self.xt,
                id_links_bases=self._control["idLinksBases"],
            )
            if d.expanded.smooths
            else []
        )
        blocks: list[SmoothBlock] = [b for group in sb_lists for b in group]
        from ..formula import _smooth_id_value, _smooth_sp_value

        block_ids: list[str | None] = []
        block_sps: list[tuple[float, ...] | None] = []
        for call_node, group_blocks in zip(d.expanded.smooths, sb_lists):
            block_ids.extend([_smooth_id_value(call_node)] * len(group_blocks))
            block_sps.extend([_smooth_sp_value(call_node)] * len(group_blocks))
        if self._select:
            blocks = _add_null_space_penalties(blocks)
        # mgcv's gam.side (mgcv.r:1266, after smoothCon): nested or
        # partially-nested smooths (e.g. `s(x1) + te(x1, x2)`) make the
        # design rank-deficient; fixDependence on the AUGMENTED designs
        # (X over a scaled √penalty block) names the dependent columns
        # of each wider smooth and deletes them — `te(x1, x2)` next to
        # `s(x1) + s(x2)` shrinks 24 → 22 cols, matching mgcv's
        # `model.matrix` exactly. X_param supplies mgcv's intercept test.
        blocks = _apply_gam_side(blocks, X_param)

        Xs = [X_param]
        slots: list[_PenaltySlot] = []
        block_col_ranges: list[tuple[int, int]] = []
        col_cursor = p_param
        for b in blocks:
            Xb = np.asarray(b.X, dtype=float)
            Xs.append(Xb)
            k = Xb.shape[1]
            a, bcol = col_cursor, col_cursor + k
            block_col_ranges.append((a, bcol))
            for j, S_j in enumerate(b.S):
                slots.append(
                    _PenaltySlot(
                        block=b,
                        col_start=a,
                        col_end=bcol,
                        S=np.asarray(S_j, dtype=float),
                        S_scale=_block_s_scale(b, j),
                        rank=_block_rank(b, j),
                    )
                )
            col_cursor = bcol
        X = np.concatenate(Xs, axis=1) if len(Xs) > 1 else X_param
        p = X.shape[1]

        # ------------- paraPen: estimated penalties on parametric terms -----
        # mgcv's parametricPenalty (mgcv.r:767-836), merged at mgcv.r:1180-
        # 1509. Single-LP only (mgcv.r:930 stops multi-formula models). Each
        # paraPen penalty becomes a slot on *existing* parametric columns and
        # is PREPENDED to the smooth penalties (G$S <- c(PP$S, G$S)), with its
        # own working sp; the reported sp is therefore paraPen-first, matching
        # mgcv. Unlike min.sp these are ESTIMATED, so they enter Mp (the total
        # null space shrinks by their rank) and the reparam UrS like a smooth.
        self._pp = None
        pp = None
        pp_slots: list[_PenaltySlot] = []
        if paraPen is not None:
            pp = _parametric_penalty(self._expanded.terms, d.param_assign, paraPen, sp)
            if pp is not None:
                self._pp = pp
                for Si, offi, nm, rk in zip(
                    pp["S"], pp["off"], pp["full_sp_names"], pp["rank"]
                ):
                    ncol = Si.shape[0]
                    pp_slots.append(
                        _PenaltySlot(
                            block=_ParaPenBlock(nm),
                            col_start=offi,
                            col_end=offi + ncol,
                            S=Si,
                            S_scale=1.0,
                            rank=rk,
                        )
                    )

        # ------------- L matrix: working → per-penalty log-sp ---------------
        # mgcv's gam.setup (mgcv.r:1280-1320): ``ρ_full = L·θ`` maps the
        # *working* (estimated) log smoothing parameters θ to the log-sp
        # multiplying each S_k. A block whose ``id`` was seen before reuses
        # the first such block's working columns (its j-th penalty shares
        # the j-th column); everything else extends L block-diagonally
        # with an identity. ``self._L is None`` ⇔ no linkage — the mapping
        # is the identity and every code path below stays byte-identical
        # to the pre-L behavior. (mgcv's lsp0 offset enters just below,
        # when sp= / s(..., sp=) fixes a subset of the parameters.)
        #
        # paraPen columns come FIRST: mgcv block-diagonal-stacks PP$L with the
        # smooth L and prepends PP to G$S/G$sp, so working space is [paraPen
        # sps | smooth sps]. Seeding n_work with the paraPen count keeps the
        # smooth 1-hot columns shifted past the PP block.
        n_work_pp = pp["L"].shape[1] if pp is not None else 0
        n_pp = len(pp_slots)
        slot_work_col: list[int] = []
        n_work = n_work_pp
        id_first_cols: dict[str, tuple[int, int]] = {}
        slot_cursor = 0
        # Per-block working-column range + whether this block *defines*
        # its id group (mgcv's idx[[id]]$sp.done: only the defining
        # term's sp= is consumed, mgcv.r:1430-1438).
        block_work_info: list[tuple[int, int, bool]] = []
        for b, bid in zip(blocks, block_ids):
            nS = len(b.S)
            if nS == 0:
                block_work_info.append((0, 0, False))
                continue
            if bid is None or bid not in id_first_cols:
                defining = True
                wstart = n_work
                n_work += nS
                if bid is not None:
                    id_first_cols[bid] = (wstart, nS)
            else:
                defining = False
                wstart, nc = id_first_cols[bid]
                if nS > nc:
                    # mgcv's exact refusal (mgcv.r:1312-1314).
                    raise ValueError(
                        "Later terms sharing an `id' can not have more "
                        "smoothing parameters than the first such term"
                    )
            block_work_info.append((wstart, nS, defining))
            slot_work_col.extend(range(wstart, wstart + nS))
            slot_cursor += nS
        if n_pp:
            slots = pp_slots + slots
        self._n_work = n_work
        pp_is_identity = pp is None or (
            n_work_pp == n_pp and np.array_equal(pp["L"], np.eye(n_pp))
        )
        if pp_is_identity and n_work == len(slots):
            self._L = None  # identity — no id linkage
        else:
            L = np.zeros((len(slots), n_work))
            if n_pp:
                L[:n_pp, :n_work_pp] = pp["L"]
            if slot_work_col:
                L[n_pp + np.arange(len(slot_work_col)), np.asarray(slot_work_col)] = 1.0
            self._L = L
        self._n_work = n_work

        # ------------- sp=: gam-level + per-smooth merge, fixed fold -------
        # mgcv gam.setup (mgcv.r:1400-1459): the working sp vector starts
        # from gam(sp=) — or all -1 ("estimate") — then any s(..., sp=) /
        # te(..., sp=) values overwrite their term's working entries
        # (id groups: defining term only). Entries >= 0 are then folded
        # out of the optimization (mgcv.r:1513-1538):
        #   lsp0 = L[, fixed] @ log(sp_fixed);  L <- L[, free]
        # and the remaining negative entries stay estimated. All-fixed
        # input keeps the historical fixed-sp path; all-negative input is
        # mgcv's "estimate everything" (≡ sp=None).
        if n_work > 0:
            sp_work = np.full(n_work, -1.0)
            if pp is not None:
                # paraPen working sps sit first; _parametric_penalty already
                # merged any explicit P$sp with the gam(sp=) auto-fill (its
                # sp0 arg), mgcv.r:827-830 + the strip at mgcv.r:1181-1183.
                sp_work[:n_work_pp] = pp["sp"]
            if sp is not None:
                sp_arr = np.asarray(sp, dtype=float).flatten()
                if sp_arr.shape != (n_work,):
                    raise ValueError(
                        f"sp must have length {n_work} (one per estimated "
                        f"smoothing parameter; id-linked penalties share "
                        f"one), got {sp_arr.shape}"
                    )
                sp_work[n_work_pp:] = sp_arr[n_work_pp:]
            for (wstart, nS, defining), bsp in zip(block_work_info, block_sps):
                if bsp is None or not defining or nS == 0:
                    continue
                if len(bsp) != nS:
                    # mgcv's exact message (mgcv.r:1426).
                    raise ValueError(
                        "incorrect number of smoothing parameters "
                        "supplied for a smooth term"
                    )
                sp_work[wstart : wstart + nS] = bsp
            fixed_mask = sp_work >= 0.0
            if np.any(fixed_mask):
                L_cur = self._L if self._L is not None else np.eye(len(slots))
                fixed_vals = sp_work[fixed_mask]
                log_fixed = np.empty(fixed_vals.shape[0])
                zero = fixed_vals == 0.0
                log_fixed[~zero] = np.log(fixed_vals[~zero])
                if np.any(zero):
                    # mgcv's "effective zero" for a fixed sp of 0
                    # (mgcv.r:1519-1527), ported bug-for-bug: the i-th
                    # zero reads the i-th *penalty's* X-block and S
                    # (G$off[i]/G$S[[i]] with i the literal loop
                    # counter), not the zero entry's own penalty.
                    eps = np.finfo(float).eps
                    for i, dst in enumerate(np.flatnonzero(zero)):
                        sl = slots[i]
                        Xblk = X[:, sl.col_start : sl.col_end]
                        nX = r_norm(Xblk, "F")
                        ef0 = nX * nX / r_norm(sl.S, "F") * eps * 0.1
                        log_fixed[dst] = np.log(ef0)
                lsp0_fixed = r_matprod(L_cur[:, fixed_mask], log_fixed.reshape(-1, 1))[
                    :, 0
                ]
                if np.all(fixed_mask):
                    # Every sp fixed (possibly via s(..., sp=)): the fit runs
                    # at the folded per-penalty log sp, nothing estimated.
                    self._fixed_lsp0 = lsp0_fixed
                    sp = sp_work
                else:
                    self._lsp0 = lsp0_fixed
                    self._L = L_cur[:, ~fixed_mask]
                    n_work = int(np.count_nonzero(~fixed_mask))
                    self._n_work = n_work
                    sp = None  # the outer machinery estimates the rest
            else:
                sp = None  # nothing fixed — free optimization

        column_names = list(X_param_df.columns)
        for b, (a, bcol) in zip(blocks, block_col_ranges):
            for i in range(1, bcol - a + 1):
                column_names.append(f"{b.label}.{i}")
        assert len(column_names) == p

        # ------------- identifiability: rank detection + column drop -------
        # mgcv's pls_fit1 detects rank deficiency by pivoted QR of the
        # augmented penalized problem and *drops* the unidentifiable
        # columns, zero-filling their coefficients on output
        # (gdi.c:1740-1775; gam reports rank < p, coef 0, SE 0, t NaN).
        # hea detects once, structurally, at the family's initial Fisher
        # weights — exact collinearity is weight-independent, and mgcv's
        # own comments note per-iteration drop sets aren't guaranteed
        # stable anyway (gam.fit3.r:449-450). The fit then runs on the
        # reduced design; reporting re-inflates (see attribute assembly).
        self._p_orig = p
        self._column_names_orig = list(column_names)
        Mp = p_param
        for b, (a, bcol) in zip(blocks, block_col_ranges):
            k = bcol - a
            if not b.S:
                Mp += k
                continue
            S_sum = np.sum([np.asarray(s, dtype=float) for s in b.S], axis=0)
            rank_b = _sym_rank(S_sum)
            Mp += k - rank_b
        # paraPen penalizes formerly-unpenalized parametric columns (disjoint
        # from the smooth columns): each penalized group shrinks the total
        # null space by the rank of its summed penalty (mgcv's Mp =
        # ncol(totalPenaltySpace$Z), mgcv.r:1921-1924). Rank the summed
        # penalty per column-range, exactly like the smooth blocks above.
        if pp is not None:
            pp_groups: dict[tuple[int, int], np.ndarray] = {}
            for s in pp_slots:
                key = (s.col_start, s.col_end)
                pp_groups[key] = (
                    pp_groups[key] + s.S if key in pp_groups else s.S.copy()
                )
            for S_sum in pp_groups.values():
                Mp -= _sym_rank(S_sum)
        self._Mp = Mp
        self._penalty_rank = p - Mp
        # gam(min.sp=)/gam(H=) — the fixed additive penalty (mgcv.r:1465-
        # 1508). min.sp[k] lower-bounds smooth k's EFFECTIVE penalty by
        # folding a FIXED block min.sp[k]·S_k into H; the estimated sp
        # stays free, so the REPORTED sp is only the estimated part and may
        # fall below min.sp (the effective penalty is estimated + min.sp).
        # H (if supplied) is a p×p fixed penalty added on top. Both enter
        # the fit's total penalty and — as an extra un-parameterised square
        # root — the (RE)ML log|Sλ|₊ (the reparam fixed_penalty root,
        # mgcv.r:1927-1929). Built here on the pre-drop slots at p_orig;
        # the fit reduces it to the kept columns exactly like S. Since
        # min.sp's H = Σ min.sp[k]·S_k has range ⊆ span{S_k}, it adds NO
        # new penalty-range directions ⇒ Mp/penalty_rank are unchanged
        # (asserted in _setup_reparam's rank check).
        self._H_fixed = None
        self._min_sp = None
        if min_sp is not None or H is not None:
            Hf = np.zeros((p, p))
            if H is not None:
                Hm = np.asarray(H, dtype=float)
                if Hm.shape != (p, p):
                    raise ValueError(
                        f"H has wrong dimension (expected {p}x{p}, got {Hm.shape})"
                    )
                Hf = Hf + Hm
            if min_sp is not None:
                msp = np.asarray(min_sp, dtype=float).flatten()
                # mgcv.r:1466-1469 (nrow(L) == number of penalty blocks).
                if msp.shape[0] < len(slots):
                    raise ValueError("length of min.sp is wrong.")
                msp = msp[: len(slots)]
                if np.any(np.isnan(msp)):
                    raise ValueError("NA's in min.sp.")
                if np.any(msp < 0):
                    raise ValueError("elements of min.sp must be non negative.")
                for msp_k, slot in zip(msp, slots):
                    if msp_k != 0.0:
                        a, b = slot.col_start, slot.col_end
                        Hf[a:b, a:b] += msp_k * slot.S
                self._min_sp = msp
            self._H_fixed = Hf
        slots_full = list(slots)
        # gam(start=/etastart=/mustart=) — glm-style PIRLS starting
        # values (gam.fit3.r:259-292). hea seeds every inner PIRLS with
        # them (mgcv seeds the first inner fit, then carries previous
        # coefficients forward between criterion evaluations,
        # gam.fit3.r:1366-1368 — hea restarts each evaluation instead;
        # the converged fit is identical, each inner problem is convex).
        # Stored before the rank-drop so the initial.spg weights see
        # them; ``start`` is masked to the kept columns just after.
        if start is not None:
            st = np.asarray(start, dtype=float).flatten()
            if st.shape != (p,):
                # mgcv's message shape (gam.fit3.r:264).
                raise ValueError(
                    f"Length of start should equal {p} and correspond to initial coefs."
                )
            self._pirls_start = st
        if etastart is not None:
            es = np.asarray(etastart, dtype=float).flatten()
            if es.shape != (n,):
                raise ValueError(f"etastart must have length {n}")
            self._pirls_etastart = es
        if mustart is not None:
            ms = np.asarray(mustart, dtype=float).flatten()
            if ms.shape != (n,):
                raise ValueError(f"mustart must have length {n}")
            self._pirls_mustart = ms
        # gam.setup's G$P, on the model matrices before any column drop.
        self._G_P = None
        Xp_full = None
        if any(b.spec is not None and b.spec.Xp is not None for b in blocks):
            Xp_full = X.copy()
            for b, (a, bcol) in zip(blocks, block_col_ranges):
                if b.spec is not None and b.spec.Xp is not None:
                    if b.spec.Xp.shape[1] != bcol - a:
                        raise NotImplementedError(
                            f"{b.label}: its prediction basis lost its match with "
                            "the fit basis (columns removed by gam.side)"
                        )
                    Xp_full[:, a:bcol] = b.spec.Xp
            self._G_P = _gam_setup_P(X, Xp_full)
        # gam.setup's G$cmX: the column means of the model matrix, of the
        # prediction-basis one when a smooth has that (mgcv.r:1351-1354)
        self._cmX = r_colsums(X if Xp_full is None else Xp_full, mean=True)
        w0 = self._init_fisher_w(y, X=X)
        Xw0 = X * np.sqrt(np.maximum(w0, 0.0))[:, None]
        rank0, drop0, R0_struct = _pls_rank_drop(Xw0, slots, p)
        # gam.fit3 and am.fit keep every column, as mgcv's do: gdi1's rank
        # detection zeroes what is not identifiable, and magic's truncated
        # decomposition gives the minimum-norm coefficients
        if self._fit3_eligible(sp, method) or self._use_am():
            drop0 = drop0[:0]
        # The n×q QR factor of √w₀·X, which the magic path reuses as its
        # getRpqr R: mgcv's magic does one n×q QR (magic.c:393). Valid only
        # with no column drop; after a drop the magic design is the reduced
        # X, factored fresh. Under gaussian-identity (the magic
        # prerequisite) w₀ ≡ wt exactly, so this R is magic_setup's
        # qr(√wt·X).R bit for bit.
        self._struct_R = R0_struct
        if drop0.size:
            import warnings as _w

            dropped_names = [column_names[j] for j in drop0]
            _w.warn(
                f"model is rank deficient: rank {rank0} < {p} coefficients; "
                f"dropping {dropped_names} (mgcv pls_fit1 semantics — "
                "dropped coefficients are reported as 0 with SE 0)",
                stacklevel=2,
            )
            keep_mask = np.ones(p, dtype=bool)
            keep_mask[drop0] = False
            self._keep_cols = keep_mask
            X = X[:, keep_mask]
            self._cmX = self._cmX[keep_mask]
            self._block_keep = []
            new_ranges: list[tuple[int, int]] = []
            for b, (a, bcol) in zip(blocks, block_col_ranges):
                bmask = keep_mask[a:bcol]
                self._block_keep.append(bmask)
                if not bmask.all():
                    b.X = np.asarray(b.X, dtype=float)[:, bmask]
                    b.S = [
                        np.asarray(S_j, dtype=float)[np.ix_(bmask, bmask)]
                        for S_j in b.S
                    ]
                    # the sliced penalties' ranks are counted
                    b.rank = None
                na = int(np.sum(keep_mask[:a]))
                new_ranges.append((na, na + int(bmask.sum())))
            block_col_ranges = new_ranges
            slots = []
            for b, (a, bcol) in zip(blocks, block_col_ranges):
                for j, S_j in enumerate(b.S):
                    slots.append(
                        _PenaltySlot(
                            block=b,
                            col_start=a,
                            col_end=bcol,
                            S=np.asarray(S_j, dtype=float),
                            S_scale=_block_s_scale(b, j),
                            rank=_block_rank(b, j),
                        )
                    )
            p_param = int(np.sum(keep_mask[:p_param]))
            column_names = [nm for nm, k in zip(column_names, keep_mask) if k]
            p = X.shape[1]
            if self._pirls_start is not None:
                self._pirls_start = self._pirls_start[keep_mask]

        XtX = X.T @ X
        Xty = X.T @ y
        yty = float(y @ y)
        y_mean = float(y.mean())
        has_intercept = "(Intercept)" in X_param_df.columns
        tss = float(np.sum((y - y_mean) ** 2)) if has_intercept else yty

        self.X = X_param_df  # parametric design (user-facing)
        self._X_full = X  # penalized full design
        self.y = d.y
        self._y_arr = y
        self.n = n
        self.p = p
        self.p_param = p_param
        self._blocks = blocks
        self._slots = slots
        self._block_col_ranges = block_col_ranges
        self.column_names = column_names
        self._XtX = XtX
        self._Xty = Xty
        self._yty = yty
        self._has_intercept = has_intercept
        self._tss = tss
        self.parametric_columns = list(X_param_df.columns)
        self._param_assign = list(d.param_assign or [])

        # Mp / _penalty_rank were computed before the identifiability drop
        # (mgcv's G$Mp is a setup-time quantity — see the drop block).
        # gam.reparam basis (totalPenaltySpace + mini.roots): log|Sλ|+ and
        # its ρ-derivatives are evaluated through get_stableS in this fixed
        # range basis — immune to λ-ratio "machine zero leakage" between
        # penalty components (Wood 2011; gam.fit3.r:9-62, gdi.c:550). Like
        # mgcv, the basis is built from the *pre-drop* penalties (UrS is
        # constructed before pls_fit1 drops anything).
        self._setup_reparam(slots_full, self._p_orig)

        self._prefit_sp = sp
        if not fit:
            self._is_prefit = True
            return
        self._estimate_and_assemble(sp, method)

    def _estimate_and_assemble(self, sp, method):
        """mgcv's estimate.gam + gam post-processing (mgcv.r:2395 onward):
        the smoothing-parameter optimization and every post-fit assembly
        step, factored out of __init__ so gam(fit=FALSE) can stop before it
        and gam(G=<prefit>) can run it on a prebuilt setup. Reads all setup
        state from self; the block below refers to the setup locals by their
        bare names, so rebind them here from the stored attributes."""
        X = self._X_full
        y = self._y_arr
        n = self.n
        p = self.p
        blocks = self._blocks
        block_col_ranges = self._block_col_ranges
        slots = self._slots
        column_names = self.column_names
        tss = self._tss
        yty = self._yty
        has_intercept = self._has_intercept
        n_work = self._n_work
        w0 = self._init_fisher_w(y, X=X)

        n_sp = len(slots)
        self._log_phi_hat: float | None = None
        self._outer_info: dict | None = None
        self._outer_theta = np.zeros(0)
        # True when the Gaussian-additive GCV `magic` fast path runs (mgcv's
        # am.fit). Its post-proc mirrors magic.post.proc (mgcv.r:4475): edf1
        # only, edf2 NULL → edf, no Vc — mgcv computes no sp-uncertainty
        # correction for the GCV/magic path.
        self._used_magic = False
        # mgcv get.null.coef (mgcv.r:1854) is ρ-independent and computed
        # once, passed into every gam.fit3/gam.fit4 call: the (null_coef,
        # eta_null, mu_null) baseline, computed lazily on the first fit.
        self._null_baseline_cache: tuple | None = None
        self._pls_lwork: dict = {"g": None, "o": None}
        self._tw_info: dict | None = None
        self._g3 = self._fit3_args(sp, method)
        # mgcv's estimate.gam (mgcv.r:1872): smoothness selection + final
        # fit. Bundle the setup outputs into G and thread the fitter callables
        # (the C1 poly seam newton/bfgs already use), then assign the returned
        # state onto self and continue to the shared post-fit assembly below.
        G = _G(
            n=n,
            n_sp=n_sp,
            n_work=n_work,
            Mp=self._Mp,
            L=self._L,
            lsp0=self._lsp0,
            wt=self._wt,
            y_arr=self._y_arr,
            family=self.family,
            scale_known_fit=self._scale_known_fit,
            pearson_scale_criterion=self._pearson_scale_criterion,
            control=self._control,
            fixed_lsp0=self._fixed_lsp0,
            null_mean=self._null_mean(),
            g3=self._g3,
        )
        _res = estimate_gam(
            G,
            sp,
            method,
            fit_given_rho=self._fit_given_rho,
            rho_full=self._rho_full,
            initial_sp_rho=self._initial_sp_rho,
            use_am=self._use_am,
            am_fit=self._am_fit_run,
            phi_pearson=self._phi_pearson,
            profile_log_phi_fixed_sp=self._profile_log_phi_fixed_sp,
            magic_fit_state=self._magic_fit_state,
            outer_newton=self._outer_newton,
            get_outer_fit=lambda: self._outer_fit,
            optimizer=self.optimizer,
            outer_efsudr=self._outer_efsudr,
            outer_nlm_optim=self._outer_nlm_optim,
            outer_bfgs3=self._outer_bfgs3,
            in_out=self._in_out,
        )
        fit = _res["fit"]
        rho_hat = _res["rho_hat"]
        self.sp = _res["sp"]
        self._log_phi_hat = _res["log_phi_hat"]
        self._used_magic = _res["used_magic"]
        self._tw_info = _res["tw_info"]
        # True iff the efsudr loop actually ran (fixed-sp / no-smooth efs
        # requests degenerate to plain fits before the optimizer). efs
        # fits are deriv-0: mgcv's gam.fit3.post.proc then has db.drho
        # NULL and computes NO sp-uncertainty pieces (edf2/Vc,
        # gam.fit3.r:978) and gam.vcomp has no outer.info$hess — the
        # post-fit blocks below mirror that. The nlm/optim outer path
        # ends on a deriv-0 gam2objective fit too (mgcv.r:1711), so it
        # shares every deriv-0 post-fit consequence.
        self._used_efs = self.optimizer[0] == "efs" and sp is None and n_sp > 0
        self._used_nlm_optim = _res.get("used_nlm_optim", False)
        self._outer_deriv0 = self._used_efs or self._used_nlm_optim

        # newton ran on the gam.fit3 port: gam.outer passes gam.fit3's last
        # fit to gam.fit3.post.proc (mgcv.r:1684-1736); the rest of the
        # assembly reads that fit through a _FitState.
        fit3 = fit if isinstance(fit, dict) else None
        self._reml_scale = self._mgcv_reml_scale(fit3, method)
        post3 = None
        if fit3 is not None:
            post3 = self._fit3_post_proc(fit3, method)
            fit = _FitState(
                beta=np.asarray(fit3["coefficients"], dtype=float),
                dev=float(fit3["deviance"]),
                pen=float("nan"),
                A_chol=None,
                A_chol_lower=False,
                S_full=None,
                log_det_A=float("nan"),
                eta=np.asarray(fit3["linear.predictors"], dtype=float),
                mu=np.asarray(fit3["fitted.values"], dtype=float),
                w=np.asarray(fit3["weights"], dtype=float),
                z=np.asarray(fit3["z"], dtype=float),
                converged=bool(fit3["converged"]),
                boundary=bool(fit3["boundary"]),
                warn=list(fit3["warn"]),
            )

        # Surface inner-loop warnings once, for the final fit only — mgcv
        # accumulates them in gam.fit3's warn list and intermediate newton()
        # evaluations run with printWarn=FALSE (gam.fit3.r:796-807).
        if fit.warn:
            import warnings as _w

            for _msg in fit.warn:
                _w.warn(_msg, stacklevel=2)

        # Unpack fit results. ``fit.A_chol`` is the Newton-W factorization
        # used by REML's log|H+S| term and the IFT for ∂β̂/∂ρ. mgcv's
        # post-fit reporting (m$edf, m$Vp, m$Ve) instead plugs in the
        # Fisher weight W_F = μ_η²/V (gam.fit3.r:644). Build a Fisher view
        # for those; for canonical links Newton ≡ Fisher and the view
        # reuses fit's chol — cheap.
        beta = fit.beta

        self._rho_hat = rho_hat
        # mgcv's ``m$full.sp`` (mgcv.r:2399-2401): the per-penalty sp
        # expansion exp(L·log(sp) + lsp0). Equals ``sp`` itself when no
        # id linkage and nothing fixed.
        self.full_sp = np.exp(np.asarray(rho_hat, dtype=float))

        fit_F = fit if post3 is not None else self._fisher_view(fit)
        A_chol = fit_F.A_chol
        A_chol_lower = fit_F.A_chol_lower
        # Fisher working weights — needed by reTest (Wood 2013) so summary()
        # can rebuild X'WX without re-running PIRLS. None ↔ unit weights.
        self._fisher_w = (
            np.asarray(fit_F.w, dtype=float).copy() if fit_F.w is not None else None
        )
        am = self._am if self._used_magic else None
        if post3 is not None:
            A_inv = None
            A_inv_XtWX = post3["F"]
            edf = post3["edf"]
            edf_total = r_sum(edf)
        elif am is not None:
            # am.fit's magic.post.proc (mgcv.r:2646-2650): V = rV rV'.
            A_inv = r_tcrossprod(np.asarray(am["rV"], dtype=float))
            A_inv_XtWX = None
            edf = np.asarray(am["edf"], dtype=float)
            edf_total = r_sum(edf)
        else:
            A_inv = cho_solve((A_chol, A_chol_lower), np.eye(p))
            if fit_F.w is None or np.allclose(fit_F.w, 1.0):
                Xw_F = X
            else:
                Xw_F = X * np.sqrt(np.maximum(fit_F.w, 0.0))[:, None]
            C_F = np.triu(A_chol) if not A_chol_lower else np.triu(A_chol.T)
            Kw_F = solve_triangular(C_F, Xw_F.T, lower=False, trans="T").T
            KtK_F = Kw_F.T @ Kw_F
            A_inv_XtWX = solve_triangular(C_F, KtK_F @ C_F, lower=False)
            edf = np.diag(A_inv_XtWX).copy()
            edf_total = r_sum(edf)
        wt = self._wt
        # df.residual used in mgcv = n - edf_total. For unknown-scale
        # families, mgcv reports `m$sig2 = m$scale = scale.est`, regardless
        # of method — and its default estimator is **Fletcher (2012)**
        # (`gam.control(scale.est="fletcher")`, mgcv.r:2476): the Pearson
        # estimate divided by (1 + s̄) with
        #
        #     s̄ = max(-0.9, mean(V'(μ̂)·(y − μ̂)/V(μ̂)))      (gam.fit3.r:596-603)
        #
        # (unweighted mean; the -0.9 floor caps the correction at 10×
        # Pearson). s̄ = 0 — Fletcher ≡ Pearson — whenever V'·(y−μ)/V is a
        # score component of the fit (Gaussian: V'≡0; Gamma+log with
        # intercept: Σ(y−μ)/μ = 0 at convergence), so the correction only
        # moves Tweedie / IG / quasi-style fits.
        # This differs from `m$reml.scale = exp(log φ̂)` — the optimizer's
        # converged scale that enters the score formula. For REML on
        # Gaussian-identity the two coincide at the optimum (FOC enforces
        # Dp/(n−Mp) = dev/(n−edf)); for ML they differ since φ̂_ML = Dp/n.
        # ``_log_phi_hat`` is preserved separately for score evaluation.
        df_resid = float(n - edf_total)
        scale_est_kind = (self._control or _GAM_CONTROL_DEFAULTS)["scale_est"]
        if df_resid > 0 and not self._scale_known_fit:
            V = self.family.variance(fit.mu)
            pearson_scale = float(np.sum(wt * (y - fit.mu) ** 2 / V)) / df_resid
            s_bar = max(
                -0.9, float(np.mean(self.family.dvar(fit.mu) * (y - fit.mu) / V))
            )
            fletcher_scale = (
                pearson_scale / (1.0 + s_bar) if np.isfinite(s_bar) else pearson_scale
            )
            deviance_scale = float(fit.dev) / df_resid
        else:
            pearson_scale = (
                self._scale_fixed_value if self._scale_known_fit else float("nan")
            )
            fletcher_scale = pearson_scale
            deviance_scale = pearson_scale
        self._pearson_scale = pearson_scale
        self._fletcher_scale = fletcher_scale
        if post3 is not None:
            # gam.outer: the known scale, else gam.fit3's scale.est
            # (mgcv.r:1722-1724)
            scale = (
                self._scale_fixed_value
                if self._scale_known_fit
                else float(fit3["scale.est"])
            )
        elif am is not None:
            # am.fit's sig2: magic's scale estimate, or the known scale.
            scale = float(am["sig2"])
        elif self._scale_known_fit:
            # mgcv: G$sig2 <- scale (mgcv.r:1942) — the known value is
            # reported, 1.0 on the family-default paths.
            scale = self._scale_fixed_value
        elif self._family_mgcv_extended and self._log_phi_hat is not None:
            scale = float(np.exp(self._log_phi_hat))
        elif scale_est_kind == "pearson":
            # gam.control(scale.est="pearson"): no Fletcher correction
            # (gam.fit3.r:596-598).
            scale = pearson_scale
        elif scale_est_kind == "deviance":
            # gam.fit3.r:606: (dev + dev.extra)/(n.true − trA).
            scale = deviance_scale
        else:
            scale = fletcher_scale
        sigma_squared = scale  # alias kept for back-compat
        sigma = (
            float(np.sqrt(sigma_squared))
            if np.isfinite(sigma_squared) and sigma_squared >= 0
            else float("nan")
        )

        if post3 is not None:
            Vp = post3["Vp"]
            Ve = post3["Ve"]
        elif am is not None:
            Vp = np.asarray(am["Vp"], dtype=float)
            Ve = np.asarray(am["Ve"], dtype=float)
        else:
            Vp = sigma_squared * A_inv
            Ve = sigma_squared * A_inv_XtWX @ A_inv

        # estimate.gam (mgcv.r:2102-2105): coefficients and covariances to the
        # prediction parameterization by G$P. Vc is formed from the fit
        # parameterization's Vp and follows below.
        G_P = getattr(self, "_G_P", None)
        Vp_fit = Vp
        if G_P is not None:
            if self._keep_cols is not None:
                G_P = G_P[np.ix_(self._keep_cols, self._keep_cols)]
            G_Pt = np.ascontiguousarray(G_P.T)
            beta = r_matprod(G_P, np.asarray(beta, dtype=float).reshape(-1, 1))[:, 0]
            Vp = r_matprod(r_matprod(G_P, Vp), G_Pt)
            Ve = r_matprod(r_matprod(G_P, Ve), G_Pt)

        from ..R import NamedVector

        se = np.sqrt(np.diag(Vp))
        self._beta = beta
        if self._keep_cols is not None:
            beta_rep = np.zeros(self._keep_cols.size)
            beta_rep[self._keep_cols] = np.asarray(beta).reshape(-1)
            se_rep = np.zeros(self._keep_cols.size)
            se_rep[self._keep_cols] = se
            names_rep = self._column_names_orig
        else:
            beta_rep = np.asarray(beta).reshape(-1)
            se_rep = se
            names_rep = column_names
        self._beta_report = beta_rep
        self.bhat = _row_frame(beta_rep, names_rep)
        self.coef = NamedVector(list(names_rep), beta_rep)
        self.coefficients = self.coef
        self.se_bhat = _row_frame(se_rep, names_rep)
        t_stats = np.divide(
            beta_rep, se_rep, out=np.full_like(beta_rep, np.nan), where=se_rep > 0
        )
        self.t_values = _row_frame(t_stats, names_rep)
        if df_resid > 0 and np.isfinite(df_resid):
            pv = 2 * _dist.pt(np.abs(t_stats), df_resid, lower_tail=False)
        else:
            pv = np.full_like(t_stats, np.nan)
        self.p_values = _row_frame(pv, names_rep)

        eta = fit.eta
        mu = fit.mu
        self.linear_predictors = eta
        self.fitted_values = mu
        self.fitted = mu  # alias; for Gaussian μ = η
        self.residuals = self._deviance_residuals(y, mu, self._wt)
        self._working_resid = (
            np.asarray(fit3["residuals"], dtype=float)
            if fit3 is not None
            else self._mgcv_residuals(y, eta, mu, am)
        )
        self.sigma = sigma
        self.sigma_squared = sigma_squared
        self.scale = sigma_squared  # mgcv's `$scale`

        if post3 is not None:
            self.leverage = post3["hat"]
        elif am is not None:
            # am.fit's hat: magic.post.proc's leverages of the rows with
            # positive weight; the others have none.
            self.leverage = np.zeros(n)
            self.leverage[am["good"]] = am["hat"]
        else:
            w_F = fit_F.w if fit_F.w is not None else np.ones(n)
            HX = X @ A_inv
            self.leverage = (HX * X).sum(axis=1) * w_F
        sigma_for_std = sigma if np.isfinite(sigma) and sigma > 0 else 1.0
        denom = sigma_for_std * np.sqrt(np.clip(1.0 - self.leverage, 1e-12, None))
        try:
            V_mu = self.family.variance(mu)
            pearson_res = (y - mu) * np.sqrt(self._wt / np.maximum(V_mu, 0.0))
        except NotImplementedError:
            pearson_res = np.full(n, np.nan)
        self.std_dev_residuals = self.residuals / denom
        self.std_pearson_residuals = pearson_res / denom
        self.df_residuals = df_resid
        self.deviance = float(fit.dev)
        self.rss = self.deviance  # alias (Gaussian: dev = rss)

        # Null deviance. gam.fit3 is always called with intercept=TRUE
        # (mgcv.r:1667), so the base value uses wtdmu = weighted mean of y
        # for *every* formula — including `- 1` ones (the linkinv(offset)
        # branch in gam.fit3.r:841 is unreachable via gam). estimate.gam
        # then replaces it with the deviance of glm(y ~ offset(off)) when
        # the model has an intercept and a nonzero offset, for non-extended
        # families (mgcv.r:2072-2075). df.null = n.ok − 1 with
        # n.ok = n − #zero-weight rows (gam.fit3.r:843-844; the
        # as.integer(intercept) term is always 1 via gam).
        # For Gaussian (V=1, wt=1, offset=0) this reduces to
        # Σ(y - mean(y))² = tss.
        if post3 is not None:
            self.null_deviance = float(fit3["null.deviance"])
            self.df_null = float(n - int(np.sum(wt == 0.0)) - 1)
        elif am is not None:
            # am.fit's own (mgcv.r:2632-2635): the intercept-free model's
            # null deviance is that of the offset.
            self.null_deviance = float(am["null_deviance"])
            self.df_null = float(am["df_null"])
        else:
            mu_null_const = float(np.sum(wt * y) / np.sum(wt))
            mu_null = np.full(n, mu_null_const)
            self.null_deviance = float(np.sum(self.family.dev_resids(y, mu_null, wt)))
            self.df_null = float(n - int(np.sum(wt == 0.0)) - 1)
        if (
            has_intercept
            and np.any(self._offset != 0.0)
            and not self._family_mgcv_extended
        ):
            self.null_deviance = self._offset_only_null_deviance(y, wt)
        # Extended-family postproc (estimate.gam, mgcv.r:2092-2098):
        # replaces null.deviance with find.null.dev's optimized constant
        # — NOT the weighted-mean value above (≠ at 1e-3 level even at
        # the log link once an offset is present) — and relabels the
        # family display name with the fitted θ ("Tweedie(p=…)",
        # "Negative Binomial(Θ)", "Scaled t(ν,σ)").
        self._postproc: dict = {}
        if self._family_mgcv_extended:
            pp = self.family.postproc(
                y,
                prior_weights=self._wt,
                fitted=mu,
                linear_predictors=fit.eta,
                offset=self._offset,
                intercept=has_intercept,
            )
            self._postproc = pp
            if pp.get("null_deviance") is not None:
                self.null_deviance = float(pp["null_deviance"])
            # betar reports "-2logLik as deviance": its dev_resids omit the
            # saturated reference, so postproc folds 2·saturated_ll into both
            # the deviance and the null deviance (efam.r:3479-3482). Other
            # extended families return no "deviance" key — byte-unchanged.
            if pp.get("deviance") is not None:
                self.deviance = float(pp["deviance"])
                self.rss = self.deviance

        self.Vp = Vp
        self.Ve = Ve
        self._A_inv = A_inv
        self.edf = edf
        self.edf_total = edf_total
        edf_by_smooth: dict[str, float] = {}
        for b, (a, bcol) in zip(blocks, block_col_ranges):
            edf_by_smooth[b.label] = float(edf[a:bcol].sum())
        self.edf_by_smooth = edf_by_smooth

        ss_resid_response = float(np.sum(wt * (y - mu) ** 2))
        if has_intercept and tss > 0:
            r_squared = 1.0 - ss_resid_response / tss
        elif yty > 0:
            r_squared = 1.0 - ss_resid_response / yty
        else:
            r_squared = float("nan")
        if df_resid > 0 and n > 1:
            sqrt_wt = np.sqrt(wt)
            mean_y_w = r_sum(wt * y) / r_sum(wt)
            v_resid = r_var(sqrt_wt * (y - mu))
            v_total = r_var(sqrt_wt * (y - mean_y_w))
            if v_total > 0:
                r_squared_adjusted = 1.0 - v_resid * (n - 1) / (v_total * df_resid)
            else:
                r_squared_adjusted = float("nan")
        else:
            r_squared_adjusted = float("nan")
        # mgcv summary.gam sets r.sq NULL for families flagging no.r.sq
        # (ocat/ziP — mgcv.r:4055); print then shows Deviance explained
        # alone. NaN here drives the same suppression in hea's summary.
        if getattr(self.family, "no_r_sq", False):
            r_squared = r_squared_adjusted = float("nan")
        self.r_squared = float(r_squared)
        self.r_squared_adjusted = float(r_squared_adjusted)
        if self.null_deviance > 0:
            self.deviance_explained = float(
                (self.null_deviance - self.deviance) / self.null_deviance
            )
        else:
            self.deviance_explained = float("nan")

        if post3 is not None:
            # mgcv's outer.info$hess, newton's Hessian in the working
            # parameters (with log scale when it is one)
            self._n_theta_aug = 0
            hess3 = (self._outer_info or {}).get("hess")
            # gam.vcomp drops an extended family's parameters (mgcv.r:4296)
            nth3 = int((self._g3 or {}).get("nth", 0))
            H_aug = (
                np.asarray(hess3, dtype=float)[nth3:, nth3:]
                if method in ("REML", "ML", "P-REML", "P-ML") and hess3 is not None
                else None
            )
        elif (
            method in ("REML", "ML", "P-REML", "P-ML")
            and n_sp > 0
            and not self._outer_deriv0
            and np.isfinite(sigma_squared)
            and sigma_squared > 0
        ):
            log_phi_hat_for_aug = (
                self._log_phi_hat
                if self._log_phi_hat is not None
                else float(np.log(sigma_squared))
            )
            # For mgcv-extended families with free θ (tw), the augmented
            # Hessian spans (ρ, log φ, θ_fam) — mgcv's outer.info$hess
            # includes the family parameters, and post.proc's db.drho gets
            # matching θ columns (gam.fit3.r:1018-1031).
            n_th_aug = (
                self.family.n_theta
                if (
                    self._family_mgcv_extended
                    and sp is None
                    and self.family.n_theta > 0
                )
                else 0
            )
            self._n_theta_aug = n_th_aug
            if self._pearson_scale_criterion:
                # P-REML / P-ML: the Vc sp-uncertainty correction uses the
                # criterion's OWN Hessian (mgcv `object$outer.info$hess` =
                # the P-REML/P-ML REML2 at the Pearson plug-in scale,
                # gam.fit3.r:979) — ρ-only, since the scale is the Pearson
                # plug-in φ_P(ρ), not a free outer parameter. NOT the
                # free-log φ plain-REML Hessian.
                n_th_aug = 0
                self._n_theta_aug = 0
                include_phi_aug = False
                H_aug = self._preml_hessian(rho_hat, fit=fit)
            else:
                include_phi_aug = not self._scale_known_fit
                H_aug = 0.5 * self._reml_hessian(
                    rho_hat,
                    log_phi_hat_for_aug,
                    fit=fit,
                    include_log_phi=include_phi_aug,
                    include_family_theta=n_th_aug > 0,
                )
            T_aug = self._T_working((1 if include_phi_aug else 0) + n_th_aug)
            if T_aug is not None:
                H_aug = T_aug.T @ H_aug @ T_aug
            H_aug = 0.5 * (H_aug + H_aug.T)
        else:
            self._n_theta_aug = 0
            H_aug = None
        self._H_aug = H_aug
        # mgcv's df rule (`logLik.gam`): use sum(edf2) when available, where
        # edf2 is the sp-uncertainty-corrected df from Wood 2017 §6.11.3.
        # edf alone systematically under-counts because it conditions on the
        # estimated λ; edf2 = diag((σ²A⁻¹ + Vc1 + Vc2) X'X)/σ² absorbs the
        # extra variance from λ̂. Vc1 = (∂β/∂ρ) Vr (∂β/∂ρ)ᵀ is the obvious
        # bit; Vc2 = σ² Σ_{i,j} Vr[i,j] M_i M_j^T accounts for the
        # ρ-dependence of L^{-T} in the Bayesian draw β̃ = β̂ + σ L^{-T} z.
        # edf1 = tr(2F-F²) is the upper bound; cap edf2 at edf1 in total
        # only. sc.p = 1 if scale is estimated, 0 if known (mgcv convention).
        # mgcv computes the sp-uncertainty correction (edf2 / Vc) only on the
        # (RE)ML path: gam.fit3.post.proc and magic.post.proc return edf2
        # and Vc NULL for GCV/UBRE/GACV, so logLik.gam/AIC fall back to edf
        # there, for every GCV-type fit.
        compute_edf2 = (
            method in ("REML", "ML", "P-REML", "P-ML") and not self._outer_deriv0
        )
        if post3 is not None:
            # gam.fit3.post.proc: edf2 and Vc NULL off (RE)ML; edf2 := edf
            # so logLik.gam/AIC use edf, Vc := Vp
            self.edf1 = post3["edf1"]
            self.edf2 = post3["edf2"] if post3["edf2"] is not None else edf.copy()
            self.edf1_total = r_sum(self.edf1)
            self.edf2_total = r_sum(self.edf2)
        elif am is not None:
            # am.fit returns magic.post.proc's edf1 and no edf2 or Vc
            # (mgcv.r:2664-2669); edf2 := edf so logLik.gam/AIC use edf.
            self.edf1 = np.asarray(am["edf1"], dtype=float)
            self.edf2 = edf.copy()
            self.edf1_total = r_sum(self.edf1)
            self.edf2_total = edf_total
            Vc_corr = np.zeros_like(Vp)
        elif n_sp > 0 and not compute_edf2:
            # gam.fit3.post.proc leaves edf2 and Vc NULL off (RE)ML:
            # edf1 = 2·edf − diag(FF) only; edf2 := edf so logLik.gam/AIC
            # use edf.
            F = A_inv_XtWX
            edf1_per_coef = 2.0 * np.diag(F) - np.einsum("ij,ji->i", F, F)
            self.edf1 = edf1_per_coef
            self.edf2 = edf.copy()
            self.edf1_total = r_sum(edf1_per_coef)
            self.edf2_total = edf_total
            Vc_corr = np.zeros_like(Vp)
        elif n_sp > 0:
            edf2_per_coef, edf1_per_coef, Vc_corr = self._compute_edf12(
                rho_hat,
                fit,
                sigma_squared,
                A_inv,
                A_inv_XtWX,
                edf,
                H_aug,
            )
            self.edf1 = edf1_per_coef
            self.edf2 = edf2_per_coef
            self.edf1_total = r_sum(edf1_per_coef)
            self.edf2_total = r_sum(edf2_per_coef)
        else:
            self.edf1 = edf.copy()
            self.edf2 = edf.copy()
            self.edf1_total = edf_total
            self.edf2_total = edf_total
            Vc_corr = np.zeros_like(Vp)
        if post3 is not None:
            self.Vc = post3["Vc"] if post3["Vc"] is not None else Vp_fit
            edge3 = (self._outer_info or {}).get("edge")
            if edge3 is not None:
                # mgcv's attr(hess, "hess1") / "lsp1" (gam.fit3.r:1708-1710)
                self._hess1_ec = np.asarray(edge3["hess1"], dtype=float)
                self._lsp1_ec = np.asarray(edge3["lsp1"], dtype=float).copy()
        else:
            self.Vc = Vp_fit + Vc_corr

        # edge.correct: recompute the Vc correction at the edge-corrected
        # smoothing parameters (gam.fit3.post.proc's k=2 pass,
        # gam.fit3.r:978-1030). Vb and edf2 keep the fitted-model values
        # (mgcv computes edf2 only at k=1); only Vc is replaced. The k=2
        # prior on Vr is 1e-7, not the k=1 1/10 (gam.fit3.r:1011).
        if (
            post3 is None
            and self._edge_theta1 is not None
            and method in ("REML", "ML")
            and n_sp > 0
            and np.isfinite(sigma_squared)
            and sigma_squared > 0
        ):
            n_work = self._work_dim
            th1 = self._edge_theta1
            rho1 = self._rho_full(th1[:n_work])
            has_phi1 = not self._scale_known_fit
            log_phi1 = (
                float(th1[n_work])
                if (has_phi1 and th1.size > n_work)
                else (self._log_phi_hat or 0.0)
            )
            th_base1 = n_work + (1 if has_phi1 else 0)
            n_th_aug = self._n_theta_aug
            theta_fam_saved = self.family.get_theta().copy() if n_th_aug else None
            try:
                if n_th_aug:
                    self.family.set_theta(th1[th_base1 : th_base1 + n_th_aug])
                fit1 = self._fit_given_rho(rho1)
                include_phi_aug1 = not self._scale_known_fit
                H_aug1 = 0.5 * self._reml_hessian(
                    rho1,
                    log_phi1,
                    fit=fit1,
                    include_log_phi=include_phi_aug1,
                    include_family_theta=n_th_aug > 0,
                )
                T_aug1 = self._T_working((1 if include_phi_aug1 else 0) + n_th_aug)
                if T_aug1 is not None:
                    H_aug1 = T_aug1.T @ H_aug1 @ T_aug1
                H_aug1 = 0.5 * (H_aug1 + H_aug1.T)
                # mgcv's attr(hess,"hess1")/"lsp1" (gam.fit3.r:1708-1710)
                # — sp_vcov's edge branch solves against these.
                self._hess1_ec = H_aug1
                self._lsp1_ec = th1.copy()
                db1 = self._db_drho(rho1, fit1.beta, fit1.A_chol, fit1.A_chol_lower)
                if self._L is not None:
                    db1 = db1 @ self._L
                if n_th_aug > 0:
                    db1 = np.hstack([db1, self._db_dtheta_fam(fit1)])
                    Vr1 = self._compute_Vr(rho1, H_aug1, with_theta=True)
                else:
                    Vr1 = self._compute_Vr(rho1, H_aug1)
                Vc1_1 = db1 @ Vr1 @ db1.T
                Vr_reg1 = self._compute_Vr(rho1, H_aug1, prior_var=1e-7)
                Vc2_1 = self._compute_Vc2(
                    rho1, self._fisher_view(fit1), Vr_reg1, sigma_squared
                )
                self.Vc = Vp_fit + Vc1_1 + Vc2_1
            finally:
                if theta_fam_saved is not None:
                    self.family.set_theta(theta_fam_saved)
        # Vc to the prediction parameterization with Vp: its users (predict,
        # vcov and summary with unconditional = TRUE) pair it with the
        # prediction basis, though estimate.gam leaves it out of G$P
        if G_P is not None:
            self.Vc = r_matprod(r_matprod(G_P, self.Vc), G_Pt)

        # AIC / logLik via mgcv's logLik.gam machinery (mgcv.r:4420):
        #   m$aic = family.aic(y, μ, dev1, wt, n) + 2·sum(edf)         (mgcv.r:1843)
        #   logLik(m) = sum(edf) + sc.p − m$aic/2                       (mgcv.r:4428)
        #   df_for_AIC = min(sum(edf2) + sc.p,  p_coef + sc.p)          (mgcv.r:4431-33)
        #   AIC(m) = -2·logLik(m) + 2·df_for_AIC                        (R's AIC.default)
        # `dev1` is family-specific (Gaussian uses dev directly, the Pearson
        # σ̂² is moment-based for the rest); see Family._aic_dev1.
        sc_p = 0.0 if self._scale_known_fit else 1.0
        # mgcv's dev1 scale (gam.fit3.r:848): REML/ML fits use reml.scale
        # = exp(φ̂) — the optimizer's converged scale — NOT the Fletcher
        # scale.est, which only feeds dev1 when reml.scale is NA (GCV.Cp).
        # Gaussian overrides _aic_dev1 to use dev directly either way.
        aic_scale = (
            float(np.exp(self._log_phi_hat)) if self._log_phi_hat is not None else scale
        )
        if self._scale_known_fit:
            # gam.fit3.r:848's FIRST branch: dev1 = scale·Σwt whenever
            # the scale is known — including a gam(scale=)-fixed
            # gaussian (its dev-based MLE override applies only to the
            # estimated case). Poisson/binomial defaults are the same
            # product as before (scale 1).
            dev1 = float(aic_scale) * float(np.sum(wt))
        else:
            dev1 = self.family._aic_dev1(self.deviance, aic_scale, wt)
        # cbind responses: family$aic gets the trials vector as ``n``
        # (gam.fit3.r:850) — distinct from wt = pw·n when extra prior
        # weights are present.
        n_aic = self._binom_n if self._binom_n is not None else n
        if post3 is not None:
            # gam(): gam.fit3's aic plus 2 sum(edf) (mgcv.r:1843)
            mgcv_aic = float(fit3["aic"]) + 2.0 * edf_total
        elif am is not None:
            mgcv_aic = float(am["aic"])
        else:
            family_aic = float(self.family.aic(y, fit.mu, dev1, wt, n_aic))
            mgcv_aic = family_aic + 2.0 * edf_total  # mgcv's m$aic
        logLik = sc_p + edf_total - 0.5 * mgcv_aic  # mgcv's logLik value
        # mgcv leaves edf2 NULL on the GCV/UBRE/GACV path (gam.fit3.post.proc
        # gates on reml.scale), so logLik.gam's df falls back to edf there;
        # hea's GCV/GACV edf2 attribute stays as a best-effort extra but must
        # not leak into AIC/BIC. The Pearson-Laplace criteria (P-REML/P-ML)
        # DO get a Vc/edf2 (reml.scale non-NA), so they use edf2 like REML/ML
        # (logLik.gam: sum(edf2) whenever edf2 is non-NULL, mgcv.r:4431).
        df_base = (
            self.edf2_total if method in ("REML", "ML", "P-REML", "P-ML") else edf_total
        )
        df_for_aic = min(df_base + sc_p, float(p) + sc_p)  # capped at np
        if self._family_mgcv_extended:
            df_for_aic += float(getattr(self.family, "n_theta", 0) or 0)
        self.loglike = float(logLik)
        self.logLik = self.loglike  # alias (mgcv-style name)
        self.npar = float(df_for_aic)
        self.AIC = -2.0 * logLik + 2.0 * df_for_aic
        self.BIC = -2.0 * logLik + float(np.log(n)) * df_for_aic
        self._mgcv_aic = float(mgcv_aic)  # mgcv's m$aic (different from AIC!)

        if post3 is not None:
            # gam.outer's gcv.ubre: newton's final score (mgcv.r:1688); hea
            # keeps twice the (RE)ML score
            # the final fit carries the score when no newton ran
            score3 = float(
                fit3["score"] if "score" in fit3 else self._outer_info["score"]
            )
            if not self._is_laplace:
                self.GCV_score = score3
            elif self._reml_ind == 1.0:
                self.REML_criterion = 2.0 * score3
            else:
                self.ML_criterion = 2.0 * score3
        elif self._is_laplace:
            # `_reml` returns -2·V_R (REML/P-REML) or -2·V_ML (ML/P-ML);
            # `summary()`'s `/2` recovers mgcv's `-REML`/`-ML` display value.
            # P-REML/P-ML always use the Pearson-Laplace scale φ = P/(n−Mp)
            # at the converged fit (the criterion's own scale, gam.fit3.r:641),
            # regardless of how ρ̂ was found. Plain REML/ML: known-scale fits
            # substitute log φ = log(scale); estimated-scale fits read the
            # outer-optimizer's (or sp= profile-out) log φ̂.
            if self._pearson_scale_criterion:
                log_phi_hat = float(np.log(max(self._phi_pearson(fit), 1e-300)))
            elif n_sp > 0:
                log_phi_hat = (
                    self._log_phi_hat
                    if self._log_phi_hat is not None
                    else float(np.log(self._scale_fixed_value))
                )
            elif self._scale_known_fit:
                log_phi_hat = float(np.log(self._scale_fixed_value))
            else:
                Dp = fit.dev + fit.pen
                denom = (
                    (float(n) - float(self._Mp)) if self._reml_ind == 1.0 else float(n)
                )
                log_phi_hat = float(np.log(Dp / denom))
            score = float(self._reml(rho_hat, log_phi_hat, fit=fit))
            if self._reml_ind == 1.0:
                self.REML_criterion = score
            else:
                self.ML_criterion = score
        elif self.method == "GACV.Cp" and not self._scale_known_fit:
            # GACV.Cp (scale estimated): the optimized GACV score
            # (gam.fit3.r:751). Stored in the GCV_score slot (mgcv's shared
            # `gcv.ubre`). Scale-known GACV.Cp falls through to UBRE below.
            self.GCV_score = float(self._gacv(rho_hat, fit=fit))
        elif am is not None:
            self.GCV_score = float(am["gcv_ubre"])
        else:
            self.GCV_score = float(self._gcv(rho_hat, fit=fit))

        self.vcomp = self._compute_vcomp()

        _fw_now = self._fisher_w if self._fisher_w is not None else np.ones(n)
        if post3 is not None:
            # gdi1's rank estimate (gam.fit3.r:866)
            self.rank = int(fit3["rank"])
        elif am is not None:
            # am.fit's rank: magic's at convergence (mgcv.r:2652).
            self.rank = int(am["rank"])
        elif _fw_now.shape == w0.shape and np.array_equal(_fw_now, w0):
            self.rank = self.p
        else:
            self.rank = self._estimate_rank()

    def _block_predict_mat(
        self, block, grid_df, *, apply_by: bool = True
    ) -> np.ndarray:
        """Block basis at grid points, with the identifiability drop
        applied (predict-time bases rebuild the full columns; the fitted
        coefficients live on the reduced ones).
        plot-time convention (plots.r:933); see
        """
        B = np.asarray(block.spec.predict_mat(grid_df, apply_by=apply_by), dtype=float)
        if self._block_keep is not None:
            i = next(j for j, b in enumerate(self._blocks) if b is block)
            B = B[:, self._block_keep[i]]
        return B

    def _build_S_lambda(self, rho: np.ndarray) -> np.ndarray:
        """Assemble the full p×p penalty matrix Sλ at log-smoothing-params ρ."""
        return _s_lambda(self._slots, self.p, rho, H_fixed=self._h_fixed_fit())

    def _rho_full(self, theta_sp: np.ndarray) -> np.ndarray:
        """Working log-sp θ → per-penalty log-sp ρ = L·θ + lsp0 (mgcv's
        ``lsp = L %*% lsp_working + lsp0``). Identity when no smooths
        share an ``id`` and no sp entry is fixed; lsp0 carries the
        folded-out fixed log-sp's (mgcv.r:1513-1538)."""
        if self._L is None:
            rho = theta_sp
        else:
            rho = r_matprod(self._L, np.reshape(theta_sp, (-1, 1)))[:, 0]
        if self._lsp0 is not None:
            rho = rho + self._lsp0
        return rho

    def _T_working(self, n_extra: int) -> np.ndarray | None:
        """``T = blockdiag(L, I_extra)`` — the Jacobian ∂(ρ, extras)/∂(θ,
        extras) used to chain criterion derivatives to working space:
        ``g_θ = T'·g_ρ``, ``H_θ = T'·H_ρ·T`` (mgcv's newton applies the
        same ``L`` contraction, gam.fit3.r:1335-1340). ``None`` ⇔ identity.
        """
        if self._L is None:
            return None
        n_slots, n_work = self._L.shape
        T = np.zeros((n_slots + n_extra, n_work + n_extra))
        T[:n_slots, :n_work] = self._L
        if n_extra > 0:
            T[n_slots:, n_work:] = np.eye(n_extra)
        return T

    def _initial_sp_rho(self) -> np.ndarray:
        """mgcv's ``initial.spg`` seed for log-smoothing-params
        (mgcv.r:4528-4624) — *every* outer method starts here
        (estimate.gam mgcv.r:1998: ``lsp <- lsp2``, REML/ML included).
        ``mean(ldxx/(ldxx+ldss))`` to ~0.4 (mgcv.r:4666-4670). Returns
        """
        w = self._init_fisher_w(self._y_arr, X=self._X_full)
        Xw = self._X_full * np.sqrt(np.maximum(w, 0.0))[:, None]
        def_sp = _initial_sp(Xw, self._slots)
        return np.log(np.maximum(def_sp, 1e-300))

    def _offset_only_null_deviance(self, y: np.ndarray, wt: np.ndarray) -> float:
        """Deviance of ``glm(y ~ offset(off), family, weights)`` — the
        intercept-only model refit *with* the offset, which is what mgcv
        reports as ``null.deviance`` for intercept+offset models
        (estimate.gam, mgcv.r:2072-2075): R's ``glm.fit`` on a column of
        ones."""
        from ..R.glm_fit import glm_fit

        return glm_fit(
            np.ones((y.size, 1)),
            y,
            family=self.family,
            weights=wt,
            offset=self._offset,
        )["deviance"]

    def _fit3_eligible(self, sp, method) -> bool:
        """Whether the fit goes through the gam.fit3 port
        (``hea.models._fit3``): an ordinary exponential family, the newton
        optimizer (or no free smoothing parameter), and not the Gaussian GCV
        fit ``am.fit`` makes. Known before the design's rank is checked: such
        a fit keeps every column, as mgcv's does, and gdi1's rank detection
        zeroes what is not identifiable."""
        if self._family_mgcv_extended:
            # gam.fit4, which gam.fit3 hands an extended family to
            # (gam.fit3.r:106), under newton, nlm, optim or efs
            return not (
                (sp is not None and self._fixed_lsp0 is None)
                or getattr(self.family, "is_general", False)
                or method not in ("REML", "ML")
                or not (
                    tuple(self.optimizer)[:1] == ("efs",)
                    or tuple(self.optimizer)[:2] in _OUTER_FIT3
                )
            )
        return not (
            (sp is not None and self._fixed_lsp0 is None)
            or self.family.n_theta > 0
            or not (
                tuple(self.optimizer)[:1] == ("efs",)
                or tuple(self.optimizer)[:2] in _OUTER_FIT3
            )
            or method not in ("REML", "ML", "P-REML", "P-ML", "GCV.Cp", "GACV.Cp")
            or (method == "GCV.Cp" and self._use_am())
        )

    def _fit3_args(self, sp, method) -> dict | None:
        """gam.outer's fixed arguments to newton's gam.fit3 calls
        (mgcv.r:1678-1682) when the fit goes through the gam.fit3 port
        (:meth:`_fit3_eligible`, with mgcv's penalty roots ``UrS`` built);
        ``None`` leaves it to the other fitters."""
        if (
            not self._fit3_eligible(sp, method)
            or (self._UrS is None and self._slots)
            or self._keep_cols is not None
        ):
            return None
        # estimate.gam's scale (mgcv.r:1946-1971): the known value, else the
        # user's for (RE)ML and -1 for GCV/GACV; gam.fit3's PIRLS
        # convergence test reads its absolute value
        if self._scale_known_fit:
            scale = self._scale_fixed_value
        elif self._family_mgcv_extended:
            scale = -1.0
        elif method in ("GCV.Cp", "GACV.Cp"):
            scale = self._scale_arg if self._scale_arg != 0 else -1.0
        else:
            scale = self._scale_arg
        if method in ("GCV.Cp", "GACV.Cp"):
            if scale > 0:
                score_type = "UBRE"
            else:
                score_type = "GCV" if method == "GCV.Cp" else "GACV"
        else:
            score_type = method
        Y, Z, Eb = _total_penalty_space(self._slots, self.p, self._H_fixed)
        ctrl = self._control or _GAM_CONTROL_DEFAULTS
        X = np.asfortranarray(self._X_full)
        return {
            "X": X,
            "x_finite": r_matprod_safe(X),
            "cache": {},
            "y": self._y_arr,
            "Eb": Eb,
            "UrS": self._UrS if self._slots else [],
            "U1": np.hstack([Y, Z]),
            "Mp": Z.shape[1],
            "weights": self._wt,
            "offset": self._offset,
            "null_coef": self._resolve_null_coef(),
            "binom_n": self._binom_n,
            "n_true": -1.0,
            "scale": scale,
            "score_type": score_type,
            "sname": "REML"
            if score_type in ("REML", "ML", "P-REML", "P-ML")
            else score_type,
            "gamma": self._gamma,
            "epsilon": ctrl["epsilon"],
            "maxit": ctrl["maxit"],
            "scale_est": ctrl["scale_est"],
            "start": self._pirls_start,
            # gam(mustart=, etastart=) reach newton through ``...``: mustart
            # seeds its first gam.fit3 call, etastart every call
            # (gam.fit3.r:1294, 1360)
            "mustart": self._pirls_mustart,
            "etastart": self._pirls_etastart,
            # extended families: gam.fit4, the family's estimated
            # parameters first in sp
            "fit4": self._family_mgcv_extended,
            "nth": int(self.family.n_theta) if self._family_mgcv_extended else 0,
            "use_wz": bool(getattr(self.family, "use_wz", False)),
        }

    def _fit3_post_proc(self, fit3: dict, method: str) -> dict:
        """gam.outer's ``gam.fit3.post.proc(G$X, G$L, G$lsp0, G$S, G$off,
        object, gamma)`` (mgcv.r:1735) on newton's last gam.fit3 fit, with
        ``object$sp`` the exp of newton's working log smoothing parameters
        and ``G$L``/``G$lsp0`` carrying the log scale as one more parameter
        when (RE)ML estimates it (mgcv.r:2030-2038)."""
        from ._fit3 import gam_fit3_post_proc

        info = self._outer_info or {}
        L = self._L
        lsp0 = (
            np.zeros(len(self._slots))
            if self._lsp0 is None
            else np.asarray(self._lsp0, dtype=float)
        )
        if self._fixed_lsp0 is not None:
            # every sp fixed: gam.setup's L keeps no columns (mgcv.r:1529)
            L = np.zeros((len(self._slots), 0))
            lsp0 = np.asarray(self._fixed_lsp0, dtype=float)
        if method in ("REML", "ML") and not self._scale_known_fit:
            if L is not None:
                n_r, n_c = L.shape
                La = np.zeros((n_r + 1, n_c + 1))
                La[:n_r, :n_c] = L
                La[n_r, n_c] = 1.0
                L = La
            lsp0 = np.append(lsp0, 0.0)
        # an extended family's estimated parameters lead (mgcv.r:2048-2056)
        nth = int((self._g3 or {}).get("nth", 0))
        if nth:
            if L is not None:
                La = np.zeros((L.shape[0] + nth, L.shape[1] + nth))
                La[:nth, :nth] = np.eye(nth)
                La[nth:, nth:] = L
                L = La
            lsp0 = np.concatenate([np.zeros(nth), lsp0])
        # the model matrix the fit ran on (bam's PIRLS refits each work on
        # their own iteration's R)
        X3 = (self._g3 or {}).get("X")
        return gam_fit3_post_proc(
            self._X_full if X3 is None else X3,
            L,
            lsp0,
            [slot.S for slot in self._slots],
            [slot.col_start for slot in self._slots],
            fit3,
            scale=self._scale_fixed_value,
            scale_estimated=not self._scale_known_fit,
            method=method,
            sp=np.exp(np.asarray(self._outer_theta, dtype=float)),
            hess=info.get("hess"),
            edge=info.get("edge"),
            nth=nth,
        )

    def _null_mean(self) -> float:
        """``mean(y)`` as mgcv's get.null.coef takes it (mgcv.r:1863), after
        the family's ``initialize``: R's integer mean for an integer or
        logical response, unless binomial's ``initialize`` has made it double
        (``y[weights == 0] <- 0``)."""
        y = self.y
        y_arr = self._y_arr
        if self.family.name == "Ordered Categorical":
            # mgcv numbers ocat's classes 1..R, hea 0..R-1
            y_arr = y_arr + 1.0
        integer = isinstance(y, pl.Series) and (
            y.dtype.is_integer() or y.dtype == pl.Boolean
        )
        if integer and self.family.name not in ("binomial", "quasibinomial"):
            return r_mean_int(y_arr)
        return r_mean(y_arr)

    def _resolve_null_coef(self) -> np.ndarray:
        """mgcv ``get.null.coef`` (mgcv.r:1854-1869): the null model's
        coefficients, gam.fit3/gam.fit4's divergence baseline and shrink
        target. ``mean(y)`` linked and projected on the model matrix by
        ``qr.coef(qr(X), etam)`` (R's LINPACK QR), NA coefficients set to 0;
        the offset plays no part. A family with its own ``get_null_coef``
        (gfam, gfam.r:569-587) supplies it instead."""
        if self._null_baseline_cache is None:
            family = self.family
            X = self._X_full
            y = self._y_arr
            fam_hook = getattr(family, "get_null_coef", None)
            if fam_hook is not None:
                nc, _null_scale = fam_hook(X, y, self._wt, self._offset)
            else:
                mum = np.full(self.n, self._null_mean())
                etam = family.link.link(mum)
                nc = r_qr_coef(r_qr(X), etam)
                nc[np.isnan(nc)] = 0.0
            self._null_baseline_cache = (nc,)
        return self._null_baseline_cache[0]

    def _h_fixed_fit(self) -> np.ndarray | None:
        """The min.sp/H= fixed penalty reduced to the fit's kept columns
        (self._H_fixed is built pre-drop at p_orig; the identifiability
        drop removes the same rows/cols as it does from S). Cached."""
        if self._H_fixed is None:
            return None
        cached = getattr(self, "_H_fixed_fit_cache", False)
        if cached is not False:
            return cached
        if self._keep_cols is None:
            Hf = self._H_fixed
        else:
            kc = np.flatnonzero(self._keep_cols)
            Hf = self._H_fixed[np.ix_(kc, kc)]
        self._H_fixed_fit_cache = Hf
        return Hf

    def _fit_given_rho(
        self, rho: np.ndarray, efs_scale: float | None = None
    ) -> _FitState:
        """Penalized IRLS at log-smoothing-params ρ.
        gam.fit3.r:118 the loop weights are Fisher (``α=1``) for canonical
        penalized-deviance gradient check (gam.fit3.r:447-462).
        """
        # Dispatch (gam.fit3.r:106-116): extended families (nb/tw/scat)
        # run gam.fit4's inner loop; ordinary exponential families use the
        # free `_gam_fit3`. General (gamlss) families never reach here.
        # ``efs_scale`` (efsudr only) puts gam.fit4 in EFS mode; gam.fit3's
        # EFS differs from REML only in the score tail, which efsudr
        # evaluates itself, so the flag is extended-family-only.
        if self._family_mgcv_extended:
            fit = _gam_fit4(
                self._X_full,
                self._y_arr,
                rho,
                slots=self._slots,
                UrS=self._UrS,
                reparam_Y=self._reparam_Y,
                keep_cols=self._keep_cols,
                reparam_cache=self._reparam_cache,
                weights=self._wt,
                start=self._pirls_start,
                etastart=self._pirls_etastart,
                mustart=self._pirls_mustart,
                offset=self._offset,
                family=self.family,
                control=self._control,
                null_coef=self._resolve_null_coef(),
                warm_eta=self._pirls_warm_eta,
                pls_lwork=self._pls_lwork,
                efs_scale=efs_scale,
                H_fixed=self._h_fixed_fit(),
            )
            if fit.converged and np.all(np.isfinite(fit.eta)):
                self._pirls_warm_eta = fit.eta
            return fit
        fit = _gam_fit3(
            self._X_full,
            self._y_arr,
            rho,
            slots=self._slots,
            UrS=self._UrS,
            reparam_Y=self._reparam_Y,
            keep_cols=self._keep_cols,
            reparam_cache=self._reparam_cache,
            weights=self._wt,
            start=self._pirls_start,
            etastart=self._pirls_etastart,
            mustart=self._pirls_mustart,
            offset=self._offset,
            family=self.family,
            control=self._control,
            null_coef=self._resolve_null_coef(),
            binom_n=self._binom_n,
            warm_eta=self._pirls_warm_eta,
            scale_fixed_value=self._scale_fixed_value,
            scale_known=self._scale_known_fit,
            pls_lwork=self._pls_lwork,
            H_fixed=self._h_fixed_fit(),
        )
        # Carry the converged predictor as the next score-eval's warm start
        # (mgcv gam.fit3.r:1366) — only on a finite converged fit.
        if fit.converged and np.all(np.isfinite(fit.eta)):
            self._pirls_warm_eta = fit.eta
        return fit

    def _init_fisher_w(self, y: np.ndarray, X: np.ndarray | None = None) -> np.ndarray:
        """Working weights at the family's starting μ̂ — initial.spg's
        ``w = wt·μ'(η₀)²/V(μ₀)`` (mgcv.r:4595-4602), with the
        extended-family deviance-curvature branch ``w = ½·Dmu2·μ'²``
        (``EDmu2`` if any are negative). Shared by the initial.spg seed
        and the pls_fit1-style identifiability check.
        (mgcv.r:4591-4595): mustart wins outright; else start → η =
        """
        family = self.family
        link = family.link
        wt = self._wt
        mustart = (
            family.gam_initialize(y, wt, n=self._binom_n)
            if self._binom_n is not None
            else family.gam_initialize(y, wt)
        )
        mustart_default = mustart
        if self._pirls_mustart is not None:
            mustart = np.asarray(self._pirls_mustart, dtype=float)
        elif self._pirls_start is not None and X is not None:
            mustart = link.linkinv(X @ self._pirls_start)
        elif self._pirls_etastart is not None:
            mustart = link.linkinv(np.asarray(self._pirls_etastart, dtype=float))

        def _w_at(mu0):
            eta0 = link.link(mu0)
            if self._family_mgcv_extended:
                dd = family.Dd(y, mu0, family.get_theta(), wt, level=0)
                mu_eta2 = link.mu_eta(eta0) ** 2
                w_ = 0.5 * np.asarray(dd["Dmu2"], dtype=float) * mu_eta2
                if np.any(w_ < 0):
                    w_ = 0.5 * np.asarray(dd["EDmu2"], dtype=float) * mu_eta2
            else:
                w_ = wt * link.mu_eta(eta0) ** 2 / family.variance(mu0)
            return w_

        with np.errstate(all="ignore"):
            w = _w_at(mustart)
        if mustart is not mustart_default and not np.all(np.isfinite(w)):
            # Invalid USER starting values: the PIRLS shrink loop
            # (gam.fit3.r:286-292) handles recovery for the fit itself;
            # the heuristic initial.spg weights just fall back to the
            # family default instead of NaN-poisoning the seed and the
            # rank check.
            w = _w_at(mustart_default)
        return w

    def _setup_reparam(
        self, slots: list[_PenaltySlot] | None = None, p: int | None = None
    ) -> None:
        """Build mgcv's UrS: an orthonormal basis Y for the range of the
        *balanced* total penalty (totalPenaltySpace, gam.fit3.r:2661 —
        eigenvectors of Σ S_k/‖S_k‖_F above max·eps^0.66) and the
        per-penalty square roots projected into it (mini.roots,
        gam.fit3.r:2689). gam.reparam evaluates log|Sλ|+, det1, det2 in
        that fixed q_r-dim space. ``slots``/``p`` default to the model's
        (callers pass the *pre-drop* versions, mgcv semantics). Leaves
        ``self._UrS = None`` (legacy assembled-eigen path) when there are
        no penalties or when the eigen rank disagrees with the structural
        ``p − Mp`` (shouldn't happen for block-diagonal penalties;
        surfacing it beats silently mixing two rank conventions)."""
        if slots is None:
            slots = self._slots
        if p is None:
            p = self.p
        H_fixed = self._H_fixed
        has_H = H_fixed is not None
        self._UrS = None
        self._reparam_cache = {"fixed_penalty": has_H}
        if not slots and not has_H:
            return
        # totalPenaltySpace's balanced St INCLUDES the fixed penalty
        # H/‖H‖ (mgcv.r:2666-2677), so the range basis Y matches mgcv even
        # though min.sp's H adds no new range directions.
        Y, _Z, _E = _total_penalty_space(slots, p, H_fixed if has_H else None)
        if Y.shape[1] == 0:
            return
        q_r = Y.shape[1]
        if q_r != self._penalty_rank:
            import warnings as _w

            _w.warn(
                f"totalPenaltySpace rank {q_r} != structural penalty rank "
                f"{self._penalty_rank}; falling back to the assembled-eigen "
                f"log|S|+ path",
                stacklevel=2,
            )
            self._reparam_cache = {}
            return
        YT = np.ascontiguousarray(Y.T)
        UrS = []
        for slot in slots:
            a, b = slot.col_start, slot.col_end
            b_root = _mroot(slot.S, rank=_slot_rank(slot))  # mini.roots
            full = np.zeros((p, b_root.shape[1]))
            full[a:b, :] = b_root
            UrS.append(r_matprod(YT, full))
        if has_H:
            # the fixed penalty's root goes LAST (mgcv.r:1928); get_stableS
            # treats the last root as sp≡1 with no derivative.
            UrS.append(r_matprod(YT, _mroot(H_fixed)))
        self._UrS = UrS
        self._reparam_Y = Y

    def _reparam_at(self, rho: np.ndarray) -> dict | None:
        """gam.reparam at ρ (det/det1/det2 of log|Sλ|+ on the fixed total-
        penalty range space), cached for the repeated calls within one
        outer-Newton evaluation (criterion, gradient, Hessian all hit the
        same ρ). None ⇔ reparam basis unavailable (see _setup_reparam)."""
        return _reparam_eval(self._UrS, self._reparam_cache, rho)

    def _penalty_root(self, rho: np.ndarray) -> np.ndarray:
        """Square root E (e × p) of the assembled penalty, ``E'E = Sλ``,
        for the augmented least-squares fit (mgcv's ``Sr``).
        with ``Sr = [rp$E | 0]`` (gam.fit3.r:162-181); since
        """
        return _penalty_root_of(
            self._slots,
            self.p,
            self._UrS,
            self._reparam_Y,
            self._keep_cols,
            self._reparam_cache,
            rho,
        )

    def _log_det_S_pos(self, rho):
        """Shim → free `_log_det_S_pos`."""
        return _log_det_S_pos(
            rho, penalty_rank=self._penalty_rank, slots=self._slots, p=self.p
        )

    def _ml_logdet_adj(self, fit):
        """Shim → free `_ml_logdet_adj` (mgcv gdi1/gdi2 derivative block)."""
        return _ml_logdet_adj(fit, self._Mp)

    def _reml(self, rho, log_phi=0.0, fit=None):
        """Shim → free `_reml`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _reml(
            rho,
            log_phi,
            fit,
            Mp=self._Mp,
            wt=self._wt,
            y=self._y_arr,
            binom_n=self._binom_n,
            gamma=self._gamma,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            use_ml_proj=self._use_ml_proj,
            pearson_scale_criterion=self._pearson_scale_criterion,
            reml_ind=self._reml_ind,
            penalty_rank=self._penalty_rank,
            slots=self._slots,
            p=self.p,
            UrS=self._UrS,
            reparam_cache=self._reparam_cache,
        )

    def _profile_log_phi_fixed_sp(self, fit, log_phi0):
        """Shim → free `_profile_log_phi_fixed_sp` (mgcv gdi1/gdi2 derivative block)."""
        return _profile_log_phi_fixed_sp(
            fit,
            log_phi0,
            self._Mp,
            self._gamma,
            self._wt,
            self._y_arr,
            self.family,
            self._reml_ind,
        )

    def _reml_grad(
        self,
        rho,
        log_phi=0.0,
        fit=None,
        include_log_phi=False,
        include_family_theta=False,
    ):
        """Shim → free `_reml_grad`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        dw_deta = self._dw_deta(fit)
        return _reml_grad(
            rho,
            log_phi,
            fit,
            include_log_phi,
            include_family_theta,
            Mp=self._Mp,
            X=self._X_full,
            gamma=self._gamma,
            slots=self._slots,
            wt=self._wt,
            y=self._y_arr,
            family=self.family,
            pearson_scale_criterion=self._pearson_scale_criterion,
            reml_ind=self._reml_ind,
            use_ml_proj=self._use_ml_proj,
            p=self.p,
            family_mgcv_extended=self._family_mgcv_extended,
            penalty_rank=self._penalty_rank,
            UrS=self._UrS,
            reparam_cache=self._reparam_cache,
            dw_deta=dw_deta,
        )

    def _dW_dtheta_total(self, fit, dd1=None):
        """Shim → free `_dW_dtheta_total`."""
        return _dW_dtheta_total(
            fit,
            dd1,
            X=self._X_full,
            family=self.family,
            y=self._y_arr,
            wt=self._wt,
            family_mgcv_extended=self._family_mgcv_extended,
        )

    def _dlog_det_H_dtheta(self, fit, dd1=None):
        """Shim → free `_dlog_det_H_dtheta`."""
        return _dlog_det_H_dtheta(
            fit,
            dd1,
            X=self._X_full,
            family=self.family,
            y=self._y_arr,
            wt=self._wt,
            family_mgcv_extended=self._family_mgcv_extended,
        )

    def _reml_hessian(
        self,
        rho,
        log_phi=0.0,
        fit=None,
        include_log_phi=False,
        include_family_theta=False,
    ):
        """Shim → free `_reml_hessian`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        dw_deta = self._dw_deta(fit)
        d2w_deta2 = self._d2w_deta2(fit)
        return _reml_hessian(
            rho,
            log_phi,
            fit,
            include_log_phi,
            include_family_theta,
            X=self._X_full,
            gamma=self._gamma,
            slots=self._slots,
            wt=self._wt,
            y=self._y_arr,
            family=self.family,
            p=self.p,
            pearson_scale_criterion=self._pearson_scale_criterion,
            use_ml_proj=self._use_ml_proj,
            penalty_rank=self._penalty_rank,
            family_mgcv_extended=self._family_mgcv_extended,
            Mp=self._Mp,
            UrS=self._UrS,
            reparam_cache=self._reparam_cache,
            dw_deta=dw_deta,
            d2w_deta2=d2w_deta2,
        )

    def _init_general(
        self,
        formulas,
        data,
        *,
        method,
        sp,
        family,
        offset,
        weights,
        gamma,
        select,
        knots,
        xt=None,
        control=None,
        start=None,
        optimizer=("outer", "newton"),
        in_out=None,
        summary_data=None,
    ):
        """estimate.gam's general-family glue (mgcv.r:1893-1924,
        1984-2005, 2060-2092): multi-formula design → Sl.setup +
        initial repara → initial.spg seed → outer Newton over the
        gam.fit5 REML closure → final deriv-2 fit. The post-fit
        surface (gam.fit5.post.proc: Vp/edf/summary/predict/plot) is not
        built here — only fitting attributes are populated.

        ``method`` is coerced to REML like mgcv (mgcv.r:1894-1898,
        silently); ``sp=`` takes the working-length vector and fixes
        every sp (all-or-nothing — the single-formula mixed-sp fold
        hasn't been extended here); ``control=`` supplies the efs and
        newton knobs. ``edge_correct`` runs mgcv's newton walk
        (gam.fit3.r:1669) plus gam.fit5.post.proc's k=2 Vc pass
        (gam.fit4.r:1650-1663) — newton-optimizer fits only, exactly
        like mgcv (bfgs/efs never receive edge.correct).
        """
        self._control = gam_control(**(control or {}))
        if offset is not None:
            raise NotImplementedError(
                "constructor offset= is not supported for formula-list "
                "gam; put offset(...) atoms in the per-LP formulas."
            )
        if not (np.isfinite(gamma) and gamma > 0):
            raise ValueError(f"gamma must be a positive finite number, got {gamma!r}")
        if knots is not None and not isinstance(knots, dict):
            raise TypeError(
                "knots must be a dict mapping covariate name -> knot "
                "sequence (mgcv's knots=list(...)), or None"
            )
        if len(formulas) != family.n_lp:
            raise ValueError(
                f"family {family!r} expects {family.n_lp} linear "
                f"predictors; got {len(formulas)} formulas."
            )
        # general families coerce the method to REML (mgcv.r:1894-1898)
        self.method = "REML"
        self.family = family
        self.formula = list(formulas)
        self.knots = knots
        self.xt = xt
        self._select = bool(select)
        self._gamma = float(gamma)
        # threads into the outer newton like mgcv's gam.outer
        # (mgcv.r:1682) — the bfgs/efs branches never see it.
        self._edge_correct = self._control["edge_correct"]
        self._edge_theta1 = None

        md = _prepare_multi_design(
            list(formulas),
            data,
            knots,
            select,
            xt=xt,
            id_links_bases=self._control["idLinksBases"],
            allow_single=(family.n_lp == 1),
            matrix_response=getattr(family, "matrix_response", False),
            cbind_response=getattr(family, "cbind_response", False),
        )
        # families with parameters beyond the linear-predictor coefs (mvn's
        # Choleski-factor params) append unpenalized "dummy" columns to the
        # design — mgcv's preinitialize (mvam.r:92-131). They sit in NO
        # linear predictor and carry no penalty; the family's ll reads them
        # as the trailing coefs.
        self._n_extra_coef = int(getattr(family, "n_extra_coef", 0) or 0)
        if self._n_extra_coef:
            md = _append_extra_params(md, self._n_extra_coef)
        self._init_general_from_md(
            md,
            data,
            family=family,
            sp=sp,
            method=method,
            weights=weights,
            start=start,
            optimizer=optimizer,
            in_out=in_out,
            summary_data=summary_data,
        )

    def _init_general_from_md(
        self,
        md,
        data,
        *,
        family,
        sp,
        method,
        weights,
        start,
        optimizer=("outer", "newton"),
        in_out=None,
        summary_data=None,
    ):
        """The design-agnostic remainder of :meth:`_init_general`: from a
        built multi-LP design bundle ``md`` (dense ``_MultiDesign``, or
        bam's compressed variant whose ``X`` is a ``family.DiscreteX``)
        through Sl.setup/initial-repara, smoothness selection, the final
        gam.fit5 and the whole post-fit surface. Every step below is
        p-space or reaches the design through ``family.ll``/
        ``initialize_coef``/``_gam_fit5``, which dispatch on DiscreteX —
        the one dense-only step (the initial repara of X's columns) is
        deferred to gam.fit5's boundary transforms on the discrete rail.
        Callers must have set ``self.family``/``formula``/``knots``/
        ``_select``/``_gamma``/``_control``/``_n_extra_coef`` first.
        ``summary_data`` is the data as given, for ``var_summary``, when
        ``data`` is already the model frame."""
        self._drop_intercept_col = None
        if getattr(family, "drop_intercept", False):
            # cox.ph drops the intercept (drop.intercept=TRUE, coxph.r:355):
            # the partial likelihood is invariant to a constant shift of η
            # (the baseline hazard absorbs it), so the intercept is
            # unidentified and removed from the design. Remember its column
            # so predict's newdata design drops the same one.
            if "(Intercept)" in md.column_names:
                self._drop_intercept_col = md.column_names.index("(Intercept)")
            md = _drop_general_intercept(md)
        y = np.asarray(md.y, dtype=float)
        n = md.n
        self.n = n
        self.p = md.p
        # Materialize smooth-arg expressions (e.g. ``s(sqrt(protime))``)
        # into ``self.data`` so plot_smooth / partial-residual lookups
        # find the transformed covariate column, matching the single-
        # formula path (gam.py:1104). Each LP carries its own map.
        from ..formula import (
            _apply_smooth_arg_exprs as _asae,
        )
        from ..formula import (
            _smooth_arg_expr_map as _saem,
        )

        _expr_map: dict = {}
        for _lp in md.lps:
            _expr_map.update(_saem(_lp.expanded))
        forms = self.formula if isinstance(self.formula, list) else [self.formula]
        _vs_names, _vs_para = _summary_vars(
            [_lp.expanded for _lp in md.lps], [parse(f).lhs for f in forms[1:]]
        )
        self.var_summary = _variable_summary(
            normalize_data(data if summary_data is None else summary_data),
            _vs_names,
            _vs_para,
        )
        self.data = _asae(data, _expr_map) if _expr_map else data
        if weights is None:
            self._wt = np.ones(n)
        else:
            wt_prior = np.asarray(weights, dtype=float).flatten()
            if wt_prior.shape != (n,):
                raise ValueError(f"weights must have length {n}, got {wt_prior.shape}")
            if not np.all(np.isfinite(wt_prior)):
                raise ValueError("missing or non-finite values in weights")
            if np.any(wt_prior < 0):
                raise ValueError("negative weights not allowed")
            self._wt = wt_prior
        self.prior_weights = self._wt
        self._y_arr = y

        self._md = md
        self._slots = md.slots
        self._L = md.L
        sl = _sl_setup(md.slots, md.p)
        self._sl = sl
        X_irp = (
            md.X
            if isinstance(md.X, _DiscreteX)
            else _sl_initial_repara(sl, md.X, both_sides=False)
        )
        # mgcv mvn preinitialize's coefficient seeding (mvam.r:115-125):
        # per-LP magic GCV fits store family$ibeta once; initialize_coef
        # then returns it on every later call (gam.fit5 and initial.spg
        # alike — mgcv's initialize expression, mvam.r:152-155). mgcv
        # reparas G$X (mgcv.r:1902) BEFORE preinitialize runs (:1985), so
        # the seed fit pairs the INITIAL-REPARA'D X with the ORIGINAL
        # G$S penalties — mgcv's own mixed gauge, mirrored exactly; the
        # resulting ibeta is in the irp gauge gam.fit5 consumes.
        pre_g = getattr(family, "preinitialize_general", None)
        x_attr = None
        if pre_g is not None:
            x_attr = pre_g(y=y, X=X_irp, lpi=md.lpi, slots=md.slots)
        # a general family's preinitialize may reorder the rows: cox.ph's
        # sorts y, X, w and the offset into decreasing time (coxph.r:31-45),
        # so initial.spg and every gam.fit5 run on that order; the fit's
        # per-row results go back to data order below, as its postproc puts
        # them (coxph.r:63-71)
        row_order = getattr(family, "fit_row_order", None)
        fit_order = (
            None if row_order is None or isinstance(X_irp, _DiscreteX) else row_order(y)
        )
        if fit_order is None:
            y_fit, X_fit, wt_fit, off_fit = y, X_irp, self._wt, md.offsets
        else:
            y_fit = y[fit_order]
            X_fit = np.asarray(X_irp)[fit_order]
            wt_fit = np.asarray(self._wt, dtype=float)[fit_order]
            off_fit = [
                None
                if o is None
                else np.broadcast_to(np.asarray(o, dtype=float), (y.shape[0],))[
                    fit_order
                ]
                for o in md.offsets
            ]

        # G$Mp: total-penalty null-space dimension (mgcv.r:1924) —
        # computed structurally (≡ ncol(totalPenaltySpace$Z), verified).
        Mp = sum(md.nsdf)
        for b, (a, bc) in zip(md.blocks, md.block_col_ranges):
            k = bc - a
            if not b.S:
                Mp += k
                continue
            Mp += k - _sym_rank(
                np.sum([np.asarray(s_, dtype=float) for s_ in b.S], axis=0)
            )
        self._Mp = Mp
        self._penalty_rank = md.p - Mp

        # user start= (mgcv.r:1903): the coefficient vector enters the
        # fitting basis through the forward initial repara
        # (both.sides=FALSE — the vector/coefficient transform).
        start_irp = None
        if start is not None:
            start_arr = np.asarray(start, dtype=float).reshape(-1)
            if start_arr.shape != (md.p,):
                raise ValueError(
                    f"start must have length {md.p} (the stacked "
                    f"coefficient vector), got {start_arr.shape}"
                )
            start_irp = _sl_initial_repara(sl, start_arr, both_sides=False)

        # epsilon/maxit are gam.control's own values. Each caller applies
        # the cap its mgcv counterpart applies: newton/bfgs (and the edge
        # refit) use min(epsilon, conv.tol/100), gam.fit3.r:1308/1797,
        # while efsud and the fixed-sp fit use epsilon as given.
        self._g5 = {
            "X": X_fit,
            "y": y_fit,
            "sl": sl,
            "lpi": md.lpi,
            "offsets": off_fit,
            "Mp": Mp,
            "weights": wt_fit,
            "start": start_irp,
            "gamma": self._gamma,
            "epsilon": float(self._control["epsilon"]),
            "maxit": int(self._control["maxit"]),
            "x_attr": x_attr,
        }

        # mgcv's estimate.gam general-family branch (mgcv.r:1984+): bundle
        # the general slice of G and run smoothness selection + the final
        # gam.fit5, then assign the returned state onto self.
        seed_start = start_irp
        if start is not None and isinstance(md.X, _DiscreteX):
            seed_start = np.asarray(start, dtype=float).reshape(-1)
        gg = _GGeneral(
            n_work=self._work_dim,
            Mp=Mp,
            wt=wt_fit,
            family=family,
            control=self._control,
            gamma=self._gamma,
            X=X_fit,
            y=y_fit,
            sl=sl,
            md_L=md.L,
            lpi=md.lpi,
            offsets=off_fit,
            p=md.p,
            slots=md.slots,
            g5=self._g5,
            optimizer=optimizer,
            seed_start=seed_start,
        )
        _res = estimate_gam(
            None,
            sp,
            method,
            rho_full=self._rho_full,
            outer_newton=self._outer_newton,
            outer_bfgs=self._outer_bfgs,
            general=gg,
            get_outer_info=lambda: self._outer_info,
            in_out=in_out,
        )
        fit = _res["fit"]
        self._fit5 = fit
        self._rho_hat = _res["rho_hat"]
        self.sp = _res["sp"]
        self.full_sp = np.exp(np.asarray(_res["rho_hat"], dtype=float))
        self._outer_info = _res["outer_info"]
        self.outer_info = _res["outer_info"]
        self.REML_criterion = _res["REML_criterion"]
        self.converged = _res["converged"]

        from ..R import NamedVector

        coefs = _sl_initial_repara(sl, fit["coefficients"], inverse=True)
        self._beta = coefs
        names = list(md.column_names)
        self.column_names = names
        self.coef = NamedVector(names, coefs)
        self.coefficients = self.coef
        self.bhat = _row_frame(coefs, names)
        self.lpi = [np.asarray(ix, dtype=int) for ix in md.lpi]
        fitted_values = np.asarray(fit["fitted_values"])  # (n, n_lp)
        linear_predictors = np.asarray(fit["linear_predictors"])
        if fit_order is not None:
            fitted_values = np.empty_like(fitted_values)
            fitted_values[fit_order] = fit["fitted_values"]
            linear_predictors = np.empty_like(linear_predictors)
            linear_predictors[fit_order] = fit["linear_predictors"]
        self.fitted_values = fitted_values
        self.fitted = self.fitted_values
        self.linear_predictors = linear_predictors
        self.rank = fit["rank"]
        self.scale = 1.0
        self.sigma_squared = 1.0
        # mgcv runs the family postproc on the converged fit
        # (estimate.gam, mgcv.r:2092-2098): family-specific deviance /
        # null-deviance and, for families whose fitted matrix needs a
        # final transform, an in-place `fitted.values` rewrite (gammals
        # exponentiates its log-mean column, gamlss.r:2739). hea returns
        # that as an optional `fitted` key, applied BEFORE residuals so
        # residuals_of/qq see the same matrix mgcv does. r² is skipped
        # (no.r.sq); null_deviance exists only when postproc supplies it.
        # families whose postproc/predict need the design (cox.ph forms
        # the baseline-hazard `a` vectors, absent from the 6-arg postproc
        # signature) get it via an optional context hook, set on the
        # ORIGINAL-basis design + coefficients before postproc runs; a hook
        # that declares `X_fit` also gets the design the fit used and the
        # inverse initial repara, which mgcv's general-family postproc
        # applies to G$X (mgcv.r:2087-2089).
        ctx_hook = getattr(family, "set_fit_context", None)
        if ctx_hook is not None:
            import inspect

            ctx_kw = {}
            if "X_fit" in inspect.signature(ctx_hook).parameters:
                ctx_kw["X_fit"] = None if isinstance(X_irp, _DiscreteX) else X_irp
                ctx_kw["unrepara"] = lambda A: _sl_initial_repara(
                    sl, A, inverse=True, both_sides=False, cov=False
                )
            ctx_hook(X=md.X, coef=coefs, offset=md.offsets[0], **ctx_kw)
        pp = family.postproc(
            y,
            prior_weights=self._wt,
            fitted=fitted_values,
            linear_predictors=linear_predictors,
            offset=md.offsets,
            intercept=True,
        )
        fitted_override = pp.pop("fitted", None)
        if fitted_override is not None:
            self.fitted_values = np.asarray(fitted_override, dtype=float)
            self.fitted = self.fitted_values
        self._postproc = pp
        self.residuals = family.residuals(
            y, self.fitted_values, **self._family_residuals_kw()
        )
        self.deviance = (
            float(pp["deviance"])
            if pp.get("deviance") is not None
            else r_sum(np.asarray(self.residuals, dtype=float) ** 2)
        )
        self.null_deviance = (
            float(pp["null_deviance"])
            if pp.get("null_deviance") is not None
            else float("nan")
        )
        self.r_squared = float("nan")
        self.r_squared_adjusted = float("nan")
        self.deviance_explained = (
            (self.null_deviance - self.deviance) / self.null_deviance
            if np.isfinite(self.null_deviance) and self.null_deviance != 0
            else float("nan")
        )
        # summary/anova plumbing: blocks + ranges for the smooth table,
        # per-LP parametric indices for the p.table (mgcv.r:3907-3912).
        self._blocks = md.blocks
        self._block_col_ranges = md.block_col_ranges
        if sum(md.nsdf) > 0:
            self._param_idx = np.concatenate(
                [np.arange(ps, ps + nd) for ps, nd in zip(md.pstart, md.nsdf) if nd > 0]
            ).astype(int)
        else:
            self._param_idx = np.zeros(0, dtype=int)
        self.parametric_columns = [names[i] for i in self._param_idx]

        mv = self._fit5_post_proc(fit)
        self.Vp = mv["Vp"]
        self.Ve = mv["Ve"]
        self.Vc = mv["Vc"]
        # estimate.gam (mgcv.r:2102-2105), after the family's postproc ran on
        # the fit parameterization: G$P takes the coefficients and Vp, Ve to
        # the prediction one; Vc goes with them, as its users (predict, vcov
        # and summary with unconditional = TRUE) pair it with those. A
        # discrete fit sets its smooths up with modCon = 2 and, like bam's
        # discrete fREML, has no estimate.gam step.
        P = None if isinstance(md.X, _DiscreteX) else _multi_design_P(md)
        if P is not None:
            Pt = np.ascontiguousarray(P.T)
            coefs = r_matprod(P, np.asarray(coefs, dtype=float).reshape(-1, 1))[:, 0]
            self._beta = coefs
            self.coef = NamedVector(names, coefs)
            self.coefficients = self.coef
            self.bhat = _row_frame(coefs, names)
            self.Vp = r_matprod(r_matprod(P, self.Vp), Pt)
            self.Ve = r_matprod(r_matprod(P, self.Ve), Pt)
            if self.Vc is not None:
                self.Vc = r_matprod(r_matprod(P, self.Vc), Pt)
        self._V_sp = mv["V_sp"]
        self._R_fit5 = mv["R"]
        self.edf = mv["edf"]
        self.edf1 = mv["edf1"]
        self.edf2 = mv["edf2"]
        self.edf_total = r_sum(self.edf)
        self.edf1_total = r_sum(self.edf1)
        self.edf2_total = r_sum(self.edf2)
        se = np.sqrt(np.maximum(np.diag(self.Vp), 0.0))
        self._beta_report = coefs
        self.se_bhat = _row_frame(se, names)
        self.df_residuals = float(n) - self.edf_total
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stats = np.divide(
                coefs, se, out=np.full_like(coefs, np.nan), where=se > 0
            )
        self.t_values = _row_frame(t_stats, names)
        self.p_values = _row_frame(
            2 * _nmath.pnorm5_vec(np.abs(t_stats), lower_tail=False), names
        )
        # mgcv's m$aic = fit5's −2l + 2Σedf (mgcv.r:1843); AIC()'s df is
        # Σedf2 capped at #coef (logLik.gam; sc.p = 0 — scale fixed).
        mgcv_aic = fit["aic"] + 2.0 * self.edf_total
        log_lik = self.edf_total - 0.5 * mgcv_aic  # = fit l
        df_for_aic = min(self.edf2_total, float(self.p))
        self.loglike = float(log_lik)
        self.logLik = self.loglike
        self.npar = float(df_for_aic)
        self.AIC = -2.0 * log_lik + 2.0 * df_for_aic
        self.BIC = -2.0 * log_lik + float(np.log(n)) * df_for_aic
        self._mgcv_aic = float(mgcv_aic)
        self.sigma = 1.0
        self._H_aug = (
            np.asarray(self._outer_info["hess"], dtype=float)
            if self._outer_info.get("hess") is not None
            and np.size(self._outer_info.get("hess")) > 0
            else None
        )
        self.vcomp = self._compute_vcomp()

    def _fit5_post_proc(self, fit: dict) -> dict:
        """mgcv ``gam.fit5.post.proc`` (gam.fit4.r:1571-1719, the
        edge.correct=FALSE path).
        """
        sl = self._sl
        lbb = -np.asarray(fit["lbb"], dtype=float)
        p = lbb.shape[0]
        D = np.asarray(fit["D"], dtype=float)
        L_fac = fit["L"]
        piv = fit["piv"]
        ipiv = fit["ipiv"]

        # pre-condition lbb before testing rank (gam.fit4.r:1597)
        lbb_pre = D[:, None] * (D[:, None] * lbb).T
        R_f, piv_R, rank_R = _pivoted_chol(lbb_pre)
        if rank_R < p:
            tol, dtol = 0.0, 1e-7
            ev, V = _r_eigen_sym(lbb_pre)
            mev = float(ev.max())
            St_f = np.asarray(fit["St"], dtype=float)
            while True:
                ev[ev < tol * mev] = tol * mev
                R_f = np.sqrt(ev)[:, None] * np.ascontiguousarray(V.T)
                lbb_pre = r_crossprod(R_f)
                Hp = lbb_pre + D[:, None] * (D[:, None] * St_f).T
                L_new, piv_n, rank_n = _pivoted_chol(Hp)
                if rank_n == p:
                    R_f = R_f / D[None, :]  # R'R = lbb (original)
                    L_fac, piv = L_new, piv_n
                    ipiv = np.empty_like(piv)
                    ipiv[piv] = np.arange(p)
                    break
                tol += dtol
                dtol *= 10.0
        else:
            ipiv_R = np.empty_like(piv_R)
            ipiv_R[piv_R] = np.arange(p)
            R_f = R_f[:, ipiv_R] / D[None, :]  # R'R = lbb (original)

        # Vb <- crossprod(forwardsolve(t(L), diag(D)[piv,])[ipiv,])
        Dm = np.diag(D)[piv, :]
        sol = r_backsolve(np.ascontiguousarray(L_fac.T), Dm, upper=False)[ipiv, :]
        Vb = r_crossprod(sol)

        bdrop = np.asarray(fit["bdrop"], dtype=bool)
        if bdrop.any():  # reinsert zero rows
            q = bdrop.size
            ibd = ~bdrop
            Vt, Vb = Vb, np.zeros((q, q))
            Vb[np.ix_(ibd, ibd)] = Vt
            Rt, R_f = R_f, np.zeros((q, q))
            R_f[np.ix_(ibd, ibd)] = Rt

        hess = self._outer_info.get("hess")
        have_corr = (
            hess is not None and np.size(hess) > 0 and fit.get("db_drho") is not None
        )
        V_sp = None
        Vr = None
        Vc_corr = 0.0
        # gam.control(edge.correct=): newton stored the walked-back θ1;
        # a deriv-2 refit there supplies hess1/db.drho1 for a k=2 pass
        # (gam.fit4.r:1650-1663). The REPORTED Vc and V.sp come from
        # the edge-corrected model (k=2, 1e-7 Vr prior); edf2 keeps the
        # un-shifted k=1 quantities (gam.fit4.r:1714).
        edge_correct = have_corr and self._edge_theta1 is not None
        Vc1_corr = None
        Vr1 = None
        rho1_full = None
        if have_corr:
            hess_k = np.asarray(hess, dtype=float)
            db_k = np.asarray(fit["db_drho"], dtype=float)
            for k in (1, 2) if edge_correct else (1,):
                if k == 2:
                    # mgcv's b1: gam.fit5 deriv=2 at lsp1, warm-started
                    # at the converged coefficients (newton pinned
                    # g5["start"] back after the walk); hess1 in the
                    # working space (gam.fit3.r:1696-1711).
                    th1 = np.asarray(self._edge_theta1, dtype=float)
                    rho1_full = self._rho_full(th1)
                    g5 = self._g5
                    fit1 = _gam_fit5(
                        g5["X"],
                        g5["y"],
                        rho1_full,
                        g5["sl"],
                        family=self.family,
                        lpi=g5["lpi"],
                        weights=g5["weights"],
                        offset=g5["offsets"],
                        Mp=g5["Mp"],
                        deriv=2,
                        start=g5["start"],
                        gamma=g5["gamma"],
                        epsilon=min(
                            g5["epsilon"],
                            self._control["newton"]["conv_tol"] / 100.0,
                        ),
                        maxit=g5["maxit"],
                        x_attr=g5.get("x_attr"),
                    )
                    hess_k = np.asarray(fit1["REML2"], dtype=float)
                    if self._L is not None:
                        hess_k = self._L.T @ hess_k @ self._L
                    db_k = np.asarray(fit1["db_drho"], dtype=float)
                    self._hess1_ec = hess_k  # sp.vcov's hess1 attr
                    self._lsp1_ec = th1.copy()
                db = db_k @ self._L if self._L is not None else db_k
                ev_h, V_h = _r_eigen_sym(hess_k)
                VhT = np.ascontiguousarray(V_h.T)
                nonpos = ev_h <= 0
                d = ev_h.copy()
                d[nonpos] = 0.0
                d[~nonpos] = 1.0 / np.sqrt(d[~nonpos])
                db = _sl_inirep(sl, db, lt=1, r=0)  # undo initial repara
                tmp = r_matprod(d[:, None] * VhT, np.ascontiguousarray(db.T))
                Vc_corr = r_crossprod(tmp)  # first correction
                d2 = ev_h.copy()
                d2[nonpos] = 0.0
                d2 = (
                    1.0 / np.sqrt(d2 + 1.0 / 50.0)
                    if k == 1
                    else 1.0 / np.sqrt(d2 + 1e-7)
                )
                Vr = r_crossprod(d2[:, None] * VhT)
                if k == 1:
                    Vc1_corr = Vc_corr  # un-shifted, for edf2
                    Vr1 = Vr
            V_sp = Vr

        Vb = _sl_repara(fit["rp"], Vb, inverse=True)
        Vb = _sl_initial_repara(sl, Vb, inverse=True)
        Vc = Vb + Vc_corr
        if edge_correct:
            # mgcv applies the repara pair to the k=1 correction here
            # (gam.fit4.r:1691-1694) — and only to it; mirrored as-is.
            Vc1 = _sl_repara(fit["rp"], Vc1_corr, inverse=True)
            Vc1 = _sl_initial_repara(sl, Vc1, inverse=True)
            Vc1 = Vb + Vc1
        R_f = _sl_repa(fit["rp"], R_f, r=1)
        R_f = _sl_initial_repara(sl, R_f, inverse=True, both_sides=False, cov=False)
        RtR = r_crossprod(R_f)
        F = r_matprod(Vb, RtR)
        Ve = r_matprod(F, Vb)
        edf = np.diag(F).copy()
        if have_corr:
            # second correction in the original parameterization —
            # Vb.corr(R, L, lsp0, S, off, w=NULL, lsp, Vr) ≡ the
            # _compute_Vc2 chain at σ² = 1 (1709); with edge.correct
            # the reported Vc uses (lsp1, Vr_k2), edf2's Vc1 the
            # fitted-model (lsp, Vr1) pair (gam.fit4.r:1709-1712).
            Vc = Vc + self._vb_corr_fit5(
                R_f, Vr, rho=rho1_full if edge_correct else None
            )
            if edge_correct:
                Vc1 = Vc1 + self._vb_corr_fit5(R_f, Vr1)
        edf1 = 2.0 * edf - r_rowsums(F.T * F)
        edf2 = r_rowsums((Vc1 if edge_correct else Vc) * RtR)
        if r_sum(edf2) > r_sum(edf1):
            edf2 = edf1.copy()
        return {
            "Vc": Vc,
            "Vp": Vb,
            "Ve": Ve,
            "V_sp": V_sp,
            "edf": edf,
            "edf1": edf1,
            "edf2": edf2,
            "R": R_f,
        }

    def _vb_corr_fit5(
        self, R: np.ndarray, Vr: np.ndarray, rho: np.ndarray | None = None
    ) -> np.ndarray:
        """gam.fit5.post.proc's ``Vb.corr`` call (gam.fit3.r:869-952
        with w=NULL): rebuild H = crossprod(R) + Σλ_k S_k in MODEL
        coordinates, ``chol`` it (bail to 0 like mgcv when that fails), take
        each penalty's dH (mapped to the working parameters through L),
        ``dchol``, the two triangular solves and ``vcorr`` - unscaled, as
        mgcv notes.
        ``rho`` overrides the fitted full-space log-sp (edge.correct's
        k=2 call evaluates at the walked-back lsp1, gam.fit4.r:1709)."""
        p = self.p
        H = r_crossprod(R)
        rho_use = np.asarray(self._rho_hat if rho is None else rho, dtype=float)
        lam = np.exp(rho_use)
        for k, slot in enumerate(self._slots):
            a, b = slot.col_start, slot.col_end
            H[a:b, a:b] = H[a:b, a:b] + lam[k] * slot.S
        try:
            Rh = r_chol(H)
        except ValueError:
            return np.zeros((p, p))
        dH = []
        for k, slot in enumerate(self._slots):
            a, b = slot.col_start, slot.col_end
            dHk = np.zeros((p, p))
            dHk[a:b, a:b] = dHk[a:b, a:b] + lam[k] * slot.S
            dH.append(dHk)
        if self._L is not None:
            # dH w.r.t. the working parameters: sum_i dH1[[i]]*L[i,j]
            Lm = np.asarray(self._L, dtype=float)
            dH1, dH = dH, []
            for j in range(Lm.shape[1]):
                acc = None
                for i in range(Lm.shape[0]):
                    if Lm[i, j] != 0.0:
                        acc = (
                            dH1[i] * Lm[i, j]
                            if acc is None
                            else acc + dH1[i] * Lm[i, j]
                        )
                dH.append(acc if acc is not None else np.zeros((p, p)))
        if not dH:
            return np.zeros((p, p))
        Rt = np.ascontiguousarray(Rh.T)
        dR = []
        for dHk in dH:
            dRk = _mgcv_dchol(dHk, Rh)
            # -t(forwardsolve(t(R), t(backsolve(R, dR))))
            inner = np.ascontiguousarray(r_backsolve(Rh, dRk).T)
            dR.append(-np.ascontiguousarray(r_backsolve(Rt, inner, upper=False).T))
        return _mgcv_vcorr(dR, np.asarray(Vr, dtype=float))

    def sp_vcov(self, edge_correct: bool = True, reg: float = 1e-3):
        """mgcv ``sp.vcov`` (mgcv.r:4221-4234): the covariance of the
        working log smoothing parameters (and the family's and scale's, as
        the outer Hessian has them), ``solve(hess + reg)`` with ``reg``
        added to every element, or ``solve(hess1 + diag(p)*reg)`` with an
        edge-corrected Hessian (``gam.control(edge_correct=True)`` newton
        fits) when ``edge_correct``. ``hess`` is ``outer.info$hess``.
        ``None`` off (RE)ML-type fits and without a Hessian (GCV/GACV,
        nothing estimated); hea's fREML fits carry ``method == "REML"``."""
        if self.method not in ("REML", "ML", "P-REML", "P-ML"):
            return None
        H = (getattr(self, "_outer_info", None) or {}).get("hess")
        if H is None or np.size(H) == 0:
            H = getattr(self, "_H_aug", None)
        if H is None:
            return None
        H = np.asarray(H, dtype=float)
        H1 = getattr(self, "_hess1_ec", None)
        if edge_correct and H1 is not None:
            p = H.shape[1]
            return r_solve(np.asarray(H1, dtype=float) + np.eye(p) * reg)
        return r_solve(H + reg)

    def _score_all(
        self,
        rho,
        log_phi,
        fit,
        deriv,
        scoreType,
        *,
        include_log_phi=False,
        include_family_theta=False,
        T_work=None,
    ):
        """Shim → free `_gam_fit3_score` (mgcv's gam.fit3 score tail). Sources
        the 23 fit-independent args from ``self`` and computes the
        working-weight derivatives POLYMORPHICALLY (``self._dw_deta`` — bam
        overrides to length-p; see SB1) only when a derivative is requested
        for a W-dependent criterion (REML/P-REML)."""
        need_w = scoreType in ("REML", "PREML")
        dw_deta = self._dw_deta(fit) if (need_w and deriv >= 1) else None
        d2w_deta2 = self._d2w_deta2(fit) if (need_w and deriv >= 2) else None
        return _gam_fit3_score(
            rho,
            log_phi,
            fit,
            deriv,
            scoreType,
            T_work=T_work,
            include_log_phi=include_log_phi,
            include_family_theta=include_family_theta,
            dw_deta=dw_deta,
            d2w_deta2=d2w_deta2,
            Mp=self._Mp,
            wt=self._wt,
            y=self._y_arr,
            binom_n=self._binom_n,
            gamma=self._gamma,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            use_ml_proj=self._use_ml_proj,
            pearson_scale_criterion=self._pearson_scale_criterion,
            reml_ind=self._reml_ind,
            penalty_rank=self._penalty_rank,
            slots=self._slots,
            p=self.p,
            UrS=self._UrS,
            reparam_cache=self._reparam_cache,
            X=self._X_full,
            XtX=self._XtX,
            n=self.n,
            scale_fixed_value=self._scale_fixed_value,
            scale_known=self._scale_known_fit,
            pls_lwork=self._pls_lwork,
        )

    def _sp_maps(self, fit3: bool):
        """``(rho_full_fn, T_working_fn, n_work)`` for an outer optimizer:
        the working log sp to every penalty's, and ``L`` with the extra
        parameters' block. On gam.fit3 with no free smoothing parameter,
        mgcv's ``L`` keeps no columns (mgcv.r:1529) and the outer vector
        holds the family parameters and log scale alone (mgcv.r:2025-2057)."""
        if not fit3 or (self._fixed_lsp0 is None and self._slots):
            return self._rho_full, self._T_working, self._work_dim
        n_sl = len(self._slots)
        lsp_fixed = (
            np.zeros(0)
            if self._fixed_lsp0 is None
            else np.asarray(self._fixed_lsp0, dtype=float)
        )

        def rho_full_fn(t):
            return lsp_fixed.copy()

        def T_working_fn(k):
            T = np.zeros((n_sl + k, k))
            T[n_sl:, :] = np.eye(k)
            return T

        return rho_full_fn, T_working_fn, 0

    def _outer_newton(
        self,
        theta0: np.ndarray,
        *,
        include_log_phi: bool,
        criterion: str = "REML",
        include_family_theta: bool = False,
        max_iter: int = 200,
        conv_tol: float = 1e-6,
        max_step: float = 5.0,
        max_sd_step: float = 2.0,
        max_half: int = 30,
        qerror_thresh: float = 0.8,
    ) -> np.ndarray:
        """Shim → free `newton` (mgcv gam.fit3.r:1290). Sources data from
        ``self`` and threads the polymorphic fit/score/view machinery as
        callables (bam overrides `_fit_given_rho`/`_dw_deta`), then persists
        the ``outer_info``/``outer_fit``/``edge_theta1`` writes mgcv's newton
        returns in its result list. With nothing to optimise gam.outer
        skips the optimiser ("no.sps", mgcv.r:1646) and leaves
        ``outer.info`` NULL."""
        if np.asarray(theta0).size == 0:
            self._outer_info = None
            self._outer_fit = None
            self._edge_theta1 = None
            return np.asarray(theta0, dtype=float)
        rho_full_fn, T_working_fn, work_dim = self._sp_maps(criterion == "REML3")
        res = newton(
            theta0,
            include_log_phi=include_log_phi,
            criterion=criterion,
            include_family_theta=include_family_theta,
            max_iter=max_iter,
            conv_tol=conv_tol,
            max_step=max_step,
            max_sd_step=max_sd_step,
            max_half=max_half,
            qerror_thresh=qerror_thresh,
            family=self.family,
            work_dim=work_dim,
            X=getattr(self, "_X_full", None),
            y=getattr(self, "_y_arr", None),
            wt=getattr(self, "_wt", None),
            n=self.n,
            scale_fixed_value=self._scale_fixed_value,
            control=self._control,
            g5=getattr(self, "_g5", None),
            edge_correct=self._edge_correct,
            fit_fn=self._fit_given_rho,
            score_fn=self._score_all,
            fisher_view_fn=self._fisher_view,
            rho_full_fn=rho_full_fn,
            T_working_fn=T_working_fn,
            g3=getattr(self, "_g3", None),
        )
        self._outer_info = res["outer_info"]
        self._outer_fit = res["outer_fit"]
        self._edge_theta1 = res["edge_theta1"]
        self._outer_theta = res["theta"]
        return res["theta"]

    def _outer_bfgs(
        self,
        theta0: np.ndarray,
        *,
        conv_tol: float = 1e-6,
        max_Nstep: float = 3.0,
        max_step: int = 200,
    ) -> np.ndarray:
        """Shim → free `bfgs` (mgcv gam.fit3.r:1722). REML5-only (general
        families); sources `_g5`/family/L from ``self`` and persists the
        ``outer_info`` write."""
        res = bfgs(
            theta0,
            conv_tol=conv_tol,
            max_Nstep=max_Nstep,
            max_step=max_step,
            g5=self._g5,
            family=self.family,
            L=self._L,
            rho_full_fn=self._rho_full,
        )
        self._outer_info = res["outer_info"]
        return res["theta"]

    def _outer_bfgs3(
        self,
        theta0: np.ndarray,
        *,
        include_log_phi: bool,
        conv_tol: float = 1e-6,
        max_Nstep: float = 3.0,
    ) -> np.ndarray:
        """Shim to the free `bfgs3` (mgcv's bfgs over gam.fit3), with the
        data, ``L`` and the sp map from ``self``; keeps the final fit and
        the ``outer_info`` gam.outer reads (mgcv.r:1681-1691). With every
        smoothing parameter fixed, ``L`` keeps no columns and the vector
        holds the family parameters and log scale alone."""
        rho_full_fn, T_working_fn, n_work = self._sp_maps(True)
        T_work = T_working_fn(1 if include_log_phi else 0)
        res = bfgs3(
            theta0,
            conv_tol=conv_tol,
            maxNstep=max_Nstep,
            g3=self._g3,
            family=self.family,
            rho_full_fn=rho_full_fn,
            n_work=n_work,
            T_work=T_work,
            include_log_phi=include_log_phi,
        )
        self._outer_info = res["outer_info"]
        self._outer_fit = res["object"]
        self._edge_theta1 = None
        self._outer_theta = res["theta"]
        return res["theta"]

    def _outer_nlm_optim(
        self,
        theta0: np.ndarray,
        *,
        optimizer2: str,
        criterion: str,
        include_log_phi: bool,
        include_family_theta: bool,
        fscale: float,
    ) -> np.ndarray:
        """Shim → free `gam_outer_nlm_optim` (mgcv gam.outer's nlm/optim
        branch, mgcv.r:1692-1717). Sources the fit/score machinery from
        ``self`` like `_outer_newton` and persists the final deriv-0
        ``gam2objective`` fit + the optimizer return (``outer_info``:
        nlm's minimum/estimate/gradient/code/iterations, optim's
        par/value/counts/convergence/message)."""
        rho_full_fn, T_working_fn, n_work = self._sp_maps(criterion == "REML3")
        res = gam_outer_nlm_optim(
            theta0,
            optimizer2=optimizer2,
            criterion=criterion,
            fscale=fscale,
            control=self._control,
            include_log_phi=include_log_phi,
            include_family_theta=include_family_theta,
            n_work=n_work,
            family=self.family,
            scale_fixed_value=self._scale_fixed_value,
            fit_fn=self._fit_given_rho,
            score_fn=self._score_all,
            rho_full_fn=rho_full_fn,
            T_working_fn=T_working_fn,
            g3=getattr(self, "_g3", None),
        )
        self._outer_info = res["outer_info"]
        self._outer_fit = res["fit"]
        self._outer_theta = res["theta"]
        return res["theta"]

    def _outer_efsudr(self, rho0: np.ndarray, log_phi0: float | None) -> dict:
        """Shim → free `efsudr` (mgcv gam.fit4.r:822): sources the data
        args from ``self``, forces ``gamma=1`` in the REML evaluations
        (gam.outer never forwards gamma to efsudr, mgcv.r:1665, and
        efsudr hard-codes ``gamma=1`` in its gam.fit3 calls), and
        persists the ``outer_info``/``outer_fit`` writes like
        `_outer_newton` does. On the gam.fit3 port the iteration is
        `hea.models._fit3.efsudr3`."""
        if self._g3 is not None:
            from ._fit3 import efsudr3

            lsp = np.asarray(rho0, dtype=float)
            if log_phi0 is not None:
                lsp = np.append(lsp, log_phi0)
            nth = int(self._g3.get("nth", 0))
            if nth:
                # an extended family's parameters lead (mgcv.r:2048-2056)
                th0 = np.asarray(self.family.get_theta(), dtype=float)[:nth]
                lsp = np.concatenate([th0, lsp])
            ctrl = self._control or _GAM_CONTROL_DEFAULTS
            fit3 = efsudr3(
                self._g3,
                lsp,
                self.family,
                lspmax=ctrl["efs_lspmax"],
                efs_tol=ctrl["efs_tol"],
            )
            self._outer_info = fit3["outer.info"]
            self._outer_fit = fit3
            self._outer_theta = fit3["lsp"]
            n_s = len(self._slots)
            return {
                "fit": fit3,
                "rho": fit3["lsp"][nth : nth + n_s],
                "log_phi_reml": float(fit3["lsp"][-1])
                if log_phi0 is not None
                else None,
            }

        def _reml1(rho_c, lp_c, fit_c):
            return _reml(
                rho_c,
                lp_c,
                fit_c,
                Mp=self._Mp,
                wt=self._wt,
                y=self._y_arr,
                binom_n=self._binom_n,
                gamma=1.0,
                family=self.family,
                family_mgcv_extended=self._family_mgcv_extended,
                use_ml_proj=self._use_ml_proj,
                pearson_scale_criterion=self._pearson_scale_criterion,
                reml_ind=self._reml_ind,
                penalty_rank=self._penalty_rank,
                slots=self._slots,
                p=self.p,
                UrS=self._UrS,
                reparam_cache=self._reparam_cache,
            )

        def _scale_est1(fit_c):
            return _fit3_scale_est(
                fit_c,
                family=self.family,
                y=self._y_arr,
                wt=self._wt,
                n=self.n,
                X=self._X_full,
                control=self._control,
                fisher_view_fn=self._fisher_view,
            )

        res = efsudr(
            rho0,
            log_phi0=log_phi0,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            fit_fn=self._fit_given_rho,
            reml_fn=_reml1,
            scale_est_fn=_scale_est1,
            fisher_view_fn=self._fisher_view,
            UrS=self._UrS,
            reparam_Y=getattr(self, "_reparam_Y", None),
            reparam_cache=self._reparam_cache,
            p=self.p,
            n=self.n,
            control=self._control,
            scale_fixed_value=self._scale_fixed_value,
        )
        self._outer_info = res["outer_info"]
        self._outer_fit = res["fit"]
        return res

    def _S_pinv(self, S_full):
        """Shim → free `_S_pinv` (mgcv gdi1/gdi2 derivative block)."""
        return _S_pinv(S_full, self._penalty_rank)

    def _make_K(self, A_chol, A_chol_lower):
        """Shim → free `_make_K` (mgcv gdi1/gdi2 derivative block)."""
        return _make_K(A_chol, A_chol_lower, self._X_full)

    def _fisher_view(self, fit):
        """Shim → free `_fisher_view`."""
        return _fisher_view(
            fit,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            y=self._y_arr,
            wt=self._wt,
            X=self._X_full,
            pls_lwork=self._pls_lwork,
            n=self.n,
        )

    def _dbeta_drho(self, fit, rho):
        """Shim → free `_dbeta_drho` (mgcv gdi1/gdi2 derivative block)."""
        return _dbeta_drho(fit, rho, self._slots, self.p)

    def _fit_link_derivs(self, fit):
        """Shim → free `_fit_link_derivs` (mgcv gdi1/gdi2 derivative block)."""
        return _fit_link_derivs(fit, self.family)

    def _Dd(self, fit, level):
        """Shim → free `_Dd`."""
        return _Dd(fit, level, family=self.family, y=self._y_arr, wt=self._wt)

    def _dDeta(self, fit, level):
        """Shim → free `_dDeta`."""
        return _dDeta(fit, level, family=self.family, y=self._y_arr, wt=self._wt)

    def _dw_deta(self, fit):
        """Shim → free `_dw_deta`."""
        return _dw_deta(
            fit,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            family=self.family,
            wt=self._wt,
        )

    def _d2beta_drho_drho(self, fit, rho, db_drho=None, dw_deta=None):
        """Shim → free `_d2beta_drho_drho`."""
        return _d2beta_drho_drho(
            fit,
            rho,
            db_drho,
            dw_deta,
            slots=self._slots,
            p=self.p,
            X=self._X_full,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            family=self.family,
            wt=self._wt,
        )

    @staticmethod
    def _as_n_nt(arr, nt):
        """Shim → free `_as_n_nt`."""
        return _as_n_nt(arr, nt)

    def _theta2_arr(self, arr, nt, n):
        """Shim → free `_theta2_arr`."""
        return _theta2_arr(arr, nt, n)

    def _d2beta_theta(self, fit, rho, *, db_drho, db_dtheta, dd2):
        """Shim → free `_d2beta_theta`."""
        return _d2beta_theta(
            fit,
            rho,
            db_drho=db_drho,
            db_dtheta=db_dtheta,
            dd2=dd2,
            X=self._X_full,
            slots=self._slots,
            family=self.family,
            p=self.p,
        )

    def _d2w_deta2(self, fit):
        """Shim → free `_d2w_deta2`."""
        return _d2w_deta2(
            fit,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            family=self.family,
            wt=self._wt,
        )

    def _dlog_det_S_drho(self, rho, S_pinv=None, S_full=None):
        """Shim → free `_dlog_det_S_drho`."""
        return _dlog_det_S_drho(
            rho,
            S_pinv,
            S_full,
            slots=self._slots,
            p=self.p,
            penalty_rank=self._penalty_rank,
        )

    def _d2log_det_S_drho_drho(self, rho, S_pinv=None, S_full=None):
        """Shim → free `_d2log_det_S_drho_drho`."""
        return _d2log_det_S_drho_drho(
            rho,
            S_pinv,
            S_full,
            slots=self._slots,
            p=self.p,
            penalty_rank=self._penalty_rank,
        )

    def _dlog_det_H_drho(self, fit, rho, db_drho=None):
        """Shim → free `_dlog_det_H_drho`."""
        return _dlog_det_H_drho(
            fit,
            rho,
            db_drho,
            X=self._X_full,
            slots=self._slots,
            p=self.p,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            family=self.family,
            wt=self._wt,
        )

    def _dDp_drho(self, fit, rho):
        """Shim → free `_dDp_drho` (mgcv gdi1/gdi2 derivative block)."""
        return _dDp_drho(fit, rho, self._slots)

    def _dbeta_dp_tw(self, fit):
        """Shim → free `_dbeta_dp_tw`."""
        return _dbeta_dp_tw(
            fit, X=self._X_full, wt=self._wt, y=self._y_arr, family=self.family
        )

    def _dlog_det_H_dp_tw(self, fit, db_dp=None):
        """Shim → free `_dlog_det_H_dp_tw`."""
        return _dlog_det_H_dp_tw(
            fit,
            db_dp,
            X=self._X_full,
            wt=self._wt,
            y=self._y_arr,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
        )

    def _dW_dp_tw_total(self, fit, db_dp=None):
        """Shim → free `_dW_dp_tw_total`."""
        return _dW_dp_tw_total(
            fit,
            db_dp,
            X=self._X_full,
            wt=self._wt,
            y=self._y_arr,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
        )

    def _gcv(self, rho, fit=None):
        """Shim → free `_gcv`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _gcv(
            rho,
            fit,
            gamma=self._gamma,
            n=self.n,
            scale_fixed_value=self._scale_fixed_value,
            scale_known=self._scale_known_fit,
            X=self._X_full,
            XtX=self._XtX,
            p=self.p,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            y=self._y_arr,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
        )

    def _fisher_edf(self, fit):
        """Shim → free `_fisher_edf`."""
        return _fisher_edf(
            fit,
            X=self._X_full,
            XtX=self._XtX,
            p=self.p,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            y=self._y_arr,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
            n=self.n,
        )

    def _use_am(self) -> bool:
        """estimate.gam's ``outer.looping`` FALSE (mgcv.r:1933): a Gaussian
        identity model (``G$am``, mgcv.r:2327) selected by GCV.Cp, which
        mgcv fits by ``am.fit`` whatever the smoothing parameters."""
        return (
            self.method == "GCV.Cp"
            and isinstance(self.family, Gaussian)
            and getattr(self.family.link, "name", None) == "identity"
        )

    def _am_fit_run(self, sp):
        """``am.fit(G)`` with this model's ``G``: ``G$sp`` all -1 with the
        free smoothing parameters' ``G$L``/``G$lsp0``, or, when ``sp`` fixes
        every one, ``G$sp`` empty and ``G$L`` without columns, the fixed
        values folded into ``G$lsp0`` (gam.setup, mgcv.r:1513-1538). Adds
        ``rho``, the per-penalty log smoothing parameters
        ``log(full.sp)`` (mgcv.r:2398-2401), and keeps the result as
        ``self._am``."""
        n_p = len(self._slots)
        if sp is not None:
            L = np.zeros((n_p, 0))
            lsp0 = np.asarray(self._fixed_lsp0, dtype=float)
            sp_g = np.zeros(0)
        else:
            L = self._L
            lsp0 = np.zeros(n_p) if self._lsp0 is None else np.asarray(self._lsp0)
            sp_g = np.full(self._n_work, -1.0)
        am = _am_fit(
            X=self._X_full,
            y=self._y_arr,
            weights=self._wt,
            offset=self._offset,
            slots=self._slots,
            sp=sp_g,
            L=L,
            lsp0=lsp0,
            rank=[_slot_rank(sl) for sl in self._slots],
            H=self._h_fixed_fit(),
            gamma=self._gamma,
            sig2=self._scale_resolved,
            control=self._control or _GAM_CONTROL_DEFAULTS,
            intercept=self._has_intercept,
            family=self.family,
        )
        lsp = np.log(np.asarray(am["sp"], dtype=float))
        if L is not None:
            lsp = r_matprod(L, lsp.reshape(-1, 1))[:, 0]
        am["rho"] = lsp + lsp0
        self._am = am
        self._mgcv_conv = am["mgcv_conv"]
        return am

    def _magic_fit_state(self, am):
        """Shim → free `_magic_fit_state` at ``am``'s smoothing parameters."""
        return _magic_fit_state(
            am,
            am["rho"],
            family=self.family,
            X=self._X_full,
            offset=self._offset,
            y=self._y_arr,
            wt=self._wt,
            slots=self._slots,
            p=self.p,
            UrS=self._UrS,
            reparam_Y=self._reparam_Y,
            keep_cols=self._keep_cols,
            reparam_cache=self._reparam_cache,
            H_fixed=self._h_fixed_fit(),
        )

    def _pearson_and_deriv(self, rho, fit, deriv=True):
        """Shim → free `_pearson_and_deriv`."""
        return _pearson_and_deriv(
            rho,
            fit,
            deriv,
            family=self.family,
            wt=self._wt,
            y=self._y_arr,
            slots=self._slots,
            X=self._X_full,
            p=self.p,
        )

    def _pearson_hess(self, fit, rho, *, db_drho=None, d2b=None):
        """Shim → free `_pearson_hess`."""
        return _pearson_hess(
            fit,
            rho,
            db_drho=db_drho,
            d2b=d2b,
            X=self._X_full,
            slots=self._slots,
            wt=self._wt,
            y=self._y_arr,
            family=self.family,
            p=self.p,
            family_mgcv_extended=self._family_mgcv_extended,
        )

    def _phi_pearson(self, fit):
        """Shim → free `_phi_pearson`."""
        return _phi_pearson(
            fit,
            Mp=self._Mp,
            n=self.n,
            family=self.family,
            wt=self._wt,
            y=self._y_arr,
            slots=self._slots,
            X=self._X_full,
            p=self.p,
        )

    def _gacv(self, rho, fit=None):
        """Shim → free `_gacv`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _gacv(
            rho,
            fit,
            gamma=self._gamma,
            n=self.n,
            X=self._X_full,
            XtX=self._XtX,
            p=self.p,
            family=self.family,
            family_mgcv_extended=self._family_mgcv_extended,
            y=self._y_arr,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
            slots=self._slots,
        )

    def _gacv_grad(self, rho, fit=None):
        """Shim → free `_gacv_grad`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _gacv_grad(
            rho,
            fit,
            gamma=self._gamma,
            slots=self._slots,
            n=self.n,
            X=self._X_full,
            XtX=self._XtX,
            family=self.family,
            p=self.p,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
        )

    def _preml_grad(self, rho, fit):
        """Shim → free `_preml_grad`."""
        dw_deta = self._dw_deta(fit)
        return _preml_grad(
            rho,
            fit,
            slots=self._slots,
            Mp=self._Mp,
            n=self.n,
            y=self._y_arr,
            wt=self._wt,
            family=self.family,
            reml_ind=self._reml_ind,
            X=self._X_full,
            p=self.p,
            gamma=self._gamma,
            pearson_scale_criterion=self._pearson_scale_criterion,
            use_ml_proj=self._use_ml_proj,
            family_mgcv_extended=self._family_mgcv_extended,
            penalty_rank=self._penalty_rank,
            UrS=self._UrS,
            reparam_cache=self._reparam_cache,
            dw_deta=dw_deta,
        )

    def _gcv_grad(self, rho, fit=None):
        """Shim → free `_gcv_grad`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _gcv_grad(
            rho,
            fit,
            gamma=self._gamma,
            slots=self._slots,
            n=self.n,
            scale_fixed_value=self._scale_fixed_value,
            scale_known=self._scale_known_fit,
            X=self._X_full,
            XtX=self._XtX,
            family=self.family,
            p=self.p,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
        )

    def _gcv_grad_pieces(self, rho, fit):
        """Shim → free `_gcv_grad_pieces`."""
        return _gcv_grad_pieces(
            rho,
            fit,
            X=self._X_full,
            XtX=self._XtX,
            slots=self._slots,
            family=self.family,
            n=self.n,
            p=self.p,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
        )

    def _gcv_hessian(self, rho, fit=None, *, return_pieces=False):
        """Shim → free `_gcv_hessian`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _gcv_hessian(
            rho,
            fit,
            return_pieces=return_pieces,
            X=self._X_full,
            XtX=self._XtX,
            gamma=self._gamma,
            slots=self._slots,
            n=self.n,
            p=self.p,
            scale_fixed_value=self._scale_fixed_value,
            scale_known=self._scale_known_fit,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            family=self.family,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
        )

    def _gacv_hessian(self, rho, fit=None):
        """Shim → free `_gacv_hessian`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        return _gacv_hessian(
            rho,
            fit,
            gamma=self._gamma,
            slots=self._slots,
            n=self.n,
            X=self._X_full,
            XtX=self._XtX,
            p=self.p,
            scale_fixed_value=self._scale_fixed_value,
            scale_known=self._scale_known_fit,
            y=self._y_arr,
            family_mgcv_extended=self._family_mgcv_extended,
            family=self.family,
            wt=self._wt,
            pls_lwork=self._pls_lwork,
        )

    def _preml_hessian(self, rho, fit=None):
        """Shim → free `_preml_hessian`."""
        if fit is None:
            fit = self._fit_given_rho(rho)
        dw_deta = self._dw_deta(fit)
        d2w_deta2 = self._d2w_deta2(fit)
        return _preml_hessian(
            rho,
            fit,
            slots=self._slots,
            Mp=self._Mp,
            n=self.n,
            family=self.family,
            wt=self._wt,
            y=self._y_arr,
            X=self._X_full,
            p=self.p,
            gamma=self._gamma,
            pearson_scale_criterion=self._pearson_scale_criterion,
            use_ml_proj=self._use_ml_proj,
            penalty_rank=self._penalty_rank,
            family_mgcv_extended=self._family_mgcv_extended,
            UrS=self._UrS,
            reparam_cache=self._reparam_cache,
            reml_ind=self._reml_ind,
            dw_deta=dw_deta,
            d2w_deta2=d2w_deta2,
        )

    def _db_drho(self, rho, beta, A_chol, A_chol_lower):
        """Shim → free `_db_drho` (mgcv gdi1/gdi2 derivative block)."""
        return _db_drho(rho, beta, A_chol, A_chol_lower, self._slots, self.p)

    def _test_stat(
        self,
        X_b: np.ndarray,
        V_b: np.ndarray,
        beta_b: np.ndarray,
        rank: float,
        res_df: float = -1.0,
    ) -> tuple[float, float, float]:
        """mgcv ``testStat`` with ``type = 0`` (summary.r default) —
        Wood (2013) Biometrika 100(1), 221-228. Direct port of
        mgcv.r:3759-3855 including the p-value computation.
        """
        qrx = r_qr(X_b, tol=0.0)
        R = r_qr_R(qrx)
        piv = np.asarray(qrx["pivot"]) - 1
        RT = np.ascontiguousarray(R.T)
        V_rot = r_matprod(r_matprod(R, V_b[np.ix_(piv, piv)]), RT)
        V_rot = (V_rot + V_rot.T) / 2
        d_eig, U = _r_eigen_sym(V_rot)
        siv = np.sign(U[0, :])
        siv = np.where(siv == 0, 1.0, siv)
        U = U * siv[None, :]

        k = max(0, int(np.floor(rank)))
        nu = abs(rank - k)
        k1 = k + 1 if nu > 0 else k

        r_est = int(np.sum(d_eig > float(d_eig.max()) * np.finfo(float).eps ** 0.9))
        if r_est < k1:
            k1 = k = r_est
            nu = 0.0
            rank = float(r_est)

        # vec[, 1:k1]: with k1 = 0, R's 1:0 is c(1, 0), the first column.
        vec = U[:, : max(k1, 1)].copy() if k1 < U.shape[1] else U.copy()

        if nu > 0 and k > 0:
            if k > 1:
                vec[:, : k - 1] = vec[:, : k - 1] / np.sqrt(d_eig[: k - 1])[None, :]
            b12 = 0.5 * nu * (1.0 - nu)
            if b12 < 0:
                b12 = 0.0
            b12 = math.sqrt(b12)
            B = np.array([[1.0, b12], [b12, nu]], dtype=float)
            ev = np.diag(_rpow(d_eig[k - 1 : k1], -0.5))
            B = r_matprod(r_matprod(ev, B), ev)
            eb_d, eb_v = _r_eigen_sym(B)
            rB = r_matprod(
                r_matprod(eb_v, np.diag(np.sqrt(eb_d))), np.ascontiguousarray(eb_v.T)
            )
            cols_t = np.ascontiguousarray(vec[:, k - 1 : k1].T)
            vec1 = vec.copy()
            vec1[:, k - 1 : k1] = r_matprod(
                r_matprod(rB, np.diag([-1.0, 1.0])), cols_t
            ).T
            vec[:, k - 1 : k1] = r_matprod(rB, cols_t).T
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                if k == 0:
                    vec = vec * np.sqrt(1.0 / d_eig[0])
                else:
                    vec = vec / np.sqrt(d_eig[:k])[None, :]
            if k == 1:
                rank = 1.0
            vec1 = vec

        Rp = r_matprod(R, np.asarray(beta_b, dtype=float).reshape(-1, 1))
        dv = r_matprod(np.ascontiguousarray(vec.T), Rp)[:, 0]
        d = r_sum(dv * dv)
        dv1 = r_matprod(np.ascontiguousarray(vec1.T), Rp)[:, 0]
        d1 = r_sum(dv1 * dv1)

        rank1 = float(rank)  # rank for the fallback below

        if nu > 0:
            if k1 == 1:
                rank1 = 1.0
                val = np.ones(1)
            else:
                val = np.ones(k1)
                rp = nu + 1.0
                val[k - 1] = (rp + math.sqrt(rp * (2.0 - rp))) / 2.0
                val[k1 - 1] = rp - val[k - 1]
            if res_df <= 0:
                pval = 0.5 * (psum_chisq(d, val) + psum_chisq(d1, val))
            else:
                k0 = max(1, round(res_df))
                df = np.concatenate(
                    [np.ones(val.size, dtype=int), np.array([k0], dtype=int)]
                )
                pval = 0.5 * (
                    psum_chisq(0.0, np.concatenate([val, [-d / k0]]), df)
                    + psum_chisq(0.0, np.concatenate([val, [-d1 / k0]]), df)
                )
        else:
            pval = 2.0  # force the fallback (mgcv convention)

        if math.isnan(pval):
            raise ValueError("missing value where TRUE/FALSE needed")
        if pval > 1.0:
            if res_df <= 0:
                pval = 0.5 * (
                    float(_dist.pchisq(d, rank1, lower_tail=False))
                    + float(_dist.pchisq(d1, rank1, lower_tail=False))
                )
            else:
                pval = 0.5 * (
                    float(_dist.pf(c_div(d, rank1), rank1, res_df, lower_tail=False))
                    + float(_dist.pf(c_div(d1, rank1), rank1, res_df, lower_tail=False))
                )

        # R's min() returns NaN when an argument is NaN
        return d, pval if math.isnan(pval) else min(1.0, pval), float(rank)

    def _recov(
        self,
        m_idx: int,
        re_idx: list[int] | tuple[int, ...] = (),
        v_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Port of ``mgcv:::recov`` (mgcv.r:3599-3713). Returns ``(Ve, Rm)``.
        object covariances (mgcv.r:3897-3898 replaces ``object$Vp``/
        """
        p = self.p
        if m_idx in re_idx:
            raise ValueError("m_idx can't be in re_idx")
        sig2 = (
            float(self.sigma_squared)
            if np.isfinite(self.sigma_squared) and self.sigma_squared > 0
            else 1.0
        )
        a_m, b_m = self._block_col_ranges[m_idx]
        k_m = b_m - a_m
        # Per-penalty sp — mgcv reads ``b$full.sp`` when id linkage made
        # the working ``b$sp`` shorter (mgcv.r:3612); exp(ρ̂_full) is that.
        sp = np.exp(np.asarray(self._rho_hat, dtype=float))

        # mgcv's ``b$R``, consumed verbatim by recov (mgcv.r:3624
        # ``rbind(b$R, …)``, :3656 ``b$R[, !rind]``).
        R_factor = self._object_R()

        def _mroot_rows(S: np.ndarray) -> np.ndarray:
            """``t(mroot(S))``: the rows of mgcv's pivoted-Cholesky root."""
            if S.size == 0:
                return np.zeros((0, S.shape[1] if S.ndim == 2 else 0))
            return np.ascontiguousarray(_mroot(S).T)

        def _rm_from(
            data_rows: np.ndarray, pen_rows: np.ndarray, a: int, b: int
        ) -> np.ndarray:
            """Bottom-right block of the unpivoted QR after rotating cols
            ``a:b`` to the end — mgcv's ``qr.R(qr(LRB, tol=0))[ii, ii]``."""
            LRB = np.vstack([data_rows, pen_rows])
            n_cols = LRB.shape[1]
            target = list(range(a, b))
            other = [j for j in range(n_cols) if j < a or j >= b]
            LRB_perm = LRB[:, other + target]
            R_qr = r_qr_R(r_qr(LRB_perm, tol=0.0))
            k = b - a
            return R_qr[-k:, -k:]

        if len(re_idx) == 0:
            S_lam = self._build_S_lambda(self._rho_hat)
            Rm = _rm_from(R_factor, _mroot_rows(S_lam), a_m, b_m)
            return 0.5 * (self.Ve + self.Ve.T) * v_scale, Rm

        rind = np.zeros(p, dtype=bool)
        for i in re_idx:
            a, b = self._block_col_ranges[i]
            rind[a:b] = True
        p2 = int(rind.sum())
        p1 = p - p2
        map_idx = np.zeros(p, dtype=int)
        map_idx[rind] = np.arange(p2)
        map_idx[~rind] = np.arange(p1)

        R1 = R_factor[:, ~rind]
        R2 = R_factor[:, rind]

        block_pos = {id(blk): i for i, blk in enumerate(self._blocks)}
        S1 = np.zeros((p1, p1))
        S2 = np.zeros((p2, p2))
        for k, slot in enumerate(self._slots):
            a, b = slot.col_start, slot.col_end
            s0 = int(map_idx[a])
            s1 = s0 + (b - a)
            if block_pos.get(id(slot.block), -1) in re_idx:
                S2[s0:s1, s0:s1] += sp[k] * slot.S
            else:
                S1[s0:s1, s0:s1] += sp[k] * slot.S

        if p2 == 1:
            B2 = np.array([[1.0 / np.sqrt(S2[0, 0])]])
        elif float(np.max(np.abs(np.diag(np.diag(S2)) - S2))) == 0.0:
            ds2 = np.diag(S2).copy()
            ind = ds2 > ds2.max() * np.finfo(float).eps ** 0.8
            inv_d = np.zeros_like(ds2)
            inv_d[ind] = 1.0 / ds2[ind]
            B2 = np.diag(np.sqrt(inv_d))
        else:
            ev2, V2 = _r_eigen_sym((S2 + S2.T) / 2)
            ind = ev2 > ev2.max() * np.finfo(float).eps ** 0.8
            inv_v = np.zeros_like(ev2)
            inv_v[ind] = 1.0 / ev2[ind]
            B2 = np.sqrt(inv_v)[:, None] * np.ascontiguousarray(V2.T)

        # L <- chol(diag(p) + crossprod(S2 %*% t(R2))), mgcv.r:3694
        L = r_chol(np.eye(p) + r_crossprod(r_matprod(B2, np.ascontiguousarray(R2.T))))

        Rm = _rm_from(
            r_matprod(L, np.ascontiguousarray(R1)),
            _mroot_rows(S1),
            int(map_idx[a_m]),
            int(map_idx[a_m]) + k_m,
        )

        # crossprod(L %*% b$R %*% b$Vp)/b$sig2, R's products (mgcv.r:3711)
        G = r_matprod(r_matprod(L, R_factor), self.Vp * v_scale)
        Ve = r_crossprod(G) / sig2
        return Ve, Rm

    def _re_test(
        self,
        m_idx: int,
        beta_b: np.ndarray,
        Vp_b: np.ndarray,
        v_scale: float = 1.0,
    ) -> tuple[float, float, float]:
        """Port of ``mgcv:::reTest`` (mgcv.r:3716-3755). Returns ``(stat,
        pval, rank)``. Uses ``psum_chisq`` (Davies 1980) for the p-value.
        - Wood (2013) "On p-values for smooth components of an extended GAM",
          Biometrika 100(1), 221–228.
        - mgcv source: ``R/mgcv.r``.
        """
        sig2 = (
            float(self.sigma_squared)
            if np.isfinite(self.sigma_squared) and self.sigma_squared > 0
            else 1.0
        )
        re_idx = [
            i
            for i, blk in enumerate(self._blocks)
            if i != m_idx and blk.cls == "re.smooth.spec"
        ]
        Ve_full, Rm = self._recov(m_idx, re_idx, v_scale=v_scale)
        a_m, b_m = self._block_col_ranges[m_idx]
        Ve_b = Ve_full[a_m:b_m, a_m:b_m]
        B = _mroot(Ve_b)  # BB' = Ve
        d = r_matprod(Rm, np.asarray(beta_b, dtype=float).reshape(-1, 1))[:, 0]
        stat = r_sum(d * d) / sig2
        ev = _r_eigen_sym(r_crossprod(r_matprod(Rm, B)) / sig2, only_values=True)
        ev[ev < 0] = 0.0
        max_ev = ev.max() if ev.size else 0.0
        rank = int(np.sum(ev > max_ev * np.finfo(float).eps ** 0.8))
        if self._scale_known_fit:
            pval = psum_chisq(stat, ev) if ev.size else float("nan")
        else:
            k_df = max(1, round(self.df_residuals))
            lb = np.concatenate([ev, np.array([-stat / k_df])])
            df = np.concatenate(
                [np.ones(ev.size, dtype=int), np.array([k_df], dtype=int)]
            )
            pval = psum_chisq(0.0, lb, df) if ev.size else float("nan")
        return stat, float(pval), float(rank)

    def _object_R(self) -> np.ndarray:
        """mgcv's ``object$R``, the factor with ``R'R = X'WX``: for a
        general family gam.fit5.post.proc's root of ``-lbb``; otherwise
        gam.fit3.post.proc's (gam.fit3.r:975-977) ``pqr(sqrt(w) * X)`` -
        one thread, so ``mgcv_qr``'s LAPACK ``dgeqp3`` - with the columns of
        ``pqr.R`` put back in their original order."""
        if getattr(self, "_md", None) is not None:
            return self._R_fit5
        X = self._X_full
        WX = X if self._fisher_w is None else np.sqrt(self._fisher_w)[:, None] * X
        qrx = r_qr_lapack(WX)
        R = r_qr_R(qrx)
        out = np.empty_like(R)
        out[:, qrx["pivot"] - 1] = R
        return out

    def _smooth_significance_rows(
        self,
        dispersion: float | None = None,
        re_test: bool = True,
        raw: bool = False,
    ) -> list[tuple]:
        """Per-smooth test rows ``(label, edf, Ref.df, stat_col, p-value)``,
        with ``raw`` the test statistic itself (summary.gam's ``chi.sq``)
        appended
        — the smooth half of mgcv's ``summary.gam`` (mgcv.r:4008-4040),
        shared by :meth:`summary` and ``anova(m)`` (mgcv's single-model
        ``anova.gam`` *is* ``summary.gam`` reclassed, so the tables must
        come from one place).

        Dispatch per smooth: ``reTest`` (Wood 2013) whenever the combined
        penalty is full-rank on the block (``null.space.dim == 0`` — re/fs/
        sz, cyclic bases, and every smooth under ``select=TRUE``);
        ``testStat`` (inverted-Nychka, fractional rank, ``_test_stat``)
        otherwise. ``stat_col`` is the printed statistic: ``Chi.sq`` (the
        raw stat) when ``est.disp`` is FALSE (known-scale family, or any
        family under a ``dispersion=`` override), ``F = stat / Ref.df``
        when the scale is estimated — same for both branches (mgcv prints
        ``chi.sq/df`` under ``est.disp``).

        ``dispersion`` is summary.gam's override (mgcv.r:3895-3899): the
        smooth tests always use ``Vp`` (freq= never reaches them), but a
        supplied dispersion rescales it by ``dispersion/sig2`` and forces
        ``est.disp = FALSE`` (χ² references; testStat ``res.df = -1``).

        ``re_test=False`` (summary.gam's ``re.test`` formal, mgcv.r:3858)
        drops the reTest-path smooths from the table entirely — mgcv sets
        ``res <- NULL`` and skips the row (mgcv.r:4024-4030); it does NOT
        reroute them to testStat.
        """
        scale_known = bool(self._scale_known_fit)
        est_disp = (not scale_known) and dispersion is None
        v_scale = (
            1.0 if dispersion is None else float(dispersion) / float(self.sigma_squared)
        )
        # summary.gam replaces object$Vp by Vp * dispersion / sig2.
        Vp = (
            self.Vp
            if dispersion is None
            else self.Vp * float(dispersion) / float(self.sigma_squared)
        )
        residual_df = float(np.shape(self._y_arr)[0]) - r_sum(self.edf)
        X_w = self._object_R()
        rows: list[tuple[str, float, float, float, float]] = []
        for m_idx, (b, (a, bcol)) in enumerate(
            zip(self._blocks, self._block_col_ranges)
        ):
            beta_b = self._beta[a:bcol]
            Vp_b = Vp[a:bcol, a:bcol]
            X_b = X_w[:, a:bcol]
            edf_b = r_sum(self.edf[a:bcol])
            edf1_b = r_sum(self.edf1[a:bcol]) if hasattr(self, "edf1") else edf_b
            p_b = bcol - a
            # a random effect or fully penalized term, not fixed
            # (mgcv.r:4021-4023)
            if not getattr(b, "fixed", False) and _null_space_dim(b) == 0:
                if not re_test:
                    continue
                stat, p_val, ref_df = self._re_test(
                    m_idx, beta_b, Vp_b, v_scale=v_scale
                )
            else:
                rank_in = float(min(p_b, edf1_b))
                res_df = residual_df if est_disp else -1.0
                stat, p_val, ref_df = self._test_stat(
                    X_b,
                    Vp_b,
                    beta_b,
                    rank_in,
                    res_df=res_df,
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                col_stat = np.float64(stat) / ref_df if est_disp else stat
            row = (b.label, edf_b, float(ref_df), float(col_stat), float(p_val))
            rows.append((*row, float(stat)) if raw else row)
        return rows

    def _compute_edf12(
        self,
        rho: np.ndarray,
        fit: _FitState,
        sigma_squared: float,
        A_inv: np.ndarray,
        A_inv_XtWX: np.ndarray,
        edf: np.ndarray,
        H_aug: np.ndarray | None,
    ):
        """mgcv's edf1 (frequentist tr(2F−F²) bound) and edf2 (sp-uncertainty
        corrected). Wood 2017 §6.11.3. Returns ``(edf2_per_coef, edf1_per_coef,
        Vc_correction)`` where ``Vc_correction = Vc1 + Vc2`` (the smoothing-
        parameter-uncertainty correction to ``Vp``). Caller adds it to ``Vp``
        to get mgcv's ``model$Vc`` (the ``unconditional=TRUE`` covariance).
        """
        F = A_inv_XtWX
        edf1 = 2.0 * np.diag(F) - np.einsum("ij,ji->i", F, F)
        p = F.shape[0]

        n_sp = len(self._slots)
        if n_sp == 0:
            return edf.copy(), edf1, np.zeros((p, p))

        db = self._db_drho(rho, fit.beta, fit.A_chol, fit.A_chol_lower)
        # Working-space chain: ∂β/∂θ = (∂β/∂ρ)·L — mgcv's post-proc does
        # exactly ``db.drho %*% L`` (gam.fit3.r:996-999). Vr is the working
        # θ covariance (H_aug is stored in working space).
        if self._L is not None:
            db = db @ self._L
        # Family-θ columns (tw): mgcv's db.drho spans the family
        # parameters too — Vc1 must propagate θ̂ uncertainty into β
        # (gam.fit3.r:1018: Vc uses the (θ,ρ) marginal of pinv(hess)).
        n_th_aug = getattr(self, "_n_theta_aug", 0)
        if n_th_aug > 0 and H_aug is not None:
            db = np.hstack([db, self._db_dtheta_fam(fit)])
            Vr = self._compute_Vr(rho, H_aug, with_theta=True)
        else:
            Vr = self._compute_Vr(rho, H_aug)
        Vr_reg = self._compute_Vr(rho, H_aug, prior_var=0.1)

        # Fisher view once: Vc2's Cholesky seed AND the edf2 metric both
        # live in post.proc's √(object$weights)·X geometry — Fisher-type
        # weights for gam.fit3 and gam.fit4 alike (gam.fit4.r:798); see
        # _compute_Vc2's docstring for the B9 story.
        fit_F_v = self._fisher_view(fit)

        Vc1 = db @ Vr @ db.T
        Vc2 = self._compute_Vc2(rho, fit_F_v, Vr_reg, sigma_squared)

        # diag((σ²A_F⁻¹ + Vc1 + Vc2)·X'W_F X)/σ² = edf + diag((Vc1 + Vc2)·
        # X'W_F X)/σ². Fisher W_F to stay consistent with the edf metric
        # used at gam.fit3.r:644 (and with the Fisher A_inv_XtWX our caller
        # passes in). For Gaussian-identity W_F ≡ I and X'W_F X = X'X.
        # X'W_F X through the Fisher factor (X'WX = C'(K'K)C, K = √W·X·C⁻¹)
        # — the explicit product squares the condition number.
        W_F_view = fit_F_v.w
        if W_F_view is None or np.allclose(W_F_view, 1.0):
            Xw = self._X_full
        else:
            Xw = self._X_full * np.sqrt(np.maximum(W_F_view, 0.0))[:, None]
        C_v = (
            np.triu(fit_F_v.A_chol)
            if not fit_F_v.A_chol_lower
            else np.triu(fit_F_v.A_chol.T)
        )
        Kw_v = solve_triangular(C_v, Xw.T, lower=False, trans="T").T
        XtWX = C_v.T @ (Kw_v.T @ Kw_v) @ C_v
        if sigma_squared > 0 and np.isfinite(sigma_squared):
            Vc_corr = Vc1 + Vc2
            edf2 = edf + np.einsum("ij,ij->i", Vc_corr, XtWX) / sigma_squared
        else:
            Vc_corr = np.zeros_like(Vc1)
            edf2 = edf.copy()

        if r_sum(edf2) > r_sum(edf1):
            edf2 = edf1.copy()
        return edf2, edf1, Vc_corr

    def _db_dtheta_fam(self, fit):
        """Shim → free `_db_dtheta_fam`."""
        return _db_dtheta_fam(
            fit, X=self._X_full, family=self.family, y=self._y_arr, wt=self._wt
        )

    def _compute_Vr(
        self,
        rho: np.ndarray,
        H_aug: np.ndarray | None,
        prior_var: float | None = None,
        with_theta: bool = False,
    ) -> np.ndarray:
        """Marginal covariance of ρ̂ — top-left ρρ block of inverse of H_aug."""
        n_w = self._work_dim
        if H_aug is not None:
            sel = np.arange(n_w)
            if with_theta:
                th_start = n_w + (0 if self._scale_known_fit else 1)
                if H_aug.shape[0] > th_start:
                    sel = np.concatenate(
                        [
                            sel,
                            np.arange(th_start, H_aug.shape[0]),
                        ]
                    )
            w, V = _r_eigen_sym(H_aug)
            VT = np.ascontiguousarray(V.T)
            if prior_var is not None:
                # gam.fit3.r:1001-1012: d <- 1/sqrt(max(v, 0) + prior);
                # Vr <- crossprod(d * t(vectors))
                d = 1.0 / np.sqrt(np.where(w > 0, w, 0.0) + float(prior_var))
                H_inv = r_crossprod(d[:, None] * VT)
                return H_inv[np.ix_(sel, sel)]
            w_max = float(w.max()) if w.size > 0 else 0.0
            keep = (w > w_max * 1e-7) if w_max > 0 else np.zeros_like(w, dtype=bool)
            if not keep.any():
                return np.zeros((sel.size, sel.size))
            iv = np.zeros_like(w)
            iv[keep] = 1.0 / w[keep]
            H_inv = r_matprod(V, iv[:, None] * VT)
            return H_inv[np.ix_(sel, sel)]
        H_full = 0.5 * self._reml_hessian(rho, 0.0, include_log_phi=False)
        if self._L is not None:
            H_full = self._L.T @ H_full @ self._L
        H = 0.5 * (H_full + H_full.T)
        w, V = _r_eigen_sym(H)
        VT = np.ascontiguousarray(V.T)
        if prior_var is not None:
            d = 1.0 / np.sqrt(np.where(w > 0, w, 0.0) + float(prior_var))
            return r_crossprod(d[:, None] * VT)
        w_max = float(w.max()) if w.size > 0 else 0.0
        keep = (w > w_max * 1e-7) if w_max > 0 else np.zeros_like(w, dtype=bool)
        if not keep.any():
            return np.zeros((n_w, n_w))
        iv = np.zeros_like(w)
        iv[keep] = 1.0 / w[keep]
        return r_matprod(V, iv[:, None] * VT)

    def _compute_Vc2(self, rho, fit, Vr, sigma_squared):
        """Shim → free `_compute_Vc2`."""
        return _compute_Vc2(
            rho, fit, Vr, sigma_squared, L_pen=self._L, slots=self._slots, p=self.p
        )

    def _estimate_rank(self) -> int:
        """mgcv's fitting-rank estimate ``oo$rank.est`` — the
        identifiability check from ``gdiPK`` (gdi.c:1740-1758) on the
        augmented penalized problem.
        root Eb (``totalPenaltySpace``, gam.fit3.r:2661:
        ``St = Σ_k S_k/‖S_k‖_F``, which does not depend on the smoothing
        parameters), each part divided by its own Frobenius norm; then a
        pivoted QR of the stack and Cline-condition rank reduction at mgcv's
        ``rank.tol = √eps`` via :func:`_R_rank`.
        """
        X = self._X_full
        if self._fisher_w is not None:
            Xw = X * np.sqrt(self._fisher_w)[:, None]
        else:
            Xw = X
        rank, _drop, _R = _pls_rank_drop(Xw, self._slots, self.p)
        return rank

    def _mgcv_reml_scale(self, fit3, method) -> float | None:
        """mgcv's ``object$reml.scale``, the scale ``gam.vcomp`` prefers to
        ``sig2``: what gam.fit3 or gam.fit4 returned when the fit ran on
        those ports (the (RE)ML scale, given or estimated, Pearson's for
        P-(RE)ML, NA for the other scores; gam.fit3.r:609-641,
        gam.fit4.r:807), the same rule on the other fitters' scale, and None
        where mgcv's object carries none (am.fit's magic, bam's fREML)."""
        if fit3 is not None:
            v = fit3.get("reml.scale")
            return None if v is None else float(v)
        if (
            method not in ("REML", "ML", "P-REML", "P-ML")
            or getattr(self, "_used_magic", False)
            or getattr(self, "_method_in", None) == "fREML"
        ):
            return None
        log_phi = getattr(self, "_log_phi_hat", None)
        if log_phi is not None:
            return math.exp(log_phi)
        if self._scale_known_fit:
            return float(self._scale_fixed_value)
        return None

    def _compute_vcomp(
        self, rescale: bool = True, conf_lev: float = 0.95
    ) -> pl.DataFrame | None:
        """mgcv ``gam.vcomp`` (mgcv.r:4236-4330), one row per smooth
        penalty (paraPen's left out) and a last row for the scale.

        mgcv's ``scale`` is ``reml.scale`` when the fit has a finite one,
        else ``sig2``; ``rescale`` divides each smoothing parameter by its
        smooth's ``S.scale`` (an id group's first smooth's), and the
        variance components are ``scale/sp``. With an outer Hessian on an
        (RE)ML-type fit, mgcv reports ``exp(lsd)`` and the interval
        ``exp(lsd -/+ crit*sd.lsd)`` for each estimated smoothing parameter
        (and the scale when it was estimated), ``lsd = log(sqrt(vc))`` and
        ``sd.lsd`` from ``J V J'``, ``V`` the Hessian's pseudo-inverse.
        A penalty's row is its working parameter's (id-linked penalties
        share one); a fixed parameter's is ``sqrt(scale/full.sp)``, mgcv's
        ``all``, with no interval, and so is a known scale's
        ``sqrt(scale)``. Without a Hessian every row is ``sqrt(vc)`` with no
        interval. ``None`` when no smoothing parameter was estimated."""
        sp_w = np.array(np.atleast_1d(self.sp), dtype=float)
        if sp_w.size == 0:
            return None
        rs = getattr(self, "_reml_scale", None)
        scale = (
            rs if rs is not None and math.isfinite(rs) else float(self.sigma_squared)
        )
        slots = self._slots
        n_sl = len(slots)
        is_pp = [isinstance(sl.block, _ParaPenBlock) for sl in slots]
        # the working parameter of each slot (-1: fixed)
        if self._L is None:
            k_of = list(range(n_sl))
        else:
            Lm = np.asarray(self._L, dtype=float)
            k_of = [
                int(np.flatnonzero(Lm[j])[0]) if np.any(Lm[j] != 0.0) else -1
                for j in range(n_sl)
            ]
        full_sp = np.array(np.atleast_1d(self.full_sp), dtype=float)
        if rescale:
            proto: dict[int, float] = {}
            for j, sl in enumerate(slots):
                if is_pp[j]:
                    continue
                k = k_of[j]
                if k >= 0 and k not in proto:
                    proto[k] = float(sl.S_scale)
                    sp_w[k] = sp_w[k] / proto[k]
                full_sp[j] = full_sp[j] / (proto[k] if k >= 0 else float(sl.S_scale))
        vc = scale / sp_w
        vc_full = scale / full_sp
        names = [sl.block.label for j, sl in enumerate(slots) if not is_pp[j]]
        nan = float("nan")

        H = getattr(self, "_H_aug", None)
        if self.method in ("ML", "P-ML", "REML", "P-REML") and H is not None:
            H = np.asarray(H, dtype=float)
            scale_est = H.shape[1] > sp_w.size
            J = np.zeros(H.shape)
            J[np.arange(H.shape[0]), np.arange(H.shape[0])] = -0.5
            if scale_est:
                J[:, -1] = 0.5
                vc = np.append(vc, scale)
            ev, evec = _r_eigen_sym(H)
            ind = ev > float(np.max(ev)) * float(np.finfo(float).eps) ** 75
            iv = ev * 0.0
            iv[ind] = 1.0 / ev[ind]
            V = r_matprod(evec, iv[:, None] * np.ascontiguousarray(evec.T))
            V = r_matprod(r_matprod(J, V), np.ascontiguousarray(J.T))
            lsd = np.log(np.sqrt(vc))
            with np.errstate(invalid="ignore"):
                sd_lsd = np.sqrt(np.diag(V))
            if conf_lev <= 0.0 or conf_lev >= 1.0:
                conf_lev = 0.95
            crit = float(_nmath.qnorm5(1.0 - (1.0 - conf_lev) / 2.0))
            with np.errstate(over="ignore"):
                res = np.column_stack(
                    [
                        np.exp(lsd),
                        np.exp(lsd - crit * sd_lsd),
                        np.exp(lsd + crit * sd_lsd),
                    ]
                )
            scale_row = res[-1] if scale_est else np.array([math.sqrt(scale), nan, nan])
        else:
            res = np.column_stack(
                [np.sqrt(vc), np.full(vc.size, nan), np.full(vc.size, nan)]
            )
            scale_row = np.array([math.sqrt(scale), nan, nan])
        rows = [
            res[k_of[j]]
            if k_of[j] >= 0
            else np.array([math.sqrt(vc_full[j]), nan, nan])
            for j in range(n_sl)
            if not is_pp[j]
        ]
        tab = np.vstack(rows + [scale_row])
        return pl.DataFrame(
            {
                "name": names + ["scale"],
                "std_dev": tab[:, 0].tolist(),
                "lower": tab[:, 1].tolist(),
                "upper": tab[:, 2].tolist(),
            }
        )

    def pen_edf(self) -> pl.DataFrame | None:
        """Port of mgcv's ``pen.edf`` (mgcv.r:4181-4208): the effective
        degrees of freedom associated with each *smooth* penalty — the
        summed edf of the coefficients that penalty penalizes. Brilliant for
        ``t2`` smooths; hard to interpret for overlapping penalties. paraPen
        penalties are intentionally excluded (mgcv iterates ``x$smooth``
        only). Returns a ``(name, edf)`` frame, or ``None`` if the model has
        no smooths (mgcv returns ``NULL``)."""
        if not self._blocks:
            return None
        names: list[str] = []
        vals: list[float] = []
        for b, (a, bcol) in zip(self._blocks, self._block_col_ranges):
            if not b.S:
                continue
            multi = len(b.S) > 1
            edf_blk = self.edf[a:bcol]
            for j, S_j in enumerate(b.S):
                Sarr = np.asarray(S_j, dtype=float)
                ind = (Sarr != 0.0).any(axis=1)
                vals.append(float(edf_blk[ind].sum()))
                names.append(f"{b.label}{j + 1}" if multi else b.label)
        if not names:
            return None
        return pl.DataFrame({"name": names, "edf": vals})

    def _mgcv_residuals(self, y, eta, mu, am) -> np.ndarray:
        """mgcv's ``object$residuals``, which ``residuals.gam`` gives as the
        working residuals: ``am.fit``'s ``(y - offset) - (mu - offset)``
        (mgcv.r:2630-2631); gam.fit4's ``z - (eta - offset)`` with
        ``z = (eta - offset) - Deta.Deta2``, NA where not finite
        (gam.fit4.r:561-571); gam.fit3's ``z - (eta - offset)`` with ``z``
        the Fisher working response for a canonical link and the full
        Newton one otherwise, here at the final ``eta`` (gam.fit3.r:486-506,
        810-811) for a fit that did not run on the gam.fit3 port, whose own
        residuals take ``z`` from the loop's last iterate as R's do. am.fit
        and gam.fit3 give NA outside the rows with positive weight (and,
        for gam.fit3, nonzero ``mu.eta``)."""
        family = self.family
        wt = self._wt
        off = self._offset
        res = np.full(y.size, np.nan)
        if am is not None:
            good = wt > 0
            res[good] = (y[good] - off[good]) - (mu - off)[good]
            return res
        if self._family_mgcv_extended:
            e = eta - off
            dd = family.dDeta(y, mu, wt, family.get_theta(), 0)
            res = (e - np.asarray(dd["Deta.Deta2"], dtype=float)) - e
            res[~np.isfinite(res)] = np.nan
            return res
        link = family.link
        mev = link.mu_eta(eta)
        good = (wt > 0) & (mev != 0)
        mevg, mug, yg = mev[good], mu[good], y[good]
        e = (eta - off)[good]
        if family.is_canonical:
            z = e + (yg - mug) / mevg
        else:
            var_mug = family.variance(mu)[good]
            alpha = 1.0 + (yg - mug) * (
                family.dvar(mug) / var_mug + link.d2link(mug) * mevg
            )
            alpha[alpha == 0] = np.finfo(float).eps
            z = e + (yg - mug) / (mevg * alpha)
        res[good] = z - e
        return res

    def _deviance_residuals(self, y, mu, wt) -> np.ndarray:
        """``residuals.gam``'s deviance residuals for the fit's family."""
        return _deviance_residuals_of(self.family, y, mu, wt)

    def _family_residuals_kw(self) -> dict:
        """Extra keyword(s) for a family residuals hook: hooks may
        declare an optional ``prior_weights`` parameter (twlss's
        deviance residuals carry mgcv's ``object$prior.weights``,
        gamlss.r:2541) and an optional ``model`` parameter, the fitted
        model (mgcv's family residual functions take ``object``; cox.ph's
        score residuals read its ``Vp`` and term structure); the engine
        passes each one the hook declares."""
        import inspect

        try:
            params = inspect.signature(self.family.residuals).parameters
        except (TypeError, ValueError):
            return {}
        kw = {}
        if "prior_weights" in params:
            kw["prior_weights"] = self._wt
        if "model" in params:
            kw["model"] = self
        return kw

    def residuals_of(self, type: str = "deviance") -> np.ndarray:
        """GLM residuals of the requested ``type``.

        Mirrors ``residuals.glm`` / ``residuals.gam`` in R.

        Parameters
        ----------
        type : {"deviance", "pearson", "scaled.pearson", "working", "response"}
            - ``"deviance"`` (default): ``sign(y-μ)·√(per-obs deviance)``.
            - ``"pearson"``: ``(y-μ)·√wt / √V(μ)``.
            - ``"scaled.pearson"``: pearson / √φ̂ (mgcv residuals.gam,
              mgcv.r:3457).

            - ``"working"``: mgcv's ``object$residuals``, the fitting
              routine's working residuals (see :meth:`_mgcv_residuals`).
            - ``"response"``: ``y - μ``.

        A family with residuals of its own (the general families, ocat,
        betar, ziP, and gfam with such a member) computes them instead,
        with the types it has.
        """
        return self._residuals_for_y(self._y_arr, type)

    def _residuals_for_y(self, y, type: str) -> np.ndarray:
        """Residuals for an arbitrary response vector at the FITTED
        μ̂/weights — qq.gam's ``object$y <- yr`` substitution
        (plots.r:134/158) recomputes residuals exactly this way.
        A general family's own residuals (gaulss & co, with their (n, n_lp)
        fitted matrix) come first, as in ``residuals.gam``; then gfam's,
        when a member has its own; then :func:`_residuals_gam`."""
        fam_res = getattr(self.family, "residuals", None)
        if fam_res is not None:
            res = fam_res(y, self.fitted_values, type, **self._family_residuals_kw())
            # a residual matrix with column names (cox.ph's score and
            # Schoenfeld residuals) stays a frame
            return res if isinstance(res, pl.DataFrame) else np.asarray(res, float)
        y = np.asarray(y, dtype=float)
        mu = np.asarray(self.fitted_values, dtype=float)
        if isinstance(self.family, _gfam_family) and self.family.need_rsd:
            return self._gfam_residuals(y, mu, type)
        fv = None
        if isinstance(self.family, _ziP_family) and type in ("response", "deviance"):
            fv = self.predict(type="response")["fit"].to_numpy()
        return _residuals_gam(
            self.family,
            y,
            mu,
            self._wt,
            type,
            self._working_resid,
            self.sigma_squared,
            fv,
        )

    def _gfam_residuals(self, y, mu, type: str) -> np.ndarray:
        """gfam's ``residuals`` (gfam.r:460-482): ``object$residuals`` for
        ``"working"``; for any other type ``residuals.gam`` on each member's
        rows with the member's family, the fit's ``sig2`` kept. A ziP
        member's predictions are the fit's response predictions on its
        rows, which gfam's ``predict`` makes with ziP's."""
        rsd = np.asarray(self._working_resid, dtype=float).copy()
        if type == "working":
            return rsd
        wt = self._wt
        fv = None
        for f, ii, *_ in self.family._blocks(y.shape[0]):
            if fv is None and isinstance(f, _ziP_family):
                fv = self.predict(type="response")["fit"].to_numpy()
            rsd[ii] = _residuals_gam(
                f,
                y[ii],
                mu[ii],
                wt[ii],
                type,
                rsd[ii],
                self.sigma_squared,
                None if fv is None else fv[ii],
            )
        return rsd

    def predict(
        self,
        newdata: pl.DataFrame | None = None,
        type: str = "response",
        se_fit: bool = False,
        offset: np.ndarray | list | None = None,
        unconditional: bool = False,
        terms: str | list[str] | None = None,
        exclude: str | list[str] | None = None,
        iterms_type: int | None = None,
        block_size: int | None = None,
        newdata_guaranteed: bool = False,
        na_action: str | None = "na.pass",
    ):
        """Predict from the fitted GAM — :func:`predict.gam` parity.

        ``type='response'`` returns ``μ̂ = g⁻¹(X_new β̂ + offset)``;
        ``type='link'`` returns ``η̂ = X_new β̂ + offset``.

        Both return a ``pl.DataFrame`` with a ``fit`` column; with
        ``se_fit=True`` a second ``se.fit`` column is added. Link-scale SE
        is ``√diag(X · Vp · Xᵀ)`` (offset is constant so it doesn't affect
        SE); response-scale SE multiplies by ``|dμ/dη|`` (delta method,
        same as mgcv).

        ``type='terms'`` returns one column per model term (parametric
        terms by label, then smooths by label), each ``X_term · β̂_term``
        on the link scale; the intercept is never a column (mgcv attaches
        it as the ``"constant"`` attribute — here it's just ``coef[0]``)
        and the model offset is not included. ``se_fit=True`` appends
        ``se.{label}`` columns. ``type='iterms'`` is identical except
        constrained smooths' SEs include the uncertainty about the
        overall mean (mgcv's ``cmX`` construction); ``iterms_type=2``
        restricts that to the fixed-effects mean. ``iterms`` is not
        available for multi-formula fits (warns and falls back to
        ``terms``, like mgcv).

        ``terms=`` / ``exclude=`` (a label or list of labels) select model
        terms for ANY type, exactly like predict.gam: the columns of the
        prediction design belonging to de-selected terms are zeroed (for
        ``terms=`` the intercept is kept only if ``"(Intercept)"`` is
        listed), so link/response predictions become partial linear
        predictors; for ``type='terms'/'iterms'`` the output is
        additionally restricted to the requested columns — with mgcv's
        warn-and-ignore semantics when a requested label doesn't exist
        (the zeroing still applies; only the column selection is
        ignored).

        ``type='lpmatrix'`` returns the linear-predictor design matrix
        ``X_new`` as a raw ``np.ndarray`` — it's the SE building block, not
        a prediction, so the DataFrame wrapper would be misleading.
        ``se_fit=True`` is not allowed with ``type='lpmatrix'``.

        ``Vp`` is the Bayesian posterior covariance (``self.Vp``) — mgcv's
        default for ``se.fit`` since smoothing-parameter shrinkage makes the
        frequentist ``Ve`` over-confident at the posterior mode.
        ``unconditional=True`` uses the smoothing-parameter-uncertainty
        corrected ``self.Vc`` instead (predict.gam's ``unconditional``);
        for GCV fits the correction isn't available — mgcv warns and
        falls back to ``Vp``, and so does this.

        With ``newdata`` and a formula offset, the offset is re-evaluated
        against ``newdata`` (mirrors ``predict.gam``). Pass ``offset=`` to
        override or to add an offset on top of the formula offset.

        ``na_action`` handles missing values in newdata's REQUIRED
        predictor columns (response NAs are tolerated, mgcv's naresp
        dance): ``"na.pass"`` (default) evaluates the complete rows and
        returns NaN rows at the NA positions (mgcv's na.pass →
        model.frame(na.exclude) → napredict round trip, incl. NaN rows
        in the lpmatrix); ``"na.omit"``/``"na.exclude"`` drop those rows
        from the output; ``"na.fail"`` raises; ``None`` skips NA
        processing (mgcv's na.action=NULL). ``newdata_guaranteed=True``
        skips the newdata processing entirely (expression re-evaluation
        + NA handling — predict.gam's model.frame stage, mgcv.r:2822).
        ``block_size`` is predict.gam's: rows are predicted in blocks of
        that many (with ``newdata`` 1000 by default, ``< 1`` meaning all
        rows; without it one block), each block's products a BLAS call of
        its own, so results can differ across block sizes in the last
        bits, as in R.
        """
        if type not in ("link", "response", "lpmatrix", "terms", "iterms"):
            raise ValueError(
                "type must be 'link', 'response', 'lpmatrix', 'terms', or "
                f"'iterms'; got {type!r}"
            )
        if type == "lpmatrix" and se_fit:
            raise ValueError("se_fit=True is not allowed with type='lpmatrix'")
        if isinstance(terms, str):
            terms = [terms]
        if isinstance(exclude, str):
            exclude = [exclude]
        na_mask = None
        if newdata is not None:
            newdata, na_mask = self._process_predict_newdata(
                newdata, newdata_guaranteed, na_action
            )
        elif getattr(self, "na_action", "omit") == "exclude":
            # without newdata, napredict(object$na.action, .) (mgcv.r:2747)
            na_mask = ~self._na_mask
        if getattr(self, "_md", None) is not None:
            out = self._predict_general(
                newdata,
                type,
                se_fit,
                offset,
                unconditional,
                terms,
                exclude,
                preprocessed=True,
                block_size=block_size,
            )
            return _na_pass_expand(out, na_mask)

        # predict.gam with no newdata predicts on object$model through the
        # same machinery (mgcv.r:2763-2766): PredictMat on the fit frame,
        # whose design can differ from the fit-time one in the last bits.
        # Either way the offset is the formula's offset() terms on the rows
        # predicted (model.offset of the parametric model frame,
        # mgcv.r:3200); gam's offset argument does not enter a prediction.
        pred_data = self.data if newdata is None else newdata
        nrows = pred_data.height
        spans = _predict_spans(nrows, newdata is None, block_size, type)
        extra = None
        if offset is not None:
            extra = np.asarray(offset, dtype=float).flatten()
            if extra.shape != (nrows,):
                raise ValueError(f"offset must have length {nrows}, got {extra.shape}")
        groups = None
        if terms is not None or exclude is not None or type in ("terms", "iterms"):
            groups = self._term_column_groups()

        def block(a, b):
            # predict.gam's X and offs for rows a:b (mgcv.r:2911-3036)
            Xb, offb = self._predict_design_rows(pred_data.slice(a, b - a))
            if extra is not None:
                offb = offb + extra[a:b]
            if terms is not None or exclude is not None:
                # predict.gam zeroes the de-selected terms' design columns for
                # every type (mgcv.r:2993-3026) — partial linear predictors.
                Xb = _zero_terms_exclude(Xb, terms, exclude, *groups)
            return Xb, offb

        if type in ("lpmatrix", "terms", "iterms"):
            parts = [block(a, b)[0] for a, b in spans]
            X_new = parts[0] if len(parts) == 1 else np.vstack(parts)
            if type == "lpmatrix":
                # mgcv napredicts the lpmatrix too (NaN rows, mgcv.r:3303)
                return _na_pass_expand(X_new, na_mask)
            return _na_pass_expand(
                self._terms_frame(
                    X_new,
                    self._beta,
                    se_fit,
                    self._predict_V(unconditional) if se_fit else None,
                    type,
                    iterms_type,
                    terms,
                    exclude,
                    *groups,
                    spans=spans,
                ),
                na_mask,
            )

        # An extended family that defines `predict` (ocat's per-class
        # probabilities, ziP's E(y), gfam's per-family dispatch) gives the
        # response-scale fit and se itself, from {X, beta, off, Vb}
        # (mgcv.r:3216-3240).
        fam_predict = getattr(self.family, "predict", None)
        hooked = (
            type == "response"
            and fam_predict is not None
            and not isinstance(self.family, GeneralFamily)
        )
        V = self._predict_V(unconditional) if se_fit else None
        y_new = self._gfam_predict_y(newdata) if hooked else None
        fits, ses = [], []
        for Xb, offb, a, b, finite in _design_chunks(block, spans):
            if hooked:
                ffv = fam_predict(
                    se=se_fit,
                    X=Xb,
                    beta=self._beta,
                    off=offb,
                    Vb=V,
                    eta=None,
                    y=None if y_new is None else y_new[a:b],
                    lpi=None,
                )
                fits.append(np.asarray(ffv["fit"], dtype=float))
                if se_fit:
                    ses.append(np.asarray(ffv["se_fit"], dtype=float))
                continue
            # fit[start:stop] <- X%*%object$coefficients + offs, se0 <-
            # sqrt(pmax(0,rowSums((X%*%object$Vp)*X))) (mgcv.r:3201-3202)
            fit = r_matvec(Xb, self._beta, x_finite=finite) + offb
            if se_fit:
                se0 = _r_pred_se(Xb, V, x_finite=finite)
                if type == "response":
                    se0 = se0 * np.abs(self.family.link.mu_eta(fit))
                ses.append(se0)
            if type == "response":
                fit = self.family.link.linkinv(fit)
            fits.append(fit)
        fit = fits[0] if len(fits) == 1 else np.concatenate(fits)
        se = None
        if se_fit:
            se = ses[0] if len(ses) == 1 else np.concatenate(ses)
        if hooked:
            return _na_pass_expand(self._general_response_frame(fit, se), na_mask)
        out = {"fit": fit} if se is None else {"fit": fit, "se.fit": se}
        return _na_pass_expand(pl.DataFrame(out), na_mask)

    def _process_predict_newdata(
        self, newdata, newdata_guaranteed: bool, na_action: str | None
    ):
        """predict.gam's newdata stage (mgcv.r:2740-2830): intake
        normalization, smooth-arg expression re-evaluation and the
        na.action handling — shared by the single- and multi-formula
        rails (predict.bamd routes through the same stage via
        ``predict.gam(type="newdata")``).
        the dict→frame intake (mgcv.r:2822: "it's guaranteed!").
        """
        from ..formula import (  # local to avoid cycle
            _apply_smooth_arg_exprs,
            _smooth_arg_expr_map,
            normalize_data,
            referenced_columns,
        )

        newdata = normalize_data(newdata)
        if newdata_guaranteed:
            return newdata, None

        md = getattr(self, "_md", None)
        if md is not None:
            expr_map = {}
            for lp in md.lps:
                expr_map.update(_smooth_arg_expr_map(lp.expanded))
        else:
            expr_map = _smooth_arg_expr_map(self._expanded)
        if expr_map:
            newdata = _apply_smooth_arg_exprs(newdata, expr_map)

        if na_action is None:  # mgcv na.action=NULL
            return newdata, None
        act = _get_na_action(na_action)
        if md is not None:
            need = set()
            for lp in md.lps:
                need |= referenced_columns(lp.expanded)
        else:
            need = referenced_columns(self._expanded)
        need = [c for c in newdata.columns if c in need]
        if not need:
            return newdata, None
        bad = np.zeros(newdata.height, dtype=bool)
        for c in need:
            s = newdata[c]
            b = s.is_null().to_numpy()
            if s.dtype.is_float():
                b = b | s.is_nan().fill_null(True).to_numpy()
            bad |= np.asarray(b, dtype=bool).reshape(newdata.height, -1).any(axis=1)
        if not bad.any():
            return newdata, None
        if act == "na.fail":
            raise ValueError("missing values in newdata (na_action='na.fail')")
        keep = ~bad
        newdata = newdata.filter(pl.Series(keep))
        # na.pass re-expands the outputs; omit/exclude drop the rows
        # (mgcv.r:2750-2753's predict.lm-mimicking relabel: user
        # na.pass → na.exclude at model.frame + napredict re-insert;
        # user na.exclude → na.omit — dropped, no re-insert).
        return newdata, (bad if act == "na.pass" else None)

    def _predict_design_rows(self, newdata):
        """One block of predict.gam's design build: the parametric
        columns (coded on the fit's ``xlevels``) + every smooth's
        ``predict_mat``, the identifiability-drop column selection, and
        the formula ``offset(...)`` re-eval. Returns ``(X_new, off_new)``
        for exactly ``newdata.height`` rows."""
        from ..formula import materialize  # local to avoid cycle

        X_param = (
            materialize(
                self._expanded, newdata, basis_state=getattr(self, "_basis_state", None)
            )
            .to_numpy()
            .astype(float)
        )
        if getattr(self, "_drop_intercept_param", None) is not None:
            # drop.intercept fits: materialize rebuilds the intercept
            # column; delete it like the fit did (mgcv.r:1165-1171).
            X_param = np.delete(X_param, self._drop_intercept_param, axis=1)
        cols = [X_param]
        for b in self._blocks:
            if b.spec is None:
                raise RuntimeError(
                    f"smooth block {b.label!r} (cls={b.cls!r}) has no "
                    "BasisSpec; predict(newdata=...) requires every smooth "
                    "to carry one."
                )
            cols.append(np.asarray(b.spec.predict_mat(newdata), dtype=float))
        # column-major, as R holds it, so R's matprod takes it uncopied
        X_new = np.empty((X_param.shape[0], sum(c.shape[1] for c in cols)), order="F")
        j = 0
        for c in cols:
            X_new[:, j : j + c.shape[1]] = c
            j += c.shape[1]
        if self._keep_cols is not None:
            X_new = np.asfortranarray(X_new[:, self._keep_cols])
        n_new = X_new.shape[0]
        off_new = np.zeros(n_new)
        for off_node in self._expanded.offsets:
            blk = _eval_atom(off_node, newdata)
            off_new = off_new + blk.values.flatten().astype(float)
        return X_new, off_new

    def _newdata_response(self, newdata) -> np.ndarray | None:
        """predict.gam's ``get.var(yname, newdata)`` (mgcv.r:2782-2801):
        the response expression evaluated on ``newdata``, one column per
        argument of a ``cbind()`` response, or None when ``newdata`` lacks
        a variable it needs. A matrix response stops on any NA; a vector
        response keeps its NAs, for the family's ``predict`` to judge."""
        lhs = parse(self.formula[0]).lhs
        try:
            if isinstance(lhs, Call) and lhs.fn == "cbind" and not lhs.kwargs:
                y = np.column_stack(
                    [
                        _eval_lhs_series(a, newdata, "_v").to_numpy().astype(float)
                        for a in lhs.args
                    ]
                )
            else:
                return _eval_lhs_series(lhs, newdata, "_v").to_numpy().astype(float)
        except (KeyError, pl.exceptions.ColumnNotFoundError):
            return None
        if np.isnan(y).any():
            raise ValueError("no NAs allowed in response data for this model")
        return y

    def _gfam_predict_y(self, newdata) -> np.ndarray | None:
        """The ``y`` mgcv's predict.gam hands a family ``predict`` hook
        (mgcv.r:3174/3226): for gfam, the family-index vector — the
        second ``cbind`` arg evaluated on newdata (mgcv extracts the
        response from newdata by name, mgcv.r:2819), or the training
        index when predicting on the fit frame. ``None`` when
        unavailable — gfam then requires its stored fi to match the
        prediction length (gfam.r:490-492). Non-gfam families get
        ``None`` (ocat/ziP ignore y)."""
        if not isinstance(self.family, _gfam_family):
            return None
        if newdata is None:
            return self.data["_hea_gfam_fi"].to_numpy().astype(float)
        try:
            return (
                _eval_lhs_series(self._gfam_fi_expr, newdata, "_v")
                .to_numpy()
                .astype(float)
            )
        except Exception:  # noqa: BLE001
            return None

    def _predict_V(self, unconditional: bool) -> np.ndarray:
        """Covariance for prediction SEs: Vp, or Vc when unconditional
        (predict.gam's top-of-function swap; GCV fits warn and keep Vp)."""
        if not unconditional:
            return self.Vp
        if self.method in ("REML", "ML") or getattr(self, "_md", None) is not None:
            return self.Vc
        import warnings as _w

        _w.warn(
            "smoothness-uncertainty corrected covariance not "
            "available for GCV fits; using Vp (mgcv predict.gam "
            "does the same)",
            stacklevel=2,
        )
        return self.Vp

    def _term_column_groups(self):
        """Term → fit-space design-column map for predict's terms machinery."""
        md = getattr(self, "_md", None)
        plabels: list[str] = []
        pidx: list[np.ndarray] = []
        icols: list[int] = []
        if md is not None:
            for j, lp in enumerate(md.lps):
                asgn = np.asarray(lp.param_assign or [], dtype=int)
                pstart = int(md.pstart[j])
                icols.extend((pstart + np.flatnonzero(asgn == 0)).tolist())
                for i, t in enumerate(lp.expanded.terms, start=1):
                    plabels.append(t.label if j == 0 else f"{t.label}.{j}")
                    pidx.append(pstart + np.flatnonzero(asgn == i))
            slabels = [b.label for b in md.blocks]
            sranges = list(md.block_col_ranges)
        else:
            asgn = np.asarray(getattr(self, "_param_assign", []) or [], dtype=int)
            if self._keep_cols is not None and asgn.size:
                asgn = asgn[self._keep_cols[: asgn.size]]
            icols.extend(np.flatnonzero(asgn == 0).tolist())
            for i, t in enumerate(self._expanded.terms, start=1):
                plabels.append(t.label)
                pidx.append(np.flatnonzero(asgn == i))
            slabels = [b.label for b in self._blocks]
            sranges = list(self._block_col_ranges)
        return (plabels, pidx, np.asarray(icols, dtype=int), slabels, sranges)

    def _terms_frame(
        self,
        X,
        beta,
        se_fit,
        V,
        type_,
        iterms_type,
        terms,
        exclude,
        plabels,
        pidx,
        icols,
        slabels,
        sranges,
        spans=None,
    ):
        """type="terms"/"iterms" assembly (predict.gam mgcv.r:3041-3103 +
        the trailing terms=/exclude= column selection at 3257-3284), each
        product made per row block of ``spans`` (one block if ``None``).

        A parametric term's column is ``X[,ii] %*% coef[ii]``, a smooth's
        ``X[,first:last] %*% coef[first:last] + Xoff[,k]`` (zero: hea has no
        term-specific offsets), each standard error ``sqrt(pmax(0,
        rowSums((X %*% Vp) * X)))`` over the term's columns. For
        ``"iterms"`` a constrained smooth's standard error is over every
        column, the others set to ``cmX`` (``cmX[-(1:nsdf)] <- 0`` for
        ``iterms_type = 2``) divided by the smooth's ``meanL1`` when it has
        one.
        """
        beta = np.asarray(beta, dtype=float)
        if spans is None:
            spans = [(0, X.shape[0])]
        fit_cols: dict[str, np.ndarray] = {}
        se_cols: dict[str, np.ndarray] = {}
        for lab, idx in zip(plabels, pidx):
            if idx.size == 0:
                continue
            Xi = X[:, idx]
            fit_cols[lab] = _blockwise(spans, r_matvec, Xi, beta[idx])
            if se_fit:
                se_cols[lab] = _blockwise(spans, _r_pred_se, Xi, V[np.ix_(idx, idx)])
        blocks = (
            self._md.blocks if getattr(self, "_md", None) is not None else self._blocks
        )
        for (lab, (a, b)), blk in zip(zip(slabels, sranges), blocks):
            Xs = X[:, a:b]
            fit_cols[lab] = _blockwise(spans, r_matvec, Xs, beta[a:b]) + 0.0
            if not se_fit:
                continue
            constrained = blk.spec is not None and blk.spec.absorb is not None
            if type_ == "iterms" and constrained:
                cmX = np.zeros(X.shape[1])
                cmX[: self._cmX.shape[0]] = self._cmX
                if iterms_type == 2:
                    cmX[self.p_param :] = 0.0
                mean_l1 = blk.spec.mean_l1

                def se_iterms(Xb, a=a, b=b, cmX=cmX, mean_l1=mean_l1):
                    X1 = np.tile(cmX, (Xb.shape[0], 1))
                    if mean_l1 is not None:
                        X1 = X1 / mean_l1
                    X1[:, a:b] = Xb[:, a:b]
                    return _r_pred_se(X1, V)

                se_cols[lab] = _blockwise(spans, se_iterms, X)
            else:
                se_cols[lab] = _blockwise(spans, _r_pred_se, Xs, V[a:b, a:b])
        names = list(fit_cols.keys())
        import warnings as _w

        if terms is not None:
            if any(t not in names for t in terms):
                _w.warn("non-existent terms requested - ignoring", stacklevel=3)
            else:
                names = list(terms)
        if exclude is not None:
            if any(e not in fit_cols for e in exclude):
                _w.warn("non-existent exclude terms requested - ignoring", stacklevel=3)
            else:
                names = [n for n in names if n not in exclude]
        out = {n: fit_cols[n] for n in names}
        if se_fit:
            for n in names:
                out[f"se.{n}"] = se_cols[n]
        return pl.DataFrame(out)

    def _predict_general(
        self,
        newdata,
        type,
        se_fit,
        offset,
        unconditional,
        terms=None,
        exclude=None,
        preprocessed=False,
        block_size=None,
    ):
        """Multi-LP predict (general families): mgcv's predict.gam
        returns an (n, n_lp) matrix per type — hea returns a DataFrame
        with one column per linear predictor, named ``fit``,
        ``fit.{j}`` (and ``se.fit``/``se.fit.{j}``), matching the
        ``.{j}`` coefficient-name suffix convention. Each linear predictor
        is ``X[,ind] %*% coef[ind] + offs[[j]]`` with its standard error
        ``sqrt(pmax(0, rowSums((X[,ind] %*% Vp[ind,ind]) * X[,ind])))``
        (mgcv.r:3140-3146), per row block.
        """
        if offset is not None:
            raise NotImplementedError(
                "offset= is not supported for multi-formula gam predict; "
                "put offset(...) atoms in the per-LP formulas."
            )
        md = self._md
        if newdata is None:
            # predict.gam predicts on object$model (mgcv.r:2763-2766): the
            # design rebuilt from the fit's data, the fit's offsets.
            X_new, _ = _multi_lpmatrix(md, self.data)
            if getattr(self, "_drop_intercept_col", None) is not None:
                X_new = np.delete(X_new, self._drop_intercept_col, axis=1)
            offs = list(md.offsets)
        else:
            from ..formula import _eval_atom, normalize_data

            newdata_n = newdata if preprocessed else normalize_data(newdata)
            X_new, _ = _multi_lpmatrix(md, newdata_n)
            if getattr(self, "_drop_intercept_col", None) is not None:
                X_new = np.delete(X_new, self._drop_intercept_col, axis=1)
            offs = []
            for lp in md.lps:
                if lp.expanded.offsets:
                    off_j = np.zeros(newdata_n.height)
                    for off_node in lp.expanded.offsets:
                        blk = _eval_atom(off_node, newdata_n)
                        off_j = off_j + blk.values.flatten().astype(float)
                    offs.append(off_j)
                else:
                    offs.append(None)
        if type == "iterms":
            import warnings as _w

            _w.warn(
                "type iterms not available for multiple predictor cases", stacklevel=3
            )
            type = "terms"
        if terms is not None or exclude is not None or type == "terms":
            groups = self._term_column_groups()
        if terms is not None or exclude is not None:
            X_new = _zero_terms_exclude(X_new, terms, exclude, *groups)
        spans = _predict_spans(X_new.shape[0], newdata is None, block_size, type)
        if type == "terms":
            return self._terms_frame(
                X_new,
                self._beta,
                se_fit,
                self._predict_V(unconditional) if se_fit else None,
                "terms",
                None,
                terms,
                exclude,
                *groups,
                spans=spans,
            )
        if type == "lpmatrix":
            return X_new

        K = len(md.lpi)
        beta = np.asarray(self._beta, dtype=float)
        V = self.Vp
        if unconditional:
            V = self.Vc  # general fits are always REML
        # mgcv's predict.gam dispatches response-scale prediction to the
        # family's own `predict` hook when it defines one (mgcv.r:3171-3198):
        # e.g. gammals returns (mean, σ) — its mean is e^{η₁}, not the
        # per-LP linkinv — with delta-method SEs, and a hook may emit a
        # different column count than n_lp. Link/terms scales never use it.
        fam_predict = getattr(self.family, "predict", None)
        if type == "response" and fam_predict is not None:
            if newdata is None:
                y_new = np.asarray(md.y, dtype=float)
            else:
                y_new = self._newdata_response(newdata_n)
            fits, ses = [], []
            for a, b in spans:
                ffv = fam_predict(
                    se=se_fit,
                    X=X_new[a:b],
                    beta=beta,
                    off=[None if o is None else o[a:b] for o in offs],
                    Vb=V,
                    lpi=md.lpi,
                    y=None if y_new is None else y_new[a:b],
                )
                fits.append(np.asarray(ffv["fit"], dtype=float))
                if se_fit:
                    ses.append(np.asarray(ffv["se_fit"], dtype=float))
            return self._general_response_frame(
                np.concatenate(fits), np.concatenate(ses) if se_fit else None
            )
        fits = []
        ses = []
        for j in range(K):
            cols = np.asarray(md.lpi[j], dtype=int)
            Xj = X_new[:, cols]
            eta_j = _blockwise(spans, r_matvec, Xj, beta[cols]) + (
                0.0 if offs[j] is None else offs[j]
            )
            if se_fit:
                se_j = _blockwise(spans, _r_pred_se, Xj, V[np.ix_(cols, cols)])
            if type == "response":
                mu_j = self.family.links[j].linkinv(eta_j)
                fits.append(mu_j)
                if se_fit:
                    ses.append(np.abs(self.family.links[j].mu_eta(eta_j)) * se_j)
            else:
                fits.append(eta_j)
                if se_fit:
                    ses.append(se_j)
        return self._general_response_frame(
            np.column_stack(fits), np.column_stack(ses) if se_fit else None
        )

    @staticmethod
    def _general_response_frame(fit, se) -> pl.DataFrame:
        """Pack a general-family prediction into hea's per-LP DataFrame
        (``fit``, ``fit.{j}`` + ``se.fit``/``se.fit.{j}``). Accepts a
        1-D or (n, c) ``fit`` — a ``family.predict`` hook may return a
        different column count than ``n_lp`` (mgcv.r:3180)."""
        fit = np.asarray(fit, dtype=float)
        if fit.ndim == 1:
            fit = fit[:, None]
        c = fit.shape[1]
        cols_out: dict = {}
        for j in range(c):
            cols_out["fit" if j == 0 else f"fit.{j}"] = fit[:, j]
        if se is not None:
            se = np.asarray(se, dtype=float)
            if se.ndim == 1:
                se = se[:, None]
            for j in range(c):
                cols_out["se.fit" if j == 0 else f"se.fit.{j}"] = se[:, j]
        return pl.DataFrame(cols_out)

    def vis(
        self,
        view: tuple[str, str] | list[str] | None = None,
        cond: dict | None = None,
        n_grid: int = 30,
        type: str = "link",
        se: bool = False,
        too_far: float = 0.0,
    ) -> VisResult:
        """2D model-surface viewer — :func:`vis.gam` parity.

        Builds an ``n_grid × n_grid`` grid over two ``view`` covariates, each
        over the range of its ``var_summary`` (a factor's levels through
        ``fac.seq``), holds every other variable at its ``var_summary``
        median or most frequent level, calls :meth:`predict` on the grid,
        and returns the surface as a :class:`VisResult` (which carries a
        ``.plot()`` method). A parametric matrix variable is held at its
        column medians, where vis.gam's ``ma[2]`` holds every column at the
        second column's median.

        Parameters
        ----------
        view : tuple of 2 str, optional
            Pair of covariate names to vary. If ``None``, the first two
            variables of ``var_summary`` that are not matrices and take more
            than one value.
        cond : dict, optional
            Override the typical-value default for any non-view variable, e.g.
            ``cond={"sex": "M", "age": 50}``.
        n_grid : int
            Grid resolution per axis (default 30, matching mgcv).
        type : {"link", "response"}
            Scale of the returned fit/SE — ``"link"`` is η̂, ``"response"``
            applies the inverse link.
        se : bool
            If ``True``, also compute pointwise SE on the grid.
        too_far : float
            Mask grid points whose normalized distance to any data point
            exceeds this threshold (replaces fit/se with ``NaN``). 0 = no
            masking. Mirrors mgcv's ``exclude.too.far``.
        """
        if type not in ("link", "response"):
            raise ValueError(f"type must be 'link' or 'response'; got {type!r}")

        vsum = self.var_summary
        vs = self._var_summary()

        def _varies(v) -> bool:
            if isinstance(v, _VsFactor):
                return len(v.levels) > 1
            return v.ndim == 1 and len(np.unique(v)) > 1

        if view is None:
            view = [name for name, v in vsum.items() if _varies(v)][:2]
            if len(view) < 2:
                raise ValueError(
                    "Model does not seem to have enough terms to do anything useful"
                )
        else:
            view = list(view)
            if len(view) != 2 or sum(v in vsum for v in view) != 2:
                raise ValueError(f"view variables must be one of {', '.join(vsum)}")
            for v in view:
                if not isinstance(vsum[v], _VsFactor) and vsum[v].ndim != 1:
                    raise ValueError(
                        "Don't know what to do with parametric terms that are "
                        "not simple numeric or factor variables"
                    )
            if not all(_varies(vsum[v]) for v in view):
                raise ValueError(
                    "View variables must contain more than one value. "
                    f"view = c({view[0]},{view[1]})."
                )

        m1 = _grid_axis(vsum[view[0]], n_grid)
        m2 = _grid_axis(vsum[view[1]], n_grid)
        n1, n2 = len(m1), len(m2)

        # R's row order, v1 <- rep(m1, n.grid) and v2 <- rep(m2, each):
        # the constraint's qr.qty rounds each row by its place in the matrix
        v1 = np.tile(m1, n2)
        v2 = np.repeat(m2, n1)
        n_pts = n1 * n2

        cond = dict(cond or {})
        cols: dict[str, object] = {}
        for name in vsum:
            if name == view[0]:
                cols[name] = v1
            elif name == view[1]:
                cols[name] = v2
            else:
                held = cond[name] if name in cond else vs[name]
                if isinstance(vsum[name], np.ndarray) and vsum[name].ndim == 2:
                    cols[name] = np.tile(np.asarray(held, dtype=float), (n_pts, 1))
                else:
                    cols[name] = np.repeat(held, n_pts)

        new_df = pl.DataFrame(
            {
                k: (v if isinstance(v, pl.Series) else pl.Series(k, v))
                for k, v in cols.items()
            }
        )
        for name in new_df.columns:
            if name not in self.data.columns:
                continue
            src = self.data[name]
            if src.dtype != new_df[name].dtype:
                new_df = new_df.with_columns(new_df[name].cast(src.dtype))

        if se:
            pred_df = self.predict(new_df, type=type, se_fit=True)
            fit = pred_df["fit"].to_numpy()
            se_arr = pred_df["se.fit"].to_numpy()
        else:
            fit = self.predict(new_df, type=type, se_fit=False)["fit"].to_numpy()
            se_arr = None

        if too_far > 0.0:
            mask = _too_far_mask(
                v1, v2, self.data[view[0]], self.data[view[1]], too_far
            )
            fit = np.array(fit, dtype=float, copy=True)
            fit[mask] = np.nan
            if se_arr is not None:
                se_arr = np.array(se_arr, dtype=float, copy=True)
                se_arr[mask] = np.nan

        fit_grid = np.asarray(fit, dtype=float).reshape(n1, n2, order="F")
        se_grid = (
            np.asarray(se_arr, dtype=float).reshape(n1, n2, order="F")
            if se_arr is not None
            else None
        )
        return VisResult(
            view=(view[0], view[1]),
            m1=np.asarray(m1),
            m2=np.asarray(m2),
            fit=fit_grid,
            se=se_grid,
            type=type,
        )

    def get_difference(
        self,
        comp: dict,
        cond: dict | None = None,
        rm_ranef: bool | str | list | None = True,
        se: bool = True,
        f: float = 1.96,
        sim_ci: bool = False,
        n_sim: int = 10_000,
        rng: np.random.Generator | int | None = None,
        print_summary: bool = False,
    ) -> DiffResult:
        """Estimate the difference between two conditions of a fitted GAM —
        :func:`itsadug::get_difference` parity. The numerical engine behind
        :meth:`plot_diff`; call this directly if you want the difference table
        without plotting.

        Builds two prediction grids that differ only in ``comp``, takes the
        link-scale design-matrix difference ``X1 − X2``, and returns
        ``(X1 − X2) β̂`` together with pointwise and (optionally)
        simultaneous confidence bands.

        Parameters
        ----------
        comp : dict
            ``{predictor: (level_a, level_b)}``. The difference is fit-at-A
            minus fit-at-B. itsadug allows ≥ 2 levels and silently keeps the
            first two — same here, with a warning.
        cond : dict, optional
            Other variables held at user-specified values. Length-1 entries
            broadcast across the grid; length-N entries (e.g. the x-axis
            covariate inside :meth:`plot_diff`) define the grid axis. Any
            variables not in ``comp`` or ``cond`` are held at the typical
            value (median for numeric, mode for factor — same as mgcv's
            ``variable.summary``). Variables that overlap with ``comp``
            keys are dropped from ``cond`` with a warning.
        rm_ranef : bool, str, list of str, or None
            Smooth labels whose columns are zeroed in the design matrix
            before computing the difference. ``True`` (default, matching
            itsadug) zeros every smooth with ``null.space.dim == 0`` —
            ``bs="re"`` random effects, ``bs="fs"`` factor smooths, ``bs=
            "sz"`` sum-to-zero interactions. ``False``/``None`` zeros
            nothing. A string or list selects by label-substring AND
            null-space-0 (intersection — itsadug's two-pass grep). Note:
            until GAMM support lands, models won't carry null-space-0
            smooths so ``rm_ranef=True`` is a no-op.
        se : bool
            Compute pointwise CI half-width ``f · √diag((X1−X2) Vp (X1−X2)ᵀ)``.
        f : float
            SE multiplier for the pointwise CI. ``1.96`` ≈ 95%, ``2.58`` ≈ 99%.
            Also drives the ``sim_ci`` envelope's coverage probability via
            ``prob = 1 − round(2·(1 − Φ(f)), 2)`` (itsadug's exact rule —
            the ``round(·, 2)`` snaps 1.96 → 0.95, 2.58 → 0.99).
        sim_ci : bool
            Add a simultaneous CI envelope (Wood 2017 §6.10). Uses
            ``self.Vc`` (mgcv's ``unconditional=TRUE`` covariance) for the
            posterior draws. ``n.grid`` is bumped to ≥ 200 by
            :meth:`plot_diff`; this method itself trusts the caller.
        n_sim : int
            Number of MVN draws for the simultaneous envelope. Default
            10,000, matching itsadug.
        rng : int | RMersenneTwister | RGenerator | numpy Generator | None
            RNG for the simultaneous ``mgcv::rmvn`` draws. ``None`` uses the
            process-global R stream (set via :func:`hea.R.set_seed`, as in
            R+itsadug where ``set.seed()`` precedes the draws). An int seeds a
            fresh R Mersenne-Twister, reproducing R's ``set.seed(int)`` draws.
            A numpy ``Generator`` is also accepted but is *not* R-consistent.
        print_summary : bool
            Print a per-variable summary of the conditions used (mirror of
            itsadug's ``print.summary``).
        """
        if not isinstance(comp, dict) or len(comp) == 0:
            raise ValueError(
                "comp must be a non-empty dict, e.g. comp={'Group': ('A', 'B')}"
            )
        cond = dict(cond) if cond else {}

        cols_data = self.data.columns
        bad = [k for k in comp if k not in cols_data]
        if bad:
            raise ValueError(
                f"Grouping predictor(s) not found in model: {', '.join(bad)}"
            )
        for k, v in list(comp.items()):
            if not hasattr(v, "__len__") or len(v) < 2:
                raise ValueError(
                    f"Provide two levels for {k!r} to calculate the difference."
                )
            if len(v) > 2:
                import warnings as _w

                _w.warn(
                    f"More than two levels provided for predictor {k!r}. "
                    "Only first two levels are being used.",
                    stacklevel=2,
                )

        for k in [k for k in cond if k in comp]:
            import warnings as _w

            _w.warn(
                f"Predictor {k!r} specified in comp and cond. "
                "(The value in cond will be ignored.)",
                stacklevel=2,
            )
            cond.pop(k)

        su = self._var_summary()
        new_cond1: dict[str, object] = {}
        new_cond2: dict[str, object] = {}
        for var in su:
            if var in comp:
                v = comp[var]
                new_cond1[var] = [v[0]]
                new_cond2[var] = [v[1]]
            elif var in cond:
                vals = cond[var]
                if not hasattr(vals, "__len__") or isinstance(vals, str):
                    vals = [vals]
                new_cond1[var] = list(vals)
                new_cond2[var] = list(vals)
            else:
                typ = su[var]
                new_cond1[var] = [typ]
                new_cond2[var] = [typ]
        for var in cond:
            if var not in new_cond1:
                vals = cond[var]
                if not hasattr(vals, "__len__") or isinstance(vals, str):
                    vals = [vals]
                new_cond1[var] = list(vals)
                new_cond2[var] = list(vals)

        newd1 = _expand_grid(new_cond1)
        newd2 = _expand_grid(new_cond2)
        newd1 = _coerce_schema(newd1, self.data)
        newd2 = _coerce_schema(newd2, self.data)

        p1 = np.asarray(self.predict(newd1, type="lpmatrix"), dtype=float)
        p2 = np.asarray(self.predict(newd2, type="lpmatrix"), dtype=float)

        if rm_ranef is False:
            rm_ranef = None
        cancelled: list[str] = []
        if rm_ranef is not None:
            ns0_classes = ("re.smooth.spec", "fs.interaction", "sz.interaction")
            ns0_blocks = [
                (b, rng_)
                for b, rng_ in zip(self._blocks, self._block_col_ranges)
                if b.cls in ns0_classes
            ]
            if rm_ranef is True:
                target_labels = [b.label for b, _ in ns0_blocks]
            else:
                if isinstance(rm_ranef, str):
                    rm_ranef_list = [rm_ranef]
                else:
                    rm_ranef_list = list(rm_ranef)
                target_labels = [
                    b.label
                    for b, _ in ns0_blocks
                    if any(s in b.label for s in rm_ranef_list)
                ]
            for b, (a, bcol) in ns0_blocks:
                if b.label in target_labels:
                    p1[:, a:bcol] = 0.0
                    p2[:, a:bcol] = 0.0
                    cancelled.append(b.label)

        # itsadug 2.5's arithmetic: as.vector(p %*% coef(model)) and
        # f * sqrt(rowSums((p %*% vcov(model)) * p)), unclamped
        p = p1 - p2
        diff = r_matvec(p, self._beta)
        ci = None
        if se:
            with np.errstate(invalid="ignore"):
                ci = f * np.sqrt(r_rowsums_xvx(p, self.Vp))

        # --- simultaneous CI (Wood 2017 §6.10 / Marra & Wood 2012) ----------
        sim_ci_arr = None
        crit_val = None
        if sim_ci:
            Vb = self.Vc  # unconditional=TRUE covariance
            with np.errstate(invalid="ignore"):
                se_fit = np.sqrt(r_rowsums_xvx(p, Vb))
            rng_obj = _resolve_sim_rng(rng)
            mu0 = np.zeros(Vb.shape[0])
            sim = rng_obj.multivariate_normal(mu0, Vb, size=n_sim)
            simDev = r_matprod(p, np.ascontiguousarray(sim.T))
            absDev = np.abs(simDev / se_fit[:, None])
            masd = absDev.max(axis=0)
            prob = 1.0 - _nmath.fround(2.0 * (1.0 - float(_nmath.pnorm5(f))), 2)
            crit_val = float(r_quantile(masd, prob, type=8)[0])
            sim_ci_arr = crit_val * se_fit

        if print_summary:
            print(
                _format_difference_summary(
                    comp=comp,
                    cond=cond,
                    su=su,
                    cancelled=cancelled,
                    rm_ranef=rm_ranef,
                    sim_ci=sim_ci,
                    f=f,
                )
            )

        levels1 = ".".join(str(comp[k][0]) for k in comp)
        levels2 = ".".join(str(comp[k][1]) for k in comp)
        comp_label = f"{', '.join(f'{k}={tuple(v)[:2]}' for k, v in comp.items())}"

        grid_out = newd1.drop(*[c for c in comp if c in newd1.columns])

        return DiffResult(
            xvar=None,
            grid=grid_out,
            difference=diff,
            f=f if se else None,
            ci=ci,
            sim_ci=sim_ci_arr,
            crit=crit_val,
            comp_label=comp_label,
            levels=(levels1, levels2),
            rm_ranef_cancelled=cancelled,
        )

    def plot_diff(
        self,
        view: str,
        comp: dict,
        cond: dict | None = None,
        se: float = 1.96,
        sim_ci: bool = False,
        n_grid: int = 100,
        rm_ranef: bool | str | list | None = True,
        mark_diff: bool = True,
        col: str = "black",
        col_diff: str = "red",
        transform_view=None,
        n_sim: int = 10_000,
        rng: np.random.Generator | int | None = None,
        print_summary: bool = False,
        ax=None,
        figsize: tuple | None = None,
        xlim: tuple | None = None,
        ylim: tuple | None = None,
        xlab: str | None = None,
        ylab: str | None = None,
        title: str | None = None,
        hide_label: bool = False,
        shade: bool = True,
        alpha: float = 0.25,
    ):
        """Plot the predicted difference between two conditions —
        :func:`itsadug::plot_diff` parity.

        Builds an n_grid grid over ``view``, calls :meth:`get_difference` to
        get the link-scale ``(X1 − X2) β̂`` curve plus its CI, plots the
        curve with a CI band, and (when ``mark_diff=True``) overlays the
        x-windows where the band excludes zero.

        Parameters
        ----------
        view : str
            Name of the x-axis covariate. The grid is
            ``np.linspace(min, max, n_grid)`` over the data column (NaNs
            dropped). itsadug only takes the first element if ``view`` is
            a vector and warns; the 2D analogue is :meth:`plot_diff2`.
        comp : dict
            Same as :meth:`get_difference`: ``{predictor: (level_a, level_b)}``.
        cond : dict, optional
            Other variables to hold fixed. If ``view`` is included here,
            ``cond[view]`` overrides the auto-built grid (with a warning),
            matching itsadug's behavior.
        se : float
            SE multiplier for the pointwise CI band. ``> 0`` draws the band;
            ``≤ 0`` plots only the curve. Default ``1.96`` (≈ 95% pointwise).
        sim_ci : bool
            Use the simultaneous-CI envelope (Wood 2017 §6.10) instead of
            the pointwise band for the visual band and the
            ``mark_diff`` window detection. itsadug bumps ``n_grid`` to
            at least 200 when this is on — same here.
        n_grid : int
            Grid resolution. Bumped to ≥ 200 if ``sim_ci=True`` (matches
            itsadug — fewer points underestimate the simultaneous critical
            value).
        rm_ranef, n_sim, rng, print_summary : passed through.
        mark_diff : bool
            Shade the x-windows where the CI excludes 0 with vertical dotted
            guides + a top-of-axis tick (matching itsadug's
            ``addInterval`` + ``abline`` combo).
        col, col_diff, transform_view, xlim, ylim, xlab, ylab, title,
        hide_label, shade, alpha : visual knobs.

        Returns the matplotlib ``Axes``.
        """
        if sim_ci:
            n_grid = max(n_grid, 200)

        if view not in self.data.columns:
            raise ValueError(
                f"view variable {view!r} not in data; available: "
                f"{list(self.data.columns)}"
            )
        cond = dict(cond) if cond else {}

        if view in cond:
            import warnings as _w

            _w.warn(
                f"Predictor {view!r} specified in view and cond. Values in "
                f"cond being used, rather than the whole range of {view!r}.",
                stacklevel=2,
            )
        else:
            col_view = self.data[view].drop_nulls().to_numpy().astype(float)
            if col_view.size == 0:
                raise ValueError(f"view variable {view!r} has no non-null values")
            cond[view] = np.linspace(col_view.min(), col_view.max(), n_grid)
        if xlim is not None:
            if len(xlim) != 2:
                import warnings as _w

                _w.warn(
                    "Invalid xlim values specified. Argument xlim is being ignored.",
                    stacklevel=2,
                )
            else:
                cond[view] = np.linspace(xlim[0], xlim[1], n_grid)

        result = self.get_difference(
            comp=comp,
            cond=cond,
            rm_ranef=rm_ranef,
            se=(se > 0),
            f=(se if se > 0 else 1.96),
            sim_ci=sim_ci,
            n_sim=n_sim,
            rng=rng,
            print_summary=print_summary,
        )
        result.xvar = view

        x = np.asarray(result.grid[view].to_numpy(), dtype=float).copy()
        if transform_view is not None:
            try:
                x = np.asarray([transform_view(xi) for xi in x], dtype=float)
            except Exception as exc:
                raise RuntimeError(
                    "Error: the function specified in transform_view cannot be "
                    "applied to x-values, because infinite or missing values "
                    "are not allowed."
                ) from exc
            if not np.all(np.isfinite(x)):
                raise RuntimeError(
                    "Error: the function specified in transform_view cannot be "
                    "applied to x-values, because infinite or missing values "
                    "are not allowed."
                )

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize or (6, 4))

        diff = result.difference
        band = result.sim_ci if (sim_ci and result.sim_ci is not None) else result.ci

        if se > 0 and band is not None and shade:
            ax.fill_between(
                x, diff - band, diff + band, color=col, alpha=alpha, linewidth=0
            )
        ax.plot(x, diff, color=col, linewidth=1.5)
        ax.axhline(0.0, color="gray", linewidth=0.6, linestyle="-")

        regions = (
            result.regions(use_sim_ci=sim_ci)
            if mark_diff and band is not None
            else None
        )
        if regions:
            _ymin, _ymax = ax.get_ylim()
            for start, end in regions:
                ax.axvline(start, color=col_diff, linestyle=":", linewidth=1)
                ax.axvline(end, color=col_diff, linestyle=":", linewidth=1)
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            for start, end in regions:
                ax.plot(
                    [start, end],
                    [0.0, 0.0],
                    transform=trans,
                    color=col_diff,
                    linewidth=2.0,
                    clip_on=False,
                    solid_capstyle="butt",
                )

        if title is None:
            title = f"Difference {result.levels[0]} − {result.levels[1]}"
        ax.set_title(title)
        lhs = self.formula.split("~", 1)[0].strip()
        if ylab is None:
            ylab = f"Est. difference in {lhs}"
        if xlab is None:
            xlab = view
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        if ylim is not None:
            ax.set_ylim(ylim)
        if xlim is not None and len(xlim) == 2:
            ax.set_xlim(xlim)

        if not hide_label:
            label = "difference"
            if rm_ranef not in (None, False) and result.rm_ranef_cancelled:
                label += ", excl. random"
            if sim_ci:
                label += ", simult.CI"
            ax.text(
                0.99,
                0.985,
                label,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="#595959",
            )

        if print_summary:
            if regions:
                print(f"\n{view} window(s) of significant difference(s):")
                for s, e in regions:
                    print(f"\t{s:f} - {e:f}")
            else:
                print("\nDifference is not significant.")

        return ax

    def plot_diff2(
        self,
        view: tuple[str, str] | list[str],
        comp: dict,
        cond: dict | None = None,
        se: float = 1.96,
        n_grid: int = 30,
        rm_ranef: bool | str | list | None = True,
        plot_ci: bool = False,
        sim_ci: bool = False,
        n_sim: int = 10_000,
        rng: np.random.Generator | int | None = None,
        show_diff: bool = False,
        alpha_diff: float = 0.5,
        col_diff: str = "white",
        color: str = "RdBu_r",
        col: str = "black",
        ci_col: tuple[str, str] = ("red", "green"),
        n_levels: int = 10,
        too_far: float = 0.0,
        print_summary: bool = False,
        ax=None,
        figsize: tuple | None = None,
        xlim: tuple | None = None,
        ylim: tuple | None = None,
        zlim: tuple | None = None,
        xlab: str | None = None,
        ylab: str | None = None,
        title: str | None = None,
        hide_label: bool = False,
        add_color_legend: bool = True,
    ):
        """Plot the predicted difference *surface* between two conditions —
        :func:`itsadug::plot_diff2` parity.

        2D analogue of :meth:`plot_diff`: builds an ``n_grid × n_grid``
        grid over ``view``, calls :meth:`get_difference` over the joint
        grid, and renders ``(X1 − X2) β̂`` as a colored heatmap with
        overlaid contour lines. With ``plot_ci=True``, dotted contours of
        ``diff − CI`` (``ci_col[0]``) and ``diff + CI`` (``ci_col[1]``)
        are drawn at the same level set — itsadug's ``plotCI=TRUE`` style.

        Parameters
        ----------
        view : (str, str)
            Pair of x- and y-axis covariate names. Both must be numeric in
            the data. itsadug silently uses only the first two if more are
            given; we mirror that with a warning.
        comp : dict
            Same as :meth:`get_difference`: ``{predictor: (level_a, level_b)}``.
        cond : dict, optional
            Other variables to hold fixed. If a ``view`` name is included
            here, ``cond[v]`` overrides the auto-built linspace (with a
            warning), matching itsadug.
        se : float
            SE multiplier for the pointwise CI used by ``plot_ci``. Default
            ``1.96`` (≈ 95% pointwise). ``≤ 0`` disables CI computation;
            ``plot_ci`` is silently a no-op in that case.
        n_grid : int
            Per-axis grid resolution. Default 30 (matches itsadug).
        rm_ranef : bool, str, list of str, or None
            Same as :meth:`get_difference`.
        plot_ci : bool
            Overlay dotted contours of ``diff ± CI`` at the same levels as
            the bold contour — itsadug's ``plotCI``. Default ``False``.
        sim_ci : bool
            Use a simultaneous CI envelope (Wood 2017 §6.10) instead of the
            pointwise band — itsadug's ``sim.ci``. Wider, controls the
            family-wise type-I rate over the surface. Both ``plot_ci`` and
            the ``show_diff`` mask read this band when ``sim_ci=True``.
        n_sim : int
            Number of MVN draws for the simultaneous envelope. Default
            10,000 (matches itsadug). Ignored when ``sim_ci=False``.
        rng : int | RMersenneTwister | RGenerator | numpy Generator | None
            RNG for the simultaneous ``mgcv::rmvn`` draws (see
            :meth:`get_difference`). ``None`` uses the :func:`hea.R.set_seed`
            global R stream; an int seeds a fresh R Mersenne-Twister.
        show_diff : bool
            Overlay a translucent mask on grid cells where the CI excludes
            0 — itsadug's ``show.diff``. The mask uses the simultaneous
            band when ``sim_ci=True``, the pointwise band otherwise. The
            "significant" region is exactly the union of where ``diff −
            CI > 0`` and ``diff + CI < 0``.
        alpha_diff : float
            Opacity of the ``show_diff`` mask in ``[0, 1]``. Default 0.5.
            Mirrors itsadug's ``alpha.diff``.
        col_diff : str
            Color of the ``show_diff`` mask. Default ``"white"`` so it
            washes out the heatmap's "significant" cells; pass any
            matplotlib color (hex, name, RGB tuple). Mirrors itsadug's
            ``col.diff``.
        color : str
            Matplotlib colormap for the heatmap. Default ``"RdBu_r"``
            (diverging). itsadug's default is ``topo.colors``; pick
            whichever cmap suits the data — diverging is recommended for
            differences so 0 sits at the cmap's neutral.
        col : str
            Color for the bold-contour overlay on the difference itself.
        ci_col : (str, str)
            Lower / upper-band contour colors when ``plot_ci=True`` —
            matches itsadug's ``ci.col`` default.
        n_levels : int
            Approximate number of contour levels. ``f̂`` and ``f̂±CI``
            share a single ``MaxNLocator(nbins=n_levels)`` level set so
            level values line up across the three layers.
        too_far : float
            Mask grid points whose normalized distance to the nearest
            data point exceeds this threshold (mgcv's ``exclude.too.far``).
            ``0`` (default) = no masking. itsadug's ``plot_diff2`` doesn't
            mask either, but it's useful for irregular boundaries.
        print_summary : bool
            Pass-through to :meth:`get_difference`.
        ax : matplotlib Axes | None
            Where to draw. ``None`` builds a new figure / axes.
        figsize : (float, float) | None
            Only used when creating a new figure.
        xlim, ylim : (float, float) | None
            Range for the auto-built grid (mirror of itsadug). ``None``
            (default) uses the data range with NaNs dropped.
        zlim : (float, float) | None
            Color-scale limits. ``None`` (default) uses ``[-m, m]`` if the
            difference straddles 0 (so a diverging cmap is centered);
            otherwise the diff's range.
        xlab, ylab : str | None
            Axis labels — default to the view names.
        title : str | None
            Plot title — default ``"Difference {levels[0]} − {levels[1]}"``.
        hide_label : bool
            Suppress the small "difference [, excl. random]" annotation.
        add_color_legend : bool
            Draw a colorbar to the right. Default ``True``.

        Returns the matplotlib ``Axes``.
        """
        import warnings as _w

        from matplotlib.ticker import MaxNLocator

        view = list(view)
        if len(view) < 2:
            raise ValueError("view must contain two predictor names for plot_diff2")
        if len(view) > 2:
            _w.warn(
                f"view has {len(view)} entries; plot_diff2 only uses the "
                f"first two ({view[0]!r}, {view[1]!r}).",
                stacklevel=2,
            )
            view = view[:2]
        xvar, yvar = view[0], view[1]
        for v in (xvar, yvar):
            if v not in self.data.columns:
                raise ValueError(
                    f"view variable {v!r} not in data; available: "
                    f"{list(self.data.columns)}"
                )
        cond = dict(cond) if cond else {}

        def _build_axis(name, lim, lim_name):
            if name in cond:
                _w.warn(
                    f"Predictor {name!r} specified in view and cond. Values "
                    f"in cond being used, rather than the whole range of "
                    f"{name!r}.",
                    stacklevel=3,
                )
                return
            arr = self.data[name].drop_nulls().to_numpy().astype(float)
            if arr.size == 0:
                raise ValueError(f"view variable {name!r} has no non-null values")
            cond[name] = np.linspace(arr.min(), arr.max(), n_grid)
            if lim is not None:
                if len(lim) != 2:
                    _w.warn(
                        f"Invalid {lim_name} values specified. Argument "
                        f"{lim_name} is being ignored.",
                        stacklevel=3,
                    )
                else:
                    cond[name] = np.linspace(lim[0], lim[1], n_grid)

        _build_axis(xvar, xlim, "xlim")
        _build_axis(yvar, ylim, "ylim")

        result = self.get_difference(
            comp=comp,
            cond=cond,
            rm_ranef=rm_ranef,
            se=(se > 0),
            f=(se if se > 0 else 1.96),
            sim_ci=sim_ci,
            n_sim=n_sim,
            rng=rng,
            print_summary=print_summary,
        )

        g = result.grid
        x_arr = g[xvar].to_numpy().astype(float)
        y_arr = g[yvar].to_numpy().astype(float)
        Nx = len(np.asarray(cond[xvar]))
        Ny = len(np.asarray(cond[yvar]))
        if Nx * Ny != len(result.difference):
            raise RuntimeError(
                f"plot_diff2: grid reshape mismatch "
                f"(expected {Nx}*{Ny}={Nx * Ny}, got {len(result.difference)})"
            )
        sort_idx = np.lexsort([y_arr, x_arr])  # primary key is the LAST one
        Z = result.difference[sort_idx].reshape(Nx, Ny)
        ci_src = result.sim_ci if sim_ci else result.ci
        CI_mat = ci_src[sort_idx].reshape(Nx, Ny) if ci_src is not None else None

        x_axis = np.asarray(cond[xvar], dtype=float)
        y_axis = np.asarray(cond[yvar], dtype=float)
        if too_far > 0.0:
            XXm, YYm = np.meshgrid(x_axis, y_axis, indexing="ij")
            mask = _too_far_mask(
                XXm.flatten(),
                YYm.flatten(),
                self.data[xvar],
                self.data[yvar],
                too_far,
            ).reshape(Nx, Ny)
            Z = np.where(mask, np.nan, Z)
            if CI_mat is not None:
                CI_mat = np.where(mask, np.nan, CI_mat)

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize or (6, 5))

        XX, YY = np.meshgrid(x_axis, y_axis, indexing="xy")
        Zp = Z.T

        if zlim is None:
            zmin_d = float(np.nanmin(Z)) if np.isfinite(Z).any() else 0.0
            zmax_d = float(np.nanmax(Z)) if np.isfinite(Z).any() else 0.0
            if zmin_d < 0 < zmax_d:
                m = max(-zmin_d, zmax_d)
                zlim_used = (-m, m)
            else:
                zlim_used = (zmin_d, zmax_d)
        else:
            zlim_used = (float(zlim[0]), float(zlim[1]))

        im = ax.pcolormesh(
            XX,
            YY,
            Zp,
            cmap=color,
            shading="auto",
            vmin=zlim_used[0],
            vmax=zlim_used[1],
        )

        if plot_ci and CI_mat is not None:
            zmin_b = float(np.nanmin(Z - CI_mat))
            zmax_b = float(np.nanmax(Z + CI_mat))
        else:
            zmin_b = float(np.nanmin(Z)) if np.isfinite(Z).any() else 0.0
            zmax_b = float(np.nanmax(Z)) if np.isfinite(Z).any() else 0.0
        if np.isfinite(zmin_b) and np.isfinite(zmax_b) and zmin_b < zmax_b:
            levels = MaxNLocator(
                nbins=max(int(n_levels), 1),
                steps=[1, 2, 5, 10],
            ).tick_values(zmin_b, zmax_b)
        else:
            levels = None

        if levels is not None:
            cs = ax.contour(
                XX,
                YY,
                Zp,
                levels=levels,
                colors=col,
                linestyles="solid",
                linewidths=0.8,
            )
            ax.clabel(cs, inline=True, fontsize=8, fmt="%g")
            if plot_ci and CI_mat is not None:
                ax.contour(
                    XX,
                    YY,
                    Zp - CI_mat.T,
                    levels=levels,
                    colors=ci_col[0],
                    linestyles=":",
                    linewidths=0.6,
                )
                ax.contour(
                    XX,
                    YY,
                    Zp + CI_mat.T,
                    levels=levels,
                    colors=ci_col[1],
                    linestyles=":",
                    linewidths=0.6,
                )

        if show_diff and CI_mat is not None:
            sig = ((Zp - CI_mat.T > 0) | (Zp + CI_mat.T < 0)).astype(float)
            ax.contourf(
                XX,
                YY,
                np.where(sig > 0.5, 1.0, np.nan),
                levels=[0.5, 1.5],
                colors=[col_diff],
                alpha=float(alpha_diff),
            )

        if add_color_legend:
            plt.colorbar(im, ax=ax)

        if title is None:
            title = f"Difference {result.levels[0]} − {result.levels[1]}"
        ax.set_title(title)
        ax.set_xlabel(xlab if xlab is not None else xvar)
        ax.set_ylabel(ylab if ylab is not None else yvar)
        if xlim is not None and len(xlim) == 2:
            ax.set_xlim(xlim)
        if ylim is not None and len(ylim) == 2:
            ax.set_ylim(ylim)

        if not hide_label:
            label = "difference"
            if rm_ranef not in (None, False) and result.rm_ranef_cancelled:
                label += ", excl. random"
            ax.text(
                0.99,
                0.985,
                label,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="#595959",
            )

        return ax

    def _var_summary(self) -> dict:
        """The value vis.gam and itsadug's ``get_difference`` hold a
        variable at, from ``var_summary``: a number's median, a factor's
        most frequent level, a parametric matrix's column medians."""
        out: dict = {}
        for name, v in self.var_summary.items():
            if isinstance(v, _VsFactor):
                out[name] = v.level
            elif v.ndim == 2:
                out[name] = v[0]
            else:
                out[name] = float(v[1])
        return out

    def _family_display_name(self) -> str:
        """Family display string. Extended families' ``postproc`` (run
        once at fit time, stashed on ``self._postproc``) relabels with
        the fitted θ — e.g. mgcv reports ``Scaled t(5,0.3)`` rather
        than ``scat`` once a ``scat()`` fit has converged. Families
        without a ``family_name`` key keep the default ``family.name``.
        """
        pp = getattr(self, "_postproc", None)
        if pp and pp.get("family_name") is not None:
            return str(pp["family_name"])
        return self.family.name

    def _print_score(self) -> tuple[str, float]:
        """The ``{method} score:`` label + value of print.gam (= ``x$method`` +
        ``x$gcv.ubre``). REML/ML report the Laplace criterion (hea stores 2×);
        P-REML/P-ML the Pearson-Laplace variant; bam's fREML keeps its label;
        GACV.Cp (scale est) reports GACV; otherwise UBRE (known scale) or GCV."""
        if self.method == "P-REML":
            return "P-REML", self.REML_criterion / 2.0
        if self.method == "P-ML":
            return "P-ML", self.ML_criterion / 2.0
        if self.method == "REML":
            label = "fREML" if getattr(self, "_method_in", None) == "fREML" else "REML"
            return label, self.REML_criterion / 2.0
        if self.method == "ML":
            return "ML", self.ML_criterion / 2.0
        if self.method == "GACV.Cp" and not self._scale_known_fit:
            return "GACV", self.GCV_score
        return ("UBRE" if self._scale_known_fit else "GCV"), self.GCV_score

    def __repr__(self) -> str:
        # mgcv print.gam (mgcv.r:2443-2467): family block → Formula → per-smooth
        # estimated edf (round-4/3-sig, 7 per line, ``total =``) → method score
        # → optional rank. Family/link/formula displays mirror summary()'s
        # multi-LP handling (one link name per LP, one formula per line).
        if getattr(self.family, "is_general", False):
            link_disp = " ".join(link.name for link in self.family.links)
        else:
            link_disp = self.family.link.name
        formulas = (
            self.formula if isinstance(self.formula, (list, tuple)) else [self.formula]
        )

        out = [
            "",
            f"Family: {self._family_display_name()} ",
            f"Link function: {link_disp} ",
            "",
            "Formula:",
            *[str(f) for f in formulas],
        ]

        if not self._blocks:
            out.append(f"Total model degrees of freedom {_r_cat_num(self.edf_total)} ")
        else:
            edf_per = [r_sum(self.edf[a:bcol]) for (a, bcol) in self._block_col_ranges]
            edf_str = _format_edf_vector(edf_per)
            out.append("")
            out.append("Estimated degrees of freedom:")
            line = ""
            for i, s in enumerate(edf_str, start=1):
                line += s + " "
                if i % 7 == 0:
                    out.append(line)
                    line = ""
            line += f" total = {_r_cat_num(round(self.edf_total, 2))} "
            out.append(line)

        label, score = self._print_score()
        score_line = f"{label} score: {_r_cat_num(score)}     "
        p = len(self.coef)
        if self.rank is not None and self.rank < p:
            score_line += f"rank: {self.rank}/{p}"
        out.append("")
        out.append(score_line)
        return "\n".join(out)

    def __str__(self) -> str:
        return self.__repr__()

    def _pterms_rows(
        self,
        freq: bool = False,
        dispersion: float | None = None,
        raw: bool = False,
    ) -> list[tuple]:
        """mgcv summary.gam's pTerms block (mgcv.r:3928-3977): one joint
        Wald test per whole parametric term — a factor's columns are
        tested together, which the per-coefficient p.table can't do.

        Returns ``(label, df, stat, p)`` rows, with ``raw`` the Wald
        statistic itself (summary.gam's ``pTerms.chi.sq``) appended. ``stat`` is Chi.sq with a
        pchisq p-value when ``est.disp`` is FALSE (known scale, or any
        ``dispersion=`` override), else F = Chi.sq/df with
        pf(·, df, residual.df) (mgcv's est.disp dispatch; residual.df =
        n − Σedf). The covariance is ``Vp`` (summary.gam's default
        ``freq=FALSE``) or ``Ve`` under ``freq=True`` (mgcv.r:3890),
        rescaled by ``dispersion/sig2`` when a dispersion is supplied
        (mgcv.r:3895-3899); each term block is pseudo-inverted at
        rank.tol = √eps with the resulting rank as the df
        (:func:`_wald_pinv`), so dropped (rank-deficient) coefficients —
        zero rows in report space — reduce the df exactly like mgcv.

        Written list-generic over linear predictors like mgcv
        (``pterms <- if (is.list(object$pterms)) ... else list(...)``,
        mgcv.r:3930): one entry for a single linear predictor. With
        several, formula j ≥ 2 terms get mgcv's ``.{j-1}`` label suffix
        (mgcv.r:3939) and per-LP (assign, pstart) blocks feed the same
        loop. The intercept (assign 0) is never a term — mgcv's
        convention. mgcv's printed surface for this table is
        ``anova.gam``, not ``print.summary.gam`` — hea's ``anova()``
        consumes these rows; ``summary()``'s print output is unchanged.
        """
        md = getattr(self, "_md", None)
        if md is not None:
            pterms_list = [
                (
                    [t.label for t in lp.expanded.terms],
                    list(lp.param_assign or []),
                    int(md.pstart[j]),
                )
                for j, lp in enumerate(md.lps)
            ]
        else:
            pterms_list = [
                (
                    [t.label for t in self._expanded.terms],
                    list(getattr(self, "_param_assign", []) or []),
                    0,
                )
            ]
        est_disp = (not bool(self._scale_known_fit)) and dispersion is None
        residual_df = float(np.shape(self._y_arr)[0]) - r_sum(self.edf)

        # summary.gam's covmat: Ve when freq else Vp (mgcv.r:3890), under
        # an override dispersion * (covmat / sig2) — in report
        # (original-p) space: zero rows/cols at dropped columns (mgcv
        # reinserts zeros for dropped coefficients).
        covmat = self.Ve if freq else self.Vp
        if dispersion is not None:
            covmat = float(dispersion) * (covmat / float(self.sigma_squared))
        if self._keep_cols is not None:
            keep = self._keep_cols
            Vp_rep = np.zeros((keep.size, keep.size))
            Vp_rep[np.ix_(keep, keep)] = covmat
        else:
            Vp_rep = covmat
        beta = self._beta_report

        rank_tol = float(np.finfo(float).eps) ** 0.5
        rows: list[tuple[str, int, float, float]] = []
        for j, (labels, asgn, pstart) in enumerate(pterms_list):
            asgn = np.asarray(asgn, dtype=int)
            for i, label in enumerate(labels, start=1):
                idx = pstart + np.flatnonzero(asgn == i)
                if idx.size == 0:
                    continue
                b = beta[idx]
                V = Vp_rep[np.ix_(idx, idx)]
                if idx.size == 1:
                    nb = 1
                    with np.errstate(divide="ignore", invalid="ignore"):
                        chi = float((1.0 / V[0, 0]) * b[0] * b[0])
                else:
                    Vi, nb = _wald_pinv(V, idx.size, rank_tol)
                    chi = float(
                        r_matprod(r_matprod(b.reshape(1, -1), Vi), b.reshape(-1, 1))[
                            0, 0
                        ]
                    )
                lab = label if j == 0 else f"{label}.{j}"
                if not est_disp:
                    pv = float(_dist.pchisq(chi, nb, lower_tail=False))
                    row = (lab, nb, chi, pv)
                else:
                    stat = c_div(chi, float(nb))
                    pv = (
                        float(_dist.pf(stat, nb, residual_df, lower_tail=False))
                        if residual_df > 0
                        else float("nan")
                    )
                    row = (lab, nb, stat, pv)
                rows.append((*row, chi) if raw else row)
        return rows

    def summary(
        self,
        digits: int = 4,
        freq: bool = False,
        dispersion: float | None = None,
        re_test: bool = True,
    ) -> SummaryGam:
        """mgcv's ``summary.gam``: the parametric coefficients' table, the
        whole-term tests of the parametric terms, the smooths' approximate
        significance, r-squared, deviance explained and the smoothing
        criterion; its repr is ``print.summary.gam`` at ``digits``.
        ``freq=True`` takes the frequentist ``Ve`` instead of the Bayesian
        ``Vp`` for the parametric tests (smooth tests always use ``Vp``).
        ``dispersion=`` replaces the scale: every covariance is rescaled
        by ``dispersion/sig2`` and the tests take their known-scale forms
        (z, Chi.sq). ``re_test=False`` leaves the random-effect and fully
        penalized smooths out of the smooth table (summary.gam's
        ``re.test``)."""
        return SummaryGam(
            self, dispersion=dispersion, freq=freq, re_test=re_test, digits=digits
        )

    _set_frame_rows = _lm._set_frame_rows
    _na_pad = _lm._na_pad
    _na_pad_frame = _lm._na_pad_frame

    def _model_frame(self, formula, data, subset, na_action, **extra):
        """gam's ``model.frame`` call (mgcv.r:2268-2280; bam.r's alike):
        over the model's variables (every formula's, responses included)
        and the ``extra`` columns (``(weights)``, ``(offset)``, bam's
        ``(AR.start)``), ``subset`` keeps its rows, then ``na.action``
        drops (``omit``, ``exclude``), stops at (``fail``) or keeps
        (``pass``) those with an NA. Records R's ``na.action`` and the
        frame's rows of ``data``, which ``naresid``/``napredict`` pad by.
        Returns the frame's data, the extra columns cut to its rows, and
        the data as given, which ``variable.summary`` reads."""
        na = _NA_ACTIONS.get(str(na_action))
        if na is None:
            raise ValueError("unrecognised na.action")
        self.na_action = na
        data = normalize_data(data)
        given = data
        n0 = data.height
        cols: dict = {}
        for k, v in extra.items():
            if v is None:
                cols[k] = None
                continue
            a = np.asarray(v)
            if a.dtype.kind in "iuf":
                a = a.astype(float)
            a = a.reshape(-1)
            if a.shape[0] != n0:
                raise ValueError(f"variable lengths differ (found for '({k})')")
            cols[k] = a
        rows = np.arange(n0)
        if subset is not None:
            rows = np.asarray(
                _subset_keep(n0, _resolve_subset(subset, data)), dtype=np.intp
            )
            data = data[rows]
            cols = {k: (None if a is None else a[rows]) for k, a in cols.items()}
        self._n_full = data.height
        keep = np.ones(data.height, dtype=bool)
        if na != "pass":
            forms = formula if isinstance(formula, (list, tuple)) else [formula]
            for f in forms:
                keep &= _model_frame_keep_mask(str(f), data)
            for a in cols.values():
                if a is not None and a.dtype.kind == "f":
                    keep &= ~np.isnan(a)
            if na == "fail" and not keep.all():
                raise ValueError("missing values in object")
        self._na_mask = keep
        self._set_frame_rows(rows, keep)
        if not keep.all():
            data = data.filter(pl.Series(keep))
            cols = {k: (None if a is None else a[keep]) for k, a in cols.items()}
        if data.height < 2:
            raise ValueError("Not enough (non-NA) data to do anything meaningful")
        return data, cols, given

    @property
    def _reported_method(self) -> str:
        """mgcv's ``b$method`` — the criterion actually optimized, which is what
        ``gam.check`` prints (plots.r:300) and what ``summary.gam`` labels its
        score line with.
        """
        m = getattr(self, "_method_in", None) or self.method
        if m in ("GCV.Cp", "GACV.Cp"):
            if self._scale_known_fit:
                return "UBRE"
            return "GACV" if m == "GACV.Cp" else "GCV"
        return m

    def _k_check(
        self,
        subsample: int = 5000,
        n_rep: int = 400,
        seed: int | RMersenneTwister | None = None,
    ) -> pl.DataFrame | None:
        """mgcv's ``k.check`` (plots.r:182-262): for each smooth, its
        coefficient count ``k'``, its edf, the k-index and a permutation
        p-value. The deviance residuals, a ``subsample`` of them drawn when
        there are more, are put in the order of the smooth's covariate (the
        three nearest neighbours by ``nearest`` for several covariates, whose
        distances a tensor product first rescales by its mean absolute
        gradient along each); the k-index is half the mean squared
        difference between neighbouring residuals over ``mean(rsd^2)``, the
        p-value the share of ``n_rep`` shuffles giving a smaller one. A
        factor covariate, a matrix argument or an ``fs`` smooth whose first
        covariate is its factor gives NaN. ``seed`` is ``set.seed``'s, or an
        ``RMersenneTwister`` to continue; the subsample and shuffles are R's
        ``sample`` draws."""
        from ._kdtree import nearest

        if not self._blocks:
            return None
        rsd = np.asarray(self.residuals_of("deviance"), dtype=float)
        r_rng = _r_stream(seed)
        n = self.data.height
        rows = np.arange(n)
        if n > subsample:
            rows = np.asarray(r_rng.sample_int(n, subsample), dtype=np.int64)
            rsd = rsd[rows]
        nr = rsd.size
        beta = np.asarray(self.coefficients, dtype=float)
        out_rows: list[tuple[str, float, float, float, float]] = []
        for b, (a, bcol) in zip(self._blocks, self._block_col_ranges):
            kc = float(bcol - a)
            edf_b = r_sum(self.edf[a:bcol])
            term = list(b.term)
            nc = len(term) - 1 if b.cls == "fs.interaction" else len(term)
            ok = True
            cols: list[np.ndarray] = []
            for v in term[:nc]:
                s_ = self.data[v] if v in self.data.columns else None
                if s_ is None or is_matrix_col(s_):
                    ok = False
                    break
                if s_.dtype == pl.Boolean:
                    s_ = s_.cast(pl.Float64)
                if not s_.dtype.is_numeric():
                    ok = False
                    break
                cols.append(s_.to_numpy().astype(float)[rows])
            if not ok:
                out_rows.append((b.label, kc, edf_b, float("nan"), float("nan")))
                continue
            ve = np.empty(n_rep)
            if nc == 1:
                e = np.diff(rsd[np.argsort(cols[0], kind="stable")])
                v_obs = r_mean(e * e) / 2
                for i in range(n_rep):
                    e = np.diff(rsd[np.asarray(r_rng.sample_int(nr, nr))])
                    ve[i] = r_mean(e * e) / 2
            else:
                dat = np.column_stack(cols)
                if b.cls in ("tensor.smooth", "t2.smooth"):
                    bk = beta[a:bcol].reshape(-1, 1)

                    def _f(X, _b=b, _bk=bk, _names=tuple(term[:nc])):
                        df = pl.DataFrame({t: X[:, j] for j, t in enumerate(_names)})
                        return r_matprod(
                            self._block_predict_mat(_b, df, apply_by=False), _bk
                        )[:, 0]

                    f0 = _f(dat)
                    gr_f = np.zeros(nc)
                    for i in range(nc):
                        datp = dat.copy()
                        dx = (np.max(dat[:, i]) - np.min(dat[:, i])) / 1000
                        datp[:, i] = datp[:, i] + dx
                        gr_f[i] = r_mean(np.abs(_f(datp) - f0)) / dx
                    for i in range(nc):
                        dat[:, i] = dat[:, i] - np.min(dat[:, i])
                        dat[:, i] = gr_f[i] * dat[:, i] / np.max(dat[:, i])
                ni, _dist = nearest(3, dat)
                e = np.concatenate([rsd - rsd[ni[:, j]] for j in range(3)])
                v_obs = r_mean(e * e) / 2
                for i in range(n_rep):
                    rsdr = rsd[np.asarray(r_rng.sample_int(nr, nr))]
                    e = np.concatenate([rsdr - rsdr[ni[:, j]] for j in range(3)])
                    ve[i] = r_mean(e * e) / 2
            p_val = r_mean_int(ve < v_obs)
            k_index = v_obs / r_mean(rsd * rsd)
            out_rows.append((b.label, kc, edf_b, float(k_index), float(p_val)))

        return pl.DataFrame(
            {
                "": [r[0] for r in out_rows],
                "k'": [r[1] for r in out_rows],
                "edf": [r[2] for r in out_rows],
                "k-index": [r[3] for r in out_rows],
                "p-value": [r[4] for r in out_rows],
            }
        )

    def check(
        self,
        type: str = "deviance",
        k_sample: int = 5000,
        k_rep: int = 200,
        seed: int | None = None,
        plots: bool = True,
        rep: int = 0,
        level: float = 0.9,
        s_rep: int = 10,
    ) -> None:
        """mgcv-style ``gam.check``: diagnostic plots + convergence text +
        ``k.check`` table.

        With ``plots=True`` (default — gam.check always plots) draws
        mgcv's 2×2 panel first (``plot_check``: qq.gam, residuals vs
        linear predictor, residual histogram, response vs fitted), then
        prints:

        - Method / optimizer line.
        - Convergence status, iterations, gradient range.
        - Score and scale at the optimum.
        - Hessian positive-definiteness and eigenvalue range.
        - Per-smooth basis-dimension check table from ``_k_check``.

        Parameters
        ----------
        type : {"deviance", "pearson", "response"}
            Residual type for the plots; ``k.check`` always uses the
            deviance residuals, as mgcv's does.
        k_sample : int
            Maximum residuals to use for the basis check
            (mgcv's ``k.sample``).
        k_rep : int
            Permutation reps for the k-check p-value
            (mgcv's ``k.rep``).
        seed : int | None
            ``set.seed(seed)`` before mgcv's ``gam.check``: one stream for
            ``qq.gam``'s randomization, drawn with or without ``plots``,
            then ``k.check``'s subsample and shuffles. ``None`` uses a fresh
            seed each call.
        plots : bool
            Draw the 2×2 diagnostic panel (``plot_check``).
        rep, level, s_rep
            Passed to ``qq_gam`` (see there).
        """
        mt = _r_stream(seed)
        if plots:
            self.plot_check(type=type, rep=rep, level=level, s_rep=s_rep, seed=mt)
        else:
            self._qq_gam_quantiles(
                type=type, rep=rep, level=level, s_rep=s_rep, seed=mt
            )
        out: list[str] = []

        # --- method / optimizer header (plots.r:300) ---
        method_label = self._reported_method
        info = self._outer_info
        # `object$optimizer` (mgcv.r:2426): `if (G$am && !(method %in%
        # c("REML","ML","P-ML","P-REML"))) "magic" else optimizer`. A REPORTING
        # rule, not a record of which rail ran — mgcv forces outer looping for
        # GACV.Cp (mgcv.r:1933) yet still labels an additive-model fit "magic",
        # and it overrides the user's `optimizer=` argument. `G$am` is
        # Gaussian + identity (mgcv.r:2327). bam's own rails (bgam.fitd's
        # ("perf","chol"), bam.r:784; the fast-REML ("perf","newton"), :1249)
        # set `_rail_optimizer` and win, since bam labels outside this rule.
        raw_method = getattr(self, "_method_in", None) or self.method
        is_am = (
            isinstance(self.family, Gaussian)
            and getattr(self.family.link, "name", None) == "identity"
        )
        optimizer = getattr(self, "_rail_optimizer", None)
        if optimizer is None:
            if is_am and raw_method not in ("REML", "ML", "P-ML", "P-REML"):
                optimizer = ("magic",)
            elif (info or {}).get("conv") in (
                "full convergence",
                "iteration limit reached",
            ) and getattr(self.family, "available_derivs", 2) == 0:
                optimizer = ("efs",)
            else:
                optimizer = getattr(self, "optimizer", None) or ("outer", "newton")
        if isinstance(optimizer, str):
            optimizer = (optimizer,)
        out.append(f"Method: {method_label}   Optimizer: {' '.join(optimizer)}")

        # --- convergence info (plots.r:301-329) ---
        # mgcv branches on ``b$optimizer[2]``: the newton/bfgs report below, or
        # a plain dump of whatever the rail recorded. bam's discrete
        # ("perf","chol") and fast-REML rails take the dump.
        newton_like = len(optimizer) > 1 and optimizer[1] in ("newton", "bfgs")
        if info is None:
            # No outer info (plots.r:314-326): no sp estimated, or the magic
            # fit's convergence report from ``mgcv.conv``.
            mc = getattr(self, "_mgcv_conv", None)
            if np.size(self.sp) == 0:
                out.append("Model required no smoothing parameter selection")
            elif mc is not None:
                iters = int(mc["iter"])
                line = (
                    "Smoothing parameter selection converged after "
                    f"{iters} iteration{'s' if iters > 1 else ''}"
                )
                if mc["fully_converged"]:
                    out.append(line + ".")
                else:
                    out.append(line + " by steepest")
                    out.append("descent step failure.")
                out.append(
                    f"The RMS {method_label} score gradient at convergence was "
                    f"{float(mc['rms_grad']):.7g} ."
                )
                out.append(
                    "The Hessian was positive definite."
                    if mc["hess_pos_def"]
                    else "The Hessian was not positive definite."
                )
            else:
                out.append("Smoothing parameter selection converged.")
        elif not newton_like:
            for key in ("conv", "message", "iter", "grad", "hess", "score"):
                if info.get(key) is not None:
                    out.append(f"${key}\n{info[key]}")
        else:
            iters = info["iter"]
            plural = "" if iters == 1 else "s"
            out.append(f"{info['conv']} after {iters} iteration{plural}.")
            grad = np.asarray(info.get("grad", np.zeros(0)))
            if grad.size > 0:
                out.append(
                    f"Gradient range [{float(grad.min()):.7g},{float(grad.max()):.7g}]"
                )
            score = info.get("score")
            if score is not None:
                scale = self.sigma_squared
                out.append(f"(score {score:.7g} & scale {scale:.7g}).")
            H = (
                np.asarray(info.get("hess"))
                if info.get("hess") is not None
                else np.zeros(0)
            )
            if H.size > 0:
                ev = _r_eigen_sym(H, only_values=False)[0]
                ev_min, ev_max = float(ev.min()), float(ev.max())
                pd_text = (
                    "Hessian positive definite, "
                    if ev_min > 0
                    else "Hessian not positive definite, "
                )
                out.append(f"{pd_text}eigenvalue range [{ev_min:.7g},{ev_max:.7g}].")
        rank_disp = self.rank if self.rank is not None else self.p
        p_disp = getattr(self, "_p_orig", None) or self.p
        out.append(f"Model rank =  {rank_disp} / {p_disp} ")
        out.append("")

        ktab = self._k_check(subsample=k_sample, n_rep=k_rep, seed=mt)
        if ktab is not None:
            out.append(
                "Basis dimension (k) checking results. Low p-value (k-index<1) may"
            )
            out.append("indicate that k is too low, especially if edf is close to k'.")
            out.append("")
            out.append(
                r_print_coefmat(
                    np.column_stack(
                        [
                            ktab[c].to_numpy()
                            for c in ("k'", "edf", "k-index", "p-value")
                        ]
                    ),
                    ktab[""].to_list(),
                    ["k'", "edf", "k-index", "p-value"],
                    digits=3,
                ).rstrip("\n")
            )

        print("\n".join(out))

    def concurvity(self, full: bool = True):
        """Port of mgcv's ``concurvity`` (mgcv.r:3340-3423).

        Concurvity measures how well each model term could be
        approximated by the others — a generalization of collinearity.
        Three measures in [0, 1] (0 = no problem, 1 = the term lies
        entirely in the span of the rest): ``worst`` (largest singular
        value² of the projected-vs-total ratio — the worst case over
        coefficient directions), ``observed`` (at the fitted
        coefficients), ``estimate`` (the Frobenius/"less pessimistic"
        measure).

        ``full=True`` (default): each term against ALL the rest —
        returns a DataFrame with one row per measure and one column per
        term. ``full=False``: pairwise — a dict of three DataFrames
        (``worst``/``observed``/``estimate``), entry [i, j] measuring
        how much of term j lies in the span of term i alone (diagonal
        1).

        Blocks follow mgcv exactly: each smooth's coefficient range,
        plus a leading ``"para"`` block when parametric columns exist —
        which in mgcv is just the FIRST column (the intercept):
        ``stop <- c(min(start)-1, stop)`` runs after ``start`` was
        prepended with 1, so the para range is ``1:0`` and R's indexing
        quirks collapse it to column 1. Ported bug-for-bug (it's why
        para's three measures coincide — single column ⇒ β cancels).
        Columns in no block (the other parametric columns; LP ≥ 2's
        parametric columns on multi-formula fits) participate in the
        ``full`` complement but not in the pairwise comparison — also
        mgcv's behavior. The design is the unweighted model matrix; on
        rank-dropped fits it is the reduced (identifiable) design.
        """
        if not self._blocks:
            raise ValueError("nothing to do for this model")
        # model.matrix(b) is predict(b, type = "lpmatrix"), its complete rows
        # reduced to qr.R of the unpivoted LINPACK QR (mgcv.r:3348-3351).
        X = np.asarray(self.predict(type="lpmatrix"), dtype=float)
        X = X[~np.isnan(X).any(axis=1)]
        Rf = r_qr_R(r_qr(X, tol=0.0))
        p = Rf.shape[1]
        blocks = [(a, b) for a, b in self._block_col_ranges]
        labels = [b.label for b in self._blocks]
        min_start = min(a for a, _ in blocks)
        if min_start > 0:
            # mgcv.r:3359-3364's "append parametric terms": the 1:0
            # range collapses to column 1 only — see the docstring.
            blocks = [(0, 1)] + blocks
            labels = ["para"] + labels
        m = len(blocks)
        beta = np.asarray(self._beta, dtype=float)

        def _measures(Xi, Xj, bj):
            """The three concurvity measures of Xj's span explained by
            Xi (mgcv.r:3376-3387): the Xj columns of the unpivoted qr.R of
            [Xi Xj], split into the projection rows (1:r) and the rest,
            and qr.R of that block. With r = 0 R's ``-(1:r)`` and
            ``[1:r, ]`` read 1:0 = c(1, 0): the first column is dropped and
            the first row taken."""
            r = Xi.shape[1]
            Q = r_qr_R(r_qr(np.concatenate([Xi, Xj], axis=1), tol=0.0))
            Rq = Q[:, r:] if r > 0 else Q[:, 1:]
            top = Rq[:r] if r > 0 else Rq[:1]
            Rt = r_qr_R(r_qr(Rq, tol=0.0))
            M = r_backsolve(
                np.ascontiguousarray(Rt.T), np.ascontiguousarray(top.T), upper=False
            )
            d1 = float(r_svd(M)["d"][0])
            fb = r_matprod(top, bj.reshape(-1, 1))[:, 0]
            gb = r_matprod(Rt, bj.reshape(-1, 1))[:, 0]
            observed = r_sum(fb * fb) / r_sum(gb * gb)
            estimate = r_sum(top * top) / r_sum(Rq * Rq)
            return d1 * d1, observed, estimate

        names = ["worst", "observed", "estimate"]
        if full:
            conc = np.zeros((3, m))
            for i, (a, b) in enumerate(blocks):
                others = np.r_[0:a, b:p]
                conc[:, i] = _measures(Rf[:, others], Rf[:, a:b], beta[a:b])
            return pl.DataFrame(
                {"": names, **{lab: conc[:, i] for i, lab in enumerate(labels)}}
            )
        mats = [np.eye(m), np.eye(m), np.eye(m)]
        for i, (ai, bi) in enumerate(blocks):
            for j, (aj, bj_) in enumerate(blocks):
                if i == j:
                    continue
                w, o, e = _measures(Rf[:, ai:bi], Rf[:, aj:bj_], beta[aj:bj_])
                mats[0][i, j] = w
                mats[1][i, j] = o
                mats[2][i, j] = e
        return {
            nm: pl.DataFrame(
                {"": labels, **{lab: mats[k][:, jj] for jj, lab in enumerate(labels)}}
            )
            for k, nm in enumerate(names)
        }

    def influence(self) -> np.ndarray | None:
        """mgcv's ``influence.gam`` (mgcv.r:4415), ``model$hat``: the
        penalized hat-matrix diagonal, which sums to the total edf.
        ``None`` for a general-family (multi-LP) fit, which stores no
        ``hat``. A bam's is the per-observation diagonal ``gamObject``
        documents; mgcv's bam stores instead ``Sl.postproc``'s ``hat`` of
        its QR factor's rows, one per coefficient."""
        lev = getattr(self, "leverage", None)
        return None if lev is None else np.asarray(lev, dtype=float)

    def cooks_distance(self) -> np.ndarray:
        """mgcv's ``cooks.distance.gam`` (mgcv.r:4212-4218):

            (res/(1 - hat))^2 * hat/(sig2 * sum(edf))

        with ``res`` the Pearson residuals, taken first (a general family
        without a ``"pearson"`` type stops there), and the fit's ``hat``;
        empty for a general-family fit, whose ``hat`` is NULL."""
        res = np.asarray(self.residuals_of("pearson"), dtype=float)
        hat = self.influence()
        if hat is None:
            return np.empty(0)
        p = r_sum(self.edf)
        return (res / (1.0 - hat)) ** 2 * hat / (float(self.sigma_squared) * p)

    def vcov(
        self,
        sandwich: bool = False,
        freq: bool = False,
        dispersion: float | None = None,
        unconditional: bool = False,
    ) -> np.ndarray:
        """mgcv's ``vcov.gam`` (mgcv.r:4396): the fitted-coefficient
        covariance matrix. Default ``Vp`` (Bayesian, smoothing-parameter
        conditional); ``freq=True`` → ``Ve`` (frequentist); ``unconditional=
        True`` → ``Vc`` (adds smoothing-parameter uncertainty); ``sandwich=
        True`` → the robust sandwich estimator. ``dispersion`` rescales by
        ``dispersion / sig2``. (Vp/Ve/Vc are already exposed as attributes;
        this is the mgcv-parity accessor.)"""
        if sandwich:
            vc = self._gam_sandwich(freq)
        elif freq:
            vc = np.asarray(self.Ve, dtype=float)
        else:
            vc = (
                np.asarray(self.Vc, dtype=float)
                if unconditional and getattr(self, "Vc", None) is not None
                else np.asarray(self.Vp, dtype=float)
            )
        if dispersion is not None:
            vc = dispersion * vc / float(self.scale)
        return vc

    def _gam_sandwich(self, freq: bool = False) -> np.ndarray:
        """mgcv's ``gam.sandwich`` (mgcv.r:4374): sandwich/robust covariance
        ``Vs = m·Vp·(Σ wᵢ² XᵢXᵢᵀ)·Vp + B2``, with ``m = n/(n−Σedf)``,
        ``B2 = Vp−Ve`` (the Bayes squared-bias term, 0 when ``freq``) and, for
        an exponential family, ``wᵢ = μ'(ηᵢ)(yᵢ−μᵢ)/(φ̂·V(μᵢ))``. Extended /
        general families use a family-specific meat mgcv builds from ``dDeta``
        / ``family$sandwich`` (mgcv.r:4379-4386) — not retained post-fit here
        (mgcv itself ``stop()``s for general families lacking ``$sandwich``)."""
        Vp = np.asarray(self.Vp, dtype=float)
        B2 = 0.0 if freq else (Vp - np.asarray(self.Ve, dtype=float))
        fam = self.family
        # mgcv uses model.matrix(b) — the ORIGINAL design (mgcv.r:4377):
        # the stacked multi-LP X for general fits, _X_full otherwise.
        X = self._md.X if getattr(fam, "is_general", False) else self._X_full
        n = X.shape[0]
        m = n / (n - float(self.edf_total))
        sig2 = float(self.scale)
        mu = np.asarray(self.fitted_values, dtype=float)
        if getattr(fam, "is_general", False):
            # general family: meat from ``family$sandwich`` (mgcv.r:4380-4382)
            # — the per-observation gradient outer-product sum, ll(deriv=1,
            # sandwich=TRUE)$lbb. Families without the slot (cox_ph, mvn,
            # third-party) raise mgcv's "no sandwich estimate available for
            # this model" stop inside :meth:`GeneralFamily.sandwich`.
            meat = fam.sandwich(
                self._y_arr,
                X,
                np.asarray(self.coef.values, dtype=float),
                self._wt,
                lpi=self.lpi,
            )
            return m * Vp @ meat @ Vp + B2
        if self._family_mgcv_extended:
            # extended family: meat from the deviance η-derivative
            # ``crossprod(0.5/φ·Deta·X)`` (mgcv.r:4384-4385).
            dd = fam.dDeta(self._y_arr, mu, self._wt, fam.get_theta(), 0)
            Wx = (0.5 / sig2) * dd["Deta"][:, None] * X
            return m * Vp @ (Wx.T @ Wx) @ Vp + B2
        # exponential family: ``wᵢ = μ'(ηᵢ)(yᵢ−μᵢ)/(φ·V(μᵢ))`` (mgcv.r:4388-4390).
        eta = np.asarray(self.linear_predictors, dtype=float)
        w = fam.link.mu_eta(eta) * (self._y_arr - mu) / (sig2 * fam.variance(mu))
        Wx = w[:, None] * X
        return m * Vp @ (Wx.T @ Wx) @ Vp + B2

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
        y = self._y_arr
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
        r = self.residuals_of("deviance")
        ax.scatter(eta, r, facecolor=facecolor, edgecolor=edgecolor)
        ax.axhline(0, color="black", linestyle="--")
        if smooth:
            xs, ys = _lowess(eta, r, iter=0)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, eta, r, scores=r, n=label_n)
        ax.set_xlabel("Predicted values")
        ax.set_ylabel("Residuals")
        ax.set_title("Residuals vs. Fitted Plot")
        return ax

    def plot_qq(self, ax=None, figsize=None, label_n=3):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        _qq_plot(
            ax,
            self.std_dev_residuals,
            label_n=label_n,
            ylabel="Std. deviance resid.",
        )
        return ax

    def _qq_gam_quantiles(
        self,
        type: str = "deviance",
        rep: int = 0,
        level: float = 0.9,
        s_rep: int = 10,
        seed: int | RMersenneTwister | None = None,
    ) -> dict:
        """qq.gam's quantile computation (plots.r:116-163). ``seed`` is
        ``set.seed``'s, or an ``RMersenneTwister`` whose stream the draws
        continue."""
        D = np.asarray(self.residuals_of(type), dtype=float)
        n = D.size
        mt = _r_stream(seed)
        fam = self.family
        lim = Dq = dm_out = None
        if rep == 0:
            if getattr(fam, "qf", None) is None:
                rep = 50  # try simulation if no quantile function
            level = 0
        mu = self.fitted_values
        wt = self._wt
        scale = self.sigma_squared
        if rep > 0:  # simulate quantiles via the family's rd
            if getattr(fam, "rd", None) is None:
                return {"D": D, "Dq": None, "lim": None, "dm": None}
            from ..R.rng import RGenerator

            def _simulate(rng):
                out = np.empty((n, rep))
                for i in range(rep):
                    yr = fam.rd(rng, mu, wt, scale)
                    out[:, i] = np.sort(self._residuals_for_y(yr, type))
                return out

            try:
                dm = _simulate(RGenerator(mt))
            except (NotImplementedError, AttributeError):
                dm = _simulate(np.random.default_rng(int(mt.unif_rand() * 2147483647)))
            Dq = r_quantile(dm.ravel(), (np.arange(1, n + 1) - 0.5) / n)
            alpha = (1.0 - level) / 2.0
            if alpha > 0.5 or alpha < 0:
                alpha = 0.05
            if 0 < level < 1:
                lim = np.column_stack(
                    [r_quantile(row, [alpha, 1.0 - alpha]) for row in dm]
                )
            elif level >= 1:
                dm_out = dm
        else:  # direct: randomized uniform quantiles through qf
            U = (np.arange(1, n + 1) - 0.5) / n
            dm = np.empty((n, s_rep), order="F")
            for i in range(s_rep):
                U = U[mt.sample_int(n, n)]  # R: U <- sample(U, n)
                q0 = fam.qf(U, mu, wt, scale)
                dm[:, i] = np.sort(self._residuals_for_y(q0, type))
            Dq = np.sort(r_rowsums(dm, mean=True))
        return {"D": D, "Dq": Dq, "lim": lim, "dm": dm_out}

    def qq_gam(
        self,
        type: str = "deviance",
        rep: int = 0,
        level: float = 0.9,
        s_rep: int = 10,
        seed: int | RMersenneTwister | None = None,
        ax=None,
        figsize=None,
        rl_col: str = "red",
        rep_col: str = "0.8",
    ):
        """mgcv's ``qq.gam`` (plots.r:94): QQ plot of residuals against
        family-correct theoretical quantiles.

        ``rep=0`` uses the family's quantile function directly (averaged
        over ``s_rep`` randomizations of the uniform grid); families
        without one simulate ``rep=50`` datasets via their random-deviate
        hook instead (gaulss takes this path — its rd draws
        ``N(μ̂, (√scale/w)/τ̂)`` from the (n,2) fitted matrix,
        gamlss.r:1089), and with ``rep>0`` simulation is forced with a
        ``level`` reference band (``level>=1`` draws each replicate as a
        line). Families with neither hook fall back to a normal QQ plot
        of the residuals, like mgcv.

        ``seed=k`` reproduces R's ``set.seed(k); qq.gam(...)`` bit-exactly — the
        direct path's ``sample()`` and the ``rep>0`` path's response deviates run
        through the ``hea.R.rng`` port for every built-in family (see
        :meth:`_qq_gam_quantiles`).
        """
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        qq = self._qq_gam_quantiles(
            type=type, rep=rep, level=level, s_rep=s_rep, seed=seed
        )
        D, Dq, lim, dm = qq["D"], qq["Dq"], qq["lim"], qq["dm"]
        ylab = f"{type} residuals"
        if Dq is None:
            n = D.size
            a = 3.0 / 8.0 if n <= 10 else 0.5
            pp = (np.arange(1, n + 1) - a) / (n + 1.0 - 2.0 * a)
            ax.scatter(
                _nmath.qnorm5_vec(pp),
                np.sort(D),
                s=8,
                facecolor="none",
                edgecolor="black",
            )
            ax.set_xlabel("Theoretical Quantiles")
            ax.set_ylabel(ylab)
            ax.set_title("Normal Q-Q Plot")
            return ax
        Ds = np.sort(D)
        if lim is not None:
            ax.fill_between(Dq, lim[0], lim[1], color=rep_col, lw=0)
        elif dm is not None:
            for i in range(dm.shape[1]):
                ax.plot(Dq, dm[:, i], color=rep_col, lw=0.5)
        ax.axline((0.0, 0.0), slope=1.0, color=rl_col, lw=1.0)
        ax.scatter(Dq, Ds, s=8, facecolor="none", edgecolor="black")
        ax.set_xlabel("theoretical quantiles")
        ax.set_ylabel(ylab)
        ax.set_title("QQ plot of residuals")
        return ax

    def plot_check(
        self,
        type: str = "deviance",
        rep: int = 0,
        level: float = 0.9,
        s_rep: int = 10,
        seed: int | RMersenneTwister | None = None,
        figsize=None,
    ):
        """The graphical half of mgcv's ``gam.check`` (plots.r:277-288):
        qq.gam | residuals vs linear predictor | residual histogram |
        response vs fitted values. Multi-LP fits use the first linear
        predictor / first fitted column on the scatter panels, exactly
        like mgcv when the residual vector is 1-D."""
        fig, axes = plt.subplots(2, 2, figsize=figsize or (10, 8))
        self.qq_gam(
            type=type, rep=rep, level=level, s_rep=s_rep, seed=seed, ax=axes[0, 0]
        )
        resid = np.asarray(self.residuals_of(type), dtype=float)
        eta = np.asarray(self.linear_predictors, dtype=float)
        if eta.ndim == 2 and resid.ndim == 1:
            eta = eta[:, 0]
        axes[0, 1].scatter(eta, resid, s=8, facecolor="none", edgecolor="black")
        axes[0, 1].set_xlabel("linear predictor")
        axes[0, 1].set_ylabel("residuals")
        axes[0, 1].set_title("Resids vs. linear pred.")
        from ..plot.hist import hist

        hist(resid, xlab="Residuals", main="Histogram of residuals", ax=axes[1, 0])
        fv = np.asarray(self.fitted_values, dtype=float)
        y = np.asarray(self._y_arr, dtype=float)
        if fv.ndim == 2 and y.ndim == 1:
            fv = fv[:, 0]
        axes[1, 1].scatter(fv, y, s=8, facecolor="none", edgecolor="black")
        axes[1, 1].set_xlabel("Fitted Values")
        axes[1, 1].set_ylabel("Response")
        axes[1, 1].set_title("Response vs. Fitted Values")
        fig.tight_layout()
        return axes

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
        s = np.sqrt(np.abs(self.std_dev_residuals))
        ax.scatter(eta, s, facecolor=facecolor, edgecolor=edgecolor)
        if smooth:
            xs, ys = _lowess(eta, s, iter=0)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, eta, s, scores=self.std_dev_residuals, n=label_n)
        ax.set_xlabel("Predicted values")
        ax.set_ylabel(r"$\sqrt{|\mathrm{Std.\ deviance\ resid.}|}$")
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
        k = max(float(self.edf_total), 1.0)
        ymin, ymax = ax.get_ylim()
        h_max = float(np.clip(h.max() * 1.1, 1e-3, 0.999))
        h_grid = np.linspace(1e-3, h_max, 200)
        for c in cook_levels:
            rline = np.sqrt(c * k * (1 - h_grid) / h_grid)
            ax.plot(h_grid, rline, color="red", linestyle="--", linewidth=0.8)
            ax.plot(h_grid, -rline, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylim(ymin, ymax)
        _label_top_n(ax, h, r, scores=self.cooks_distance(), n=label_n)
        ax.set_xlabel("Leverage")
        ax.set_ylabel("Std. Pearson resid.")
        ax.set_title("Residuals vs. Leverage")
        return ax

    def plot_smooth(
        self,
        select=None,
        scheme=None,
        n_cols=2,
        figsize=None,
        color="black",
        band_color="black",
        band_alpha=0.2,
        rug=True,
        partial_residuals=False,
        by_resids: bool = False,
        n_grid_1d: int = 100,
        n_grid: int = 40,
        too_far: float = 0.1,
        zlim=None,
        xlim=None,
        ylim=None,
        all_terms: bool = False,
        ax=None,
    ):
        """Per-smooth effect plots — the hea port of mgcv's ``plot.gam``.

        Auto-dispatches by smooth dimensionality:

        - **1D** ``s(x)`` → curve of ``f̂`` over an evenly spaced grid of
          ``n_grid_1d`` points spanning the covariate range, with a
          1.96·SE band, optional rug and partial residuals.
        - **2D** ``s(x,y)`` / ``te(x,y)`` → contour plot of ``f̂(x,y)``
          (default, ``scheme=0``) or a 3D persp wireframe (``scheme=1``).
          Contour: bold = f̂, dashed = f̂−SE, dotted = f̂+SE (matches
          mgcv's ``sp.contour`` lty=1/2/3 — note Wood 2017 Fig. 4.14's
          caption inverts the SE assignments relative to the actual mgcv
          code). Persp: white facets, black mesh, ``too_far``-masked
          grid for the irregular boundary (matches mgcv's
          ``plot.gam(scheme=1)`` look used in Wood 2017 Fig. 7.9 bottom
          row).

        With ``all_terms=True``, parametric terms get their own panels
        (mgcv's ``plot.gam(..., all.terms=TRUE)`` behavior):

        - Factor term → horizontal-bar termplot, one bar per level
          (reference level pinned at 0), with ±SE dashed bars and a rug.
        - Numeric term → linear partial effect ``β·x`` with a 2·SE band
          (mgcv routes these to ``termplot``, which keeps the ±2·SE
          convention rather than the 1.96 the smooth panels use).

        Multi-block factor-by smooths (e.g. ``s(x, by=g)`` for each level
        of ``g``) appear as separate panels — same as mgcv.

        Parameters
        ----------
        select : int | str | list of int|str | None
            Which panel(s) to plot.

            - ``None`` (default): all plottable panels in their formula
              order.
            - ``int``: 0-indexed position in the plottable list.
            - ``str``: matches ``block.label`` for smooths
              (``"s(dur)"``, ``"ti(gly,bmi)"``) or the term label for
              parametric panels (``all_terms=True`` only). First match
              wins.
            - list of int/str: subset of panels in the given order.

            Required when ``ax=`` is given and the model has more than
            one plottable panel.
        scheme : int | list[int] | None
            Rendering style for 2D smooths, mgcv-style. ``0`` (default)
            = contour; ``1`` = 3D persp (wireframe, white facets, black
            edges, masked by ``too_far``). 1D smooths and parametric
            panels ignore this. A scalar applies to every selected
            panel; a list must have length equal to the number of
            selected panels.
        n_cols : int
            Columns in the grid layout when ``ax`` is None.
        partial_residuals : bool
            (1D only) Overlay partial residuals (working residual + the
            term's fitted value at each data row).
        by_resids : bool
            (1D only) Also draw partial residuals on panels for ``by=``
            smooths. Off by default, like mgcv's ``by.resids``: such a
            term contributes 0 outside its level, so the residuals for
            those rows carry no information about the curve.
        rug : bool
            (1D only) Draw a rug of x-values at the bottom of each panel.
        n_grid_1d : int
            (1D only) Number of x points the curve is evaluated at.
            Default 100, matching mgcv's ``n``.
        n_grid : int
            (2D only) Per-axis grid resolution. Default 40, matching mgcv's
            ``n2`` (plot.gam, plots.r:351). Not to be confused with
            :meth:`vis`, whose grid follows ``vis.gam``'s ``n.grid=30``.
        too_far : float
            (2D only) Mask grid points whose normalized distance to the
            nearest data point exceeds this threshold (mgcv's
            ``exclude.too.far``). Default 0.1 matches mgcv's plot.gam
            default; set to 0 to disable masking.
        zlim : (float, float) | None
            (``scheme=1`` persp only) Shared z-axis range across all
            persp panels. Default ``None`` lets matplotlib autoscale per
            panel — visually misleading when one term has been shrunk to
            ~0 (the tiny range gets stretched to fill the panel and
            doesn't read as flat). Pass an explicit range (e.g.
            ``(-3, 3)``) to make near-zero terms render as flat plates,
            matching Wood 2017 Fig. 7.9.
        xlim, ylim : (float, float) | list | None
            Per-panel axis limits, applied after each panel is drawn.
            ``None`` (default) leaves matplotlib's autoscaling in place;
            a single ``(lo, hi)`` is applied to every selected panel; a
            list (entries ``(lo, hi)`` or ``None``) sets per-panel
            limits and must have length equal to the number of selected
            panels. The rug is anchored to the axes bottom, so it
            tracks ``ylim`` automatically. mgcv's ``plot.gam`` calls
            these ``xlim``/``ylim`` too.
        all_terms : bool
            Also include parametric terms (factor / numeric, excluding the
            intercept) — Wood 2017 Fig. 4.15 layout.
        ax : matplotlib Axes | None
            If given, draw the (single) selected panel into this axes
            instead of building a new figure. The axes must be a 3D
            ``Axes3D`` (``projection='3d'``) when the panel is a 2D
            smooth with ``scheme=1``; a regular 2D axes otherwise.
            Returns ``ax`` in that case (single-panel return
            convention); otherwise returns ``fig``.

        Returns
        -------
        Figure when building the multi-panel grid; Axes when ``ax=`` is
        provided.

        Notes
        -----
        Smooths of dimension ≥3, factor-smooth interactions (``bs="fs"``),
        and random-effect smooths (``bs="re"``) are still skipped. For ≥3D
        viewing use :meth:`vis` with ``view=`` to pick a 2D slice.
        """
        plottable: list[tuple] = []
        for idx, (b, (a, bcol)) in enumerate(zip(self._blocks, self._block_col_ranges)):
            if len(b.term) not in (1, 2):
                continue
            if b.cls in ("re.smooth.spec", "fs.interaction", "sz.interaction"):
                continue
            if not b.plot_me:
                continue
            plottable.append(("smooth", b, a, bcol))

        if all_terms and self._expanded.terms:
            param_cols = self.parametric_columns
            col_index_of = {c: i for i, c in enumerate(param_cols)}
            used = {"(Intercept)"} if "(Intercept)" in col_index_of else set()
            for term in self._expanded.terms:
                label = term.label
                term_cols = [
                    c
                    for c in param_cols
                    if c not in used and (c == label or c.startswith(label))
                ]
                if not term_cols:
                    continue
                used.update(term_cols)
                col_idx = [col_index_of[c] for c in term_cols]
                if label in self.data.columns:
                    dt = self.data[label].dtype
                    if dt in (pl.Enum, pl.Categorical, pl.Utf8):
                        plottable.append(("param", label, col_idx, "factor"))
                    elif dt.is_numeric():
                        plottable.append(("param", label, col_idx, "numeric"))

        if not plottable:
            raise ValueError(
                "no plottable panels in this model; "
                "≥3D / fs / re smooths aren't supported here — try vis()"
            )

        sel_idx = self._resolve_plot_select(select, plottable)
        selected = [plottable[i] for i in sel_idx]
        schemes = self._resolve_plot_scheme(scheme, len(selected))
        xlims = self._resolve_plot_lim(xlim, len(selected), "xlim")
        ylims = self._resolve_plot_lim(ylim, len(selected), "ylim")

        wr_all = self.residuals_of("working") if partial_residuals else None

        def draw_panel(ax_, item, sch, xlim_=None, ylim_=None):
            kind = item[0]
            if kind == "smooth":
                _, block, a, bcol = item
                edf_b = r_sum(self.edf[a:bcol])
                label_inner = block.label.rstrip(")")
                title = f"{label_inner},{round(edf_b, 2):g})"
                if len(block.term) == 1:
                    self._plot_smooth_1d(
                        ax_,
                        block,
                        a,
                        bcol,
                        color=color,
                        band_color=band_color,
                        band_alpha=band_alpha,
                        rug=rug,
                        partial_residuals=partial_residuals,
                        by_resids=by_resids,
                        wr_all=wr_all,
                        ylabel=title,
                        n_grid_1d=n_grid_1d,
                        xlim=xlim_,
                    )
                elif sch == 1:
                    self._plot_smooth_2d_persp(
                        ax_,
                        block,
                        a,
                        bcol,
                        color=color,
                        n_grid=n_grid,
                        too_far=too_far,
                        zlim=zlim,
                        zlabel=title,
                        xlim=xlim_,
                        ylim=ylim_,
                    )
                else:
                    self._plot_smooth_2d(
                        ax_,
                        block,
                        a,
                        bcol,
                        color=color,
                        n_grid=n_grid,
                        too_far=too_far,
                        title=title,
                        xlim=xlim_,
                        ylim=ylim_,
                    )
            else:  # "param"
                _, term_label, col_idx, term_kind = item
                if term_kind == "factor":
                    self._plot_parametric_factor(
                        ax_,
                        term_label,
                        col_idx,
                        color=color,
                        rug=rug,
                    )
                else:
                    self._plot_parametric_numeric(
                        ax_,
                        term_label,
                        col_idx,
                        color=color,
                        band_color=band_color,
                        band_alpha=band_alpha,
                        rug=rug,
                    )

        if ax is not None:
            if len(selected) != 1:
                raise ValueError(
                    f"ax= requires exactly one panel; have {len(selected)} "
                    f"selected panel(s). Pass select= to pick one."
                )
            item, sch = selected[0], schemes[0]
            needs_3d = item[0] == "smooth" and len(item[1].term) == 2 and sch == 1
            if needs_3d and not hasattr(ax, "get_zlim"):
                raise TypeError(
                    "scheme=1 (persp) on a 2D smooth requires a 3D Axes; "
                    "pass an axes built with projection='3d'."
                )
            draw_panel(ax, item, sch, xlims[0], ylims[0])
            if xlims[0] is not None:
                ax.set_xlim(xlims[0])
            if ylims[0] is not None:
                ax.set_ylim(ylims[0])
            return ax

        n_plots = len(selected)
        n_cols_eff = 1 if n_plots == 1 else min(n_cols, n_plots)
        n_rows = (n_plots + n_cols_eff - 1) // n_cols_eff
        any_persp = any(
            item[0] == "smooth" and len(item[1].term) == 2 and sch == 1
            for item, sch in zip(selected, schemes)
        )
        if figsize is None:
            w = 6.0 if any_persp else 5
            figsize = (w * n_cols_eff, 4 * n_rows)
        fig = plt.figure(figsize=figsize)
        for plot_i, (item, sch) in enumerate(zip(selected, schemes)):
            needs_3d = item[0] == "smooth" and len(item[1].term) == 2 and sch == 1
            proj = "3d" if needs_3d else None
            ax_i = fig.add_subplot(n_rows, n_cols_eff, plot_i + 1, projection=proj)
            draw_panel(ax_i, item, sch, xlims[plot_i], ylims[plot_i])
            if xlims[plot_i] is not None:
                ax_i.set_xlim(xlims[plot_i])
            if ylims[plot_i] is not None:
                ax_i.set_ylim(ylims[plot_i])

        if any_persp:
            fig.subplots_adjust(
                left=0.04,
                right=0.92,
                bottom=0.06,
                top=0.96,
                wspace=0.25,
                hspace=0.25,
            )
        else:
            fig.tight_layout()
        return fig

    def _resolve_plot_select(self, select, plottable):
        """Map ``select=`` (None / int / str / list of those) to a list of
        indices into ``plottable``. String names match ``block.label`` for
        smooth panels and the term label for parametric panels.
        """
        if select is None:
            return list(range(len(plottable)))
        items = select if isinstance(select, (list, tuple)) else [select]
        out = []
        for s in items:
            if isinstance(s, bool):
                raise TypeError(f"select entries must be int or str, got bool ({s!r})")
            if isinstance(s, (int, np.integer)):
                i = int(s)
                if not (0 <= i < len(plottable)):
                    raise IndexError(
                        f"select={i} out of range; have {len(plottable)} "
                        "plottable panel(s)"
                    )
                out.append(i)
            elif isinstance(s, str):
                matched = None
                for j, item in enumerate(plottable):
                    name = item[1].label if item[0] == "smooth" else item[1]
                    if name == s:
                        matched = j
                        break
                if matched is None:
                    avail = [
                        item[1].label if item[0] == "smooth" else item[1]
                        for item in plottable
                    ]
                    raise ValueError(
                        f"select={s!r} doesn't match any plottable panel; have {avail}"
                    )
                out.append(matched)
            else:
                raise TypeError(
                    f"select entries must be int or str, got {type(s).__name__}"
                )
        return out

    def _resolve_plot_scheme(self, scheme, n_panels):
        """Map ``scheme=`` (None / int / list of int) to a list of length
        ``n_panels``.
        """
        if scheme is None:
            return [0] * n_panels
        if isinstance(scheme, (list, tuple)):
            if len(scheme) != n_panels:
                raise ValueError(
                    f"scheme list must have length {n_panels} (one per "
                    f"selected panel); got {len(scheme)}"
                )
            return [int(s) for s in scheme]
        return [int(scheme)] * n_panels

    @staticmethod
    def _resolve_plot_lim(lim, n_panels, name):
        """Map ``xlim=``/``ylim=`` (None / (lo, hi) / list of those) to a
        list of length ``n_panels``. A single ``(lo, hi)`` broadcasts to
        every panel; a list must align with the selection (entries may be
        ``None`` to skip a specific panel).
        """
        if lim is None:
            return [None] * n_panels

        def _is_pair(v):
            return (
                isinstance(v, (list, tuple))
                and len(v) == 2
                and all(isinstance(x, (int, float, np.number)) for x in v)
            )

        if _is_pair(lim):
            return [tuple(lim)] * n_panels
        if isinstance(lim, list):
            if len(lim) != n_panels:
                raise ValueError(
                    f"{name} list must have length {n_panels} (one per "
                    f"selected panel); got {len(lim)}"
                )
            out = []
            for i, v in enumerate(lim):
                if v is None:
                    out.append(None)
                elif _is_pair(v):
                    out.append(tuple(v))
                else:
                    raise TypeError(f"{name}[{i}] must be (lo, hi) or None; got {v!r}")
            return out
        raise TypeError(
            f"{name}= must be None, (lo, hi), or a list of (lo, hi)/None; "
            f"got {type(lim).__name__}"
        )

    def _plot_smooth_1d(
        self,
        ax,
        block,
        a,
        bcol,
        *,
        color,
        band_color,
        band_alpha,
        rug,
        partial_residuals,
        by_resids,
        wr_all,
        ylabel,
        n_grid_1d,
        xlim=None,
    ):
        """1D smooth panel: curve + 1.96·SE band + optional rug / partial residuals.
        (plots.r:929-956) plus the fit/se assembly ``plot.gam`` does around
        it (plots.r:1391-1409). The curve is evaluated on a fresh
        """
        cov_name = block.term[0]
        raw = self.data[cov_name].to_numpy().astype(float).ravel()
        # `if (is.null(xlim)) xx <- seq(min(raw),max(raw),length=n) else
        #  xx <- seq(xlim[1],xlim[2],length=n)` (plots.r:930-931): xlim picks
        # the range the term is EVALUATED over, so a range wider than the data
        # extrapolates the smooth rather than just cropping the axis.
        lo, hi = (
            (np.nanmin(raw), np.nanmax(raw)) if xlim is None else (xlim[0], xlim[1])
        )
        xx = np.linspace(lo, hi, n_grid_1d)
        grid_df = pl.DataFrame({cov_name: xx})
        B = self._block_predict_mat(block, grid_df, apply_by=False)
        beta = self._beta[a:bcol]
        Vp = self.Vp[a:bcol, a:bcol]
        # P$fit <- P$X %*% p and se.fit <- sqrt(pmax(0, rowSums((P$X %*%
        # Vp) * P$X))) (plots.r:1390, 1409)
        fhat = r_matvec(B, beta)
        se_f = _r_pred_se(B, Vp)

        ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
        ax.fill_between(
            xx,
            fhat - _SE_MULT_1D * se_f,
            fhat + _SE_MULT_1D * se_f,
            color=band_color,
            alpha=band_alpha,
            linewidth=0,
        )
        ax.plot(xx, fhat, color=color, linewidth=1.0)

        # `partial.resids && (by.resids || x$by=="NA")` (plots.r:1097): a
        # by-variable term contributes 0 to rows outside its level, so its
        # partial residuals are off unless asked for.
        if partial_residuals and (by_resids or block.spec.by is None):
            # predict(x, type = "terms")'s column for the term
            f_data = r_matvec(self._block_predict_mat(block, self.data), beta) + 0.0
            if raw.shape[0] != f_data.shape[0]:
                import warnings

                warnings.warn(
                    "Partial residuals do not have a natural x-axis "
                    "location for linear functional terms",
                    stacklevel=2,
                )
            else:
                ax.scatter(
                    raw,
                    wr_all + f_data,
                    facecolor="none",
                    edgecolor="grey",
                    s=10,
                    alpha=0.5,
                )

        if rug:
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            ax.plot(
                raw,
                np.zeros_like(raw),
                "|",
                transform=trans,
                color="black",
                markersize=6,
                alpha=0.6,
            )

        ax.set_xlabel(cov_name)
        ax.set_ylabel(ylabel)

    def _plot_smooth_2d(
        self,
        ax,
        block,
        a,
        bcol,
        *,
        color,
        n_grid,
        too_far,
        title,
        xlim=None,
        ylim=None,
    ):
        """2D smooth panel: three-contour view (estimate / +SE / −SE) plus
        data-location scatter. Mirrors mgcv's ``plot.gam`` for ``s(x,y)`` /
        ``te(x,y)`` smooths: bold = f̂, **dashed = f̂−SE**, **dotted = f̂+SE**
        (matches the lty=1/2/3 assignments in mgcv's ``sp.contour``; note
        Wood 2017 Fig. 4.14's caption swaps these — the code is the truth).
        Levels are shared across the three layers (so the same contour
        value lines up bold/dashed/dotted, ±SE apart) and labeled with
        their numeric value (mgcv default).
        """
        from matplotlib.ticker import MaxNLocator

        x_name, y_name = block.term
        x_data = self.data[x_name].to_numpy().astype(float)
        y_data = self.data[y_name].to_numpy().astype(float)

        # xlim/ylim set the evaluation grid, as for 1D (plots.r:966-969).
        x_grid = _plot_axis_grid(x_data, xlim, n_grid)
        y_grid = _plot_axis_grid(y_data, ylim, n_grid)
        XX, YY = np.meshgrid(x_grid, y_grid)
        grid_df = pl.DataFrame(
            {
                x_name: XX.flatten(),
                y_name: YY.flatten(),
            }
        )

        B = self._block_predict_mat(block, grid_df)
        beta = self._beta[a:bcol]
        Vp = self.Vp[a:bcol, a:bcol]
        # plot.gam's P$fit and se.fit (plots.r:1390, 1409)
        fit = r_matvec(B, beta).reshape(XX.shape)
        se_f = _r_pred_se(B, Vp).reshape(XX.shape)

        if too_far > 0.0:
            mask = _too_far_mask(
                XX.flatten(),
                YY.flatten(),
                self.data[x_name],
                self.data[y_name],
                too_far,
            ).reshape(XX.shape)
            fit = np.where(mask, np.nan, fit)
            se_f = np.where(mask, np.nan, se_f)

        zmin = float(np.nanmin(fit - se_f))
        zmax = float(np.nanmax(fit + se_f))
        levels = MaxNLocator(nbins=15, steps=[1, 2, 5, 10]).tick_values(zmin, zmax)

        cs_fit = ax.contour(
            XX, YY, fit, levels=levels, colors=color, linestyles="solid", linewidths=1.4
        )
        ax.contour(
            XX,
            YY,
            fit - se_f,
            levels=levels,
            colors=color,
            linestyles="--",
            linewidths=0.6,
        )  # lty=2
        ax.contour(
            XX,
            YY,
            fit + se_f,
            levels=levels,
            colors=color,
            linestyles=":",
            linewidths=0.6,
        )  # lty=3
        ax.clabel(cs_fit, inline=True, fontsize=8, fmt="%g")
        ax.scatter(x_data, y_data, s=10, color=color)
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)
        ax.set_title(title)

    def _plot_smooth_2d_persp(
        self,
        ax,
        block,
        a,
        bcol,
        *,
        color,
        n_grid,
        too_far,
        zlim,
        zlabel,
        xlim=None,
        ylim=None,
    ):
        """2D smooth as a 3D persp wireframe — mgcv's ``plot.gam(scheme=1)``.
        Wood 2017 Fig. 7.9 bottom row.
        """
        x_name, y_name = block.term
        x_data = self.data[x_name].to_numpy().astype(float)
        y_data = self.data[y_name].to_numpy().astype(float)

        # xlim/ylim set the evaluation grid, as for 1D (plots.r:966-969).
        x_grid = _plot_axis_grid(x_data, xlim, n_grid)
        y_grid = _plot_axis_grid(y_data, ylim, n_grid)
        XX, YY = np.meshgrid(x_grid, y_grid, indexing="ij")
        grid_df = pl.DataFrame(
            {
                x_name: XX.flatten(),
                y_name: YY.flatten(),
            }
        )

        B = self._block_predict_mat(block, grid_df)
        beta = self._beta[a:bcol]
        Z = r_matvec(B, beta).reshape(XX.shape)

        if too_far > 0.0:
            mask = _too_far_mask(
                XX.flatten(),
                YY.flatten(),
                self.data[x_name],
                self.data[y_name],
                too_far,
            ).reshape(XX.shape)
            Z = np.where(mask, np.nan, Z)

        ax.plot_surface(
            XX,
            YY,
            Z,
            color="white",
            edgecolor=color,
            linewidth=0.3,
            shade=False,
        )
        if zlim is not None:
            ax.set_zlim(*zlim)
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)
        ax.set_zlabel(zlabel)

    def _plot_parametric_factor(
        self,
        ax,
        label: str,
        col_idx: list[int],
        *,
        color,
        rug: bool,
    ):
        """Termplot for a factor parametric term — Wood 2017 Fig. 4.15
        right panel. Reference level pinned at 0 (default treatment
        contrasts); other levels show β̂ as a solid horizontal bar with
        ±SE dashed bars. Optional rug along the bottom (one tick per
        observation, aggregated by level).
        """
        series = self.data[label]
        if isinstance(series.dtype, pl.Enum):
            levels = list(series.dtype.categories)
        elif isinstance(series.dtype, pl.Categorical):
            levels = sorted(series.unique().drop_nulls().to_list())
        else:
            levels = sorted(series.unique().drop_nulls().to_list())

        ests = [0.0]
        ses = [0.0]
        cols = self.parametric_columns
        for lvl in levels[1:]:
            col_name = f"{label}{lvl}"
            if col_name in cols:
                i = cols.index(col_name)
                ests.append(float(self._beta[i]))
                ses.append(float(np.sqrt(max(self.Vp[i, i], 0.0))))
            else:
                ests.append(float("nan"))
                ses.append(float("nan"))

        half = 0.35
        for i, (est, s) in enumerate(zip(ests, ses)):
            xL, xR = i - half, i + half
            ax.plot([xL, xR], [est, est], color=color, linewidth=1.2)
            if s > 0:
                ax.plot(
                    [xL, xR],
                    [est + s, est + s],
                    color=color,
                    linestyle="--",
                    linewidth=0.7,
                )
                ax.plot(
                    [xL, xR],
                    [est - s, est - s],
                    color=color,
                    linestyle="--",
                    linewidth=0.7,
                )

        if rug:
            pos = {lv: i for i, lv in enumerate(levels)}
            obs_levels = self.data[label].drop_nulls().to_list()
            counts: dict = {}
            for v in obs_levels:
                if v in pos:
                    counts[v] = counts.get(v, 0) + 1
            half_rug = 0.2
            xs_list: list[float] = []
            for lvl in levels:
                n_obs = counts.get(lvl, 0)
                if n_obs == 0:
                    continue
                i = pos[lvl]
                if n_obs == 1:
                    xs_list.append(float(i))
                else:
                    xs_list.extend(
                        np.linspace(i - half_rug, i + half_rug, n_obs).tolist()
                    )
            if xs_list:
                xs = np.asarray(xs_list)
                trans = blended_transform_factory(ax.transData, ax.transAxes)
                ax.plot(
                    xs,
                    np.zeros_like(xs),
                    "|",
                    transform=trans,
                    color="black",
                    markersize=6,
                    alpha=0.6,
                )

        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([str(lev) for lev in levels])
        ax.set_xlabel(label)
        ax.set_ylabel(f"Partial for {label}")

    def _plot_parametric_numeric(
        self,
        ax,
        label: str,
        col_idx: list[int],
        *,
        color,
        band_color,
        band_alpha,
        rug: bool,
    ):
        """Linear partial effect for a numeric parametric term — ``β̂·x``
        with a 2·SE band (mgcv's termplot for non-factor terms).
        """
        i = col_idx[0]
        beta_x = float(self._beta[i])
        se_x = float(np.sqrt(max(self.Vp[i, i], 0.0)))
        x = self.data[label].drop_nulls().to_numpy().astype(float)
        x_grid = np.linspace(float(np.min(x)), float(np.max(x)), 100)
        fhat = beta_x * x_grid
        se_fhat = se_x * np.abs(x_grid)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
        ax.fill_between(
            x_grid,
            fhat - 2 * se_fhat,
            fhat + 2 * se_fhat,
            color=band_color,
            alpha=band_alpha,
            linewidth=0,
        )
        ax.plot(x_grid, fhat, color=color, linewidth=1.0)
        if rug:
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            ax.plot(
                x,
                np.zeros_like(x),
                "|",
                transform=trans,
                color="black",
                markersize=6,
                alpha=0.6,
            )
        ax.set_xlabel(label)
        ax.set_ylabel(f"Partial for {label}")

    def plot(self, figsize=None, smooth=True, label_n=3):
        """4-panel ``plot.lm``-style diagnostic (residuals vs fitted,
        normal QQ, scale-location, leverage) — hea's lm/glm panel applied
        to the GAM. mgcv's gam.check panel is ``plot_check`` (drawn by
        ``check()``); per-smooth effect curves (mgcv's plot.gam) are
        ``plot_smooth``; the 2D fitted-surface viewer (vis.gam) is
        ``vis``.
        """
        if getattr(self, "_md", None) is not None:
            raise NotImplementedError(
                "the lm-style diagnostic panel needs scalar-response GLM "
                "quantities (hat values, standardized residuals) that "
                "multi-LP general-family fits don't define; use check() "
                "/ plot_check() and plot_smooth() instead."
            )
        if figsize is None:
            figsize = (10, 8)
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        self.plot_residuals(ax=axes[0, 0], smooth=smooth, label_n=label_n)
        self.plot_qq(ax=axes[0, 1], label_n=label_n)
        self.plot_scale_location(ax=axes[1, 0], smooth=smooth, label_n=label_n)
        self.plot_leverage(ax=axes[1, 1], smooth=smooth, label_n=label_n)
        fig.tight_layout()
        return fig


def _row_frame(values: np.ndarray, columns: list[str]) -> pl.DataFrame:
    flat = np.asarray(values, dtype=float).reshape(-1)
    if columns and len(set(columns)) == len(columns):
        return pl.DataFrame([flat], schema=list(columns), orient="row")
    return pl.DataFrame({c: [float(flat[i])] for i, c in enumerate(columns)})


def _add_null_space_penalties(blocks: list[SmoothBlock]) -> list[SmoothBlock]:
    """Mirror mgcv's ``null.space.penalty=TRUE`` (``gam(..., select=TRUE)``)."""
    eps = float(np.finfo(float).eps)
    threshold_factor = eps**0.66
    out: list[SmoothBlock] = []
    for b in blocks:
        S_list = [np.asarray(s, dtype=float) for s in b.S]
        if not S_list:
            out.append(b)
            continue
        p = b.X.shape[1]
        Sf = None
        need_full = True
        if len(S_list) == 1:
            # smooth.r:4231-4246: a penalty already diag(S11, .., 0, ..)
            # gets the complementary 0/1 diagonal directly.
            S1 = S_list[0]
            S11 = float(S1[0, 0])
            rank = b.rank[0] if b.rank is not None else _penalty_rank(S1)
            D = np.diag(np.concatenate([np.full(rank, S11), np.zeros(p - rank)]))
            if float(np.max(np.abs(S1 - D))) <= abs(S11) * eps**0.8:
                need_full = False
                if p > rank:
                    Sf = np.diag(np.concatenate([np.zeros(rank), np.ones(p - rank)]))
        if need_full:
            # smooth.r:4249-4250: the loop starts at 1, so with several
            # penalties S[[1]] enters St twice.
            St = S_list[0].copy()
            if len(S_list) > 1:
                for Sj in S_list:
                    St = St + Sj
            eigvals, eigvecs = _r_eigen_sym(St)
            max_eig = float(eigvals.max()) if eigvals.size else 0.0
            null_mask = eigvals < max_eig * threshold_factor
            if max_eig > 0.0 and bool(np.any(null_mask)):
                U = eigvecs[:, null_mask]
                Sf = r_matprod(U, np.ascontiguousarray(U.T))
        if Sf is None:
            out.append(b)
            continue
        # smooth.r:4241-4243/4256-4259: the smooth keeps every other field
        out.append(
            dataclasses.replace(
                b,
                S=S_list + [Sf],
                S_scale=(None if b.S_scale is None else list(b.S_scale) + [1.0]),
            )
        )
    return out


def _augment_smX(
    b: SmoothBlock, p_ind: np.ndarray, nobs: int, np_tot: int, nc: int
) -> np.ndarray:
    """mgcv ``augment.smX`` (mgcv.r:538-562): the smooth's model matrix
    stacked over a scaled √total-penalty block laid into the smooth's
    parameter rows of the shared (nobs+np+nc)-row frame, so
    ``fixDependence`` mostly only sees NULL-space dependencies.
    (mgcv.r:1266 runs after smoothCon absorb.cons=TRUE), so there are
    no ``C`` blocks and ``nc = 0``: the ``C/norm(C)`` rows never
    materialize.
    """
    X = np.asarray(b.X, dtype=float)
    ns = len(b.S)
    if ns == 0 and nc == 0:
        return np.vstack([X, np.zeros((np_tot, X.shape[1]))])
    S0 = np.asarray(b.S[0], dtype=float)
    ind = r_colsums(np.abs(S0), mean=True) != 0
    # mean() of a matrix runs down its columns
    maX = r_mean(np.abs(X[:, ind]).ravel(order="F"))
    sqrmaX = maX * maX
    alpha = sqrmaX / r_mean(np.abs(S0[np.ix_(ind, ind)]).ravel(order="F"))
    St = S0 * alpha
    for Sj in b.S[1:]:
        Sj = np.asarray(Sj, dtype=float)
        indj = r_colsums(np.abs(Sj), mean=True) != 0
        alpha = sqrmaX / r_mean(np.abs(Sj[np.ix_(indj, indj)]).ravel(order="F"))
        St = St + Sj * alpha
    rS = _mroot(St, rank=St.shape[1])  # chol root, k columns
    Xa = np.vstack([X, np.zeros((np_tot + nc, X.shape[1]))])
    Xa[nobs + np.asarray(p_ind, dtype=np.intp), :] = rS.T
    return Xa


def _r_qr_rank(S: np.ndarray, tol: float) -> int:
    """R ``qr(S, tol=tol, LAPACK=FALSE)$rank`` — dqrdc2's rank-revealing
    count (gam.side's post-drop penalty-rank recompute, mgcv.r:674)."""
    S = np.asarray(S, dtype=float)
    if S.size == 0:
        return 0
    from ..R.linalg import dqrls_rank

    return dqrls_rank(S, tol=tol)[0]


def _apply_gam_side(
    blocks: list[SmoothBlock],
    X_param: np.ndarray | None = None,
    tol: float = float(np.finfo(float).eps) ** 0.5,
    with_pen: bool = True,
) -> list[SmoothBlock]:
    """mgcv ``gam.side`` (mgcv.r:565-720) — identifiability constraints
    for nested/partially-nested smooths, mechanical port of the live
    ``with.pen=TRUE`` call (mgcv.r:1266).
    """
    m = len(blocks)
    if m == 0:
        return blocks
    nobs = int(np.asarray(blocks[0].X).shape[0])
    ncol_xp = 0 if X_param is None else int(X_param.shape[1])
    if not with_pen:
        # mgcv.r:574-576: with.pen=FALSE is only possible when the
        # problem is not over-parameterized; reset if it is.
        with_pen = nobs < ncol_xp + sum(int(np.asarray(b.X).shape[1]) for b in blocks)

    # vn: per-variable names with by/by-level appended (mgcv.r:580-587)
    vns: list[list[str]] = []
    max_dim = 1
    for b in blocks:
        by_suffix = ""
        bm = getattr(b.spec, "by", None) if b.spec is not None else None
        if bm is not None:
            by_suffix = str(getattr(bm, "expr", ""))
            lev = getattr(bm, "level", None)
            if lev is not None:
                by_suffix += str(lev)
        vns.append([t + by_suffix for t in b.term])
        max_dim = max(max_dim, _smooth_dim(b))
    all_names = [nm for vn in vns for nm in vn]
    if len(all_names) == len(set(all_names)):
        return blocks  # no repeats => no nesting

    # intercept present in X_param: a column with ``sd`` below eps^.75, or
    # the constant in its span by ``qr.fitted(qr(Xp), 1)`` (mgcv.r:597-604)
    intercept = False
    if ncol_xp:
        Xp = np.asarray(X_param, dtype=float)
        tol_i = float(np.finfo(float).eps) ** 0.75
        if any(math.sqrt(r_var(Xp[:, j])) < tol_i for j in range(ncol_xp)):
            intercept = True
        else:
            f = np.ones(Xp.shape[0])
            ff = r_qr_fitted(r_qr(Xp), f)
            if float(np.max(np.abs(ff - f))) < tol_i:
                intercept = True

    # sm.id: per variable name, the side-constrained smooths that use it,
    # ascending dim then model order (mgcv.r:606-620)
    sm_id: dict[str, list[int]] = {}
    for d in range(1, max_dim + 1):
        for i, b in enumerate(blocks):
            if _smooth_dim(b) == d and _side_constrain(b):
                for nm in vns[i][:d]:
                    sm_id.setdefault(nm, []).append(i)
    if max_dim == 1:
        import warnings as _warnings

        _warnings.warn("model has repeated 1-d smooths of same variable.", stacklevel=2)

    nc = 0  # largest per-smooth C block — always 0 (absorbed cons)
    p_inds: list[np.ndarray] = []
    np_tot = 0
    if with_pen:
        # parameter indices over ALL smooths, model order, sized on the
        # PRE-surgery column counts (mgcv.r:629-637)
        k = 0
        for b in blocks:
            k1 = k + int(np.asarray(b.X).shape[1])
            p_inds.append(np.arange(k, k1))
            k = k1
        np_tot = k

    out = list(blocks)
    xa_cache: dict[int, np.ndarray] = {}

    def _xa(idx: int) -> np.ndarray:
        got = xa_cache.get(idx)
        if got is None:
            got = xa_cache[idx] = _augment_smX(out[idx], p_inds[idx], nobs, np_tot, nc)
        return got

    for d in range(1, max_dim + 1):
        for i in range(m):
            b = out[i]
            if _smooth_dim(b) != d or not _side_constrain(b):
                continue
            if with_pen:
                if intercept:
                    X1 = np.zeros((nobs + np_tot + nc, 1))
                    X1[:nobs, 0] = 1.0
                else:
                    X1 = np.zeros((nobs + np_tot + nc, 0))
            else:
                X1 = np.ones((nobs, 1 if intercept else 0))
            x1comp: list[int] = []
            for nm in vns[i][:d]:
                blist = sm_id[nm]
                k_pos = blist.index(i)
                for ell in blist[:k_pos]:
                    if ell in x1comp:
                        continue
                    x1comp.append(ell)
                    if with_pen:
                        X1 = np.hstack([X1, _xa(ell)])
                    else:
                        X1 = np.hstack([X1, np.asarray(out[ell].X, dtype=float)])
            if X1.shape[1] == int(intercept):
                ind = None
            elif with_pen:
                ind = _fix_dependence(X1, _xa(i), tol=tol)
            else:
                ind = _fix_dependence(X1, np.asarray(b.X, dtype=float), tol=tol)
            if not ind:
                continue

            Xb = np.asarray(b.X, dtype=float)
            drop = set(ind)
            keep = [c for c in range(Xb.shape[1]) if c not in drop]
            new_X = Xb[:, keep]
            # penalties: slice, recompute rank (R's dqrdc2 qr at this
            # tol, mgcv.r:672-675), delete rank-0 penalties together
            # with their S.scale entries (mgcv.r:676-681)
            new_S: list[np.ndarray] = []
            new_rank: list[int] = []
            new_scale: list[float] | None = [] if b.S_scale is not None else None
            for j, Sj in enumerate(b.S):
                Sj = np.asarray(Sj, dtype=float)[np.ix_(keep, keep)]
                if not np.any(Sj != 0):
                    rank = 0
                else:
                    rank = _r_qr_rank(Sj, tol)
                if rank == 0:
                    continue
                new_S.append(Sj)
                new_rank.append(rank)
                if new_scale is not None:
                    new_scale.append(_block_s_scale(b, j))
            if b.spec is None:
                new_spec = None
            else:
                pkeep, Xp = keep, b.spec.Xp
                if Xp is not None:
                    # the prediction basis differs from the fit one: its
                    # columns to delete, as many as in the fit basis, from
                    # the prediction model matrix and penalties
                    # (mgcv.r:704-716), which PredictMat drops
                    Xp = np.asarray(Xp, dtype=float)
                    if with_pen:
                        smi = SmoothBlock(
                            label=b.label,
                            term=b.term,
                            cls=b.cls,
                            X=Xp,
                            S=list(b.spec.Sp or []),
                        )
                        Xpa = _augment_smX(smi, p_inds[i], nobs, np_tot, nc)
                        ind_p = _fix_dependence(X1, Xpa, tol=tol, rank_def=len(ind))
                    else:
                        ind_p = _fix_dependence(X1, Xp, tol=tol, rank_def=len(ind))
                    pkeep = [c for c in range(Xp.shape[1]) if c not in set(ind_p)]
                    Xp = Xp[:, pkeep]
                keep_arr = np.asarray(pkeep, dtype=np.intp)
                prior = b.spec.keep_cols
                new_keep = keep_arr if prior is None else prior[keep_arr]
                new_spec = dataclasses.replace(b.spec, keep_cols=new_keep, Xp=Xp)
            # gam.side changes the smooth's X, penalties, their ranks and
            # scale (mgcv.r:666-680); its other fields stay
            out[i] = dataclasses.replace(
                b, X=new_X, S=new_S, spec=new_spec, S_scale=new_scale, rank=new_rank
            )
    return out


def _smooth_dim(b: SmoothBlock) -> int:
    """mgcv's ``sm$dim``: the block's own record where its constructor set
    one apart from the term count, else the number of terms."""
    return b.dim if b.dim is not None else len(b.term)


def _side_constrain(b: SmoothBlock) -> bool:
    """Mirrors mgcv's ``smooth$side.constrain``: TRUE unless the
    constructor opts out — re (smooth.r:2633), fs (smooth.r:2121) and
    sz (smooth.r:2305), all "really random effects" whose penalties
    keep a rank-deficient X estimable."""
    return b.cls not in ("re.smooth.spec", "fs.interaction", "sz.interaction")


def _fix_dependence(
    X1: np.ndarray,
    X2: np.ndarray,
    tol: float = float(np.finfo(float).eps) ** 0.5,
    rank_def: int = 0,
) -> list[int]:
    """mgcv ``fixDependence`` (mgcv.r), the default ``strict = FALSE``
    branch: the 0-based columns of ``X2`` to delete so that it is of full
    rank given ``X1``. ``qr(X1, LAPACK = TRUE)``, the rows of ``Q'X2`` past
    ``ncol(X1)``, their own LAPACK QR, and the trailing pivots of the block
    of ``R`` whose mean absolute value falls below ``|R[1,1]| * tol`` of
    ``X1`` (or the last ``rank_def`` when that is given)."""
    n, r = X1.shape
    if r == 0 or n <= r:
        return []
    qr1 = r_qr_lapack(X1)
    R11 = abs(float(r_qr_R(qr1)[0, 0]))
    QtX2 = r_qr_qy_lapack(qr1, X2, transpose=True)[r:n, :]
    qr2 = r_qr_lapack(QtX2)
    R = r_qr_R(qr2)
    r0 = r = R.shape[0]
    if 0 < rank_def <= R.shape[0]:
        r0 = r - rank_def
    else:
        while (
            r0 > 0
            and r_mean(np.abs(R[r0 - 1 : r, r0 - 1 : r]).ravel(order="F")) < R11 * tol
        ):
            r0 -= 1
    r0 += 1
    if r0 > r:
        return []
    return [int(c) - 1 for c in qr2["pivot"][r0 - 1 : r]]


def _sym_rank(S: np.ndarray) -> int:
    """Numerical rank of a symmetric matrix via eigendecomposition."""
    if S.size == 0:
        return 0
    w = np.linalg.eigvalsh(0.5 * (S + S.T))
    if w.size == 0:
        return 0
    tol = max(1e-12, w.max() * 1e-10) if w.max() > 0 else 1e-12
    return int(np.sum(w > tol))


def _r_cond(R: np.ndarray) -> float:
    """mgcv ``R_cond`` (gdi.c:2851): condition estimate of an upper
    triangular ``R`` by the Cline-Moler-Stewart-Wilkinson (1979) recursion
    (Golub & Van Loan 1996): solve ``R'y = +-e`` choosing each sign for
    growth, then ``kappa = ||R||_inf * ||y||_inf``. As mgcv.so computes it:
    the updates ``p[i] + R[i,k]*y`` fused on arm64 and every sum
    accumulated in index order."""
    c = R.shape[1]
    if c == 0:
        return 0.0

    def seqsum(v: np.ndarray) -> float:
        return float(np.cumsum(v)[-1]) if v.size else 0.0

    y = np.zeros(c)
    p_acc = np.zeros(c)
    y_inf = 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for k in range(c - 1, -1, -1):
            yp = (1.0 - p_acc[k]) / R[k, k]
            ym = (-1.0 - p_acc[k]) / R[k, k]
            pp = _rfma_vec(R[:k, k], yp, p_acc[:k])
            pm = _rfma_vec(R[:k, k], ym, p_acc[:k])
            if abs(yp) + seqsum(np.abs(pp)) >= abs(ym) + seqsum(np.abs(pm)):
                y[k] = yp
                p_acc[:k] = pp
            else:
                y[k] = ym
                p_acc[:k] = pm
            kappa = abs(y[k])
            y_inf = max(y_inf, kappa)
        R_inf = 0.0
        for i in range(c):
            kappa = seqsum(np.abs(R[i, i:c]))
            R_inf = max(R_inf, kappa)
    return R_inf * y_inf


def _mgcv_dchol(dA: np.ndarray, R: np.ndarray) -> np.ndarray:
    """mgcv's C ``dchol`` (mat.c): dR/dx for the Cholesky factor R of A
    (R'R = A) given dA/dx, upper triangles only. Each element's sum adds
    ``fma(R[k,i], dR[k,j], R[k,j]*dR[k,i])`` over k in order, unfused; the
    off-diagonal update ``(dA - x) - R[i,j]*dR[i,i]`` is fused, as compiled."""
    p = R.shape[0]
    dR = np.zeros((p, p))
    for i in range(p):
        if i:
            t = _rfma_vec(R[:i, i, None], dR[:i, i:], R[:i, i:] * dR[:i, i, None])
            x = np.add.accumulate(t, axis=0)[-1]
        else:
            x = np.zeros(p)
        dR[i, i] = (dA[i, i] - x[0]) * 0.5 / R[i, i]
        for jj in range(1, p - i):
            j = i + jj
            dR[i, j] = _rfma(-R[i, j], dR[i, i], dA[i, j] - x[jj]) / R[i, i]
    return dR


def _mgcv_vcorr(dR: list[np.ndarray], Vr: np.ndarray) -> np.ndarray:
    """mgcv's C ``vcorr`` (mat.c) for ``trans = FALSE``: the covariance of
    ``sum_k dR_k z r_k``. For each row i, ``Vi`` (rows i.. of the dR_k laid
    out side by side) times ``Vr`` by ``dgemm``, then each entry one fused
    multiply-add chain over k and the row."""
    p = dR[0].shape[0]
    M = len(dR)
    Vb = np.zeros((p, p))
    for i in range(p):
        Vi = np.column_stack([d[i, i:] for d in dR])
        ViV = _mgcv_mmult(Vi, Vr)
        for j in range(i, p):
            a = np.concatenate([ViV[j - i :, k] for k in range(M)])
            b = np.concatenate([d[j, j:] for d in dR])
            Vb[i, j] = Vb[j, i] = _rfma_dot(a, b)
    return Vb


def _gam_setup_P(X: np.ndarray, Xp: np.ndarray) -> np.ndarray:
    """gam.setup's ``G$P`` (mgcv.r:1352-1374), the map from the fitted
    coefficients to the prediction parameterization, ``Xp P = X``: through
    ``qr(Xp, LAPACK = TRUE)``, ``Rrank``, ``qr.qty`` and ``backsolve``, or for
    a rank-deficient ``Xp`` ``forwardsolve`` on a LINPACK ``qr`` of the
    leading rows of ``t(R)`` and ``qr.qy``; rows put back in ``Xp``'s column
    order."""
    qrx = r_qr_lapack(Xp)
    R = r_qr_R(qrx)
    p = R.shape[1]
    rank = _R_rank(R)
    QtX = r_qr_qy_lapack(qrx, X, transpose=True)[:rank, :]
    if rank < p:
        qrr = r_qr(np.ascontiguousarray(R[:rank, :].T), tol=0.0)
        Rr = r_qr_R(qrr)
        P = r_backsolve(np.ascontiguousarray(Rr.T), QtX, upper=False)
        P = r_qr_qy(qrr, np.vstack([P, np.zeros((p - rank, p))]))
    else:
        P = r_backsolve(R, QtX)
    out = np.empty_like(P)
    out[qrx["pivot"] - 1] = P
    return out


def _R_rank(R: np.ndarray, tol: float = float(np.finfo(float).eps) ** 0.9) -> int:
    """mgcv ``Rrank`` (mgcv.r:4-17): rank of a *pivoted* upper-triangular
    ``R`` by reducing rank until the Cline condition estimate of the
    leading block satisfies ``κ · tol < 1``. The default ``tol`` is
    mgcv's ``eps^0.9``; callers that mirror an mgcv call with a different
    tolerance pass it explicitly.
    """
    rank = min(R.shape[0], R.shape[1])
    while rank > 0:
        rcond = _r_cond(R[:rank, :rank])
        if rcond * tol < 1.0:
            break
        rank -= 1
    return rank


def _pls_rank_drop(
    Xw: np.ndarray, slots: list[_PenaltySlot], p: int
) -> tuple[int, np.ndarray]:
    """mgcv's fitting-rank determination from ``gdiPK``
    (gdi.c:1740-1775): stack the R factor of QR(√W·X) on the *balanced*
    penalty square root (totalPenaltySpace's E — λ-independent, so
    identifiability doesn't drift with λ̂), each part divided by its own
    Frobenius norm; pivoted QR of the stack; reduce rank by the Cline
    condition estimate at ``rank.tol = √eps``; the dropped columns are
    the trailing pivots (sorted ascending, like gdi.c's qsort).
    Exact-alias columns (bit-identical up to sign) are canonicalized so
    the earliest twin is kept on every BLAS build — see below.
    Returns ``(rank, drop)``."""
    R1 = np.linalg.qr(Xw, mode="r")
    if slots and any(np.any(sl.S) for sl in slots):
        _Y, _Z, E = _total_penalty_space(slots, p)  # E'E = St
    else:
        E = np.zeros((0, p))
    R1_norm = float(np.sqrt(np.sum(R1 * R1)))
    parts = [R1 / R1_norm if R1_norm > 0 else R1]
    if E.shape[0] > 0:
        E_norm = float(np.sqrt(np.sum(E * E)))
        if E_norm > 0:
            parts.append(E / E_norm)
    aug = np.vstack(parts)
    if p > 1:
        cn = np.einsum("ij,ij->j", Xw, Xw)
        if E.shape[0]:
            cn = cn + np.einsum("ij,ij->j", E, E)
        norm_groups: dict[float, list[int]] = {}
        for j in range(p):
            norm_groups.setdefault(float(cn[j]), []).append(j)
        for group in norm_groups.values():
            if len(group) < 2:
                continue
            seen: dict[tuple[bytes, bytes], int] = {}
            for j in group:
                key = (Xw[:, j].tobytes(), E[:, j].tobytes())
                neg = ((-Xw[:, j]).tobytes(), (-E[:, j]).tobytes())
                if key in seen or neg in seen:
                    aug[:, j] = 0.0
                else:
                    seen[key] = j
    from scipy.linalg import qr as _scipy_qr

    R_piv, piv = _scipy_qr(aug, mode="r", pivoting=True)
    # gam.fit3 overrides the fitting-path rank tolerance to eps*100
    # (gam.fit3.r:133) — both pls_fit1 and gdi1 receive that value, not
    # gam.control's √eps (which magic's GCV path uses).
    rank = _R_rank(R_piv, tol=float(np.finfo(float).eps) * 100.0)
    drop = np.sort(piv[rank:]) if rank < p else np.zeros(0, dtype=int)
    return rank, drop, R1


def _r_eigen_sym(A: np.ndarray, only_values: bool = False):
    """R ``eigen(A, symmetric=TRUE)`` (``hea._rlinalg.r_eigen_sym``).

    The routine decides each eigenvector's sign. Fitted quantities do not
    depend on it, but mgcv's ``initial.spg`` combines the reparameterized
    model matrix with penalties in the original basis, so the starting
    smoothing parameters, and with them the outer iteration's path, do."""
    from .._rlinalg import r_eigen_sym

    return r_eigen_sym(A, only_values=only_values)


def _mroot(A: np.ndarray, rank: int | None = None, method: str = "chol") -> np.ndarray:
    """mgcv ``mroot(A, rank, method)`` (mgcv.r:4444-4470): B with
    ``B @ B.T = A`` and ``rank`` columns. ``method="chol"`` uses pivoted
    Cholesky (LAPACK dpstrf — R's ``chol(pivot=TRUE)``); ``method="svd"``
    uses the symmetric eigendecomposition (mgcv's own shortcut: "same as
    svd for +ve semi def, but faster"), detecting rank from
    ``values > max(values)·eps`` when not supplied. Non-symmetric input
    stops, per mgcv's ``isTRUE(all.equal(A, t(A)))`` guard."""
    q = A.shape[0]
    if q == 0:
        return np.zeros((0, 0))
    if not r_all_equal(A.ravel(order="F"), A.T.ravel(order="F")):
        raise ValueError("Supplied matrix not symmetric")
    if method == "svd":
        vals, vecs = _r_eigen_sym(A)
        if rank is None or rank < 1:
            rank = int(np.sum(vals > vals.max() * np.finfo(float).eps))
        if rank == 0:
            raise ValueError("Something wrong - matrix probably not +ve semi definite")
        return vecs[:, :rank] * np.sqrt(vals[:rank])
    elif method == "chol":
        # L <- chol(A, pivot=TRUE, tol=0) (its trailing block zero), then
        # t(L[, order(pivot)][1:rank, ])
        U, piv, r_eff = r_chol(A, pivot=True, tol=0.0)
        if rank is None or rank < 1:
            rank = r_eff
        return np.ascontiguousarray(U[:rank, np.argsort(piv, kind="stable")].T)
    raise ValueError("method not recognised.")


def _mgcv_mmult(B: np.ndarray, C: np.ndarray, bt: int = 0, ct: int = 0) -> np.ndarray:
    """mgcv's ``mgcv_mmult`` (mat.c) for distinct operands: one ``dgemm``
    with B and C transposed as ``bt``/``ct`` say."""
    from .._rblas import dgemm

    return np.asarray(
        dgemm(1.0, np.asfortranarray(B), np.asfortranarray(C), trans_a=bt, trans_b=ct)
    )


def _mgcv_getXXt(X: np.ndarray) -> np.ndarray:
    """mgcv's ``getXXt``: ``dsyrk('L', 'N')`` for the lower triangle of
    ``X X'``, then the upper filled from it."""
    from .._rblas import dsyrk

    out = np.array(dsyrk(1.0, np.asfortranarray(X), lower=1, trans=0))
    iu = np.triu_indices(out.shape[0], 1)
    out[iu] = out.T[iu]
    return out


_tr_bt_ab_rs = rs_fn("tr_bt_ab")


def _mgcv_trBtAB(A: np.ndarray, B: np.ndarray) -> float:
    """mgcv's ``trBtAB`` as compiled inline in get_stableS: for each column
    j of B and k of A, ``tr += A[i,k]*B[i,j]*B[k,j]`` over i - eight terms
    at a time rounded (both products) and added in order, the last
    ``n % 8`` (all when n < 8) with the final product fused."""
    if _tr_bt_ab_rs is not None:
        return float(
            _tr_bt_ab_rs(np.asarray(A, dtype=float), np.asarray(B, dtype=float))
        )
    n, m = B.shape
    nv = n - n % 8 if n >= 8 else 0
    tr = 0.0
    for j in range(m):
        bj = B[:, j]
        for k in range(n):
            x = B[k, j]
            ak = A[:, k]
            if nv:
                tr = float(
                    np.add.accumulate(np.concatenate([[tr], (ak[:nv] * bj[:nv]) * x]))[
                        -1
                    ]
                )
            for i in range(nv, n):
                tr = _rfma(ak[i] * bj[i], x, tr)
    return tr


def _mgcv_trAB(A: np.ndarray, B: np.ndarray) -> float:
    """mgcv's ``trAB`` (n x m ``A``, m x n ``B``): ``tr += B[j,i]*A[i,j]``,
    j outer and i inner, one fused multiply-add chain."""
    return _rfma_dot(
        np.ascontiguousarray(B).ravel(order="C"), np.asfortranarray(A).ravel(order="F")
    )


def _qr_ldet_inv(X: np.ndarray, get_inv: bool) -> tuple[float, np.ndarray | None]:
    """mgcv ``qr_ldet_inv`` (gdi.c:257): ``mgcv_qr`` (LAPACK ``dgeqp3``),
    ``log|X|`` as the in-order sum of ``log|R_ii|`` and, optionally, the
    inverse ``R^{-1} Q'`` (``Q'`` by ``dormqr`` on the identity, then
    ``mgcv_backsolve``'s ``dtrsm``) with its rows unpivoted."""
    qrx = r_qr_lapack(X)
    qr_a = qrx["qr"]
    r = X.shape[0]
    ldet = 0.0
    for i in range(r):
        ldet += math.log(abs(qr_a[i, i]))
    Xi = None
    if get_inv:
        Qt = r_qr_qy_lapack(qrx, np.eye(r), transpose=True)
        RiQt = r_backsolve(np.triu(qr_a[:r, :r]), Qt)
        Xi = np.empty_like(RiQt)
        Xi[qrx["pivot"] - 1, :] = RiQt
    return ldet, Xi


def _get_stable_S(
    rS_list: list[np.ndarray],
    sp: np.ndarray,
    deriv: int,
    d_tol: float,
    r_tol: float,
    fixed_penalty: bool = False,
):
    """mgcv ``get_stableS`` (gdi.c:550-792) as compiled: similarity
    transform of ``S = Σ λ_i S_i`` (S_i = rS_i rS_i', ``getXXt``) that
    prevents "dominant machine zero leakage" between penalty components,
    plus log|S| and its first/second derivatives wrt log(sp) in the
    transformed space. The weighted sums ``+= S_i * sp_i`` are fused,
    the Frobenius norms one fused chain, the products ``mgcv_mmult``'s
    dgemm with its transposes and the eigen-decompositions mgcv_symeig's
    dsyevr."""
    q = rS_list[0].shape[0]
    Mf = len(rS_list)
    M = Mf - 1 if fixed_penalty else Mf
    spf = np.ones(Mf)
    spf[:M] = np.asarray(sp, dtype=float)
    rS = [np.asarray(r, dtype=float).copy() for r in rS_list]
    Si = [_mgcv_getXXt(r) for r in rS]  # shrinking Q×Q blocks
    gamma = np.ones(Mf, dtype=bool)
    K = 0
    Q = q
    S = np.zeros((q, q))
    Qf = np.zeros((q, q))
    it = 0
    while True:
        it += 1
        frob = np.zeros(Mf)
        max_frob = 0.0
        for i in range(Mf):
            if gamma[i]:
                v = Si[i].ravel(order="F")
                frob[i] = math.sqrt(_rfma_dot(v, v))
                max_frob = max(max_frob, frob[i] * spf[i])
        alpha = np.zeros(Mf, dtype=bool)
        gamma1 = np.zeros(Mf, dtype=bool)
        for i in range(Mf):
            if gamma[i]:
                if frob[i] * spf[i] > max_frob * d_tol:
                    alpha[i] = True
                else:
                    gamma1[i] = True
        if gamma1.any():
            Sb = np.zeros((Q, Q))
            for i in range(Mf):
                if alpha[i]:
                    Sb = Sb + Si[i] / frob[i]
            ev_asc = _r_eigen_sym(Sb, only_values=True)[::-1]  # ascending
            r = 1
            while r < Q and ev_asc[Q - r - 1] > ev_asc[Q - 1] * r_tol:
                r += 1
        else:
            r = Q
        if Q == r:
            if it == 1:
                for i in range(Mf):
                    S = _rfma_vec(Si[i], spf[i], S)
                Qf = np.eye(q)
            break
        Sb = np.zeros((Q, Q))
        for i in range(Mf):
            if alpha[i]:
                Sb = _rfma_vec(Si[i], spf[i], Sb)
        ev, U = _r_eigen_sym(Sb)  # mgcv_symeig, descending
        if it == 1:
            Qf = U.copy()  # Q == q here
        else:
            Qf[:, K : K + Q] = _mgcv_mmult(Qf[:, K : K + Q], U)
        Sg = np.zeros((Q, Q))
        for i in range(Mf):
            if gamma1[i]:
                Sg = _rfma_vec(Si[i], spf[i], Sg)
        if K > 0:
            Bblk = _mgcv_mmult(S[:K, K : K + Q], U)
            S[:K, K : K + Q] = Bblk
            S[K : K + Q, :K] = Bblk.T
        C = _mgcv_mmult(U, _mgcv_mmult(Sg, U), bt=1)
        C[np.arange(r), np.arange(r)] += ev[:r]
        S[K : K + Q, K : K + Q] = C
        for k in range(M):
            if alpha[k]:
                rS[k][K : K + r, :] = _mgcv_mmult(U[:, :r], rS[k][K : K + Q, :], bt=1)
                rS[k][K + r : K + Q, :] = 0.0
            elif gamma1[k]:
                rS[k][K : K + Q, :] = _mgcv_mmult(U, rS[k][K : K + Q, :], bt=1)
        Un = U[:, r:]
        for i in range(Mf):
            if gamma1[i]:
                Si[i] = _mgcv_mmult(_mgcv_mmult(Un, Si[i], bt=1), Un)
        K += r
        Q -= r
        gamma = gamma1

    det, B = _qr_ldet_inv(S, get_inv=bool(deriv))
    det1 = None
    det2 = None
    if deriv:
        det1 = np.array([_mgcv_trBtAB(B, rS[i]) * sp[i] for i in range(M)])
    if deriv == 2:
        P = [_mgcv_mmult(_mgcv_mmult(B, rS[i]), rS[i], ct=1) for i in range(M)]
        det2 = np.empty((M, M))
        for i in range(M):
            for j in range(i, M):
                det2[i, j] = det2[j, i] = -(sp[i] * sp[j]) * _mgcv_trAB(P[i], P[j])
        det2[np.arange(M), np.arange(M)] += det1
    return S, Qf, rS, float(det), det1, det2


def _gam_reparam(
    rS_list: list[np.ndarray], lsp: np.ndarray, deriv: int, fixed_penalty: bool = False
) -> dict:
    """mgcv ``gam.reparam`` (gam.fit3.r:9-62): get_stableS plus the
    stable square root ``E`` (E'E = S) from diagonally pre-conditioned
    pivoted Cholesky. Returns dict(S, E, Qs, rS, det, det1, det2)."""
    d_tol = float(np.finfo(float).eps) ** 0.3
    r_tol = float(np.finfo(float).eps) ** 0.75
    S, Qs, rS_t, det, det1, det2 = _get_stable_S(
        rS_list,
        np.exp(np.asarray(lsp, dtype=float)),
        deriv,
        d_tol,
        r_tol,
        fixed_penalty=fixed_penalty,
    )
    S = 0.5 * (S + S.T)
    q = S.shape[0]
    p = _rpow(np.abs(np.diag(S)), 0.5)  # abs(diag(S))^.5: R_pow, i.e. libm pow
    p[p == 0] = 1.0
    St = S / p[:, None] / p[None, :]
    St = 0.5 * (St + St.T)
    E = (_mroot(St, rank=q) * p[:, None]).T
    return {
        "S": S,
        "E": E,
        "Qs": Qs,
        "rS": rS_t,
        "det": det,
        "det1": det1,
        "det2": det2,
    }


# ---------------------------------------------------------------------------
# Sl penalty machinery — mgcv fast-REML.r (Sl.setup / ldetS / appliers).
#
# The block-diagonal penalty representation gam.fit5 (general families) and
# bam's discrete fitter are built on. Port of the DEFAULT path only:
# dense, cholesky=FALSE, no.repara=FALSE — exactly what estimate.gam uses
# for general families (mgcv.r:1899 `Sl.setup(G)`). Out of scope (raise or
# absent, never silent): sparse=TRUE, cholesky=TRUE (ldetSt/iniStrans/
# singleStrans), paraPen blocks, non-linear (`updateS`) blocks, `nl.reg`.
# hea-side simplifications that are exact for hea's smooth zoo: every block
# is linear with repara=TRUE (mgcv sets repara=FALSE only for g.index
# smooths, smooth.r:3819 — none exist here).
#
# Index convention: `start`/`stop` are 0-based half-open (Python slices);
# mgcv's are 1-based inclusive. All other arithmetic is line-by-line.
# ---------------------------------------------------------------------------


class _SlBlock:
    """One block of the block-diagonal total penalty (mgcv Sl[[b]])."""

    __slots__ = (
        "D",
        "Di",
        "S",
        "Srp",
        "St",
        "ind",
        "lam",
        "ldet",
        "rS",
        "rank",
        "repara",
        "start",
        "stop",
    )

    def __init__(
        self,
        *,
        start: int,
        stop: int,
        S: list[np.ndarray],
        rank: int,
        repara: bool,
        lam: np.ndarray,
        D: np.ndarray | None,
        Di: np.ndarray | None,
        ind: np.ndarray,
        ldet: float = 0.0,
        rS: list[np.ndarray] | None = None,
    ):
        self.start = start  # 0-based first coef of the block
        self.stop = stop  # past-end (Python half-open)
        self.S = S  # penalties (projected if multi-S)
        self.rank = rank
        self.repara = repara
        self.lam = lam  # per-S λ (setup scaling; ldetS updates)
        self.D = D  # diag vector or matrix transform
        self.Di = Di
        self.ind = ind  # boolean penalized mask within block
        self.ldet = ldet  # initial-repara log-det correction
        self.rS = rS  # multi-S roots (projected)
        self.Srp = None  # per-term λᵢSᵢ in ldetS repara coords
        self.St = None  # block total penalty at current λ

    @property
    def n_sp(self) -> int:
        return len(self.S)

    def pen_cols(self) -> np.ndarray:
        """Absolute column indices of the penalized coefs of this block —
        mgcv's ``(start:stop)[ind]``."""
        return np.arange(self.start, self.stop)[self.ind]


class _Sl:
    """Container for the Sl block list + Sl.setup attributes."""

    __slots__ = ("E", "S", "blocks", "lam0", "p")

    def __init__(
        self,
        blocks: list[_SlBlock],
        E: np.ndarray,
        S: np.ndarray,
        lam0: np.ndarray,
        p: int,
    ):
        self.blocks = blocks
        self.E = E  # attr(Sl,"E"): E'E = balanced penalty
        self.S = S  # attr(Sl,"S"): balanced total penalty
        self.lam0 = lam0  # attr(Sl,"lambda")
        self.p = p

    def __len__(self) -> int:
        return len(self.blocks)


def _sl_setup(slots: list[_PenaltySlot], p: int) -> _Sl:
    """mgcv ``Sl.setup`` (fast-REML.r:68-429), default dense
    non-Cholesky path. Penalties sharing a column range form one block,
    split into singletons when their footprints do not overlap
    (fast-REML.r:175-225). Then each block is reparameterized: a diagonal
    singleton is rescaled to unit penalized diagonal, a dense singleton is
    rotated by its eigenvectors and rescaled to a partial identity, and a
    multi-penalty block is rotated into the eigenbasis of its unscaled
    total penalty, whose range-space projections become its ``S`` and
    ``rS``. Also builds the balanced total penalty ``S`` and its root
    ``E`` used for rank tests.
    """
    eps = float(np.finfo(float).eps)
    # each block's penalties with their G$rank entries, which a singleton
    # and the penalties of a split block keep (fast-REML.r:130, 169, 212)
    groups: list[tuple[int, int, list[np.ndarray], list[int | None]]] = []
    for slot in slots:
        if groups and groups[-1][0] == slot.col_start and groups[-1][1] == slot.col_end:
            groups[-1][2].append(np.asarray(slot.S, dtype=float))
            groups[-1][3].append(slot.rank)
        else:
            groups.append(
                (
                    slot.col_start,
                    slot.col_end,
                    [np.asarray(slot.S, dtype=float)],
                    [slot.rank],
                )
            )

    raw_blocks: list[tuple[int, int, list[np.ndarray], int | None]] = []
    for a, b, S_list, ranks in groups:
        m = len(S_list)
        if m == 1:
            raw_blocks.append((a, b, S_list, ranks[0]))
            continue
        # Split test (fast-REML.r:179-204): no overlap in penalty
        # footprints; all-diagonal penalties may interleave.
        nb = S_list[0].shape[0]
        sbdiag = np.zeros(m, dtype=bool)
        sb_start = np.zeros(m, dtype=int)
        sb_stop = np.zeros(m, dtype=int)
        for j, Sj in enumerate(S_list):
            off_diag = Sj - np.diag(np.diag(Sj))
            sbdiag[j] = float(np.sum(np.abs(off_diag))) == 0.0
            nz = np.where(np.sum(np.abs(Sj), axis=1) > 0)[0]
            sb_start[j], sb_stop[j] = int(nz[0]), int(nz[-1])
        split_ok = True
        for j in range(m):
            itot = np.zeros(nb, dtype=bool)
            if np.all(sbdiag):
                for k in range(m):
                    if k != j:
                        itot[np.diag(S_list[k]) != 0] = True
                if np.any(itot[np.diag(S_list[j]) != 0]):
                    split_ok = False
                    break
            else:
                for k in range(m):
                    if k != j:
                        itot[sb_start[k] : sb_stop[k] + 1] = True
                if np.any(itot[sb_start[j] : sb_stop[j] + 1]):
                    split_ok = False
                    break
        if split_ok:
            for j in range(m):
                ind = slice(sb_start[j], sb_stop[j] + 1)
                raw_blocks.append(
                    (
                        a + sb_start[j],
                        a + sb_stop[j] + 1,
                        [S_list[j][ind, ind]],
                        ranks[j],
                    )
                )
        else:
            raw_blocks.append((a, b, S_list, None))

    blocks: list[_SlBlock] = []
    E = np.zeros((p, p))
    S_bal = np.zeros((p, p))
    lam0_parts: list[float] = []
    for a, b, S_list, rank_g in raw_blocks:
        if len(S_list) == 1:
            S1 = S_list[0]
            k = S1.shape[0]
            off_diag = S1 - np.diag(np.diag(S1))
            if float(np.sum(np.abs(off_diag))) == 0.0:
                # Diagonal S: D a vector (fast-REML.r:268-278).
                Dv = np.diag(S1).copy()
                ind = Dv > 0
                rank = int(np.sum(ind))
                Dv[ind] = 1.0 / np.sqrt(Dv[ind])
                Dv[~ind] = 1.0
                blk = _SlBlock(
                    start=a,
                    stop=b,
                    S=[S1],
                    rank=rank,
                    repara=True,
                    lam=np.ones(1),
                    D=Dv,
                    Di=None,
                    ind=ind,
                )
            else:
                # Eigen reparameterization (fast-REML.r:288-302), at the
                # rank G$rank gives, estimated where it gives none
                w, U = _r_eigen_sym(S1)
                rank = (
                    rank_g
                    if rank_g is not None
                    else int(np.sum(w > eps**0.8 * float(w.max())))
                )
                Dv = w.copy()
                ind = np.zeros(k, dtype=bool)
                ind[:rank] = True
                Dv[ind] = 1.0 / np.sqrt(Dv[ind])
                Dv[~ind] = 1.0
                D = U * Dv[None, :]  # U %*% diag(D)
                Di = U.T / Dv[:, None]  # diag(1/D) %*% t(U)
                blk = _SlBlock(
                    start=a,
                    stop=b,
                    S=[S1],
                    rank=rank,
                    repara=True,
                    lam=np.ones(1),
                    D=D,
                    Di=Di,
                    ind=ind,
                )
            # repara=TRUE contribution: identity at penalized positions
            # (fast-REML.r:317-325).
            pcols = blk.pen_cols()
            E[pcols, pcols] = 1.0
            S_bal[pcols, pcols] = 1.0
            lam0_parts.append(1.0)
            blocks.append(blk)
        else:
            # Multi-S block, non-Cholesky (fast-REML.r:371-404):
            # eigen of the UNSCALED total, project into its range space.
            m = len(S_list)
            St = S_list[0].copy()
            for Sj in S_list[1:]:
                St = St + Sj
            w, U = _r_eigen_sym(St)
            rank = int(np.sum(w > eps**0.8 * float(w.max())))
            Ur = U[:, :rank]
            UrT = np.ascontiguousarray(Ur.T)
            S_proj = []
            rS = []
            for Sj in S_list:
                bob = r_matprod(r_matprod(UrT, Sj), Ur)
                bob = 0.5 * (bob + bob.T)
                S_proj.append(bob)
                rS.append(_mroot(bob, rank))
            ind = np.zeros(S_list[0].shape[0], dtype=bool)
            ind[:rank] = True
            blk = _SlBlock(
                start=a,
                stop=b,
                S=S_proj,
                rank=rank,
                repara=True,
                lam=np.ones(m),
                D=U,
                Di=None,
                ind=ind,
                rS=rS,
            )
            # Balanced E/S in the NEW (projected) coordinates
            # (fast-REML.r:394-417): Σ S_j/‖S_j‖ over the projected S.
            St2 = np.zeros((rank, rank))
            for Sj in S_proj:
                nrm = r_norm(Sj, "O")
                St2 = St2 + Sj / nrm
                lam0_parts.append(1.0 / nrm)
            St2 = 0.5 * (St2 + St2.T)
            Sr = _mroot(St2, rank).T
            E[a : a + Sr.shape[0], a : a + Sr.shape[1]] = Sr
            S_bal[a : a + rank, a : a + rank] = St2
            blocks.append(blk)
    return _Sl(blocks, E, S_bal, np.asarray(lam0_parts, dtype=float), p)


def _sl_initial_repara(
    sl: _Sl,
    X: np.ndarray,
    inverse: bool = False,
    both_sides: bool = True,
    cov: bool = True,
):
    """mgcv ``Sl.initial.repara`` (fast-REML.r:517-588): apply (or undo)
    the Sl.setup block transforms. Forward: model matrix → repara'd
    coordinates (X·D per block; both_sides also hits rows — for X'X-like
    inputs). Inverse: coefficient vector / covariance matrix back to the
    original coordinates (``cov=False`` uses Di — the proper inverse —
    for plain matrices). Vector + ``both_sides=False`` + forward means
    "X is a coefficient vector" (transform by Di)."""
    X = np.array(X, dtype=float, copy=True)
    if len(sl) == 0:
        return X
    for blk in sl.blocks:
        if not blk.repara:
            continue
        ind = slice(blk.start, blk.stop)
        D = blk.D
        if inverse:
            if X.ndim == 2:
                if cov:
                    if D.ndim == 2:
                        if both_sides:
                            X[ind, :] = _r_mm(D, X[ind, :])
                        X[:, ind] = _r_mm(X[:, ind], D.T)
                    else:
                        X[:, ind] = X[:, ind] * D[None, :]
                        if both_sides:
                            X[ind, :] = D[:, None] * X[ind, :]
                else:
                    if D.ndim == 2:
                        Di = D.T if blk.Di is None else blk.Di
                        if both_sides:
                            X[ind, :] = _r_mm(Di.T, X[ind, :])
                        X[:, ind] = _r_mm(X[:, ind], Di)
                    else:
                        Di = 1.0 / D
                        X[:, ind] = X[:, ind] * Di[None, :]
                        if both_sides:
                            X[ind, :] = Di[:, None] * X[ind, :]
            else:
                if D.ndim == 2:
                    X[ind] = _r_mm(D, X[ind])
                else:
                    X[ind] = D * X[ind]
        else:
            if X.ndim == 2:
                if D.ndim == 2:
                    if both_sides:
                        X[ind, :] = _r_mm(D.T, X[ind, :])
                    X[:, ind] = _r_mm(X[:, ind], D)
                else:
                    if both_sides:
                        X[ind, :] = D[:, None] * X[ind, :]
                    X[:, ind] = X[:, ind] * D[None, :]
            else:
                if both_sides:
                    if D.ndim == 2:
                        X[ind] = _r_mm(D.T, X[ind])
                    else:
                        X[ind] = D * X[ind]
                else:
                    if D.ndim == 2:
                        Di = D.T if blk.Di is None else blk.Di
                        X[ind] = _r_mm(Di, X[ind])
                    else:
                        X[ind] = X[ind] / D
    return X


def _mgcv_pcrossprod(A: np.ndarray, nb: int = 30) -> np.ndarray:
    """mgcv's ``pcrossprod(A)`` (misc.r, C ``pcrossprod``, one thread):
    ``A'A`` from ``dsyrk('U', 'T')`` when ``A`` has at most ``nb`` columns,
    otherwise blocked - ``nb``-column blocks of the upper triangle, each
    accumulated over ``nb``-row blocks of ``A`` (``dsyrk`` on the diagonal,
    ``dgemm('T', 'N')`` off it) - then the lower triangle copied from the
    upper."""
    from .._rblas import dgemm, dsyrk

    A = np.asarray(A, dtype=float)
    R, C = A.shape
    M = -(-C // nb)
    N = -(-R // nb)
    B = np.zeros((C, C))
    if M == 1:
        B = np.array(dsyrk(1.0, np.asfortranarray(A), trans=1, lower=0))
    else:
        nf = C - (M - 1) * nb
        nrf = R - (N - 1) * nb
        for r in range(M):
            bn = nf if r == M - 1 else nb
            bs = r * nb
            for c in range(r, M):
                cn = nf if c == M - 1 else nb
                cs = c * nb
                for k in range(N):
                    a0 = k * nb
                    an = nrf if k == N - 1 else nb
                    beta = 1.0 if k else 0.0
                    if c == r:
                        B[bs : bs + bn, bs : bs + bn] = dsyrk(
                            1.0,
                            np.asfortranarray(A[a0 : a0 + an, bs : bs + bn]),
                            beta=beta,
                            c=np.asfortranarray(B[bs : bs + bn, bs : bs + bn]),
                            trans=1,
                            lower=0,
                        )
                    else:
                        B[bs : bs + bn, cs : cs + cn] = dgemm(
                            1.0,
                            np.asfortranarray(A[a0 : a0 + an, bs : bs + bn]),
                            np.asfortranarray(A[a0 : a0 + an, cs : cs + cn]),
                            beta=beta,
                            c=np.asfortranarray(B[bs : bs + bn, cs : cs + cn]),
                            trans_a=1,
                        )
    lo = np.tril_indices(C, -1)
    B[lo] = B.T[lo]
    return B


def _ldet_s_block(
    rS_list: list[np.ndarray], rho: np.ndarray, deriv: int = 2, root: bool = False
) -> dict:
    """mgcv ``ldetSblock`` (fast-REML.r:593-635): derivatives w.r.t. ρ of
    ``log|S|`` where ``S = Σ_i tcrossprod(rS_i)·exp(ρ_i)``, when S is full
    rank +ve def and no reparameterization is required — the per-block
    engine of ``ldetS(repara=FALSE)`` (Sl.fitChol's log|Sλ|₊ oracle). The
    cross products are mgcv's ``pcrossprod``, the factor R's ``chol(pivot =
    TRUE)``, the solves ``pforwardsolve`` (one ``dtrsm``), the sums R's."""
    rho = np.asarray(rho, dtype=float)
    lam = np.exp(rho)
    m = len(rS_list)
    S = _mgcv_pcrossprod(np.asarray(rS_list[0], dtype=float).T) * lam[0]
    p = S.shape[1]
    for i in range(1, m):
        S = S + _mgcv_pcrossprod(np.asarray(rS_list[i], dtype=float).T) * lam[i]
    E = None if root else S.copy()
    d = np.diag(S).copy()
    d[d <= 0.0] = 1.0
    d = np.sqrt(d)
    S_pre = (S / d[:, None]).T / d[:, None]  # t(S/d)/d
    R, piv_1based, r = r_chol(S_pre, pivot=True)
    piv = np.asarray(piv_1based, dtype=int) - 1
    if r < p:
        R[r:, r:] = 0.0  # fix chol bug (:611)
    if root:
        rp = np.empty(p, dtype=int)  # reverse pivot (:613)
        rp[piv] = np.arange(p)
        E = (R[:, rp].T * d[:, None]).T  # t(t(R[,rp])*d)
    if r < p:  # rank deficiency (:616)
        R = R[:r, :r]
        piv = piv[:r]
    dS1 = np.zeros(m)
    dS2 = np.zeros((m, m))
    RrS: list[np.ndarray] = []
    for i in range(m):
        Xi = r_backsolve(
            R,
            np.asarray(rS_list[i], dtype=float)[piv, :] / d[piv, None],
            upper=True,
            transpose=True,
        )
        dS1[i] = r_sum(Xi * Xi) * lam[i]
        if deriv == 2:
            RrS.append(_mgcv_pcrossprod(Xi.T))
            for j in range(i + 1):
                v = -r_sum(RrS[i] * RrS[j]) * lam[i] * lam[j]
                dS2[i, j] = dS2[j, i] = v
            dS2[i, i] += dS1[i]
    det = 2.0 * r_sum(np.log(np.diag(R)) + np.log(d[piv]))
    return {"det": det, "det1": dS1, "det2": dS2, "E": E}


def _ldet_s(
    sl: _Sl,
    rho: np.ndarray,
    fixed: np.ndarray | None = None,
    root: bool = False,
    stot: bool = False,
    deriv: int = 2,
    repara: bool = True,
) -> dict:
    """mgcv ``ldetS`` (fast-REML.r:762-1013), default dense non-Cholesky
    path: log|Sλ|₊ with first/second ρ-derivatives, the per-block multi-S
    reparameterization list ``rp``, the total-penalty root ``E`` (zero
    rows dropped) and total ``S``. Multi-penalty blocks go through
    :func:`_gam_reparam` (the similarity transform of Wood 2011,
    Appendix B) when ``repara=True`` and through :func:`_ldet_s_block`
    when ``repara=False`` (fast-REML.r:909-910), in which case the block's
    ``St`` is that function's summed penalty (``grp$St <- grp$E``,
    fast-REML.r:911).
    """
    if root and not repara:
        # fast-REML.r:911/961 would store the ldetSblock ROOT in St for this
        # combination — no live mgcv caller reaches it (Sl.fitChol passes
        # root=FALSE); out of scope: raise, never silent.
        raise NotImplementedError("ldetS root=TRUE with repara=FALSE")
    rho = np.asarray(rho, dtype=float)
    n_sp_total = sum(blk.n_sp for blk in sl.blocks)
    if fixed is None:
        fixed = np.zeros(n_sp_total, dtype=bool)
    n_deriv = int(np.sum(~fixed))
    ldS = 0.0
    d1 = np.zeros(n_deriv)
    d2 = np.zeros((n_deriv, n_deriv))
    rp: list[dict] = []
    E = np.zeros((sl.p, sl.p)) if root else None
    S = np.zeros((sl.p, sl.p)) if stot else None
    k_sp = 0
    k_deriv = 0
    for blk in sl.blocks:
        if blk.n_sp == 1:
            # Linear singleton (fast-REML.r:832-898).
            ldS += blk.ldet + rho[k_sp] * blk.rank
            if not fixed[k_sp]:
                d1[k_deriv] = float(blk.rank)
                k_deriv += 1
            pcols = blk.pen_cols()
            if root:
                E[pcols, pcols] = np.exp(rho[k_sp] * 0.5)
            if stot:
                S[pcols, pcols] = np.exp(rho[k_sp])
            blk.lam = np.array([np.exp(rho[k_sp])])
            k_sp += 1
        else:
            # Linear multi-S block (fast-REML.r:899-1007): gam.reparam
            # (repara=TRUE) or ldetSblock (repara=FALSE), fast-REML.r:909-910.
            m = blk.n_sp
            ind_sp = slice(k_sp, k_sp + m)
            ldS += blk.ldet
            if repara:
                grp = _gam_reparam(blk.rS, rho[ind_sp], deriv)
            else:
                grp = _ldet_s_block(blk.rS, rho[ind_sp], deriv=deriv, root=False)
            blk.lam = np.exp(rho[ind_sp])
            ldS += grp["det"]
            free = ~fixed[ind_sp]
            if deriv > 0:
                det1 = np.asarray(grp["det1"], dtype=float).reshape(-1)[free]
                nd = det1.size
                if nd > 0:
                    sl_d = slice(k_deriv, k_deriv + nd)
                    d1[sl_d] = det1
                    if deriv > 1:
                        det2 = np.asarray(grp["det2"], dtype=float)
                        d2[sl_d, sl_d] = det2[np.ix_(free, free)]
                    k_deriv += nd
            else:
                k_deriv += int(np.sum(free))
            if repara:
                # Reparameterization info + Srp only when the stabilising
                # transform is applied (fast-REML.r:929-939).
                rp.append(
                    {
                        "ind": blk.pen_cols(),
                        "Qs": grp["Qs"],
                        "repara": blk.repara,
                    }
                )
                blk.Srp = [
                    blk.lam[i]
                    * r_matprod(grp["rS"][i], np.ascontiguousarray(grp["rS"][i].T))
                    for i in range(m)
                ]
                blk.St = grp["S"]
            else:
                # ldetSblock returns the summed penalty in E when root==FALSE
                # (fast-REML.r:911 ``grp$St <- grp$E``); no rp entry, and Srp
                # reset so Sl.mult/Sl.termMult use the un-transformed
                # ``lam_i·(S_i·A)`` form.
                blk.Srp = None
                blk.St = grp["E"]
            k_sp += m
            if root:
                Eb = grp["E"]
                E[
                    blk.start : blk.start + Eb.shape[0],
                    blk.start : blk.start + Eb.shape[1],
                ] = Eb
            if stot:
                Stb = blk.St
                S[
                    blk.start : blk.start + Stb.shape[0],
                    blk.start : blk.start + Stb.shape[1],
                ] = Stb
    if root:
        keep = np.sum(np.abs(E), axis=1) != 0
        E = E[keep, :]
    return {"ldetS": ldS, "ldet1": d1, "ldet2": d2, "rp": rp, "E": E, "S": S}


def _sl_repara(
    rp: list[dict], X: np.ndarray, inverse: bool = False, both_sides: bool = True
):
    """mgcv ``Sl.repara`` (fast-REML.r:1087-1117): apply the ldetS
    multi-S reparameterization. Forward: model matrix columns
    ``X[:, ind] @ Qs`` (or β-vector ``Qs' β``); inverse: coef vector /
    covariance back via ``Qs``."""
    X = np.array(X, dtype=float, copy=True)
    for r in rp:
        if not r["repara"]:
            continue
        ind = r["ind"]
        Qs = r["Qs"]
        if inverse:
            if X.ndim == 2:
                if both_sides:
                    X[ind, :] = _r_mm(Qs, X[ind, :])
                X[:, ind] = _r_mm(X[:, ind], Qs.T)
            else:
                X[ind] = _r_mm(Qs, X[ind])
        else:
            if X.ndim == 2:
                X[:, ind] = _r_mm(X[:, ind], Qs)
            else:
                X[ind] = _r_mm(Qs.T, X[ind])
    return X


def _sl_repa(rp: list[dict], X: np.ndarray, lt: int = 0, r: int = 0):
    """mgcv ``Sl.repa`` (fast-REML.r:1062-1085): generalized applier.
    ``lt``/``r`` ∈ {−2,−1,0,1,2}: 0 = skip, 1 = D, 2 = D', −1 = Di,
    −2 = Di', applied to rows (lt) / columns (r). With Qs-only blocks
    (the non-Cholesky path) D = Qs' and Di = Qs."""
    X = np.array(X, dtype=float, copy=True)
    for rec in rp:
        if not rec["repara"]:
            continue
        ind = rec["ind"]
        Qs = rec["Qs"]

        def _T(code, *, Qs=Qs):
            # D = t(Qs), Di = Qs (fast-REML.r:1067).
            if code == 1:
                return Qs.T
            if code == 2:
                return Qs
            if code == -1:
                return Qs
            return Qs.T  # code == -2

        if lt:
            T = _T(lt)
            if X.ndim == 2:
                X[ind, :] = _r_mm(T, X[ind, :])
            else:
                X[ind] = _r_mm(T, X[ind])
        if r:
            T = _T(r)
            if X.ndim == 2:
                X[:, ind] = _r_mm(X[:, ind], T)
            else:
                X[ind] = _r_vm(X[ind], T)
    return X


def _sl_inirep(sl: _Sl, X: np.ndarray, lt: int = 0, r: int = 0):
    """mgcv ``Sl.inirep`` (fast-REML.r:485-520): code-based applier of
    the Sl.setup INITIAL block transforms (the ``Sl.repa`` analog of
    ``Sl.initial.repara``). ``lt``/``r`` ∈ {−2,−1,0,1,2}: 0 = skip,
    1 = D, 2 = D', −1 = Di (D' when Di is None — orthogonal D),
    −2 = Di'. A vector D (a diagonal block: a ``t2`` smooth, a random
    effect) is ``diag(D)``, its inverse ``diag(1/D)``, as
    Sl.initial.repara reads it (fast-REML.r:531-538); mgcv's ``%*%`` on
    such a D gives one row of column sums, recycled over the block, which
    gam.fit5.post.proc's ``db.drho`` (and with it ``Vc`` and ``edf2``)
    would carry. Note mgcv's r-branch tests ``lt`` for the transform
    choice (a quirk); hea keys it on ``r`` — gam.fit5.post.proc only ever
    calls (1, 0).
    """
    X = np.array(X, dtype=float, copy=True)
    if len(sl) == 0 or (not lt and not r):
        return X
    for blk in sl.blocks:
        if not blk.repara:
            continue
        ind = slice(blk.start, blk.stop)
        D = blk.D

        def _mat(code, *, D=D, blk=blk):
            if D.ndim == 1:
                Dm = np.diag(D)
                Dim = np.diag(1.0 / D)
            else:
                Dm = D
                Dim = D.T if blk.Di is None else blk.Di
            if code == 1:
                return Dm
            if code == 2:
                return Dm.T
            if code == -1:
                return Dim
            return Dim.T  # code == -2

        if lt:
            T = _mat(lt)
            if X.ndim == 2:
                X[ind, :] = _r_mm(T, X[ind, :])
            else:
                X[ind] = _r_mm(T, X[ind])
        if r:
            T = _mat(r)
            if X.ndim == 2:
                X[:, ind] = _r_mm(X[:, ind], T)
            else:
                X[ind] = _r_vm(X[ind], T)
    return X


def _sl_mult(sl: _Sl, A: np.ndarray, k: int | None = None, full: bool = True):
    """mgcv ``Sl.mult`` (fast-REML.r:1119-1225): ``Sλ @ A`` (``k=None``)
    or ``λ_k S_k @ A`` for the k-th penalty (0-based here; mgcv's k is
    1-based). ``full=False`` strips the zero rows. Assumes ``_ldet_s``
    has run (block ``lam``/``St``/``Srp`` current)."""
    A = np.asarray(A, dtype=float)
    if len(sl) == 0:
        return np.zeros_like(A)
    if k is None:
        B = np.zeros_like(A)
        for blk in sl.blocks:
            if blk.n_sp == 1:
                pcols = blk.pen_cols()
                B[pcols] = blk.lam[0] * A[pcols]
            else:
                pcols = blk.pen_cols()
                B[pcols] = _r_mm(blk.St, A[pcols])
        return B
    j = 0
    for blk in sl.blocks:
        for i in range(blk.n_sp):
            if j == k:
                pcols = blk.pen_cols()
                if blk.n_sp == 1:
                    part = blk.lam[0] * A[pcols]
                else:
                    part = (
                        _r_mm(blk.Srp[i], A[pcols])
                        if blk.Srp is not None
                        else blk.lam[i] * _r_mm(blk.S[i], A[pcols])
                    )
                if full:
                    B = np.zeros_like(A)
                    B[pcols] = part
                    return B
                return part
            j += 1
    raise IndexError(f"penalty index {k} out of range")


def _sl_term_mult(sl: _Sl, A: np.ndarray, full: bool = False):
    """mgcv ``Sl.termMult`` (fast-REML.r:1227-1327): the list
    ``[λ_i S_i @ A]`` over every penalty. Returns ``(SA, inds)`` —
    mgcv attaches ``ind`` as an attribute; here it's the parallel list
    (None entries when ``full=True``)."""
    A = np.asarray(A, dtype=float)
    SA: list[np.ndarray] = []
    inds: list[np.ndarray | None] = []
    for blk in sl.blocks:
        pcols = blk.pen_cols()
        for i in range(blk.n_sp):
            if blk.n_sp == 1:
                part = blk.lam[0] * A[pcols]
            else:
                part = (
                    _r_mm(blk.Srp[i], A[pcols])
                    if blk.Srp is not None
                    else blk.lam[i] * _r_mm(blk.S[i], A[pcols])
                )
            if full:
                B = np.zeros_like(A)
                B[pcols] = part
                SA.append(B)
                inds.append(None)
            else:
                SA.append(part)
                inds.append(pcols)
    return SA, inds


def _append_extra_params(md: _MultiDesign, n_extra: int) -> _MultiDesign:
    """Append ``n_extra`` unpenalized "dummy" columns to a multi-formula
    design — mgcv's ``preinitialize`` for ``mvn`` (mvam.r:103-107): the
    Choleski-factor parameters of the precision matrix get zero design
    columns so they ride the coefficient vector, but they belong to no
    linear predictor and carry no penalty. Only ``X``/``p``/
    ``column_names`` change; ``lpi``/slots/blocks/nsdf/L are untouched
    (the params are pure unpenalized coefficients, like extra parametric
    terms living outside every LP)."""
    n = md.X.shape[0]
    X = np.concatenate([md.X, np.zeros((n, n_extra))], axis=1)
    names = list(md.column_names) + [f"R.{i + 1}" for i in range(n_extra)]
    kw = {k: getattr(md, k) for k in _MultiDesign.__slots__}
    kw.update(X=X, p=X.shape[1], column_names=names)
    return _MultiDesign(**kw)


# ---------------------------------------------------------------------------
# Multi-formula front end — mgcv interpret.gam list branch (mgcv.r:431-498)
# + gam.setup.list (mgcv.r:922-1092).
#
# A list of formulas — the first with a response, the rest response-less
# (`"~ s(z)"`) — becomes ONE stacked design matrix with `lpi`: per-linear-
# predictor column index lists. Each formula runs the same per-formula
# design pipeline gam.__init__ uses (constraint absorption, select
# penalties, gam.side, id linkage — all WITHIN its own formula, exactly
# like mgcv's per-formula gam.setup calls), then columns are appended in
# formula order. Smooth labels in formula j ≥ 1 get mgcv's textra suffix
# inserted before the first "(" (`s(z)` → `s.1(z)`, interpret.gam0
# mgcv.r:370-374); parametric names get a trailing `.{j}`
# (gam.setup.list mgcv.r:1042).
#
# Out of scope first pass (explicit raise, never silent): mgcv's
# numeric-label shared-term syntax (`1 + 2 ~ s(x)`) and the `olid`
# unidentifiability dropping it requires; multivariate responses (mvn);
# `drop.intercept`. Consumed by gam.fit5 (general families).
# ---------------------------------------------------------------------------


class _LpDesign:
    """One linear predictor's design bundle (one formula's gam.setup)."""

    __slots__ = (
        "L",
        "X",
        "basis_state",
        "block_col_ranges",
        "blocks",
        "column_names",
        "data",
        "expanded",
        "formula",
        "n_work",
        "nsdf",
        "offset",
        "param_assign",
        "slots",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _MultiDesign:
    """gam.setup.list analog: the stacked multi-LP design."""

    __slots__ = (
        "L",
        "X",
        "block_col_ranges",
        "blocks",
        "column_names",
        "lpi",
        "lps",
        "n",
        "n_lp",
        "n_work",
        "nsdf",
        "offsets",
        "p",
        "pstart",
        "slots",
        "y",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _suffix_smooth_label(label: str, suffix: str) -> str:
    """mgcv's textra insertion (interpret.gam0, mgcv.r:370-374):
    ``s(z)`` + ``.1`` → ``s.1(z)`` — before the FIRST ``(``."""
    pos = label.find("(")
    if pos < 0:
        return label + suffix
    return label[:pos] + suffix + label[pos:]


def _build_lp_design(
    formula: str,
    data,
    knots: dict | None,
    select: bool,
    label_suffix: str | None,
    xt: dict | None = None,
    id_links_bases: bool = True,
) -> _LpDesign:
    """One formula through the same design pipeline as gam.__init__
    (prepare_design → smooth-arg materialization → formula offsets →
    materialize_smooths → select penalties → gam.side → column stacking
    → per-formula id L-matrix). Kept in lockstep with the constructor's
    design block — the two paths are separate, so a change to one has to
    be mirrored in the other."""
    from ..formula import (
        _apply_smooth_arg_exprs,
        _smooth_arg_expr_map,
        _smooth_id_value,
    )

    basis_state: dict = {}
    d = prepare_design(formula, data, basis_state=basis_state)
    expr_map = _smooth_arg_expr_map(d.expanded)
    data_m = _apply_smooth_arg_exprs(d.data, expr_map) if expr_map else d.data
    X_param_df = d.X
    X_param = X_param_df.to_numpy().astype(float)
    n = data_m.height
    if X_param.shape[1] == 0:
        X_param = np.zeros((n, 0))
    off = np.zeros(n)
    has_off = False
    for off_node in d.expanded.offsets:
        blk = _eval_atom(off_node, d.data)
        off = off + blk.values.flatten().astype(float)
        has_off = True

    sb_lists = (
        materialize_smooths(
            d.expanded, data_m, knots=knots, xt=xt, id_links_bases=id_links_bases
        )
        if d.expanded.smooths
        else []
    )
    blocks = [b for group in sb_lists for b in group]
    block_ids: list[str | None] = []
    for call_node, group_blocks in zip(d.expanded.smooths, sb_lists):
        block_ids.extend([_smooth_id_value(call_node)] * len(group_blocks))
    if select:
        blocks = _add_null_space_penalties(blocks)
    blocks = _apply_gam_side(blocks, X_param)

    if label_suffix:
        for b in blocks:
            b.label = _suffix_smooth_label(b.label, label_suffix)

    Xs = [X_param]
    slots: list[_PenaltySlot] = []
    ranges: list[tuple[int, int]] = []
    cursor = X_param.shape[1]
    for b in blocks:
        Xb = np.asarray(b.X, dtype=float)
        Xs.append(Xb)
        a, bcol = cursor, cursor + Xb.shape[1]
        ranges.append((a, bcol))
        for j, S_j in enumerate(b.S):
            slots.append(
                _PenaltySlot(
                    block=b,
                    col_start=a,
                    col_end=bcol,
                    S=np.asarray(S_j, dtype=float),
                    S_scale=_block_s_scale(b, j),
                    rank=_block_rank(b, j),
                )
            )
        cursor = bcol
    X = np.concatenate(Xs, axis=1) if len(Xs) > 1 else X_param

    names = list(X_param_df.columns)
    if label_suffix:
        names = [f"{nm}{label_suffix}" for nm in names]
    for b, (a, bcol) in zip(blocks, ranges):
        for i in range(1, bcol - a + 1):
            names.append(f"{b.label}.{i}")

    slot_work_col: list[int] = []
    n_work = 0
    id_first: dict[str, tuple[int, int]] = {}
    for b, bid in zip(blocks, block_ids):
        nS = len(b.S)
        if nS == 0:
            continue
        if bid is None or bid not in id_first:
            start = n_work
            n_work += nS
            if bid is not None:
                id_first[bid] = (start, nS)
        else:
            start, nc = id_first[bid]
            if nS > nc:
                raise ValueError(
                    "Later terms sharing an `id' can not have more "
                    "smoothing parameters than the first such term"
                )
        slot_work_col.extend(range(start, start + nS))
    if n_work == len(slots):
        L = None
    else:
        L = np.zeros((len(slots), n_work))
        L[np.arange(len(slots)), slot_work_col] = 1.0

    return _LpDesign(
        formula=formula,
        expanded=d.expanded,
        data=data_m,
        X=X,
        blocks=blocks,
        block_col_ranges=ranges,
        slots=slots,
        column_names=names,
        offset=(off if has_off else None),
        nsdf=X_param.shape[1],
        L=L,
        n_work=n_work,
        param_assign=list(d.param_assign or []),
        basis_state=basis_state,
    )


def _prepare_multi_design(
    formulas: list[str],
    data,
    knots: dict | None = None,
    select: bool = False,
    allow_single: bool = False,
    matrix_response: bool = False,
    cbind_response: bool = False,
    xt: dict | None = None,
    id_links_bases: bool = True,
) -> _MultiDesign:
    """mgcv ``gam.setup.list`` (mgcv.r:922-1092) for hea: a list of
    formula strings → one stacked design with ``lpi``. With
    ``cbind_response`` a ``cbind(a, b, ...)`` response is R's matrix
    response, one column per argument, a row with any of them NA dropped
    as ``model.frame`` drops it.
    keep gam.setup happy, mgcv.r:962-963, and so does this). Columns
    """
    if len(formulas) < 1 or (len(formulas) < 2 and not allow_single):
        raise ValueError(
            "multi-formula gam needs at least 2 formulas; pass a plain "
            "string for single-predictor models"
        )
    first = formulas[0]
    if "~" not in first:
        raise ValueError(f"first formula must contain '~': {first!r}")
    resp = first.split("~", 1)[0].strip()
    if not resp:
        raise ValueError("first formula must have a response on the lhs")
    cbind_cols = None
    if cbind_response:
        lhs = parse(first).lhs
        if isinstance(lhs, Call) and lhs.fn == "cbind" and not lhs.kwargs:
            # the columns as frame columns, the first null wherever any is,
            # so the design's NA-omit keeps them row-aligned
            data = normalize_data(data)
            cols = [_eval_lhs_series(a, data, "_v") for a in lhs.args]
            null = np.zeros(data.height, dtype=bool)
            for c in cols:
                null |= c.is_null().to_numpy()
            cbind_cols = [f"_hea_cbind_y{k}" for k in range(len(cols))]
            data = data.with_columns(
                [
                    (c.scatter(np.flatnonzero(null), None) if k == 0 else c).alias(nm)
                    for k, (c, nm) in enumerate(zip(cols, cbind_cols))
                ]
            )
            resp = f"`{cbind_cols[0]}`"
            first = f"{resp} ~ {first.split('~', 1)[1].strip()}"
    full_formulas = [first]
    resp_exprs = [resp]
    for j, f in enumerate(formulas[1:], start=1):
        if "~" not in f:
            raise ValueError(f"formula {j} must contain '~': {f!r}")
        lhs = f.split("~", 1)[0].strip()
        if matrix_response:
            if not lhs:
                raise ValueError(
                    "matrix-response family: every formula must carry a "
                    f"response on the lhs; formula {j} is response-less"
                )
            resp_exprs.append(lhs)
            full_formulas.append(f)
            continue
        if lhs:
            raise NotImplementedError(
                "formulas after the first must be response-less "
                f"('~ ...'); got lhs {lhs!r}. mgcv's numeric-label "
                "shared-term syntax ('1 + 2 ~ s(x)') is not supported "
                "yet (multi-formula shared-term front end, out-of-scope "
                "list)."
            )
        full_formulas.append(f"{resp} {f.strip()}")

    lps: list[_LpDesign] = []
    for j, f in enumerate(full_formulas):
        build_f = f"{resp} ~ {f.split('~', 1)[1].strip()}" if matrix_response else f
        lps.append(
            _build_lp_design(
                build_f,
                data,
                knots,
                select,
                label_suffix=(f".{j}" if j > 0 else None),
                xt=xt,
                id_links_bases=id_links_bases,
            )
        )

    n = lps[0].X.shape[0]
    if cbind_cols is not None:
        frame = prepare_design(full_formulas[0], data).data
        y = np.column_stack([frame[c].to_numpy().astype(float) for c in cbind_cols])
    elif matrix_response:
        y = np.column_stack(
            [
                prepare_design(f"{r} ~ 1", data).y.to_numpy().astype(float)
                for r in resp_exprs
            ]
        )
    else:
        y = prepare_design(full_formulas[0], data).y.to_numpy().astype(float)
    X = np.concatenate([lp.X for lp in lps], axis=1)
    lpi: list[np.ndarray] = []
    blocks: list[SmoothBlock] = []
    ranges: list[tuple[int, int]] = []
    slots: list[_PenaltySlot] = []
    names: list[str] = []
    nsdf: list[int] = []
    pstart: list[int] = []
    offsets: list[np.ndarray | None] = []
    L_parts: list[np.ndarray | None] = []
    pof = 0
    for lp in lps:
        p_lp = lp.X.shape[1]
        lpi.append(np.arange(pof, pof + p_lp))
        pstart.append(pof)
        nsdf.append(lp.nsdf)
        offsets.append(lp.offset)
        names.extend(lp.column_names)
        blocks.extend(lp.blocks)
        for a, b in lp.block_col_ranges:
            ranges.append((a + pof, b + pof))
        for s in lp.slots:
            slots.append(
                _PenaltySlot(
                    block=s.block,
                    col_start=s.col_start + pof,
                    col_end=s.col_end + pof,
                    S=s.S,
                    S_scale=s.S_scale,
                    rank=s.rank,
                )
            )
        L_parts.append(
            lp.L if lp.L is not None else (np.eye(len(lp.slots)) if lp.slots else None)
        )
        pof += p_lp

    if all(lp.L is None for lp in lps):
        L = None
        n_work = len(slots)
    else:
        sizes = [
            (len(lp.slots), lp.n_work if lp.L is not None else len(lp.slots))
            for lp in lps
        ]
        n_work = sum(w for _, w in sizes)
        L = np.zeros((len(slots), n_work))
        r0 = c0 = 0
        for lp, (nr, nc) in zip(lps, sizes):
            if nr:
                Lj = lp.L if lp.L is not None else np.eye(nr)
                L[r0 : r0 + nr, c0 : c0 + nc] = Lj
            r0 += nr
            c0 += nc

    return _MultiDesign(
        lps=lps,
        X=X,
        lpi=lpi,
        y=y,
        blocks=blocks,
        block_col_ranges=ranges,
        slots=slots,
        column_names=names,
        nsdf=nsdf,
        pstart=pstart,
        offsets=offsets,
        n_lp=len(lps),
        L=L,
        n_work=n_work,
        p=X.shape[1],
        n=n,
    )


def _multi_design_P(md: _MultiDesign) -> np.ndarray | None:
    """gam.setup.list's ``G$P`` (mgcv.r:1035-1040): each formula's gam.setup
    ``G$P`` (:func:`_gam_setup_P` on the formula's model matrix and the one
    with its smooths' prediction bases in their place), the identity for a
    formula without one, block-diagonal over the formulas. ``None`` when no
    smooth has a prediction basis."""
    if not any(b.spec is not None and b.spec.Xp is not None for b in md.blocks):
        return None
    bounds = [*md.pstart, md.p]
    P = np.zeros((md.p, md.p))
    for a, e in itertools.pairwise(bounds):
        X = np.ascontiguousarray(md.X[:, a:e], dtype=float)
        Xp = None
        for b, (c0, c1) in zip(md.blocks, md.block_col_ranges):
            if a <= c0 and c1 <= e and b.spec is not None and b.spec.Xp is not None:
                if Xp is None:
                    Xp = X.copy()
                Xp[:, c0 - a : c1 - a] = b.spec.Xp
        P[a:e, a:e] = np.eye(e - a) if Xp is None else _gam_setup_P(X, Xp)
    return P


def _drop_general_intercept(md: _MultiDesign) -> _MultiDesign:
    """Drop the ``(Intercept)`` column from a general-family design
    (mgcv ``drop.intercept=TRUE``, used by cox.ph). Implemented for the
    single-LP families that set the flag: the intercept is column 0 of
    LP 0; every later column index shifts down by one."""
    if md.n_lp != 1:
        raise NotImplementedError(
            "drop.intercept is only wired for single-LP general families"
        )
    if "(Intercept)" not in md.column_names:
        return md
    idx = md.column_names.index("(Intercept)")
    keep = [c for c in range(md.p) if c != idx]
    X = md.X[:, keep]

    def _shift(c):
        return c - 1 if c > idx else c

    slots = [
        _PenaltySlot(
            block=s.block,
            col_start=_shift(s.col_start),
            col_end=_shift(s.col_end),
            S=s.S,
            S_scale=s.S_scale,
            rank=s.rank,
        )
        for s in md.slots
    ]
    ranges = [(_shift(a), _shift(b)) for (a, b) in md.block_col_ranges]
    names = [nm for k, nm in enumerate(md.column_names) if k != idx]
    nsdf = [md.nsdf[0] - 1]
    lp0 = md.lps[0]
    lp0.X = X
    lp0.nsdf = nsdf[0]
    lp0.column_names = names
    lp0.block_col_ranges = ranges
    lp0.slots = slots
    return _MultiDesign(
        lps=md.lps,
        X=X,
        lpi=[np.arange(X.shape[1])],
        y=md.y,
        blocks=md.blocks,
        block_col_ranges=ranges,
        slots=slots,
        column_names=names,
        nsdf=nsdf,
        pstart=[0],
        offsets=md.offsets,
        n_lp=1,
        L=md.L,
        n_work=md.n_work,
        p=X.shape[1],
        n=md.n,
    )


def _multi_lpmatrix(md: _MultiDesign, newdata) -> tuple[np.ndarray, list[np.ndarray]]:
    """Linear-predictor matrix for new data — predict.gam's
    ``type="lpmatrix"`` with the ``lpi`` attribute (mgcv.r:2704, 3173).
    Returns ``(X_new, lpi)``; each LP's columns are rebuilt with the
    same per-formula recipe as gam.predict's newdata branch."""
    from ..formula import (
        _apply_smooth_arg_exprs,
        _smooth_arg_expr_map,
        materialize,
        normalize_data,
    )

    newdata = normalize_data(newdata)
    cols: list[np.ndarray] = []
    for lp in md.lps:
        nd = newdata
        expr_map = _smooth_arg_expr_map(lp.expanded)
        if expr_map:
            nd = _apply_smooth_arg_exprs(nd, expr_map)
        X_param = (
            materialize(lp.expanded, nd, basis_state=getattr(lp, "basis_state", None))
            .to_numpy()
            .astype(float)
        )
        if X_param.shape[1] == 0:
            X_param = np.zeros((nd.height, 0))
        parts = [X_param]
        for b in lp.blocks:
            if b.spec is None:
                raise RuntimeError(
                    f"smooth block {b.label!r} has no BasisSpec; "
                    "lpmatrix on newdata requires one."
                )
            parts.append(np.asarray(b.spec.predict_mat(nd), dtype=float))
        cols.append(np.concatenate(parts, axis=1) if len(parts) > 1 else X_param)
    return np.concatenate(cols, axis=1), md.lpi


def _check_in_out(in_out, n_sp: int) -> tuple[np.ndarray, float]:
    """estimate.gam's in.out validation (mgcv.r:2005-2009): both ``sp``
    and ``scale`` present and ``sp`` of the expected length, else
    mgcv's exact stop. ``scale`` is required even when the fit doesn't
    estimate one (mgcv's check is unconditional). Returns the
    validated ``(sp, scale)``."""
    ok = isinstance(in_out, dict)
    sp = None
    if ok:
        ok = in_out.get("sp") is not None and in_out.get("scale") is not None
    if ok:
        sp = np.asarray(in_out["sp"], dtype=float).reshape(-1)
        ok = sp.size == n_sp
    if not ok:
        raise ValueError("in.out incorrect: see documentation")
    return sp, float(in_out["scale"])


def _get_na_action(na_action) -> str:
    """mgcv ``get.na.action`` (mgcv.r:2675-2689) — normalize the
    na.action to one of the four recognized names. hea takes the string
    forms directly (R's function objects have no Python counterpart —
    get.na.action existed precisely to map them back to these
    strings)."""
    if isinstance(na_action, str):
        if na_action in ("na.omit", "na.exclude", "na.pass", "na.fail"):
            return na_action
        raise ValueError("unrecognised na.action")
    raise ValueError("na.action not character")


def _deviance_residuals_of(fam, y, mu, wt) -> np.ndarray:
    """``residuals.gam``'s deviance residuals: ``sqrt(pmax(dev.resids, 0))
    * s``, ``s`` the ``"sign"`` attribute the family's ``dev.resids`` sets
    (bcg, ocat: their ``residuals_extended``) or ``sign(y - mu)``."""
    ext = getattr(fam, "residuals_extended", None)
    if ext is not None:
        return np.asarray(ext(y, mu, wt, "deviance"), dtype=float)
    d_i = fam.dev_resids(y, mu, wt)
    return np.sqrt(r_pmax(d_i, 0.0)) * np.sign(y - mu)


def _residuals_gam(fam, y, mu, wt, type, working, sig2, fv=None) -> np.ndarray:
    """mgcv's ``residuals.gam`` (mgcv.r:3426-3462) for one family that is
    not a general one. A family with its own ``residuals`` (ocat, betar,
    ziP) branches on ``type ==`` and leaves ``res`` unset for a type it has
    no branch for; ziP's take ``fv``, ``predict.gam(object, type =
    "response")``. Otherwise ``match.arg`` over the five types: working
    ``object$residuals``, response ``y - mu``, deviance, and Pearson ``(y -
    mu) * sqrt(wts) / sqrt(var(mu))`` (over ``sqrt(sig2)`` when scaled);
    without a variance R warns and returns the deviance residuals."""
    own = getattr(fam, "residual_types", None)
    if own is not None:
        if type not in own:
            raise ValueError("object 'res' not found")
        if type == "working":
            return np.asarray(working, dtype=float).copy()
        if isinstance(fam, _ziP_family):
            return np.asarray(
                fam.residuals_extended(y, mu, wt, type, fv=fv), dtype=float
            )
        return np.asarray(fam.residuals_extended(y, mu, wt, type), dtype=float)
    type = match_arg(
        type, ("deviance", "pearson", "scaled.pearson", "working", "response")
    )
    if type == "working":
        return np.asarray(working, dtype=float).copy()
    if type == "response":
        return y - mu
    if type == "deviance":
        return _deviance_residuals_of(fam, y, mu, wt)
    try:
        V = fam.variance(mu)
    except NotImplementedError:
        warnings.warn(
            "Pearson residuals not available for this family - returning "
            "deviance residuals",
            stacklevel=4,
        )
        return _deviance_residuals_of(fam, y, mu, wt)
    res = (y - mu) * np.sqrt(wt) / np.sqrt(V)
    if type == "scaled.pearson":
        res = res / np.sqrt(sig2)
    return res


def _predict_spans(
    nrows: int, no_newdata: bool, block_size: int | None, type_: str
) -> list[tuple[int, int]]:
    """predict.gam's row blocks (mgcv.r:2862-2890) as ``(start, stop)``
    pairs: one block without newdata and block.size, or for an lpmatrix;
    else blocks of block.size rows (1000 by default, ``< 1`` meaning all
    rows), the last one shorter."""
    if type_ == "lpmatrix" or (no_newdata and block_size is None):
        bs = nrows
    else:
        bs = 1000 if block_size is None else int(block_size)
        if bs < 1:
            bs = nrows
    if nrows == 0 or bs < 1:
        return [(0, nrows)]
    return [(a, min(a + bs, nrows)) for a in range(0, nrows, bs)]


def _blockwise(spans, f, X, *args) -> np.ndarray:
    """``f(X, *args)`` for each block of rows of ``X`` in turn, the results
    stacked, as predict.gam's block loop evaluates it (mgcv.r:2911-3240)."""
    if len(spans) <= 1:
        return f(X, *args)
    return np.concatenate([f(X[a:b], *args) for a, b in spans])


def _r_pred_se(X, V, x_finite: bool = False) -> np.ndarray:
    """``sqrt(pmax(0, rowSums((X %*% V) * X)))``, predict.gam's standard
    error of each row's linear predictor."""
    return np.sqrt(r_pmax(0.0, r_rowsums_xvx(X, V, x_finite=x_finite)))


_DESIGN_CHUNK_ROWS = 50000


def _design_chunks(block, spans):
    """Yield ``(X, off, start, stop, x_finite)`` for each of predict.gam's
    row blocks ``spans``. ``block(a, b)`` builds rows ``a:b`` of the
    design, which is row-independent, so it is built for runs of whole
    blocks up to :data:`_DESIGN_CHUNK_ROWS` rows (a basis evaluates faster
    on more rows at once) and each block's rows cut from its run.
    ``x_finite`` is R's ``mayHaveNaNOrInf`` test passed by the whole run,
    so by every block in it."""
    size = max(b - a for a, b in spans) if spans else 1
    per = max(1, _DESIGN_CHUNK_ROWS // max(size, 1))
    for g in range(0, len(spans), per):
        run = spans[g : g + per]
        A, B = run[0][0], run[-1][1]
        X, off = block(A, B)
        finite = r_matprod_safe(X)
        for a, b in run:
            yield X[a - A : b - A], off[a - A : b - A], a, b, finite


def _na_pass_expand(out, na_mask):
    """predict.gam's ``napredict`` re-expansion (mgcv.r:3295-3313):
    scatter the computed rows back over the original row count, NA at
    the dropped (incomplete) positions. Applies to every output shape —
    fit/se frames, terms frames, and the lpmatrix (mgcv NA-pads H
    too)."""
    if na_mask is None:
        return out
    n = int(na_mask.size)
    keep = np.flatnonzero(~na_mask)
    if isinstance(out, np.ndarray):
        full = np.full((n,) + out.shape[1:], NA_REAL)
        full[keep] = out
        return full
    if isinstance(out, pl.DataFrame):
        data = {}
        for c in out.columns:
            col = np.full(n, NA_REAL)
            col[keep] = out[c].to_numpy().astype(float)
            data[c] = col
        return pl.DataFrame(data)
    return out


def _zero_terms_exclude(X, terms, exclude, plabels, pidx, icols, slabels, sranges):
    """predict.gam's terms=/exclude= design zeroing (mgcv.r:2993-3026)."""
    X = np.array(X, dtype=float, copy=True)
    tset = set(terms) if terms is not None else None
    eset = set(exclude) if exclude is not None else set()
    if icols.size and (
        "(Intercept)" in eset or (tset is not None and "(Intercept)" not in tset)
    ):
        X[:, icols] = 0.0
    for lab, idx in zip(plabels, pidx):
        if idx.size and (lab in eset or (tset is not None and lab not in tset)):
            X[:, idx] = 0.0
    for lab, (a, b) in zip(slabels, sranges):
        if lab in eset or (tset is not None and lab not in tset):
            X[:, a:b] = 0.0
    return X


# ---------------------------------------------------------------------------
# gam.fit5 — general-family fitting (gam.fit4.r:941-1477)
#
# Inner Newton on β of the penalized log-likelihood l(β) − β'Sλβ/2 for
# "general families" (several linear predictors, likelihood supplied
# directly via family.ll). mgcv's stabilization protocol, line by line:
#   1. the ldetS (rp) reparameterization is applied to X up front;
#   2. the penalized Hessian is diagonally preconditioned when its
#      diagonal is positive (otherwise it's indefinite anyway and gets
#      the |min D| + √eps·|max D| ridge instead);
#   3. Newton steps through a pivoted Cholesky with an escalating ×100
#      ridge on rank failure; 0.1·‖β‖ step cap; step-halving then
#      steepest-ascent fallback;
#   4. an indefinite Hessian at apparent convergence triggers the
#      saddle-perturbation protocol (≤5 deterministic coef shakes), and
#      from iteration 4 the fundamental-rank check on the BALANCED
#      penalized Hessian — unidentifiable parameters are dropped (lpi
#      reindexed, X/St reduced) and iteration continues;
#   5. all remaining computations run in the reduced space.
# Then implicit differentiation through the preconditioned factor gives
# d1b/d2b, d1ldetH/d2ldetH, d1bSb/d2bSb and the dVkk curvature-check
# matrix, assembled into
#   REML  = −[(l − β'Sβ/2)/γ + log|S|₊/2 − log|H+S|/2 + Mp·log(2π)/2
#             − log(γ)/2]
# with exact first/second log-sp derivatives (gam.fit4.r:1409-1414).
# scale.est ≡ 1: the scale never enters the outer problem. The NCV
# branches (nei) are out of scope.
# ---------------------------------------------------------------------------


def _pivoted_chol(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """R ``chol(A, pivot=TRUE)`` (``r_chol``): upper ``U``, 0-based pivot
    vector and detected rank, with ``A[piv][:, piv] = U'U`` (the upper
    triangle past the rank zeroed)."""
    U, piv, rank = r_chol(A, pivot=True)
    return U, piv - 1, rank


def _r_quad(a: np.ndarray, S: np.ndarray, b: np.ndarray | None = None) -> float:
    """``drop(t(a) %*% S %*% b)`` (``b`` defaults to ``a``): R's two
    ``matprod`` calls."""
    a2 = np.asarray(a, dtype=float).reshape(1, -1)
    b2 = a2 if b is None else np.asarray(b, dtype=float).reshape(1, -1)
    return float(r_matprod(r_matprod(a2, S), np.ascontiguousarray(b2.T))[0, 0])


def _r_vm(x: np.ndarray, A: np.ndarray) -> np.ndarray:
    """``x %*% A`` for a vector ``x``: R treats it as one row, ``matprod``'s
    ``dgemv('T')``."""
    return r_matprod(np.asarray(x, dtype=float).reshape(1, -1), A)[0]


def _r_mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """``A %*% B`` for a matrix or a vector ``B`` (R's ``matprod``)."""
    B = np.asarray(B, dtype=float)
    return _r_mv(A, B) if B.ndim == 1 else r_matprod(A, B)


def _r_mv(S: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``S %*% c`` for a vector ``c`` (``matprod``'s dgemv)."""
    return r_matprod(S, np.asarray(c, dtype=float).reshape(-1, 1))[:, 0]


def _fit5_solve(
    L: np.ndarray, piv: np.ndarray, ipiv: np.ndarray, D: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """gam.fit5's preconditioned penalized-Hessian solve (gam.fit4.r:1082),
    ``D*(backsolve(L, forwardsolve(t(L), (D*v)[piv]))[ipiv])`` with R's
    ``backsolve``/``forwardsolve`` (``dtrsm``) and row scaling."""
    u = (D[:, None] * v if v.ndim == 2 else D * v)[piv]
    t1 = r_backsolve(np.ascontiguousarray(L.T), u, upper=False)
    t2 = r_backsolve(L, t1)
    out = t2[ipiv]
    return D[:, None] * out if v.ndim == 2 else D * out


def _gam_fit5(
    x,
    y,
    lsp,
    sl: _Sl,
    *,
    weights=None,
    offset=None,
    deriv: int = 2,
    family,
    scoreType: str = "REML",
    Mp: int = -1,
    start=None,
    gamma: float = 1.0,
    nei=None,
    lpi,
    epsilon: float = 1e-7,
    maxit: int = 200,
    x_attr=None,
) -> dict:
    """mgcv ``gam.fit5`` (gam.fit4.r:941-1477): penalized-likelihood fit of
    a general family (gaulss, mvn, cox.ph, …) at fixed log smoothing
    parameters ``lsp``, with the Laplace-approximate REML score and, for
    ``deriv`` 1 or 2, its gradient and Hessian with respect to ``lsp``.

    ``x`` arrives with estimate.gam's initial reparameterization already
    applied (mgcv.r:1899-1903); this function applies the ldetS (``rp``)
    reparameterization on top, fits by the stabilized Newton iteration
    described in the section header above, and returns coefficients and
    ``db_drho`` with ``rp`` undone. ``epsilon`` and ``maxit`` are
    gam.control's ``epsilon`` and ``maxit`` after whatever cap the caller
    applies; the main loop runs to ``2·maxit`` iterations. mgcv returns no
    convergence flag; the ``converged`` returned here is true when the loop
    converged or ended on a failed step with the gradient inside the
    accuracy gam.fit5 can reach, the step failure it does not warn about.
    ``x_attr`` holds the attributes the family's ``preinitialize`` attached
    to ``x`` (mvn's ``XX``); the family's ``initialize`` reparameterizes
    them with ``x``, and every ``ll`` call receives them, with ``drop``
    once columns are dropped, as mgcv's ``ll`` reads them off ``x``.
    """
    if scoreType != "REML":
        raise NotImplementedError(
            "gam.fit5 general families use scoreType='REML' only "
            f"(mgcv.r:1894-1898 coerces the method); got {scoreType!r}."
        )
    if nei is not None:
        raise NotImplementedError(
            "gam.fit5 neighbourhood cross-validation (nei) is not ported."
        )
    # ``x`` may be the compressed multi-LP design (family.DiscreteX) —
    # the discrete general-family driver mgcv never wired (bam.r:2653
    # stops; gamlss.gH's discrete branch was left dormant). The fit's
    # p-space algebra is unchanged; only the n-dependent seams differ
    # (family.ll assembles through the discrete kernels, and the two
    # column reparameterizations become p-space boundary transforms).
    discrete = isinstance(x, _DiscreteX)
    if discrete:
        if deriv > 1:
            raise NotImplementedError(
                "discrete general-family fits carry first-order REML "
                "derivatives only (mgcv gamlss.gH stops at deriv>1, "
                "gamlss.r:777) — sp selection must run EFS or BFGS, "
                "not full Newton."
            )
        q = x.design.p
    else:
        x = np.asarray(x, dtype=float)
        q = x.shape[1]
    y = np.asarray(y, dtype=float)
    lsp = np.asarray(lsp, dtype=float).reshape(-1)
    nobs = y.shape[0]
    n_sp = int(lsp.size)
    penalized = len(sl) > 0
    warn: list[str] = []
    eps_mach = float(np.finfo(float).eps)

    lpi = [np.asarray(ix, dtype=int) for ix in lpi]
    if weights is None:
        weights = np.ones(nobs)
    if offset is None:
        offset = [None] * len(lpi)

    if penalized:
        # mgcv calls ldetS WITHOUT deriv → its default 2 (gam.fit4.r:969)
        # even for deriv=0 fits: S1 (= ldet1) must exist on every return
        # — efsud's update reads it from deriv-0 fits.
        rp = _ldet_s(sl, lsp, root=True, stot=True, deriv=2)
        if not discrete:
            x = _sl_repara(rp["rp"], x)
            if x_attr:
                x_attr = family.initialize_x_attributes(dict(x_attr), rp["rp"])
        Sb = _sl_repa(rp["rp"], sl.S, lt=-2, r=-1)  # balanced penalty
        St = np.asarray(rp["S"], dtype=float)
        E = rp["E"]
        if start is not None:
            start = _sl_repara(rp["rp"], np.asarray(start, dtype=float))
    else:  # unpenalized: no derivatives required
        deriv = 0
        rp = {"ldetS": 0.0, "ldet1": np.zeros(0), "ldet2": np.zeros((0, 0)), "rp": []}
        St = np.zeros((q, q))
        E = np.zeros((0, q))
        Sb = np.zeros((q, q))

    if discrete:

        def _to_x(v):
            return _sl_inirep(sl, _sl_repa(rp["rp"], v, lt=-1), lt=1)

        def _from_x_grad(g):
            return _sl_repa(rp["rp"], _sl_inirep(sl, g, lt=2), lt=1)

        def _from_x_hess(h):
            return _sl_repa(rp["rp"], _sl_inirep(sl, h, lt=2, r=1), lt=1, r=2)

        def _fh_x(f):
            return _sl_inirep(sl, _sl_repa(rp["rp"], f, lt=-1, r=-2), lt=1, r=2)

    if start is None:
        # the ldetS root E carries mgcv's use.unscaled attribute here
        # (gam.fit4.r:974) — initializers use it as-is.
        if discrete:
            # E is the St root in the fit basis; the family's discrete
            # initializer (gamlss.r:1035/1051) crossprods it against the
            # model-basis XWXd, so hand it over as E_x = E·M⁻¹ = E·Qs'·Di
            # and map the returned start forward through the same chain
            # the dense flow applies to user starts (Di then Qs').
            E_x = _sl_inirep(sl, _sl_repa(rp["rp"], E, r=-2), r=-1)
            start_x = family.initialize_coef(
                y, x, lpi, E=E_x, offset=offset, use_unscaled=True
            )
            start = _sl_repara(
                rp["rp"],
                _sl_initial_repara(
                    sl, np.asarray(start_x, dtype=float), both_sides=False
                ),
            )
        else:
            start = family.initialize_coef(
                y, x, lpi, E=E, offset=offset, use_unscaled=True
            )
    coef = np.asarray(start, dtype=float).reshape(-1).copy()
    start = coef.copy()  # kept for the iconv first-step-fail path

    _keep_x: dict = {"keep": None}
    _xat = dict(x_attr or {})

    if discrete:

        def llf(b, d, d1b=None, fh=None, **kw):
            k = _keep_x["keep"]
            b = np.asarray(b, dtype=float)
            if d1b is not None:
                d1b = np.asarray(d1b, dtype=float)
            if fh is not None:
                fh = np.asarray(fh, dtype=float)
            if k is not None:
                bf = np.zeros(q)
                bf[k] = b
                b = bf
                if d1b is not None:
                    d1bf = np.zeros((q, d1b.shape[1]))
                    d1bf[k, :] = d1b
                    d1b = d1bf
                if fh is not None:
                    fhf = np.zeros((q, q))
                    fhf[np.ix_(k, k)] = fh
                    fh = fhf
            ret = family.ll(
                y,
                x,
                _to_x(b),
                weights,
                lpi=lpi,
                offset=offset,
                deriv=d,
                d1b=None if d1b is None else _to_x(d1b),
                fh=None if fh is None else _fh_x(fh),
                **kw,
            )
            if ret.get("lb") is not None:
                lb = _from_x_grad(ret["lb"])
                ret["lb"] = lb if k is None else lb[k]
            if ret.get("lbb") is not None:
                lbb = _from_x_hess(ret["lbb"])
                ret["lbb"] = lbb if k is None else lbb[np.ix_(k, k)]
            return ret
    else:

        def llf(b, d, **kw):
            return family.ll(
                y, x, b, weights, lpi=lpi, offset=offset, deriv=d, **_xat, **kw
            )

    ll = llf(coef, 1)
    ll0 = ll["l"] - _r_quad(coef, St) / 2.0
    grad = ll["lb"] - _r_mv(St, coef)
    iconv = bool(np.max(np.abs(grad)) < epsilon * abs(ll0))
    Hp = -ll["lbb"] + St
    rank_checked = False
    rank = q
    converged = False
    drop = None
    bdrop = np.zeros(q, dtype=bool)
    perturbed = 0
    quiet_fail = False
    L = piv = ipiv = D = None
    iter_ = 0

    for iter_ in range(1, 2 * maxit + 1):  # main iteration
        # mgcv takes kappa(Hp) of the penalized Hessian each iteration starts
        # from (gam.fit4.r:1028). Its only reader is the step-failure accuracy
        # estimate, which ends the loop, so it is evaluated there from Hp_top.
        Hp_top = Hp
        D = np.diag(Hp).copy()
        if np.sum(~np.isfinite(D)) > 0:
            raise FloatingPointError("non finite values in Hessian")

        if np.min(D) <= 0:  # could be indefinite or +ve semi def
            Dthresh = np.max(D) * np.sqrt(eps_mach)
            if -np.min(D) < Dthresh:
                indefinite = False
                D[D < Dthresh] = Dthresh
            else:
                indefinite = True
        else:
            indefinite = False

        if indefinite:  # Hessian indefinite, for sure
            Ib = np.eye(rank) * abs(np.min(D))
            Ip = np.eye(rank) * abs(np.max(D) * eps_mach**0.5)
            Hp = Hp + Ip + Ib
            D = np.ones(Hp.shape[0])
        else:  # +ve def: cheap pivoted Cholesky
            D = _rpow(D, -0.5)  # diagonal pre-conditioner
            Hp = D[:, None] * (D[:, None] * Hp).T  # D*t(D*Hp)
            Ip = np.eye(rank) * eps_mach**0.5
        L, piv, L_rank = _pivoted_chol(Hp)
        while L_rank < rank:  # rank deficient: escalate ridge ×100
            L, piv, L_rank = _pivoted_chol(Hp + Ip)
            Ip = Ip * 100.0
            indefinite = True
        ipiv = np.empty_like(piv)
        ipiv[piv] = np.arange(L.shape[0])

        if converged:
            break  # L and D now match the final Hp

        step = _fit5_solve(L, piv, ipiv, D, grad)
        c_norm = r_sum(coef * coef)
        if c_norm > 0:  # limit step length to .1 of coef length
            s_norm = math.sqrt(r_sum(step * step))
            c_norm = float(np.sqrt(c_norm))
            if s_norm > 0.1 * c_norm:
                step = step * 0.1 * c_norm / s_norm
        s_norm = math.sqrt(r_sum(step * step))

        coef1 = coef + step  # try the Newton step
        ll = llf(coef1, 1)
        ll1 = ll["l"] - _r_quad(coef1, St) / 2.0
        khalf = 0
        fac = 2.0
        llold = ll  # keep an lbb slot through step failure
        no_change = 0
        while ((not np.isfinite(ll1)) or ll1 <= ll0) and khalf < 25:
            step = step / fac
            coef1 = coef + step
            ll = llf(coef1, 0)
            ll1 = ll["l"] - _r_quad(coef1, St) / 2.0
            if np.isfinite(ll1) and ll1 >= ll0:  # no worse: get derivs
                ll = llf(coef1, 1)
            if np.isfinite(ll1) and ll1 == ll0:
                no_change += 1
            if (
                np.max(np.abs(coef - coef1)) < np.max(np.abs(coef)) * eps_mach
                or no_change > 1
            ):
                khalf = 100  # step has gone nowhere — abort halving
            khalf += 1
            if khalf > 5:
                fac = 5.0

        if (not np.isfinite(ll1)) or (ll1 <= ll0 and not iconv):
            step = grad * s_norm / math.sqrt(r_sum(grad * grad))
            khalf = 0

        no_change = 0
        while ((not np.isfinite(ll1)) or (ll1 <= ll0 and not iconv)) and khalf < 25:
            step = step / 10.0
            coef1 = coef + step
            ll = llf(coef1, 0)
            ll1 = ll["l"] - _r_quad(coef1, St) / 2.0
            if np.isfinite(ll1) and ll1 >= ll0:
                ll = llf(coef1, 1)
            if np.isfinite(ll1) and ll1 == ll0:
                no_change += 1
            if (
                np.max(np.abs(coef - coef1)) < np.max(np.abs(coef)) * eps_mach
                or no_change > 1
            ):
                khalf = 100
            khalf += 1

        if (
            np.isfinite(ll1) and ll1 >= ll0 and (khalf < 25 or indefinite)
        ) or iter_ == maxit:
            coef = coef + step
            grad = ll["lb"] - _r_mv(St, coef)
            Hp = -ll["lbb"] + St
            ok = iter_ == maxit or np.max(np.abs(grad)) < epsilon * abs(ll0)
            if ok:
                if indefinite:  # not a well defined maximum
                    if perturbed == 5:
                        raise FloatingPointError(
                            "indefinite penalized likelihood in gam.fit5"
                        )
                    if iter_ < 4 or rank_checked:
                        perturbed += 1
                        alt = np.resize([0.0, 1.0], coef.size)
                        coef = (
                            coef * (1.0 + (alt * 0.02 - 0.01) * perturbed)
                            + (alt - 0.5) * r_mean(np.abs(coef)) * 1e-5 * perturbed
                        )
                        ll = llf(coef, 1)
                        ll0 = ll["l"] - _r_quad(coef, St) / 2.0
                        grad = ll["lb"] - _r_mv(St, coef)
                        Hp = -ll["lbb"] + St
                    else:
                        rank_checked = True
                        # fundamental rank check on the balanced penalized
                        # Hessian, pre-conditioned so that a badly scaled
                        # problem does not drop the wrong coefficients
                        # (gam.fit4.r:1162-1171)
                        lbb = ll["lbb"]
                        if penalized:
                            Hb = -lbb / r_norm(lbb, "F") + Sb / r_norm(Sb, "F")
                        else:
                            Hb = -lbb / r_norm(lbb, "F")
                        Db = np.abs(np.diag(Hb)).copy()
                        Db[Db < 1e-50] = 1.0
                        Db = _rpow(Db, -0.5)
                        Hb = (Db[:, None] * Hb).T * Db[:, None]  # t(D*Hb)*D
                        qrh = r_qr_lapack(Hb)
                        rank = _R_rank(np.triu(qrh["qr"]))
                        if rank < q:
                            # drop unidentifiable params and continue
                            # (gam.fit4.r:1172-1199)
                            drop = np.sort(qrh["pivot"][rank:q] - 1)
                            bdrop = np.isin(np.arange(q), drop)
                            keep = ~bdrop
                            coef = coef[keep]
                            St = St[np.ix_(keep, keep)]
                            if discrete:
                                _keep_x["keep"] = np.flatnonzero(keep)
                            else:
                                x = x[:, keep]
                                ij = np.full(q, -1, dtype=int)
                                ij[keep] = np.arange(int(keep.sum()))
                                lpi = [ij[ix[~np.isin(ix, drop)]] for ix in lpi]
                            # attr(x, "drop") <- drop, for what the family
                            # precomputed from x (gam.fit4.r:1193)
                            if _xat:
                                _xat["drop"] = drop
                            ll = llf(coef, 1)
                            ll0 = ll["l"] - _r_quad(coef, St) / 2.0
                            grad = ll["lb"] - _r_mv(St, coef)
                            Hp = -ll["lbb"] + St
                else:  # not indefinite: really converged
                    converged = True
            else:
                ll0 = ll1  # step ok but not converged yet
        else:  # step failed
            ll = llold  # restore the ll with an lbb slot
            if drop is None:
                bdrop = np.zeros(q, dtype=bool)
            if iconv and iter_ == 1:
                converged = True
                coef = start
            else:
                converged = False
                coefp = coef * (1.0 + np.resize([-1.0, 1.0], coef.size) * eps_mach**0.9)
                llp = llf(coef, 1)
                gradp = llp["lb"] - _r_mv(St, coefp)
                kappaH = _r_kappa(Hp_top)
                err = min(
                    1e-3,
                    kappaH
                    * max(
                        1.0,
                        float(r_mean(np.abs(gradp - grad)))
                        / float(r_mean(np.abs(coefp - coef))),
                    )
                    * eps_mach,
                )
                if np.max(np.abs(grad / ll0)) > max(err, epsilon * 2):
                    warn.append(
                        "gam.fit5 step failed: max magnitude relative grad = "
                        + r_as_character_double(np.max(np.abs(grad / ll0)))
                    )
                else:
                    quiet_fail = True
            break  # no need to recompute L and D

    if iter_ == 2 * maxit and not converged:
        warn.append(
            "gam.fit5 iteration limit reached: max abs grad = "
            + r_sprintf_g(np.max(np.abs(grad)))
        )

    ldetHp = 2.0 * r_sum(np.log(np.diag(L))) - 2.0 * r_sum(np.log(D))

    if drop is not None:  # full coef with zeros for unidentifiable
        fcoef = np.zeros(q)
        fcoef[~bdrop] = coef
    else:
        fcoef = coef

    dVkk = d2l = d1bSb = d2bSb = d1b = d2b = None
    d1ldetH = d2ldetH = None
    llr = None
    keep = ~bdrop
    m = n_sp
    if deriv > 0:  # implicit differentiation for derivs
        d1b = np.zeros((rank, m))
        Sib, _ = _sl_term_mult(sl, fcoef, full=True)
        for i in range(m):
            d1b[:, i] = -_fit5_solve(L, piv, ipiv, D, Sib[i][keep])

        # curvature check matrix (gam.fit4.r:1253)
        dVkk = r_crossprod(r_matprod(L[:, ipiv], d1b / D[:, None]))

        if drop is not None:
            fd1b = np.zeros((q, m))
            fd1b[keep, :] = d1b
        else:
            fd1b = d1b

        # fh = D*t(D*chol2inv(L)[ipiv,ipiv]) (gam.fit4.r:1265)
        Hp_inv = D[:, None] * (D[:, None] * r_chol2inv(L)[np.ix_(ipiv, ipiv)]).T
        ll = llf(coef, 2 + (1 if deriv > 1 else 0), d1b=d1b, fh=Hp_inv)

        if deriv > 1:  # second derivatives of β̂
            d2b = np.zeros((rank, m * (m + 1) // 2))
            k = 0
            for i in range(m):
                for j in range(i, m):
                    v = (
                        _r_mv(-ll["d1H"][i], d1b[:, j])
                        + _sl_mult(sl, fd1b[:, j], k=i)[keep]
                        + _sl_mult(sl, fd1b[:, i], k=j)[keep]
                    )
                    d2b[:, k] = -_fit5_solve(L, piv, ipiv, D, v)
                    if i == j:
                        d2b[:, k] = d2b[:, k] + d1b[:, i]
                    k += 1

            llr = llf(coef, 4, d1b=d1b, d2b=d2b, Hp=Hp, rank=rank, fh=(L, piv), D=D)

            d2l = np.zeros((m, m))
            for i in range(m):
                for j in range(i, m):
                    d2l[j, i] = d2l[i, j] = _r_quad(d1b[:, i], ll["lbb"], d1b[:, j])

    # ----- REML score and its derivatives (gam.fit4.r:1343-1414) -----
    if deriv > 0:
        if deriv == 1 and not isinstance(ll["d1H"], list):
            d1ldetH = -np.asarray(ll["d1H"], dtype=float)
            for i in range(m):
                A = _sl_mult(sl, np.eye(q), k=i, full=True)[np.ix_(keep, keep)]
                bind = np.sum(np.abs(A), axis=1) != 0
                A = A[:, bind]
                A = _fit5_solve(L, piv, ipiv, D, A)
                d1ldetH[i] = d1ldetH[i] + r_sum(np.diag(A[bind, :]))
        else:
            d1ldetH = np.zeros(m)
            d1Hp = []
            for i in range(m):
                A = -ll["d1H"][i] + _sl_mult(sl, np.eye(q), k=i)[np.ix_(keep, keep)]
                d1Hp.append(_fit5_solve(L, piv, ipiv, D, A))
                d1ldetH[i] = r_sum(np.diag(d1Hp[i]))

    if deriv > 1:
        d2ldetH = np.zeros((m, m))
        k = 0
        for i in range(m):
            for j in range(i, m):
                d2ldetH[i, j] = -r_sum(d1Hp[i] * d1Hp[j].T) - float(llr["trHid2H"][k])
                if i == j:  # add the smoothing-penalty term
                    A = _sl_mult(sl, np.eye(q), k=i, full=True)[np.ix_(keep, keep)]
                    bind = np.sum(np.abs(A), axis=1) != 0
                    A = A[:, bind]
                    A = _fit5_solve(L, piv, ipiv, D, A)
                    d2ldetH[i, j] = d2ldetH[i, j] + r_sum(np.diag(A[bind, :]))
                else:
                    d2ldetH[j, i] = d2ldetH[i, j]
                k += 1

    if deriv > 0:  # derivatives of β'Sβ
        Skb, _ = _sl_term_mult(sl, fcoef, full=True)
        Skb = [s[keep] for s in Skb]
        d1bSb = np.array([r_sum(coef * Skb[i]) for i in range(m)])

    if deriv > 1:
        d2bSb = np.zeros((m, m))
        for i in range(m):
            Sd1b = _r_mv(St, d1b[:, i])
            for j in range(i, m):
                d2bSb[j, i] = d2bSb[i, j] = 2.0 * r_sum(
                    d1b[:, i] * Skb[j] + d1b[:, j] * Skb[i] + d1b[:, j] * Sd1b
                )
            d2bSb[i, i] = d2bSb[i, i] + r_sum(coef * Skb[i])

    bSb = _r_quad(coef, St)
    REML = -float(
        (ll["l"] - bSb / 2.0) / gamma
        + rp["ldetS"] / 2.0
        - ldetHp / 2.0
        + Mp * (np.log(2.0 * np.pi) / 2.0)
        - np.log(gamma) / 2.0
    )
    REML1 = (
        None
        if deriv < 1
        else -(-d1bSb / (2.0 * gamma) + rp["ldet1"] / 2.0 - d1ldetH / 2.0)
    )
    REML2 = (
        None
        if deriv < 2
        else -((d2l - d2bSb / 2.0) / gamma + rp["ldet2"] / 2.0 - d2ldetH / 2.0)
    )

    K = len(lpi)
    linear_predictors = np.zeros((nobs, K))
    fitted_values = np.zeros((nobs, K))
    if discrete:
        from .bam import Xbd as _Xbd_kernel

        coef_x = _to_x(fcoef)
    for j in range(K):
        eta_j = (
            _Xbd_kernel(x.design, coef_x, lt=x.lpid[j])
            if discrete
            else _r_mv(x[:, lpi[j]], coef[lpi[j]])
        )
        if offset[j] is not None:
            eta_j = eta_j + offset[j]
        linear_predictors[:, j] = eta_j
        fitted_values[:, j] = family.links[j].linkinv(eta_j)

    coef_out = _sl_repara(rp["rp"], fcoef, inverse=True)
    if drop is not None and d1b is not None:
        db_drho = np.zeros((q, d1b.shape[1]))
        db_drho[keep, :] = d1b
    else:
        db_drho = d1b
    if d1b is not None:
        db_drho = _sl_repa(rp["rp"], db_drho, lt=-1)

    return {
        "coefficients": coef_out,
        "fitted_values": fitted_values,
        "linear_predictors": linear_predictors,
        "scale_est": 1.0,
        "REML": REML,
        "REML1": REML1,
        "REML2": REML2,
        "rank": rank,
        "aic": -2.0 * ll["l"],
        "l": ll["l"],
        "lbb": ll["lbb"],
        "L": L,
        "piv": piv,
        "ipiv": ipiv,
        "bdrop": bdrop,
        "D": D,
        "St": St,
        "rp": rp["rp"],
        "db_drho": db_drho,
        "S1": rp["ldet1"],
        "iter": iter_,
        "dH": ll.get("d1H"),
        "dVkk": dVkk,
        "warn": warn,
        "lpi": lpi,
        "ldetHp": ldetHp,
        "ldetS": rp["ldetS"],
        "converged": converged or quiet_fail,
    }


def _efsud(
    x,
    y,
    lsp,
    sl: _Sl,
    sl_setup: _Sl,
    *,
    family,
    lpi,
    weights=None,
    offset=None,
    control=None,
    Mp: int = -1,
    start=None,
    x_attr=None,
) -> tuple[dict, np.ndarray, int]:
    """mgcv ``efsud`` (gam.fit4.r:1479-1569): the extended
    Fellner-Schall outer loop for general families. Every gam.fit5
    call runs at deriv=0, so the family only ever needs ``ll`` with
    deriv ≤ 1 — the on-ramp for ``available_derivs == 0`` custom
    families. Update per penalty: λ ← λ·[tr(Sλ⁻Sⱼ) − tr(Vb Sⱼ)]/β'Sⱼβ
    (a = S1·e^{−ρ} − trVS, floored at √eps), with the ×2 extension /
    ÷2 contraction step control and the two stop rules (EFS step small
    + REML flat over 3 steps; or log-lik change < 100·ε·|l| — mgcv's
    ``control$eps`` PARTIAL-MATCHES gam.control's ``epsilon`` in R, no
    eps field exists). The outer cap ``efs_maxit`` mirrors mgcv's
    hard-coded ``for (iter in 1:200)`` (gam.fit4.r:1493) and defaults
    to 200; it is exposed only so hea-native fits of families with two
    or more flat shape directions (which can need >200 EFS steps to
    satisfy ``efs_tol``) can converge — keep it at 200 for mgcv
    cross-engine parity.

    ``control`` is gam.control as the user gave it (efsud receives it
    from gam.outer, gam.fit4.r:1480, with no Newton cap): ``epsilon`` is
    both gam.fit5's inner tolerance and the log-likelihood stop rule's
    ε, and ``maxit`` bounds gam.fit5's inner loop.
    """
    ctrl = control or _GAM_CONTROL_DEFAULTS
    epsilon = ctrl["epsilon"]
    maxit = int(ctrl["maxit"])
    efs_lspmax = ctrl["efs_lspmax"]
    efs_tol = ctrl["efs_tol"]
    efs_maxit = ctrl["efs_maxit"]
    lsp = np.asarray(lsp, dtype=float) + 2.5
    mult = 1.0
    tiny = float(np.finfo(float).eps) ** 0.5

    def fit_at(lsp_arg, st):
        return _gam_fit5(
            x,
            y,
            lsp_arg,
            sl,
            family=family,
            lpi=lpi,
            weights=weights,
            offset=offset,
            Mp=Mp,
            deriv=0,
            start=st,
            gamma=1.0,
            epsilon=epsilon,
            maxit=maxit,
            x_attr=x_attr,
        )

    fit = fit_at(lsp, start)
    score_hist = np.zeros(efs_maxit)
    old_ll = None
    it = 0
    for it in range(1, efs_maxit + 1):
        start = fit["coefficients"]
        L_f, piv, ipiv = fit["L"], fit["piv"], fit["ipiv"]
        D = np.asarray(fit["D"], dtype=float)
        Dm = np.diag(D)[piv, :]
        sol = solve_triangular(L_f, Dm, lower=False, trans="T")[ipiv, :]
        Vb = sol.T @ sol
        bdrop = np.asarray(fit["bdrop"], dtype=bool)
        if bdrop.any():
            q = bdrop.size
            ibd = ~bdrop
            Vt, Vb = Vb, np.zeros((q, q))
            Vb[np.ix_(ibd, ibd)] = Vt
        Vb = _sl_repara(fit["rp"], Vb, inverse=True)
        SVb, inds = _sl_term_mult(sl_setup, Vb, full=False)
        trVS = np.array([float(np.trace(SVb[i][:, inds[i]])) for i in range(len(SVb))])
        st_arr = np.asarray(start, dtype=float)
        Sb, _ = _sl_term_mult(sl_setup, st_arr, full=True)
        bSb = np.array([float(np.sum(st_arr * Sb[i])) for i in range(len(Sb))])

        a = np.maximum(tiny, np.asarray(fit["S1"], dtype=float) * np.exp(-lsp) - trVS)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / np.maximum(tiny, bSb)
        r[(a == 0) & (bSb == 0)] = 1.0
        r[~np.isfinite(r)] = 1e6
        lsp1 = np.minimum(lsp + np.log(r) * mult, efs_lspmax)
        max_step = float(np.max(np.abs(lsp1 - lsp)))
        old_reml = fit["REML"]
        fit = fit_at(lsp1, start)

        if fit["REML"] <= old_reml:  # improvement
            if max_step < 0.05:  # consider step extension
                lsp2 = np.minimum(lsp + np.log(r) * mult * 2.0, 12.0)
                fit2 = fit_at(lsp2, start)
                if fit2["REML"] < fit["REML"]:
                    fit, lsp = fit2, lsp2
                    mult = mult * 2.0
                else:
                    lsp = lsp1
            else:
                lsp = lsp1
        else:  # no improvement: contract
            while fit["REML"] > old_reml and mult > 1.0:
                mult = mult / 2.0
                lsp1 = np.minimum(lsp + np.log(r) * mult, efs_lspmax)
                fit = fit_at(lsp1, start)
            lsp = lsp1
            mult = max(mult, 1.0)
        score_hist[it - 1] = fit["REML"]
        if (
            it > 3
            and max_step < 0.05
            and float(np.max(np.abs(np.diff(score_hist[it - 4 : it])))) < efs_tol
        ):
            break
        if it == 1:
            old_ll = fit["l"]
        else:
            if abs(old_ll - fit["l"]) < 100.0 * epsilon * abs(fit["l"]):
                break
            old_ll = fit["l"]
    return fit, lsp, it


def _single_sp(X, S, target: float = 0.5, tol: float | None = None) -> float:
    """mgcv ``single.sp`` (mgcv.r:4504): the smoothing parameter giving a
    target average e.d.f. per penalized term for a SINGLE-penalty problem —
    ``X`` the model matrix, ``S`` the penalty. Returns ``exp(λ̂)``, or ``-1.0``
    on a backsolve failure (rank-deficient ``X``). mgcv calls it only from
    ``initial.sp``'s ``expensive = TRUE`` branch (mgcv.r:4663).
    """
    from ..R.nmath import uniroot

    if tol is None:
        tol = float(np.finfo(float).eps) * 100.0
    X = np.asarray(X, dtype=float)
    S = np.asarray(S, dtype=float)
    R = r_qr_R(r_qr(X))
    try:
        RS = r_backsolve(R, S, transpose=True)
        RSR = r_backsolve(R, np.ascontiguousarray(RS.T), transpose=True)
    except (np.linalg.LinAlgError, ValueError):
        return -1.0
    RSR = (RSR + RSR.T) / 2
    d = _r_eigen_sym(RSR)[0]
    d = d[d > d.max() * tol]

    def ff(lam):
        return r_mean(1.0 / (1.0 + math.exp(lam) * d)) - target

    lower = 0.0
    while ff(lower) <= 0.0:
        lower -= 1.0
    upper = lower
    while ff(upper) > 0.0:
        upper += 1.0
    return math.exp(uniroot(ff, lower, upper))


def _initial_sp_general(
    X,
    y,
    family,
    slots: list[_PenaltySlot],
    lpi,
    *,
    weights=None,
    offsets=None,
    L=None,
    start=None,
    x_attr=None,
) -> np.ndarray:
    """mgcv ``initial.spg``'s general-family branch (mgcv.r:4541-4557
    plus the L-regression tail at :4615-4620): per penalty,
    λᵢ = 0.3·‖Z'H₀Z‖_M / ‖Z'SᵢZ‖_M with H₀ = −lbb at the family's
    ``initialize_coef`` start and Z a pivoted-Cholesky basis of Sᵢ's
    range when Sᵢ is rank-deficient (norm "M" = max |entry|).

    The start is the family initializer regularized by
    ``totalPenaltySpace``'s root ``E`` (gam.fit3.r:2661-2684:
    E'E = Σᵢ Sᵢ/‖Sᵢ‖_F, eigenvalues kept above max·eps^0.66). ``X`` is the
    initially reparameterized model matrix while the ``Sᵢ`` and ``E`` stay
    in the original basis, as in mgcv: estimate.gam reparameterizes
    ``G$X`` before calling ``initial.spg`` but passes the untransformed
    ``G$S``. Returns the log smoothing parameters, regressed onto the
    working parameters through ``L`` when it is supplied.
    """
    if isinstance(X, _DiscreteX):
        p = X.design.p
    else:
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
    y = np.asarray(y, dtype=float)
    if weights is None:
        weights = np.ones(y.shape[0])

    if slots:
        _Y, _Z, Eb = _total_penalty_space(slots, p)
    else:
        Eb = np.zeros((0, p))

    # mgcv evals family$initialize unconditionally here (mgcv.r:4540),
    # but every general family's initialize expression guards on
    # ``is.null(start)`` — so a user start= (already irp-mapped by
    # estimate.gam, mgcv.r:1903, and reaching initial.spg through
    # ``...``) skips the pilot solve and seeds the Hessian directly.
    # hea mirrors: initialize_coef IS the inside of that guard. On the
    # discrete rail the caller passes the MODEL-basis vector instead
    # (family.ll dispatches on DiscreteX in model coordinates; the irp
    # transform is gam.fit5's boundary seam there).
    if start is None:
        start = family.initialize_coef(y, X, lpi, E=Eb, offset=offsets)
    # x carries the attributes preinitialize attached, unreparameterized:
    # initial.spg has no rp for the family's initialize (mgcv.r:4540)
    lbb = family.ll(
        y, X, start, weights, lpi=lpi, offset=offsets, deriv=1, **(x_attr or {})
    )["lbb"]

    lam = np.zeros(len(slots))
    for i, s in enumerate(slots):
        a, b = s.col_start, s.col_end
        S_i = np.asarray(s.S, dtype=float)
        k = S_i.shape[1]
        rank_i = _slot_rank(s)
        if rank_i < k:
            _U, piv_i, _r = _pivoted_chol(S_i)
            Z = S_i[:, piv_i[:rank_i]]
            Z = Z / r_norm(Z, "O")
            ZT = np.ascontiguousarray(Z.T)
            ZHZ = r_matprod(r_matprod(-ZT, np.ascontiguousarray(lbb[a:b, a:b])), Z)
            ZSZ = r_matprod(r_matprod(ZT, S_i), Z)
        else:
            ZHZ = -lbb[a:b, a:b]
            ZSZ = S_i
        lam[i] = 0.3 * float(np.abs(ZHZ).max()) / float(np.abs(ZSZ).max())
    lsp = np.log(lam)
    if L is not None:
        lsp = _lsp_on_L(lsp, L)
    return lsp


class _ParaPenBlock:
    """Synthetic 'block' for a paraPen penalty slot — carries only the
    reporting label. A paraPen penalty sits on *existing* parametric
    columns (it has no basis of its own), so unlike a ``SmoothBlock`` it
    contributes no design columns and never appears in ``self._blocks`` —
    only in ``self._slots``. The vcomp / summary sp-naming path reads
    ``slot.block.label``; the random-effect split routes by block identity
    and treats an unknown (paraPen) block as fixed (never a random effect).
    """

    __slots__ = ("S_scale", "cls", "label")

    def __init__(self, label: str):
        self.label = label
        self.cls = "paraPen"
        self.S_scale = None


def _parametric_penalty(terms, assign, paraPen, sp0):
    """Port of mgcv's ``parametricPenalty`` (mgcv.r:767-836).
    auto (negative) paraPen sp (mgcv.r:827-830).
    """
    assign = np.asarray(assign, dtype=int)
    eps = np.finfo(float).eps
    S: list[np.ndarray] = []
    off: list[int] = []
    rank: list[int] = []
    sp: list[float] = []
    full_sp_names: list[str] = []
    L_blocks: list[np.ndarray] = []
    matched: set[str] = set()
    for j in dict.fromkeys(assign.tolist()):
        if j <= 0:
            continue
        term_label = terms[j - 1].label
        P = paraPen.get(term_label)
        if P is None:
            continue
        matched.add(term_label)
        if isinstance(P, dict):
            Smats = P.get("S")
            Li = P.get("L")
            spi = P.get("sp")
            ranki = P.get("rank")
        else:  # bare matrix / list-of-matrices
            Smats, Li, spi, ranki = P, None, None, None
        arr = np.asarray(Smats, dtype=float)
        Slist = [arr] if arr.ndim == 2 else [np.asarray(s, dtype=float) for s in Smats]
        ind = np.flatnonzero(assign == j)  # 0-based coefs for this term
        np_ = len(Slist)
        if ranki is not None and len(np.atleast_1d(ranki)) != np_:
            raise ValueError("`rank' has wrong length in `paraPen'")
        for i in range(np_):  # unpack penalties, offsets, ranks
            Si = Slist[i]
            S.append(Si)
            off.append(int(ind.min()))  # index of first coef penalized
            if Si.shape[0] != Si.shape[1] or Si.shape[0] != len(ind):
                raise ValueError(" a parametric penalty has wrong dimension")
            if ranki is None:
                ev = _r_eigen_sym(Si, only_values=True)
                rank.append(int(np.sum(ev > ev.max() * eps * 10)))
            else:
                rank.append(int(np.atleast_1d(ranki)[i]))
        if np_:  # only if this term has penalties
            if Li is None:
                Li = np.eye(np_)
            Li = np.asarray(Li, dtype=float)
            if Li.shape[0] != np_:
                raise ValueError("L has wrong dimension in `paraPen'")
            L_blocks.append(Li)
            ncol, nrow = Li.shape[1], Li.shape[0]
            if spi is None:
                sp.extend([-1.0] * ncol)  # auto-initialize
            else:
                spi = np.atleast_1d(np.asarray(spi, dtype=float))
                if spi.shape[0] != ncol:
                    raise ValueError("`sp' dimension wrong in `paraPen'")
                sp.extend(spi.tolist())
            if nrow > 1:
                full_sp_names.extend(f"{term_label}{i + 1}" for i in range(nrow))
            else:
                full_sp_names.append(term_label)
    stray = set(paraPen) - matched
    if stray:
        raise ValueError(
            f"paraPen names not matched to parametric terms: {sorted(stray)}"
        )
    if len(S) == 0:
        return None
    sp_arr = np.asarray(sp, dtype=float)
    if sp0 is not None:  # fill auto sp's from gam(sp=)
        sp0 = np.asarray(sp0, dtype=float).flatten()
        if sp0.shape[0] < sp_arr.shape[0]:
            raise ValueError("`sp' too short")
        sp0 = sp0[: sp_arr.shape[0]]
        neg = sp_arr < 0
        sp_arr[neg] = sp0[neg]
    nr = sum(b.shape[0] for b in L_blocks)
    nc = sum(b.shape[1] for b in L_blocks)
    L = np.zeros((nr, nc))
    r0 = c0 = 0
    for b in L_blocks:
        L[r0 : r0 + b.shape[0], c0 : c0 + b.shape[1]] = b
        r0 += b.shape[0]
        c0 += b.shape[1]
    return {
        "S": S,
        "off": off,
        "sp": sp_arr,
        "L": L,
        "rank": rank,
        "full_sp_names": full_sp_names,
    }


class _PenaltySlot:
    """One smoothing-param slot: the k×k S matrix and its col range in the
    full design. Each SmoothBlock contributes len(S_list) slots.

    ``S_scale`` is mgcv's ``sm$S.scale`` entry for this penalty — the
    ``maS`` factor ``_scale_penalty`` divided it by (1 where no rescale
    applied, incl. select's appended null-space penalty, smooth.r:4241).
    ``vcomp``'s default ``rescale=True`` divides the slot's sp by it.
    ``rank`` is the penalty's rank where the model supplies it (paraPen, a
    re smooth's ``xt``), None where the fit counts it (:func:`_slot_rank`)."""

    __slots__ = ("S", "S_scale", "block", "col_end", "col_start", "rank")

    def __init__(
        self,
        *,
        block: SmoothBlock,
        col_start: int,
        col_end: int,
        S: np.ndarray,
        S_scale: float = 1.0,
        rank: int | None = None,
    ):
        self.block = block
        self.col_start = col_start
        self.col_end = col_end
        self.S = S
        self.S_scale = S_scale
        self.rank = rank


def _block_rank(b: SmoothBlock, j: int) -> int | None:
    """``sm$rank[j]`` where the block carries it; penalties appended after
    construction (select's null-space Sf) and blocks that carry none are
    counted by the fit."""
    rank = getattr(b, "rank", None)
    return rank[j] if rank is not None and j < len(rank) else None


def _block_s_scale(b: SmoothBlock, j: int) -> float:
    """``sm$S.scale[j]`` for a block's j-th penalty. Penalties appended
    after construction (select's null-space Sf) sit past the recorded
    list and get mgcv's 1.0 (smooth.r:4241/4259)."""
    if b.S_scale is not None and j < len(b.S_scale):
        return float(b.S_scale[j])
    return 1.0


def _wald_pinv(V: np.ndarray, M: int, rank_tol: float) -> tuple[np.ndarray, int]:
    """summary.gam's local ``pinv`` (mgcv.r:3869-3881): eigen
    pseudo-inverse of a Wald-test covariance block, truncated at
    ``rank.tol·λ_max`` and capped at ``M``; returns ``(V⁻, rank)`` —
    the rank is the test's df, so rank-deficient blocks (zero rows from
    dropped coefficients, truncated parametric space) test on reduced
    df exactly like mgcv."""
    vals, vecs = _r_eigen_sym(V)
    M1 = int(np.sum(vals > rank_tol * vals[0])) if vals.size else 0
    M = min(M, M1)
    vals = vals.copy()
    vals[M:] = 1.0
    vals = 1.0 / vals
    vals[M:] = 0.0
    return r_matprod(vecs, vals[:, None] * np.ascontiguousarray(vecs.T)), M


class _FitState:
    """Fit-at-one-ρ bundle, populated by either the Gaussian closed-form
    solver or the PIRLS loop. ``rss`` is kept as an alias for ``dev`` so
    the Gaussian-only post-fit code reads cleanly; for non-Gaussian
    families ``rss`` is the deviance (``rss == dev``)."""

    __slots__ = (
        "A_chol",
        "A_chol_lower",
        "A_inv",
        "E_aug",
        "S_full",
        "_d2wdeta2",
        "_ddeta",
        "_ddraw",
        "_dwdeta",
        "_lderivs",
        "alpha",
        "beta",
        "boundary",
        "converged",
        "dev",
        "eta",
        "is_fisher_fallback",
        "is_working_gaussian",
        "log_det_A",
        "mu",
        "pen",
        "rss",
        "scale_est",
        "w",
        "warn",
        "z",
    )

    def __init__(
        self,
        *,
        beta,
        dev,
        pen,
        A_chol,
        A_chol_lower,
        S_full,
        log_det_A,
        eta=None,
        mu=None,
        w=None,
        z=None,
        alpha=None,
        is_fisher_fallback=False,
        is_working_gaussian=False,
        converged=True,
        boundary=False,
        warn=None,
        E_aug=None,
        A_inv=None,
        scale_est=None,
    ):
        self.beta = beta
        self.dev = dev
        self.rss = dev  # back-compat alias for Gaussian path
        self.pen = pen
        self.eta = eta
        self.mu = mu
        self.w = w
        self.z = z
        self.alpha = alpha
        self.A_chol = A_chol
        self.A_chol_lower = A_chol_lower
        self.A_inv = A_inv
        self.S_full = S_full
        self.log_det_A = log_det_A
        self.converged = converged
        self.boundary = boundary
        self.warn = [] if warn is None else warn
        self.E_aug = E_aug
        # gam.fit4's ``scale.est`` (gam.fit4.r:807 — the local scale, i.e.
        # the estimate.theta-updated φ for scale-unknown extended families).
        # Set only by `_gam_fit4` in EFS mode; `efsudr` reads it as mgcv's
        # ``fit$scale`` (R's $ partial-matches scale → scale.est).
        self.scale_est = scale_est
        self.is_fisher_fallback = is_fisher_fallback
        # True for bam's reduced Gaussian working fits (β̂ solved on the
        # compressed (R, f) with the IRLS weights already absorbed into
        # R). mgcv swaps ``G$family <- gaussian()`` / ``G$w <- 1`` before
        # its compressed refits (bam.r:932, 1266-1267), so every
        # criterion-tail quantity is the *working-Gaussian* one there:
        # dW/dη ≡ 0, Pearson ≡ deviance ≡ the working RSS, V ≡ 1. The
        # n-side readers (`_dw_deta`, `_pearson_and_deriv`,
        # `_fit3_scale_est`, ...) consult this flag to read those
        # quantities from the p-space fit instead of recomputing
        # response-scale statistics that don't exist on the reduced
        # problem.
        self.is_working_gaussian = is_working_gaussian
        self._lderivs = None
        self._dwdeta = None
        self._d2wdeta2 = None
        self._ddeta = None
        self._ddraw = None


def _is_factor_like_col(col: pl.Series) -> bool:
    return col.dtype in (pl.Categorical, pl.Enum, pl.String, pl.Utf8, pl.Object)


class _VsFactor(NamedTuple):
    """variable.summary's entry for a factor: its most frequent level, kept
    with every level, as R's ``factor(lx[ii], levels = lx)``."""

    level: object
    levels: list


class _OrderedNames(dict):
    """An insertion-ordered name set for ``_collect_names``."""

    def add(self, name) -> None:
        self.setdefault(name, None)


def _summary_vars(expandeds, later_lhs=()) -> tuple[list[str], set[str]]:
    """``all_vars1(gp$fake.formula[-2])`` (mgcv.r:2290) and the parametric
    names ``all.vars(gp$pf[-2])`` (variable.summary): the variables in the
    order interpret.gam's fake formula holds them, per formula its
    parametric terms in term order, its offsets, then each smooth's
    covariates and ``by`` variable (mgcv.r:383-412), then for a list of
    formulas the response of each one after the first (mgcv.r:476-482),
    each name once. A list of formulas has no ``gp$pf``, so no name is
    parametric there."""
    from ..formula import _collect_names

    names = _OrderedNames()
    para = _OrderedNames()
    for k, ex in enumerate(expandeds):
        for t in ex.terms:
            for a in t.atoms:
                _collect_names(a, names)
                _collect_names(a, para)
        for o in ex.offsets:
            _collect_names(o, names)
            _collect_names(o, para)
        for sm in ex.smooths:
            for a in sm.args:
                _collect_names(a, names)
            if sm.kwargs.get("by") is not None:
                _collect_names(sm.kwargs["by"], names)
        if k > 0 and k - 1 < len(later_lhs) and later_lhs[k - 1] is not None:
            _collect_names(later_lhs[k - 1], names)
    return list(names), (set(para) if len(expandeds) == 1 else set())


def _variable_summary(data: pl.DataFrame, names, para) -> dict:
    """mgcv's ``variable.summary`` (mgcv.r), over ``data`` as given: every
    row, before ``subset`` and the NA rows go (mgcv.r:2296-2298). Per
    variable of ``names`` that ``data`` holds: a parametric matrix's
    column medians as a 1 x k matrix; a factor's (or a string's) most
    frequent level, the first in level order among ties and the first
    level when every entry is NA, as :class:`_VsFactor`; anything else as
    numbers, its ``min``, ``quantile(x, 0.5, type = 3)`` and ``max``, NAs
    removed."""
    from ..formula import _factor_levels

    vs: dict = {}
    for name in names:
        if name not in data.columns:
            continue
        col = data[name]
        if isinstance(col.dtype, pl.Array):
            mat = np.asarray(col.to_numpy(), dtype=float)
            if name in para and mat.shape[1] > 1:
                vs[name] = np.array(
                    [[_median_type3(mat[:, j]) for j in range(mat.shape[1])]]
                )
                continue
            x = mat.ravel()
        elif _is_factor_like_col(col):
            levels = list(_factor_levels(col))
            if not levels:
                continue
            counts = dict(
                col.drop_nulls().rename("v").value_counts(name="n").iter_rows()
            )
            top = max(counts.values(), default=0)
            vs[name] = _VsFactor(
                next(lv for lv in levels if counts.get(lv, 0) == top), levels
            )
            continue
        else:
            x = col.cast(pl.Float64).to_numpy()
        x = x[~np.isnan(x)]
        if x.size:
            vs[name] = np.array([x.min(), _median_type3(x), x.max()])
        else:
            vs[name] = np.array([np.inf, np.nan, -np.inf])
    return vs


def _median_type3(x: np.ndarray) -> float:
    """``quantile(x, 0.5, type = 3, na.rm = TRUE)``, an observed value."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(r_quantile(x, [0.5], type=3)[0]) if x.size else float("nan")


def _grid_axis(v, n_grid: int) -> np.ndarray:
    """vis.gam's grid for one ``view`` axis from its ``var_summary``
    entry: a factor's ``fac.seq`` (the first ``n_grid`` levels when there
    are more, else runs of ``n_grid %/% levels`` of each level, padded with
    the last), a number's ``seq(min, max, length = n_grid)``."""
    if isinstance(v, _VsFactor):
        levels = list(v.levels)
        fn = len(levels)
        if fn > n_grid:
            return np.array(levels[:n_grid], dtype=object)
        ln = n_grid // fn
        return np.array(
            [lev for lev in levels for _ in range(ln)]
            + [levels[-1]] * (n_grid - ln * fn),
            dtype=object,
        )
    return np.linspace(float(np.min(v)), float(np.max(v)), n_grid)


def _too_far_mask(
    g1: np.ndarray,
    g2: np.ndarray,
    d1: pl.Series,
    d2: pl.Series,
    dist: float,
) -> np.ndarray:
    """Port of mgcv's ``exclude.too.far``."""
    if _is_factor_like_col(d1) or _is_factor_like_col(d2):
        return np.zeros(g1.shape[0], dtype=bool)

    g1 = np.asarray(g1, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    d1 = d1.drop_nulls().to_numpy().astype(float)
    d2 = d2.drop_nulls().to_numpy().astype(float)
    g1_min, g1_max = g1.min(), g1.max()
    g2_min, g2_max = g2.min(), g2.max()
    g1_span = g1_max - g1_min if g1_max > g1_min else 1.0
    g2_span = g2_max - g2_min if g2_max > g2_min else 1.0
    g1n = (g1 - g1_min) / g1_span
    g2n = (g2 - g2_min) / g2_span
    d1n = (d1 - g1_min) / g1_span
    d2n = (d2 - g2_min) / g2_span
    dx = g1n[:, None] - d1n[None, :]
    dy = g2n[:, None] - d2n[None, :]
    min_dist = np.sqrt((dx * dx + dy * dy).min(axis=1))
    return min_dist > dist


class VisResult:
    """Output of :meth:`gam.vis`.

    Attributes
    ----------
    view : (str, str)
        The two covariate names the surface is over.
    m1, m2 : 1D ndarray
        Axis values, length ``n_grid`` each (numeric: linspace; factor: levels).
    fit : (n_grid, n_grid) ndarray
        ``fit[i, j]`` is the prediction at ``(m1[i], m2[j])``. ``NaN`` where
        ``too_far`` masked the grid.
    se : (n_grid, n_grid) ndarray, optional
        Pointwise SE if ``vis(se=True)``; otherwise ``None``.
    type : "link" | "response"
        Scale of fit and se.
    """

    __slots__ = ("fit", "m1", "m2", "se", "type", "view")

    def __init__(self, *, view, m1, m2, fit, se, type):
        self.view = view
        self.m1 = m1
        self.m2 = m2
        self.fit = fit
        self.se = se
        self.type = type

    def __repr__(self) -> str:
        z = self.fit
        return (
            f"VisResult(view={self.view}, n_grid=({len(self.m1)},{len(self.m2)}), "
            f"type={self.type!r}, "
            f"fit range=[{np.nanmin(z):.4g}, {np.nanmax(z):.4g}], "
            f"se={'yes' if self.se is not None else 'no'})"
        )

    def plot(
        self,
        kind: str = "contour",
        ax=None,
        figsize: tuple | None = None,
        cmap: str = "viridis",
        levels: int = 20,
        contour_levels=None,
        vmin: float | None = None,
        vmax: float | None = None,
        extend: str = "neither",
        se_mult: float = 0.0,
        elev: float = 30.0,
        azim: float = -60.0,
        zlabel: str | None = None,
        aspect: str | float | None = "equal",
        colorbar: bool = True,
        clabel: bool = False,
        clabel_kwargs: dict | None = None,
    ):
        """Render the surface.

        ``kind="contour"`` draws a filled contour with overlaid lines;
        ``kind="persp"`` draws a 3D wireframe (mgcv's default). When
        ``se_mult > 0`` and ``se`` is present, persp also draws ±``se_mult``·SE
        envelopes (same convention as ``vis.gam(se=...)``).

        ``aspect`` (contour only): ``"equal"`` (default — one data-unit on
        x takes the same screen length as one on y, so ticks are visually
        the same size), ``"square"`` (square plotting box regardless of
        data ranges), a float (height/width ratio), or ``None`` (matplotlib
        default).
        """
        if kind not in ("contour", "persp"):
            raise ValueError(f"kind must be 'contour' or 'persp'; got {kind!r}")

        x_lab, y_lab = self.view
        z_lab = zlabel or ("linear predictor" if self.type == "link" else "response")

        m1_num, m1_ticks = _axis_for_plot(self.m1)
        m2_num, m2_ticks = _axis_for_plot(self.m2)

        if kind == "contour":
            if ax is None:
                _fig, ax = plt.subplots(figsize=figsize or (6, 5))
            X, Y = np.meshgrid(m1_num, m2_num, indexing="xy")
            Z = self.fit.T
            extend_used = extend
            if vmin is not None and vmax is not None and isinstance(levels, int):
                n_lev = levels
                levels = np.linspace(float(vmin), float(vmax), n_lev + 1)
                if extend_used == "neither":
                    extend_used = "both"
            cf = ax.contourf(
                X,
                Y,
                Z,
                levels=levels,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extend=extend_used,
            )
            line_alpha = 0.8 if clabel else 0.5
            line_width = 0.6 if clabel else 0.4
            line_levels = contour_levels if contour_levels is not None else levels
            cs = ax.contour(
                X,
                Y,
                Z,
                levels=line_levels,
                colors="black",
                linewidths=line_width,
                alpha=line_alpha,
            )
            if clabel:
                kw = {"inline": True, "fontsize": 8, "fmt": "%.2f"}
                if clabel_kwargs:
                    kw.update(clabel_kwargs)
                ax.clabel(cs, **kw)
            if colorbar:
                plt.colorbar(cf, ax=ax, label=z_lab)
            ax.set_xlabel(x_lab)
            ax.set_ylabel(y_lab)
            if m1_ticks is not None:
                ax.set_xticks(m1_num)
                ax.set_xticklabels(m1_ticks, rotation=45, ha="right")
            if m2_ticks is not None:
                ax.set_yticks(m2_num)
                ax.set_yticklabels(m2_ticks)
            if aspect == "square":
                ax.set_box_aspect(1)
            elif aspect == "equal":
                ax.set_aspect("equal")
            elif isinstance(aspect, (int, float)):
                ax.set_box_aspect(float(aspect))
            return ax

        if ax is None:
            fig = plt.figure(figsize=figsize or (7, 6))
            ax = fig.add_subplot(111, projection="3d")
        X, Y = np.meshgrid(m1_num, m2_num, indexing="ij")
        Z = self.fit
        ax.plot_surface(
            X, Y, Z, cmap=cmap, alpha=0.85, linewidth=0.3, edgecolor="black"
        )
        if se_mult > 0 and self.se is not None:
            ax.plot_wireframe(
                X, Y, Z + se_mult * self.se, color="red", linewidth=0.3, alpha=0.5
            )
            ax.plot_wireframe(
                X, Y, Z - se_mult * self.se, color="green", linewidth=0.3, alpha=0.5
            )
        ax.set_xlabel(x_lab)
        ax.set_ylabel(y_lab)
        ax.set_zlabel(z_lab)
        ax.view_init(elev=elev, azim=azim)
        if m1_ticks is not None:
            ax.set_xticks(m1_num)
            ax.set_xticklabels(m1_ticks)
        if m2_ticks is not None:
            ax.set_yticks(m2_num)
            ax.set_yticklabels(m2_ticks)
        return ax


def _axis_for_plot(m: np.ndarray):
    """Return (numeric_positions, tick_labels_or_None) for a vis axis."""
    if m.dtype.kind in ("U", "S", "O"):
        return np.arange(len(m), dtype=float), [str(v) for v in m]
    return np.asarray(m, dtype=float), None


def _expand_grid(d: dict[str, list]) -> pl.DataFrame:
    """Cartesian product of list-valued columns — R's :func:`expand.grid`."""
    if not d:
        return pl.DataFrame()
    keys = list(d.keys())
    arrays = [
        np.asarray(d[k]) if not isinstance(d[k], np.ndarray) else d[k] for k in keys
    ]
    grids = np.meshgrid(*arrays, indexing="ij")
    cols = {k: g.ravel() for k, g in zip(keys, grids)}
    return pl.DataFrame(cols)


def _coerce_schema(grid: pl.DataFrame, src: pl.DataFrame) -> pl.DataFrame:
    """Cast each grid column to the matching dtype in ``src`` (factor/string
    columns need to come back as strings, numeric stays numeric). Mirrors
    the schema-restoring loop in :meth:`gam.vis`.
    """
    out = grid
    for name in out.columns:
        if name in src.columns and src[name].dtype != out[name].dtype:
            out = out.with_columns(out[name].cast(src[name].dtype))
    return out


def _plot_axis_grid(data, lim, n):
    """One axis of a plot.gam evaluation grid: ``seq(min,max,length=n)`` over
    the data, or over ``lim`` when the user supplied one (plots.r:966-969)."""
    lo, hi = (np.nanmin(data), np.nanmax(data)) if lim is None else (lim[0], lim[1])
    return np.linspace(lo, hi, n)


def _resolve_sim_rng(rng):
    """Resolve :meth:`gam.get_difference`'s ``rng`` to an object exposing
    ``multivariate_normal(mean, cov, size)`` for the simultaneous-CI draws.
    """
    from ..R.rng import RGenerator, RMersenneTwister

    if rng is None:
        from ..R import distributions as _dist

        return RGenerator(_dist._r_rng())
    if isinstance(rng, (int, np.integer)):
        return RGenerator(int(rng))
    if isinstance(rng, RMersenneTwister):
        return RGenerator(rng)
    return rng


def _format_difference_summary(
    *, comp, cond, su, cancelled, rm_ranef, sim_ci, f
) -> str:
    """Itsadug-style ``print.summary`` text for :meth:`gam.get_difference`."""
    lines = ["Summary:"]
    for k, v in comp.items():
        lines.append(f"\t* {k} : factor; set to the value(s): {v[0]}, {v[1]}.")
    for k, v in cond.items():
        if hasattr(v, "__len__") and not isinstance(v, str) and len(v) > 1:
            lo, hi = float(np.min(v)), float(np.max(v))
            lines.append(
                f"\t* {k} : numeric; range from {lo:.6g} to {hi:.6g} (length {len(v)})."
            )
        else:
            lines.append(f"\t* {k} : set to {v}.")
    for k, v in su.items():
        if k in comp or k in cond:
            continue
        lines.append(f"\t* {k} : held at typical value {v}.")
    if rm_ranef not in (None, False):
        if cancelled:
            lines.append(
                "\tNOTE: The following random effects columns are canceled: "
                f"{', '.join(cancelled)}."
            )
        else:
            lines.append("\tNOTE: No random effects in the model to cancel.")
    if sim_ci:
        pct = 100.0 * (1.0 - round(2.0 * (1.0 - float(_nmath.pnorm5(f))), 2))
        lines.append(f"\tSimultaneous {pct:.0f}%-CI used.")
    return "\n".join(lines)


def _find_difference(
    mean: np.ndarray, se: np.ndarray, x_vals: np.ndarray | None = None, f: float = 1.0
) -> dict | None:
    """Return contiguous regions where ``[mean − f·se, mean + f·se]`` excludes 0
    — direct port of itsadug's ``find_difference``.
    """
    if mean.shape != se.shape:
        raise ValueError("mean and se must have the same shape")
    ub = mean + f * se
    lb = mean - f * se
    sig = ~((ub >= 0) & (lb <= 0))
    n = np.where(sig)[0]
    if n.size == 0:
        return None
    diffs = np.diff(n)
    starts_idx = np.concatenate(([0], np.where(diffs > 1)[0] + 1))
    ends_idx = np.concatenate((np.where(diffs > 1)[0], [n.size - 1]))
    starts = n[starts_idx]
    ends = n[ends_idx]
    if x_vals is not None and len(x_vals) == len(mean):
        return {
            "start": np.asarray(x_vals)[starts].tolist(),
            "end": np.asarray(x_vals)[ends].tolist(),
            "x_vals": True,
        }
    return {
        "start": starts.tolist(),
        "end": ends.tolist(),
        "x_vals": False,
    }


class DiffResult:
    """Output of :meth:`gam.get_difference` — the numerical table behind a
    :meth:`gam.plot_diff` plot.

    Attributes
    ----------
    xvar : str | None
        Name of the x-axis covariate when this result came from
        :meth:`plot_diff`. ``None`` if the result was produced via
        :meth:`get_difference` directly (use ``grid`` to find the
        varying axis).
    grid : pl.DataFrame
        The condition grid, one row per evaluated point. Comp predictors
        are dropped (they're logged in ``levels``); cond predictors and
        held-at-typical-value predictors stay.
    difference : (n_grid,) ndarray
        Link-scale predicted difference ``(X1 − X2) β̂``. Length matches
        ``grid.height``.
    f : float | None
        SE multiplier used for the pointwise CI (``None`` if ``se=False``).
    ci : (n_grid,) ndarray | None
        Pointwise CI half-width: ``f · √diag((X1−X2) Vp (X1−X2)ᵀ)``.
    sim_ci : (n_grid,) ndarray | None
        Simultaneous CI half-width (Wood 2017 §6.10) when ``sim_ci=True``;
        else ``None``. Built from ``self.Vc`` (the unconditional cov).
    crit : float | None
        The simultaneous critical value (empirical quantile of the max
        absolute standardized deviation).
    comp_label : str
        Human-readable comparison label (e.g. ``"Group=('A', 'B')"``).
    levels : (str, str)
        ``(first, second)`` from the comp dict, joined across multi-key
        comp by '.'.
    rm_ranef_cancelled : list[str]
        Smooth labels whose columns were zeroed.
    """

    __slots__ = (
        "ci",
        "comp_label",
        "crit",
        "difference",
        "f",
        "grid",
        "levels",
        "rm_ranef_cancelled",
        "sim_ci",
        "xvar",
    )

    def __init__(
        self,
        *,
        xvar,
        grid,
        difference,
        f,
        ci,
        sim_ci,
        crit,
        comp_label,
        levels,
        rm_ranef_cancelled,
    ):
        self.xvar = xvar
        self.grid = grid
        self.difference = difference
        self.f = f
        self.ci = ci
        self.sim_ci = sim_ci
        self.crit = crit
        self.comp_label = comp_label
        self.levels = levels
        self.rm_ranef_cancelled = rm_ranef_cancelled

    def __repr__(self) -> str:
        return (
            f"DiffResult(comp={self.comp_label}, n_grid={len(self.difference)}, "
            f"diff range=[{np.min(self.difference):.4g}, "
            f"{np.max(self.difference):.4g}], "
            f"sim_ci={'yes' if self.sim_ci is not None else 'no'})"
        )

    def regions(self, use_sim_ci: bool = False) -> list[tuple]:
        """Return a list of ``(start, end)`` x-windows where the CI
        excludes 0 — wraps :func:`_find_difference` and returns x-units
        when ``xvar`` is known, grid indices otherwise.
        """
        band = self.sim_ci if use_sim_ci else self.ci
        if band is None:
            return []
        x = None
        if self.xvar is not None and self.xvar in self.grid.columns:
            x = np.asarray(self.grid[self.xvar].to_numpy(), dtype=float)
        out = _find_difference(self.difference, band, x_vals=x, f=1.0)
        if out is None:
            return []
        return list(zip(out["start"], out["end"]))

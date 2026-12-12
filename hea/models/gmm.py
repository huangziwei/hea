"""Generalized mixed models (``gmm``) — lme4's ``lmer`` + ``glmer`` under one class.

Gaussian-identity fits take the LMM path (``lmer``: profiled deviance, REML/ML);
any other family takes the GLMM path (``glmer``: Laplace approximation). The
public entry dispatches on ``family`` internally — the ``gmm`` name reflects
that it spans both, and is the long-term home for general families too.

Built on hea.formula's ``parse → expand → materialize / materialize_bars``
pipeline. The fixed-effect side comes from ``materialize`` (R-canonical
column names). The random-effect side comes from ``materialize_bars``,
which returns ``Z``, an integer ``Λᵀ`` template, and an initial ``θ``.

We optimize the ML or REML profiled deviance over ``θ`` using L-BFGS-B
(diagonal entries of ``Λ`` constrained to be ≥ 0 for identifiability),
then recover ``β̂``, ``σ̂``, ``SE(β̂)``, and the per-bar variance components
at the optimum.

References
----------
Bates, Mächler, Bolker, Walker (2015), "Fitting Linear Mixed-Effects
Models Using lme4", J. Stat. Software 67(1), §5 ("Profiled Deviance").
"""

from __future__ import annotations

import itertools
import math
import platform
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.linalg import solve_triangular
from scipy.sparse import csc_array, csr_array, eye_array, issparse

from .. import family as _family_mod
from .._csparse import cs_qr as _cs_qr_twin
from .._dispatch import rs_fn
from .._libm import c_div, c_log, c_sqrt
from .._rcall import call_arg_names as _call_arg_names
from .._rfma import _rfma, _rfma_csr_dense, _rfma_csr_spgemm, _rfma_vec
from .._rformat import (
    NA_REAL,
    r_as_character,
    r_as_character_double,
    r_cat,
    r_deparse_scalar,
    r_dput_call,
    r_format_num,
    r_is_valid_name,
    r_make_names,
    r_print_matrix,
    r_print_string_matrix,
    r_str,
)
from .._rlinalg import (
    r_chol,
    r_crossprod,
    r_eigen,
    r_eigen_sym,
    r_matprod,
    r_matrix_solve,
    r_matvec,
    r_qr,
    r_qr_R,
    r_solve,
    r_svd,
    r_tcrossprod,
)
from .._rmath1 import r_acos, r_cos, r_exp
from .._rmessage import handling_messages, message
from .._rpow import _r_pow_scalar
from .._rsplines import PolySpline, back_spline, interp_spline, periodic_spline
from .._rsum import r_colsums, r_mean, r_mean_int, r_sum, r_var
from ..family import (
    Family,
    Gaussian,
    _brent_fmin,
    _coerce_response,
    _response_levels,
)
from ..formula import (
    CONTRAST_FN_NAMES,
    Call,
    ExpandedFormula,
    Formula,
    ReTerms,
    _eval_atom,
    _eval_group,
    _eval_lhs_series,
    _factor_sort_key,
    _materialize_re_lhs,
    _re_bar_terms,
    _reorder_terms,
    deparse_lines,
    expand_double_verts,
    materialize,
    materialize_bars,
    prepare_design,
    with_contrasts,
)
from ..formula import parse as _parse_formula
from ..R import nmath as _nmath
from ..R._prcomp import Prcomp, PrcompList
from ..R._shared import match_arg
from ..R.vector import _seq_default_length_out, approxfun
from ..sparse import CholmodError, cho_factor
from . import _merprint
from ._ghrule import fgq_rule
from ._glmer import (
    GlmFamilyCxx,
    agq_deviance,
    make_glmer_pred,
    make_glmer_resp,
    pwrss_update,
    wrk_iter,
)
from ._lmer import _gemm, make_lmer_dev
from .lm import _label_top_n, _lowess, _qq_plot, _resolve_subset, _subset_keep

__all__ = ["Profile", "gmm"]


@dataclass(slots=True)
class _FitInputs:
    """Pre-assembled inputs for :meth:`gmm._fit_from_components`.

    Built by the public formula-based ``gmm()`` constructor, or assembled
    directly by callers that bypass formula parsing (e.g. ``hea.gamm``,
    which composes ``smooth2random`` outputs into a unified design).

    Field naming follows hea conventions: matrix/vector symbols (``X``,
    ``y``, ``Z``, ``theta``) stay as their math names; longer-lived state
    uses snake_case. ``re_terms`` holds the full :class:`ReTerms` from
    :func:`materialize_bars` (carries ``Z``, ``Lambdat`` template, initial
    ``theta``, ``cnms``, ``flist_levels``, ``Gp``).
    """

    X_df: pl.DataFrame
    """Fixed-effects design matrix, columns named by formula expansion."""

    y: np.ndarray
    """Response on the response scale (i.e. before offset subtraction); a
    two-column binomial response is its successes and failures."""

    re_terms: ReTerms
    """Random-effects structure from :func:`materialize_bars`."""

    offset: np.ndarray
    """Per-row offset; zeros if none specified."""

    family: Family
    """GLM family; Gaussian-identity fits the linear mixed model."""

    reml: bool
    """``True`` for REML, ``False`` for ML."""

    weights: np.ndarray | None = None
    """Prior weights (``None`` ≡ unit weights)."""

    y_integer: bool = False
    """The response is an integer or logical column, R's integer storage
    mode, which ``mean`` sums in one pass rather than two."""

    mustart: np.ndarray | None = None
    """Starting μ for GLMM PIRLS."""

    check_response: str | None = None
    """``check.response.not.const``'s level for a GLMM's response module
    (lme4's ``checkResponse``); ``None`` skips the check."""

    etastart: np.ndarray | None = None
    """Starting η for GLMM PIRLS."""

    start: dict | None = None
    """User-supplied starting values for the GLMM outer optimizer. Accepts
    ``None`` (use defaults: θ from ``re_terms.theta``, β from Stage 0's
    converged ``pp.delb``), a numpy array (interpreted as ``θ`` only), or a
    dict with keys ``"theta"``/``"par"`` and ``"beta"``/``"fixef"``. Mirrors
    lme4's ``getStart`` (modular.R:472-533)."""

    nagq0_init_step: bool = True
    """When True (default), run a Stage 0 (θ-only) optimization before the
    full Stage 1 (θ+β) one to warm-start the latter. When False, skip
    Stage 0 and run Stage 1 directly from ``θ₀`` and ``β=0``. Mirrors
    ``glmerControl(nAGQ0initStep=...)``."""

    nAGQ: int = 1
    """Number of adaptive Gauss-Hermite quadrature points per group. Default
    1 ≡ Laplace approximation. ``0`` skips Stage 1 (LMM-style θ-only fit);
    ``>1`` is adaptive Gauss-Hermite quadrature, for a single scalar
    random-effects term."""

    tol_pwrss: float = 1e-7
    """PIRLS convergence tolerance — ``glmerControl(tolPwrss=)``."""

    comp_dev: bool = True
    """``glmerControl(compDev=)``, which ``getME(., "devcomp")`` reports."""

    maxit_pwrss: int = 100
    """PIRLS iteration cap. Mirrors lme4's ``mkGlmerDevfun(maxit=)`` /
    ``mkdevfun(maxit=)`` default of ``100L`` (lmer.R:308, modular.R:798).
    This is **not** a ``glmerControl()`` argument in lme4 (the control
    constructor has no ``maxit``); it lives on the modular devfun interface,
    so ``gmm`` likewise does not expose it through ``control=``."""

    calc_derivs: bool = True
    """When True (default), compute the numerical gradient + Hessian of the
    Stage 1 deviance at the optimum and store on ``m.optinfo$derivs``.
    Mirrors ``glmerControl(calc.derivs=)``."""

    force_calc_derivs: bool = False
    """lmer's ``force.calc.derivs``: the ``calc.derivs`` given to
    ``lmerControl`` (False when unset), which computes the derivatives even
    at a singular fit. glmer passes none."""

    use_last_params: bool = False
    """When True, do NOT restore (β, u) to ``opt$par`` after the Hessian
    pass — leaves the model at whatever state ``deriv12`` happened to
    finish at. Mirrors ``glmerControl(use.last.params=)``."""

    verbose: int = 0
    """Integer verbosity level. ``>0`` enables Nelder-Mead progress prints;
    ``>2`` enables PIRLS iteration prints."""

    opt_ctrl: dict | None = None
    """Optimizer-specific control options. Nelder_Mead keys are recognised
    with lme4's R-flavoured names (``maxfun``, ``XtolRel``, ``FtolAbs``,
    ``FtolRel``, ``MinfMax``, ``verbose``). Mirrors ``glmerControl(optCtrl=)``."""

    optimizer: object = ("bobyqa", "Nelder_Mead")
    """Outer optimizer. **glmer** (Laplace path): a two-stage chain —
    ``glmerControl(optimizer=)`` — where ``optimizer[0]`` runs Stage 0 (θ-only)
    and ``optimizer[1]`` runs Stage 1 (θ+β); each is ``"bobyqa"`` or
    ``"Nelder_Mead"`` (both ported line-for-line from minqa / lme4's
    ``optimizer.cpp``); lme4's glmer default is ``c("bobyqa", "Nelder_Mead")``.
    **lmer** (Gaussian-identity LMM path): a single optimizer *name* string —
    ``lmerControl(optimizer=)`` — one of ``"nloptwrap"`` (lme4's default; NLopt
    LN_BOBYQA), ``"bobyqa"``, or ``"Nelder_Mead"``. A non-string here (the tuple
    default, e.g. a direct construction) is read as the lmer default."""

    check_conv: dict | None = None
    """``(g)lmerControl()$checkConv``: ``check.conv.nobsmax``,
    ``check.conv.nparmax`` and the ``check.conv.grad``, ``.singular`` and
    ``.hess`` action lists that :func:`_check_conv` reads. ``None`` is
    glmerControl's defaults."""

    expanded: ExpandedFormula | None = None
    """The parsed/expanded formula, used by ``predict`` and ``profile``."""

    data: pl.DataFrame | None = None
    """Post-NA-omit row set, in row-aligned order with X/Z/y/offset."""

    dev_fun_only: bool = False
    """When True, build the stage deviance closure and stop before optimizing —
    ``gmm()`` returns the unfitted instance carrying ``m.devfun`` (a
    :class:`_DevFunHandle`) instead of a fitted model. Mirrors
    ``(g)lmer(devFunOnly=TRUE)`` (lmer.R:46 / 151 / 175)."""

    restart_edge: bool = False
    """Post-optimization boundary-gradient restart — ``glmerControl(restart_edge=)``
    (8.12). lme4 default TRUE for lmer, FALSE/unsupported for glmer."""

    boundary_tol: float = 0.0
    """If > 0, after optimizing try pinning near-boundary θ to the bound when it
    lowers the deviance — ``check.boundary`` / ``glmerControl(boundary.tol=)``
    (8.13)."""

    refit: bool = False
    """lme4's ``refit.merMod``: one ``optwrap`` from ``start`` (no
    restart_edge, no check.boundary), then ``checkConv`` with the bounds and
    without the ``nobs``/``npar`` bail-out."""

    refit_pp: dict | None = None
    """``refit.merMod`` for a GLMM: the fitted ``object@pp`` that ``pp$copy()``
    starts from (its θ, ``Xwts``, ``beta0``, ``u0``, ``delb`` and ``delu``),
    and ``tolPwrss``, ``control$tolPwrss`` for the PIRLS run made before the
    deviance function."""


def _sparse_Lt_spec(
    template,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the CSC structure of Λᵀ from the integer template (sparse
    or dense): 0-indexed θ positions in CSC order — lme4's ``Lind`` — with
    the row indices and column pointers, row indices sorted within columns."""
    t = csc_array(template)
    if not t.has_sorted_indices:
        t = t.sorted_indices()
    return (
        (t.data - 1).astype(np.int64),
        t.indices.astype(np.int32),
        t.indptr.astype(np.int32),
    )


def _glmer_pred(X: np.ndarray, Z_sp, re):
    """lme4's ``merPredD`` for a GLMM from the model matrix, ``Z`` and the
    random-effects terms: ``Zt``, ``Lambdat``'s pattern, ``Lind`` and the
    initial ``theta``."""
    lind, lt_i, lt_p = _sparse_Lt_spec(re.Lambdat)
    return make_glmer_pred(X, csc_array(Z_sp).T, lt_p, lt_i, lind, re.theta)


def _as_dense(a) -> np.ndarray:
    """``a`` as a dense float array, whether it is held sparse or dense."""
    return a.toarray() if issparse(a) else np.asarray(a, dtype=float)


_crossprod_dense_rs = rs_fn("crossprod_dense")
_quad_tdiag_rs = rs_fn("quad_tdiag")
_segment_sums_rs = rs_fn("segment_sums_inorder")


def _chm_crossprod(A) -> tuple[np.ndarray, np.ndarray]:
    """Matrix's ``crossprod(<dgCMatrix>)``: ``cholmod_aat`` of ``t(A)``.
    Entry ``(i, j)`` folds the rows ``t`` that store both columns, in
    ascending order: the first product rounded alone (``MULT``), each later
    one a contracted multiply-add (``MULTADD``). Returns the dense values and
    the stored pattern."""
    A = csr_array(A)
    A.sum_duplicates()
    N = A.shape[1]
    if _crossprod_dense_rs is not None:
        return _crossprod_dense_rs(
            N,
            A.indptr.astype(np.int64),
            A.indices.astype(np.int64),
            np.asarray(A.data, dtype=np.float64),
        )
    C = np.zeros((N, N))
    seen = np.zeros((N, N), dtype=bool)
    for t in range(A.shape[0]):
        lo, hi = A.indptr[t], A.indptr[t + 1]
        if lo == hi:
            continue
        idx = A.indices[lo:hi]
        v = A.data[lo:hi]
        ix = np.ix_(idx, idx)
        vi, vj = v[:, None], v[None, :]
        C[ix] = np.where(seen[ix], _rfma_vec(vi, vj, C[ix]), vi * vj)
        seen[ix] = True
    return C, seen


def _quad_tdiag(C, pattern, x) -> np.ndarray:
    """lme4's ``quad.tdiag(M, x)``, ``rowSums(tcrossprod(x, M) * x)``, for a
    sparse ``x`` and the symmetric ``M`` of ``vcov_full`` with its stored
    ``pattern``. CHOLMOD forms ``T = x M`` entry by entry, folding the
    stored ``x[r, k] * M[k, j]`` over ascending ``k`` with contracted
    multiply-adds from zero; Matrix sums ``T * x`` along each row over the
    entries ``x`` stores, in column order from 0.0. Only those entries of
    ``T`` are formed."""
    x = csr_array(x)
    x.sum_duplicates()
    if _quad_tdiag_rs is not None:
        return _quad_tdiag_rs(
            np.ascontiguousarray(C, dtype=np.float64),
            np.ascontiguousarray(pattern, dtype=bool),
            x.indptr.astype(np.int64),
            x.indices.astype(np.int64),
            np.asarray(x.data, dtype=np.float64),
        )
    counts = np.diff(x.indptr)
    out = np.zeros(x.shape[0])
    for s in np.unique(counts):
        if s == 0:
            continue
        rows = np.flatnonzero(counts == s)
        pos = x.indptr[rows][:, None] + np.arange(s)[None, :]
        cols = x.indices[pos]
        z = x.data[pos]
        T = np.zeros((rows.size, s))
        for b in range(s):
            kb = cols[:, b][:, None]
            T = np.where(
                pattern[kb, cols], _rfma_vec(z[:, b][:, None], C[kb, cols], T), T
            )
        acc = np.zeros(rows.size)
        for a in range(s):
            acc = acc + T[:, a] * z[:, a]
        out[rows] = acc
    return out


def _dense_colsums(x) -> np.ndarray:
    """Matrix's ``colSums(<dgeMatrix>)`` (``dense_colsum``): each column
    added in order from 0.0 in double; a NaN makes the sum NA."""
    x = np.asarray(x, dtype=float)
    s = np.zeros(x.shape[1])
    for i in range(x.shape[0]):
        s = s + x[i]
    s[np.isnan(x).any(axis=0)] = NA_REAL
    return s


def _csparse_colsums(A) -> np.ndarray:
    """Matrix's ``colSums(<dgCMatrix>)`` (``Csparse_colsum``): each
    column's stored entries added in storage order from 0.0 in double; a NaN
    makes the sum NA."""
    A = csc_array(A)
    counts = np.diff(A.indptr)
    if _segment_sums_rs is not None:
        s = np.asarray(
            _segment_sums_rs(
                A.indptr.astype(np.int64), np.asarray(A.data, dtype=np.float64)
            )
        )
        nan_cols = np.repeat(np.arange(A.shape[1]), counts)[np.isnan(A.data)]
        s[nan_cols] = NA_REAL
        return s
    s = np.zeros(A.shape[1])
    for t in range(int(counts.max(initial=0))):
        cols = np.flatnonzero(counts > t)
        s[cols] = s[cols] + A.data[A.indptr[cols] + t]
    nan_cols = np.repeat(np.arange(A.shape[1]), counts)[np.isnan(A.data)]
    s[nan_cols] = NA_REAL
    return s


def _bar_sizes(cnms: dict) -> list[int]:
    """Component count ``c`` per bar (1 for scalar bars, ≥ 2 for vector)."""
    return [len(names) if isinstance(names, list) else 1 for names in cnms.values()]


def _theta_diag_idx(bar_sizes: list[int]) -> list[int]:
    """0-indexed θ positions on the diagonal of any per-level Λᵀ block."""
    diag: list[int] = []
    off = 0
    for c in bar_sizes:
        cum = 0
        for i in range(c):
            diag.append(off + cum)
            cum += c - i
        off += c * (c + 1) // 2
    return diag


def _deriv12(
    fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    delta: float = 1e-4,
    fx: float | None = None,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference gradient + Hessian — port of lme4's ``deriv12``.

    lme4 ships its own central-difference scheme in ``R/deriv.R`` instead
    of using ``numDeriv::hessian`` (Richardson extrapolation); the comment
    at modular.R:664 explicitly notes the choice: "don't use numDeriv —
    cruder but fewer dependencies, no worries". The post-fit
    ``m@optinfo$derivs`` and the Hessian-based ``vcov()`` rely on this
    specific scheme, so for byte-match we port it directly rather than
    swapping in a more sophisticated estimator.

    Bound handling (lower/upper, ``NaN`` ≡ R's ``NA``): when
    ``x[j] + delta`` exceeds ``upper[j]``, the right step shrinks to
    ``upper[j] - x[j]`` and the central-difference formula uses the
    asymmetric step. Symmetric on the lower side. This is the same
    "udelta / ldelta" trick R/deriv.R:38-53 uses for optima at the bound.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 1:
        raise ValueError("x must be nonempty")
    if fx is None:
        fx = float(fn(x))
    fx = float(fx)

    xadd = x + delta
    udelta = np.full(n, delta)
    if upper is not None:
        upper = np.asarray(upper, dtype=float)
        active = ~np.isnan(upper) & (xadd > upper)
        if active.any():
            udelta = np.where(active, upper - x, delta)
            xadd = np.where(active, upper, xadd)

    xsub = x - delta
    ldelta = np.full(n, delta)
    if lower is not None:
        lower = np.asarray(lower, dtype=float)
        active = ~np.isnan(lower) & (xsub < lower)
        if active.any():
            ldelta = np.where(active, x - lower, delta)
            xsub = np.where(active, lower, xsub)

    g = np.empty(n)
    H = np.empty((n, n))
    for j in range(n):
        xj = x.copy()
        xj[j] = xadd[j]
        fadd = float(fn(xj))
        xj = x.copy()
        xj[j] = xsub[j]
        fsub = float(fn(xj))
        udj, ldj = udelta[j], ldelta[j]
        # R's x^2 is x * x (R_POW), not pow().
        H[j, j] = fadd / (udj * udj) - 2.0 * fx / (udj * ldj) + fsub / (ldj * ldj)
        g[j] = (fadd - fsub) / (udj + ldj)
        for i in range(j):
            udi, ldi = udelta[i], ldelta[i]
            x_aa = x.copy()
            x_aa[i] = xadd[i]
            x_aa[j] = xadd[j]
            x_as = x.copy()
            x_as[i] = xadd[i]
            x_as[j] = xsub[j]
            x_sa = x.copy()
            x_sa[i] = xsub[i]
            x_sa[j] = xadd[j]
            x_ss = x.copy()
            x_ss[i] = xsub[i]
            x_ss[j] = xsub[j]
            aa, as_, sa, ss = udi + udj, udi + ldj, ldi + udj, ldi + ldj
            val = (
                float(fn(x_aa)) / (aa * aa)
                - float(fn(x_as)) / (as_ * as_)
                - float(fn(x_sa)) / (sa * sa)
                + float(fn(x_ss)) / (ss * ss)
            )
            H[i, j] = H[j, i] = val
    return g, H


def _lambdat_adjoint_times(Lt: csc_array, u: np.ndarray) -> np.ndarray:
    """``Lambdat.adjoint() * u`` as ``merPredD::b`` forms it: Eigen's
    row-major sparse-times-dense product, per column of ``Lambdat`` the
    contracted ``tmp += v * u[k]`` in stored order from zero, then
    ``res += 1 * tmp`` into the zeroed result."""
    indptr = np.asarray(Lt.indptr)
    indices = np.asarray(Lt.indices)
    data = np.asarray(Lt.data, dtype=float)
    u = np.asarray(u, dtype=float)
    q = Lt.shape[1]
    lens = np.diff(indptr)
    tmp = np.zeros(q)
    for r in range(int(lens.max()) if q else 0):
        cols = np.flatnonzero(lens > r)
        pos = indptr[cols] + r
        tmp[cols] = _rfma_vec(data[pos], u[indices[pos]], tmp[cols])
    return _rfma_vec(1.0, tmp, np.zeros(q))


def _per_bar_relative_cov(theta: np.ndarray, bar_sizes: list[int]) -> list[np.ndarray]:
    """Recover the c×c relative-covariance ``Σ_b = Λ_b Λ_bᵀ`` per bar."""
    blocks: list[np.ndarray] = []
    off = 0
    for c in bar_sizes:
        Lt = np.zeros((c, c))
        iu, ju = np.triu_indices(c)
        Lt[iu, ju] = theta[off : off + iu.size]
        L = Lt.T
        blocks.append(L @ L.T)
        off += c * (c + 1) // 2
    return blocks


def _mk_varcorr(sc: float, rel_blocks: list[np.ndarray], rel_re_covs: bool = True):
    """lme4's ``mkVarCorr`` per term: ``Si = sc * sc * Λ_i Λ_iᵀ`` (``Λ_i
    Λ_iᵀ`` unscaled when not ``rel_re_covs``, as ``VarCorr.merMod`` asks for
    a GLMM), its standard deviations ``sqrt(diag(Si))`` and correlation ``Si
    / sd / rep(sd, each = nc)`` with a unit diagonal (NaN where a standard
    deviation is zero, as R leaves it). Returns ``(S, sd, cor)`` lists."""
    S_out, sd_out, cor_out = [], [], []
    for rel in rel_blocks:
        Si = np.asarray(rel, dtype=float)
        if rel_re_covs:
            Si = (sc * sc) * Si
        sd = np.sqrt(np.diag(Si).copy())
        with np.errstate(invalid="ignore", divide="ignore"):
            cor = Si / sd[:, None] / sd[None, :]
        np.fill_diagonal(cor, 1.0)
        S_out.append(Si)
        sd_out.append(sd)
        cor_out.append(cor)
    return S_out, sd_out, cor_out


def _lme4_family_name(fam) -> str:
    """The family name lme4 sees (``family$family``): glmer.nb's MASS
    ``negative.binomial`` writes ``Negative Binomial(format(round(theta,
    4)))``."""
    if isinstance(fam, _family_mod.nb):
        th = float(fam.get_theta(trans=True)[0])
        return f"Negative Binomial({r_format_num(_nmath.fround_vec([th], 4))[0]})"
    return fam.name


def _has_no_scale(family) -> bool:
    """lme4's ``hasNoScale``: a family without a dispersion parameter, told
    by the first 12 characters of its name. A GLMM's ``useSc`` is its
    negation."""
    return _lme4_family_name(family)[:12] in (
        "poisson",
        "binomial",
        "negative.bin",
        "Negative Bin",
    )


class _GlmResponse:
    """GLMM response state — port of lme4's ``glmResp`` / ``lmerResp``.

    Mirrors the C++ class hierarchy in ``lme4/src/respModule.cpp`` and
    ``respModule.h``: holds the response ``y``, prior weights, offset, and
    the current ``(η, μ)`` plus the working weights / residuals that PIRLS
    reads each iteration.

    The class is used by the non-Gaussian Laplace path; the LMM
    profiled-deviance code does not go through it.

    State (``snake_case`` mirrors of lme4's ``d_*`` members):

    * ``family``: a :class:`hea.family.Family` instance; ``cxx`` its
      :class:`GlmFamilyCxx`, lme4's ``glmFamily``, whose arithmetic every
      method uses.
    * ``y``, ``weights``, ``offset``: arrays of length ``n``. A two-column
      binomial response arrives as the successes and failures and is kept as
      the proportion, its trials folded into ``weights``.
    * ``n``: the binomial trials (lme4's ``d_n``), ones otherwise.
    * ``eta``, ``mu``: current linear predictor and response-scale mean.
    * ``sqrt_x_wt``: ``μ_η · sqrt_r_wt`` — X-side √working weights
      (= lme4's ``d_sqrtXwt``).
    * ``sqrt_r_wt``: ``sqrt(weights / V(μ))`` — residual-side √weights
      (= lme4's ``d_sqrtrwt``).
    * ``wt_res``: ``sqrt_r_wt · (y - μ)`` — current weighted residuals.
    * ``wrss``: ``||wt_res||²``.
    * ``log_det_weights``: ``Σ log w[w>0]`` — used by lmer Laplace
      criterion to absorb the prior-weight Jacobian.

    Method shapes follow lme4 but with Pythonic names:

    Mutators (refresh dependent fields in lock-step):

    * :meth:`update_mu`: set ``η = offset + γ``, refresh ``μ`` and ``wrss``.
    * :meth:`update_weights`: refresh ``sqrt_r_wt``, ``sqrt_x_wt``, ``wrss``.
    * :meth:`update_wrss`: refresh ``wt_res`` and ``wrss``.

    Pure-compute (read state, no mutation):

    * :meth:`sqrt_wrk_wt`, :meth:`wrk_resids`, :meth:`wrk_resp`,
      :meth:`wt_wrk_resp` — PIRLS pieces.
    * :meth:`deviance_residuals`, :meth:`deviance`, :meth:`aic` — family-
      driven evaluators.
    * :meth:`laplace` — the Laplace approximation
      ``ldL2 + ||u||² + aic`` (``glmResp::Laplace``).
    """

    __slots__ = ("_k", "family", "log_det_weights")

    def __init__(
        self,
        family: Family,
        y: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        mustart: np.ndarray | None = None,
        etastart: np.ndarray | None = None,
        backend: str | None = None,
    ):
        y = np.asarray(y, dtype=float)
        n = len(y)
        # mkRespMod (utilities.R:160-245): the response, offset and weights
        # checks, then family$initialize in the module's environment, whose
        # y, weights and n the module keeps; a user mustart_update then
        # replaces its mustart.
        if not np.all(np.isfinite(y)):
            raise ValueError("NA/NaN/Inf in 'y'")

        if offset is None:
            offset = np.zeros(n)
        else:
            offset = np.asarray(offset, dtype=float)
            if offset.shape != (n,):
                raise ValueError("length(offset) == N is not TRUE")

        if weights is None:
            weights = np.ones(n)
        else:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (n,):
                raise ValueError("length(weights) == n is not TRUE")
            if not np.all(weights >= 0):
                raise ValueError("all(weights >= 0) is not TRUE")

        if y.ndim == 2:
            # binomInitialize's two-column branch (family.R): successes and
            # failures become the proportion of n = y1 + y2 trials, 0 where
            # n is 0, and the prior weights are multiplied by n.
            if np.any(np.abs(y - np.rint(y)) > 1e-3):
                warnings.warn("non-integer counts in a binomial glm!", stacklevel=2)
            trials = y[:, 0] + y[:, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                y = y[:, 0] / trials
            y = family.initialize_y(y, weights, trials)
            weights = weights * trials
            mu_init = family.initialize(y, weights, n=trials)
        else:
            trials = np.ones(n)
            y = family.initialize_y(y, weights)
            mu_init = family.initialize(y, weights)
        mustart = (
            mu_init if mustart is None else np.asarray(mustart, dtype=float).copy()
        )

        # updateMu (utilities.R:257) takes etastart, else linkfun(mustart),
        # as the offset-free predictor and adds the offset to it.
        if etastart is not None:
            initial_gamma = np.asarray(etastart, dtype=float).copy()
        else:
            initial_gamma = family.link.link(mustart)

        good = weights > 0
        log_det_weights = float(np.sum(np.log(weights[good]))) if np.any(good) else 0.0

        self.family = family
        self.log_det_weights = log_det_weights
        self._k = make_glmer_resp(
            _glm_family_cxx(family), y, weights, offset, trials, backend=backend
        )
        self._k.update_mu(initial_gamma)

    @property
    def y(self) -> np.ndarray:
        return self._k.y

    @property
    def weights(self) -> np.ndarray:
        return self._k.weights

    @weights.setter
    def weights(self, value) -> None:
        self._k.weights = np.ascontiguousarray(value, dtype=float)

    @property
    def n(self) -> np.ndarray:
        return self._k.n

    @property
    def offset(self) -> np.ndarray:
        return self._k.offset

    @offset.setter
    def offset(self, value) -> None:
        self._k.offset = np.ascontiguousarray(value, dtype=float)

    @property
    def eta(self) -> np.ndarray:
        return self._k.eta

    @property
    def mu(self) -> np.ndarray:
        return self._k.mu

    @property
    def sqrt_x_wt(self) -> np.ndarray:
        return self._k.sqrtxwt

    @property
    def sqrt_r_wt(self) -> np.ndarray:
        return self._k.sqrtrwt

    @property
    def wt_res(self) -> np.ndarray:
        return self._k.wtres

    @property
    def wrss(self) -> float:
        return self._k.wrss

    def update_mu(self, gamma: np.ndarray) -> float:
        """``glmResp::updateMu``: ``eta = offset + gamma``, ``mu`` the C++
        family's ``linkInv(eta)``, then ``updateWrss``."""
        return self._k.update_mu(np.ascontiguousarray(gamma, dtype=float))

    def update_wrss(self) -> float:
        """``lmResp::updateWrss``: ``wtres = sqrtrwt * (y - mu)`` and its
        squared norm."""
        return self._k.update_wrss()

    def update_weights(self) -> float:
        """``glmResp::updateWts``: ``sqrtrwt = sqrt(weights / variance(mu))``,
        ``sqrtXwt = muEta(eta) * sqrtrwt``, then ``updateWrss``."""
        return self._k.update_wts()

    def sqrt_wrk_wt(self) -> np.ndarray:
        """``glmResp::sqrtWrkWt``: ``muEta * sqrt(weights / variance)`` at
        the current ``mu``, whatever the stored weights are."""
        return self._k.sqrt_wrk_wt()

    def wrk_resids(self) -> np.ndarray:
        """``glmResp::wrkResids``: ``(y - mu) / muEta``."""
        return self._k.wrk_resids()

    def wrk_resp(self) -> np.ndarray:
        """``glmResp::wrkResp``: ``(eta - offset) + wrkResids``."""
        return self._k.wrk_resp()

    def wt_wrk_resp(self) -> np.ndarray:
        """``glmResp::wtWrkResp``: ``wrkResp * sqrtWrkWt``."""
        return self._k.wt_wrk_resp()

    def deviance_residuals(self) -> np.ndarray:
        """``glmResp::devResid``."""
        return self._k.dev_resid()

    def deviance(self) -> float:
        """``glmResp::resDev``: the deviance residuals summed in order."""
        return self._k.res_dev()

    def aic(self) -> float:
        """``glmResp::aic``: the family's ``aic(y, n, mu, weights,
        resDev())``, ``n`` the binomial trials."""
        return self._k.aic()

    def laplace(
        self, log_det_l_sq: float, log_det_rx_sq: float, sqr_len_u: float
    ) -> float:
        """``glmResp::Laplace``: ``ldL2 + sqrL + aic()``; ``ldRX2`` is not
        part of it."""
        return self._k.laplace(log_det_l_sq, log_det_rx_sq, sqr_len_u)


def _glm_family_cxx(family) -> GlmFamilyCxx:
    """lme4's ``glmFamily`` for ``family``: named as lme4 sees it, with the
    negative binomial's ``theta``."""
    name = _lme4_family_name(family)
    theta = None
    if name.startswith("Negative Binomial("):
        if isinstance(family, _family_mod.nb):
            theta = float(family.get_theta(trans=True)[0])
        else:
            theta = float(family._th)
    return GlmFamilyCxx(family, theta, name)


def _internal_glmer_wrk_iter(pred, resp: _GlmResponse, *, u_only: bool) -> float:
    """``internal_glmerWrkIter``: one PIRLS step; returns ``resDev +
    sqrL(1)``."""
    return wrk_iter(pred, resp._k, u_only)


def _eigen_min_coeff(v) -> float:
    """Eigen's ``minCoeff()``: ``std::min`` folded left to right, so the
    first coefficient seeds it and a later NaN is passed over."""
    vals = np.asarray(v, dtype=float).tolist()
    r = vals[0]
    for t in vals[1:]:
        r = min(r, t)
    return r


def _eigen_max_coeff(v) -> float:
    """Eigen's ``maxCoeff()``: ``std::max`` folded left to right."""
    vals = np.asarray(v, dtype=float).tolist()
    r = vals[0]
    for t in vals[1:]:
        r = max(r, t)
    return r


def _pwrss_deltas_text(pred) -> str:
    """``pwrssUpdate``'s ``; delu_min: … ; delb_max: …`` trace suffix."""
    return (
        f"; delu_min: {_cxx_num(_eigen_min_coeff(pred.delu))}"
        f"; delu_max: {_cxx_num(_eigen_max_coeff(pred.delu))}"
        f"; delb_min: {_cxx_num(_eigen_min_coeff(pred.delb))}"
        f"; delb_max: {_cxx_num(_eigen_max_coeff(pred.delb))}"
    )


def _pwrss_update(
    pred,
    resp: _GlmResponse,
    *,
    u_only: bool,
    tol: float = 1e-7,
    maxit: int = 100,
    verbose: int = 0,
) -> float:
    """``pwrssUpdate``; returns the last penalized deviance.

    ``verbose > 2`` writes the C++'s trace to stdout: each step's number,
    then its penalized deviance and the extremes of ``delu`` and ``delb``;
    ``verbose > 10`` adds each step-halving."""
    trace = None
    if verbose > 2:
        moreverb = verbose > 10

        def trace(event, i, pdev):
            if event == "begin":
                sys.stdout.write(f"*** pwrssUpdate step {i}\n")
            elif event == "step":
                sys.stdout.write(f"pdev={_cxx_num(pdev)}{_pwrss_deltas_text(pred)}\n")
            elif event == "enter_halving":
                sys.stdout.write("\npwrssUpdate: Entering step halving loop\n")
            elif moreverb:
                sys.stdout.write(
                    f"step-halving iteration {i}:  pdev={_cxx_num(pdev)}"
                    f"{_pwrss_deltas_text(pred)}\n"
                )

    return pwrss_update(pred, resp._k, u_only, tol, maxit, trace)


def _r_glmer_pwrss_update(
    pred, resp: _GlmResponse, *, u_only: bool, tol: float, verbose: int = 0
) -> float:
    """``glmerPwrssUpdate``'s ``compDev = FALSE`` branch: ``RglmerWrkIter``
    (one :func:`_internal_glmer_wrk_iter` step) until the relative change in
    the penalized deviance is below ``tol``, with no step-halving and no
    iteration limit, stopping on an NA or on a rise; returns
    ``resp$Laplace(pp$ldL2(), 0, pp$sqrL(1))``. The caller's ``u_only`` is
    the branch's ``nrow(GQmat) == 0``: u alone for ``GHrule(0)``, u and β
    for any other rule. ``verbose > 2`` writes ``cat(i, ": ", pdev)`` per
    step."""
    oldpdev = float(np.finfo(float).max)
    i = 0.0
    while True:
        pdev = _internal_glmer_wrk_iter(pred, resp, u_only=u_only)
        if verbose > 2:
            sys.stdout.write(r_cat(i, ": ", pdev, "\n", sep=""))
        if math.isnan(pdev):
            raise RuntimeError("encountered NA in PWRSS update")
        rel = abs(c_div(oldpdev - pdev, pdev))
        if math.isnan(rel):
            raise ValueError("missing value where TRUE/FALSE needed")
        if rel < tol:
            break
        if pdev > oldpdev:
            raise RuntimeError("PIRLS update failed")
        oldpdev = pdev
        i += 1.0
    return resp.laplace(pred.log_det_l_sq, 0.0, pred.sqr_l_u(1.0))


class _DevFunHandle:
    """Callable deviance-function handle returned by ``gmm(..., devFunOnly=True)``
    — lme4's diagnostic entry point (``mkdevfun`` / ``(g)lmer(devFunOnly=TRUE)``).

    Call it with a parameter vector to evaluate ``-2 log L``: the profiled
    REML/ML deviance for LMMs, the Laplace/AGQ deviance for GLMMs. ``par_names``
    /``lower``/``upper`` describe the parameter vector — ``θ`` for the lmer and
    glmer-``nAGQ=0`` closures, ``[θ, β]`` for the glmer ``nAGQ>0`` Stage-1
    closure.
    """

    def __init__(self, fn, par_names, lower, upper):
        self._fn = fn
        self.par_names = list(par_names)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

    def __call__(self, par) -> float:
        return float(self._fn(np.asarray(par, dtype=float)))

    def __repr__(self) -> str:
        return f"_DevFunHandle(npar={len(self.par_names)}, par_names={self.par_names})"


def _agq_args(re, n_agq: int) -> dict:
    """``glmer``'s and ``updateGlmerDevfun``'s set-up for ``nAGQ > 1``: the
    model must have one grouping factor and its first term one column. The
    Gauss-Hermite rule and the 0-based level of each observation in that
    factor (``reTrms$flist[[1]]``), as ``glmerAGQ`` takes them."""
    if len(re.flist_names) != 1 or _bar_sizes(re.cnms)[0] != 1:
        raise ValueError(
            "nAGQ > 1 is only available for models with a single, "
            "scalar random-effects term"
        )
    fac = np.asarray(re.flist_codes[re.flist_names[0]], dtype=np.intp)
    return {"gqmat": _gh_rule(n_agq), "fac": fac}


def _gh_rule(ord: int) -> np.ndarray:
    """lme4's ``GHrule(ord)``: the rule ``fgq_rules[[ord]]`` lme4 ships,
    columns ``z``, ``w`` and ``ldnorm = dnorm(z, log = TRUE)``."""
    ord = int(ord)
    if ord < 0 or ord > 100:
        raise ValueError(f"GH rule order must be in [0, 100]; got {ord}")
    if ord == 0:
        return np.zeros((0, 3))
    z, w = fgq_rule(ord)
    return np.column_stack([z, w, _nmath.dnorm5_vec(z, 0.0, 1.0, True)])


def _glmm_devfun_factory(
    pred,
    resp: _GlmResponse,
    *,
    nagq: int,
    tol_pwrss: float = 1e-7,
    maxit_pwrss: int = 100,
    verbose: int = 0,
    gqmat: np.ndarray | None = None,
    fac: np.ndarray | None = None,
    comp_dev: bool = True,
) -> Callable[[np.ndarray], float]:
    """The deviance function of one glmer stage: ``mkdevfun``'s GLMM branch.

    ``nagq == 0`` gives a function of θ: ``updateMu(lp0)``, ``setTheta``,
    ``glmerLaplace`` over u and β, ``updateWts``. ``nagq > 0`` gives a
    function of (θ, β): the offset reset to ``baseOffset``, ``updateMu(lp0)``,
    ``setTheta``, the offset ``baseOffset + X %*% β``, then ``glmerLaplace``
    over u (``nrow(GHrule(1))`` is 1) or, for ``nagq > 1``, ``glmerAGQ``, and
    ``updateWts``. With ``comp_dev`` False (``compDev = FALSE``) every stage
    runs :func:`_r_glmer_pwrss_update` instead, over u alone for
    ``nagq == 0`` and over u and β otherwise, and returns its Laplace
    deviance for any ``nagq``. ``lp0`` and ``baseOffset`` are taken here,
    from the state the caller's first PIRLS left (``mkGlmerDevfun``,
    ``updateGlmerDevfun``).
    """
    if nagq < 0:
        raise ValueError(f"nagq must be >= 0, got {nagq}")
    lp0 = pred.lin_pred(1.0).copy()

    def laplace(u_only: bool) -> float:
        _pwrss_update(
            pred, resp, u_only=u_only, tol=tol_pwrss, maxit=maxit_pwrss, verbose=verbose
        )
        return resp.laplace(pred.log_det_l_sq, pred.log_det_rx_sq, pred.sqr_l_u(1.0))

    if nagq == 0:

        def devfun_theta(theta: np.ndarray) -> float:
            resp.update_mu(lp0)
            pred.set_theta(np.asarray(theta, dtype=float))
            p = (
                laplace(False)
                if comp_dev
                else _r_glmer_pwrss_update(
                    pred, resp, u_only=True, tol=tol_pwrss, verbose=verbose
                )
            )
            resp.update_weights()
            return p

        return devfun_theta

    base_offset = resp.offset.copy()
    n_theta = len(pred.theta)
    if nagq > 1 and (gqmat is None or fac is None):
        raise ValueError("nagq > 1 requires gqmat and fac")

    def devfun_theta_beta(par: np.ndarray) -> float:
        par = np.asarray(par, dtype=float)
        resp.offset = base_offset.copy()
        resp.update_mu(lp0)
        pred.set_theta(par[:n_theta])
        spars = par[n_theta:]
        resp.offset = (
            base_offset.copy()
            if spars.size == 0
            else base_offset + r_matvec(pred.X, spars)
        )
        if not comp_dev:
            p = _r_glmer_pwrss_update(
                pred, resp, u_only=False, tol=tol_pwrss, verbose=verbose
            )
        elif nagq > 1:
            if fac.size != resp.mu.size:
                raise ValueError("size of fac must match dimension of response vector")
            _pwrss_update(
                pred,
                resp,
                u_only=True,
                tol=tol_pwrss,
                maxit=maxit_pwrss,
                verbose=verbose,
            )
            p = agq_deviance(pred, resp._k, gqmat, fac)
        else:
            p = laplace(True)
        resp.update_weights()
        return p

    return devfun_theta_beta


def _min2(a, b):
    """``MIN2`` of NLopt's ``bobyqa.c``: ``a <= b ? a : b``. The first argument
    wins ties, as with Python's ``min``; unlike ``min``, a NaN in either
    argument returns the second."""
    if a <= b:
        return a
    return b


def _max2(a, b):
    """``MAX2`` of NLopt's ``bobyqa.c``: ``a >= b ? a : b``."""
    if a >= b:
        return a
    return b


def _minnm(a, b):
    """``DMIN1`` as R's arm64 build of minqa compiles it, ``fminnm``: a NaN
    loses to a number, and -0 is below +0."""
    if math.isnan(a):
        return b
    if math.isnan(b) or a < b or (a == b and math.copysign(1.0, a) < 0.0):
        return a
    return b


def _maxnm(a, b):
    """``DMAX1`` as R's arm64 build of minqa compiles it, ``fmaxnm``."""
    if math.isnan(a):
        return b
    if math.isnan(b) or a > b or (a == b and math.copysign(1.0, a) > 0.0):
        return a
    return b


# R's arm64 build of minqa contracts multiply-adds and compiles DMIN1/DMAX1 to
# fminnm/fmaxnm; the BOBYQA routines take that arithmetic when ``rb``.
_R_ARM64 = platform.machine().lower() in ("arm64", "aarch64")


def _fma2(a, b, c):
    """``a*b + c`` rounded twice. The BOBYQA routines take ``fma`` as this or
    as ``_rfma`` (one rounding on arm64, where R's build of minqa contracts
    the statements written with it; without ``math.fma``, before Python
    3.13, the twin rounds twice there too)."""
    return a * b + c


# NLopt's ``nlopt_result`` codes (nlopt.h).
_NLOPT_ROUNDOFF_LIMITED = -4
_NLOPT_INVALID_ARGS = -2
_NLOPT_SUCCESS = 1
_NLOPT_MINF_MAX_REACHED = 2
_NLOPT_FTOL_REACHED = 3
_NLOPT_XTOL_REACHED = 4
_NLOPT_MAXEVAL_REACHED = 5
_NLOPT_MAXTIME_REACHED = 6


def _bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w, rb=False):
    """Update BMAT and ZMAT for the new KNEW-th interpolation point. ``rb``
    fuses minqa's contracted statements (see :func:`_fma2`)."""
    fma = _rfma if rb else _fma2
    mx = _maxnm if rb else _max2
    ONE = 1.0
    ZERO = 0.0
    nptm = npt - n - 1
    ztest = ZERO
    for k in range(1, npt + 1):
        for j in range(1, nptm + 1):
            ztest = mx(ztest, abs(zmat[k, j]))
    ztest = 1.0e-20 * ztest
    jl = 1  # noqa: F841 — kept for fidelity with the F77 source
    for j in range(2, nptm + 1):
        if abs(zmat[knew, j]) > ztest:
            temp = np.sqrt(
                fma(zmat[knew, 1], zmat[knew, 1], zmat[knew, j] * zmat[knew, j])
            )
            tempa = zmat[knew, 1] / temp
            tempb = zmat[knew, j] / temp
            for i in range(1, npt + 1):
                temp = fma(tempa, zmat[i, 1], tempb * zmat[i, j])
                zmat[i, j] = fma(tempa, zmat[i, j], -(tempb * zmat[i, 1]))
                zmat[i, 1] = temp
        zmat[knew, j] = ZERO
    for i in range(1, npt + 1):
        w[i] = zmat[knew, 1] * zmat[i, 1]
    alpha = w[knew]
    tau = vlag[knew]
    vlag[knew] = vlag[knew] - ONE
    temp = np.sqrt(denom)
    tempb = zmat[knew, 1] / temp
    tempa = tau / temp
    for i in range(1, npt + 1):
        zmat[i, 1] = fma(tempa, zmat[i, 1], -(tempb * vlag[i]))
    for j in range(1, n + 1):
        jp = npt + j
        w[jp] = bmat[knew, j]
        tempa = fma(alpha, vlag[jp], -(tau * w[jp])) / denom
        tempb = fma(-beta, w[jp], -(tau * vlag[jp])) / denom
        for i in range(1, jp + 1):
            bmat[i, j] = fma(tempb, w[i], fma(tempa, vlag[i], bmat[i, j]))
            if i > npt:
                bmat[jp, i - npt] = bmat[i, j]


def _bobyqa_prelim(
    calfun,
    n,
    npt,
    x,
    xl,
    xu,
    rhobeg,
    maxfun,
    xbase,
    xpt,
    fval,
    gopt,
    hq,
    pq,
    bmat,
    zmat,
    ndim,
    sl,
    su,
    stop=None,
):
    """Initialize XBASE, XPT, FVAL, GOPT, HQ, PQ, BMAT, ZMAT. Port of
    ``prelim.f``; with ``stop`` (an :class:`_NloptStopInfo`) NLopt's
    ``prelim_``, which checks its stops after each evaluation. Returns
    ``(nf, kopt, rc)``, ``rc`` an NLopt result code."""
    rb = stop is None and _R_ARM64
    fma = _rfma if rb else _fma2
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    HALF = 0.5
    ONE = 1.0
    TWO = 2.0
    ZERO = 0.0
    rhosq = rhobeg * rhobeg
    recip = ONE / rhosq
    np_ = n + 1
    for j in range(1, n + 1):
        xbase[j] = x[j]
        for k in range(1, npt + 1):
            xpt[k, j] = ZERO
        for i in range(1, ndim + 1):
            bmat[i, j] = ZERO
    for ih in range(1, (n * np_) // 2 + 1):
        hq[ih] = ZERO
    for k in range(1, npt + 1):
        pq[k] = ZERO
        for j in range(1, npt - np_ + 1):
            zmat[k, j] = ZERO
    nf = 0
    fbeg = 0.0
    stepa = 0.0
    stepb = 0.0
    ipt = 0
    jpt = 0
    kopt = 1
    while True:  # outer loop: GOTO 50
        nfm = nf
        nfx = nf - n
        nf = nf + 1
        if nfm <= 2 * n:
            if 1 <= nfm <= n:
                stepa = rhobeg
                if su[nfm] == ZERO:
                    stepa = -stepa
                xpt[nf, nfm] = stepa
            elif nfm > n:
                stepa = xpt[nf - n, nfx]
                stepb = -rhobeg
                if sl[nfx] == ZERO:
                    stepb = mn(TWO * rhobeg, su[nfx])
                if su[nfx] == ZERO:
                    stepb = mx(-TWO * rhobeg, sl[nfx])
                xpt[nf, nfx] = stepb
        else:
            itemp = (nfm - np_) // n
            jpt = nfm - itemp * n - n
            ipt = jpt + itemp
            if ipt > n:
                itemp = jpt
                jpt = ipt - n
                ipt = itemp
            xpt[nf, ipt] = xpt[ipt + 1, ipt]
            xpt[nf, jpt] = xpt[jpt + 1, jpt]
        for j in range(1, n + 1):
            x[j] = mn(mx(xl[j], xbase[j] + xpt[nf, j]), xu[j])
            if xpt[nf, j] == sl[j]:
                x[j] = xl[j]
            if xpt[nf, j] == su[j]:
                x[j] = xu[j]
        f = calfun(x[1 : n + 1])
        fval[nf] = f
        if nf == 1:
            fbeg = f
            kopt = 1
        elif f < fval[kopt]:
            kopt = nf
        if nf <= 2 * n + 1:
            if 2 <= nf <= n + 1:
                gopt[nfm] = (f - fbeg) / stepa
                if npt < nf + n:
                    bmat[1, nfm] = -ONE / stepa
                    bmat[nf, nfm] = ONE / stepa
                    bmat[npt + nfm, nfm] = -HALF * rhosq
            elif nf >= n + 2:
                ih = (nfx * (nfx + 1)) // 2
                temp = (f - fbeg) / stepb
                diff = stepb - stepa
                hq[ih] = TWO * (temp - gopt[nfx]) / diff
                gopt[nfx] = fma(gopt[nfx], stepb, -(temp * stepa)) / diff
                if stepa * stepb < ZERO and f < fval[nf - n]:
                    fval[nf] = fval[nf - n]
                    fval[nf - n] = f
                    if kopt == nf:
                        kopt = nf - n
                    xpt[nf - n, nfx] = stepb
                    xpt[nf, nfx] = stepa
                bmat[1, nfx] = -(stepa + stepb) / (stepa * stepb)
                bmat[nf, nfx] = -HALF / xpt[nf - n, nfx]
                bmat[nf - n, nfx] = -bmat[1, nfx] - bmat[nf, nfx]
                zmat[1, nfx] = np.sqrt(TWO) / (stepa * stepb)
                zmat[nf, nfx] = np.sqrt(HALF) / rhosq
                zmat[nf - n, nfx] = -zmat[1, nfx] - zmat[nf, nfx]
        else:
            ih = (ipt * (ipt - 1)) // 2 + jpt
            zmat[1, nfx] = recip
            zmat[nf, nfx] = recip
            zmat[ipt + 1, nfx] = -recip
            zmat[jpt + 1, nfx] = -recip
            temp = xpt[nf, ipt] * xpt[nf, jpt]
            hq[ih] = (fbeg - fval[ipt + 1] - fval[jpt + 1] + f) / temp
        if stop is not None:
            if f < stop.minf_max:
                return nf, kopt, _NLOPT_MINF_MAX_REACHED
            if stop.evals(nf):
                return nf, kopt, _NLOPT_MAXEVAL_REACHED
            if stop.time():
                return nf, kopt, _NLOPT_MAXTIME_REACHED
            if nf >= npt:
                break
        elif not (nf < npt and nf < maxfun):
            break
    return nf, kopt, _NLOPT_SUCCESS


def _bobyqa_altmov(
    n,
    npt,
    xpt,
    xopt,
    bmat,
    zmat,
    ndim,
    sl,
    su,
    kopt,
    knew,
    adelt,
    xnew,
    xalt,
    glag,
    hcol,
    w,
    nlopt,
    xbase_n,
    rb=False,
):
    """Compute alternative geometry step. Port of ``altmov.f``; with
    ``nlopt`` NLopt's ``altmov_``, which keeps IBDSAV for the snap of XNEW
    onto the bound its line search stopped at. ``xbase_n`` is XBASE(N), the
    element before XPT in ``bobyqa()``'s workspace, which the C reads when no
    line search gives a positive PREDSQ. ``rb`` fuses minqa's contracted
    statements (see :func:`_fma2`)."""
    fma = _rfma if rb else _fma2
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    HALF = 0.5
    ONE = 1.0
    ZERO = 0.0
    CONST = ONE + np.sqrt(2.0)
    for k in range(1, npt + 1):
        hcol[k] = ZERO
    for j in range(1, npt - n - 1 + 1):
        temp = zmat[knew, j]
        for k in range(1, npt + 1):
            hcol[k] = fma(temp, zmat[k, j], hcol[k])
    alpha = hcol[knew]
    ha = HALF * alpha
    for i in range(1, n + 1):
        glag[i] = bmat[knew, i]
    for k in range(1, npt + 1):
        temp = ZERO
        for j in range(1, n + 1):
            temp = fma(xpt[k, j], xopt[j], temp)
        temp = hcol[k] * temp
        for i in range(1, n + 1):
            glag[i] = fma(temp, xpt[k, i], glag[i])
    presav = ZERO
    ksav = 0
    stpsav = ZERO
    ibdsav = 0
    for k in range(1, npt + 1):
        if k == kopt:
            continue  # GOTO 80 — skip body
        dderiv = ZERO
        distsq = ZERO
        for i in range(1, n + 1):
            temp = xpt[k, i] - xopt[i]
            dderiv = fma(glag[i], temp, dderiv)
            distsq = fma(temp, temp, distsq)
        subd = adelt / np.sqrt(distsq)
        slbd = -subd
        ilbd = 0
        iubd = 0
        sumin = mn(ONE, subd)
        for i in range(1, n + 1):
            temp = xpt[k, i] - xopt[i]
            if temp > ZERO:
                if slbd * temp < sl[i] - xopt[i]:
                    slbd = (sl[i] - xopt[i]) / temp
                    ilbd = -i
                if subd * temp > su[i] - xopt[i]:
                    subd = mx(sumin, (su[i] - xopt[i]) / temp)
                    iubd = i
            elif temp < ZERO:
                if slbd * temp > su[i] - xopt[i]:
                    slbd = (su[i] - xopt[i]) / temp
                    ilbd = i
                if subd * temp < sl[i] - xopt[i]:
                    subd = mx(sumin, (sl[i] - xopt[i]) / temp)
                    iubd = -i
        if k == knew:
            diff = dderiv - ONE
            step = slbd
            vlag_local = slbd * (dderiv - slbd * diff)
            isbd = ilbd
            temp = subd * (dderiv - subd * diff)
            if abs(temp) > abs(vlag_local):
                step = subd
                vlag_local = temp
                isbd = iubd
            tempd = HALF * dderiv
            tempa = tempd - diff * slbd
            tempb = tempd - diff * subd
            if tempa * tempb < ZERO:
                temp = tempd * tempd / diff
                if abs(temp) > abs(vlag_local):
                    step = tempd / diff
                    vlag_local = temp
                    isbd = 0
        else:
            step = slbd
            vlag_local = slbd * (ONE - slbd)
            isbd = ilbd
            temp = subd * (ONE - subd)
            if abs(temp) > abs(vlag_local):
                step = subd
                vlag_local = temp
                isbd = iubd
            if subd > HALF and abs(vlag_local) < 0.25:
                step = HALF
                vlag_local = 0.25
                isbd = 0
            vlag_local = vlag_local * dderiv
        temp = step * (ONE - step) * distsq
        vlagsq = vlag_local * vlag_local
        predsq = vlagsq * fma(ha * temp, temp, vlagsq)
        if predsq > presav:
            presav = predsq
            ksav = k
            stpsav = step
            ibdsav = isbd
    #
    # Construct XNEW. minqa's altmov.f:178 zeroes IBDSAV first, so its two
    # snaps onto the bound never fire; NLopt's altmov_ keeps IBDSAV.
    #
    if not nlopt:
        ibdsav = 0
    for i in range(1, n + 1):
        # KSAV stays 0 when no line gives PREDSQ > 0, and the C then reads
        # XPT(0, I): the element before column I of XPT in bobyqa()'s
        # workspace, which is XBASE(N) for I = 1 and XPT(NPT, I-1) after.
        if ksav > 0:
            xk = xpt[ksav, i]
        elif i == 1:
            xk = xbase_n
        else:
            xk = xpt[npt, i - 1]
        temp = fma(stpsav, xk - xopt[i], xopt[i])
        xnew[i] = mx(sl[i], mn(su[i], temp))
    if ibdsav < 0:
        xnew[-ibdsav] = sl[-ibdsav]
    if ibdsav > 0:
        xnew[ibdsav] = su[ibdsav]
    bigstp = adelt + adelt
    iflag = 0
    csave = 0.0
    while True:  # label 100
        wfixsq = ZERO
        ggfree = ZERO
        for i in range(1, n + 1):
            w[i] = ZERO
            tempa = mn(xopt[i] - sl[i], glag[i])
            tempb = mx(xopt[i] - su[i], glag[i])
            if tempa > ZERO or tempb < ZERO:
                w[i] = bigstp
                ggfree = fma(glag[i], glag[i], ggfree)
        if ggfree == ZERO:
            cauchy = ZERO
            return alpha, cauchy
        while True:  # label 120
            temp = adelt * adelt - wfixsq
            if temp > ZERO:
                wsqsav = wfixsq
                step = np.sqrt(temp / ggfree)
                ggfree = ZERO
                for i in range(1, n + 1):
                    if w[i] == bigstp:
                        temp = fma(-step, glag[i], xopt[i])
                        if temp <= sl[i]:
                            w[i] = sl[i] - xopt[i]
                            wfixsq = fma(w[i], w[i], wfixsq)
                        elif temp >= su[i]:
                            w[i] = su[i] - xopt[i]
                            wfixsq = fma(w[i], w[i], wfixsq)
                        else:
                            ggfree = fma(glag[i], glag[i], ggfree)
                if wfixsq > wsqsav and ggfree > ZERO:
                    continue
            break
        gw = ZERO
        for i in range(1, n + 1):
            if w[i] == bigstp:
                w[i] = -step * glag[i]
                xalt[i] = mx(sl[i], mn(su[i], xopt[i] + w[i]))
            elif w[i] == ZERO:
                xalt[i] = xopt[i]
            elif glag[i] > ZERO:
                xalt[i] = sl[i]
            else:
                xalt[i] = su[i]
            gw = fma(glag[i], w[i], gw)
        curv = ZERO
        for k in range(1, npt + 1):
            temp = ZERO
            for j in range(1, n + 1):
                temp = fma(xpt[k, j], w[j], temp)
            curv = fma(hcol[k] * temp, temp, curv)
        if iflag == 1:
            curv = -curv
        if curv > -gw and curv < -CONST * gw:
            scale = -gw / curv
            for i in range(1, n + 1):
                temp = fma(scale, w[i], xopt[i])
                xalt[i] = mx(sl[i], mn(su[i], temp))
            d1 = HALF * gw * scale
            cauchy = d1 * d1
        else:
            # gfortran's PRE moves HALF*CURV into its own block on the first
            # pass's CURV <= -GW branch, out of reach of the contraction.
            d1 = (fma if iflag == 1 or curv > -gw else _fma2)(HALF, curv, gw)
            cauchy = d1 * d1
        if iflag == 0:
            for i in range(1, n + 1):
                glag[i] = -glag[i]
                w[n + i] = xalt[i]
            csave = cauchy
            iflag = 1
            continue
        if csave > cauchy:
            for i in range(1, n + 1):
                xalt[i] = w[n + i]
            cauchy = csave
        return alpha, cauchy


def _bobyqa_trsbox(
    n,
    npt,
    xpt,
    xopt,
    gopt,
    hq,
    pq,
    sl,
    su,
    delta,
    xnew,
    d,
    gnew,
    xbdi,
    s,
    hs,
    hred,
    rb=False,
):
    """Trust-region step within bounds. Port of ``trsbox.f``. ``rb`` fuses
    minqa's contracted statements (see :func:`_fma2`)."""
    fma = _rfma if rb else _fma2
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    HALF = 0.5
    ONE = 1.0
    ONEMIN = -1.0
    ZERO = 0.0
    iterc = 0
    nact = 0
    sqstp = ZERO  # noqa: F841 - kept for fidelity with the F77 source
    for i in range(1, n + 1):
        xbdi[i] = ZERO
        if xopt[i] <= sl[i]:
            if gopt[i] >= ZERO:
                xbdi[i] = ONEMIN
        elif xopt[i] >= su[i] and gopt[i] <= ZERO:
            xbdi[i] = ONE
        if xbdi[i] != ZERO:
            nact = nact + 1
        d[i] = ZERO
        gnew[i] = gopt[i]
    delsq = delta * delta
    qred = ZERO
    crvmin = ONEMIN
    iact = 0
    itcsav = -1
    stepsq = 0.0
    gredsq = 0.0
    ggsav = 0.0
    blen = 0.0
    stplen = 0.0
    sredg = 0.0
    dredg = 0.0
    dredsq = 0.0
    angbd = 0.0
    sdec = 0.0
    angt = 0.0
    cth = 0.0
    sth = 0.0
    xsav = 0.0
    itermax = 0

    state = "L20"
    while True:
        if state == "L20":
            beta = ZERO
            state = "L30"
        elif state == "L30":
            stepsq = ZERO
            for i in range(1, n + 1):
                if xbdi[i] != ZERO:
                    s[i] = ZERO
                elif beta == ZERO:
                    s[i] = -gnew[i]
                else:
                    s[i] = fma(beta, s[i], -gnew[i])
                stepsq = stepsq + s[i] * s[i]
            if stepsq == ZERO:
                state = "L190"
                continue
            if beta == ZERO:
                gredsq = stepsq
                itermax = iterc + n - nact
            if gredsq * delsq <= 1.0e-4 * qred * qred:
                state = "L190"
                continue
            state = "L210"
        elif state == "L50":
            resid = delsq
            ds = ZERO
            shs = ZERO
            for i in range(1, n + 1):
                if xbdi[i] == ZERO:
                    resid = fma(-d[i], d[i], resid)
                    ds = fma(s[i], d[i], ds)
                    shs = fma(s[i], hs[i], shs)
            if resid <= ZERO:
                state = "L90"
                continue
            temp = np.sqrt(fma(stepsq, resid, ds * ds))
            if ds < ZERO:
                blen = (temp - ds) / stepsq
            else:
                blen = resid / (temp + ds)
            stplen = blen
            if shs > ZERO:
                stplen = mn(blen, gredsq / shs)
            iact = 0
            for i in range(1, n + 1):
                if s[i] != ZERO:
                    xsum = xopt[i] + d[i]
                    if s[i] > ZERO:
                        temp = (su[i] - xsum) / s[i]
                    else:
                        temp = (sl[i] - xsum) / s[i]
                    if temp < stplen:
                        stplen = temp
                        iact = i
            sdec = ZERO
            if stplen > ZERO:
                iterc = iterc + 1
                temp = shs / stepsq
                if iact == 0 and temp > ZERO:
                    crvmin = mn(crvmin, temp)
                    if crvmin == ONEMIN:
                        crvmin = temp
                ggsav = gredsq
                gredsq = ZERO
                for i in range(1, n + 1):
                    gnew[i] = fma(stplen, hs[i], gnew[i])
                    if xbdi[i] == ZERO:
                        gredsq = fma(gnew[i], gnew[i], gredsq)
                    d[i] = fma(stplen, s[i], d[i])
                sdec = mx(stplen * fma(-(HALF * stplen), shs, ggsav), ZERO)
                qred = qred + sdec
            if iact > 0:
                nact = nact + 1
                xbdi[iact] = ONE
                if s[iact] < ZERO:
                    xbdi[iact] = ONEMIN
                delsq = fma(-d[iact], d[iact], delsq)
                if delsq <= ZERO:
                    state = "L90"
                    continue
                state = "L20"
                continue
            if stplen < blen:
                if iterc == itermax:
                    state = "L190"
                    continue
                if sdec <= 0.01 * qred:
                    state = "L190"
                    continue
                beta = gredsq / ggsav
                state = "L30"
                continue
            state = "L90"
        elif state == "L90":
            crvmin = ZERO
            state = "L100"
        elif state == "L100":
            if nact >= n - 1:
                state = "L190"
                continue
            dredsq = ZERO
            dredg = ZERO
            gredsq = ZERO
            for i in range(1, n + 1):
                if xbdi[i] == ZERO:
                    dredsq = fma(d[i], d[i], dredsq)
                    dredg = fma(d[i], gnew[i], dredg)
                    gredsq = fma(gnew[i], gnew[i], gredsq)
                    s[i] = d[i]
                else:
                    s[i] = ZERO
            itcsav = iterc
            state = "L210"
        elif state == "L120":
            iterc = iterc + 1
            temp = fma(gredsq, dredsq, -(dredg * dredg))
            if temp <= 1.0e-4 * qred * qred:
                state = "L190"
                continue
            temp = np.sqrt(temp)
            for i in range(1, n + 1):
                if xbdi[i] == ZERO:
                    s[i] = fma(dredg, d[i], -(dredsq * gnew[i])) / temp
                else:
                    s[i] = ZERO
            sredg = -temp
            angbd = ONE
            iact = 0
            jumped_to_100 = False
            for i in range(1, n + 1):
                if xbdi[i] == ZERO:
                    tempa = xopt[i] + d[i] - sl[i]
                    tempb = su[i] - xopt[i] - d[i]
                    if tempa <= ZERO:
                        nact = nact + 1
                        xbdi[i] = ONEMIN
                        jumped_to_100 = True
                        break
                    elif tempb <= ZERO:
                        nact = nact + 1
                        xbdi[i] = ONE
                        jumped_to_100 = True
                        break
                    ratio = ONE  # noqa: F841 - kept for fidelity with the F77 source
                    ssq = fma(d[i], d[i], s[i] * s[i])
                    d1 = xopt[i] - sl[i]
                    temp = fma(-d1, d1, ssq)
                    if temp > ZERO:
                        temp = np.sqrt(temp) - s[i]
                        if angbd * temp > tempa:
                            angbd = tempa / temp
                            iact = i
                            xsav = ONEMIN
                    d1 = su[i] - xopt[i]
                    temp = fma(-d1, d1, ssq)
                    if temp > ZERO:
                        temp = np.sqrt(temp) + s[i]
                        if angbd * temp > tempb:
                            angbd = tempb / temp
                            iact = i
                            xsav = ONE
            if jumped_to_100:
                state = "L100"
                continue
            state = "L210"
        elif state == "L150":
            shs = ZERO
            dhs = ZERO
            dhd = ZERO
            for i in range(1, n + 1):
                if xbdi[i] == ZERO:
                    shs = fma(s[i], hs[i], shs)
                    dhs = fma(d[i], hs[i], dhs)
                    dhd = fma(d[i], hred[i], dhd)
            redmax = ZERO
            isav = 0
            redsav = ZERO
            rdprev = 0.0
            rdnext = 0.0
            iu = int(fma(angbd, 17.0, 3.1))
            for i in range(1, iu + 1):
                angt = angbd * float(i) / float(iu)
                sth = (angt + angt) / (ONE + angt * angt)
                temp = fma(angt, fma(angt, dhd, -dhs) - dhs, shs)
                rednew = sth * fma(-(HALF * sth), temp, fma(angt, dredg, -sredg))
                if rednew > redmax:
                    redmax = rednew
                    isav = i
                    rdprev = redsav
                elif i == isav + 1:
                    rdnext = rednew
                redsav = rednew
            if isav == 0:
                state = "L190"
                continue
            if isav < iu:
                # gfortran writes REDMAX+REDMAX as REDMAX*2 and fuses it.
                temp = (rdnext - rdprev) / (fma(redmax, 2.0, -rdprev) - rdnext)
                angt = angbd * fma(HALF, temp, float(isav)) / float(iu)
            cth = (ONE - angt * angt) / (ONE + angt * angt)
            sth = (angt + angt) / (ONE + angt * angt)
            temp = fma(angt, fma(angt, dhd, -dhs) - dhs, shs)
            sdec = sth * fma(-(HALF * sth), temp, fma(angt, dredg, -sredg))
            if sdec <= ZERO:
                state = "L190"
                continue
            dredg = ZERO
            gredsq = ZERO
            for i in range(1, n + 1):
                # STH*HS(I) is rounded: gfortran shares it with HRED's line.
                sths = sth * hs[i]
                gnew[i] = fma(cth - ONE, hred[i], gnew[i]) + sths
                if xbdi[i] == ZERO:
                    d[i] = fma(cth, d[i], sth * s[i])
                    dredg = fma(d[i], gnew[i], dredg)
                    gredsq = fma(gnew[i], gnew[i], gredsq)
                hred[i] = fma(cth, hred[i], sths)
            qred = qred + sdec
            if iact > 0 and isav == iu:
                nact = nact + 1
                xbdi[iact] = xsav
                state = "L100"
                continue
            if sdec > 0.01 * qred:
                state = "L120"
                continue
            state = "L190"
        elif state == "L190":
            dsq = ZERO
            for i in range(1, n + 1):
                xnew[i] = mx(mn(xopt[i] + d[i], su[i]), sl[i])
                if xbdi[i] == ONEMIN:
                    xnew[i] = sl[i]
                if xbdi[i] == ONE:
                    xnew[i] = su[i]
                d[i] = xnew[i] - xopt[i]
                dsq = fma(d[i], d[i], dsq)
            return dsq, crvmin
        elif state == "L210":
            ih = 0
            for j in range(1, n + 1):
                hs[j] = ZERO
                for i in range(1, j + 1):
                    ih = ih + 1
                    if i < j:
                        hs[j] = fma(hq[ih], s[i], hs[j])
                    hs[i] = fma(hq[ih], s[j], hs[i])
            for k in range(1, npt + 1):
                if pq[k] != ZERO:
                    temp = ZERO
                    for j in range(1, n + 1):
                        temp = fma(xpt[k, j], s[j], temp)
                    temp = temp * pq[k]
                    for i in range(1, n + 1):
                        hs[i] = fma(temp, xpt[k, i], hs[i])
            if crvmin != ZERO:
                state = "L50"
                continue
            if iterc > itcsav:
                state = "L150"
                continue
            for i in range(1, n + 1):
                hred[i] = hs[i]
            state = "L120"
        else:
            raise RuntimeError(f"trsbox: unknown state {state!r}")


def _bobyqa_rescue(
    calfun,
    n,
    npt,
    xl,
    xu,
    maxfun,
    xbase,
    xpt,
    fval,
    xopt,
    gopt,
    hq,
    pq,
    bmat,
    zmat,
    ndim,
    sl,
    su,
    nf,
    delta,
    kopt,
    vlag,
    ptsaux,
    ptsid,
    w,
    stop=None,
):
    """Rescue ill-conditioned interpolation set. Port of ``rescue.f``; with
    ``stop`` NLopt's ``rescue_``. Returns ``(nf, kopt, rc)``, ``rc`` an NLopt
    result code (minqa's ``NF = -1`` is ``_NLOPT_MAXEVAL_REACHED``)."""
    rb = stop is None and _R_ARM64
    fma = _rfma if rb else _fma2
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    HALF = 0.5
    ONE = 1.0
    ZERO = 0.0
    np_ = n + 1
    sfrac = HALF / float(np_)
    nptm = npt - np_
    sumpq = ZERO
    winc = ZERO
    for k in range(1, npt + 1):
        distsq = ZERO
        for j in range(1, n + 1):
            xpt[k, j] = xpt[k, j] - xopt[j]
            distsq = fma(xpt[k, j], xpt[k, j], distsq)
        sumpq = sumpq + pq[k]
        w[ndim + k] = distsq
        winc = mx(winc, distsq)
        for j in range(1, nptm + 1):
            zmat[k, j] = ZERO
    ih = 0
    for j in range(1, n + 1):
        w[j] = HALF * sumpq * xopt[j]
        for k in range(1, npt + 1):
            w[j] = fma(pq[k], xpt[k, j], w[j])
        for i in range(1, j + 1):
            ih = ih + 1
            hq[ih] = fma(w[j], xopt[i], fma(w[i], xopt[j], hq[ih]))
    for j in range(1, n + 1):
        xbase[j] = xbase[j] + xopt[j]
        sl[j] = sl[j] - xopt[j]
        su[j] = su[j] - xopt[j]
        xopt[j] = ZERO
        ptsaux[1, j] = mn(delta, su[j])
        ptsaux[2, j] = mx(-delta, sl[j])
        if ptsaux[1, j] + ptsaux[2, j] < ZERO:
            temp = ptsaux[1, j]
            ptsaux[1, j] = ptsaux[2, j]
            ptsaux[2, j] = temp
        if abs(ptsaux[2, j]) < HALF * abs(ptsaux[1, j]):
            ptsaux[2, j] = HALF * ptsaux[1, j]
        for i in range(1, ndim + 1):
            bmat[i, j] = ZERO
    ptsid[1] = sfrac
    for j in range(1, n + 1):
        jp = j + 1
        jpn = jp + n
        ptsid[jp] = float(j) + sfrac
        if jpn <= npt:
            ptsid[jpn] = float(j) / float(np_) + sfrac
            temp = ONE / (ptsaux[1, j] - ptsaux[2, j])
            bmat[jp, j] = -temp + ONE / ptsaux[1, j]
            bmat[jpn, j] = temp + ONE / ptsaux[2, j]
            bmat[1, j] = -bmat[jp, j] - bmat[jpn, j]
            zmat[1, j] = np.sqrt(2.0) / abs(ptsaux[1, j] * ptsaux[2, j])
            zmat[jp, j] = zmat[1, j] * ptsaux[2, j] * temp
            zmat[jpn, j] = -zmat[1, j] * ptsaux[1, j] * temp
        else:
            bmat[1, j] = -ONE / ptsaux[1, j]
            bmat[jp, j] = ONE / ptsaux[1, j]
            bmat[j + npt, j] = -HALF * (ptsaux[1, j] * ptsaux[1, j])
    if npt >= n + np_:
        for k in range(2 * np_, npt + 1):
            iw = int((float(k - np_) - HALF) / float(n))
            ip = k - np_ - iw * n
            iq = ip + iw
            if iq > n:
                iq = iq - n
            ptsid[k] = float(ip) + float(iq) / float(np_) + sfrac
            temp = ONE / (ptsaux[1, ip] * ptsaux[1, iq])
            zmat[1, k - np_] = temp
            zmat[ip + 1, k - np_] = -temp
            zmat[iq + 1, k - np_] = -temp
            zmat[k, k - np_] = temp
    nrem = npt
    kold = 1
    knew = kopt
    beta = 0.0
    denom = 0.0
    while True:  # label 80 — outer loop
        for j in range(1, n + 1):
            temp = bmat[kold, j]
            bmat[kold, j] = bmat[knew, j]
            bmat[knew, j] = temp
        for j in range(1, nptm + 1):
            temp = zmat[kold, j]
            zmat[kold, j] = zmat[knew, j]
            zmat[knew, j] = temp
        ptsid[kold] = ptsid[knew]
        ptsid[knew] = ZERO
        w[ndim + knew] = ZERO
        nrem = nrem - 1
        if knew != kopt:
            temp = vlag[kold]
            vlag[kold] = vlag[knew]
            vlag[knew] = temp
            _bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w, rb)
            if nrem == 0:
                return nf, kopt, _NLOPT_SUCCESS  # GOTO 350
            for k in range(1, npt + 1):
                w[ndim + k] = abs(w[ndim + k])
        retry_120 = True
        while retry_120:
            dsqmin = ZERO
            for k in range(1, npt + 1):
                if w[ndim + k] > ZERO and (dsqmin == ZERO or w[ndim + k] < dsqmin):
                    knew = k
                    dsqmin = w[ndim + k]
            if dsqmin == ZERO:
                return _bobyqa_rescue_finalize(
                    calfun,
                    n,
                    npt,
                    xl,
                    xu,
                    maxfun,
                    xbase,
                    xpt,
                    fval,
                    gopt,
                    hq,
                    pq,
                    bmat,
                    zmat,
                    ndim,
                    sl,
                    su,
                    nf,
                    kopt,
                    ptsaux,
                    ptsid,
                    w,
                    stop,
                )
            for j in range(1, n + 1):
                w[npt + j] = xpt[knew, j]
            for k in range(1, npt + 1):
                sum_ = ZERO
                if k == kopt:
                    pass  # F77 CONTINUE
                elif ptsid[k] == ZERO:
                    for j in range(1, n + 1):
                        sum_ = fma(w[npt + j], xpt[k, j], sum_)
                else:
                    ip = int(ptsid[k])
                    if ip > 0:
                        sum_ = w[npt + ip] * ptsaux[1, ip]
                    iq = int(fma(float(np_), ptsid[k], -float(ip * np_)))
                    if iq > 0:
                        iw = 1
                        if ip == 0:
                            iw = 2
                        sum_ = fma(w[npt + iq], ptsaux[iw, iq], sum_)
                w[k] = HALF * sum_ * sum_
            for k in range(1, npt + 1):
                sum_ = ZERO
                for j in range(1, n + 1):
                    sum_ = fma(bmat[k, j], w[npt + j], sum_)
                vlag[k] = sum_
            beta = ZERO
            for j in range(1, nptm + 1):
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = fma(zmat[k, j], w[k], sum_)
                beta = fma(-sum_, sum_, beta)
                for k in range(1, npt + 1):
                    vlag[k] = fma(sum_, zmat[k, j], vlag[k])
            bsum = ZERO
            distsq = ZERO
            for j in range(1, n + 1):
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = fma(bmat[k, j], w[k], sum_)
                jp = j + npt
                bsum = bsum + sum_ * w[jp]
                for ip in range(npt + 1, ndim + 1):
                    sum_ = fma(bmat[ip, j], w[ip], sum_)
                bsum = bsum + sum_ * w[jp]
                vlag[jp] = sum_
                distsq = fma(xpt[knew, j], xpt[knew, j], distsq)
            beta = HALF * distsq * distsq + beta - bsum
            vlag[kopt] = vlag[kopt] + ONE
            denom = ZERO
            vlmxsq = ZERO
            for k in range(1, npt + 1):
                if ptsid[k] != ZERO:
                    hdiag = ZERO
                    for j in range(1, nptm + 1):
                        hdiag = fma(zmat[k, j], zmat[k, j], hdiag)
                    den = fma(beta, hdiag, vlag[k] * vlag[k])
                    if den > denom:
                        kold = k
                        denom = den
                vlmxsq = mx(vlmxsq, vlag[k] * vlag[k])
            if denom <= 1.0e-2 * vlmxsq:
                w[ndim + knew] = -w[ndim + knew] - winc
                continue  # GOTO 120
            retry_120 = False


def _bobyqa_rescue_finalize(
    calfun,
    n,
    npt,
    xl,
    xu,
    maxfun,
    xbase,
    xpt,
    fval,
    gopt,
    hq,
    pq,
    bmat,
    zmat,
    ndim,
    sl,
    su,
    nf,
    kopt,
    ptsaux,
    ptsid,
    w,
    stop=None,
):
    """Label-260 block of ``rescue.f``: evaluate F at remaining provisional
    points and absorb them into the quadratic model. Returns
    ``(nf, kopt, rc)``. With ``stop``, NLopt's stops: maxeval before each
    evaluation; ``minf_max`` and maxeval after it, ahead of the model update.
    """
    rb = stop is None and _R_ARM64
    fma = _rfma if rb else _fma2
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    HALF = 0.5
    ZERO = 0.0
    np_ = n + 1
    nptm = npt - np_
    fbase = fval[kopt]
    for kpt in range(1, npt + 1):
        if ptsid[kpt] == ZERO:
            continue
        if stop is not None:
            if stop.evals(nf):
                return nf, kopt, _NLOPT_MAXEVAL_REACHED
            if stop.time():
                return nf, kopt, _NLOPT_MAXTIME_REACHED
        elif nf >= maxfun:
            return nf, kopt, _NLOPT_MAXEVAL_REACHED
        ih = 0
        for j in range(1, n + 1):
            w[j] = xpt[kpt, j]
            xpt[kpt, j] = ZERO
            temp = pq[kpt] * w[j]
            for i in range(1, j + 1):
                ih = ih + 1
                hq[ih] = fma(temp, w[i], hq[ih])
        pq[kpt] = ZERO
        ip = int(ptsid[kpt])
        iq = int(fma(float(np_), ptsid[kpt], -float(ip * np_)))
        xp = 0.0
        xq = 0.0
        if ip > 0:
            xp = ptsaux[1, ip]
            xpt[kpt, ip] = xp
        if iq > 0:
            xq = ptsaux[1, iq]
            if ip == 0:
                xq = ptsaux[2, iq]
            xpt[kpt, iq] = xq
        vquad = fbase
        ihp = 0
        ihq = 0
        if ip > 0:
            ihp = (ip + ip * ip) // 2
            vquad = fma(xp, fma(HALF * xp, hq[ihp], gopt[ip]), vquad)
        if iq > 0:
            ihq = (iq + iq * iq) // 2
            vquad = fma(xq, fma(HALF * xq, hq[ihq], gopt[iq]), vquad)
            if ip > 0:
                iw = _max2(ihp, ihq) - abs(ip - iq)
                vquad = fma(xp * xq, hq[iw], vquad)
        for k in range(1, npt + 1):
            temp = ZERO
            if ip > 0:
                temp = fma(xp, xpt[k, ip], temp)
            if iq > 0:
                temp = fma(xq, xpt[k, iq], temp)
            vquad = fma(HALF * pq[k] * temp, temp, vquad)
        for i in range(1, n + 1):
            w[i] = mn(mx(xl[i], xbase[i] + xpt[kpt, i]), xu[i])
            if xpt[kpt, i] == sl[i]:
                w[i] = xl[i]
            if xpt[kpt, i] == su[i]:
                w[i] = xu[i]
        nf = nf + 1
        f = calfun(w[1 : n + 1])
        fval[kpt] = f
        if f < fval[kopt]:
            kopt = kpt
        if stop is not None:
            if f < stop.minf_max:
                return nf, kopt, _NLOPT_MINF_MAX_REACHED
            if stop.evals(nf):
                return nf, kopt, _NLOPT_MAXEVAL_REACHED
            if stop.time():
                return nf, kopt, _NLOPT_MAXTIME_REACHED
        diff = f - vquad
        for i in range(1, n + 1):
            gopt[i] = fma(diff, bmat[kpt, i], gopt[i])
        for k in range(1, npt + 1):
            sum_ = ZERO
            for j in range(1, nptm + 1):
                sum_ = fma(zmat[k, j], zmat[kpt, j], sum_)
            temp = diff * sum_
            if ptsid[k] == ZERO:
                pq[k] = pq[k] + temp
            else:
                ip_k = int(ptsid[k])
                iq_k = int(fma(float(np_), ptsid[k], -float(ip_k * np_)))
                ihq_k = (iq_k * iq_k + iq_k) // 2
                if ip_k == 0:
                    hq[ihq_k] = fma(temp, ptsaux[2, iq_k] * ptsaux[2, iq_k], hq[ihq_k])
                else:
                    ihp_k = (ip_k * ip_k + ip_k) // 2
                    hq[ihp_k] = fma(temp, ptsaux[1, ip_k] * ptsaux[1, ip_k], hq[ihp_k])
                    if iq_k > 0:
                        hq[ihq_k] = fma(
                            temp, ptsaux[1, iq_k] * ptsaux[1, iq_k], hq[ihq_k]
                        )
                        iw = _max2(ihp_k, ihq_k) - abs(iq_k - ip_k)
                        hq[iw] = fma(temp * ptsaux[1, ip_k], ptsaux[1, iq_k], hq[iw])
        ptsid[kpt] = ZERO
    return nf, kopt, _NLOPT_SUCCESS


_rs_bobyqb = rs_fn("bobyqa_bobyqb")
_lmer_cond_var_rs = rs_fn("lmer_cond_var")


def _bobyqa_bobyqb(
    calfun, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su, stop=None, trace=None
):
    """Main BOBYQA iteration loop. ``stop=None`` is minqa's ``bobyqb.f``
    (glmer's ``bobyqa``); an :class:`_NloptStopInfo` makes it NLopt's
    ``bobyqb_`` (lme4's default ``nloptwrap``), whose differences are its
    stopping tests (maxeval, ``minf_max``, the ``ftol`` test after an
    improving step), the exit on an infinite ZMAT product, the bound snap in
    ``altmov_``, and the final X taken from XOPT unconditionally. ``trace``,
    when given, is called where ``bobyqb.f`` calls ``minqit``, after each
    reduction of RHO, with the new RHO, NF, ``FVAL(KOPT)`` and ``XBASE +
    XOPT``.

    Returns ``(x, f, nf, code)``: ``x`` 1-based, ``code`` minqa's IERR or
    NLopt's result code. ``_rs_bobyqb`` (``rust/src/optimize/bobyqa.rs``)
    computes the same; this body is its twin.
    """
    if _rs_bobyqb is not None:
        nlopt = stop is not None
        xr, f, nf, code = _rs_bobyqb(
            calfun,
            n,
            npt,
            x[1:],
            xl[1:],
            xu[1:],
            rhobeg,
            rhoend,
            maxfun,
            sl[1:],
            su[1:],
            nlopt,
            stop.ftol_rel if nlopt else 0.0,
            stop.ftol_abs if nlopt else 0.0,
            stop.maxeval if nlopt else 0,
            stop.minf_max if nlopt else -math.inf,
            max(stop.maxtime - (time.monotonic() - stop.start), 1e-300)
            if nlopt and stop.maxtime > 0
            else 0.0,
            trace,
        )
        x[1:] = xr
        return x, f, nf, code
    outer = np.geterr()

    def objective(xs):
        with np.errstate(**outer):
            return calfun(xs)

    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        return _bobyqa_bobyqb_py(
            objective, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su, stop, trace
        )


def _bobyqa_bobyqb_py(
    calfun, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su, stop, trace=None
):
    """The body of :func:`_bobyqa_bobyqb`, run with numpy's floating-point
    warnings off as the Fortran and C it ports run silently; ``calfun``
    keeps the caller's settings."""
    HALF = 0.5
    ONE = 1.0
    TEN = 10.0
    TENTH = 0.1
    TWO = 2.0
    ZERO = 0.0
    np_ = n + 1
    nptm = npt - np_
    nh = (n * np_) // 2
    ndim = npt + n
    xbase = np.zeros(n + 1)
    xpt = np.zeros((npt + 1, n + 1))
    fval = np.zeros(npt + 1)
    xopt = np.zeros(n + 1)
    gopt = np.zeros(n + 1)
    hq = np.zeros(nh + 1)
    pq = np.zeros(npt + 1)
    bmat = np.zeros((ndim + 1, n + 1))
    zmat = np.zeros((npt + 1, nptm + 1))
    xnew = np.zeros(n + 1)
    xalt = np.zeros(n + 1)
    d = np.zeros(n + 1)
    vlag = np.zeros(ndim + 1)
    w = np.zeros(3 * ndim + np_ + n + 1)  # generous; F77 W() length ≥ 3·NDIM
    nlopt = stop is not None
    rb = not nlopt and _R_ARM64
    fma = _rfma if rb else _fma2
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    ierr = _NLOPT_SUCCESS if nlopt else 0
    nf, kopt, rc = _bobyqa_prelim(
        calfun,
        n,
        npt,
        x,
        xl,
        xu,
        rhobeg,
        maxfun,
        xbase,
        xpt,
        fval,
        gopt,
        hq,
        pq,
        bmat,
        zmat,
        ndim,
        sl,
        su,
        stop,
    )
    xoptsq = ZERO
    for i in range(1, n + 1):
        xopt[i] = xpt[kopt, i]
        xoptsq = fma(xopt[i], xopt[i], xoptsq)
    fsave = fval[1]
    if (rc != _NLOPT_SUCCESS) if nlopt else (nf < npt):
        ierr = rc if nlopt else 390
        return _bobyqa_finalize(
            x, xl, xu, sl, su, xbase, xopt, fval, kopt, fsave, n, nf, ierr, None, nlopt
        )
    kbase = 1
    rho = rhobeg
    delta = rho
    nresc = nf
    ntrits = 0
    diffa = ZERO
    diffb = ZERO
    diffc = 0.0
    itest = 0
    nfsav = nf
    knew = 0
    dnorm = 0.0
    dsq = 0.0
    crvmin = 0.0
    adelt = 0.0
    alpha = 0.0
    cauchy = 0.0
    beta = 0.0
    vquad = 0.0
    ratio = 0.0
    denom = 0.0
    f = fval[kopt]

    state = "L20"
    while True:
        if state == "L20":
            if kopt != kbase:
                ih = 0
                for j in range(1, n + 1):
                    for i in range(1, j + 1):
                        ih = ih + 1
                        if i < j:
                            gopt[j] = fma(hq[ih], xopt[i], gopt[j])
                        gopt[i] = fma(hq[ih], xopt[j], gopt[i])
                if nf > npt:
                    for k in range(1, npt + 1):
                        temp = ZERO
                        for j in range(1, n + 1):
                            temp = fma(xpt[k, j], xopt[j], temp)
                        temp = pq[k] * temp
                        for i in range(1, n + 1):
                            gopt[i] = fma(temp, xpt[k, i], gopt[i])
            state = "L60"
        elif state == "L60":
            gnew = np.zeros(n + 1)
            xbdi = np.zeros(n + 1)
            s_arr = np.zeros(n + 1)
            hs_arr = np.zeros(n + 1)
            hred = np.zeros(n + 1)
            for jj in range(1, n + 1):
                w[jj] = gnew[jj]
            dsq, crvmin = _bobyqa_trsbox(
                n,
                npt,
                xpt,
                xopt,
                gopt,
                hq,
                pq,
                sl,
                su,
                delta,
                xnew,
                d,
                gnew,
                xbdi,
                s_arr,
                hs_arr,
                hred,
                rb,
            )
            for jj in range(1, n + 1):
                w[jj] = gnew[jj]
            dnorm = mn(delta, np.sqrt(dsq))
            if dnorm < HALF * rho:
                ntrits = -1
                d1 = TEN * rho
                distsq = d1 * d1
                if nf <= nfsav + 2:
                    state = "L650"
                    continue
                errbig = mx(mx(diffa, diffb), diffc)
                frhosq = 0.125 * rho * rho
                if crvmin > ZERO and errbig > frhosq * crvmin:
                    state = "L650"
                    continue
                bdtol = errbig / rho
                hit_650 = False
                for j in range(1, n + 1):
                    bdtest = bdtol
                    if xnew[j] == sl[j]:
                        bdtest = w[j]
                    if xnew[j] == su[j]:
                        bdtest = -w[j]
                    if bdtest < bdtol:
                        curv = hq[(j + j * j) // 2]
                        for k in range(1, npt + 1):
                            curv = fma(pq[k], xpt[k, j] * xpt[k, j], curv)
                        bdtest = fma(HALF * curv, rho, bdtest)
                        if bdtest < bdtol:
                            hit_650 = True
                            break
                if hit_650:
                    state = "L650"
                    continue
                state = "L680"
                continue
            ntrits = ntrits + 1
            state = "L90"
        elif state == "L90":
            if dsq <= 1.0e-3 * xoptsq:
                fracsq = 0.25 * xoptsq
                sumpq = ZERO
                for k in range(1, npt + 1):
                    sumpq = sumpq + pq[k]
                    sum_ = -HALF * xoptsq
                    for i in range(1, n + 1):
                        sum_ = fma(xpt[k, i], xopt[i], sum_)
                    w[npt + k] = sum_
                    temp = fma(-HALF, sum_, fracsq)
                    for i in range(1, n + 1):
                        w[i] = bmat[k, i]
                        vlag[i] = fma(sum_, xpt[k, i], temp * xopt[i])
                        ip = npt + i
                        for j in range(1, i + 1):
                            bmat[ip, j] = fma(
                                vlag[i], w[j], fma(w[i], vlag[j], bmat[ip, j])
                            )
                for jj in range(1, nptm + 1):
                    sumz = ZERO
                    sumw = ZERO
                    for k in range(1, npt + 1):
                        sumz = sumz + zmat[k, jj]
                        vlag[k] = w[npt + k] * zmat[k, jj]
                        sumw = sumw + vlag[k]
                    for j in range(1, n + 1):
                        sum_ = fma(fracsq, sumz, -(HALF * sumw)) * xopt[j]
                        for k in range(1, npt + 1):
                            sum_ = fma(vlag[k], xpt[k, j], sum_)
                        w[j] = sum_
                        for k in range(1, npt + 1):
                            bmat[k, j] = fma(sum_, zmat[k, jj], bmat[k, j])
                    for i in range(1, n + 1):
                        ip = i + npt
                        temp = w[i]
                        for j in range(1, i + 1):
                            bmat[ip, j] = fma(temp, w[j], bmat[ip, j])
                ih = 0
                for j in range(1, n + 1):
                    w[j] = -HALF * sumpq * xopt[j]
                    for k in range(1, npt + 1):
                        w[j] = fma(pq[k], xpt[k, j], w[j])
                        xpt[k, j] = xpt[k, j] - xopt[j]
                    for i in range(1, j + 1):
                        ih = ih + 1
                        hq[ih] = fma(xopt[i], w[j], fma(w[i], xopt[j], hq[ih]))
                        bmat[npt + i, j] = bmat[npt + j, i]
                for i in range(1, n + 1):
                    xbase[i] = xbase[i] + xopt[i]
                    xnew[i] = xnew[i] - xopt[i]
                    sl[i] = sl[i] - xopt[i]
                    su[i] = su[i] - xopt[i]
                    xopt[i] = ZERO
                xoptsq = ZERO
            if ntrits == 0:
                state = "L210"
                continue
            state = "L230"
        elif state == "L190":
            nfsav = nf
            kbase = kopt
            ptsaux = np.zeros((3, n + 1))  # 1..2, 1..n
            ptsid = np.zeros(npt + 1)
            nf, kopt, rc = _bobyqa_rescue(
                calfun,
                n,
                npt,
                xl,
                xu,
                maxfun,
                xbase,
                xpt,
                fval,
                xopt,
                gopt,
                hq,
                pq,
                bmat,
                zmat,
                ndim,
                sl,
                su,
                nf,
                delta,
                kopt,
                vlag,
                ptsaux,
                ptsid,
                w,
                stop,
            )
            xoptsq = ZERO
            if kopt != kbase:
                for i in range(1, n + 1):
                    xopt[i] = xpt[kopt, i]
                    xoptsq = fma(xopt[i], xopt[i], xoptsq)
            if rc != _NLOPT_SUCCESS:
                ierr = rc if nlopt else 390
                state = "L720"
                continue
            nresc = nf
            if nfsav < nf:
                nfsav = nf
                state = "L20"
                continue
            if ntrits > 0:
                state = "L60"
                continue
            state = "L210"
        elif state == "L210":
            glag = np.zeros(n + 1)
            hcol = np.zeros(npt + 1)
            adelt_local = adelt
            alpha, cauchy = _bobyqa_altmov(
                n,
                npt,
                xpt,
                xopt,
                bmat,
                zmat,
                ndim,
                sl,
                su,
                kopt,
                knew,
                adelt_local,
                xnew,
                xalt,
                glag,
                hcol,
                w,
                nlopt,
                xbase[n],
                rb,
            )
            for i in range(1, n + 1):
                d[i] = xnew[i] - xopt[i]
            state = "L230"
        elif state == "L230":
            for k in range(1, npt + 1):
                suma = ZERO
                sumb = ZERO
                sum_ = ZERO
                for j in range(1, n + 1):
                    suma = fma(xpt[k, j], d[j], suma)
                    sumb = fma(xpt[k, j], xopt[j], sumb)
                    sum_ = fma(bmat[k, j], d[j], sum_)
                w[k] = suma * fma(HALF, suma, sumb)
                vlag[k] = sum_
                w[npt + k] = suma
            beta = ZERO
            for jj in range(1, nptm + 1):
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = fma(zmat[k, jj], w[k], sum_)
                beta = fma(-sum_, sum_, beta)
                for k in range(1, npt + 1):
                    vlag[k] = fma(sum_, zmat[k, jj], vlag[k])
            dsq = ZERO
            bsum = ZERO
            dx = ZERO
            for j in range(1, n + 1):
                dsq = fma(d[j], d[j], dsq)
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = fma(w[k], bmat[k, j], sum_)
                bsum = fma(sum_, d[j], bsum)
                jp = npt + j
                for i in range(1, n + 1):
                    sum_ = fma(bmat[jp, i], d[i], sum_)
                vlag[jp] = sum_
                bsum = fma(sum_, d[j], bsum)
                dx = fma(d[j], xopt[j], dx)
            # The fused product is DSQ*(...): gfortran's PRE keeps DX*DX in a
            # separate block.
            beta = fma(dsq, xoptsq + dx + dx + HALF * dsq, dx * dx) + beta - bsum
            vlag[kopt] = vlag[kopt] + ONE
            if ntrits == 0:
                denom = fma(alpha, beta, vlag[knew] * vlag[knew])
                if denom < cauchy and cauchy > ZERO:
                    for i in range(1, n + 1):
                        xnew[i] = xalt[i]
                        d[i] = xnew[i] - xopt[i]
                    cauchy = ZERO
                    state = "L230"
                    continue
                if denom <= HALF * (vlag[knew] * vlag[knew]):
                    if nf > nresc:
                        state = "L190"
                        continue
                    ierr = _NLOPT_ROUNDOFF_LIMITED if nlopt else 320
                    state = "L720"
                    continue
            else:
                delsq = delta * delta
                scaden = ZERO
                biglsq = ZERO
                knew = 0
                for k in range(1, npt + 1):
                    if k == kopt:
                        continue
                    hdiag = ZERO
                    for jj in range(1, nptm + 1):
                        hdiag = fma(zmat[k, jj], zmat[k, jj], hdiag)
                    den = fma(beta, hdiag, vlag[k] * vlag[k])
                    distsq = ZERO
                    for j in range(1, n + 1):
                        d1 = xpt[k, j] - xopt[j]
                        distsq = fma(d1, d1, distsq)
                    d1 = distsq / delsq
                    temp = mx(ONE, d1 * d1)
                    if temp * den > scaden:
                        scaden = temp * den
                        knew = k
                        denom = den
                    biglsq = mx(biglsq, temp * (vlag[k] * vlag[k]))
                if scaden <= HALF * biglsq:
                    if nf > nresc:
                        state = "L190"
                        continue
                    ierr = _NLOPT_ROUNDOFF_LIMITED if nlopt else 320
                    state = "L720"
                    continue
            state = "L360"
        elif state == "L360":
            for i in range(1, n + 1):
                x[i] = mn(mx(xl[i], xbase[i] + xnew[i]), xu[i])
                if xnew[i] == sl[i]:
                    x[i] = xl[i]
                if xnew[i] == su[i]:
                    x[i] = xu[i]
            if stop.evals(nf) if nlopt else nf >= maxfun:
                ierr = _NLOPT_MAXEVAL_REACHED if nlopt else 390
                state = "L720"
                continue
            if nlopt and stop.time():
                ierr = _NLOPT_MAXTIME_REACHED
                state = "L720"
                continue
            nf = nf + 1
            f = calfun(x[1 : n + 1])
            if ntrits == -1:
                fsave = f
                if nlopt:
                    ierr = _NLOPT_XTOL_REACHED
                    if fsave < fval[kopt]:
                        return x, f, nf, ierr
                state = "L720"
                continue
            if nlopt and f < stop.minf_max:
                return x, f, nf, _NLOPT_MINF_MAX_REACHED
            fopt = fval[kopt]
            vquad = ZERO
            ih = 0
            for j in range(1, n + 1):
                vquad = fma(d[j], gopt[j], vquad)
                for i in range(1, j + 1):
                    ih = ih + 1
                    temp = d[i] * d[j]
                    if i == j:
                        temp = HALF * temp
                    vquad = fma(hq[ih], temp, vquad)
            for k in range(1, npt + 1):
                vquad = fma(HALF * pq[k], w[npt + k] * w[npt + k], vquad)
            diff = f - fopt - vquad
            diffc = diffb
            diffb = diffa
            diffa = abs(diff)
            if dnorm > rho:
                nfsav = nf
            if ntrits > 0:
                if vquad >= ZERO:
                    ierr = _NLOPT_ROUNDOFF_LIMITED if nlopt else 430
                    state = "L720"
                    continue
                ratio = (f - fopt) / vquad
                if ratio <= TENTH:
                    delta = mn(HALF * delta, dnorm)
                elif ratio <= 0.7:
                    delta = mx(HALF * delta, dnorm)
                else:
                    delta = mx(HALF * delta, dnorm + dnorm)
                if delta <= 1.5 * rho:
                    delta = rho
                if f < fopt:
                    ksav = knew
                    densav = denom
                    delsq = delta * delta
                    scaden = ZERO
                    biglsq = ZERO
                    knew = 0
                    for k in range(1, npt + 1):
                        hdiag = ZERO
                        for jj in range(1, nptm + 1):
                            hdiag = fma(zmat[k, jj], zmat[k, jj], hdiag)
                        den = fma(beta, hdiag, vlag[k] * vlag[k])
                        distsq = ZERO
                        for j in range(1, n + 1):
                            d1 = xpt[k, j] - xnew[j]
                            distsq = fma(d1, d1, distsq)
                        d1 = distsq / delsq
                        temp = mx(ONE, d1 * d1)
                        if temp * den > scaden:
                            scaden = temp * den
                            knew = k
                            denom = den
                        biglsq = mx(biglsq, temp * (vlag[k] * vlag[k]))
                    if scaden <= HALF * biglsq:
                        knew = ksav
                        denom = densav
            _bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w, rb)
            ih = 0
            pqold = pq[knew]
            pq[knew] = ZERO
            for i in range(1, n + 1):
                temp = pqold * xpt[knew, i]
                for j in range(1, i + 1):
                    ih = ih + 1
                    hq[ih] = fma(temp, xpt[knew, j], hq[ih])
            for jj in range(1, nptm + 1):
                temp = diff * zmat[knew, jj]
                for k in range(1, npt + 1):
                    pq[k] = fma(temp, zmat[k, jj], pq[k])
            fval[knew] = f
            for i in range(1, n + 1):
                xpt[knew, i] = xnew[i]
                w[i] = bmat[knew, i]
            singular = False
            for k in range(1, npt + 1):
                suma = ZERO
                for jj in range(1, nptm + 1):
                    suma = fma(zmat[knew, jj], zmat[k, jj], suma)
                if nlopt and math.isinf(suma):
                    singular = True
                    break
                sumb = ZERO
                for j in range(1, n + 1):
                    sumb = fma(xpt[k, j], xopt[j], sumb)
                temp = suma * sumb
                for i in range(1, n + 1):
                    w[i] = fma(temp, xpt[k, i], w[i])
            if singular:
                ierr = _NLOPT_ROUNDOFF_LIMITED
                state = "L720"
                continue
            for i in range(1, n + 1):
                gopt[i] = fma(diff, w[i], gopt[i])
            if f < fopt:
                kopt = knew
                xoptsq = ZERO
                ih = 0
                for j in range(1, n + 1):
                    xopt[j] = xnew[j]
                    xoptsq = fma(xopt[j], xopt[j], xoptsq)
                    for i in range(1, j + 1):
                        ih = ih + 1
                        if i < j:
                            gopt[j] = fma(hq[ih], d[i], gopt[j])
                        gopt[i] = fma(hq[ih], d[j], gopt[i])
                for k in range(1, npt + 1):
                    temp = ZERO
                    for j in range(1, n + 1):
                        temp = fma(xpt[k, j], d[j], temp)
                    temp = pq[k] * temp
                    for i in range(1, n + 1):
                        gopt[i] = fma(temp, xpt[k, i], gopt[i])
                if nlopt and stop.ftol(f, fopt):
                    ierr = _NLOPT_FTOL_REACHED
                    state = "L720"
                    continue
            if ntrits > 0:
                for k in range(1, npt + 1):
                    vlag[k] = fval[k] - fval[kopt]
                    w[k] = ZERO
                for j in range(1, nptm + 1):
                    sum_ = ZERO
                    for k in range(1, npt + 1):
                        sum_ = fma(zmat[k, j], vlag[k], sum_)
                    for k in range(1, npt + 1):
                        w[k] = fma(sum_, zmat[k, j], w[k])
                for k in range(1, npt + 1):
                    sum_ = ZERO
                    for j in range(1, n + 1):
                        sum_ = fma(xpt[k, j], xopt[j], sum_)
                    w[k + npt] = w[k]
                    w[k] = sum_ * w[k]
                gqsq = ZERO
                gisq = ZERO
                for i in range(1, n + 1):
                    sum_ = ZERO
                    for k in range(1, npt + 1):
                        sum_ = fma(xpt[k, i], w[k], fma(bmat[k, i], vlag[k], sum_))
                    if xopt[i] == sl[i]:
                        d1 = mn(ZERO, gopt[i])
                        gqsq = fma(d1, d1, gqsq)
                        d1 = mn(ZERO, sum_)
                        gisq = fma(d1, d1, gisq)
                    elif xopt[i] == su[i]:
                        d1 = mx(ZERO, gopt[i])
                        gqsq = fma(d1, d1, gqsq)
                        d1 = mx(ZERO, sum_)
                        gisq = fma(d1, d1, gisq)
                    else:
                        gqsq = fma(gopt[i], gopt[i], gqsq)
                        gisq = fma(sum_, sum_, gisq)
                    vlag[npt + i] = sum_
                itest = itest + 1
                if gqsq < TEN * gisq:
                    itest = 0
                if itest >= 3:
                    for i in range(1, _max2(npt, nh) + 1):
                        if i <= n:
                            gopt[i] = vlag[npt + i]
                        if i <= npt:
                            pq[i] = w[npt + i]
                        if i <= nh:
                            hq[i] = ZERO
                        itest = 0
            if ntrits == 0:
                state = "L60"
                continue
            if f <= fma(TENTH, vquad, fopt):
                state = "L60"
                continue
            d1 = TWO * delta
            d2 = TEN * rho
            distsq = mx(d1 * d1, d2 * d2)
            state = "L650"
        elif state == "L650":
            knew = 0
            for k in range(1, npt + 1):
                sum_ = ZERO
                for j in range(1, n + 1):
                    d1 = xpt[k, j] - xopt[j]
                    sum_ = fma(d1, d1, sum_)
                if sum_ > distsq:
                    knew = k
                    distsq = sum_
            if knew > 0:
                dist = np.sqrt(distsq)
                if ntrits == -1:
                    delta = mn(TENTH * delta, HALF * dist)
                    if delta <= 1.5 * rho:
                        delta = rho
                ntrits = 0
                adelt = mx(mn(TENTH * dist, delta), rho)
                dsq = adelt * adelt
                state = "L90"
                continue
            if ntrits == -1:
                state = "L680"
                continue
            if ratio > ZERO:
                state = "L60"
                continue
            if mx(delta, dnorm) > rho:
                state = "L60"
                continue
            state = "L680"
        elif state == "L680":
            if rho > rhoend:
                delta = HALF * rho
                ratio = rho / rhoend
                if ratio <= 16.0:
                    rho = rhoend
                elif ratio <= 250.0:
                    rho = np.sqrt(ratio) * rhoend
                else:
                    rho = TENTH * rho
                delta = mx(delta, rho)
                if trace is not None:
                    trace(
                        rho,
                        nf,
                        fval[kopt],
                        np.array([xbase[i] + xopt[i] for i in range(1, n + 1)]),
                    )
                ntrits = 0
                nfsav = nf
                state = "L60"
                continue
            if ntrits == -1:
                state = "L360"
                continue
            state = "L720"
        elif state == "L720":
            return _bobyqa_finalize(
                x, xl, xu, sl, su, xbase, xopt, fval, kopt, fsave, n, nf, ierr, f, nlopt
            )
        else:
            raise RuntimeError(f"bobyqb: unknown state {state!r}")


def _bobyqa_finalize(
    x, xl, xu, sl, su, xbase, xopt, fval, kopt, fsave, n, nf, ierr, f=None, nlopt=False
):
    """Label 720 of ``bobyqb.f``: write final X and return ``(x, f, nf, ierr)``.
    minqa writes X from XOPT when ``fval[kopt] <= fsave``; NLopt's ``bobyqb_``
    always does."""
    if nlopt or fval[kopt] <= fsave:
        mn, mx = (_min2, _max2) if nlopt or not _R_ARM64 else (_minnm, _maxnm)
        for i in range(1, n + 1):
            x[i] = mn(mx(xl[i], xbase[i] + xopt[i]), xu[i])
            if xopt[i] == sl[i]:
                x[i] = xl[i]
            if xopt[i] == su[i]:
                x[i] = xu[i]
        f_out = fval[kopt]
    else:
        f_out = f if f is not None else fval[kopt]
    return x, f_out, nf, ierr


def _bobyqa_start(n, x, xl, xu, rhobeg, sl, su, rb=False):
    """The bound check and initial X of ``bobyqa.f`` (NLopt's ``bobyqa()`` is
    the same): each X(J) closer than ``rhobeg`` to a bound moves onto it or
    ``rhobeg`` inside it, and SL/SU get the bounds relative to X. Returns the
    first J (1-based) whose range is below ``2 * rhobeg``, else 0; X, SL and
    SU are written for the J before it. ``rb`` takes the ``DMIN1``/``DMAX1``
    of R's arm64 build of minqa."""
    mn, mx = (_minnm, _maxnm) if rb else (_min2, _max2)
    for j in range(1, n + 1):
        temp = xu[j] - xl[j]
        if temp < rhobeg + rhobeg:
            return j
        sl[j] = xl[j] - x[j]
        su[j] = xu[j] - x[j]
        if sl[j] >= -rhobeg:
            if sl[j] >= 0.0:
                x[j] = xl[j]
                sl[j] = 0.0
                su[j] = temp
            else:
                x[j] = xl[j] + rhobeg
                sl[j] = -rhobeg
                su[j] = mx(xu[j] - x[j], rhobeg)
        elif su[j] <= rhobeg:
            if su[j] <= 0.0:
                x[j] = xu[j]
                sl[j] = -temp
                su[j] = 0.0
            else:
                x[j] = xu[j] - rhobeg
                sl[j] = mn(xl[j] - x[j], -rhobeg)
                su[j] = rhobeg
    return 0


_MINQA_BOBYQA_MSG = {
    10: (2, "bobyqa -- NPT is not in the required interval"),
    320: (5, "bobyqa detected too much cancellation in denominator"),
    390: (1, "bobyqa -- maximum number of function evaluations exceeded"),
    430: (3, "bobyqa -- a trust region step failed to reduce q"),
    20: (4, "bobyqa -- one of the box constraint ranges is too small (< 2*RHOBEG)"),
}


def _minqa_bobyqa(fn, par, lower=-math.inf, upper=math.inf, control=None):
    """minqa's ``bobyqa()`` (``R/minqa.R`` with ``commonArgs``) and its C++
    glue (``src/minqa.cpp``).

    ``fn`` is evaluated at ``par`` before the Fortran starts (``checkObj``)
    and once more, directly, at the point the Fortran returns (``rval``).
    Every evaluation the Fortran asks for goes through ``calfun``, which
    counts it, refuses a non-finite ``x`` and turns a non-finite value into
    ``DBL_MAX``. ``control`` takes R's names: ``npt``, ``rhobeg``,
    ``rhoend``, ``iprint``, ``maxfun``, ``obstop``, ``force.start``.
    Returns R's list as a dict: ``par``, ``fval`` (``rval``'s evaluation),
    ``feval`` (``calfun``'s count), ``ierr`` and, as the R wrapper recodes
    them, ``ierr`` and ``msg``.
    """
    par = np.array(par, dtype=float).ravel()
    n = par.size
    if not np.all(np.isfinite(par)):
        raise ValueError("all(is.finite(par)) is not TRUE")
    formals = ("npt", "rhobeg", "rhoend", "iprint", "maxfun", "obstop", "force.start")
    ctrl, dots = _r_match_formals(dict(control or {}), formals)
    if dots:
        warnings.warn("unused control arguments ignored", stacklevel=2)
    npt = ctrl.get("npt", min(n + 2, 2 * n))
    rhobeg = ctrl.get("rhobeg")
    rhoend = ctrl.get("rhoend")
    maxfun = int(ctrl.get("maxfun", 10000))
    obstop = bool(ctrl.get("obstop", True))
    force_start_arg = ctrl.get("force.start", False)
    force_start = bool(force_start_arg)
    npt = int(max(n + 2, min(int(npt), ((n + 1) * (n + 2)) // 2)))
    if npt > 2 * n + 1:
        warnings.warn(
            "Setting npt > 2 * length(par) + 1 is not recommended.", stacklevel=2
        )
    if rhobeg is None:
        rhobeg = min(0.95, 0.2 * float(np.max(np.abs(par))))
    rhobeg = float(rhobeg)
    if rhoend is None:
        rhoend = 1.0e-6 * rhobeg
    rhoend = float(rhoend)
    if not 0 < rhoend:
        raise ValueError("0 < ctrl$rhoend is not TRUE")
    if not rhoend <= rhobeg:
        raise ValueError("ctrl$rhoend <= ctrl$rhobeg is not TRUE")
    if maxfun < 10 * n**2:
        warnings.warn("maxfun < 10 * length(par)^2 is not recommended.", stacklevel=2)

    check_obj = np.asarray(fn(par.copy()))
    if check_obj.size > 1 or not np.issubdtype(check_obj.dtype, np.number):
        raise ValueError("Objective function must return a single numeric value.")
    lower = np.array(lower, dtype=float).ravel()
    upper = np.array(upper, dtype=float).ravel()
    if lower.size == 1:
        lower = np.full(n, lower[0])
    if upper.size == 1:
        upper = np.full(n, upper[0])
    if lower.size != n or upper.size != n or not np.all(lower < upper):
        raise ValueError(
            "length(lower) == n, length(upper) == n, all(lower < upper) is not TRUE"
        )
    if np.any((par < lower) | (par > upper)):
        if obstop:
            raise ValueError("Starting values violate bounds")
        par = np.maximum(lower, np.maximum(par, upper))
        warnings.warn("Some parameters adjusted to nearest bound", stacklevel=2)
    rng = upper - lower
    if np.any(rng < 2 * rhobeg):
        warnings.warn(
            "All upper - lower must be >= 2*rhobeg. Changing rhobeg", stacklevel=2
        )
        rhobeg = 0.2 * float(np.min(rng))
    iprint = int(ctrl.get("iprint", 0))
    verb = iprint > 1
    in_box = (
        np.all(np.isfinite(upper))
        and np.all(np.isfinite(lower))
        and np.all(par >= lower)
        and np.all(par <= upper)
    )
    if in_box and verb:
        sys.stdout.write(r_cat("ctrl$force.start = ", force_start_arg, "\n"))
    if in_box and not force_start:
        i = rng < rhobeg
        if np.any(i):
            par[i] = lower[i] + rhobeg
            warnings.warn(
                "Some parameters adjusted away from lower bound", stacklevel=2
            )
        i = rng < rhobeg
        if np.any(i):
            par[i] = upper[i] - rhobeg
            warnings.warn(
                "Some parameters adjusted away from upper bound", stacklevel=2
            )

    if verb:
        sys.stdout.write(r_cat("npt =", npt, ", n = ", n, "\n"))
        sys.stdout.write(r_cat("rhobeg = ", rhobeg, ", rhoend = ", rhoend, "\n"))
    if iprint > 0:
        sys.stdout.write(r_cat("start par. = ", par, "fn = ", float(check_obj), "\n"))

    feval = 0
    dbl_max = float(np.finfo(float).max)

    def calfun(x):
        nonlocal feval
        feval += 1
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite x values not allowed in calfun")
        f = float(fn(np.array(x, dtype=float)))
        if not math.isfinite(f):
            f = dbl_max
        if iprint == 3 or (iprint > 3 and feval % iprint == 0):
            sys.stdout.write(
                f"{feval:3d}:{f:#14.8g}:" + "".join(f" {v:#8g}" for v in x) + "\n"
            )
        return f

    def minqit(rho, nf, fopt, xs):
        sys.stdout.write(
            f"rho: {rho:#8.2g} eval: {nf:3d} fn: {fopt:#12g} par:"
            + "".join(f"{v:#8g} " for v in xs)
            + "\n"
        )

    # bobyqa.f: the NPT check, then the bound check and initial X.
    x = np.concatenate(([0.0], par))
    xl = np.concatenate(([0.0], lower))
    xu = np.concatenate(([0.0], upper))
    if npt < n + 2 or npt > ((n + 2) * (n + 1)) // 2:
        ierr = 10
    else:
        sl = np.zeros(n + 1)
        su = np.zeros(n + 1)
        if _bobyqa_start(n, x, xl, xu, rhobeg, sl, su, _R_ARM64):
            ierr = 20
        else:
            x, f, nf, ierr = _bobyqa_bobyqb(
                calfun,
                n,
                npt,
                x,
                xl,
                xu,
                rhobeg,
                rhoend,
                maxfun,
                sl,
                su,
                trace=minqit if iprint >= 2 else None,
            )
            if iprint > 0:
                sys.stdout.write(
                    f"At return\neval: {nf:3d} fn: {f:#14.8g} par:"
                    + "".join(f" {v:#8g}" for v in x[1 : n + 1])
                    + "\n"
                )
    pp = x[1 : n + 1].copy()
    fval = float(fn(pp.copy()))
    out = {"par": pp, "fval": fval, "feval": feval, "ierr": ierr}
    if ierr > 0:
        if ierr in _MINQA_BOBYQA_MSG:
            out["ierr"], out["msg"] = _MINQA_BOBYQA_MSG[ierr]
    else:
        out["msg"] = "Normal exit from bobyqa"
    return out


# ----------------------------------------------------------------------
# NLopt LN_BOBYQA, lme4's default lmer optimizer (``nloptwrap``: nloptr with
# ``xtol_abs = ftol_abs = 1e-8, maxeval = 1e5`` and nloptr's own
# ``xtol_rel = 1e-4``). Ported from NLopt 2.10.1: ``nlopt_optimize``'s
# preparation (api/optimize.c, the bound setters in api/options.c), the
# default initial step (``nlopt_set_default_initial_step``), the rescaling
# (util/rescale.c), the stopping tests (util/stop.c) and ``bobyqa()``
# (algs/bobyqa/bobyqa.c), whose iteration is :func:`_bobyqa_bobyqb` with a
# ``stop``. NLopt is built with ``-ffp-contract=off``: nothing is fused.
# ----------------------------------------------------------------------


def _nlopt_isinf(x):
    """``nlopt_isinf`` (stop.c)."""
    return math.isinf(x)


def _nlopt_istiny(x):
    """``nlopt_istiny`` (stop.c): zero or subnormal."""
    return x == 0.0 or abs(x) < 2.2250738585072014e-308


def _nlopt_isfinite(x):
    """``nlopt_isfinite`` (stop.c)."""
    return math.isfinite(x)


def _nlopt_default_step(x, lb, ub):
    """``nlopt_set_default_initial_step`` (options.c): the per-axis initial
    step when none is given (nloptr never gives one). Returns ``dx``."""
    n = len(x)
    dx = np.empty(n)
    for i in range(n):
        step = math.inf
        if (
            not _nlopt_isinf(ub[i])
            and not _nlopt_isinf(lb[i])
            and (ub[i] - lb[i]) * 0.25 < step
            and ub[i] > lb[i]
        ):
            step = (ub[i] - lb[i]) * 0.25
        if not _nlopt_isinf(ub[i]) and ub[i] - x[i] < step and ub[i] > x[i]:
            step = (ub[i] - x[i]) * 0.75
        if not _nlopt_isinf(lb[i]) and x[i] - lb[i] < step and x[i] > lb[i]:
            step = (x[i] - lb[i]) * 0.75
        if _nlopt_isinf(step):
            if not _nlopt_isinf(ub[i]) and abs(ub[i] - x[i]) < abs(step):
                step = (ub[i] - x[i]) * 1.1
            if not _nlopt_isinf(lb[i]) and abs(x[i] - lb[i]) < abs(step):
                step = (x[i] - lb[i]) * 1.1
        if _nlopt_isinf(step) or _nlopt_istiny(step):
            step = x[i]
        if _nlopt_isinf(step) or step == 0.0:
            step = 1.0
        dx[i] = step
    return dx


def _nlopt_compute_rescaling(dx):
    """``nlopt_compute_rescaling`` (rescale.c): ``s[i] = dx[i] / dx[0]`` when
    the initial steps differ, so that ``dx[i] / s[i]`` is the same in every
    direction; all ones otherwise. ``nlopt_rescale`` divides by ``s``,
    ``nlopt_unscale`` multiplies."""
    n = len(dx)
    s = np.ones(n)
    if n == 1:
        return s
    i = 1
    while i < n and dx[i] == dx[i - 1]:
        i += 1
    if i < n:
        for i in range(1, n):
            s[i] = dx[i] / dx[0]
    return s


class _NloptStopInfo:
    """The parts of NLopt's ``nlopt_stopping`` (stop.c) BOBYQA consults:
    ``ftol`` is ``nlopt_stop_ftol`` (``relstop``), ``evals`` is
    ``nlopt_stop_evals``, ``time`` is ``nlopt_stop_time`` (``maxtime``
    seconds from construction), ``minf_max`` is the ``stopval``. Forced stops
    are not offered."""

    def __init__(
        self,
        ftol_abs=0.0,
        ftol_rel=0.0,
        xtol_rel=0.0,
        xtol_abs=None,
        maxeval=0,
        minf_max=-math.inf,
        maxtime=0.0,
    ):
        self.ftol_abs = ftol_abs
        self.ftol_rel = ftol_rel
        self.xtol_rel = xtol_rel
        self.xtol_abs = xtol_abs
        self.maxeval = maxeval
        self.minf_max = minf_max
        self.maxtime = maxtime
        self.start = time.monotonic()

    def ftol(self, f, oldf):
        if _nlopt_isinf(oldf):
            return False
        return (
            abs(f - oldf) < self.ftol_abs
            or abs(f - oldf) < self.ftol_rel * (abs(f) + abs(oldf)) * 0.5
            or (self.ftol_rel > 0 and f == oldf)
        )

    def evals(self, nevals):
        return self.maxeval > 0 and nevals >= self.maxeval

    def time(self):
        return self.maxtime > 0 and time.monotonic() - self.start >= self.maxtime


# nloptr's ``message`` for each status (nloptr.c); any other status, the
# forced stop included (its case falls through), is "Return status not
# recognized.".
_NLOPTR_MESSAGES = {
    1: "NLOPT_SUCCESS: Generic success return value.",
    2: "NLOPT_STOPVAL_REACHED: Optimization stopped because stopval (above) "
    "was reached.",
    3: "NLOPT_FTOL_REACHED: Optimization stopped because ftol_rel or ftol_abs "
    "(above) was reached.",
    4: "NLOPT_XTOL_REACHED: Optimization stopped because xtol_rel or xtol_abs "
    "(above) was reached.",
    5: "NLOPT_MAXEVAL_REACHED: Optimization stopped because maxeval (above) "
    "was reached.",
    6: "NLOPT_MAXTIME_REACHED: Optimization stopped because maxtime (above) "
    "was reached.",
    -1: "NLOPT_FAILURE: Generic failure code.",
    -2: "NLOPT_INVALID_ARGS: Invalid arguments (e.g. lower bounds are bigger "
    "than upper bounds, an unknown algorithm was specified, etcetera).",
    -3: "NLOPT_OUT_OF_MEMORY: Ran out of memory.",
    -4: "NLOPT_ROUNDOFF_LIMITED: Roundoff errors led to a breakdown of the "
    "optimization algorithm. In this case, the returned minimum may still be "
    "useful. (e.g. this error occurs in NEWUOA if one tries to achieve a "
    "tolerance too close to machine precision.)",
}


class _NloptResult:
    """What :func:`_nlopt_ln_bobyqa` returns, shaped like scipy's
    ``OptimizeResult`` (``.x``, ``.fun``, ``.nfev``, ``.success``) for the LMM
    fit path. ``status`` is NLopt's result code; ``success`` is nloptwrap's
    ``conv == 0`` (a status that is neither negative nor 5)."""

    def __init__(self, x, fun, nfev, success, message, status=None):
        self.x = x
        self.fun = fun
        self.nfev = nfev
        self.success = success
        self.message = message
        self.status = status


def _nlopt_bobyqa(npt, x, xl, xu, dx, stop, fn):
    """NLopt's ``bobyqa()`` (bobyqa.c): rescale so the initial steps ``dx``
    are equal in every direction, take ``rhobeg`` from them and ``rhoend``
    from ``xtol_rel``/``xtol_abs``, check the bounds and move X inside them,
    run the iteration with NLopt's stops, and unscale. ``x`` is overwritten
    with the result. Returns ``(rc, minf, nevals)``; ``minf`` is ``inf``
    when the arguments are refused."""
    n = len(x)
    s = _nlopt_compute_rescaling(dx)
    for j in range(n):
        if s[j] == 0 or not _nlopt_isfinite(s[j]):
            return _NLOPT_INVALID_ARGS, math.inf, 0
    x[:] = x / s
    sxl = xl / s
    sxu = xu / s
    for j in range(n):  # nlopt_reorder_bounds
        if sxl[j] > sxu[j]:
            sxl[j], sxu[j] = sxu[j], sxl[j]
    rhobeg = abs(dx[0] / s[0])
    rhoend = stop.xtol_rel * rhobeg
    if stop.xtol_abs is not None:
        for j in range(n):
            rhoend = max(rhoend, stop.xtol_abs[j] / abs(s[j]))
    rc, minf, nevals = _NLOPT_INVALID_ARGS, math.inf, 0
    if not (npt < n + 2 or npt > (n + 2) * (n + 1) // 2):
        x1 = np.concatenate(([0.0], x))
        xl1 = np.concatenate(([0.0], sxl))
        xu1 = np.concatenate(([0.0], sxu))
        sl = np.zeros(n + 1)
        su = np.zeros(n + 1)
        if not _bobyqa_start(n, x1, xl1, xu1, rhobeg, sl, su):

            def calfun(xs):  # rescale_fun: nlopt_unscale, then f
                return fn(xs * s)

            x1, minf, nevals, rc = _bobyqa_bobyqb(
                calfun, n, npt, x1, xl1, xu1, rhobeg, rhoend, 0, sl, su, stop=stop
            )
        x[:] = x1[1:]
    x[:] = x * s
    return rc, minf, nevals


def _nlopt_ln_bobyqa(
    fn,
    x0,
    lb,
    ub,
    *,
    ftol_abs=1e-8,
    ftol_rel=0.0,
    xtol_abs=1e-8,
    xtol_rel=1e-4,
    maxeval=100000,
    stopval=-math.inf,
    maxtime=0.0,
):
    """NLopt's ``nlopt_optimize`` with ``NLOPT_LN_BOBYQA``, as ``nloptr()``
    sets it up: lme4's default ``lmer`` optimizer, ``nloptwrap``.

    The defaults are what ``nloptwrap`` hands NLopt: its ``xtol_abs``,
    ``ftol_abs`` and ``maxeval``, and nloptr's for the options it leaves
    unset (``xtol_rel = 1e-4``, ``ftol_rel = 0``, ``stopval = -Inf``,
    ``maxtime = 0``, no limit). ``nloptr()``'s own evaluations at ``x0``
    are :func:`_nloptwrap`'s.
    """
    x = np.array(x0, dtype=float).ravel()
    lb = np.array(lb, dtype=float).ravel()
    ub = np.array(ub, dtype=float).ravel()
    n = x.size
    # nlopt_set_upper_bounds: a range narrower than the smallest normal
    # double closes (nlopt_set_lower_bounds, called first, sees ub = +Inf).
    for i in range(n):
        if lb[i] < ub[i] and _nlopt_istiny(ub[i] - lb[i]):
            ub[i] = lb[i]
    xtol = np.full(n, float(xtol_abs))
    # elimdim (optimize.c): coordinates with lb == ub are held at lb and
    # dropped from the problem BOBYQA sees.
    free = np.flatnonzero(lb != ub)
    fixed = np.flatnonzero(lb == ub)
    if fixed.size:
        xs = x.copy()

        def fun(x0):
            xs[fixed] = lb[fixed]
            xs[free] = x0
            return fn(xs)

    else:
        fun = fn
    xr, lbr, ubr = x[free], lb[free], ub[free]
    n0 = free.size
    if n0 == 0:
        minf = fun(xr)
        rc, nevals = _NLOPT_SUCCESS, 0
    elif np.any((lbr > ubr) | (xr < lbr) | (xr > ubr)):
        minf, rc, nevals = math.inf, _NLOPT_INVALID_ARGS, 0
    else:
        stop = _NloptStopInfo(
            ftol_abs=ftol_abs,
            ftol_rel=ftol_rel,
            xtol_rel=xtol_rel,
            xtol_abs=xtol[free],
            maxeval=int(maxeval),
            minf_max=stopval,
            maxtime=float(maxtime),
        )
        dx = _nlopt_default_step(xr, lbr, ubr)
        rc, minf, nevals = _nlopt_bobyqa(2 * n0 + 1, xr, lbr, ubr, dx, stop, fun)
    x[free] = xr
    x[fixed] = lb[fixed]
    return _NloptResult(
        x,
        float(minf),
        int(nevals),
        rc > 0 and rc != _NLOPT_MAXEVAL_REACHED,
        _NLOPTR_MESSAGES.get(rc, "Return status not recognized."),
        rc,
    )


# ----------------------------------------------------------------------
# Bounded-simplex Nelder-Mead — port of lme4's ``src/optimizer.cpp``.
#
# lme4 ships its own Nelder-Mead implementation (derived from NLopt 2.2.4's
# ``nldrmd``) for the GLMM outer optimizer. Porting it directly — rather
# than wrapping ``scipy.optimize.minimize(method="Nelder-Mead")`` — lets
# this module match lme4's iteration trajectory byte-for-byte when both
# are run with ``optimizer="Nelder_Mead"``. scipy's Nelder-Mead uses a
# different bounds-handling scheme and different default tolerances; at
# matched ``xtol`` settings the trajectories diverge after a few iterations.
#
# The port preserves lme4's state-machine layout (stages
# ``restart → postreflect → {postexpand | postcontract}``), reflection
# heuristic (``alpha=1, beta=0.5, gamm=2, delta=0.5``), and convergence
# defaults from the R wrapper (``optimizer.R:27-33``: ``maxfun=10000``,
# ``FtolAbs=1e-5``, ``XtolRel=1e-7``, etc.). ``ftol``-style convergence is
# defined in C++ but never invoked by the loop; we keep the parameter for
# parity but it's effectively unused — only ``xtol``, ``maxeval``, and
# ``minf_max`` trigger termination.
#
# References (``ref/lme4-2.0-1``):
# - ``src/optimizer.cpp`` — C++ implementation.
# - ``src/optimizer.h`` — header with ``nm_status``/``nm_stage`` enums and
#   the heuristic constants.
# - ``R/optimizer.R`` — R wrapper exposing ``Nelder_Mead()``; ``R/AllClass.R``
#   its ``NelderMead`` reference class.
# - NLopt's ``nldrmd.c`` — original algorithm by S. G. Johnson.

_NM_ALPHA = 1.0  # reflection      — optimizer.h:95
_NM_BETA = 0.5  # contraction
_NM_GAMM = 2.0  # expansion
_NM_DELTA = 0.5  # shrink


class NMStatus(IntEnum):
    """Return code from :meth:`NelderMead.newf`.

    Mirrors lme4's ``nm_status`` enum (optimizer.h:89). ``active`` means
    "continue iterating"; any other value means the optimizer has stopped.
    """

    active = 0
    x0_not_feasible = 1  # nm_x0notfeasible — raised by ctor, never returned.
    no_feasible = 2  # nm_nofeasible    — raised by ctor, never returned.
    forced = 3  # nm_forced (set_force_stop=True)
    minf_max = 4  # objective dipped below ``minf_max``
    evals = 5  # hit ``maxeval``
    fcvg = 6  # ftol convergence (unused; preserved for parity)
    xcvg = 7  # xtol convergence


class _NMStage(IntEnum):
    """Internal stage of the state machine — optimizer.h:92."""

    restart = 0
    postreflect = 1
    postexpand = 2
    postcontract = 3


def _cxx_num(v: float) -> str:
    """A double as a default ``std::ostream`` writes it: ``%g``, 6 digits."""
    return format(float(v), "g")


def _eigen_vector_text(v: np.ndarray, *, row: bool) -> str:
    """Eigen's ``operator<<`` of a vector (``IO.h`` ``print_matrix``, default
    ``IOFormat``): each coefficient right-aligned to the widest one, a row
    vector's separated by spaces, a column vector's one per line."""
    cells = [_cxx_num(t) for t in np.asarray(v, dtype=float).tolist()]
    width = max((len(c) for c in cells), default=0)
    return (" " if row else "\n").join(c.rjust(width) for c in cells)


def _nm_close(a: float, b: float) -> bool:
    """Two values are within floating-point tolerance — optimizer.cpp:30."""
    return abs(a - b) <= 1e-13 * (abs(a) + abs(b))


def _nm_relstop(vold: float, vnew: float, reltol: float, abstol: float) -> bool:
    """nl_stop's relative-stop predicate — optimizer.h:64-87."""
    if np.isinf(abs(vold)):
        return False
    return (
        abs(vnew - vold) < abstol
        or abs(vnew - vold) < reltol * (abs(vnew) + abs(vold)) * 0.5
        or (reltol > 0 and vnew == vold)
    )


class NelderMead:
    """Bounded-simplex Nelder-Mead — port of ``Nelder_Mead`` in optimizer.cpp.

    The caller drives the iteration via :meth:`xeval` (where to evaluate
    next) and :meth:`newf` (feed the function value back). After
    :meth:`newf` returns a status other than :attr:`NMStatus.active`, the
    best point is at :meth:`xpos` with value :meth:`value`. Or use the
    convenience :meth:`minimize` for the common pattern.

    Parameters
    ----------
    lb, ub
        Element-wise lower/upper bounds; ``-np.inf``/``np.inf`` for
        unbounded coordinates. ``x0`` must be feasible.
    xstep
        Initial step sizes along each coordinate. The R wrapper at
        optimizer.R:5 defaults to ``rep(0.02, n)``; lme4's Stage 1 setup
        at lmer.R:2534-2540 uses ``0.2 * [0.1; min(βSD, 10)]``.
    x0
        Initial point; must lie in ``[lb, ub]``.
    xtol_abs
        Per-coordinate absolute xtol. Defaults to ``xstep * 5e-4``, the R
        wrapper's ``xt``.
    xtol_rel, ftol_abs, ftol_rel
        Relative/absolute tolerances. ``ftol_*`` are stored but never
        consulted by the C++ implementation — included for API parity.
    maxeval
        Maximum function evaluations. Default 10000 (R wrapper default).
    minf_max
        Optimizer terminates when the function dips below this.
    iprint
        ``set_Iprint``: write the trace every ``iprint`` evaluations (0,
        the R wrapper's default, never).
    """

    def __init__(
        self,
        lb: np.ndarray,
        ub: np.ndarray,
        xstep: np.ndarray,
        x0: np.ndarray,
        *,
        xtol_abs: np.ndarray | None = None,
        ftol_abs: float = 1e-5,
        ftol_rel: float = 1e-15,
        xtol_rel: float = 1e-7,
        maxeval: int = 10000,
        minf_max: float = -np.finfo(float).max,
        iprint: int = 0,
    ):
        lb = np.asarray(lb, dtype=float)
        ub = np.asarray(ub, dtype=float)
        xstep = np.asarray(xstep, dtype=float)
        x0 = np.asarray(x0, dtype=float)
        n = x0.size
        if not n or lb.size != n or ub.size != n or xstep.size != n:
            raise ValueError("dimension mismatch")
        if np.any(x0 - lb < 0) or np.any(ub - x0 < 0):
            raise ValueError("initial x is not a feasible point")
        if xtol_abs is None:
            xtol_abs = xstep * 5e-4
        xtol_abs = np.asarray(xtol_abs, dtype=float)
        if xtol_abs.size != n:
            raise ValueError("dimension mismatch")

        pts = np.tile(x0[:, None], (1, n + 1))
        for i in range(n):
            j = i + 1
            pts[i, j] += xstep[i]
            if pts[i, j] > ub[i]:
                if ub[i] - x0[i] > abs(xstep[i]) * 0.1:
                    pts[i, j] = ub[i]
                else:
                    pts[i, j] = x0[i] - abs(xstep[i])
            if pts[i, j] < lb[i]:
                if x0[i] - lb[i] > abs(xstep[i]) * 0.1:
                    pts[i, j] = lb[i]
                else:
                    pts[i, j] = x0[i] + abs(xstep[i])
                    if pts[i, j] > ub[i]:
                        target = ub[i] if (ub[i] - x0[i] > x0[i] - lb[i]) else lb[i]
                        pts[i, j] = 0.5 * (target + x0[i])
            if _nm_close(pts[i, j], x0[i]):
                raise ValueError("cannot generate feasible simplex")

        self.lb = lb
        self.ub = ub
        self.xstep = xstep
        self.n = n
        self.pts = pts
        self.vals = np.full(n + 1, np.finfo(float).tiny, dtype=float)
        self.c = np.zeros(n)
        self.xcur = np.zeros(n)
        self.xeval_ = x0.copy()
        self.x = x0.copy()
        self.minf = np.inf
        self.stage = _NMStage.restart
        self.init_pos = 0
        self.xtol_abs = xtol_abs
        self.ftol_abs = ftol_abs
        self.ftol_rel = ftol_rel
        self.xtol_rel = xtol_rel
        self.maxeval = maxeval
        self.minf_max = minf_max
        self.nevals = 0
        self.verb = int(iprint)
        self.force_stop = False
        self._f_old = 0.0
        self._fh = 0.0
        self._fl = 0.0
        self._ih = 0
        self._il = 0

    def xeval(self) -> np.ndarray:
        """Where to evaluate the objective next."""
        return self.xeval_

    def xpos(self) -> np.ndarray:
        """Best parameter vector found so far."""
        return self.x

    def value(self) -> float:
        """Best function value found so far."""
        return self.minf

    def set_force_stop(self, stop: bool) -> None:
        """Request early termination on next :meth:`newf`."""
        self.force_stop = stop

    def newf(self, f: float) -> NMStatus:
        """Install ``f = objective(xeval())`` and step the state machine.

        Port of ``Nelder_Mead::newf`` (optimizer.cpp:101-141), with its
        trace: every ``iprint`` evaluations the best value and point so
        far, and at ``iprint == 1`` the reason for each return.
        """
        self.nevals += 1
        if self.verb > 0 and self.nevals % self.verb == 0:
            sys.stdout.write(
                f"(NM) {self.nevals}: f = {_cxx_num(self.minf)} at "
                f"{_eigen_vector_text(self.x, row=True)}\n"
            )
        if self.force_stop:
            if self.verb == 1:
                sys.stdout.write("(NM) stop_forced\n")
            return NMStatus.forced
        if f < self.minf:
            self.minf = f
            self.x = self.xeval_.copy()
            if self.minf < self.minf_max:
                if self.verb == 1:
                    sys.stdout.write(
                        f"(NM) nm_minf_max: {_cxx_num(self.minf)}, "
                        f"{_cxx_num(self.minf_max)}, "
                        f"{_eigen_vector_text(self.x, row=False)}\n"
                    )
                return NMStatus.minf_max
        if self.maxeval > 0 and self.nevals > self.maxeval:
            if self.verb == 1:
                sys.stdout.write("(NM) nm_evals\n")
            return NMStatus.evals
        if self.init_pos <= self.n:
            if self.verb == 1:
                sys.stdout.write("(NM) init_pos <= d_n\n")
            return self._init(f)
        if self.stage == _NMStage.restart:
            return self._restart(f)
        elif self.stage == _NMStage.postreflect:
            return self._postreflect(f)
        elif self.stage == _NMStage.postexpand:
            return self._postexpand(f)
        elif self.stage == _NMStage.postcontract:
            return self._postcontract(f)
        return NMStatus.active

    def minimize(self, fn: Callable[[np.ndarray], float]) -> NMStatus:
        """Run the optimizer to a stopping condition, calling ``fn`` each step."""
        while True:
            f = fn(self.xeval_)
            status = self.newf(f)
            if status != NMStatus.active:
                return status

    def _init(self, f: float) -> NMStatus:
        """Fill ``vals[init_pos]`` and queue the next simplex vertex
        (optimizer.cpp:150-156)."""
        if self.init_pos > self.n:
            raise RuntimeError("init called after n+1 evaluations")
        self.vals[self.init_pos] = f
        self.init_pos += 1
        if self.init_pos > self.n:
            return self._restart(f)
        self.xeval_ = self.pts[:, self.init_pos].copy()
        return NMStatus.active

    def _restart(self, f: float) -> NMStatus:
        """Recompute high/low/centroid, check x-convergence, reflect
        (optimizer.cpp:167-192). The low and high are Eigen's
        ``minCoeff``/``maxCoeff`` visitors (the first value, replaced only by
        a strictly lower/higher one), the centroid sums the points' rows left
        to right, and each row's largest deviation is a left-to-right
        ``std::max``, as lme4's Eigen does them without vectorization."""
        vals = self.vals.tolist()
        self._il, self._ih = 0, 0
        for i in range(1, len(vals)):
            if vals[i] < vals[self._il]:
                self._il = i
            if vals[i] > vals[self._ih]:
                self._ih = i
        self._fl = vals[self._il]
        self._fh = vals[self._ih]
        rowsum = self.pts[:, 0].copy()
        for j in range(1, self.n + 1):
            rowsum = rowsum + self.pts[:, j]
        self.c = (rowsum - self.pts[:, self._ih]) / self.n
        absdev = np.abs(self.pts - self.c[:, None])
        deviations = absdev[:, 0].copy()
        for j in range(1, self.n + 1):
            col = absdev[:, j]
            deviations = np.where(deviations < col, col, deviations)
        if self._x_conv(np.zeros(self.n), deviations):
            return NMStatus.xcvg
        if not self._reflectpt(self.xcur, self.c, _NM_ALPHA, self.pts[:, self._ih]):
            return NMStatus.xcvg
        self.xeval_ = self.xcur.copy()
        self.stage = _NMStage.postreflect
        return NMStatus.active

    def _postreflect(self, f: float) -> NMStatus:
        """Decide what to do with the reflected point — port of
        ``Nelder_Mead::postreflect`` (optimizer.cpp:194-219)."""
        if f < self._fl:
            if not self._reflectpt(
                self.xeval_, self.c, _NM_GAMM, self.pts[:, self._ih]
            ):
                return NMStatus.xcvg
            self.stage = _NMStage.postexpand
            self._f_old = f
            return NMStatus.active
        if f < self._fh:
            self.vals[self._ih] = f
            self.pts[:, self._ih] = self.xeval_
            return self._restart(f)
        scale = -_NM_BETA if self._fh <= f else _NM_BETA
        if not self._reflectpt(self.xcur, self.c, scale, self.pts[:, self._ih]):
            return NMStatus.xcvg
        self._f_old = f
        self.xeval_ = self.xcur.copy()
        self.stage = _NMStage.postcontract
        return NMStatus.active

    def _postexpand(self, f: float) -> NMStatus:
        """Did expansion improve? Port of ``postexpand`` (optimizer.cpp:221-235)."""
        if f < self.vals[self._ih]:
            self.pts[:, self._ih] = self.xeval_
            self.vals[self._ih] = f
        else:
            self.pts[:, self._ih] = self.xcur
            self.vals[self._ih] = self._f_old
        return self._restart(f)

    def _postcontract(self, f: float) -> NMStatus:
        """Did contraction improve? Port of ``postcontract`` (optimizer.cpp:237-256)."""
        if f < self._f_old and f < self._fh:
            self.pts[:, self._ih] = self.xeval_
            self.vals[self._ih] = f
            return self._restart(f)
        best = self.pts[:, self._il].copy()
        for i in range(self.n + 1):
            if i != self._il:
                if not self._reflectpt(
                    self.xeval_, best, -_NM_DELTA, self.pts[:, i].copy()
                ):
                    return NMStatus.xcvg
                self.pts[:, i] = self.xeval_
        self.init_pos = 0
        self.xeval_ = self.pts[:, 0].copy()
        return NMStatus.active

    def _reflectpt(
        self, xnew: np.ndarray, c: np.ndarray, scale: float, xold: np.ndarray
    ) -> bool:
        """``xnew = clip(c + scale·(c − xold), lb, ub)`` (optimizer.cpp:269-289)."""
        np.copyto(xnew, c + scale * (c - xold))
        equalc = True
        equalold = True
        for i in range(self.n):
            newx = min(max(xnew[i], self.lb[i]), self.ub[i])
            equalc = equalc and _nm_close(newx, c[i])
            equalold = equalold and _nm_close(newx, xold[i])
            xnew[i] = newx
        return not (equalc or equalold)

    def _x_conv(self, x: np.ndarray, oldx: np.ndarray) -> bool:
        """All coordinates pass relstop — port of ``nl_stop::x`` (optimizer.cpp:299)."""
        for i in range(x.size):
            if not _nm_relstop(oldx[i], x[i], self.xtol_rel, self.xtol_abs[i]):
                return False
        return True


def _resolve_lme_family(family) -> Family:
    """glmer's family intake (modular.R:725-734): a string is the family
    function of that name (``get(family, mode = "function")``), a function
    is called, and a quasi family stops."""
    if family is None:
        return Gaussian()
    if isinstance(family, str):
        family = _family_mod._r_get_family(family)
    if isinstance(family, Family):
        if isinstance(family, _family_mod.Quasi):
            raise ValueError('"quasi" families cannot be used in glmer')  # noqa: TRY004 - quasi is a valid Family; this rejects a supported type
        return family
    if callable(family):
        result = family()
        if isinstance(result, Family):
            if isinstance(result, _family_mod.Quasi):
                raise ValueError('"quasi" families cannot be used in glmer')  # noqa: TRY004 - quasi is a valid Family; this rejects a supported type
            return result
        raise TypeError(
            f"family must resolve to a Family instance; calling {family!r} "
            f"returned {type(result).__name__}"
        )
    raise TypeError(
        f"family must be None, a Family instance, a Family class, or a "
        f"name string; got {type(family).__name__}"
    )


def _validate_nagq(nAGQ: int) -> int:
    """Validate ``nAGQ=`` per lme4 (modular.R:980-987)."""
    try:
        n = int(nAGQ)
    except (TypeError, ValueError):
        raise ValueError(f"nAGQ must be an integer; got {nAGQ!r}")
    if n != nAGQ:
        raise ValueError(f"nAGQ must be an integer; got {nAGQ!r}")
    if n < 0 or n > 100:
        raise ValueError(f"nAGQ must be in [0, 100]; got {n}")
    # nAGQ > 1 (adaptive Gauss-Hermite) is supported. The
    # single-scalar-RE constraint (modular.R:918-920) is enforced at fit time
    # in _fit_glmm_from_components, where the RE structure is available.
    return n


_GLMER_CONTROL_DEFAULTS = {
    "optimizer": ["bobyqa", "Nelder_Mead"],
    "restart_edge": False,  # lmer-only, deferred
    "boundary.tol": 1e-5,  # deferred
    "calc.derivs": None,  # lme4 NULL → smart rule (resolved in __init__)
    "use.last.params": False,
    "sparseX": False,  # lme4 no-op (warns); accepted for parity
    "standardize.X": False,  # autoscale sibling, deferred
    "autoscale": None,  # deferred
    "tolPwrss": 1e-7,
    "compDev": True,
    "nAGQ0initStep": True,
    "optCtrl": {},  # Nelder_Mead kwargs (maxfun, XtolRel, etc.)
    "check.nobs.vs.rankZ": "ignore",
    "check.nobs.vs.nlev": "stop",
    "check.nlev.gtreq.5": "ignore",
    "check.nlev.gtr.1": "stop",
    "check.nobs.vs.nRE": "stop",
    "check.rankX": "message+drop.cols",
    "check.scaleX": "warning",
    "check.formula.LHS": "stop",
    "check.response.not.const": "stop",
    "check.conv.nobsmax": 1e4,
    "check.conv.nparmax": 20,  # glmer default (lmer is 10)
    "check.conv.grad": {"action": "warning", "tol": 2e-3, "relTol": None},
    "check.conv.singular": {"action": "message", "tol": 1e-4},
    "check.conv.hess": {"action": "warning", "tol": 1e-6},
}


_GLMER_CHECK_CONV = {
    k: _GLMER_CONTROL_DEFAULTS[k]
    for k in (
        "check.conv.nobsmax",
        "check.conv.nparmax",
        "check.conv.grad",
        "check.conv.singular",
        "check.conv.hess",
    )
}

_PORTED_OPTIMIZERS = ("bobyqa", "Nelder_Mead")


def _normalize_optimizer_chain(optimizer) -> list:
    """Normalize ``glmerControl(optimizer=)`` to a ``[stage0, stage1]`` chain.
    (lmerControl.R:109-112). Each stage must name a ported optimizer
    """
    if isinstance(optimizer, str):
        chain = [optimizer, optimizer]
    else:
        chain = list(optimizer)
        if len(chain) == 1:
            chain = [chain[0], chain[0]]
    if len(chain) != 2:
        raise ValueError(
            f"optimizer= must be a string or a length-1/2 sequence; got {optimizer!r}"
        )
    bad = [o for o in chain if o not in _PORTED_OPTIMIZERS]
    if bad:
        raise NotImplementedError(
            f"optimizer={optimizer!r}: only {list(_PORTED_OPTIMIZERS)} are "
            f"ported (unsupported: {bad}). nloptwrap / optimx / L-BFGS-B "
            f"require a separate optimizer port."
        )
    return chain


_LMER_PORTED_OPTIMIZERS = ("nloptwrap", "bobyqa", "Nelder_Mead")

# lmer (Gaussian-identity LMM) control defaults. lme4 splits lmerControl
# (lmerControl.R:65-185) from glmerControl: the default optimizer is the
# single ``nloptwrap`` (NLopt LN_BOBYQA), ``restart_edge`` defaults TRUE, and
# ``check.conv.nparmax`` is 10 (glmer's is 20). The glmer-only inner-loop keys
# (tolPwrss / compDev / nAGQ0initStep / check.response.not.const) are carried
# here inertly so the shared ``__init__`` plumbing still finds them; they have
# no effect on the LMM fit path.
_LMER_CONTROL_DEFAULTS = {
    **_GLMER_CONTROL_DEFAULTS,
    "optimizer": "nloptwrap",
    "restart_edge": True,
    "check.conv.nparmax": 10,
}

_GLMER_ONLY_CONTROL_KEYS = frozenset(
    {"tolPwrss", "compDev", "nAGQ0initStep", "check.response.not.const"}
)


def _normalize_lmer_optimizer(optimizer) -> str:
    """Normalize ``lmerControl(optimizer=)`` to a single ported optimizer name."""
    if isinstance(optimizer, str):
        name = optimizer
    else:
        chain = list(optimizer)
        if len(chain) != 1:
            raise ValueError(f"lmer uses a single optimizer; got {optimizer!r}")
        name = chain[0]
    if name not in _LMER_PORTED_OPTIMIZERS:
        raise NotImplementedError(
            f"optimizer={optimizer!r}: lmer supports "
            f"{list(_LMER_PORTED_OPTIMIZERS)} (nloptwrap is lme4's default). "
            f"nlminbwrap / optimx / custom functions need a separate port."
        )
    return name


# lme4's R-level Nelder_Mead return code for each ``nm_status``
# (``NelderMead_newf``, src/external.cpp).
_NM_R_CODE = {
    NMStatus.evals: -4,
    NMStatus.forced: -3,
    NMStatus.no_feasible: -2,
    NMStatus.x0_not_feasible: -1,
    NMStatus.active: 0,
    NMStatus.minf_max: 1,
    NMStatus.fcvg: 2,
    NMStatus.xcvg: 3,
}


def _r_match_formals(supplied: dict, formals: tuple[str, ...]) -> tuple[dict, dict]:
    """R's matching of named arguments to a closure whose formals end in
    ``...`` (``matchArgs``, match.c): exact names first, then each formal
    still unmatched takes the argument whose name is a prefix of it; the
    rest go to ``...``. An argument prefixing two formals, or two arguments
    one formal, is R's error."""
    tags = list(supplied)
    used = dict.fromkeys(tags, 0)
    out = {}
    for f in formals:
        if f in supplied:
            out[f] = supplied[f]
            used[f] = 2
    for f in formals:
        if f in out:
            continue
        for i, t in enumerate(tags, start=1):
            if used[t] != 2 and f.startswith(t):
                if used[t]:
                    raise ValueError(f"argument {i} matches multiple formal arguments")
                if f in out:
                    raise ValueError(
                        f'formal argument "{f}" matched by multiple actual arguments'
                    )
                out[f] = supplied[t]
                used[t] = 1
    return out, {t: supplied[t] for t in tags if not used[t]}


def _lme4_nelder_mead(fn, par, lower=None, upper=None, control=None):
    """lme4's ``Nelder_Mead()`` (``R/optimizer.R``) over :class:`NelderMead`.

    ``lower`` and ``upper`` default to ``-Inf``/``Inf`` for every coordinate
    and otherwise have ``par``'s length. ``control`` takes R's names, matched
    as R matches arguments (exactly, then by a unique prefix): ``xst``
    (default 0.02 per coordinate), ``xt`` (default ``xst * 5e-4``),
    ``verbose`` (0, 1, 2, 3 print every 0, 20, 10, 1 evaluations),
    ``iprint``, ``maxfun``, ``FtolAbs``, ``FtolRel``, ``XtolRel``,
    ``MinfMax``, ``warnOnly``. ``XtolRel`` is accepted and not used: the R
    wrapper never passes it to the C++ optimizer, which keeps ``nl_stop``'s
    1e-7. Returns R's list as a dict: ``fval``, ``par``, ``convergence``,
    ``NM.result``, ``message``, ``control`` and ``feval`` (the number of
    evaluations).
    """
    par = np.array(par, dtype=float).ravel()
    n = par.size
    lower = (
        np.full(n, -math.inf) if lower is None else np.array(lower, dtype=float).ravel()
    )
    upper = (
        np.full(n, math.inf) if upper is None else np.array(upper, dtype=float).ravel()
    )
    control = dict(control or {})
    xst = control.pop("xst", None)
    xst = np.full(n, 0.02) if xst is None else np.array(xst, dtype=float).ravel()
    xt = control.pop("xt", None)
    xt = xst * 5e-4 if xt is None else np.array(xt, dtype=float).ravel()
    verbose = control.pop("verbose", None)
    if verbose is None:
        verbose = 0
    if control.get("iprint") is None:
        v = min(float(verbose), 3.0)
        control.pop("iprint", None)
        if v.is_integer() and v >= 0:
            control["iprint"] = {0: 0, 1: 20, 2: 10, 3: 1}[int(v)]
    if not callable(fn):
        raise TypeError("is.function(fn) is not TRUE")
    if n != lower.size:
        raise ValueError(
            "(n <- length(par <- as.numeric(par))) == "
            "length(lower <- as.numeric(lower)) is not TRUE"
        )
    if upper.size != n:
        raise ValueError("length(upper <- as.numeric(upper)) == n is not TRUE")
    if xst.size != n:
        raise ValueError("length(xst <- as.numeric(xst)) == n is not TRUE")
    if not np.all(xst != 0):
        raise ValueError("all(xst != 0) is not TRUE")
    if xt.size != n:
        raise ValueError("length(xt <- as.numeric(xt)) == n is not TRUE")
    # NelderMead$new (AllClass.R)
    for ok, expr in (
        (n > 0, "(n <- length(lower <- as.numeric(lower))) > 0L"),
        (np.all(lower < upper), "all(lower < upper)"),
        (np.all(par >= lower), "all(x0 >= lower)"),
        (np.all(par <= upper), "all(x0 <= upper)"),
        (np.all(np.isfinite(par)), "all(is.finite(x0))"),
        (np.all(xt > 0), "all(xt > 0)"),
    ):
        if not ok:
            raise ValueError(f"{expr} is not TRUE")
    formals = (
        "iprint",
        "maxfun",
        "FtolAbs",
        "FtolRel",
        "XtolRel",
        "MinfMax",
        "warnOnly",
    )
    given, dots = _r_match_formals(control, formals)
    if dots:
        warnings.warn("unused control arguments ignored", stacklevel=2)
    cc = {
        "iprint": 0,
        "maxfun": 10000,
        "FtolAbs": 1e-5,
        "FtolRel": 1e-15,
        "XtolRel": 1e-7,
        "MinfMax": -float(np.finfo(float).max),
        "warnOnly": False,
    }
    cc.update(given)
    nm = NelderMead(
        lower,
        upper,
        xst,
        par,
        xtol_abs=xt,
        ftol_abs=float(cc["FtolAbs"]),
        ftol_rel=float(cc["FtolRel"]),
        maxeval=int(cc["maxfun"]),
        minf_max=float(cc["MinfMax"]),
        iprint=int(cc["iprint"]),
    )
    it = 0
    while True:
        it += 1
        res = _NM_R_CODE[nm.newf(float(fn(nm.xeval().copy())))]
        if res != 0:
            break
    cmsg = "reached max evaluations"
    if res == -4:
        cmsg = f"failure to converge in {int(cc['maxfun'])} evaluations"
        warnings.warn(cmsg, stacklevel=2)
        res = 4
    msgvec = {
        -3: "nm_forced",
        -2: "cannot generate a feasible simplex",
        -1: "initial x is not feasible",
        0: "active",
        1: "objective function went below allowed minimum",
        2: "objective function values converged to within tolerance",
        3: "parameter values converged to within tolerance",
        4: cmsg,
    }
    if res < 0:
        if cc["warnOnly"]:
            warnings.warn(msgvec[res], stacklevel=2)
        else:
            raise RuntimeError(msgvec[res])
    return {
        "fval": float(nm.value()),
        "par": nm.xpos().copy(),
        "convergence": min(0, res),
        "NM.result": res,
        "message": msgvec[res],
        "control": {**cc, "xst": xst, "xt": xt},
        "feval": it,
    }


def _nloptwrap(fn, par, lower=-math.inf, upper=math.inf, control=None):
    """lme4's ``nloptwrap`` (``R/utilities.R``) over ``nloptr()``.

    nloptwrap fills ``algorithm = "NLOPT_LN_BOBYQA"``, ``xtol_abs = 1e-8``,
    ``ftol_abs = 1e-8`` and ``maxeval = 1e5`` where ``control`` leaves them
    unset; ``nloptr()`` keeps only the option names it knows. It evaluates
    ``fn(par)`` (its list-or-not test of ``eval_f``), warns on
    ``check_derivatives`` (BOBYQA uses no gradient), then ``is.nloptr``
    refuses a ``par`` outside the bounds and evaluates ``fn(par)`` again for
    its NA check. With ``print_level >= 1`` each evaluation NLopt makes
    writes nloptr's trace (its number and value, from 3 also the point).
    Returns R's list as a dict: ``par``, ``fval``, ``feval`` (NLopt's
    count), ``conv`` (the status when negative or 5, else 0) and
    ``message``.
    """
    par = np.array(par, dtype=float).ravel()
    n = par.size
    lower = np.resize(np.array(lower, dtype=float).ravel(), n)
    upper = np.resize(np.array(upper, dtype=float).ravel(), n)
    control = dict(control or {})
    for k, v in (
        ("algorithm", "NLOPT_LN_BOBYQA"),
        ("xtol_abs", 1e-8),
        ("ftol_abs", 1e-8),
        ("maxeval", 1e5),
    ):
        if control.get(k) is None:
            control[k] = v
    if control["algorithm"] != "NLOPT_LN_BOBYQA":
        raise NotImplementedError(
            f"nloptwrap algorithm={control['algorithm']!r}: only "
            f"'NLOPT_LN_BOBYQA' (lme4's lmer default) is ported"
        )
    fn(par.copy())
    if control.get("check_derivatives"):
        warnings.warn(
            f"Skipping derivative checker because algorithm "
            f"'{control['algorithm']}' does not use gradients.",
            stacklevel=2,
        )
    if np.any(par < lower):
        raise ValueError("at least one element in x0 < lb")
    if np.any(par > upper):
        raise ValueError("at least one element in x0 > ub")
    if np.isnan(float(fn(par.copy()))):
        raise ValueError("objective in x0 returns NA")
    print_level = int(control.get("print_level", 0))
    objective = fn
    if print_level >= 1:
        iterations = 0

        def objective(x):
            # nloptr.c's func_objective: the count, the point, the value.
            nonlocal iterations
            iterations += 1
            sys.stdout.write(f"iteration: {iterations}\n")
            if print_level >= 3:
                sys.stdout.write(
                    f"\tx = {x[0]:f}\n"
                    if n == 1
                    else "\tx = (" + ", ".join(f"{v:f}" for v in x) + ")\n"
                )
            f = fn(x)
            sys.stdout.write(f"\tf(x) = {float(f):f}\n")
            return f

    res = _nlopt_ln_bobyqa(
        objective,
        par,
        lower,
        upper,
        ftol_abs=float(control["ftol_abs"]),
        ftol_rel=float(control.get("ftol_rel", 0.0)),
        xtol_abs=float(control["xtol_abs"]),
        xtol_rel=float(control.get("xtol_rel", 1e-4)),
        maxeval=int(control["maxeval"]),
        stopval=float(control.get("stopval", -math.inf)),
        maxtime=float(control.get("maxtime", 0.0)),
    )
    status = int(res.status)
    return {
        "par": np.asarray(res.x, dtype=float),
        "fval": float(res.fun),
        "feval": int(res.nfev),
        "conv": status if (status < 0 or status == _NLOPT_MAXEVAL_REACHED) else 0,
        "message": res.message,
    }


_OPTIMIZERS = {
    "bobyqa": _minqa_bobyqa,
    "Nelder_Mead": _lme4_nelder_mead,
    "nloptwrap": _nloptwrap,
}


def _get_conv(opt):
    """lme4's ``getConv``: ``conv`` if the optimizer returned one, else
    ``convergence``."""
    return opt["conv"] if opt.get("conv") is not None else opt.get("convergence")


def _get_msg(opt):
    """lme4's ``getMsg``: ``msg``, else ``message``, else ``""``."""
    if opt.get("msg") is not None:
        return opt["msg"]
    if opt.get("message") is not None:
        return opt["message"]
    return ""


def _optwrap(
    optimizer,
    fn,
    par,
    lower=-math.inf,
    upper=math.inf,
    control=None,
    *,
    adj=False,
    calc_derivs=True,
    force_calc_derivs=False,
    use_last_params=False,
    verbose=0,
    beta_sd=None,
    last_theta=None,
):
    """lme4's ``optwrap`` (``R/lmer.R``): run ``optimizer`` on ``fn`` from
    ``par``, then the numerical derivatives and the closing evaluation.

    ``adj`` (glmer's second stage) gives bobyqa ``rhobeg = 2e-4`` and
    ``rhoend = 2e-7`` and Nelder_Mead the steps ``0.2 * c(0.1 per θ,
    min(βSD, 10))`` where ``control`` leaves them unset; ``beta_sd()`` is
    ``sqrt(diag(pp$unsc()))``. bobyqa starts from 0.001 everywhere when
    every start is 0. A nonzero convergence code warns. ``deriv12`` runs
    with no bounds and no ``fx`` (no wrapped optimizer returns ``value``),
    when ``force_calc_derivs`` or when ``calc_derivs`` and the optimum is at
    least ``getSingTol()`` = 1e-4 from every bound. ``fn(opt$par)`` closes,
    or with ``use_last_params`` ``fn`` at ``opt$par`` with the θ of the last
    evaluation before ``deriv12`` (``last_theta()``, ``pp$theta``).
    Returns ``opt`` with ``derivs`` (``None`` or ``(gradient, Hessian)``),
    ``warnings``, ``optimizer`` and ``control`` added.
    """
    if calc_derivs is None:
        calc_derivs = True
    control = dict(control or {})
    par = np.array(par, dtype=float).ravel()
    n = par.size
    lower = np.resize(np.array(lower, dtype=float).ravel(), n)
    upper = np.resize(np.array(upper, dtype=float).ravel(), n)
    if adj:
        if optimizer == "bobyqa":
            if not isinstance(control.get("rhobeg"), (int, float)):
                control["rhobeg"] = 0.0002
            if not isinstance(control.get("rhoend"), (int, float)):
                control["rhoend"] = 2e-7
        elif optimizer == "Nelder_Mead":
            if control.get("xst") is None:
                bsd = np.asarray(beta_sd(), dtype=float)
                xst0 = np.full(n - bsd.size, 0.1)
                xst1 = np.minimum(bsd, 10.0)
                control["xst"] = 0.2 * np.concatenate([xst0, xst1])
            if control.get("xt") is None:
                control["xt"] = control["xst"] * 5e-4
    if optimizer == "bobyqa":
        if np.all(par == 0):
            par[:] = 0.001
        if not isinstance(control.get("iprint"), (int, float)):
            control["iprint"] = min(int(verbose), 3)
    elif optimizer == "Nelder_Mead":
        control["verbose"] = verbose
    elif optimizer == "nloptwrap":
        control["print_level"] = min(float(verbose), 3)
    optfun = _OPTIMIZERS.get(optimizer)
    if optfun is None:
        raise NotImplementedError(
            f"optimizer {optimizer!r}: one of {sorted(_OPTIMIZERS)} is ported"
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt = optfun(fn, par, lower, upper, control)
    cur_warnings = [str(w.message) for w in caught]
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if optimizer == "bobyqa":
        opt["convergence"] = opt["ierr"]
    elif optimizer == "Nelder_Mead" and opt["NM.result"] == 4:
        opt["convergence"] = 4
    optconv = _get_conv(opt)
    if optconv != 0:
        # optwrap's `curWarnings <<- append(curWarnings, list(wmsg))` sits in
        # optwrap's own body, so `<<-` assigns outside its frame and this
        # message is not among the warnings optwrap returns.
        warnings.warn(
            f"convergence code {optconv} from {optimizer}: {_get_msg(opt)}",
            stacklevel=2,
        )
    opar = opt["par"]
    singular = (
        min(np.min(opar - lower), np.min(upper - opar)) < 1e-4 if n > 0 else False
    )
    derivs = None
    if force_calc_derivs or (calc_derivs and not singular):
        if use_last_params:
            orig_pars = opar.copy()
            orig_theta = np.array(last_theta(), dtype=float)
            orig_pars[: orig_theta.size] = orig_theta
        if verbose > 10:
            sys.stdout.write("computing derivatives\n")
        derivs = _deriv12(fn, opar)
        if use_last_params:
            fn(orig_pars)
    if not use_last_params:
        fn(opar.copy())
    opt["derivs"] = derivs
    opt["warnings"] = cur_warnings
    opt["optimizer"] = optimizer
    opt["control"] = control
    return opt


_CHECKCONV_HELP = "\n  See ?lme4::convergence and ?lme4::troubleshooting."


def _check_ctrl_levels(cstr, val, small_ok=False):
    """lme4's ``checkCtrlLevels`` (``R/modular.R``): ``val`` must be one of
    the four action levels (with ``small_ok``, also each with ``Small``
    appended)."""
    bvals = ["message", "warning", "stop", "ignore"]
    if small_ok:
        bvals = bvals + [b + "Small" for b in bvals]
    if val is not None and val not in bvals:
        opts = ",".join(f"\u2018{b}\u2019" for b in bvals)
        raise ValueError(
            f"invalid control level \u2018{val}\u2019 in {cstr}: valid options are "
            f"{{{opts}}}"
        )


def _check_hess(H, tol, hesstype=""):
    """lme4's ``checkHess`` (``R/checkConv.R``). Returns R's list as a dict:
    ``code`` (a list, R's vector; ``[0]`` when nothing triggers),
    ``messages`` and, for a positive definite ``H``, ``cond.H``. The
    eigenvalues are ``eigen(H, symmetric = TRUE, only.values = TRUE)``
    (:func:`r_eigen`), whose error is code -6, and the singularity test is
    ``chol(H)`` (:func:`r_chol`)."""
    res = {"code": [], "messages": []}
    H = np.asarray(H, dtype=float)
    try:
        evd = r_eigen(H, only_values=True)
    except (ValueError, np.linalg.LinAlgError):
        evd = None
    if evd is None:
        res["code"] = [-6]
        res["messages"] = ["Problem with Hessian check (infinite or missing values?)"]
    else:
        negative = int(np.sum(evd < -tol))
        if negative:
            res["code"] = [-3]
            res["messages"] = [
                f"Model failed to converge: degenerate {hesstype} Hessian with "
                f"{negative} negative eigenvalues" + _CHECKCONV_HELP
            ]
        else:
            zero = int(np.sum(np.abs(evd) < tol))
            chol_fails = False
            if not zero:
                try:
                    r_chol(H)
                except (ValueError, np.linalg.LinAlgError):
                    chol_fails = True
            if zero or chol_fails:
                res["code"] = [-4]
                res["messages"] = [
                    (
                        f"{hesstype} Hessian is numerically singular: "
                        "parameters are not uniquely determined"
                    )
                ]
            else:
                res["cond.H"] = float(evd.max() / evd.min())
                if evd.max() * tol > 1:
                    res["code"].append(2)
                    res["messages"].append(
                        "Model is nearly unidentifiable: very large eigenvalue"
                        "\n - Rescale variables?"
                    )
                if evd.min() / evd.max() < tol:
                    res["code"].append(3)
                    if 5 not in res["code"]:
                        res["messages"].append(
                            "Model is nearly unidentifiable: large eigenvalue ratio"
                            "\n - Rescale variables?"
                        )
    if len(res["code"]) == 0:
        res["code"] = [0]
    return res


def _vcov_mermod(unsc, sigm, hessian, ntheta, use_hessian=None, correlation=False):
    """lme4's ``vcov.merMod`` (``R/lmer.R``) with ``full = FALSE``, before
    ``scale_vcov``: ``V = sigm^2 * pp$unsc()``; when the optimizer's
    ``hessian`` covers more than the ``ntheta`` covariance parameters (a
    GLMM's stage 2 with ``calc.derivs``), ``calc.vcov.hess``'s ``solve(h)``
    (:func:`r_solve`; its error is an NA matrix), the fixed-effect block
    ``h + t(h)``, bad when it holds an NA or a non-positive eigenvalue
    (:func:`r_eigen`), and, with ``use_hessian`` (by default whenever that
    Hessian exists), that block in place of ``V``. R's warnings for an RX
    estimate that differs, for falling back to it, and for ``as(V,
    "dpoMatrix")`` failing (``Cholesky(perm = FALSE)`` of the upper
    triangle, :func:`r_chol`), which returns an NA matrix. ``V`` from
    ``unsc`` is exactly symmetric, so ``.M2sym``'s ``isSymmetric`` holds;
    the Hessian block is a ``dsyMatrix`` and skips it. With
    ``correlation``, the NA matrix stops where R attaches its
    ``corMatrix``."""
    hess_avail = hessian is not None and np.asarray(hessian).shape[0] > ntheta
    if use_hessian is None:
        use_hessian = hess_avail
    if use_hessian and not hess_avail:
        raise ValueError("'use.hessian'=TRUE specified, but Hessian is unavailable")
    V = (sigm * sigm) * np.asarray(unsc, dtype=float)
    bad_v_hess = False
    v_hess = None
    if hess_avail:
        h = np.asarray(hessian, dtype=float)
        try:
            hinv = r_solve(h)
        except (ValueError, np.linalg.LinAlgError):
            hinv = np.full(h.shape, np.nan)
        hinv = hinv[ntheta:, ntheta:]
        v_hess = hinv + hinv.T
        bad_v_hess = bool(np.any(np.isnan(v_hess)))
        if not bad_v_hess:
            e_hess = r_eigen(v_hess, only_values=True)
            if np.min(e_hess) <= 0:
                bad_v_hess = True
    if not use_hessian and hess_avail and not bad_v_hess:
        var_hess_tol = 1e-4
        with np.errstate(invalid="ignore"):
            diff = np.abs(V - v_hess)
            lim = var_hess_tol * v_hess
        na = np.isnan(diff) | np.isnan(lim)
        if not np.any((diff > lim) & ~na) and np.any(na):
            # any() is NA and the if() stops.
            raise ValueError("missing value where TRUE/FALSE needed")
        if np.any((diff > lim) & ~na):
            warnings.warn(
                "variance-covariance matrix computed from finite-difference "
                "Hessian\nand from RX differ by >1e-04: consider "
                "'use.hessian=TRUE'",
                stacklevel=3,
            )
    if use_hessian:
        if not bad_v_hess:
            V = v_hess
        else:
            warnings.warn(
                "variance-covariance matrix computed from finite-difference "
                "Hessian is\nnot positive definite or contains NA values: "
                "falling back to var-cov estimated from RX",
                stacklevel=3,
            )
    if V.shape[0] > 0:
        try:
            r_chol(V)
        except (ValueError, np.linalg.LinAlgError):
            warnings.warn(
                "Computed variance-covariance matrix problem: not a positive "
                "definite matrix (and positive semidefiniteness is not "
                "checked);\nreturning NA matrix",
                stacklevel=3,
            )
            V = np.full(V.shape, np.nan)
            if correlation:
                # rr@factors$correlation <- if (!is.na(sigm)) as(rr,
                # "corMatrix") else rr, on a base matrix.
                if np.isnan(sigm):
                    raise ValueError(
                        'no applicable method for `@` applied to an object of class "matrix"'
                    )
                raise ValueError(
                    "not a positive definite matrix (and positive "
                    "semidefiniteness is not checked)"
                )
    return V


def _check_conv_act(cc, cstr, wstr, levels=("message", "warning", "stop")):
    """The ``switch(cc, ...)`` that ends each check of ``checkConv``: the
    ``levels`` that check offers (``message`` prints to stderr, ``warning``
    warns, ``stop`` raises); any other level is R's ``unknown check level``
    error."""
    if cc == "message" and "message" in levels:
        message(wstr)
    elif cc == "warning":
        warnings.warn(wstr, stacklevel=3)
    elif cc == "stop":
        raise RuntimeError(wstr)
    else:
        raise ValueError(f"unknown check level for '{cstr}'")


def _check_conv(derivs, coefs, ctrl, lbound, ubound=None, nobs=None, ndim=None):
    """lme4's ``checkConv`` (``R/checkConv.R``), as ``lmer()`` and
    ``glmer()`` call it with ``opt$par``, ``rho$lower`` and ``rho$upper``.

    ``derivs`` is ``(gradient, Hessian)`` or ``None``; ``ctrl`` holds the
    ``check.conv.*`` controls. The singular check runs first and alone at a
    singular fit; then, with derivatives, ``nobs`` and ``ndim`` within
    ``check.conv.nobsmax``/``nparmax``, the scaled gradient (its component is
    ``which.max`` of the scalar maximum, so always 1) and the Hessian. The
    fixed-effect Hessian block is checked when ``coefs`` is longer than
    ``lbound``, which glmer's ``rho$lower`` (θ and β) never is. The bounds
    meet ``coefs`` as R's arithmetic does, the shorter recycled with R's
    warning when the lengths are not multiples (``refit.merMod`` gives a
    GLMM's θ-length ``getUpper`` with θ and β). Each message is emitted at its
    action level. Returns R's ``res`` as a dict (``code``, ``messages``,
    either absent when unset) or ``None`` where R bails out.
    """
    from ..R.vector import _RVec

    res = {}
    coefs = np.asarray(coefs, dtype=float)
    lbound = np.asarray(lbound, dtype=float)
    ntheta = lbound.size
    if ubound is None:
        ubound = np.full(lbound.size, np.inf)
    ubound = np.asarray(ubound, dtype=float)

    cstr = "check.conv.singular"
    ccl = ctrl[cstr]
    cc = ccl["action"]
    _check_ctrl_levels(cstr, cc)
    with np.errstate(invalid="ignore"):
        gap = np.concatenate([(_RVec(coefs) - lbound).v, (_RVec(ubound) - coefs).v])
    if np.any(np.isnan(gap)):
        # min() is NA and if (is.singular) stops.
        raise ValueError("missing value where TRUE/FALSE needed")
    is_singular = np.min(gap) < ccl["tol"]
    if _do_check(cc) and is_singular:
        wstr = "boundary (singular) fit: see help('isSingular')"
        res["messages"] = [*res.get("messages", []), wstr]
        _check_conv_act(cc, cstr, wstr)
    if is_singular:
        return res
    if (
        derivs is None
        or (nobs is not None and nobs > ctrl["check.conv.nobsmax"])
        or (ndim is not None and ndim > ctrl["check.conv.nparmax"])
    ):
        return None
    gradient = np.asarray(derivs[0], dtype=float)
    hessian = np.asarray(derivs[1], dtype=float)
    if np.any(np.isnan(gradient)):
        return {"code": -5, "messages": "Gradient contains NAs"}

    cstr = "check.conv.grad"
    ccl = ctrl[cstr]
    cc = ccl["action"]
    _check_ctrl_levels(cstr, cc)
    wstr = None
    if _do_check(cc):
        try:
            # solve(chol(Hessian), gradient): La_chol, then La_solve with its
            # condition-number error.
            scgrad = r_solve(r_chol(hessian), gradient)
            failed = bool(np.any(np.isnan(scgrad)))
        except (ValueError, np.linalg.LinAlgError):
            failed = True
        if failed:
            wstr = "unable to evaluate scaled gradient"
            res["code"] = -1
        else:
            maxmingrad = float(np.max(np.minimum(np.abs(scgrad), np.abs(gradient))))
            if maxmingrad > ccl["tol"]:
                res["code"] = -1
                wstr = (
                    f"Model failed to converge with max|grad| = {maxmingrad:g} "
                    f"(tol = {ccl['tol']:g}, component 1)" + _CHECKCONV_HELP
                )
        if wstr is not None:
            res["messages"] = wstr
            _check_conv_act(cc, cstr, wstr, levels=("warning", "stop"))
        rel_tol = ccl.get("relTol")
        if rel_tol is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                max_rel_grad = float(np.max(np.abs(gradient / coefs)))
            if np.isnan(max_rel_grad):
                raise ValueError("missing value where TRUE/FALSE needed")
            if max_rel_grad > rel_tol:
                res["code"] = -2
                wstr = (
                    f"Model failed to converge with max|relative grad| = "
                    f"{max_rel_grad:g} (tol = {rel_tol:g})" + _CHECKCONV_HELP
                )
                res["messages"] = wstr
                _check_conv_act(cc, cstr, wstr, levels=("warning", "stop"))

    cstr = "check.conv.hess"
    ccl = ctrl[cstr]
    cc = ccl["action"]
    _check_ctrl_levels(cstr, cc)
    if _do_check(cc):
        blocks = []
        if coefs.size > ntheta:
            blocks.append((hessian[ntheta:, ntheta:], "fixed-effect"))
        blocks.append((hessian, ""))
        for H, hesstype in blocks:
            res_hess = _check_hess(H, ccl["tol"], hesstype)
            if any(c != 0 for c in res_hess["code"]):
                res["code"] = res_hess["code"]
                prev = res.get("messages", [])
                prev = [prev] if isinstance(prev, str) else list(prev)
                res["messages"] = prev + res_hess["messages"]
                _check_conv_act(
                    cc,
                    cstr,
                    ";".join(res_hess["messages"]),
                    levels=("warning", "stop"),
                )
    return res


def _optinfo(opt, lme4conv):
    """lme4's ``.optinfo`` (``R/utilities.R``): the ``@optinfo`` slot from
    the last ``optwrap`` result."""
    derivs = opt.get("derivs")
    return {
        "optimizer": opt.get("optimizer"),
        "control": opt.get("control"),
        "derivs": None
        if derivs is None
        else {
            "gradient": np.asarray(derivs[0], dtype=float),
            "Hessian": np.asarray(derivs[1], dtype=float),
        },
        "conv": {"opt": _get_conv(opt), "lme4": lme4conv},
        "feval": opt.get("feval"),
        "message": _get_msg(opt),
        "warnings": list(opt.get("warnings") or []),
        "val": np.array(opt["par"], dtype=float),
    }


def _prt_warn(optinfo, summary=False):
    """lme4's ``.prt.warn`` (``R/lmer.R``): the lines ``print`` (``summary``)
    and ``summary`` (not ``summary``) end with when the optimizer's code is
    positive or there are messages or warnings."""
    if not optinfo:
        return []
    cc = optinfo["conv"]["opt"]
    lme4conv = optinfo["conv"]["lme4"] or {}
    msgs = lme4conv.get("messages", [])
    msgs = [msgs] if isinstance(msgs, str) else list(msgs)
    warns = list(optinfo.get("warnings") or [])
    if not (cc > 0 or len(msgs) > 0 or len(warns) > 0):
        return []
    if cc == 0:
        m = "(OK)"
    elif optinfo.get("message") is not None:
        m = f"({optinfo['message']})"
    else:
        m = ""
    convmsg = f"optimizer ({optinfo['optimizer']}) convergence code: {int(cc)} {m}"
    if summary:
        return [
            f"{convmsg} ; {len(warns)} optimizer warnings; {len(msgs)} lme4 warnings "
        ]
    # cat(convmsg, msgs, warnings, sep = "\n") ends every item with a newline,
    # and cat("\n") follows: the block ends with an empty line.
    return [*"\n".join([convmsg, *msgs, *warns]).split("\n"), ""]


def _r_deparse_value(v) -> str:
    """A control value as R would deparse the matching expression: a
    scalar by ``r_deparse_scalar``, a sequence as ``c(...)``, a mapping as
    ``list(name = value, ...)``."""
    if isinstance(v, dict):
        parts = [
            f"{k if r_is_valid_name(str(k)) else '`' + str(k) + '`'} = {_r_deparse_value(x)}"
            for k, x in v.items()
        ]
        return "list(" + ", ".join(parts) + ")"
    if isinstance(v, (list, tuple, np.ndarray)):
        items = [_r_deparse_value(x) for x in v]
        return items[0] if len(items) == 1 else "c(" + ", ".join(items) + ")"
    return r_deparse_scalar(v)


def _do_check(action: object) -> bool:
    """lme4's ``doCheck`` (modular.R:6-8): a check runs unless its configured
    level is ``"ignore"`` (or not a string)."""
    return isinstance(action, str) and action != "ignore"


def _r_scale(x: np.ndarray):
    """R's ``scale(x)`` (``scale.default``): ``center = colMeans(x, na.rm =
    TRUE)`` swept off each column, then each column divided by
    ``sqrt(sum(v^2) / max(1, length(v) - 1))`` of its centred, non-NA values
    ``v``. Returns ``(scaled, center, scale)``."""
    x = np.asarray(x, dtype=float)
    center = r_colsums(x, na_rm=True, mean=True)
    xc = x - center
    scale = np.empty(xc.shape[1])
    for j in range(xc.shape[1]):
        v = xc[:, j][~np.isnan(xc[:, j])]
        scale[j] = math.sqrt(r_sum(v * v) / max(1, v.size - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return xc / scale, center, scale


def _ieee_div(a, b) -> np.ndarray:
    """``a / b`` as R divides: IEEE's Inf and NaN, without numpy's warning
    (a constant response fits with ``sigma == 0``)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.asarray(a, dtype=float) / b, dtype=float)


def _cond_var_blocks(F, Lt, terms, arrange):
    """Per term ``(nct, nl, off)``, the ``(nct, nct, nl)`` diagonal blocks of
    ``Lambda A⁻¹ Lambdat`` on each level's columns ``off + j*nct ...``, with
    ``A`` the fitted factor ``F`` and ``Lt`` ``Lambdat`` in compressed
    columns, rows sorted. The pure-Python twin of
    ``hea._rs.lmer_cond_var``.

    ``arrange=False`` is ``merPredD::condVar``: per level, ``LvT`` (the
    level's columns of ``Lambdat``, dense) solved by CHOLMOD's ``CHOLMOD_A``
    with all its columns at once, then Eigen's ``Lv * LvT``. ``arrange=True``
    is ``condVar()``'s ``crossprod(Lamt, solve(L, Lamt, system = "A"))``:
    ``cholmod_spsolve`` four columns at a time, nonzeros kept, then
    ``cholmod_ssmult`` on the transpose."""
    q = Lt.shape[0]
    out = []
    if not arrange:
        for nct, nl, off in terms:
            ans = np.empty((nct, nct, nl))
            for j in range(nl):
                c0 = off + j * nct
                lvt = np.zeros((q, nct))
                for c in range(nct):
                    p0, p1 = Lt.indptr[c0 + c], Lt.indptr[c0 + c + 1]
                    lvt[Lt.indices[p0:p1], c] = Lt.data[p0:p1]
                x = F.solve(lvt, system="A").reshape(q, nct)
                ans[:, :, j] = _gemm(lvt.T.copy(), x)
            out.append(ans)
        return out
    data, indices, indptr = [], [], [0]
    for jf in range(0, q, 4):
        jl = min(q, jf + 4)
        x4 = F.solve(Lt[:, jf:jl].toarray(), system="A").reshape(q, jl - jf)
        for c in range(jl - jf):
            nz = np.flatnonzero(x4[:, c] != 0)
            indices.append(nz)
            data.append(x4[nz, c])
            indptr.append(indptr[-1] + nz.size)
    LL = csc_array(
        (np.concatenate(data), np.concatenate(indices), np.asarray(indptr)),
        shape=(q, q),
    )
    cc = _rfma_csr_spgemm(LL.T, Lt).T.tocsc()
    for nct, nl, off in terms:
        blk = cc[off : off + nct * nl, off : off + nct * nl].toarray()
        ans = np.empty((nct, nct, nl))
        for j in range(nl):
            ans[:, :, j] = blk[j * nct : (j + 1) * nct, j * nct : (j + 1) * nct]
        out.append(ans)
    return out


def _cnms_list(cn) -> list[str]:
    """One term's component names as a list (``cnms`` stores a lone name
    bare)."""
    return list(cn) if isinstance(cn, list) else [cn]


def _r_make_unique(names: list[str], sep: str = ".") -> list[str]:
    """R's ``make.unique(names, sep)``: each later duplicate gets the first
    ``sep``-joined count, from 1 on per name, that names nothing in use."""
    used = set(names)
    seen: set[str] = set()
    counts: dict[str, int] = {}
    out = []
    for nm in names:
        if nm not in seen:
            seen.add(nm)
            out.append(nm)
            continue
        k = counts.get(nm, 1)
        while f"{nm}{sep}{k}" in used:
            k += 1
        new = f"{nm}{sep}{k}"
        used.add(new)
        counts[nm] = k + 1
        out.append(new)
    return out


def _r_as_character(cn) -> str:
    """``as.character`` of one element of ``cnms``: the name itself, or the
    deparse ``c("a", "b")`` of several."""
    v = _cnms_list(cn)
    if len(v) == 1:
        return v[0]
    quoted = ['"' + x.replace("\\", "\\\\").replace('"', '\\"') + '"' for x in v]
    return "c(" + ", ".join(quoted) + ")"


def _check_switch(cc: str, cstr: str, wstr: str) -> None:
    """The ``switch`` that ends each of lme4's pre-fit checks: ``"warning"``
    warns, ``"stop"`` stops, and any other level (``"message"`` included,
    though ``checkCtrlLevels`` accepts it) is the error "unknown check level
    for '<cstr>'"."""
    if cc == "warning":
        warnings.warn(wstr, stacklevel=4)
    elif cc == "stop":
        raise ValueError(wstr)
    else:
        raise ValueError(f"unknown check level for '{cstr}'")


def _wmsg(n, cmp_val, allow_n, msg1="", msg2="", msg3=""):
    """lme4's ``wmsg`` (modular.R), the identifiability test shared by
    ``checkZdims`` and ``checkZrank``: ``(unident, wstr)``. With
    ``allow_n`` (glmer's) ``n == cmp_val`` is allowed and the message leaves
    out the residual variance."""
    if allow_n:
        unident = n < cmp_val
        cmp = "<"
        rstr = ""
    else:
        unident = n <= cmp_val
        cmp = "<="
        rstr = " and the residual variance (or scale parameter)"
    wstr = (
        f"{msg1} (={n}) {cmp} {msg2} (={cmp_val}){msg3}; the random-effects "
        f"parameters{rstr} are probably unidentifiable"
    )
    return unident, wstr


def _check_nlevels(flist_levels: dict, n: int, ctrl: dict, allow_n=False) -> list:
    """lme4's ``checkNlevels`` (modular.R): every grouping factor needs more
    than one level and fewer levels than observations (at most as many with
    ``allow_n``, glmer's); ``check.nlev.gtreq.5`` asks for five. The
    ``check.nobs.vs.nlev`` switch has no default branch, so its
    ``"message"`` level does nothing. Returns the messages of the checks
    that fired without stopping."""
    nlevel = {g: len(levs) for g, levs in flist_levels.items()}
    out = []
    cstr = "check.nlev.gtr.1"
    cc = ctrl.get(cstr)
    _check_ctrl_levels(cstr, cc)
    if _do_check(cc) and any(v < 2 for v in nlevel.values()):
        wstr = "grouping factors must have > 1 sampled level"
        _check_switch(cc, cstr, wstr)
        out.append(wstr)
    cstr = "check.nobs.vs.nlev"
    cc = ctrl.get(cstr)
    _check_ctrl_levels(cstr, cc)
    bad = [g for g, v in nlevel.items() if (v > n if allow_n else v >= n)]
    if _do_check(cc) and bad:
        wst2 = (
            "number of levels of each grouping factor must be "
            f"{'<=' if allow_n else '<'} number of observations"
            f" (problems: {', '.join(bad)})"
        )
        if cc == "warning":
            warnings.warn(wst2, stacklevel=3)
        elif cc == "stop":
            raise ValueError(wst2)
        out.append(wst2)
    cstr = "check.nlev.gtreq.5"
    cc = ctrl.get(cstr)
    _check_ctrl_levels(cstr, cc)
    if _do_check(cc) and any(v < 5 for v in nlevel.values()):
        wst3 = "grouping factors with < 5 sampled levels may give unreliable estimates"
        _check_switch(cc, cstr, wst3)
        out.append(wst3)
    return out


def _check_zdims(re: ReTerms, n: int, ctrl: dict, allow_n=False) -> list:
    """lme4's ``checkZdims`` (modular.R): per random-effects term, its
    number of random effects against the number of observations, the term
    named as R deparses its bar."""
    cstr = "check.nobs.vs.nRE"
    cc = ctrl.get(cstr)
    _check_ctrl_levels(cstr, cc)
    out = []
    if _do_check(cc):
        for k, term in enumerate(re.term_names):
            unident, wstr = _wmsg(
                n,
                re.Gp[k + 1] - re.Gp[k],
                allow_n,
                "number of observations",
                "number of random effects",
                f" for term ({term})",
            )
            if unident:
                _check_switch(cc, cstr, wstr)
                if wstr not in out:
                    out.append(wstr)
    return out


_cs_qr = rs_fn("cs_qr") or _cs_qr_twin


def _rank_matrix_tolnorm2(x) -> int:
    """Matrix's ``rankMatrix(x)`` at its default ``method = "tolNorm2"`` for
    a dense ``x``: the singular values ``svd(x, 0, 0)$d``, which must be
    non-increasing, counted where ``sval >= tol * sval[1]`` with ``tol =
    max(dim(x)) * eps``; 0 when ``sval[1]`` is not positive."""
    x = np.asarray(x, dtype=float)
    sval = np.asarray(r_svd(x, nu=0, nv=0)["d"], dtype=float)
    if min(x.shape) > 1 and not np.all(np.diff(sval) <= 0):
        raise ValueError("diff(sval) <= 0 are not all TRUE")
    tol = max(x.shape) * np.finfo(float).eps
    if sval[0] > 0:
        return int(np.sum(sval >= tol * sval[0]))
    return 0


def _rank_matrix_qr(x) -> int | None:
    """Matrix's ``rankMatrix(x, method = "qr")`` for a sparse ``x``: the
    sparse QR ``qr(x)`` (``dgCMatrix_orf`` at ``order = 3``, CXSparse's
    ``cs_sqr`` and ``cs_qr``, :func:`hea._rs.cs_qr`) and ``qr2rankMatrix``'s
    count of ``|diag(R)| >= tol * max|diag(R)|``, ``tol = max(dim) * eps``.
    ``x`` with fewer rows than columns is transposed, with rankMatrix's
    warning; ``qr`` warns when it pads a structurally rank-deficient matrix
    with rows of zeros. ``None`` is R's ``NA`` (a non-finite ``diag(R)``)."""
    x = csc_array(x, dtype=float)
    m, n = x.shape
    tol = max(m, n) * np.finfo(float).eps
    if m < n:
        warnings.warn(
            "rankMatrix(x, method='qr'): computing t(x) as nrow(x) < ncol(x)",
            stacklevel=2,
        )
        x = csc_array(x.T)
        m, n = n, m
    x.sum_duplicates()
    _q, _p, m2, rdiag, _beta = _cs_qr(
        m,
        n,
        np.ascontiguousarray(x.indptr, dtype=np.int64),
        np.ascontiguousarray(x.indices, dtype=np.int64),
        np.ascontiguousarray(x.data, dtype=float),
        3,
    )
    if m2 > m:
        warnings.warn(
            "matrix is structurally rank deficient; using augmented matrix "
            f"with additional {m2 - m} row(s) of zeros",
            stacklevel=2,
        )
    finite = np.isfinite(rdiag)
    if not finite.all():
        warnings.warn(
            f"qr2rankMatrix(.): QR with only {int(finite.sum())} out of "
            f"{finite.size} finite diag(R) entries",
            stacklevel=2,
        )
        return None
    d = np.abs(rdiag)
    mdi = d.max() if d.size else 0.0
    if mdi > 0:
        return int(np.sum(d >= tol * mdi))
    return 0


def _check_zrank(Z, n: int, ctrl: dict, non_small=1e6, allow_n=False) -> list:
    """lme4's ``checkZrank`` (modular.R): rank(Z) against the number of
    observations, opt-in (``check.nobs.vs.rankZ`` defaults to ``"ignore"``);
    the ``*Small`` levels skip a Z with more than ``non_small`` entries.
    The rank is ``rankMatrix(method = "qr")`` (:func:`_rank_matrix_qr`) of
    ``Z``, or of ``Zt`` when ``Zt`` is not wide; an ``NA`` rank stops."""
    cstr = "check.nobs.vs.rankZ"
    cc = ctrl.get(cstr)
    if not _do_check(cc):
        return []
    _check_ctrl_levels(cstr, cc, small_ok=True)
    if "Small" in cc and Z.shape[0] * Z.shape[1] > non_small:
        return []
    q_z, n_z = Z.shape[1], Z.shape[0]
    rank_z = _rank_matrix_qr(Z if q_z < n_z else csc_array(Z).T)
    if rank_z is None:
        # sub("^.*;", ...) keeps wmsg's text after its last ";", which does
        # not depend on the rank.
        _, wstr = _wmsg(n, 0, allow_n, "number of observations", "rank(Z)")
        cc = "stop"
        unident = True
        wstr = "rank(Z) is NA: invalid random effect factors?" + wstr.rsplit(";", 1)[1]
    else:
        unident, wstr = _wmsg(n, rank_z, allow_n, "number of observations", "rank(Z)")
    if not unident:
        return []
    if cc in ("warningSmall", "warning"):
        warnings.warn(wstr, stacklevel=3)
    elif cc in ("stopSmall", "stop"):
        raise ValueError(wstr)
    else:
        raise ValueError(f"unknown check level for '{cstr}'")
    return [wstr]


def _matrix_response_args(formula: str) -> list | None:
    """The column expressions of a ``cbind(a, b, ...)`` response of two or
    more columns, else ``None``."""
    lhs = _parse_formula(formula).lhs
    if (
        isinstance(lhs, Call)
        and lhs.fn == "cbind"
        and not lhs.kwargs
        and len(lhs.args) > 1
    ):
        return list(lhs.args)
    return None


def _matrix_response_stash(k: int) -> list[str]:
    """The frame columns :func:`_stash_matrix_response` adds for ``k``
    response columns."""
    return [f"_hea_resp_{j}" for j in range(k)] + ["_hea_resp_na"]


def _stash_matrix_response(formula: str, data: pl.DataFrame, args: list):
    """A ``cbind()`` response for :func:`prepare_design`: each column is
    evaluated into a frame column, and the formula's response becomes one
    that is NA wherever any of them is, so na.omit drops the rows R's
    ``na.omit.data.frame`` drops for a matrix variable. Returns the formula
    and the data."""
    names = _matrix_response_stash(len(args))
    cols = [_eval_lhs_series(a, data, nm) for a, nm in zip(args, names, strict=False)]
    na = np.zeros(data.height, dtype=bool)
    for c in cols:
        na |= np.isnan(c.to_numpy().astype(float))
    data = data.with_columns(*cols, pl.Series(names[-1], np.where(na, np.nan, 0.0)))
    return f"`{names[-1]}` ~" + formula.split("~", 1)[1], data


def _check_response(y: np.ndarray, cc) -> list:
    """lme4's ``checkResponse`` (modular.R), run by ``mkGlmerDevfun`` on the
    response module's ``y``: a GLMM's response must take at least two
    values. ``cc`` is the ``check.response.not.const`` level."""
    cstr = "check.response.not.const"
    _check_ctrl_levels(cstr, cc)
    if _do_check(cc) and len(np.unique(np.asarray(y))) < 2:
        wstr = "Response is constant"
        _check_switch(cc, cstr, wstr)
        return [wstr]
    return []


_CHECK_SCALEX_KINDS = (
    "warning",
    "stop",
    "silent.rescale",
    "message+rescale",
    "warn+rescale",
    "ignore",
)
_CHECK_RANKX_KINDS = (
    "message+drop.cols",
    "silent.drop.cols",
    "warn+drop.cols",
    "stop.deficient",
    "ignore",
)


def _check_scale_x(X: np.ndarray, col_names: list, kind: str):
    """lme4's ``checkScaleX`` (modular.R): the SDs of the columns that are
    not all 0/1, against 1 and against each other, more than a factor of
    ``1e3`` apart. ``"warning"``/``"stop"`` report it; the ``*rescale``
    kinds divide those columns by their SDs (warning only for
    ``"warn+rescale"``). Returns ``(X, scale, msg)``: ``scale`` maps each
    rescaled column to its SD (R's ``scaled:scale``), ``msg`` is R's
    ``msgScaleX``, ``""`` when the check did not fire."""
    if kind not in _CHECK_SCALEX_KINDS:
        raise ValueError(f"unknown check-scale option: {kind}")
    if kind == "ignore":
        return X, None, ""
    tol = 1e3
    cont = [
        j for j in range(X.shape[1]) if not np.all((X[:, j] == 0.0) | (X[:, j] == 1.0))
    ]
    col_sd = np.array([math.sqrt(r_var(X[:, j])) for j in cont])
    with np.errstate(divide="ignore", invalid="ignore"):
        logsd = np.abs(np.log(col_sd))
        il, jl = np.tril_indices(col_sd.size, k=-1)
        logcomp = np.abs(np.log(col_sd[il] / col_sd[jl]))
    if not np.any(np.concatenate([logcomp, logsd]) > math.log(tol)):
        return X, None, ""
    wmsg = "Some predictor variables are on very different scales:"
    if kind in ("warning", "stop"):
        msg2 = (
            "\nYou may also use (g)lmerControl(autoscale = TRUE) to improve "
            "numerical stability."
        )
        wmsg = f"{wmsg} consider rescaling. {msg2}"
        if kind == "warning":
            warnings.warn(wmsg, stacklevel=3)
        else:
            raise ValueError(wmsg)
        return X, None, wmsg
    wmsg = f"{wmsg} auto-rescaled (results NOT adjusted)"
    X = np.array(X, dtype=float)
    for j, sd in zip(cont, col_sd, strict=True):
        X[:, j] = X[:, j] / sd
    if kind == "warn+rescale":
        warnings.warn(wmsg, stacklevel=3)
    return (
        X,
        {col_names[j]: float(sd) for j, sd in zip(cont, col_sd, strict=True)},
        wmsg,
    )


def _check_boundary(devfun, opt, lower, upper, boundary_tol, dpars=None):
    """lme4's ``check.boundary`` (``R/modular.R``): every parameter of
    ``dpars`` (all when ``None``) within ``boundary_tol`` of its bound, lower
    bounds first, is set to the bound when that lowers the deviance below
    ``opt["fval"]``; when any was within reach, ``opt["fval"]`` becomes the
    deviance at the resulting ``par``. Returns ``opt`` with ``par`` and
    ``fval`` updated."""
    opt = dict(opt)
    par0 = np.array(opt["par"], dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    dl = par0 - lower
    du = upper - par0
    if dpars is not None:
        dl = dl[dpars]
        du = du[dpars]
    wl = np.flatnonzero((0 < dl) & (dl < boundary_tol))
    wu = np.flatnonzero((0 < du) & (du < boundary_tol))
    if wl.size > 0 or wu.size > 0:
        for i in wl:
            par = par0.copy()
            par[i] = lower[i]
            if devfun(par) < opt["fval"]:
                par0[i] = par[i]
        for i in wu:
            par = par0.copy()
            par[i] = upper[i]
            if devfun(par) < opt["fval"]:
                par0[i] = par[i]
        opt["par"] = par0
        opt["fval"] = float(devfun(par0.copy()))
    return opt


def _optimize_lmer(
    devfun,
    start,
    lower,
    upper,
    *,
    optimizer,
    restart_edge,
    boundary_tol,
    verbose,
    control,
    calc_derivs,
    force_calc_derivs,
    use_last_params,
    last_theta,
):
    """lme4's ``optimizeLmer`` (``R/modular.R``): :func:`_optwrap`, then with
    ``restart_edge`` a one-sided difference of 1e-5 inward from every θ of
    ``pp$theta`` (``last_theta()``) that sits on a bound, and ``optwrap``
    again from ``opt$par`` when one of them is negative; then
    :func:`_check_boundary` when ``boundary_tol > 0``."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    kw = {
        "adj": False,
        "verbose": verbose,
        "calc_derivs": calc_derivs,
        "force_calc_derivs": force_calc_derivs,
        "use_last_params": use_last_params,
        "last_theta": last_theta,
    }
    opt = _optwrap(optimizer, devfun, start, lower, upper, control, **kw)
    if restart_edge:
        par0 = np.array(last_theta(), dtype=float)
        wl = np.flatnonzero(par0 == lower)
        wu = np.flatnonzero(par0 == upper)
        if wl.size > 0 or wu.size > 0:
            par0 = par0 + 0
            d0 = devfun(par0.copy())
            btol = 1e-5
            idx = np.concatenate([wl, wu])
            bval = np.concatenate([lower[wl], upper[wu]])
            bt = np.concatenate([np.full(wl.size, btol), np.full(wu.size, -btol)])
            bgrad = []
            for i, b, t in zip(idx, bval, bt, strict=True):
                par = par0.copy()
                par[i] = b + t
                bgrad.append((devfun(par) - d0) / t)
            devfun(par0.copy())
            bgrad = np.asarray(bgrad, dtype=float)
            if np.any(np.isnan(bgrad)):
                warnings.warn(
                    "some gradient components are NA near boundaries, skipping "
                    "boundary check",
                    stacklevel=2,
                )
                return opt
            if np.any(bgrad < 0):
                if verbose:
                    message("some theta parameters on the boundary, restarting")
                opt = _optwrap(
                    optimizer, devfun, opt["par"], lower, upper, control, **kw
                )
    if boundary_tol > 0:
        return _check_boundary(devfun, opt, lower, upper, boundary_tol)
    return opt


def _glmer_pp_state(pred) -> dict:
    """The state of the predictor module ``pred`` that ``merPredD``'s
    ``copy()`` carries into the new module: θ, the X weights, ``beta0``,
    ``u0``, ``delb`` and ``delu``."""
    return {
        "theta": np.array(pred.theta, dtype=float),
        "xwts": np.array(pred.xwts, dtype=float),
        "beta0": np.array(pred.beta0, dtype=float),
        "u0": np.array(pred.u0, dtype=float),
        "delb": np.array(pred.delb, dtype=float),
        "delu": np.array(pred.delu, dtype=float),
    }


def _glmer_pp_copy(pred, state: dict) -> None:
    """``pp$copy()``: ``merPredD$new`` on the fitted module's fields, whose
    ``initializePtr`` sets θ, ``updateXwts`` with the copied X weights and
    ``updateDecomp``. ``pred`` is a module built on the fit's design; it takes
    ``state`` (:func:`_glmer_pp_state`)."""
    pred.set_theta(state["theta"].copy())
    pred.beta0 = state["beta0"].copy()
    pred.u0 = state["u0"].copy()
    pred.delb = state["delb"].copy()
    pred.delu = state["delu"].copy()
    pred.update_xwts(state["xwts"].copy())
    pred.update_decomp()


def _glmer_refit_opt(
    pred,
    resp,
    inputs,
    n_agq,
    agq_args,
    make_stage1,
    last_theta,
    theta0,
    beta0,
    lb_theta,
    ub_theta,
):
    """``refit.merMod``'s optimization of a GLMM, on ``pred`` (``pp$copy()``)
    and ``resp`` (``mkRespMod`` on the model frame): ``glmerPwrssUpdate``
    with ``control$tolPwrss`` (``glmerLaplace`` over u alone for nAGQ 1 and
    over u and β for nAGQ 0, ``glmerAGQ`` past 1); ``mkdevfun`` over that
    state; one ``optwrap`` from θ and, for nAGQ > 0, ``fixef(object)``, with
    ``getLower`` extended by -Inf over β and ``getUpper`` left at the length
    of θ (``optwrap`` recycles it); ``checkConv`` with those bounds; and the
    base offset back in place. Returns ``(opt, the [θ, β] deviance function
    or None, lme4conv)``."""
    tol = inputs.refit_pp["tolPwrss"]
    maxit = inputs.maxit_pwrss
    if n_agq > 1:
        kw = agq_args()
        _pwrss_update(pred, resp, u_only=True, tol=tol, maxit=maxit)
        agq_deviance(pred, resp._k, kw["gqmat"], kw["fac"])
    else:
        _pwrss_update(pred, resp, u_only=n_agq == 1, tol=tol, maxit=maxit)
    if n_agq > 0:
        base_offset, devfun = make_stage1()
        x0 = np.concatenate([theta0, beta0])
        lower = np.concatenate([lb_theta, np.full(beta0.size, -np.inf)])
    else:
        base_offset = resp.offset.copy()
        devfun = _glmm_devfun_factory(
            pred,
            resp,
            nagq=0,
            tol_pwrss=inputs.tol_pwrss,
            maxit_pwrss=maxit,
            verbose=int(inputs.verbose),
            comp_dev=inputs.comp_dev,
        )
        x0 = np.array(theta0, dtype=float)
        lower = lb_theta
    opt = _optwrap(
        inputs.optimizer,
        devfun,
        x0,
        lower,
        ub_theta,
        inputs.opt_ctrl,
        calc_derivs=inputs.calc_derivs,
        last_theta=last_theta,
    )
    lme4conv = _check_conv(
        opt["derivs"], opt["par"], inputs.check_conv, lower, ub_theta
    )
    resp.offset = base_offset.copy()
    return opt, (devfun if n_agq > 0 else None), lme4conv


def _optimize_glmer(
    devfun,
    start,
    lower,
    upper,
    *,
    optimizer,
    restart_edge,
    boundary_tol,
    verbose,
    control,
    nagq,
    calc_derivs,
    use_last_params,
    beta_sd,
    last_theta,
    reset_offset,
    dpars=None,
):
    """lme4's ``optimizeGlmer`` (``R/modular.R``): :func:`_optwrap` (``adj``
    when ``nagq > 0``), the response offset back to the base offset
    (``reset_offset()``, nAGQ > 0), then :func:`_check_boundary` over
    ``dpars`` when ``boundary_tol > 0`` and the offset reset again."""
    if restart_edge:
        raise NotImplementedError("restart_edge not implemented for optimizeGlmer yet")
    opt = _optwrap(
        optimizer,
        devfun,
        start,
        lower,
        upper,
        control,
        adj=nagq > 0,
        verbose=verbose,
        calc_derivs=calc_derivs,
        use_last_params=use_last_params,
        beta_sd=beta_sd,
        last_theta=last_theta,
    )
    if nagq > 0:
        reset_offset()
    if boundary_tol > 0:
        opt = _check_boundary(devfun, opt, lower, upper, boundary_tol, dpars)
        if nagq > 0:
            reset_offset()
    return opt


_DBL_EPS = float(np.finfo(float).eps)


def _theta_ml(y, mu, weights=None, n=None, limit=10, eps=_DBL_EPS**0.25):
    """MASS's ``theta.ml`` (7.3-65): Newton steps ``del = score / info`` on
    the negative-binomial log-likelihood in θ from the moment estimate
    ``n / sum(w * (y/mu - 1)^2)`` (``n = sum(weights)``), while ``(it <- it
    + 1) < limit`` and ``|del| > eps``; R's ``digamma``/``trigamma`` and
    ``sum``. A negative estimate is truncated at zero, and reaching the
    iteration limit warns, as R does."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    w = np.ones(y.size) if weights is None else np.asarray(weights, dtype=float)
    if n is None:
        n = r_sum(w)

    def score(th):
        t = (
            _nmath.psigamma_vec(th + y, 0)
            - _nmath.psigamma5(th, 0)
            + math.log(th)
            + 1.0
            - np.log(th + mu)
            - (y + th) / (mu + th)
        )
        return r_sum(w * t)

    def info(th):
        mt = mu + th
        t = (
            -_nmath.psigamma_vec(th + y, 1)
            + _nmath.psigamma5(th, 1)
            - 1.0 / th
            + 2.0 / mt
            - (y + th) / (mt * mt)
        )
        return r_sum(w * t)

    r = y / mu - 1.0
    t0 = n / r_sum(w * (r * r))
    it = 0
    dl = 1.0
    while True:
        it += 1
        if not (it < limit and abs(dl) > eps):
            break
        t0 = abs(t0)
        dl = score(t0) / info(t0)
        t0 = t0 + dl
    if t0 < 0:
        t0 = 0.0
        warnings.warn("estimate truncated at zero", stacklevel=2)
    if it == limit:
        warnings.warn("iteration limit reached", stacklevel=2)
    return float(t0)


def glmer_nb(
    formula,
    data,
    *,
    interval=None,
    tol=5e-5,
    init_ctrl=None,
    _gmm_kwargs=None,
    **kwargs,
):
    """Negative-binomial GLMM with θ estimated — lme4's ``glmer.nb``
    (``R/nbinom.R``).

    Unless ``init_ctrl["theta"]`` is given, a Poisson GLMM is fitted
    (messages suppressed) and θ started at ``MASS::theta.ml`` of its
    response and fitted means (:func:`_theta_ml`, ``limit`` 20 and ``eps =
    2 * tol`` as ``initCtrl``); the GLMM with that θ is fitted (messages
    suppressed). ``optTheta`` then runs R's ``optimize`` — ``Brent_fmin``
    over ``interval`` (default ``log(θ) + c(-3, 3)``) and one more
    evaluation at the minimum — on ``-2 log L`` of ``refitNB``: the last fit
    refitted (:meth:`gmm._refit_merMod`, with the ``control`` given to the
    fit) with the family's θ set to ``exp(t)``, each refit's warnings and
    messages held back and those of the last re-emitted. The last fit is
    returned, ``m._nb_theta`` its θ and ``m._nb_nevals`` the number of
    refits, with ``npar`` counting θ (as ``npar.merMod`` does for this
    family).
    """
    kw = dict(_gmm_kwargs) if _gmm_kwargs is not None else dict(kwargs)
    kw.pop("family", None)
    ctrl = {"limit": 20, "eps": 2 * tol, "theta": None}
    if init_ctrl:
        ctrl.update(init_ctrl)

    def quiet(fam):
        with handling_messages(lambda _m: None):
            return gmm(formula, data, family=fam, **kw)

    th = ctrl["theta"]
    if th is None:
        g0 = quiet(_family_mod.Poisson())
        th = _theta_ml(
            g0._resp.y,
            g0._resp.mu,
            g0._resp.weights,
            limit=ctrl["limit"],
            eps=ctrl["eps"],
        )
    lastfit = [quiet(_family_mod.nb(theta=th)), [], []]
    if interval is None:
        lth = math.log(th)
        interval = (lth + -3.0, lth + 3.0)
    nevals = 0

    control = kw.get("control")

    def nbfun(t):
        nonlocal nevals
        msgs: list[str] = []
        with (
            warnings.catch_warnings(record=True) as caught,
            handling_messages(msgs.append),
        ):
            warnings.simplefilter("always")
            fit = lastfit[0]._refit_merMod(
                control=control, family=_family_mod.nb(theta=r_exp(t))
            )
        lastfit[:] = [fit, [str(w.message) for w in caught], msgs]
        nevals += 1
        return -2.0 * fit.loglike

    t_min, _ = _brent_fmin(nbfun, min(interval), max(interval), tol)
    nbfun(t_min)
    m, warns, msgs = lastfit
    for w in warns:
        warnings.warn(w, stacklevel=2)
    for msg in msgs:
        message(msg)
    m._nb_theta = r_exp(t_min)
    m._nb_nevals = nevals
    m.npar = m.npar + 1
    m.df_resid = m.n - m.npar
    m.AIC = m.deviance_laplace + 2.0 * m.npar
    m.BIC = m.deviance_laplace + np.log(m.n) * m.npar
    return m


def _simulate_family_draw(
    rng, family, ftd, wts, sigma, prior_weights, counts=False, levels=None
):
    """lme4's per-family ``*_simfun`` (predict.R) as ``simulate.merMod`` calls
    it, ``sfun(object, nsim = 1, ftd = rep_len(musim, n*nsim), wts = weights)``:
    one response per element of ``ftd``, ``wts`` recycled over it, on R's
    nmath samplers. ``prior_weights`` is ``weights(object)``, which the
    Poisson simfun reads in place of ``wts``. A binomial draw is returned as a
    proportion of its ``wts`` trials; with ``counts`` (a two-column response)
    as the rows ``cbind(Y, wts - Y)``; with ``levels`` (a factor response) as
    ``levels[1 + rbinom(ntot, size = 1, prob = ftd)]``, the weights ignored.
    """
    name = family.name
    ftd = np.asarray(ftd, dtype=float)
    wts = np.asarray(wts, dtype=float)
    w = np.resize(wts, ftd.size)
    if name == "gaussian":
        if np.any(wts != 1.0):
            warnings.warn("ignoring prior weights", stacklevel=3)
        return np.asarray(rng.rnorm(ftd.size, ftd, sigma))
    if name == "binomial":
        if np.any(wts - np.floor(wts) != 0.0):
            raise RuntimeError("cannot simulate from non-integer prior.weights")
        if levels is not None:
            draws = rng.rbinom_n(np.ones(ftd.size), ftd).astype(np.intp)
            return pl.Series(
                np.asarray(levels, dtype=object)[draws], dtype=pl.Enum(levels)
            )
        y = rng.rbinom_n(w, ftd)
        return np.column_stack([y, w - y]) if counts else y / w
    if name == "poisson":
        if np.any(np.asarray(prior_weights, dtype=float) != 1.0):
            warnings.warn("ignoring prior weights", stacklevel=3)
        return rng.rpois_n(ftd)
    if name == "Gamma":
        if np.any(wts != 1.0):
            message("using weights to scale shape parameter")
        shape = np.resize(1.0 / (sigma * sigma) * wts, ftd.size)
        return rng.rgamma_n(shape, 1.0 / (shape / ftd))
    if name == "inverse.gaussian":
        from ..R.distributions import _rinvgauss

        if np.any(wts != 1.0):
            message("using weights as inverse variances")
        return _rinvgauss(rng, ftd.size, mean=ftd, shape=wts / sigma)
    if name == "negative binomial":
        if np.any(wts != 1.0):
            warnings.warn("ignoring prior weights", stacklevel=3)
        th = float(family.get_theta(trans=True)[0])
        return rng.rnbinom_n(np.full(ftd.size, th), ftd)
    raise NotImplementedError(f"simulation not implemented for family {name!r}")


def _simulate_rng(seed):
    """RNG for :meth:`gmm.simulate` / :meth:`gmm.bootMer`, mirroring R's
    ``simulate.merMod`` seed semantics on hea's bit-exact
    :class:`~hea.R.rng.RMersenneTwister` (never numpy).
    """
    from ..R import distributions as _dist

    if seed is not None:
        _dist.set_seed(int(seed))
    return _dist._r_rng()


def _check_rank_drop_cols(
    X: np.ndarray,
    col_names: list[str],
    *,
    tol: float = 1e-7,
    action: str = "message+drop.cols",
) -> tuple[np.ndarray, list[str], list[str]]:
    """Detect a rank-deficient fixed-effects matrix and drop redundant columns.

    Port of lme4's ``chkRank.drop.cols`` (modular.R): R's
    ``qr(X, tol, LAPACK = FALSE)`` (LINPACK ``dqrdc2``, whose limited
    pivoting moves a column to the end when its remaining norm falls below
    ``tol`` times its original norm) gives the rank, and the columns kept
    are ``pivot[1:rank]`` — the ones ``lm()`` keeps. ``action`` follows
    ``glmerControl(check.rankX=)``:

    * ``"ignore"`` → never drop, return as-is.
    * ``"silent.drop.cols"`` → drop, no message.
    * ``"message+drop.cols"`` (default) → drop and print a message.
    * ``"warn+drop.cols"`` → drop and emit ``UserWarning``.
    * ``"stop.deficient"`` → raise on rank deficiency.

    Returns ``(X_kept, kept_names, dropped_names, msg)``, ``msg`` being R's
    ``msgRankdrop`` (``""`` when nothing was dropped).
    """
    from ..R.linalg import dqrls_rank

    if action not in _CHECK_RANKX_KINDS:
        raise ValueError(f"undefined option for 'kind': {action}")
    if action == "ignore":
        return X, list(col_names), [], ""
    _n, p = X.shape
    if p == 0:
        return X, list(col_names), [], ""
    if not np.isfinite(X).all():
        raise ValueError("NA/NaN/Inf in foreign function call (arg 1)")
    rank, pivot = dqrls_rank(np.asarray(X, dtype=float), tol=tol)
    if rank == p:
        return X, list(col_names), [], ""
    if action == "stop.deficient":
        raise ValueError(
            f"the fixed-effects model matrix is column rank deficient "
            f"(rank(X) = {rank} < {p} = p);\nthe fixed effects will be "
            "jointly unidentifiable"
        )
    msg = (
        f"fixed-effect model matrix is rank deficient so dropping "
        f"{p - rank} column / coefficient"
        if p - rank == 1
        else f"fixed-effect model matrix is rank deficient so dropping "
        f"{p - rank} columns / coefficients"
    )
    if action == "warn+drop.cols":
        warnings.warn(msg, UserWarning, stacklevel=3)
    elif action == "message+drop.cols":
        message(msg)
    keep = [int(j) - 1 for j in pivot[:rank]]
    dropped = [col_names[int(j) - 1] for j in pivot[rank:]]
    X_kept = X[:, keep]
    if dqrls_rank(np.asarray(X_kept, dtype=float), tol=tol)[0] < len(keep):
        raise ValueError(
            "Dropping columns failed to produce full column rank design matrix"
        )
    kept_names = [col_names[j] for j in keep]
    return X_kept, kept_names, dropped, msg


def _match_check_kinds(ctrl: dict) -> None:
    """``(g)lmerControl``'s ``match.arg`` on ``check.rankX`` and
    ``check.scaleX``: a unique prefix names its kind (``"message"`` is
    ``"message+rescale"``)."""
    ctrl["check.rankX"] = match_arg(ctrl["check.rankX"], _CHECK_RANKX_KINDS)
    ctrl["check.scaleX"] = match_arg(ctrl["check.scaleX"], _CHECK_SCALEX_KINDS)


def _normalize_glmer_control(control) -> dict:
    """Merge ``control=`` with lme4's ``glmerControl()`` defaults."""
    if control is None:
        merged = dict(_GLMER_CONTROL_DEFAULTS)
        merged["optCtrl"] = dict(merged["optCtrl"])  # don't share the default mapping
        return merged
    if not isinstance(control, dict):
        raise TypeError(f"control= must be a dict; got {type(control).__name__}")
    bad = set(control) - set(_GLMER_CONTROL_DEFAULTS)
    if bad:
        raise ValueError(
            f"unknown control keys: {sorted(bad)}; expected one of "
            f"{sorted(_GLMER_CONTROL_DEFAULTS)}"
        )
    merged = dict(_GLMER_CONTROL_DEFAULTS)
    merged["optCtrl"] = dict(merged["optCtrl"])
    merged.update(control)
    merged["optimizer"] = _normalize_optimizer_chain(merged["optimizer"])
    _match_check_kinds(merged)
    return merged


def _normalize_lmer_control(control) -> dict:
    """Merge ``control=`` with lme4's ``lmerControl()`` defaults (the LMM /
    Gaussian-identity path). Unknown keys raise :class:`ValueError`. The
    ``optimizer`` entry is normalized to a single ported optimizer name
    (``nloptwrap`` / ``bobyqa`` / ``Nelder_Mead``); others raise
    :class:`NotImplementedError`.
    """
    if control is None:
        merged = dict(_LMER_CONTROL_DEFAULTS)
        merged["optCtrl"] = dict(merged["optCtrl"])  # don't share the default
        return merged
    if not isinstance(control, dict):
        raise TypeError(f"control= must be a dict; got {type(control).__name__}")
    glmer_only = set(control) & _GLMER_ONLY_CONTROL_KEYS
    if glmer_only:
        raise ValueError(
            f"glmer-only control keys are not valid for a Gaussian (lmer) "
            f"fit: {sorted(glmer_only)} belong to glmerControl(), not "
            f"lmerControl()"
        )
    bad = set(control) - set(_LMER_CONTROL_DEFAULTS)
    if bad:
        raise ValueError(
            f"unknown control keys: {sorted(bad)}; expected one of "
            f"{sorted(set(_LMER_CONTROL_DEFAULTS) - _GLMER_ONLY_CONTROL_KEYS)}"
        )
    merged = dict(_LMER_CONTROL_DEFAULTS)
    merged["optCtrl"] = dict(merged["optCtrl"])
    merged.update(control)
    merged["optimizer"] = _normalize_lmer_optimizer(merged["optimizer"])
    _match_check_kinds(merged)
    return merged


def _lmer_intercept_start(y, y_integer: bool, re) -> np.ndarray | None:
    """``mkLmerDevfun``'s starting θ (modular.R) when every term is ``(1 | f)``
    with a grouping factor of its own: ``v[j] = var(ave(y, f_j))``, the
    variance of the group means, and ``v_e = var(y) - sum(v)``; θ is
    ``sqrt(v / v_e)`` when ``v_e > 0``. ``None`` when lme4 keeps the default
    start. Each group mean is R's ``mean`` of that group's responses in
    observation order.
    """
    cn = list(re.cnms.values())
    if not cn or not all(isinstance(c, str) and c == "(Intercept)" for c in cn):
        return None
    if len(re.flist_names) != len(re.theta):
        return None
    if any(g not in re.flist_codes for g in re.flist_names):
        return None
    y = np.asarray(y, dtype=float)
    mean = r_mean_int if y_integer else r_mean
    v = []
    for g in re.flist_names:
        codes = np.asarray(re.flist_codes[g])
        if codes.shape != y.shape or np.any(codes < 0):
            return None
        # split(y, f) keeps each group's responses in observation order: a
        # stable sort by level, then one slice per level.
        order = np.argsort(codes, kind="stable")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        a = np.empty_like(y)
        for idx in np.split(order, bounds):
            a[idx] = mean(y[idx])
        v.append(r_var(a))
    v_e = r_var(y) - r_sum(np.asarray(v))
    if not (v_e > 0):
        return None
    v_rel = [vj / v_e for vj in v]
    return np.array([math.sqrt(x) for x in v_rel])


def _lmer_start_theta(start, theta_shape) -> np.ndarray:
    """Parse lmer ``start=`` to a θ₀ warm-start vector.
    ``getStart`` (modular.R:472-533, lmer branch).
    """
    if isinstance(start, dict):
        if "theta" in start and "par" in start:
            raise ValueError("start= must not have both 'theta' and 'par' keys")
        if "theta" in start or "par" in start:
            theta0 = np.asarray(
                start.get("theta", start.get("par")), dtype=float
            ).copy()
        else:
            raise ValueError(
                "lmer start= dict must supply 'theta' (or 'par'); the profiled "
                "LMM deviance has no β to warm-start"
            )
        if "beta" in start or "fixef" in start:
            raise ValueError(
                "lmer profiles β out of the deviance; start= takes only "
                "'theta'/'par', not 'beta'/'fixef'"
            )
        bad = set(start) - {"theta", "par"}
        if bad:
            raise ValueError(f"unrecognised start keys: {sorted(bad)}")
    else:
        theta0 = np.asarray(start, dtype=float).copy()
    if theta0.shape != theta_shape:
        raise ValueError(
            f"start theta has shape {theta0.shape}; expected {theta_shape}"
        )
    return theta0


class gmm:
    """Generalized mixed model — lme4's ``lmer`` + ``glmer`` under one class.

    Gaussian-identity → LMM (``lmer``: ML/REML profiled deviance); any other
    family → GLMM (``glmer``: Laplace). Dispatch on ``family`` is internal.

    Parameters
    ----------
    formula : str
        lme4-style mixed model formula, e.g.
        ``"Reaction ~ 1 + Days + (1+Days|Subject)"``.
    data : polars.DataFrame
        Data table; rows with NA in any referenced column are dropped
        before fitting.
    REML : bool, default True
        Fit by REML (matches lme4's default) or ML.

    Attributes (always set)
    -----------------------
    n, p, q : int
        Sample size, # of fixed-effect coefficients, # of random-effect
        coefficients (= total number of Z columns).
    n_groups : dict[str, int]
        Number of unique levels per (raw) grouping factor.
    sigma : float
        Residual SD (σ̂).
    bhat, se_bhat, t_values : polars.DataFrame
        Fixed-effect estimates / SEs / t-values, one row each, columns
        keyed by R-canonical fixed-effect names (``(Intercept)``,
        ``MachineB``, …).
    sd_re : dict[str, np.ndarray]
        Per-bar component SDs. Keyed by the disambiguated bar key from
        ``ReTerms.cnms`` (e.g. ``"Subject"``, ``"Subject.1"``). Length
        equals the bar's component count (1 for scalar bars).
    corr_re : dict[str, np.ndarray | None]
        Per-bar correlation matrix. ``None`` for scalar bars; a c×c
        matrix for vector bars.
    npar : int
        Total parameter count (fixed effects + θ + 1 residual variance);
        used for likelihood ratio tests.

    Attributes (REML=True only)
    ---------------------------
    REML_criterion : float
        Optimized REML criterion, ``-2 log L_REML``.

    Attributes (REML=False only)
    ----------------------------
    deviance : float
        Optimized ML deviance, ``-2 log L``.
    loglike : float
    df_resid : int
        ``n - npar`` (matches lme4's printed ``df.resid``).

    Attributes (both REML and ML)
    -----------------------------
    AIC, BIC : float
        Information criteria. For ML fits, computed from the ML deviance;
        for REML fits, from the REML criterion (matches lme4's ``AIC()``
        and ``BIC()``). REML AIC/BIC are only comparable across models
        with the same fixed-effects structure.
    """

    _FIT_CONTRACT = (
        "family",
        "n",
        "p",
        "q",
        "npar",
        "column_names",
        "n_groups",
        "data",
        "_re",
        "_expanded",
        "_offset",
        "_bar_sizes",
        "X",
        "y",
        "Z",
        "theta",
        "_beta",
        "_se_beta",
        "_vcov_beta_arr",
        "_vcov_parts",
        "bhat",
        "fixef",
        "se_bhat",
        "t_values",
        "vcov_beta",
        "sigma",
        "sigma_squared",
        "sd_re",
        "corr_re",
        "_u",
        "Lambda",
        "L",
        "_Z_sp",
        "_Z_sp_solve",
        "_chol_factor",
        "_eye_q_sp",
        "_optim",
        "_template",
        "_lt_theta_pos",
        "_lt_indices",
        "_lt_indptr",
        "_lt_shape",
        "_theta_bounds",
        "_diag_set",
        "fitted",
        "residuals",
        "AIC",
        "BIC",
    )

    def _assert_fit_contract(self) -> None:
        """Enforce :data:`_FIT_CONTRACT` at the end of a full fit. Both fit
        paths call this, so a forgotten shared attribute fails here — at fit
        time, naming the gap — not later inside an accessor. Not called on the
        ``devFunOnly`` path (which returns a deliberately partial object)."""
        missing = [a for a in self._FIT_CONTRACT if not hasattr(self, a)]
        if missing:
            raise RuntimeError(
                f"gmm fit did not populate the fit→accessor contract: "
                f"{missing}. Both _fit_from_components and "
                f"_fit_glmm_from_components must set every gmm._FIT_CONTRACT "
                f"attribute before returning (see its definition)."
            )

    def __init__(
        self,
        formula: str,
        data: pl.DataFrame,
        *,
        family: object = None,
        REML: bool = True,
        weights: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        mustart: np.ndarray | None = None,
        etastart: np.ndarray | None = None,
        nAGQ: int = 1,
        start=None,
        subset=None,
        na_action: str = "na.omit",
        contrasts: dict | None = None,
        verbose: int = 0,
        devFunOnly: bool = False,
        control: dict | None = None,
        nAGQ0initStep: bool = True,
    ):
        self._call = {k: v for k, v in locals().items() if k not in ("self", "formula")}
        self.formula = formula
        self._call_args = _call_arg_names(
            data=data, weights=weights, offset=offset, subset=subset
        )
        self._control_arg = None if control is None else dict(control)

        # family= validation. Accept None/Family/callable/str; reject
        # quasi* with lme4's exact error message (modular.R:733-735).
        family = _resolve_lme_family(family)

        if isinstance(family, _family_mod.nb) and family.n_theta > 0:
            _m = glmer_nb(
                formula,
                data,
                _gmm_kwargs={
                    "weights": weights,
                    "offset": offset,
                    "mustart": mustart,
                    "etastart": etastart,
                    "nAGQ": nAGQ,
                    "start": start,
                    "subset": subset,
                    "na_action": na_action,
                    "contrasts": contrasts,
                    "verbose": verbose,
                    "control": control,
                    "nAGQ0initStep": nAGQ0initStep,
                },
            )
            self.__dict__.update(_m.__dict__)
            self.formula = formula
            return

        _is_gaussian_id = family.name == "gaussian" and family.link.name == "identity"

        if not _is_gaussian_id:
            REML = False
        self.REML = REML

        nAGQ = _validate_nagq(nAGQ)
        self._nAGQ = int(nAGQ)
        self._contrasts_arg = contrasts
        self._control_arg = control

        ctrl = (
            _normalize_lmer_control(control)
            if _is_gaussian_id
            else _normalize_glmer_control(control)
        )

        if na_action not in ("na.omit", "na.fail", "na.exclude"):
            raise NotImplementedError(
                f"na_action={na_action!r}: 'na.omit' (default), 'na.fail' and "
                f"'na.exclude' are supported; R's 'na.pass' (carrying NA rows "
                f"through PIRLS) is deferred."
            )

        if contrasts is not None:
            valid_names = set(CONTRAST_FN_NAMES)
            for col, ctr in contrasts.items():
                if not isinstance(ctr, str) or ctr not in valid_names:
                    raise ValueError(
                        f"contrasts[{col!r}]={ctr!r}: only string names of "
                        f"R contrast functions are supported "
                        f"({sorted(valid_names)}). Numeric matrices and "
                        f"function references are deferred."
                    )
        # glFormula's model frame: the formula's variables and (weights),
        # (offset), (mustart), (etastart), cut to ``subset``, then na.action
        # drops a row with an NA in any of them.
        extra: dict[str, np.ndarray] = {}
        for nm, v in (
            ("weights", weights),
            ("offset", offset),
            ("mustart", mustart),
            ("etastart", etastart),
        ):
            if v is None:
                continue
            a = np.asarray(v, dtype=float).ravel()
            if a.shape[0] != data.height:
                raise ValueError(f"variable lengths differ (found for '({nm})')")
            extra[nm] = a
        if subset is not None:
            rows = np.asarray(
                _subset_keep(data.height, _resolve_subset(subset, data)), dtype=np.intp
            )
            data = data[rows]
            extra = {k: a[rows] for k, a in extra.items()}
        extra_na = np.zeros(data.height, dtype=bool)
        for a in extra.values():
            extra_na |= np.isnan(a)
        design_data = data.filter(pl.Series(~extra_na)) if extra_na.any() else data
        design_formula = formula
        resp_cols = _matrix_response_args(formula)
        if resp_cols is not None:
            design_formula, design_data = _stash_matrix_response(
                formula, design_data, resp_cols
            )
        self._basis_state: dict = {}
        d = prepare_design(
            design_formula,
            design_data,
            contrasts=contrasts,
            basis_state=self._basis_state,
        )
        keep = ~extra_na
        if d.keep is not None:
            keep[keep] = d.keep
        if na_action == "na.fail" and not keep.all():
            raise ValueError("missing values in object")
        self._na_exclude_mask = (
            ~keep if na_action == "na.exclude" and not keep.all() else None
        )
        self._na_dropped = None if keep.all() else ~keep
        extra = {k: a[keep] for k, a in extra.items()}
        weights = extra.get("weights")
        offset = extra.get("offset")
        mustart = extra.get("mustart")
        etastart = extra.get("etastart")
        self._weights_arg = weights
        self._offset_arg = offset
        if not d.expanded.bars:
            raise ValueError(
                f"gmm requires at least one random-effect bar; got formula={formula!r}"
            )
        re = materialize_bars(d.expanded, d.data)
        y_mat = None
        if resp_cols is not None:
            y_mat = np.column_stack(
                [
                    d.data[f"_hea_resp_{k}"].to_numpy().astype(float)
                    for k in range(len(resp_cols))
                ]
            )
            y = y_mat[:, 0]
        else:
            y = _coerce_response(d.y, family)
        # A binomial factor response's levels, which simulate draws as.
        self._resp_levels = (
            _response_levels(d.y)
            if y_mat is None and family.name == "binomial"
            else None
        )

        n = len(y)
        # model.offset: the (offset) column, then each offset() term added
        off = np.zeros(n) if offset is None else offset.copy()
        for off_node in d.expanded.offsets:
            off = off + _eval_atom(off_node, d.data).values.flatten().astype(float)

        # lFormula / glFormula: glmer allows as many levels (and random
        # effects) as observations.
        allow_n = not _is_gaussian_id
        _check_nlevels(re.flist_levels, n, ctrl, allow_n=allow_n)
        _check_zdims(re, n, ctrl, allow_n=allow_n)
        _check_zrank(re.Z, n, ctrl, allow_n=allow_n)

        X_arr = d.X.to_numpy().astype(float)
        if X_arr.shape == (0, 0):
            X_arr = np.zeros((n, 0))
        col_names = list(d.X.columns)
        # lFormula's autoscale: scale() of the columns other than the
        # intercept, before chkRank.drop.cols and checkScaleX. The fit runs on
        # the scaled X; _undo_autoscale maps beta and its covariance back.
        xs_center: dict[str, float] | None = None
        xs_scale: dict[str, float] | None = None
        if ctrl["autoscale"]:
            other = [j for j, c in enumerate(col_names) if c != "(Intercept)"]
            if other:
                X_arr = X_arr.copy()
                X_arr[:, other], _ce, _sc = _r_scale(X_arr[:, other])
                xs_center = {col_names[j]: float(v) for j, v in zip(other, _ce)}
                xs_scale = {col_names[j]: float(v) for j, v in zip(other, _sc)}
        X_arr_kept, kept_names, dropped_names, msg_rankdrop = _check_rank_drop_cols(
            X_arr,
            col_names,
            tol=1e-7,
            action=ctrl["check.rankX"],
        )
        X_for_fit = (
            pl.DataFrame(
                {c: X_arr_kept[:, i] for i, c in enumerate(kept_names)},
                schema=kept_names,
            )
            if (dropped_names or xs_scale is not None)
            else d.X
        )
        self._dropped_cols = dropped_names

        # checkScaleX runs on the autoscaled X; its *rescale kinds divide the
        # flagged columns by their SDs, undone after the fit with the
        # autoscale factors.
        _cols = list(X_for_fit.columns)
        _Xs, _xscale, msg_scale_x = _check_scale_x(
            X_for_fit.to_numpy().astype(float), _cols, ctrl["check.scaleX"]
        )
        if _xscale is not None:
            X_for_fit = pl.DataFrame({_c: _Xs[:, _j] for _j, _c in enumerate(_cols)})
            if xs_scale is None:
                xs_scale = dict(_xscale)
            else:
                for _c, _v in _xscale.items():
                    xs_scale[_c] = xs_scale[_c] * _v
        # The back-transform covers the columns the fit kept.
        if xs_scale is not None:
            xs_scale = {c: v for c, v in xs_scale.items() if c in _cols}
            if xs_center is not None:
                xs_center = {c: xs_center[c] for c in xs_scale}
        self._autoscale_center = xs_center
        self._autoscale_scale = xs_scale or None
        # .merMod.msgs: the messages left on X by chkRank.drop.cols and
        # checkScaleX, printed as the "fit warnings" block.
        self._fit_msgs = [m for m in (msg_rankdrop, msg_scale_x) if m]

        # (g)lmer, after its formula module: lmer takes one response column,
        # glmer two for a binomial family.
        if y_mat is not None and (
            _is_gaussian_id or family.name != "binomial" or y_mat.shape[1] > 2
        ):
            raise ValueError(
                "can't handle matrix-valued responses: consider using refit()"
            )

        # calc.derivs=None (lme4's NULL) resolves as (g)lmer() does: the
        # derivatives only when nobs < check.conv.nobsmax and npar <
        # check.conv.nparmax, npar being length(rho$lower) (θ, and β too in
        # glmer's (θ, β) stage). An explicit True/False passes through.
        calc_derivs_resolved = ctrl["calc.derivs"]
        if calc_derivs_resolved is None:
            npar_opt = len(re.theta) + (
                0 if _is_gaussian_id or nAGQ == 0 else X_for_fit.width
            )
            calc_derivs_resolved = bool(
                n < ctrl["check.conv.nobsmax"] and npar_opt < ctrl["check.conv.nparmax"]
            )

        restart_edge_resolved = (
            ctrl["restart_edge"]
            if "restart_edge" in (control or {})
            else _is_gaussian_id
        )
        if restart_edge_resolved and not _is_gaussian_id:
            # lme4's optimizeGlmer raises for restart_edge=TRUE (modular.R:869).
            raise NotImplementedError(
                "restart_edge is not implemented for glmer (matches lme4's "
                "optimizeGlmer); use restart_edge=False."
            )

        fit_inputs = _FitInputs(
            X_df=X_for_fit,
            y=y if y_mat is None else y_mat,
            y_integer=isinstance(d.y, pl.Series)
            and (d.y.dtype.is_integer() or d.y.dtype == pl.Boolean),
            re_terms=re,
            offset=off,
            family=family,
            reml=REML,
            weights=weights,
            mustart=mustart,
            etastart=etastart,
            start=start,
            nagq0_init_step=ctrl["nAGQ0initStep"]
            if "nAGQ0initStep" in (control or {})
            else nAGQ0initStep,
            nAGQ=nAGQ,
            tol_pwrss=ctrl["tolPwrss"],
            comp_dev=bool(ctrl["compDev"]),
            calc_derivs=calc_derivs_resolved,
            force_calc_derivs=bool(_is_gaussian_id and ctrl["calc.derivs"]),
            use_last_params=ctrl["use.last.params"],
            verbose=verbose,
            opt_ctrl=ctrl["optCtrl"],
            optimizer=(
                ctrl["optimizer"] if _is_gaussian_id else tuple(ctrl["optimizer"])
            ),
            check_conv={
                k: ctrl[k]
                for k in (
                    "check.conv.nobsmax",
                    "check.conv.nparmax",
                    "check.conv.grad",
                    "check.conv.singular",
                    "check.conv.hess",
                )
            },
            expanded=d.expanded,
            data=d.data
            if resp_cols is None
            else d.data.drop(_matrix_response_stash(len(resp_cols))),
            check_response=None
            if _is_gaussian_id
            else ctrl["check.response.not.const"],
            dev_fun_only=devFunOnly,
            restart_edge=restart_edge_resolved,
            boundary_tol=ctrl["boundary.tol"],
        )

        self._fit_inputs = fit_inputs
        self._fit_from_components(fit_inputs)
        if devFunOnly:
            return
        self._undo_autoscale()

    # The attributes gmm.__init__ sets before _fit_from_components.
    _INIT_STATE = (
        "formula",
        "_call",
        "_call_args",
        "REML",
        "_nAGQ",
        "_offset_arg",
        "_weights_arg",
        "_contrasts_arg",
        "_basis_state",
        "_control_arg",
        "_na_exclude_mask",
        "_resp_levels",
        "_dropped_cols",
        "_autoscale_center",
        "_autoscale_scale",
        "_fit_msgs",
    )

    def _beta_fitted(self) -> np.ndarray:
        """Beta on the scale of the fitted X (lme4's ``object@beta``): what
        ``fixef`` reports, unless autoscale or ``check.scaleX``'s rescale
        scaled X."""
        b = getattr(self, "_beta_fit", None)
        return np.asarray(self._beta if b is None else b, dtype=float)

    def _scale_vcov(self, vcov) -> np.ndarray:
        """``vcov.merMod``'s ``scale_vcov``: the covariance mapped back from
        the autoscaled X (the identity without autoscale or a rescale)."""
        vv = np.array(vcov, dtype=float)
        sc = self._autoscale_scale
        if not sc:
            return vv
        cols = list(self.column_names)
        ce = self._autoscale_center
        idx = [cols.index(c) for c in sc]
        s_v = np.array([sc[c] for c in sc])
        icpt = cols.index("(Intercept)") if "(Intercept)" in cols else None
        other = [j for j in range(len(cols)) if j != icpt]
        if icpt is not None and ce is not None and other == idx:
            c_v = np.array([ce[c] for c in sc])
            cs = c_v / s_v
            sig_0sq = vv[icpt, icpt]
            sig_0isq = vv[icpt, other]
            total1 = -2.0 * r_sum(cs * sig_0isq)
            small_vv = vv[np.ix_(other, other)]
            m_cs = r_matprod(small_vv, cs[:, None])[:, 0]
            total2 = float(r_crossprod(cs, m_cs[:, None])[0, 0])
            vv[icpt, icpt] = sig_0sq + total1 + total2
            updated_2 = sig_0isq / s_v - m_cs / s_v
            vv[icpt, other] = updated_2
            vv[other, icpt] = updated_2
            inv = 1.0 / s_v
            vv[np.ix_(other, other)] = small_vv * np.multiply.outer(inv, inv)
            return vv
        T = np.eye(len(cols))
        T[idx, idx] = 1.0 / s_v
        if icpt is not None and ce is not None:
            T[icpt, idx] = -np.array([ce[c] for c in sc]) / s_v
        return T @ vv @ T.T

    def _vcov_of(self, use_hessian=None, correlation=True) -> np.ndarray:
        """``vcov(object, correlation, use.hessian = use_hessian)``
        (``vcov.merMod``) with its warnings and errors, mapped back from an
        autoscaled X."""
        V = _vcov_mermod(
            *self._vcov_parts, use_hessian=use_hessian, correlation=correlation
        )
        return self._scale_vcov(V)

    def _vcov_at_fit(self) -> np.ndarray:
        """The fit's stored covariance: ``vcov.merMod``'s default, without
        the warnings R gives when ``vcov`` or ``summary`` is called (those
        calls give them here too), an NA matrix where it stops."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return _vcov_mermod(*self._vcov_parts)
            except (ValueError, np.linalg.LinAlgError):
                p = np.asarray(self._vcov_parts[0]).shape[0]
                return np.full((p, p), np.nan)

    def _undo_autoscale(self) -> None:
        """``fixef.merMod`` and ``vcov.merMod``'s ``scale_vcov``: beta and
        its covariance mapped back from the scaled X, the slopes divided by
        their scales and the intercept shifted by ``sum(beta * center /
        scale)``. ``_beta_fit`` keeps beta on the scale of ``self.X``, the
        fitted X, for what the fit's own design multiplies (lme4's
        ``object@beta``)."""
        self._beta_fit = np.asarray(self._beta, dtype=float).copy()
        sc = self._autoscale_scale
        if not sc:
            return
        cols = list(self.column_names)
        ce = self._autoscale_center
        idx = [cols.index(c) for c in sc]
        s_v = np.array([sc[c] for c in sc])
        icpt = cols.index("(Intercept)") if "(Intercept)" in cols else None

        ff = np.array(self._beta, dtype=float)
        if icpt is not None:
            shift = 0.0
            if ce is not None:
                c_v = np.array([ce[c] for c in sc])
                shift = r_sum((ff[idx] * c_v) / s_v)
            ff[icpt] = ff[icpt] - shift
        ff[idx] = ff[idx] / s_v

        vv = self._scale_vcov(self._vcov_beta_arr)

        self._beta = ff
        self._vcov_beta_arr = vv
        self._se_beta = np.sqrt(np.diag(vv))
        _b, _se = self._beta, self._se_beta

        def _df1(arr):
            return pl.DataFrame({cc: [float(arr[i])] for i, cc in enumerate(cols)})

        self.bhat = _df1(_b)
        self.fixef = self.bhat
        if hasattr(self, "se_bhat"):
            self.se_bhat = _df1(_se)
        with np.errstate(divide="ignore", invalid="ignore"):
            _tz = _b / _se
        if hasattr(self, "t_values"):
            self.t_values = _df1(_tz)
        if hasattr(self, "z_values"):
            self.z_values = _df1(_tz)
        if hasattr(self, "vcov_beta"):
            self.vcov_beta = pl.DataFrame(
                {cc: self._vcov_beta_arr[:, i] for i, cc in enumerate(cols)}
            )

    def _fit_from_components(self, inputs: _FitInputs) -> None:
        """Fit the model given pre-assembled design pieces."""
        is_gaussian_identity = (
            inputs.family.name == "gaussian" and inputs.family.link.name == "identity"
        )
        if not is_gaussian_identity:
            self._fit_glmm_from_components(inputs)
            return
        # mkRespMod's response and weights checks
        if not np.all(np.isfinite(inputs.y)):
            raise ValueError("NA/NaN/Inf in 'y'")
        sqrt_w = None
        if inputs.weights is not None:
            w_arr = np.asarray(inputs.weights, dtype=float)
            if w_arr.shape != (len(inputs.y),):
                raise ValueError("length(weights) == n is not TRUE")
            if not np.all(w_arr >= 0):
                raise ValueError("all(weights >= 0) is not TRUE")
            sqrt_w = np.sqrt(w_arr)
        self._sqrt_w = sqrt_w
        self._log_det_weights = (
            0.0 if sqrt_w is None else float(np.sum(np.log(w_arr[w_arr > 0])))
        )

        re = inputs.re_terms
        X_df = inputs.X_df
        y = inputs.y
        X = X_df.to_numpy().astype(float)
        if X.shape == (0, 0):
            X = np.zeros((len(y), 0), dtype=float)
        Z = re.Z
        n, p = X.shape
        q = Z.shape[1]
        off = inputs.offset
        y_solve = y - off
        yw = y_solve if sqrt_w is None else y_solve * sqrt_w
        # lmerResp's REML is p for a REML fit, and dims[["REML"]] is that
        # integer: without fixed effects the fit is ML.
        REML = bool(inputs.reml) and p > 0
        self.REML = REML

        self.family = inputs.family
        self._offset = off
        self.data = inputs.data
        self._expanded = inputs.expanded
        self.X = X_df
        self.y = y
        self._y_solve = yw
        self.Z = Z
        self.column_names = list(X_df.columns)
        self.n = n
        self.p = p
        self.q = q
        self._re = re

        bar_sizes = _bar_sizes(re.cnms)
        self._bar_sizes = bar_sizes
        self.n_groups = {g: len(levs) for g, levs in re.flist_levels.items()}

        template = re.Lambdat
        lt_theta_pos, lt_indices, lt_indptr = _sparse_Lt_spec(template)
        Z_sp = csc_array(Z)  # original-space (fitted/ranef)
        eye_q_sp = eye_array(q, format="csc")
        if sqrt_w is None:
            Xw, Z_sp_w = X, Z_sp
        else:
            Xw = X * sqrt_w[:, None]
            Z_sp_w = csc_array(Z_sp.multiply(sqrt_w[:, None]))
        XtX = Xw.T @ Xw
        Xty = Xw.T @ yw
        yty = float(yw @ yw)
        log2pi = float(np.log(2.0 * np.pi))

        self._template = template
        self._lt_theta_pos = lt_theta_pos
        self._lt_indices = lt_indices
        self._lt_indptr = lt_indptr
        self._lt_shape = template.shape
        self._Z_sp = Z_sp  # original-space Z (fitted, RE contrib)
        self._Z_sp_solve = Z_sp_w  # √w-scaled Z for the profiled deviance
        self._X_solve = Xw  # √w-scaled X for the profiled deviance
        self._eye_q_sp = eye_q_sp
        self._chol_factor = None
        # lme4's lmer_dev state (merPredD + lmerResp). Zero prior weights make
        # lme4's log|W| infinite; those fits keep the Schur-form deviance below.
        self._lmer = None
        if sqrt_w is None or bool(np.all(w_arr > 0)):
            self._lmer, self._chol_factor = make_lmer_dev(
                X,
                y,
                np.zeros(n) + off,
                None if sqrt_w is None else w_arr,
                Z_sp.T,
                lt_indptr,
                lt_indices,
                lt_theta_pos,
                p if REML else 0,
            )
        self._XtX = XtX
        self._Xty = Xty
        self._yty = yty
        self._log2pi = log2pi

        diag_set = set(_theta_diag_idx(bar_sizes))
        self._diag_set = diag_set
        bounds = [
            (0.0, None) if i in diag_set else (None, None) for i in range(len(re.theta))
        ]
        self._theta_bounds = bounds

        if inputs.dev_fun_only:
            tnames = [f"theta{i + 1}" for i in range(len(re.theta))]
            lb = np.array([b[0] if b[0] is not None else -np.inf for b in bounds])
            ub = np.array([b[1] if b[1] is not None else np.inf for b in bounds])
            fn = self._reml_deviance if inputs.reml else self._ml_deviance
            self.devfun = _DevFunHandle(fn, tnames, lb, ub)
            self._dev_fun_only = True
            return

        theta0 = re.theta.astype(float).copy()
        if inputs.start is not None:
            # lmer start= warm-start (lme4 getStart, modular.R:472-533): θ only.
            theta0 = _lmer_start_theta(inputs.start, re.theta.shape)
        else:
            t0 = _lmer_intercept_start(y, inputs.y_integer, re)
            if t0 is not None:
                theta0 = t0
        _devfun_g = self._reml_deviance if REML else self._ml_deviance
        _lo = np.array([b[0] if b[0] is not None else -np.inf for b in bounds])
        _hi = np.array([b[1] if b[1] is not None else np.inf for b in bounds])
        # lmer(): optimizeLmer over the profiled deviance with lmerControl's
        # optimizer (lme4's default nloptwrap), calc.derivs from the nobs and
        # npar rule unless given, force.calc.derivs = the given calc.derivs.
        optimizer = inputs.optimizer
        if not isinstance(optimizer, str):
            optimizer = "nloptwrap"
        last = {"theta": theta0.copy()}

        def devfun(par):
            last["theta"] = np.array(par, dtype=float)
            return _devfun_g(last["theta"].copy())

        if inputs.refit:
            # refit.merMod: optwrap from the fitted θ with calc.derivs as the
            # fit had derivatives; checkConv with the bounds only.
            opt = _optwrap(
                optimizer,
                devfun,
                theta0,
                _lo,
                _hi,
                inputs.opt_ctrl,
                calc_derivs=inputs.calc_derivs,
                last_theta=lambda: last["theta"],
            )
            check_size = {}
        else:
            opt = _optimize_lmer(
                devfun,
                theta0,
                _lo,
                _hi,
                optimizer=optimizer,
                restart_edge=inputs.restart_edge,
                boundary_tol=inputs.boundary_tol,
                verbose=inputs.verbose,
                control=inputs.opt_ctrl,
                calc_derivs=inputs.calc_derivs,
                force_calc_derivs=inputs.force_calc_derivs,
                use_last_params=inputs.use_last_params,
                last_theta=lambda: last["theta"],
            )
            # lmer(): checkConv with nobs and npar = length(rho$lower).
            check_size = {"nobs": n, "ndim": _lo.size}
        lme4conv = _check_conv(
            opt["derivs"],
            opt["par"],
            inputs.check_conv or _GLMER_CHECK_CONV,
            _lo,
            _hi,
            **check_size,
        )
        # mkMerMod: theta is pp$theta, the last evaluation's.
        theta_hat = last["theta"].copy()
        self.theta = theta_hat
        self._optim = opt

        Lt = self._build_Lt_sparse(theta_hat)
        K = self._lmer
        if K is None:
            ZL = Z_sp_w @ Lt.T
            M = (ZL.T @ ZL + eye_q_sp).tocsc()
            if self._chol_factor is None:
                self._chol_factor = cho_factor(M)
            else:
                self._chol_factor.factorize(M)
        F = self._chol_factor

        # Snapshot Λ and L at the MLE. profile()/_ranef() re-factorize
        # _chol_factor at non-MLE θ, so freezing copies here detaches us from
        # those. L is in CHOLMOD's permuted ordering — lower triangular by
        # construction; that's also the ordering Bates' Fig 2.4 shows.
        # ``_L_perm`` is that ordering, needed by anything that solves
        # against ``L`` directly (``L Lᵀ == M[p][:, p]``). Λ and L stay
        # sparse, as lme4's ``Lambdat`` (a ``dgCMatrix``) and ``getME("L")``
        # (a ``dCHMsimpl``) do: a dense q×q snapshot is quadratic in q for a
        # linear amount of data.
        self.Lambda = csc_array(Lt.T)
        self.L = csc_array(F.L)
        self._L_perm = F.P

        if K is not None:
            # beta(1) = beta0 + delb and u(1) = u0 + delu with beta0 = u0 = 0;
            # sigmaML = sqrt(pwrss / n), sigmaREML = sqrt(pwrss / n * (n / nmp));
            # vcov = sigma(m)^2 * unsc(); fitted is resp$mu, the Pearson
            # residuals resp$wtres.
            beta = np.asarray(K.delb)
            self._u = np.asarray(K.delu)
            sigma_ml = (K.wrss + K.sqrl) / n
            sigma = math.sqrt(sigma_ml * (n / (n - p)) if REML else sigma_ml)
            self.sigma = sigma
            self.sigma_squared = sigma * sigma
            self.fitted = np.asarray(K.mu)
            self.residuals = y - self.fitted
            # A constant response fits with sigma == 0; R's division is
            # IEEE's, NaN/Inf without a warning.
            self._wtres = np.asarray(K.wtres, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                self.scaled_residuals = self._wtres / sigma
            unsc = np.asarray(K.unsc()).reshape(p, p, order="F")
        else:
            ZLty = np.asarray(ZL.T @ yw).ravel()
            ZLtX = np.asarray(ZL.T @ Xw)
            M_inv_ZLty = F.solve(ZLty)
            M_inv_ZLtX = F.solve(ZLtX)
            cu_sq = float(np.einsum("i,i->", ZLty, M_inv_ZLty))
            XtX_eff = XtX - np.einsum("ij,ik->jk", ZLtX, M_inv_ZLtX)
            Rx = np.linalg.cholesky(XtX_eff)
            rhs = Xty - np.einsum("ij,i->j", ZLtX, M_inv_ZLty)
            cb = solve_triangular(Rx, rhs, lower=True)
            beta = solve_triangular(Rx.T, cb, lower=False)
            rss = yty - cu_sq - float(np.einsum("i,i->", cb, cb))
            self._u = F.solve(ZLty - np.einsum("ij,j->i", ZLtX, beta))

            sigma2 = rss / (n - p) if REML else rss / n
            sigma = float(np.sqrt(sigma2))
            self.sigma = sigma
            self.sigma_squared = sigma2

            ZL_orig = ZL if sqrt_w is None else Z_sp @ Lt.T
            self.fitted = np.einsum("ij,j->i", X, beta) + ZL_orig @ self._u + off
            self.residuals = y - self.fitted
            self._wtres = self.residuals if sqrt_w is None else sqrt_w * self.residuals
            with np.errstate(divide="ignore", invalid="ignore"):
                self.scaled_residuals = self._wtres / sigma

            Rx_inv = solve_triangular(Rx, np.eye(p), lower=True)
            unsc = np.einsum("ij,ik->jk", Rx_inv, Rx_inv)
        derivs = opt.get("derivs")
        self._vcov_parts = (
            unsc,
            float(sigma),
            None if derivs is None else np.asarray(derivs[1], dtype=float),
            len(theta_hat),
        )
        vcov_beta = self._vcov_at_fit()
        se_beta = np.sqrt(np.diag(vcov_beta))
        self._vcov_beta_arr = vcov_beta
        self.vcov_beta = pl.DataFrame(
            {c: vcov_beta[:, i] for i, c in enumerate(self.column_names)}
        )

        self._beta = beta
        self._se_beta = se_beta
        self.bhat = pl.DataFrame(
            {c: [float(beta[i])] for i, c in enumerate(self.column_names)}
        )
        self.fixef = self.bhat  # R-canonical alias
        self.se_bhat = pl.DataFrame(
            {c: [float(se_beta[i])] for i, c in enumerate(self.column_names)}
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            t_vals = beta / se_beta
        self.t_values = pl.DataFrame(
            {c: [float(t_vals[i])] for i, c in enumerate(self.column_names)}
        )

        S_blocks, sd_blocks, cor_blocks = _mk_varcorr(
            sigma, _per_bar_relative_cov(theta_hat, bar_sizes)
        )
        self.sd_re: dict[str, np.ndarray] = {}
        self.corr_re: dict[str, np.ndarray | None] = {}
        self._vc_S: dict[str, np.ndarray] = {}
        for key, Si, sd, cor in zip(re.cnms.keys(), S_blocks, sd_blocks, cor_blocks):
            self.sd_re[key] = sd
            self.corr_re[key] = cor if Si.shape[0] > 1 else None
            self._vc_S[key] = Si

        self.npar = p + len(theta_hat) + 1
        fval = float(opt["fval"])
        if REML:
            self.REML_criterion = fval
        else:
            self.deviance = fval
            self.loglike = -0.5 * fval
            self.df_resid = n - self.npar
        self.AIC = fval + 2.0 * self.npar
        self.BIC = fval + np.log(n) * self.npar

        self.optinfo = _optinfo(opt, lme4conv)
        self._assert_fit_contract()

    def _fit_glmm_from_components(self, inputs: _FitInputs) -> None:
        """Fit a GLMM by Laplace approximation. Mirrors ``glmer`` (lmer.R:148-198)."""
        re = inputs.re_terms
        X_df = inputs.X_df
        y = inputs.y
        family = inputs.family
        X = X_df.to_numpy().astype(float)
        if X.shape == (0, 0):
            X = np.zeros((len(y), 0), dtype=float)
        Z = re.Z
        Z_sp = csc_array(Z)
        n, p = X.shape
        q = Z.shape[1]
        off = inputs.offset

        self.family = family
        self._offset = off
        self.data = inputs.data
        self._expanded = inputs.expanded
        self.X = X_df
        self.Z = Z
        self.column_names = list(X_df.columns)
        self.n = n
        self.p = p
        self.q = q
        self._re = re

        bar_sizes = _bar_sizes(re.cnms)
        self._bar_sizes = bar_sizes
        self.n_groups = {g: len(levs) for g, levs in re.flist_levels.items()}

        diag_set = set(_theta_diag_idx(bar_sizes))
        self._diag_set = diag_set
        bounds_theta = [
            (0.0, None) if i in diag_set else (None, None) for i in range(len(re.theta))
        ]
        self._theta_bounds = bounds_theta
        n_theta = len(re.theta)

        pred = _glmer_pred(X, Z_sp, re)
        if inputs.refit:
            _glmer_pp_copy(pred, inputs.refit_pp)
        resp = _GlmResponse(
            family,
            y,
            weights=inputs.weights,
            offset=off,
            mustart=inputs.mustart,
            etastart=inputs.etastart,
        )
        if inputs.check_response is not None and len(resp.y) > 0:
            _check_response(resp.y, inputs.check_response)
        self.y = resp.y
        self._binom_n = resp.n.copy() if np.ndim(y) == 2 else None

        theta0 = re.theta.astype(float).copy()
        # User-supplied starting values override the defaults. Mirror lme4's
        # ``getStart`` (modular.R:472-533): None → no override; ndarray →
        # θ-only; dict → keys ``theta``/``par`` and ``beta``/``fixef``.
        beta_user_start: np.ndarray | None = None
        if inputs.start is not None:
            if isinstance(inputs.start, dict):
                if "theta" in inputs.start and "par" in inputs.start:
                    raise ValueError("start= must not have both 'theta' and 'par' keys")
                if "beta" in inputs.start and "fixef" in inputs.start:
                    raise ValueError(
                        "start= must not have both 'beta' and 'fixef' keys"
                    )
                if "theta" in inputs.start or "par" in inputs.start:
                    theta0 = np.asarray(
                        inputs.start.get("theta", inputs.start.get("par")),
                        dtype=float,
                    ).copy()
                    if theta0.shape != re.theta.shape:
                        raise ValueError(
                            f"start theta has shape {theta0.shape}; expected "
                            f"{re.theta.shape}"
                        )
                if "beta" in inputs.start or "fixef" in inputs.start:
                    beta_user_start = np.asarray(
                        inputs.start.get("beta", inputs.start.get("fixef")),
                        dtype=float,
                    ).copy()
                    if beta_user_start.shape != (p,):
                        raise ValueError(
                            f"start beta has shape {beta_user_start.shape}; "
                            f"expected ({p},)"
                        )
                bad = set(inputs.start) - {"theta", "par", "beta", "fixef"}
                if bad:
                    raise ValueError(f"unrecognised start keys: {sorted(bad)}")
            else:
                theta0 = np.asarray(inputs.start, dtype=float).copy()
                if theta0.shape != re.theta.shape:
                    raise ValueError(
                        f"start has shape {theta0.shape}; expected {re.theta.shape}"
                    )

        nagq0_init_step = inputs.nagq0_init_step
        tol_pwrss = inputs.tol_pwrss
        maxit_pwrss = inputs.maxit_pwrss
        optimizer = inputs.optimizer
        verbose_pirls = int(inputs.verbose)  # rho$verbose

        lb_theta = np.array(
            [-np.inf if lo is None else float(lo) for (lo, _) in bounds_theta]
        )
        ub_theta = np.array(
            [np.inf if hi is None else float(hi) for (_, hi) in bounds_theta]
        )
        lb_beta = np.full(p, -np.inf)
        ub_beta = np.full(p, np.inf)

        n_agq = inputs.nAGQ
        nagq_init = 0 if nagq0_init_step else n_agq

        def agq_args():
            return _agq_args(re, n_agq)

        def make_stage1():
            # updateGlmerDevfun: lp0 again, the base offset, and for nAGQ > 1
            # the GH rule over the single scalar random-effects term.
            agq_kwargs = agq_args() if n_agq > 1 else {}
            return resp.offset.copy(), _glmm_devfun_factory(
                pred,
                resp,
                nagq=n_agq,
                tol_pwrss=tol_pwrss,
                maxit_pwrss=maxit_pwrss,
                verbose=verbose_pirls,
                comp_dev=inputs.comp_dev,
                **agq_kwargs,
            )

        def last_theta():
            return pred.theta.copy()

        if inputs.refit:
            opt, devfun_stage1, lme4conv = _glmer_refit_opt(
                pred,
                resp,
                inputs,
                n_agq,
                agq_args,
                make_stage1,
                last_theta,
                theta0,
                beta_user_start,
                lb_theta,
                ub_theta,
            )
            opt0 = None
        else:
            # mkGlmerDevfun: PIRLS from mustart, over u only when nAGQinit > 0,
            # fixes lp0, and gives the deviance over θ (mkdevfun's nAGQ = 0
            # closure).
            _pwrss_update(
                pred,
                resp,
                u_only=nagq_init > 0,
                tol=tol_pwrss,
                maxit=maxit_pwrss,
                verbose=verbose_pirls,
            )
            devfun_stage0 = _glmm_devfun_factory(
                pred,
                resp,
                nagq=0,
                tol_pwrss=tol_pwrss,
                maxit_pwrss=maxit_pwrss,
                verbose=verbose_pirls,
                comp_dev=inputs.comp_dev,
            )
            if inputs.dev_fun_only and n_agq == 0:
                tnames = [f"theta{i + 1}" for i in range(n_theta)]
                self.devfun = _DevFunHandle(devfun_stage0, tnames, lb_theta, ub_theta)
                self._dev_fun_only = True
                return

            opt0 = None
            if nagq_init == 0:
                opt0 = _optimize_glmer(
                    devfun_stage0,
                    theta0,
                    lb_theta,
                    ub_theta,
                    optimizer=optimizer[0],
                    restart_edge=inputs.restart_edge if n_agq == 0 else False,
                    boundary_tol=inputs.boundary_tol if n_agq == 0 else 0.0,
                    verbose=inputs.verbose,
                    control=inputs.opt_ctrl,
                    nagq=0,
                    calc_derivs=False,
                    use_last_params=False,
                    beta_sd=None,
                    last_theta=last_theta,
                    reset_offset=None,
                )
            devfun_stage1 = None
            if n_agq > 0:
                base_offset, devfun_stage1 = make_stage1()
                if inputs.dev_fun_only:
                    tnames = [f"theta{i + 1}" for i in range(n_theta)]
                    bnames = list(inputs.X_df.columns)
                    self.devfun = _DevFunHandle(
                        devfun_stage1,
                        tnames + bnames,
                        np.concatenate([lb_theta, lb_beta]),
                        np.concatenate([ub_theta, ub_beta]),
                    )
                    self._dev_fun_only = True
                    return

                def reset_offset():
                    resp.offset = base_offset.copy()

                # getStart: pp$theta (the user's θ is pp$theta only without a
                # first stage; updateStart replaces it with that stage's
                # optimum otherwise) and pp$delb, or the user's β.
                theta_start = theta0 if nagq_init > 0 else pred.theta.copy()
                beta_start = (
                    beta_user_start if beta_user_start is not None else pred.delb.copy()
                )
                opt = _optimize_glmer(
                    devfun_stage1,
                    np.concatenate([theta_start, beta_start]),
                    np.concatenate([lb_theta, lb_beta]),
                    np.concatenate([ub_theta, ub_beta]),
                    optimizer=optimizer[1],
                    restart_edge=inputs.restart_edge,
                    boundary_tol=inputs.boundary_tol,
                    verbose=inputs.verbose,
                    control=inputs.opt_ctrl,
                    nagq=n_agq,
                    calc_derivs=inputs.calc_derivs,
                    use_last_params=inputs.use_last_params,
                    beta_sd=lambda: np.sqrt(np.diag(np.asarray(pred.unsc()))),
                    last_theta=last_theta,
                    reset_offset=reset_offset,
                    dpars=np.arange(n_theta),
                )
            else:
                opt = opt0
            # glmer(): checkConv on opt$par with rho$lower/upper (θ and, past
            # stage 0, β), nobs and npar = length(rho$lower), when calc.derivs.
            if n_agq > 0:
                rho_lower = np.concatenate([lb_theta, np.full(p, -np.inf)])
                rho_upper = np.concatenate([ub_theta, np.full(p, np.inf)])
            else:
                rho_lower, rho_upper = lb_theta, ub_theta
            lme4conv = None
            if inputs.calc_derivs:
                if inputs.verbose > 10:
                    sys.stdout.write("checking convergence\n")
                lme4conv = _check_conv(
                    opt["derivs"],
                    opt["par"],
                    inputs.check_conv or _GLMER_CHECK_CONV,
                    rho_lower,
                    rho_upper,
                    nobs=n,
                    ndim=rho_lower.size,
                )
        self._optim_stage0 = opt0 if n_agq > 0 else None
        self._optim = opt
        self._devfun_stage1 = devfun_stage1
        # object@pp as mkMerMod stores it, what refit.merMod copies; later
        # evaluations of the deviance function (profile) do not move it.
        self._pp_end = _glmer_pp_state(pred)
        # mkMerMod: θ and u from the last evaluation; β from opt$par when it
        # carries one (nAGQ > 0), else pp$beta(1).
        theta_hat = pred.theta.copy()
        beta_hat = (
            np.asarray(opt["par"], dtype=float)[n_theta:].copy()
            if n_agq > 0
            else pred.beta(1.0).copy()
        )

        self.theta = theta_hat
        self._beta = beta_hat
        self._pred = pred
        self._resp = resp
        self.method = "glmer.ML"  # lme4's @resp$family != gaussian path

        template = re.Lambdat
        lt_theta_pos, lt_indices, lt_indptr = _sparse_Lt_spec(template)
        self._template = template
        self._lt_theta_pos = lt_theta_pos
        self._lt_indices = lt_indices
        self._lt_indptr = lt_indptr
        self._lt_shape = template.shape
        self._Z_sp = Z_sp
        self._Z_sp_solve = Z_sp
        self._eye_q_sp = eye_array(q, format="csc")
        self._chol_factor = pred.chol_factor

        self.Lambda = csc_array(pred.lambdat_sp.T)
        self.L = csc_array(pred.chol_factor.L)
        self._L_perm = pred.chol_factor.P
        self._u = pred.u(1.0).copy()

        self.mu = resp.mu.copy()
        self.eta = resp.eta.copy()
        self.linear_predictors = self.eta
        self.fitted = self.mu
        self.fitted_values = self.mu
        self.residuals = self._deviance_residuals_signed()
        self.working_weights = resp.sqrt_x_wt**2
        self.prior_weights = resp.weights.copy()

        # ----- scale (σ) ---------------------------------------------------
        # sigma.merMod: 1 when the family has no scale (Poisson, binomial);
        # otherwise mkMerMod's sigmaML, sqrt(pwrss / n) with pwrss the final
        # state's resp$wrss() (the squared norm of the Pearson residuals
        # sqrt(w / V(mu)) * (y - mu)) plus pp$sqrL(1), each summed in order.
        if _has_no_scale(family):
            self.sigma = 1.0
            self.sigma_squared = 1.0
            use_sc = 0
        else:
            pwrss = resp.wrss + pred.sqr_l_u(1.0)
            self.sigma = math.sqrt(pwrss / n)
            self.sigma_squared = self.sigma * self.sigma
            use_sc = 1

        # ----- SE(β̂) / vcov_beta ------------------------------------------
        # vcov.merMod on object@pp's unsc() and the optimizer's Hessian over
        # (θ, β), which a stage-2 fit with calc.derivs carries.
        derivs = opt.get("derivs")
        self._vcov_parts = (
            np.asarray(pred.unsc(), dtype=float),
            float(self.sigma),
            None if derivs is None else np.asarray(derivs[1], dtype=float),
            n_theta,
        )
        vcov_beta = self._vcov_at_fit()
        se_beta = np.sqrt(np.diag(vcov_beta))
        self._vcov_beta_arr = vcov_beta
        self.vcov_beta = pl.DataFrame(
            {c: vcov_beta[:, i] for i, c in enumerate(self.column_names)}
        )
        self._se_beta = se_beta
        self.bhat = pl.DataFrame(
            {c: [float(beta_hat[i])] for i, c in enumerate(self.column_names)}
        )
        self.fixef = self.bhat
        self.se_bhat = pl.DataFrame(
            {c: [float(se_beta[i])] for i, c in enumerate(self.column_names)}
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            t_vals = np.where(
                se_beta > 0, beta_hat / np.where(se_beta > 0, se_beta, 1.0), 0.0
            )
        self.t_values = pl.DataFrame(
            {c: [float(t_vals[i])] for i, c in enumerate(self.column_names)}
        )

        S_blocks, sd_blocks, cor_blocks = _mk_varcorr(
            self.sigma, _per_bar_relative_cov(theta_hat, bar_sizes), rel_re_covs=False
        )
        self.sd_re: dict[str, np.ndarray] = {}
        self.corr_re: dict[str, np.ndarray | None] = {}
        self._vc_S: dict[str, np.ndarray] = {}
        for key, Si, sd, cor in zip(re.cnms.keys(), S_blocks, sd_blocks, cor_blocks):
            self.sd_re[key] = sd
            self.corr_re[key] = cor if Si.shape[0] > 1 else None
            self._vc_S[key] = Si

        # ----- summary statistics -----------------------------------------
        # npar follows ``npar.merMod`` (lmer.R:1049): length(beta) +
        # length(theta) + useSc. useSc = 0 for scale-known.
        self.npar = p + len(theta_hat) + use_sc
        laplace = float(self._optim["fval"])
        self.deviance_laplace = laplace
        # deviance.merMod: sum(residuals(object, type = "deviance")^2), the
        # residuals naresid-padded (NA for an na.exclude row).
        self.deviance = float(r_sum(np.square(self._na_pad(self.residuals))))
        self.loglike = -0.5 * laplace
        self.df_resid = n - self.npar
        self.AIC = laplace + 2.0 * self.npar
        self.BIC = laplace + np.log(n) * self.npar

        self.optinfo = _optinfo(opt, lme4conv)
        self._assert_fit_contract()

    def _deviance_residuals_signed(self) -> np.ndarray:
        """``residuals.glmResp``'s deviance residuals: ``sqrt(pmax(0,
        devResid()))`` signed by ``y > mu``."""
        rp = getattr(self, "_resp", None)
        if rp is None:
            return np.asarray(self.y, dtype=float) - np.asarray(
                self.fitted, dtype=float
            )
        dr = rp.deviance_residuals()
        # pmax(0, devResid()): a slightly negative one is 0, NaN stays NaN.
        d = np.sqrt(np.where(np.isnan(dr) | (dr > 0.0), dr, 0.0))
        return np.where(rp.y > rp.mu, d, -d)

    def residuals_of(self, type: str = "deviance", scaled: bool = False) -> np.ndarray:
        """Residuals on the chosen scale — mirrors ``residuals.merMod``.

        Types:

        - ``"deviance"`` (default): signed √dev_resid_i.
        - ``"pearson"``: ``(y − μ) · √w / √V(μ)``.
        - ``"working"``: ``(y − μ) / μ_η`` (PIRLS working residual).
        - ``"response"``: ``y − μ`` on the response scale.

        ``scaled=True`` divides by σ̂ (lme4's ``residuals(., scaled=TRUE)``).

        A GLMM's are ``residuals.glmResp``'s. An LMM's are
        ``residuals.lmResp``'s: ``"response"`` and ``"working"`` are
        ``y − μ``, ``"deviance"`` and ``"pearson"`` the weighted
        ``wtres = sqrt(w) * (y − μ)`` (``y − μ`` without weights).
        """
        r = self._residuals_raw(type)
        if not scaled:
            return r
        with np.errstate(divide="ignore", invalid="ignore"):
            return r / self.sigma

    def _residuals_raw(self, type: str) -> np.ndarray:
        rp = getattr(self, "_resp", None)
        if rp is None:
            if type == "response" or type == "working":
                return np.asarray(self.y, dtype=float) - np.asarray(self.fitted)
            if type == "deviance" or type == "pearson":
                return np.asarray(self._wtres, dtype=float).copy()
            raise ValueError(
                f"unknown residual type {type!r}; expected one of "
                "'deviance', 'pearson', 'working', 'response'"
            )
        if type == "deviance":
            return self._deviance_residuals_signed()
        if type == "pearson":
            return np.asarray(rp.wt_res, dtype=float).copy()
        if type == "working":
            return rp.wrk_resids()
        if type == "response":
            return rp.y - rp.mu
        raise ValueError(
            f"unknown residual type {type!r}; expected one of "
            "'deviance', 'pearson', 'working', 'response'"
        )

    def _build_Lt_sparse(self, theta: np.ndarray) -> csc_array:
        """Build Λᵀ as a CSC sparse matrix from the precomputed structure."""
        data = np.asarray(theta, dtype=float)[self._lt_theta_pos]
        return csc_array(
            (data, self._lt_indices, self._lt_indptr),
            shape=self._lt_shape,
            copy=False,
        )

    def _chol_block(
        self,
        theta: np.ndarray,
        *,
        y: np.ndarray | None = None,
        X: np.ndarray | None = None,
        XtX: np.ndarray | None = None,
        Xty: np.ndarray | None = None,
        yty: float | None = None,
    ) -> tuple[float, float, float] | None:
        """Core Cholesky step. Returns ``(rss, log|Lz|, log|Rx|)`` at β̂_θ,
        or ``None`` if the factorization fails.
        """
        y = self._y_solve if y is None else y
        X = self._X_solve if X is None else X
        XtX = self._XtX if XtX is None else XtX
        Xty = self._Xty if Xty is None else Xty
        yty = self._yty if yty is None else yty
        Lt = self._build_Lt_sparse(theta)
        ZL = self._Z_sp_solve @ Lt.T
        M = (ZL.T @ ZL + self._eye_q_sp).tocsc()
        try:
            if self._chol_factor is None:
                self._chol_factor = cho_factor(M)
            else:
                self._chol_factor.factorize(M)
        except CholmodError:
            return None
        F = self._chol_factor
        ZLty = np.asarray(ZL.T @ y).ravel()
        M_inv_ZLty = F.solve(ZLty)
        cu_sq = float(np.einsum("i,i->", ZLty, M_inv_ZLty))
        log_det_Lz = F.half_log_det()
        if X.shape[1] > 0:
            ZLtX = np.asarray(ZL.T @ X)
            M_inv_ZLtX = F.solve(ZLtX)
            XtX_eff = XtX - np.einsum("ij,ik->jk", ZLtX, M_inv_ZLtX)
            try:
                Rx = np.linalg.cholesky(XtX_eff)
            except np.linalg.LinAlgError:
                return None
            rhs = Xty - np.einsum("ij,i->j", ZLtX, M_inv_ZLty)
            cb = solve_triangular(Rx, rhs, lower=True)
            rss = yty - cu_sq - float(np.einsum("i,i->", cb, cb))
            log_det_Rx = float(np.log(np.diag(Rx)).sum())
        else:
            rss = yty - cu_sq
            log_det_Rx = 0.0
        if rss <= 0:
            return None
        return rss, log_det_Lz, log_det_Rx

    def _ml_deviance(
        self,
        theta: np.ndarray,
        *,
        sigma_fix: float | None = None,
        y: np.ndarray | None = None,
        X: np.ndarray | None = None,
        XtX: np.ndarray | None = None,
        Xty: np.ndarray | None = None,
        yty: float | None = None,
    ) -> float:
        """ML deviance at this θ. Defaults to σ profiled out (σ̂² = rss/n);
        pass ``sigma_fix`` to hold σ at a specific value instead."""
        if self._lmer is not None and y is None and X is None:
            return self._lmer_deviance(theta, 0, sigma_fix)
        n = len(self.y) if y is None else len(y)
        r = self._chol_block(
            theta,
            y=y,
            X=X,
            XtX=XtX,
            Xty=Xty,
            yty=yty,
        )
        if r is None:
            return 1e15
        rss, log_det_Lz, _ = r
        # lmerResp::Laplace (respModule.cpp): the prior weights' Jacobian
        # enters as -log|W| after ldL2; with sigma held fixed, devfun2's form.
        ldw = self._log_det_weights
        if sigma_fix is None:
            return 2.0 * log_det_Lz - ldw + n * (1.0 + self._log2pi + np.log(rss / n))
        s2 = sigma_fix * sigma_fix
        return 2.0 * log_det_Lz - ldw + rss / s2 + n * math.log(2.0 * math.pi * s2)

    def _lmer_deviance(
        self, theta: np.ndarray, reml: int, sigma_fix: float | None = None
    ) -> float:
        """lme4's ``lmer_dev(theta)`` under ``reml`` (``p`` or 0). With
        ``sigma_fix`` the scale is held there as ``devfun2`` (profile.R) does
        for an LMM: ``lmer_Deviance`` updates the state, then
        ``ldL2 - ldW + (wrss + sqrL) / sigsq + n * log(2 * pi * sigsq)``
        with ``sigsq = sig^2``."""
        K = self._lmer
        th = np.ascontiguousarray(theta, dtype=float)
        saved = K.reml
        K.reml = reml
        try:
            dev = K.dev(th)
            if sigma_fix is None:
                return dev
            sig = float(sigma_fix)
            sigsq = sig * sig
            return (K.ldl2 - K.ldw + (K.wrss + K.sqrl) / sigsq) + self.n * math.log(
                2.0 * math.pi * sigsq
            )
        finally:
            K.reml = saved

    def _reml_deviance(self, theta: np.ndarray) -> float:
        """REML ``-2 log L_REML`` at this θ. β profiles out, then σ."""
        if self._lmer is not None:
            return self._lmer_deviance(theta, self.p)
        n, p = self.n, self.p
        r = self._chol_block(theta)
        if r is None:
            return 1e15
        rss, log_det_Lz, log_det_Rx = r
        df = n - p
        return (
            2.0 * log_det_Lz
            - self._log_det_weights
            + 2.0 * log_det_Rx
            + df * (1.0 + self._log2pi + np.log(rss / df))
        )

    def _post_refit_state(
        self,
        theta: np.ndarray,
        *,
        sigma_fix: float | None = None,
        y: np.ndarray | None = None,
        X: np.ndarray | None = None,
        XtX: np.ndarray | None = None,
        Xty: np.ndarray | None = None,
        yty: float | None = None,
    ) -> tuple[float, np.ndarray]:
        """At a fixed θ, recover (σ̂, β̂) at the just-found optimum."""
        y_ = self._y_solve if y is None else y
        X_ = self._X_solve if X is None else X
        XtX_ = self._XtX if XtX is None else XtX
        Xty_ = self._Xty if Xty is None else Xty
        yty_ = self._yty if yty is None else yty
        n = len(y_)
        Lt = self._build_Lt_sparse(theta)
        ZL = self._Z_sp_solve @ Lt.T
        M = (ZL.T @ ZL + self._eye_q_sp).tocsc()
        self._chol_factor.factorize(M)
        F = self._chol_factor
        ZLty = np.asarray(ZL.T @ y_).ravel()
        M_inv_ZLty = F.solve(ZLty)
        cu_sq = float(np.einsum("i,i->", ZLty, M_inv_ZLty))
        if X_.shape[1] == 0:
            rss = yty_ - cu_sq
            beta = np.zeros(0)
        else:
            ZLtX = np.asarray(ZL.T @ X_)
            M_inv_ZLtX = F.solve(ZLtX)
            XtX_eff = XtX_ - np.einsum("ij,ik->jk", ZLtX, M_inv_ZLtX)
            Rx = np.linalg.cholesky(XtX_eff)
            rhs = Xty_ - np.einsum("ij,i->j", ZLtX, M_inv_ZLty)
            cb = solve_triangular(Rx, rhs, lower=True)
            beta = solve_triangular(Rx.T, cb, lower=False)
            rss = yty_ - cu_sq - float(np.einsum("i,i->", cb, cb))
        sigma = (
            sigma_fix if sigma_fix is not None else float(np.sqrt(max(rss, 0.0) / n))
        )
        return sigma, beta

    def _theta_bar_block(self, theta, bar_idx: int) -> np.ndarray:
        """The ``c×c`` lower-triangular relative-Cholesky block Λ_g of bar
        ``bar_idx``, read column-major out of a θ vector."""
        theta = np.asarray(theta, dtype=float)
        off = 0
        for bi, (_k, _s, c, _n) in enumerate(self._bar_layout()):
            npar = c * (c + 1) // 2
            if bi == bar_idx:
                blk = np.zeros((c, c))
                t = off
                for j in range(c):
                    for i in range(j, c):
                        blk[i, j] = theta[t]
                        t += 1
                return blk
            off += npar
        raise IndexError(f"bar_idx {bar_idx} out of range")

    def _prof_names(
        self,
        signames: bool = True,
        prof_scale: str = "sdcor",
        use_sc: bool | None = None,
    ) -> list:
        """lme4's ``profnames(fm, signames, useSc, prefix)``: ``.sig01``,
        ``.sig02``, ... per profile parameter of the covariance bars, or per
        bar ``getVCNames``' standard deviation names (``sd_<col>|<group>``,
        ``var_`` on the varcov scale) then its correlation names
        (``cor_<col i>.<col j>|<group>``, ``cov_``), and ``.sigma``
        (``sigma`` without ``signames``) when ``use_sc``. ``use_sc=None``
        is the model's ``useSc``: an LMM, or a GLMM whose family has a
        scale."""
        varcov = prof_scale == "varcov"
        names: list[str] = []
        k = 0
        for key, _start, c, _n in self._bar_layout():
            gname = key
            if gname not in self.n_groups:
                base, _, tail = key.rpartition(".")
                if tail.isdigit() and base in self.n_groups:
                    gname = base
            cnames = self._re.cnms[key]
            cnames = list(cnames) if isinstance(cnames, list) else [cnames]
            pre_v, pre_c = ("var", "cov") if varcov else ("sd", "cor")
            bar = [f"{pre_v}_{cnames[i]}|{gname}" for i in range(c)]
            bar += [
                f"{pre_c}_{cnames[i]}.{cnames[j]}|{gname}"
                for i, j in zip(*_lower_pairs(c))
            ]
            for nm in bar:
                k += 1
                names.append(f".sig{k:02d}" if signames else nm)
        if use_sc is None:
            use_sc = not (self._is_glmm() and _has_no_scale(self.family))
        if use_sc:
            names.append(".sigma" if signames else "sigma")
        return names

    def _prof_par(self, theta, bar_idx: int, sc, varcov: bool) -> np.ndarray:
        """lme4's ``getProfPar`` for bar ``bar_idx`` (``Covariance.us``):
        ``getVC``'s standard deviations — the θ entry itself for one column,
        else ``sqrt(diag(S))`` with ``S = tcrossprod(L)`` — times the scale
        ``sc`` when given, then the correlations ``(S / v / rep(v, each =
        nc))`` of the lower triangle, column by column. On the varcov scale
        the correlations become ``cor * v[i] * v[j]`` and the standard
        deviations ``v * v``."""
        L = self._theta_bar_block(theta, bar_idx)
        nc = L.shape[0]
        ii, jj = _lower_pairs(nc)
        if nc <= 1:
            vcomp = np.array([L[0, 0]], dtype=float)
            ccomp = np.empty(0)
        else:
            S = r_tcrossprod(L)
            with np.errstate(invalid="ignore", divide="ignore"):
                vcomp = np.sqrt(np.diag(S).copy())
                ccomp = (S / vcomp[:, None] / vcomp[None, :])[ii, jj]
        if sc is not None:
            vcomp = vcomp * sc
        if varcov:
            if nc > 1:
                ccomp = ccomp * vcomp[ii] * vcomp[jj]
            vcomp = vcomp * vcomp
        return np.concatenate([vcomp, ccomp])

    def _par_to_prof_par(self, par, varcov: bool, sc) -> np.ndarray:
        """lme4's ``convParToProfPar``: :meth:`_prof_par` of every bar at
        ``par`` (the θ of ``Covariance.us`` bars), then the scale ``sc`` (its
        square on the varcov scale) when given."""
        out = [
            self._prof_par(par, bi, sc, varcov) for bi in range(len(self._bar_layout()))
        ]
        if sc is not None:
            out.append(np.array([sc * sc if varcov else sc], dtype=float))
        return np.concatenate(out) if out else np.empty(0)

    def _prof_par_to_par(self, value, varcov: bool, sc) -> np.ndarray:
        """lme4's ``convProfParToPar``: per bar, ``setProfPar`` reads the
        bar's standard deviations (variances) and correlations (covariances)
        from ``value`` at the bar's offset — on the varcov scale it takes
        their square roots and divides each covariance by its two standard
        deviations — divides the standard deviations by the scale (its square
        root on the varcov scale) when given, and ``setVC`` makes the bar's
        par, which is its θ. Raises ``ValueError`` where ``semichol`` finds
        the correlation matrix not positive semidefinite."""
        value = np.asarray(value, dtype=float)
        out = []
        pos = 0
        for _key, _start, nc, _n in self._bar_layout():
            npar = nc * (nc + 1) // 2
            vcomp = value[pos : pos + nc].copy()
            ccomp = value[pos + nc : pos + npar].copy()
            with np.errstate(invalid="ignore", divide="ignore"):
                if varcov:
                    vcomp = np.sqrt(vcomp)
                    if nc > 1:
                        ii, jj = _lower_pairs(nc)
                        ccomp = ccomp / vcomp[ii] / vcomp[jj]
                if sc is not None:
                    vcomp = vcomp / (c_sqrt(sc) if varcov else sc)
            out.append(_set_vc_us(vcomp, ccomp, nc))
            pos += npar
        return np.concatenate(out) if out else np.empty(0)

    def _devfun2_lmm(self, varcov: bool):
        """lme4's ``devfun2`` for an LMM fitted by ML: the deviance at the
        profile parameters ``pars`` (the bars' standard deviations and
        correlations, or variances and covariances, then σ, or σ² on the
        varcov scale), profiled over β only. ``convProfParToPar`` gives θ
        (NaN when it fails, as ``try`` does), ``lmer_Deviance`` updates the
        state there, and the value is ``ldL2 - ldW + (wrss + sqrL) / sigsq +
        n * log(2 * pi * sigsq)``. Without the lmer kernel (zero prior
        weights) the Schur-form pieces stand in for the state's."""
        n = self.n
        K = self._lmer

        def dd(pars):
            pars = np.asarray(pars, dtype=float)
            sig = float(pars[-1])
            try:
                theta = self._prof_par_to_par(pars, varcov, sig)
            except (ValueError, np.linalg.LinAlgError):
                return math.nan
            sigsq = sig if varcov else sig * sig
            if K is not None:
                K.dev(np.ascontiguousarray(theta, dtype=float))
                return (K.ldl2 - K.ldw + c_div(K.wrss + K.sqrl, sigsq)) + n * c_log(
                    2.0 * math.pi * sigsq
                )
            r = self._chol_block(theta)
            if r is None:
                return math.nan
            rss, log_det_lz, _ = r
            return (
                2.0 * log_det_lz - self._log_det_weights + c_div(rss, sigsq)
            ) + n * c_log(2.0 * math.pi * sigsq)

        return dd

    def _getme_devfun_glmm(self):
        """lme4's ``getME(fm, "devfun")`` for a GLMM: ``mkGlmerDevfun`` on
        the fit's response, model matrix and random-effects terms at θ̂, with
        the fit's ``nAGQ`` and ``verbose`` and ``glmerControl()``'s
        defaults. A fresh ``merPredD`` at θ̂ and response module,
        ``checkResponse`` with ``"stop"``, the PIRLS from the response's
        start (over u alone, β zero, when ``nAGQ > 0``; over u and β
        otherwise) that fixes ``lp0``, and for ``nAGQ > 0``
        ``updateGlmerDevfun``. The result is a deviance function of θ for
        ``nAGQ`` 0 and of ``c(θ, β)`` otherwise, warm-started from its last
        evaluation."""
        inputs = self._fit_inputs
        re = inputs.re_terms
        X = self.X.to_numpy().astype(float)
        if X.shape == (0, 0):
            X = np.zeros((len(inputs.y), 0), dtype=float)
        lind, lt_i, lt_p = _sparse_Lt_spec(re.Lambdat)
        pred = make_glmer_pred(
            X,
            csc_array(re.Z).T,
            lt_p,
            lt_i,
            lind,
            np.asarray(self.theta, dtype=float),
        )
        resp = _GlmResponse(
            inputs.family,
            inputs.y,
            weights=inputs.weights,
            offset=inputs.offset,
            mustart=inputs.mustart,
            etastart=inputs.etastart,
        )
        n_agq = int(inputs.nAGQ)
        verbose = int(inputs.verbose)
        tol, maxit = 1e-7, 100
        if len(resp.y) > 0:
            _check_response(resp.y, "stop")
            _pwrss_update(
                pred, resp, u_only=n_agq > 0, tol=tol, maxit=maxit, verbose=verbose
            )
        agq = _agq_args(re, n_agq) if n_agq > 1 else {}
        return _glmm_devfun_factory(
            pred,
            resp,
            nagq=n_agq,
            tol_pwrss=tol,
            maxit_pwrss=maxit,
            verbose=verbose,
            **agq,
        )

    def _devfun2_glmm(self, varcov: bool):
        """lme4's ``devfun2`` for a GLMM: the deviance at the profile
        parameters ``pars`` (the bars' standard deviations and correlations,
        or variances and covariances, then β) through ``getME(fm,
        "devfun")``. ``convProfParToPar`` without a scale gives θ (NaN when
        it fails, as ``try`` does); the deviance function takes ``c(θ,
        β)``. The family's scale, when it has one, adds a parameter
        ``pars`` must hold, as ``np`` does in lme4."""
        d0 = self._getme_devfun_glmm()
        np_ = len(self.theta) + (0 if _has_no_scale(self.family) else 1)
        nf = self.p

        def dd(pars):
            pars = np.asarray(pars, dtype=float)
            if pars.size != np_ + nf:
                raise ValueError("length(pars) == np + nf is not TRUE")
            try:
                thpars = self._prof_par_to_par(pars, varcov, None)
            except (ValueError, np.linalg.LinAlgError):
                return math.nan
            return d0(np.concatenate([thpars, pars[np_:]]))

        return dd

    def _fe_devfun(self, j: int):
        """``profile.merMod``'s fixed-effect deviance for β_j: the ML
        deviance function of the model with column ``j`` of X dropped and
        ``X[:, j] * fw`` added to the offset (``rr$setOffset``). Returns
        ``(set_fw, devfun, state)`` where ``state()`` is ``(wrss + sqrL,
        beta(1))`` after the last evaluation."""
        X = self.X.to_numpy().astype(float)
        xw = X[:, j].copy()
        xdrop = np.delete(X, j, axis=1)
        off = np.zeros(self.n) + self._offset
        weights = self._fit_inputs.weights
        if self._lmer is not None:
            K1, _ = make_lmer_dev(
                xdrop,
                self.y,
                off,
                weights,
                self._Z_sp.T,
                self._lt_indptr,
                self._lt_indices,
                self._lt_theta_pos,
                0,
            )

            def set_fw(fw):
                K1.offset = xw * fw + off

            def devfun(par):
                return K1.dev(np.ascontiguousarray(par, dtype=float))

            def state():
                return K1.wrss + K1.sqrl, np.asarray(K1.delb, dtype=float)

            return set_fw, devfun, state
        sqrt_w = self._sqrt_w
        xd = xdrop if sqrt_w is None else xdrop * sqrt_w[:, None]
        cur: dict = {}

        def set_fw(fw):
            yw = self.y - (xw * fw + off)
            if sqrt_w is not None:
                yw = yw * sqrt_w
            cur.update(y=yw, X=xd, XtX=xd.T @ xd, Xty=xd.T @ yw, yty=float(yw @ yw))

        def devfun(par):
            cur["theta"] = np.asarray(par, dtype=float).copy()
            v = self._ml_deviance(
                cur["theta"],
                y=cur["y"],
                X=cur["X"],
                XtX=cur["XtX"],
                Xty=cur["Xty"],
                yty=cur["yty"],
            )
            return math.nan if v >= 1e15 else v

        def state():
            sig, beta = self._post_refit_state(
                cur["theta"],
                y=cur["y"],
                X=cur["X"],
                XtX=cur["XtX"],
                Xty=cur["Xty"],
                yty=cur["yty"],
            )
            return sig * sig * self.n, beta

        return set_fw, devfun, state

    def profile(
        self,
        n_grid: int = 100,
        alphamax: float = 0.01,
        *,
        maxpts: int | None = None,
        which=None,
        delta: float | None = None,
        delta_cutoff: float = 1 / 8,
        verbose: int = 0,
        devtol: float = 1e-9,
        devmatchtol: float = 1e-5,
        maxmult: float = 10,
        startmethod: str = "prev",
        optimizer: str | None = None,
        control: dict | None = None,
        signames: bool = True,
        prof_scale: str = "sdcor",
    ) -> Profile:
        """lme4's ``profile.merMod``: the profile ζ of each parameter in
        ``which`` (all by default), for an LMM on the ML refit.

        The profiled parameters are each bar's standard deviations and
        correlations (``prof_scale="varcov"``: variances and covariances),
        then for an LMM σ (σ²), and for a GLMM the fixed effects too. Each
        is profiled through ``devfun2``: each point fixes it and
        re-optimizes the deviance over the others with the fit's optimizer
        and control (``xst``/``xt`` dropped; ``optimizer`` and ``control``
        override), from the previous point's values (``startmethod``
        ``"global"``: from the optimum). An LMM's deviance is profiled over
        β; a GLMM's is the Laplace or quadrature deviance of ``getME(fm,
        "devfun")``, a deviance function built afresh at θ̂ that each
        evaluation, ``deriv12``'s included, leaves warm-started for the
        next. An LMM's fixed effect β_j is profiled by moving ``X[:, j] *
        β_j`` into the offset and refitting θ from the fit's optimum. ζ is
        ``sign(v - v̂) * sqrt(deviance - deviancê)``; a deviance more than
        ``devtol`` below the optimum's is an error. Each direction starts
        from a small shift (``1.01 v̂``, ``1e-3`` at zero; an LMM's
        ``β̂_j + delta * se_j``) and steps by ``nextpar``: the last two
        points' slope aiming at a ζ step of ``delta`` (``cutoff *
        delta_cutoff``, ``cutoff = sqrt(qchisq(1 - alphamax, nptot))``),
        capped at ``maxmult`` times the last step, until |ζ| passes the
        cutoff, a bound is reached or ``maxpts`` rows are filled. Each
        parameter's rows are de-duplicated and sorted, and
        ``interpSpline``/``backSpline`` give its forward and backward splines
        (an error, and a warning, for a non-monotonic profile). ``verbose``
        prints lme4's trace.

        As in lme4, the fixed-effect columns of an LMM's variance-parameter
        rows hold β̂: ``devfun2`` evaluates on a fresh copy of the predictor
        module, and the rows read the unchanged one. A GLMM whose family has
        a scale raises after ``devfun2`` is built, and one fitted with
        ``nAGQ=0`` fails in ``setTheta``, as in lme4: its deviance function
        takes θ alone.

        ``n_grid`` is hea's name for ``maxpts``. ``which`` takes parameter
        names, 0-based indices, ``"theta_"`` (the variance parameters) or
        ``"beta_"`` (the fixed effects). ``signames`` selects the ``.sigNN``
        names over ``sd_…``/``cor_…``.
        """
        from ..R import distributions as _dist
        from ..R.model_generics import refitML

        if maxpts is not None:
            n_grid = int(maxpts)
        maxpts = int(n_grid)
        if prof_scale not in ("sdcor", "varcov"):
            raise ValueError("profile: prof_scale must be 'sdcor' or 'varcov'")
        varcov = prof_scale == "varcov"
        if optimizer is None:
            optimizer = self.optinfo["optimizer"]
        ctrl = {
            k: v
            for k, v in (self.optinfo["control"] or {}).items()
            if k not in ("xst", "xt")
        }
        if control:
            ctrl.update(control)

        lmm = not self._is_glmm()
        if lmm:
            fm = refitML(self)
            dd = fm._devfun2_lmm(varcov)
        else:
            fm = self
            dd = fm._devfun2_glmm(varcov)
            if not _has_no_scale(self.family):
                raise NotImplementedError(
                    "can't (yet) profile GLMMs with non-fixed scale parameters"
                )
        if not devtol >= 0:
            raise ValueError("devtol >= 0 is not TRUE")
        base = -2.0 * float(fm.loglike)
        n, p = fm.n, fm.p
        sig_hat = float(fm.sigma) if lmm else None
        if lmm:
            paropt = np.array(fm.optinfo["val"], dtype=float)
            stderr = np.asarray(fm._se_beta, dtype=float)
            pp_beta = fm._beta_fitted().copy()
        vnames = fm._prof_names(signames, prof_scale, use_sc=lmm)
        fnames = list(fm.column_names)
        opt = np.concatenate(
            [
                fm._par_to_prof_par(fm.theta, varcov, sig_hat),
                np.asarray(fm._beta, dtype=float),
            ]
        )
        names = vnames + fnames
        nptot = opt.size
        nvp = nptot - p
        wanted = _get_which(which, nvp, nptot, names, verbose)

        res0 = np.concatenate([[0.0], opt])
        cutoff = math.sqrt(_dist.qchisq(1.0 - alphamax, nptot))
        if delta is None:
            delta = cutoff * delta_cutoff

        lower, upper = [], []
        for _key, _start, c, _n in fm._bar_layout():
            ncor = c * (c - 1) // 2
            lower += [0.0] * c + [-math.inf if varcov else -1.0] * ncor
            upper += [math.inf] * c + [math.inf if varcov else 1.0] * ncor
        if lmm:
            lower.append(0.0)
            upper.append(math.inf)
        lower += [-math.inf] * p
        upper += [math.inf] * p
        lower = np.array(lower)
        upper = np.array(upper)
        npar1 = nvp if lmm else nptot

        def _say(text):
            if verbose:
                sys.stdout.write(text)

        d0 = dd(opt[:npar1])
        if not _all_equal_scalar(d0, base, devmatchtol):
            basediff = abs(dd(opt[:npar1]) / base - 1)
            raise ValueError(
                "Profiling over both the residual variance and\n"
                "fixed effects is not numerically consistent with\n"
                "profiling over the fixed effects only (relative difference: "
                f"{basediff:1.4g});\nconsider adjusting devmatchtol"
            )

        seqnvp = [w for w in range(npar1) if w in wanted]
        lowvp, upvp = lower[:npar1], upper[:npar1]

        def nextpar(mat, cc, r, absstep, lo, hi, minstep=1e-6):
            pvals = (mat[r - 1][cc], mat[r][cc])
            zprev, zcur = mat[r - 1][0], mat[r][0]
            num = pvals[1] - pvals[0]
            denom = zcur - zprev
            if math.isnan(denom) or denom == 0:
                warnings.warn(
                    "Last two rows have identical or NA .zeta values: using minstep",
                    stacklevel=3,
                )
                step = minstep
            else:
                step = absstep * num / denom
                if step < 0:
                    warnings.warn(
                        "unexpected decrease in profile: using minstep", stacklevel=3
                    )
                    step = minstep
                else:
                    maxstep = abs(maxmult * num)
                    if abs(step) > maxstep:
                        maxstep = _r_sign(step) * maxstep
                        _say(
                            f"capped step at {maxstep:1.2f} (multiplier="
                            f"{abs(step / num):1.2f} > {maxmult:1.2f})\n"
                        )
                        step = maxstep
            nxt = pvals[1] + _r_sign(num) * step
            return nxt if math.isnan(nxt) else min(hi, max(lo, nxt))

        def nextstart(mat, pind, r):
            if startmethod == "global":
                src = opt[:npar1]
            elif startmethod == "prev":
                src = np.asarray(mat[r][1 : 1 + npar1])
            elif startmethod == "extrap":
                raise NotImplementedError("not yet implemented")
            else:
                raise ValueError("invalid nextstart method")
            return np.delete(src, pind) if pind < src.size else src

        def fillmat(mat, lowcut, upcut, zetafun, cc):
            nr = len(mat)
            i = 1
            while i < nr - 1:
                v = mat[i][cc]
                if not (v > lowcut and v < upcut):
                    break
                curzeta = abs(mat[i][0])
                if math.isnan(curzeta) or not curzeta <= cutoff:
                    break
                np_ = nextpar(mat, cc, i, delta, lowcut, upcut)
                ns = nextstart(mat, cc - 1, i)
                mat[i + 1] = zetafun(np_, ns)
                if verbose > 0:
                    sys.stdout.write(r_cat(i + 1, cc + 1, list(mat[i + 1]), "\n"))
                i += 1
            return [row for row in mat if not math.isnan(row[0])]

        def mkpar(npar, w, pw, pmw):
            par = np.empty(npar)
            par[w] = pw
            par[np.arange(npar) != w] = pmw
            return par

        def splines_for(bres, cc, na_omit):
            x = np.array([row[cc] for row in bres])
            z = np.array([row[0] for row in bres])
            fwd = None
            try:
                fwd = interp_spline(x, z, na_omit=na_omit)
                return fwd, back_spline(fwd)
            except Exception as e:  # noqa: BLE001 - tryCatch(error = function(e) e)
                return fwd, e

        rows_by: dict[str, list] = {}
        forward: dict = {}
        backward: dict = {}
        for w in seqnvp:
            wp1 = w + 1
            pw = float(opt[w])
            lowcut, upcut = float(lower[w]), float(upper[w])
            _say(("var-cov " if lmm else "") + f"parameter {w + 1}:\n")

            def zeta(xx, start, _w=w, _pw=pw):
                try:
                    ores = _optwrap(
                        optimizer,
                        lambda x: dd(mkpar(npar1, _w, xx, x)),
                        start,
                        np.delete(lowvp, _w),
                        np.delete(upvp, _w),
                        ctrl,
                        calc_derivs=not lmm,
                    )
                except Exception:  # noqa: BLE001 - tryCatch(error = function(e) NULL)
                    ores = None
                if ores is None:
                    devdiff = math.nan
                    pars = math.nan
                else:
                    devdiff = float(ores["fval"]) - base
                    pars = ores["par"]
                if math.isnan(devdiff):
                    warnings.warn("NAs detected in profiling", stacklevel=2)
                else:
                    if verbose and devdiff < 0:
                        newp = r_as_character(mkpar(npar1, _w, xx, ores["par"]))
                        sys.stdout.write(
                            r_cat(
                                "old deviance ",
                                base,
                                ",\n",
                                "new deviance ",
                                float(ores["fval"]),
                                ",\n",
                                "new params ",
                                ",".join(newp),
                                "\n",
                            )
                        )
                    if devdiff < -devtol:
                        raise ValueError(
                            "profiling detected new, lower deviance "
                            f"(deviance diff = {abs(devdiff):1.3g}, "
                            f"tolerance = {devtol:1.3g})"
                        )
                    if devdiff < 0:
                        warnings.warn(
                            f"slightly lower deviances (diff={devdiff:g}) detected",
                            stacklevel=2,
                        )
                devdiff = devdiff if math.isnan(devdiff) else max(0.0, devdiff)
                zz = _r_sign(xx - _pw) * c_sqrt(devdiff)
                row = np.concatenate([[zz], mkpar(npar1, _w, xx, pars)])
                return np.concatenate([row, pp_beta]) if lmm else row

            pres = [res0.copy() for _ in range(maxpts)]
            nres = [res0.copy() for _ in range(maxpts)]
            shiftpar = 1e-3 if pw == 0 else pw * 1.01
            row = zeta(shiftpar, np.delete(opt[:npar1], w))
            nres[0] = row.copy()
            pres[1] = row.copy()
            upperf = fillmat(pres, lowcut, upcut, zeta, wp1)
            lowerf = fillmat(nres, lowcut, upcut, zeta, wp1) if pw > lowcut else nres
            bres = _r_unique_rows(upperf + lowerf)
            bres = [bres[k] for k in _r_order([r[wp1] for r in bres])]
            pname = names[w]
            rows_by[pname] = bres
            fwd, bak = splines_for(bres, wp1, True)
            if isinstance(bak, Exception):
                warnings.warn(f"non-monotonic profile for {pname}", stacklevel=2)
            forward[pname], backward[pname] = fwd, bak

        fp = [j for j in range(p) if j + nvp in wanted] if lmm else []
        if fp:
            lower_theta = np.array(
                [b[0] if b[0] is not None else -np.inf for b in fm._theta_bounds]
            )
        for j in fp:
            _say(f"fixed-effect parameter {j + 1}:\n")
            est = float(opt[nvp + j])
            std = float(stderr[j])
            set_fw, devfun, state = fm._fe_devfun(j)

            def fe_zeta(
                fw, start=None, _j=j, _est=est, _set=set_fw, _f=devfun, _s=state
            ):
                _set(fw)
                ores = _optwrap(
                    optimizer,
                    _f,
                    paropt,
                    lower_theta,
                    math.inf,
                    None,
                    calc_derivs=False,
                )
                fv = float(ores["fval"])
                if fv - base < 0:
                    warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
                pwrss, beta1 = _s()
                sig = c_sqrt(pwrss / n)
                ppars = fm._par_to_prof_par(ores["par"], varcov, sig)
                return np.concatenate(
                    [
                        [_r_sign(fw - _est) * c_sqrt(fv - base)],
                        ppars,
                        mkpar(p, _j, fw, beta1),
                    ]
                )

            pres = [res0.copy() for _ in range(maxpts)]
            nres = [res0.copy() for _ in range(maxpts)]
            row = fe_zeta(est + delta * std)
            nres[0] = row.copy()
            pres[1] = row.copy()
            poff = nvp + 1 + j
            upperf = fillmat(pres, -math.inf, math.inf, fe_zeta, poff)
            lowerf = fillmat(nres, -math.inf, math.inf, fe_zeta, poff)
            bres = _r_unique_rows(upperf + lowerf)
            pname = fnames[j]
            rows_by[pname] = [bres[k] for k in _r_order([r[poff] for r in bres])]
            fwd, bak = splines_for(bres, poff, False)
            if fwd is not None:
                forward[pname] = fwd
            backward[pname] = bak
            if isinstance(bak, Exception):
                warnings.warn(f"non-monotonic profile for {pname}", stacklevel=2)

        data: dict[str, pl.DataFrame] = {}
        for pname, rows in rows_by.items():
            arr = np.array(rows, dtype=float).reshape(len(rows), nptot + 1)
            cols = {q: arr[:, k + 1] for k, q in enumerate(names)}
            cols["zeta"] = arr[:, 0]
            data[pname] = pl.DataFrame(cols)
        estimate = {q: float(opt[k]) for k, q in enumerate(names)}
        return Profile(
            data,
            estimate,
            forward=forward,
            backward=backward,
            lower=[float(lower[w]) for w in seqnvp],
            upper=[float(upper[w]) for w in seqnvp],
        )

    def confint(
        self,
        parm=None,
        level: float = 0.95,
        method: str = "profile",
        *,
        nsim: int = 500,
        boot_type: str = "perc",
        FUN=None,
        seed=None,
        boot_scale: str = "sdcor",
        use_u: bool = False,
        zeta=None,
        quiet: bool = False,
        oldNames: bool | None = None,
        signames: bool = True,
    ) -> pl.DataFrame:
        """R: ``confint.merMod`` — fixed-effect & variance-component CIs.

        ``method`` (lme4's three, profile.R:807):

        * ``"profile"`` (default) — invert the profile-ζ curve at
          ``±Φ⁻¹((1+level)/2)`` (:meth:`profile` → :meth:`Profile.confint`).
          Raises lme4's exact message for unknown-scale GLMMs (Gamma/IG).
        * ``"Wald"`` — ``β̂ ± z·SE(β̂)`` from ``vcov``; variance components
          are ``NaN`` (lme4 doesn't Wald-CI those).
        * ``"boot"`` — parametric bootstrap (:meth:`bootMer`) summarised by
          ``boot_type`` ∈ ``{"perc","basic","norm"}`` (``nsim`` reps, ``seed``).
          The default statistic is the variance-component SDs + fixed effects
          on the ``sdcor`` scale (lme4's ``confint`` bootFun); pass ``FUN`` to
          override.

        ``parm`` restricts to a subset (names, 0-based indices, ``"theta_"`` or
        ``"beta_"``); the profile method profiles only those and lists them in
        profile order. Returns a polars frame: a ``parameter`` column + two
        ``%``-labelled bound columns.

        ``signames=True`` (the default) gives lme4's ``.sig0i`` / ``.sigma``
        names; ``False`` the descriptive ``sd_<comp>|<grp>`` /
        ``cor_<c2>.<c1>|<grp>`` / ``sigma``. ``oldNames``, when given, warns
        that it is deprecated and stands for ``signames``. ``zeta`` evaluates
        the profile at the supplied ζ value(s) instead of
        ``qnorm((1 ± level) / 2)`` (:meth:`Profile.confint`). Unless
        ``quiet``, the profile and bootstrap methods first say "Computing
        profile (bootstrap) confidence intervals ..." as a message.
        """
        method = str(method).lower()
        if method not in ("profile", "wald", "boot"):
            raise ValueError(
                f"confint: method must be 'profile'/'Wald'/'boot'; got {method!r}"
            )
        if boot_scale not in ("sdcor", "vcov"):
            raise ValueError("confint: boot_scale must be 'sdcor' or 'vcov'")
        if oldNames is not None:
            warnings.warn(
                "'oldNames' is deprecated. Please use 'signames' instead.",
                stacklevel=2,
            )
            signames = oldNames
        signames = bool(signames)
        vn: list = []
        wh = parm
        if not (method == "boot" and FUN is not None):
            vn = self._prof_names(signames)
            an = vn + list(self.column_names)
            wh = (
                list(range(len(an)))
                if parm is None
                else _get_which(parm, len(vn), len(an), an)
            )
            if not quiet and method in ("profile", "boot"):
                mtype = "profile" if method == "profile" else "bootstrap"
                message(f"Computing {mtype} confidence intervals ...")
        if method == "profile":
            pp = self.profile(which=wh, signames=signames)
            return pp.confint(level=level, zeta=zeta)
        if method == "wald":
            a = (1 - level) / 2
            q = (_nmath.qnorm5(a), _nmath.qnorm5(1 - a))
            cf = np.asarray(self._beta, dtype=float)
            ses = np.sqrt(np.diag(self._vcov_beta_arr))
            rows = [(nm, math.nan, math.nan) for nm in vn]
            rows += [
                (nm, float(cf[k] + ses[k] * q[0]), float(cf[k] + ses[k] * q[1]))
                for k, nm in enumerate(self.column_names)
            ]
            return _ci_frame([rows[k] for k in wh], _format_perc([a, 1 - a]))
        if FUN is None:

            def FUN(x):
                use_sc = not (x._is_glmm() and _has_no_scale(x.family))
                sc = float(x.sigma) if use_sc else None
                ss = x._par_to_prof_par(x.optinfo["val"], boot_scale == "vcov", sc)
                vals = np.concatenate([ss, np.asarray(x._beta, dtype=float)])
                return dict(zip(vn + list(x.column_names), vals.tolist()))

        bb = self.bootMer(FUN, nsim=nsim, seed=seed, use_u=use_u)
        if np.all(np.isnan(bb.t)):
            raise RuntimeError("*all* bootstrap runs failed!")
        msg = bb._boot_warnings_text()
        if msg:
            message(msg)
        citab = bb.confint(level=level, type=boot_type)
        if wh is None:
            return citab
        return _ci_rows(citab, wh)

    def _build_X_for_newdata(self, newdata: pl.DataFrame) -> np.ndarray:
        """predict.merMod's fixed-effect design on ``newdata``:
        ``model.matrix(RHS, model.frame(..., xlev = orig.fixed.levs),
        contrasts.arg = attr(X, "contrasts"))``, the fit's factor levels,
        contrasts and ``predvars`` (``poly``, ``ns`` bases) applied, less the
        columns the fit dropped as rank-deficient (``X.col.dropped``)."""
        with with_contrasts(self._contrasts_arg):
            X_new_df = materialize(
                self._expanded, newdata, basis_state=self._basis_state
            )
        missing = [c for c in self.column_names if c not in X_new_df.columns]
        if missing:
            raise ValueError(
                f"predict: newdata's design matrix has no column {missing!r} of "
                f"the fit's {self.column_names!r}"
            )
        return X_new_df.select(self.column_names).to_numpy().astype(float)

    def _build_offset_for_newdata(self, newdata: pl.DataFrame) -> np.ndarray:
        """Evaluate any ``offset(...)`` terms on newdata."""
        off = np.zeros(newdata.height)
        for off_node in self._expanded.offsets:
            off = off + _eval_atom(off_node, newdata).values.flatten().astype(float)
        return off

    def _build_Z_for_newdata(
        self,
        newdata: pl.DataFrame,
        *,
        allow_new_levels: bool = False,
    ) -> csc_array:
        """Build the sparse Z on ``newdata`` aligned to the fit's RE column
        layout — ``t(newRE$Zt)`` of lme4's ``mkNewReTrms``. Group values in
        newdata are mapped to the fit's level indices; unseen levels either
        zero that row's Z entries (``allow_new_levels=True``) or raise
        (``False``, default — matches ``lme4::predict.merMod``).
        """
        n = newdata.height
        q = self.q
        fit_levels_by_label: dict = self._re.flist_levels

        simple: list[tuple] = []
        for lef, _, g_node in _re_bar_terms(self._expanded):
            Z_lhs, cnames = _materialize_re_lhs(lef, newdata)
            if Z_lhs.shape[1] == 0:
                continue
            new_codes, new_levels, g_label = _eval_group(g_node, newdata)
            fit_levels = fit_levels_by_label.get(g_label)
            if fit_levels is None:
                raise ValueError(
                    f"predict: grouping factor {g_label!r} from newdata "
                    f"is not in the fit (fit groups: "
                    f"{list(fit_levels_by_label)!r})"
                )
            lvl_to_fit_idx = {lvl: i for i, lvl in enumerate(fit_levels)}
            level_map = np.array(
                [lvl_to_fit_idx.get(lvl, -1) for lvl in new_levels], dtype=int
            )
            coded = new_codes >= 0
            mapped = np.full(len(new_codes), -1, dtype=int)
            mapped[coded] = level_map[new_codes[coded]]
            unseen = np.flatnonzero(coded & (mapped < 0))
            if unseen.size and not allow_new_levels:
                bad = new_levels[int(new_codes[unseen[0]])]
                raise ValueError(
                    f"predict: new level {bad!r} in "
                    f"grouping factor {g_label!r}; pass "
                    f"allow_new_levels=True to treat as population mean."
                )
            simple.append((g_label, fit_levels, mapped, Z_lhs, cnames))
        # The fit's column layout: mkReTrms' order from the fit's level counts.
        simple = [simple[i] for i in _reorder_terms([len(b[1]) for b in simple])]

        col_offset = 0
        z_rows: list[np.ndarray] = []
        z_cols: list[np.ndarray] = []
        z_vals: list[np.ndarray] = []
        for g_label, fit_levels, mapped, Z_lhs, cnames in simple:
            k = len(fit_levels)
            c = Z_lhs.shape[1]
            valid = mapped >= 0
            z_rows.append(np.repeat(np.flatnonzero(valid), c))
            z_cols.append(
                (col_offset + mapped[valid][:, None] * c + np.arange(c)).ravel()
            )
            z_vals.append(np.asarray(Z_lhs, dtype=float)[valid].ravel())
            col_offset += k * c

        if col_offset != q:
            raise ValueError(
                f"predict: rebuilt Z has {col_offset} columns, expected "
                f"{q}. Bar structure on newdata doesn't match the fit."
            )
        if not z_vals:
            return csc_array((n, q), dtype=np.float64)
        zv = np.concatenate(z_vals)
        nz = zv != 0
        return csc_array(
            (zv[nz], (np.concatenate(z_rows)[nz], np.concatenate(z_cols)[nz])),
            shape=(n, q),
        )

    def _re_form_coord_mask(self, re_form) -> np.ndarray:
        """A ``q``-length 0/1 mask of the random-effect coordinates a partial
        ``re_form`` (e.g. ``"~(1|Subject)"``) keeps. The formula's bars are
        materialized and matched to the fit's bars by grouping factor +
        component names; matched bars' ``Gp`` blocks are kept, the rest zeroed."""
        from ..formula import materialize_bars, prepare_design

        rhs = str(re_form).split("~", 1)[1] if "~" in str(re_form) else str(re_form)
        lhs = self.formula.split("~", 1)[0].strip()
        d = prepare_design(f"{lhs} ~ {rhs}", self.data)
        rf = materialize_bars(d.expanded, d.data)

        def _sig(cnms, key, groups):
            comps = cnms[key]
            comps = tuple(comps) if isinstance(comps, list) else (comps,)
            gname = key
            if gname not in groups:
                base, _, tail = key.rpartition(".")
                if tail.isdigit() and base in groups:
                    gname = base
            return gname, comps

        wanted = {_sig(rf.cnms, k, rf.flist_levels) for k in rf.cnms}
        mask = np.zeros(self.q, dtype=float)
        Gp = self._re.Gp
        matched = False
        for k, key in enumerate(self._re.cnms):
            if _sig(self._re.cnms, key, self.n_groups) in wanted:
                mask[Gp[k] : Gp[k + 1]] = 1.0
                matched = True
        if not matched:
            raise ValueError(
                f"predict: re_form={re_form!r} matched none of the model's "
                f"random-effect terms {list(self._re.cnms)}"
            )
        return mask

    def predict(
        self,
        newdata: pl.DataFrame | None = None,
        *,
        re_form=None,
        random_only: bool = False,
        type: str = "link",
        allow_new_levels: bool = False,
        na_action: str | None = None,
        se_fit: bool = False,
        terms=None,
        newparams=None,
    ):
        """R: ``predict.merMod`` — predict at the original or new data.

        Parameters
        ----------
        newdata
            New data frame to predict at. If ``None``, returns predictions
            at the original fit data (i.e. fitted values).
        re_form
            ``None`` (default) — include all random effects (``Xβ + Zb``).
            Any of lme4's "no random effects" sentinels — ``False``, ``"NA"``,
            ``NaN``, or ``"~0"`` (R's ``re.form = NA`` / ``~0``) — gives the
            population-level prediction (``Xβ``). A partial-bars formula (e.g.
            ``"~(1|Subject)"``) keeps only the matching random-effect terms.
        newparams
            Optional dict overriding the fixed effects (``"beta"`` / ``"fixef"``)
            and/or the relative-covariance parameters (``"theta"``) — lme4's
            ``setParams`` → ``predict``: ``β`` (and ``Λ(θ)``) are substituted
            into the predictor while the fitted conditional modes ``û`` are kept.
            Not combinable with ``se_fit``.
        random_only
            If ``True``, return only the random-effect contribution (``Zb``).
        type
            ``"link"`` (lme4's default: the linear predictor and its
            standard errors) or ``"response"`` (the mean, its standard
            errors times ``|mu.eta(eta)|``). The same for an LMM.
        allow_new_levels
            If ``True``, group levels in ``newdata`` that weren't in the
            fit contribute 0 to ``Zb`` (population mean). If ``False``
            (R's default), unseen levels raise.
        na_action
            With ``newdata``: ``"na.pass"`` (the default, ``None``) keeps
            every row; ``"na.omit"`` drops rows with a missing model-frame
            value (output covers the kept rows); ``"na.exclude"`` drops them
            for computation then pads the output back to the full length
            with NA (R's ``napredict``). Without ``newdata``, the rows the fit
            dropped are padded back with NA when its ``na.action`` was
            ``na.exclude``, or when ``"na.exclude"`` is given here; any other
            value given here, or an ``na.omit`` fit, leaves them out.
            lme4 pads ``fit`` alone and returns the shorter ``se.fit``
            beside it; a frame's columns share one length, so ``se.fit`` is
            padded too.
        se_fit
            If ``True``, the returned frame gains an ``se.fit`` column.
            SE uses the joint posterior covariance of ``(û, β̂)``, which
            for LMMs is ``σ̂² · M⁻¹`` where ``M`` is the Henderson MME in
            spherical coordinates.
        terms
            Not implemented (R also marks this as unimplemented).

        Returns
        -------
        pl.DataFrame
            ``{fit}``, plus ``se.fit`` when ``se_fit=True``.
        """
        if terms is not None:
            raise NotImplementedError("predict: terms= is not implemented")
        if type not in ("response", "link"):
            raise ValueError(
                f"predict: type must be 'response' or 'link', got {type!r}"
            )
        if na_action is not None and na_action not in (
            "na.pass",
            "na.omit",
            "na.exclude",
        ):
            raise NotImplementedError(
                "predict: na.action must be 'na.pass' / 'na.omit' / 'na.exclude'; "
                f"got {na_action!r}"
            )
        if se_fit and newparams is not None:
            raise NotImplementedError(
                "predict: se_fit with newparams= is not supported (the SE is the "
                "fitted model's posterior — supply one or the other)"
            )
        # The fit's own X is the scaled one under autoscale; newdata's is not.
        beta_eff = (self._beta_fitted() if newdata is None else self._beta).ravel()
        Lam_eff = self.Lambda
        if newparams is not None:
            if not isinstance(newparams, dict):
                raise TypeError(
                    "predict: newparams= must be a dict with "
                    "'beta'/'fixef' and/or 'theta'"
                )
            _b = newparams.get("beta", newparams.get("fixef"))
            if _b is not None:
                beta_eff = np.asarray(_b, dtype=float).ravel()
                if beta_eff.shape != (self.p,):
                    raise ValueError(
                        f"predict: newparams['beta'] must have length {self.p}; "
                        f"got {beta_eff.size}"
                    )
            _t = newparams.get("theta")
            if _t is not None:
                Lam_eff = self._build_Lt_sparse(np.asarray(_t, dtype=float)).T
        _no_re = (
            re_form is False
            or (isinstance(re_form, float) and math.isnan(re_form))
            or (
                isinstance(re_form, str)
                and re_form.strip().replace(" ", "") in ("NA", "~0", "0")
            )
        )
        re_mask = None
        if re_form is None:
            include_re = True
        elif _no_re:
            include_re = False
        else:
            include_re = True
            re_mask = self._re_form_coord_mask(re_form)

        na_idx = None
        n_full = None if newdata is None else newdata.height
        if newdata is not None and na_action in ("na.omit", "na.exclude"):
            model_cols = [c for c in newdata.columns if c in self.data.columns]
            if model_cols:
                null_mask = (
                    newdata.select(
                        pl.any_horizontal([pl.col(c).is_null() for c in model_cols])
                    )
                    .to_series()
                    .to_numpy()
                )
                if null_mask.any():
                    na_idx = np.where(null_mask)[0]
                    newdata = newdata.filter(~pl.Series(null_mask))

        # napredict: on newdata with the na.action given; without newdata
        # with the fit's own, whose class an explicit na.action replaces.
        pad_keep = None
        if newdata is None:
            dropped = getattr(self, "_na_dropped", None)
            own = (
                "na.exclude"
                if getattr(self, "_na_exclude_mask", None) is not None
                else "na.omit"
            )
            if dropped is not None and (na_action or own) == "na.exclude":
                pad_keep = ~dropped
        elif na_idx is not None and na_action == "na.exclude":
            pad_keep = np.ones(n_full, dtype=bool)
            pad_keep[na_idx] = False

        def _finish(cols: dict) -> pl.DataFrame:
            if pad_keep is None:
                return pl.DataFrame(cols)
            out = {}
            for k, v in cols.items():
                padded = np.full(pad_keep.size, NA_REAL)
                padded[pad_keep] = np.asarray(v, dtype=float)
                out[k] = padded
            return pl.DataFrame(out)

        is_glmm = self.family.name != "gaussian" or self.family.link.name != "identity"

        # predict.merMod's raw call returns the fitted values (resp$mu or
        # resp$eta) and keeps resp$eta for the response-scale se.fit.
        raw = (
            newdata is None
            and include_re
            and re_mask is None
            and newparams is None
            and not random_only
        )
        if raw and not se_fit:
            if is_glmm and type == "link":
                return _finish({"fit": self.eta.copy()})
            return _finish({"fit": self.fitted.copy()})

        if newdata is None:
            X_pred = self.X.to_numpy().astype(float)
            if X_pred.shape == (0, 0):
                X_pred = np.zeros((self.n, 0), dtype=float)
            offset_pred = self._offset
            n_pred = self.n
        else:
            n_pred = newdata.height
            offset_pred = self._build_offset_for_newdata(newdata)
            X_pred = self._build_X_for_newdata(newdata)
            if X_pred.shape == (0, 0):
                X_pred = np.zeros((n_pred, 0), dtype=float)

        # Linear-predictor on the link scale: η = X·β + Z·b + offset.
        # ``random_only`` drops X·β AND offset (lme4 does the same — see
        # predict.R:464 ``pred <- rep(0, nobs)`` then conditional adds).
        eta_pred = np.zeros(n_pred)
        if not random_only:
            eta_pred = X_pred @ beta_eff + offset_pred

        # lme4's predict.merMod adds b %*% Zt: b = Λu first, then Z b.
        Z_pred = None
        if include_re:
            if newdata is None:
                Z_pred = self.Z
            else:
                Z_pred = self._build_Z_for_newdata(
                    newdata,
                    allow_new_levels=allow_new_levels,
                )
            u_eff = self._u if re_mask is None else self._u * re_mask
            eta_pred = eta_pred + Z_pred @ (Lam_eff @ u_eff)

        if type == "response" and is_glmm:
            pred = self.family.link.linkinv(eta_pred)
        else:
            pred = eta_pred

        if not se_fit:
            return _finish({"fit": pred})

        if raw:
            eta_pred = np.asarray(self.eta if is_glmm else self.fitted, dtype=float)
            pred = eta_pred if is_glmm and type == "link" else self.fitted.copy()
        if is_glmm:
            warnings.warn(
                "se.fit computation uses an approximation to estimate the "
                "sampling distribution of the parameters",
                stacklevel=2,
            )
        # quad.tdiag(vcov_full(object), cbind(Z, X)): Z keeps the terms
        # re.form names (none for re.form = NA), X is zero for random.only.
        Cmat, pattern = self._vcov_full(self.sigma)
        if Z_pred is None:
            Z_se = csr_array((n_pred, self.q))
        else:
            Z_se = csr_array(Z_pred)
            if re_mask is not None:
                Z_se = csr_array(Z_se.multiply(np.asarray(re_mask)[None, :]))
        X_se = csr_array((n_pred, self.p)) if random_only else csr_array(X_pred)
        from scipy.sparse import hstack

        se = np.sqrt(_quad_tdiag(Cmat, pattern, hstack([Z_se, X_se], format="csr")))
        if type == "response" and is_glmm:
            se = se * np.abs(self.family.link.mu_eta(eta_pred))
        return _finish({"fit": pred, "se.fit": se})

    def _is_glmm(self) -> bool:
        """``True`` for non-Gaussian-identity fits (Laplace path)."""
        fam = getattr(self, "family", None)
        if fam is None:
            return False
        return not (fam.name == "gaussian" and fam.link.name == "identity")

    def _print_class(self) -> str:
        return "glmerMod" if self._is_glmm() else "lmerMod"

    def _famlink(self) -> tuple[str | None, str | None]:
        """``famlink``: the family and link names a GLMM's family object
        carries (MASS's ``negative.binomial`` writes ``Negative
        Binomial(format(round(theta, 4)))``); ``None`` for an LMM."""
        if not self._is_glmm():
            return None, None
        return _lme4_family_name(self.family), self.family.link.name

    def _formula_lines(self, cutoff: int = 60) -> list[str]:
        """The formula lme4 keeps in the call (``||`` expanded by
        ``expandDoubleVerts``), as ``deparse`` writes it with
        ``width.cutoff = cutoff``."""
        f = _parse_formula(self.formula)
        return deparse_lines(Formula(lhs=f.lhs, rhs=expand_double_verts(f.rhs)), cutoff)

    def _call_text(self, long: bool) -> str:
        """``.prt.call(call, long)``: the formula, then the arguments the
        call named (see ``_call_arg_names``); a control dict is written as
        ``lmerControl(...)`` / ``glmerControl(...)``."""
        ca = getattr(self, "_call_args", {})
        ctrl = getattr(self, "_control_arg", None)
        control = None
        if ctrl is not None:
            fname = "glmerControl" if self._is_glmm() else "lmerControl"
            control = r_dput_call(
                fname, [(k, _r_deparse_value(v)) for k, v in ctrl.items()]
            )
        return _merprint.prt_call(
            self._formula_lines(),
            data=ca.get("data"),
            weights=ca.get("weights"),
            offset=ca.get("offset"),
            control=control,
            subset=ca.get("subset"),
            long=long,
        )

    def _aictab(self) -> tuple[list[str], list[float]]:
        """``llikAIC``'s table: the REML criterion of a REML fit, else AIC,
        BIC, logLik, ``-2*log(L)`` and the residual degrees of freedom."""
        if self.REML and not self._is_glmm():
            return ["REML"], [float(self.REML_criterion)]
        dev = self.deviance_laplace if self._is_glmm() else self.deviance
        return (
            ["AIC", "BIC", "logLik", "-2*log(L)", "df.resid"],
            [self.AIC, self.BIC, self.loglike, dev, float(self.df_resid)],
        )

    def _vc_terms(self) -> list[tuple]:
        """``VarCorr``'s terms as ``formatVC`` reads them: ``(name, cnms,
        stddev, correlation)``, the names those of each term's grouping
        factor, through ``make.names(unique = TRUE)`` when one repeats."""
        re = self._re
        nms = [re.flist_names[a] for a in re.assign]
        if len(set(nms)) < len(nms):
            nms = r_make_names(nms, unique=True)
        out = []
        for key, nm in zip(re.cnms, nms):
            sd = np.asarray(self.sd_re[key], dtype=float)
            cor = self.corr_re.get(key)
            cor = np.ones((1, 1)) if cor is None else np.asarray(cor, dtype=float)
            out.append((nm, _cnms_list(re.cnms[key]), sd, cor))
        return out

    def _vc_text(self, digits: int, comp) -> str:
        return _merprint.prt_vc(
            self._vc_terms(),
            float(self.sigma),
            not self._is_glmm(),
            digits=digits,
            comp=comp,
        )

    def _print_text(self, digits: int = 4) -> str:
        """What ``print.merMod`` writes."""
        out = _merprint.prt_meth_tit(
            _merprint.meth_title(self._is_glmm(), bool(self.REML), self._nAGQ),
            self._print_class(),
        )
        out += _merprint.prt_family(*self._famlink())
        out += self._call_text(long=False)
        out += _merprint.prt_aictab(*self._aictab(), digits=4)
        out += self._vc_text(digits, ("Std.Dev.",))
        out += _merprint.prt_grps(self.n_groups, self.n, as_double=False)
        out += _merprint.prt_fixef(self.column_names, self._beta, digits)
        out += "".join(line + "\n" for line in self._fit_msgs_lines())
        out += "".join(
            line + "\n"
            for line in _prt_warn(getattr(self, "optinfo", None), summary=True)
        )
        return out

    def __repr__(self) -> str:
        return self._print_text().rstrip("\n")

    def _fit_msgs_lines(self) -> list[str]:
        """``cat("fit warnings:\\n"); writeLines(fitMsgs)``: the messages
        ``chkRank.drop.cols`` and ``checkScaleX`` left on X
        (``.merMod.msgs``), when there are any."""
        msgs = getattr(self, "_fit_msgs", None) or []
        if not msgs:
            return []
        return ["fit warnings:", *"\n".join(msgs).split("\n")]

    def __str__(self) -> str:
        return self.__repr__()

    def _summary_parts(
        self, digits: int = 4, use_hessian=None
    ) -> tuple[str, str | None, str]:
        """What ``print(summary(m))`` writes, split around the message it
        sends when the correlation matrix is not shown: ``(head, message,
        tail)``. The standard errors are ``vcov(object, use.hessian)``'s and
        the correlations ``vcov.merMod(object, correlation)``'s, each with
        its warnings, as ``summary.merMod`` calls them."""
        _unsc, _sigm, h, ntheta = self._vcov_parts
        hess_avail = h is not None and h.shape[0] > ntheta
        if use_hessian is None:
            use_hessian = hess_avail
        if use_hessian and not hess_avail:
            raise ValueError("'use.hessian=TRUE' specified, but Hessian is unavailable")
        p = len(self.column_names)
        vc = self._vcov_of(use_hessian)
        vcov_cor = self._vcov_of(correlation=_merprint.show_correlation(p))
        glmm = self._is_glmm()
        head = _merprint.prt_meth_tit(
            _merprint.meth_title(glmm, bool(self.REML), self._nAGQ), self._print_class()
        )
        head += _merprint.prt_family(*self._famlink())
        head += self._call_text(long=True) + "\n"
        head += _merprint.prt_aictab(*self._aictab()) + "\n"
        with np.errstate(divide="ignore", invalid="ignore"):
            resids = np.asarray(self.residuals_of("pearson"), dtype=float) / self.sigma
        head += _merprint.prt_resids(resids, digits)
        head += self._vc_text(digits, ("Variance", "Std.Dev."))
        head += _merprint.prt_grps(self.n_groups, self.n, as_double=True)
        msg = None
        if p > 0:
            use_sc = not (glmm and _has_no_scale(self.family))
            mat, cl = _merprint.coef_table(
                self._beta, np.sqrt(np.diag(vc)), glmm, use_sc
            )
            head += _merprint.print_coefs(mat, self.column_names, cl, digits)
            if _merprint.show_correlation(p):
                head += _merprint.prt_fixef_corr(self.column_names, vcov_cor)
            else:
                msg = _merprint.corr_not_shown_message(p)
        tail = "".join(line + "\n" for line in self._fit_msgs_lines())
        tail += "".join(
            line + "\n"
            for line in _prt_warn(getattr(self, "optinfo", None), summary=False)
        )
        return head, msg, tail

    def summary_text(self, digits: int = 4, use_hessian=None) -> str:
        """The text :meth:`summary` prints (without the message it sends to
        stderr)."""
        head, _msg, tail = self._summary_parts(digits, use_hessian)
        return head + tail

    def simulate(
        self,
        nsim: int = 1,
        seed=None,
        use_u: bool = False,
        *,
        re_form=None,
        newdata=None,
        newparams=None,
    ):
        """Simulate ``nsim`` response vectors from the fitted model — port of
        ``simulate.merMod`` (predict.R:673-938).

        ``use_u=False`` (default; the parametric-bootstrap path) draws fresh
        random effects ``b ~ N(0, Σ_θ)`` per simulation via the fitted ``Λ``;
        ``use_u=True`` conditions on the fitted ``b̂``. Each draw then samples
        from the response family at the simulated mean. Returns a polars
        DataFrame with columns ``sim_1 … sim_nsim``; for a two-column binomial
        response each is a matrix column (``Array(Float64, 2)``) of successes
        and failures, and for a factor response an ``Enum`` of its levels, as
        lme4 returns its binomial matrix and factor simulations.

        ``re_form`` accepts ``None`` (the default — RE conditioning is governed
        by ``use_u``) or a no-RE sentinel (``False`` / ``"NA"`` / ``NaN`` /
        ``"~0"`` — lme4's ``re.form=NA``, i.e. fresh RE draws, the same as the
        ``use_u=False`` default). ``newparams`` substitutes β / θ / σ (keys
        ``"beta"``/``"fixef"``, ``"theta"``, ``"sigma"``) keeping the draw
        order, so a matched ``seed`` still reproduces R. ``newdata`` simulates
        at a fresh design — its own grouping levels set the RE-draw dimension
        ``q`` (new levels get fresh random effects), matching
        ``simulate.merMod(newdata=)``.

        ``seed`` seeds the **bit-exact** :class:`RMersenneTwister`, and both the
        draw order (all ``q·nsim`` random-effect normals first, column-major,
        then the family draws over the column-major-flattened ``(n, nsim)`` mean
        matrix) and the per-family samplers (``rpois``/``rbinom``/``rgamma``/…)
        mirror ``simulate.merMod`` draw-for-draw. Given **identical** fitted
        parameters it reproduces R's ``simulate(model, seed=s)`` exactly. Where
        the fit itself differs from lme4's in the last bits, a discrete draw can
        flip, most visibly when an observation's μ straddles the rpois
        inversion/PD boundary at μ=10, which switches RNG consumption and
        desyncs the stream after it.
        """
        # The fit's own X is the scaled one under autoscale; newdata's is not.
        beta_eff = (self._beta_fitted() if newdata is None else self._beta).ravel()
        theta_eff = np.asarray(self.theta, dtype=float).ravel()
        sigma_eff = float(self.sigma)
        theta_overridden = False
        if newparams is not None:
            if not isinstance(newparams, dict):
                raise TypeError("simulate: newparams= must be a dict")
            _b = newparams.get("beta", newparams.get("fixef"))
            if _b is not None:
                beta_eff = np.asarray(_b, dtype=float).ravel()
            _t = newparams.get("theta")
            if _t is not None:
                theta_eff = np.asarray(_t, dtype=float).ravel()
                theta_overridden = True
            _s = newparams.get("sigma")
            if _s is not None:
                sigma_eff = float(_s)

        _ok_re = (
            re_form is None
            or re_form is False
            or (isinstance(re_form, float) and math.isnan(re_form))
            or (
                isinstance(re_form, str)
                and re_form.strip().replace(" ", "") in ("NA", "~0", "0")
            )
        )
        if not _ok_re:
            raise NotImplementedError(
                "simulate: re_form= accepts None or a no-RE sentinel (False / "
                "'NA' / NaN / '~0'); a partial-bars formula is not supported — "
                "use use_u= to condition on the fitted RE modes"
            )

        if newdata is None:
            X_eff = self.X.to_numpy().astype(float)
            if X_eff.shape == (0, 0):
                X_eff = np.zeros((self.n, 0))
            offset_eff = self._offset
            Z_eff = self._Z_sp
            Lam_eff = (
                self._build_Lt_sparse(theta_eff).T if theta_overridden else self.Lambda
            )
            n_eff, q_eff = self.n, self.q
        else:
            if use_u:
                raise NotImplementedError(
                    "simulate: use_u=True with newdata= is not supported"
                )
            from ..formula import materialize_bars, prepare_design

            dd = prepare_design(self.formula, newdata)
            re_nd = materialize_bars(dd.expanded, dd.data)
            X_eff = self._build_X_for_newdata(newdata)
            if X_eff.shape == (0, 0):
                X_eff = np.zeros((newdata.height, 0))
            offset_eff = self._build_offset_for_newdata(newdata)
            Z_eff = csc_array(re_nd.Z)
            Lt_tmpl = csc_array(re_nd.Lambdat)  # 1-indexed θ positions
            Lam_eff = csc_array(
                (theta_eff[Lt_tmpl.data - 1], Lt_tmpl.indices, Lt_tmpl.indptr),
                shape=Lt_tmpl.shape,
            ).T
            n_eff, q_eff = X_eff.shape[0], Z_eff.shape[1]

        rng = _simulate_rng(seed)
        nsim = int(nsim)
        # predict(re.form = ~0, type = "link"): X %*% fixef + the offset.
        etapred = (
            r_matprod(X_eff, beta_eff[:, None])[:, 0]
            + np.asarray(offset_eff, dtype=float).ravel()
        )
        if use_u:
            # predict(re.form = <the RE terms>) adds b %*% Zt, b = Lambdat'u.
            b_hat = _lambdat_adjoint_times(self._build_Lt_sparse(theta_eff), self._u)
            etapred = etapred + _rfma_csr_dense(Z_eff, b_hat)
            sim_reff = 0.0
        else:
            # U = t(Lambdat %*% Zt), times matrix(rnorm(ncol(U)*nsim), ncol = nsim).
            U = _rfma_csr_spgemm(Z_eff, Lam_eff)
            u_all = np.asarray(rng.rnorm(q_eff * nsim)).reshape((nsim, q_eff)).T
            sim_reff = _rfma_csr_dense(U, u_all)

        if not self._is_glmm():
            resid = np.asarray(rng.rnorm(n_eff * nsim)).reshape((nsim, n_eff)).T
            y_mat = etapred[:, None] + sigma_eff * (sim_reff + resid)
        else:
            etasim = np.broadcast_to(etapred[:, None] + sim_reff, (n_eff, nsim))
            ftd = np.asarray(self.family.link.linkinv(etasim), dtype=float).ravel(
                order="F"
            )
            pw = getattr(self, "prior_weights", None)
            pw = np.ones(self.n) if pw is None else np.asarray(pw, dtype=float)
            # weights(object), or with newdata ones; a binomial two-column
            # response's trials (rowSums of the fit's response) in their place
            # when newdata comes without weights.
            trials = getattr(self, "_binom_n", None)
            if newdata is None:
                wts = pw
            else:
                wts = np.ones(n_eff) if trials is None else trials
            y_flat = _simulate_family_draw(
                rng,
                self.family,
                ftd,
                wts,
                sigma_eff,
                pw,
                counts=trials is not None and self.family.name == "binomial",
                levels=getattr(self, "_resp_levels", None),
            )
            if isinstance(y_flat, pl.Series):
                return pl.DataFrame(
                    {
                        f"sim_{k + 1}": y_flat.slice(k * n_eff, n_eff)
                        for k in range(nsim)
                    }
                )
            if y_flat.ndim == 2:
                blocks = y_flat.reshape((nsim, n_eff, 2))
                return pl.DataFrame(
                    {f"sim_{k + 1}": pl.Series(blocks[k]) for k in range(nsim)}
                )
            y_mat = y_flat.reshape((nsim, n_eff)).T
        return pl.DataFrame({f"sim_{k + 1}": y_mat[:, k] for k in range(nsim)})

    def _refit_merMod(self, newresp=None, control=None, family=None) -> gmm:
        """lme4's ``refit.merMod``: the fitted model with ``newresp`` as its
        response (the same one when ``None``), optimized by one ``optwrap``
        from the fitted θ and, for a GLMM with nAGQ > 0, ``fixef``.

        ``control`` is the ``control`` passed to ``refit`` (bootMer passes the
        fit's own): when given, its ``optCtrl`` (the fit's ``optinfo$control``
        without ``xst``/``xt`` when it has none) and its optimizer's last
        element; when ``None``, ``(g)lmerControl()``'s and the fit's
        optimizer. The derivatives are computed when the fit has them.

        A GLMM starts from a copy of the fitted predictor module and a
        response module made afresh from the model frame (with ``family`` in
        place of the fit's when given, as ``glmer.nb``'s ``setNBdisp`` puts a
        new one in ``object@resp``): PIRLS with ``control``'s ``tolPwrss``,
        then the deviance function over that state. A binomial fit takes a
        two-column ``newresp`` (successes, failures: an ``(n, 2)`` array or a
        matrix column) whatever its own response was, and
        ``setWeights(ntot)`` makes the trials the prior weights, the fit's
        own weights dropped; a factor (its levels' values) becomes its level
        codes, ``as.numeric(newresp) - 1``; a vector is the response with the
        fit's weights.
        """
        inputs = self._fit_inputs
        glmm = self._is_glmm()
        y, weights, data = inputs.y, inputs.weights, inputs.data
        if glmm:
            if newresp is not None:
                y, two_col = self._refit_glmm_resp(newresp)
                if two_col:
                    weights = None
                else:
                    lhs = self.formula.split("~", 1)[0].strip()
                    if data is not None and lhs in data.columns:
                        data = data.with_columns(pl.Series(lhs, y))
            full = _normalize_glmer_control(control)
        else:
            if newresp is not None:
                y = np.asarray(newresp, dtype=float).ravel()
                if y.shape != (self.n,):
                    raise ValueError(
                        f"refit: newresp must have length {self.n}; got {y.shape}"
                    )
                lhs = self.formula.split("~", 1)[0].strip()
                if data is not None and lhs in data.columns:
                    data = data.with_columns(pl.Series(lhs, y))
            full = _normalize_lmer_control(control)
        optimizer = self.optinfo["optimizer"]
        if control is not None:
            if not full["optCtrl"]:
                full["optCtrl"] = {
                    k: v
                    for k, v in (self.optinfo["control"] or {}).items()
                    if k not in ("xst", "xt")
                }
            newopt = full["optimizer"]
            optimizer = newopt if isinstance(newopt, str) else list(newopt)[-1]
        start = {"theta": np.asarray(self.theta, dtype=float).copy()}
        extra = {}
        if glmm:
            start["beta"] = np.asarray(self._beta, dtype=float).copy()
            extra = {
                "refit_pp": {**self._pp_end, "tolPwrss": full["tolPwrss"]},
                "maxit_pwrss": 100,
                "verbose": 0,
            }
            if family is not None:
                extra["family"] = family
        refit_inputs = replace(
            inputs,
            y=y,
            weights=weights,
            data=data,
            start=start,
            optimizer=optimizer,
            opt_ctrl=full["optCtrl"],
            calc_derivs=self.optinfo["derivs"] is not None,
            force_calc_derivs=False,
            use_last_params=False,
            restart_edge=False,
            boundary_tol=0.0,
            check_conv={k: full[k] for k in _GLMER_CHECK_CONV},
            refit=True,
            **extra,
        )
        new = gmm.__new__(gmm)
        for a in self._INIT_STATE:
            setattr(new, a, getattr(self, a))
        new._fit_inputs = refit_inputs
        new._fit_from_components(refit_inputs)
        new._undo_autoscale()
        return new

    def _refit_glmm_resp(self, newresp):
        """``refit.merMod``'s handling of a GLMM's ``newresp``: the response
        as the model frame holds it and whether it is a binomial two-column
        one (successes, failures), whose ``rowSums`` become the weights.

        A factor (its levels' values) of a binomial fit becomes its level
        codes, ``as.numeric(newresp) - 1``; anything else must have one value
        per observation.
        """
        if isinstance(newresp, pl.Series):
            newresp = newresp.to_numpy()
        resp = np.asarray(newresp)
        if resp.dtype.kind in "OUS" and self.family.name == "binomial":
            lv = {v: i for i, v in enumerate(getattr(self, "_resp_levels", None) or ())}
            resp = np.array([lv.get(v, np.nan) for v in resp.ravel()], dtype=float)
        resp = np.asarray(resp, dtype=float)
        two_col = (
            resp.ndim == 2 and resp.shape[1] == 2 and self.family.name == "binomial"
        )
        if not two_col:
            resp = resp.ravel()
        if (resp.shape[0] if two_col else resp.size) != self.n or (
            not two_col and resp.shape != (self.n,)
        ):
            raise ValueError(
                "length(newresp <- as.numeric(as.vector(newresp))) == "
                "length(rr$y) is not TRUE"
            )
        return resp, two_col

    def _refit_response(self, newresp) -> gmm:
        """Refit this model to a new response, as :meth:`bootMer` does:
        :meth:`_refit_merMod` with the fit's own ``control``
        (``eval.parent(x@call$control)``). ``None`` refits the fit's own
        response and weights."""
        return self._refit_merMod(newresp, control=self._control_arg)

    @staticmethod
    def _boot_apply_fun(FUN, model):
        """Apply a bootstrap statistic ``FUN`` to a fit, returning
        ``(values, names, named)``. A ``dict`` return carries its own names
        (``named``); anything else (ndarray / list / scalar / Series) is
        unnamed and gets positional ``t1, t2, …`` labels — matching how R
        names an unnamed ``FUN`` result."""
        raw = FUN(model)
        if isinstance(raw, dict):
            return (
                np.asarray(list(raw.values()), dtype=float).ravel(),
                list(raw.keys()),
                True,
            )
        if isinstance(raw, pl.Series):
            arr = raw.to_numpy().astype(float).ravel()
        else:
            arr = np.asarray(raw, dtype=float).ravel()
        return arr, [f"t{i + 1}" for i in range(arr.size)], False

    def bootMer(
        self,
        FUN,
        nsim: int = 1,
        seed=None,
        use_u: bool = False,
        type: str = "parametric",
        re_form=None,
        verbose: bool = False,
        parallel: str = "no",
        ncpus: int = 1,
    ) -> BootMer:
        """Model-based parametric bootstrap — port of ``bootMer`` (bootMer.R).

        Simulates ``nsim`` responses from the fitted model (via
        :meth:`simulate`), refits the model to each (:meth:`_refit_response`),
        and applies ``FUN`` to every refit. Returns a :class:`BootMer` holding
        ``t0 = FUN(self)`` and the ``nsim × len(t0)`` replicate matrix, ready
        for :meth:`BootMer.confint`.

        Parameters mirror lme4: ``use_u`` conditions the RE draws on ``b̂``;
        ``type ∈ {"parametric","semiparametric"}`` (semiparametric needs
        ``use_u=True`` — resampling response residuals — and warns for GLMMs,
        exactly as lme4 does); ``seed`` drives the **bit-exact** RNG so a
        matched seed reproduces R's stream. ``FUN`` must return a numeric
        vector (or a ``{name: value}`` dict to label the statistics).

        All ``nsim`` draws are generated up front in one sequential RNG pass,
        so the refits are pure functions of the simulated data and ``parallel``
        (``"multicore"`` / ``"snow"`` / ``"future"`` → a process pool) never
        perturbs reproducibility. Failed refits become an all-``NaN`` row
        (lme4's ``factory(errval=NA)``).
        """
        import warnings

        nsim = int(nsim)
        if nsim <= 0:
            raise ValueError("bootMer: nsim must be a positive integer")
        if type not in ("parametric", "semiparametric"):
            raise ValueError(
                f"bootMer: type must be 'parametric'/'semiparametric'; got {type!r}"
            )

        t0, t0_names, t0_named = self._boot_apply_fun(FUN, self)
        if not np.issubdtype(t0.dtype, np.number):
            raise TypeError(
                "bootMer currently only handles functions that return numeric vectors"
            )

        if type == "parametric":
            ss = self.simulate(nsim=nsim, seed=seed, use_u=use_u, re_form=re_form)
            sims = [ss[c].to_numpy() for c in ss.columns]
        else:  # semiparametric — resample response residuals on top of fitted
            if not use_u:
                raise NotImplementedError(
                    "semiparametric bootstrapping with use_u=False is not "
                    "implemented (matches lme4)"
                )
            if self._is_glmm():
                warnings.warn("semiparametric bootstrapping is questionable for GLMMs")
            rng = _simulate_rng(seed)
            ftd = np.asarray(self.fitted, dtype=float).ravel()
            res_resp = np.asarray(
                self.residuals_of("response")
                if hasattr(self, "residuals_of")
                else (self.y - self.fitted),
                dtype=float,
            ).ravel()
            sims = [
                ftd + res_resp[rng.sample_int(self.n, self.n, replace=True)]
                for _ in range(nsim)
            ]

        f1 = _factory(
            lambda y_k: self._boot_apply_fun(FUN, self._refit_response(y_k))[0],
            np.full(t0.shape, np.nan),
        )
        if parallel == "no" or ncpus <= 1:
            res = []
            for i, y_k in enumerate(sims):
                res.append(f1(y_k))
                if verbose:
                    sys.stdout.write(
                        f"{i + 1:5d} :"
                        + _bootmer_ret_str(res[-1], t0_names if t0_named else None)
                    )
        else:
            res = self._bootmer_parallel(sims, FUN, t0, ncpus)

        t = np.vstack([r[0] for r in res])
        # Each kind of condition, trimmed and tabulated over the runs; the
        # failures are the errors.
        msgs = {
            f"factory-{mtype}": _r_table(
                [m.strip(" \t\r\n") for _, attrs in res for m in attrs[mtype]]
            )
            for mtype in ("message", "warning", "error")
        }
        num_fail = sum(msgs["factory-error"].values())
        if num_fail > 0:
            warnings.warn(f"some bootstrap runs failed ({num_fail}/{nsim})")
        call = [("x", f"<{self.__class__.__name__}>"), ("FUN", _deparse_fun(FUN))]
        for rname, val, default in (
            ("nsim", nsim, 1),
            ("seed", seed, None),
            ("use.u", use_u, False),
            ("re.form", re_form, None),
            ("type", type, "parametric"),
            ("verbose", verbose, False),
            ("parallel", parallel, "no"),
            ("ncpus", ncpus, 1),
        ):
            if val is not default and val != default:
                text = (
                    _deparse_re_form(val)
                    if rname == "re.form"
                    else r_deparse_scalar(val)
                )
                call.append((rname, text))
        return BootMer(
            t0,
            t,
            t0_names,
            R=nsim,
            seed=seed,
            nfail=num_fail,
            fail_msgs=None if num_fail == 0 else msgs["factory-error"],
            all_msgs=msgs,
            call=call,
        )

    def _bootmer_parallel(self, sims, FUN, t0, ncpus):
        """Process-pool refit fan-out for ``parallel != "no"``. Each worker
        rebuilds this fit from its inputs once (:func:`_bootmer_init`) and
        then runs the sequential path's refit on its simulations
        (:func:`_bootmer_worker`). Falls back to a sequential run (with a
        warning) if ``FUN`` can't be pickled — common when it is a lambda or
        closure."""
        import warnings
        from concurrent.futures import ProcessPoolExecutor

        state = {a: getattr(self, a) for a in self._INIT_STATE}
        inputs = replace(self._fit_inputs, verbose=0)
        try:
            with ProcessPoolExecutor(
                max_workers=int(ncpus),
                initializer=_bootmer_init,
                initargs=(state, inputs, FUN, int(t0.size)),
            ) as ex:
                return list(ex.map(_bootmer_worker, sims))
        except Exception as exc:  # noqa: BLE001 — pickling / spawn failure
            warnings.warn(
                f"bootMer: parallel run failed ({exc!r}); falling back to sequential"
            )
            f1 = _factory(
                lambda y_k: self._boot_apply_fun(FUN, self._refit_response(y_k))[0],
                np.full(int(t0.size), np.nan),
            )
            return [f1(y_k) for y_k in sims]

    def summary(self, digits: int = 4, use_hessian=None) -> None:
        """``print(summary(m, use.hessian = use_hessian))``: lme4's
        ``print.summary.merMod`` with its defaults (``digits`` 4,
        significance stars, the correlation of the fixed effects up to
        ``lme4.summary.cor.max`` = 12 of them, the message beyond)."""
        head, msg, tail = self._summary_parts(digits, use_hessian)
        sys.stdout.write(head)
        if msg is not None:
            sys.stdout.flush()
            message(msg)
        sys.stdout.write(tail)

    def _ranef(self):
        """BLUPs per term, ``(key, levels, cnames, b)``: ``b`` is the term's
        ``n_levels``-by-``c`` block of ``pp$b(1)``, one row per level, as
        ``ranef.merMod`` splits it."""
        cache = getattr(self, "_ranef_cache", None)
        if cache is not None:
            return cache
        re = self._re
        b_full = _lambdat_adjoint_times(self._build_Lt_sparse(self.theta), self._u)
        out = []
        for k, key in enumerate(re.cnms):
            start, end = re.Gp[k], re.Gp[k + 1]
            cnames = _cnms_list(re.cnms[key])
            c = len(cnames)
            levels = list(re.flist_levels[re.flist_names[re.assign[k]]])
            b = b_full[start:end].reshape((end - start) // c, c)
            out.append((key, levels, cnames, b))
        self._ranef_cache = out
        return out

    def _ranef_se(self):
        """Per term, the conditional SDs ``sqrt(postVar[i, i, ])`` as an
        ``n_levels``-by-``c`` matrix."""
        cache = getattr(self, "_ranef_se_cache", None)
        if cache is None:
            cache = [np.sqrt(np.einsum("iik->ki", pv)) for pv in self._cond_var()]
            self._ranef_se_cache = cache
        return cache

    def _ranef_frames(self):
        """``ranef.merMod``'s per-factor frames, in ``flist`` order:
        ``(factor, levels, names, b, terms)`` with the columns of the factor's
        terms side by side (``cbind`` in term order, names as R gives them,
        duplicates kept)."""
        re = self._re
        per_term = self._ranef()
        out = []
        for i, f in enumerate(re.flist_names):
            tt = [t for t, a in enumerate(re.assign) if a == i]
            nb = {per_term[t][3].shape[0] for t in tt}
            if len(nb) > 1:
                raise ValueError("differing numbers of b per group")
            names = [cn for t in tt for cn in per_term[t][2]]
            b = np.hstack([per_term[t][3] for t in tt])
            out.append((f, per_term[tt[0]][1], names, b, tt))
        return out

    def _final_factor(self):
        """``(L, Lambdat)`` at the fitted θ: the Cholesky factor of
        ``Lambdat Ut U Lambda + I`` as ``object@pp`` holds it after the fit.
        An LMM's comes from lme4's ``updateL`` (one more ``lmer_dev`` call
        at θ̂, which is how ``optwrap`` leaves it), a GLMM's from the
        weighted ``LamtUt`` of its last PIRLS step, and otherwise it is
        refactorized from the weighted ``Z``."""
        theta = np.ascontiguousarray(self.theta, dtype=float)
        Lt = csc_array(self._build_Lt_sparse(theta))
        Lt.sort_indices()
        lmer = getattr(self, "_lmer", None)
        if lmer is not None:
            lmer.dev(theta)
        elif self._is_glmm():
            pp = self._pred
            self._chol_factor.factorize(
                (pp.lamt_ut @ pp.lamt_ut.T + pp._eye_q_sp).tocsc()
            )
        else:
            ZL = self._Z_sp_solve @ Lt.T
            self._chol_factor.factorize((ZL.T @ ZL + self._eye_q_sp).tocsc())
        return self._chol_factor, Lt

    def _cond_var(self) -> list[np.ndarray]:
        """Per term, the conditional variances of its random effects as an
        ``(c, c, n_levels)`` array, as ``ranef.merMod`` computes them: the
        level's diagonal block of ``Lambda A⁻¹ Lambdat`` times
        ``sigma(object)^2``, through ``merPredD::condVar`` when every
        grouping factor has one term and ``condVar(object, scaled = TRUE)``
        otherwise (see :func:`_cond_var_blocks`)."""
        cache = getattr(self, "_cond_var_cache", None)
        if cache is not None:
            return cache
        re = self._re
        F, Lt = self._final_factor()
        sigsqr = self.sigma * self.sigma
        terms = [
            (len(_cnms_list(c)), len(re.flist_levels[re.flist_names[a]]), int(g))
            for c, a, g in zip(re.cnms.values(), re.assign, re.Gp)
        ]
        arrange = bool(
            np.any(np.bincount(re.assign, minlength=len(re.flist_names)) > 1)
        )
        if _lmer_cond_var_rs is not None:
            flat = _lmer_cond_var_rs(
                F._F,
                Lt.indptr.astype(np.int64),
                Lt.indices.astype(np.int64),
                np.ascontiguousarray(Lt.data, dtype=float),
                terms,
                arrange,
            )
            blocks = [
                np.ascontiguousarray(
                    np.asarray(v).reshape(nl, nct, nct).transpose(2, 1, 0)
                )
                for v, (nct, nl, _) in zip(flat, terms)
            ]
        else:
            blocks = _cond_var_blocks(F, Lt, terms, arrange)
        out = [b * sigsqr for b in blocks]
        self._cond_var_cache = out
        return out

    def ranef(
        self,
        condVar: bool = False,
        postVar: bool = False,
        drop: bool = False,
        whichel=None,
    ) -> RanefResult:
        """BLUPs per grouping factor — lme4's ``ranef(m, condVar=, postVar=,
        drop=, whichel=)``.

        Returns a :class:`RanefResult` (a ``dict`` subclass) of one polars
        DataFrame per grouping factor, in ``flist`` order, keyed by the
        factor's name. The first column holds the level labels under that
        name (R's row names); the rest are the BLUPs of every term of that
        factor side by side, in term order. A name two terms share appears
        once per term, made unique as ``make.unique`` does (``"x"``,
        ``"x.1"``), since a frame's column names must differ.

        * ``condVar=True`` appends one conditional-SD column per component,
          ``"<component> condsd"``: ``sqrt`` of the diagonal of the factor's
          ``postVar``.
        * ``postVar=True`` attaches the conditional variances under
          ``.postVar`` (lme4's ``"postVar"`` attribute), keyed by factor: a
          ``(c, c, n_levels)`` array for a factor with one term, and a dict
          of such arrays, one per term, for a factor with several (R's
          list, named by each term's column names as ``as.character``
          gives them).
        * ``drop=True`` returns a level-named vector instead of a 1-column
          frame for a factor with one column (lme4's ``drop``).
        * ``whichel=`` restricts the result to the named grouping factors.
        """
        from ..R._shared import NamedVector

        want = None if whichel is None else set(np.atleast_1d(whichel).tolist())
        frames = self._ranef_frames()
        pv_terms = self._cond_var() if postVar else None
        se_terms = self._ranef_se() if condVar else None
        cnms = list(self._re.cnms.values())
        out = RanefResult()
        pv_out: dict[str, object] = {}
        for f, levels, names, b, tt in frames:
            if want is not None and f not in want:
                continue
            cols = _r_make_unique(names)
            if drop and len(names) == 1:
                out[f] = NamedVector(list(levels), b[:, 0])
            else:
                data: dict[str, list] = {f: list(levels)}
                for j, cn in enumerate(cols):
                    data[cn] = b[:, j].tolist()
                if condVar:
                    se = np.hstack([se_terms[t] for t in tt])
                    for j, cn in enumerate(cols):
                        data[f"{cn} condsd"] = se[:, j].tolist()
                out[f] = pl.DataFrame(data)
            if postVar:
                if len(tt) == 1:
                    pv_out[f] = pv_terms[tt[0]]
                else:
                    keys = _r_make_unique([_r_as_character(cnms[t]) for t in tt])
                    pv_out[f] = {k: pv_terms[t] for k, t in zip(keys, tt)}
        if postVar:
            out.postVar = pv_out
        return out

    def vcov(
        self, correlation: bool = False, full: bool = False, use_hessian=None
    ) -> pl.DataFrame:
        """Variance–covariance matrix of the coefficients — lme4's
        ``vcov.merMod``.

        Default: ``vcov(m, correlation = FALSE)``, the fixed-effect
        covariance ``sigma^2 * pp$unsc()``, or for a GLMM whose optimizer
        returned a Hessian over (θ, β) (``calc.derivs``) the fixed-effect
        block of ``2 solve(H)`` unless that is not positive definite (R's
        warning, then the RX estimate); ``use_hessian`` chooses between them
        as lme4's ``use.hessian`` does, with its warning when they differ.
        When the result is not positive definite R warns and returns an NA
        matrix. ``correlation=True`` returns the correlation matrix R
        attaches (``x / sd / rep(sd, each = n)``, unit diagonal), and stops
        where R does on the NA matrix.

        ``full=True`` returns lme4's ``vcov_full`` (:meth:`_vcov_full`), the
        ``(q+p)×(q+p)`` joint covariance of the random effects and the fixed
        effects, keyed by ``"<grp>.<level>.<comp>"`` in the order the matrix
        holds them (term by term, levels within a term) then the fixed-effect
        names; R returns it before ``correlation`` and ``use.hessian`` are
        read. Two terms on one grouping factor can repeat a name, which R's
        dimnames allow and a frame's columns do not, so the names are made
        unique as R's ``make.unique`` does."""
        if full:
            V = self._vcov_full(self.sigma)[0]
            labels = _r_make_unique(self._joint_vcov_labels())
            return pl.DataFrame(V, schema=labels, orient="row")
        V = self._vcov_of(use_hessian, correlation=correlation)
        labels = list(self.column_names)
        if correlation:
            # .dpo2cor
            sd = np.sqrt(np.diag(V))
            with np.errstate(invalid="ignore", divide="ignore"):
                V = V / sd[:, None] / sd[None, :]
            np.fill_diagonal(V, 1.0)
        return pl.DataFrame({lab: np.asarray(V[:, i]) for i, lab in enumerate(labels)})

    def _vcov_full(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        """lme4's ``vcov_full(object, s)``: ``Minv = s * rbind(cbind(LinvLambdat,
        0), cbind(-RXtinv %*% t(RZX) %*% LinvLambdat, RXtinv))`` with ``RXtinv
        = solve(t(RX))``, then ``crossprod(Minv)``. ``LinvLambdat`` is
        ``solve(L, solve(L, Lambdat, system = "P"), system = "L")``: lme4
        2.0-1 skips the ``"P"``, which is wrong whenever CHOLMOD's
        fill-reducing permutation changes the factor. Matrix's ``rbind`` is
        sparse unless more than half its entries would be stored; a sparse
        ``Minv`` is crossed by ``cholmod_aat``, a dense one by ``dsyrk``.
        Returns the dense symmetric matrix and its stored pattern."""
        from scipy.sparse import hstack, vstack

        from .._rblas import dsyrk

        F, Lt, _Zt, _X, RX, RZX, _sw = self._merpred_parts()
        q, p = Lt.shape[0], RX.shape[0]
        RXtinv = r_solve(RX.T)
        PLt = csc_array(Lt[F.P])
        PLt.sort_indices()
        LinvLambdat = F.spsolve(PLt, "L")
        B0 = r_matprod(-RXtinv, RZX.T)
        B1 = _rfma_csr_dense(csr_array(LinvLambdat.T), B0.T).T
        bottom = np.hstack([B1, RXtinv])
        N = q + p
        a1_nnz = q * N if LinvLambdat.nnz > (q * N) // 2 else LinvLambdat.nnz
        if a1_nnz + p * N > (N * N) // 2:
            top = np.hstack([LinvLambdat.toarray(), np.zeros((q, p))])
            M = s * np.vstack([top, bottom])
            C = np.array(dsyrk(1.0, np.asfortranarray(M), trans=1), dtype=float)
            lo = np.tril_indices(N, -1)
            C[lo] = C.T[lo]
            return C, np.ones((N, N), dtype=bool)
        M = csr_array(
            vstack([hstack([LinvLambdat, csc_array((q, p))]), csr_array(bottom)])
        )
        M.data = s * M.data
        return _chm_crossprod(M)

    def _joint_vcov_labels(self) -> list[str]:
        """Row/col labels for :meth:`_vcov_full`: ``"<grp>.<level>.<comp>"`` in
        the level-major RE order, then the fixed-effect names."""
        labels: list[str] = []
        re = self._re
        for k, (_key, levels, cnames, _b) in enumerate(self._ranef()):
            gname = re.flist_names[re.assign[k]]
            for lev in levels:
                for cn in cnames:
                    labels.append(f"{gname}.{lev}.{cn}")
        return labels + list(self.column_names)

    def logLik(self, REML=None) -> float:
        """Log-likelihood — lme4's ``logLik.merMod(object, REML=NULL)``:
        ``-devCrit(object, REML)/2`` (:meth:`_dev_crit`).

        ``REML=None`` uses the fit's own criterion (a REML fit reports the REML
        log-likelihood, an ML fit or a GLMM the ML one). The other criterion
        of an LMM comes from the fit's ``devcomp`` at θ̂, with no refit.
        ``REML=True`` for a GLMM raises lme4's error."""
        return -self._dev_crit(REML) / 2.0

    def _dev_crit(self, REML=None) -> float:
        """lme4's ``devCrit`` (lmer.R): the fit's own criterion, ``opt$fval``
        as ``devcomp`` stores it, or the other one from ``devcomp``'s
        pieces, ``lnum = log(2π pwrss)`` and ``ldW``, the sum of the log
        prior weights: ``-ldW + ldL2 + ldRX2 + nmp(1 + lnum - log(nmp))``
        for REML at an ML fit, ``-ldW + ldL2 + n(1 + lnum - log(n))`` for ML
        at a REML fit. ``ldW`` sums the weights of the rows fitted; lme4
        reads them through ``napredict``, so an ``na.exclude`` fit's NA rows
        make its value NA."""
        if REML is True and self._is_glmm():
            raise ValueError("can't compute REML deviance for a non-LMM")
        own = self.isREML()
        if REML is None or bool(REML) == own:
            return float(self._optim["fval"])
        dc = self._getme_devcomp()
        cmp, n = dc["cmp"], dc["dims"]["n"]
        lnum = c_log(2.0 * math.pi * cmp["pwrss"])
        w = self._fit_inputs.weights
        ldw = 0.0 if w is None else float(r_sum([c_log(v) for v in w.tolist()]))
        if REML:
            nmp = n - int(self.p)
            return -ldw + cmp["ldL2"] + cmp["ldRX2"] + nmp * (1.0 + lnum - c_log(nmp))
        return -ldw + cmp["ldL2"] + n * (1.0 + lnum - c_log(n))

    def _deviance_merMod(self, REML=None) -> float:
        """``deviance.merMod(object, REML)``: a GLMM's sum of squared
        deviance residuals; for a REML fit with ``REML`` unset, lme4's
        deprecation warning and the REML criterion; otherwise
        ``devCrit(object, REML = FALSE)``, whatever ``REML`` was given."""
        if self._is_glmm():
            return float(self.deviance)
        if self.isREML() and REML is None:
            warnings.warn(
                "deviance() is deprecated for REML fits; use REMLcrit for the "
                "REML criterion or deviance(.,REML=FALSE) for deviance "
                "calculated at the REML fit",
                stacklevel=3,
            )
            return self._dev_crit(True)
        return self._dev_crit(False)

    def _weights_merMod(self, type: str = "prior") -> np.ndarray:
        """``weights.merMod(object, type)``: the prior weights
        (``resp$weights``: ones when none were given; a two-column binomial
        response's trials times them) or, for ``"working"``, ``pp$Xwts^2``
        (an LMM's ``sqrt(weights)`` squared, a GLMM's X weights from its
        last PIRLS step squared), through ``napredict``: NA at the rows an
        ``na.exclude`` fit dropped."""
        type = match_arg(type, ("prior", "working"))
        if self._is_glmm():
            res = (
                np.array(self.prior_weights, dtype=float)
                if type == "prior"
                else np.square(np.asarray(self._pred.xwts, dtype=float))
            )
        else:
            w = self._fit_inputs.weights
            w = np.ones(int(self.n)) if w is None else np.array(w, dtype=float)
            res = w if type == "prior" else np.square(np.sqrt(w))
        return self._na_pad(res)

    def isREML(self) -> bool:
        """``isREML()`` — ``True`` only for a REML-fit LMM.

        A GLMM (Laplace, ML by construction) and an ML-fit LMM both return
        ``False``, matching ``lme4::isREML``."""
        return (not self._is_glmm()) and bool(self.REML)

    def isLMM(self) -> bool:
        """``isLMM()`` — ``True`` for a linear mixed model (Gaussian/identity)."""
        return not self._is_glmm()

    def isGLMM(self) -> bool:
        """``isGLMM()`` — ``True`` for a generalized LMM (Laplace path)."""
        return self._is_glmm()

    def isNLMM(self) -> bool:
        """``isNLMM()`` — always ``False``; hea has no nonlinear mixed model."""
        return False

    def isSingular(self, tol: float = 1e-4) -> bool:
        """``isSingular()`` — ``True`` if the fit sits on the boundary of the
        feasible θ region (a variance driven to ~0, or a ±1 correlation).

        Mirrors ``lme4::isSingular``: tests the θ components whose lower bound
        is 0 (the relative-Cholesky diagonal / variance entries) for ``θ <
        tol``. Off-diagonal correlation entries, whose lower bound is −∞, are
        excluded — lme4's exact rule (``theta[lower == 0] < tol``)."""
        theta = np.asarray(self.theta, dtype=float).ravel()
        for th, (lo, _hi) in zip(theta, self._theta_bounds):
            if lo is not None and lo == 0.0 and th < tol:
                return True
        return False

    _GETME_NAMES = (
        "X",
        "Z",
        "Zt",
        "y",
        "mu",
        "beta",
        "fixef",
        "theta",
        "u",
        "b",
        "Lambda",
        "Lambdat",
        "L",
        "sigma",
        "lower",
        "flist",
        "cnms",
        "Gp",
        "n",
        "N",
        "p",
        "q",
        "n_rtrms",
        "n_rfacs",
        "is_REML",
        "REML",
        "A",
        "RX",
        "RZX",
        "Tlist",
        "ST",
        "mmList",
        "Ztlist",
        "Tp",
        "offset",
        "devcomp",
        "p_i",
        "l_i",
        "q_i",
        "k",
        "m_i",
        "m",
    )

    def getME(self, name: str):
        """``getME(name)`` — extract a named piece of the fitted model
        (``lme4::getME``).

        The random-effect matrices lme4 returns as sparse ``dgCMatrix`` —
        ``Z``, ``Zt``, ``Lambda``, ``Lambdat``, ``L``, ``A`` and each entry of
        ``Ztlist`` — come back as scipy CSC arrays; the other matrices and
        vectors (``X``, ``y``, ``mu``, ``beta``/``fixef``, ``theta``, ``u``,
        ``b``, ``RX``, ``RZX``, ``mmList``, ``Tlist``, …) as ``ndarray``, and
        scalars as ``int``/``float``. A name lme4 supports and hea does not
        raises ``ValueError``."""
        re = self._re
        if name == "X":
            X = self.X
            X = np.asarray(X.to_numpy() if hasattr(X, "to_numpy") else X, dtype=float)
            return np.zeros((self.n, 0)) if X.shape == (0, 0) else X
        if name == "Z":
            return csc_array(self.Z, copy=True)
        if name == "Zt":
            return csc_array(self.Z.T)
        if name == "y":
            return np.asarray(self.y, dtype=float).ravel()
        if name == "mu":
            return np.asarray(self.fitted, dtype=float).ravel()
        if name == "beta":
            return self._beta_fitted().ravel().copy()
        if name == "fixef":
            return np.asarray(self._beta, dtype=float).ravel()
        if name == "theta":
            return np.asarray(self.theta, dtype=float).ravel()
        if name == "u":
            return np.asarray(self._u, dtype=float).ravel()
        if name == "b":
            return _lambdat_adjoint_times(self._build_Lt_sparse(self.theta), self._u)
        if name == "Lambda":
            return csc_array(self.Lambda, copy=True)
        if name == "Lambdat":
            return csc_array(self.Lambda.T)
        if name == "L":
            return csc_array(self.L)
        if name == "sigma":
            return float(self.sigma)
        if name == "lower":
            return np.array(
                [
                    (-np.inf if lo is None else float(lo))
                    for lo, _hi in self._theta_bounds
                ],
                dtype=float,
            )
        if name == "flist":
            return re.flist_levels
        if name == "cnms":
            return re.cnms
        if name == "Gp":
            return np.asarray(re.Gp, dtype=int)
        if name in ("n", "N"):
            return int(self.n)
        if name == "p":
            return int(self.p)
        if name == "q":
            return int(self.q)
        if name == "n_rtrms":
            return len(re.cnms)
        if name == "n_rfacs":
            return len(re.flist_levels)
        if name == "is_REML":
            return self.isREML()
        if name == "REML":
            return int(self.p) if self.REML else 0
        if name == "A":
            return csc_array(self.Lambda.T @ csc_array(self.Z).T)
        if name in ("RX", "RZX"):
            RX, RZX = self._getme_rx_rzx()
            return RX if name == "RX" else RZX
        if name == "Tlist":
            return [blk for _key, blk in self._bar_lambda_blocks()]
        if name == "ST":
            out_st = {}
            for key, blk in self._bar_lambda_blocks():
                d = np.diag(blk).copy()
                T = blk @ np.diag(np.where(d != 0, 1.0 / d, 0.0))  # unit-diagonal
                st = T.copy()
                np.fill_diagonal(st, d)  # S on the diagonal
                out_st[key] = st
            return out_st
        if name == "mmList":
            return [mm for _key, mm in self._bar_model_matrices()]
        if name == "Ztlist":
            out_zt = []
            Z = csc_array(self.Z)
            for _key, start, c, n_levels in self._bar_layout():
                for j in range(c):
                    cols = start + j + c * np.arange(n_levels)
                    out_zt.append(csc_array(Z[:, cols].T))
            return out_zt
        if name == "Tp":
            tp = [0]
            for _key, _start, c, _n in self._bar_layout():
                tp.append(tp[-1] + c * (c + 1) // 2)
            return np.asarray(tp, dtype=int)
        if name == "offset":
            return np.asarray(self._offset, dtype=float)
        if name == "devcomp":
            return self._getme_devcomp()
        if name == "p_i":  # fixed-effect columns per term (= bar size)
            return np.asarray([c for _k, _s, c, _n in self._bar_layout()], dtype=int)
        if name == "l_i":  # levels per term
            return np.asarray([n for _k, _s, _c, n in self._bar_layout()], dtype=int)
        if name == "q_i":  # RE coefficients per term (= c·n_levels)
            return np.asarray([c * n for _k, _s, c, n in self._bar_layout()], dtype=int)
        if name == "k":  # number of RE terms
            return len(self._re.cnms)
        if name == "m_i":  # covariance params per term (= c(c+1)/2)
            return np.asarray(
                [c * (c + 1) // 2 for _k, _s, c, _n in self._bar_layout()], dtype=int
            )
        if name == "m":  # total covariance parameters (= len θ)
            return int(np.asarray(self.theta).size)
        raise ValueError(
            f"getME(): name {name!r} not supported. Supported names: "
            f"{', '.join(self._GETME_NAMES)}."
        )

    def _bar_layout(self):
        """Per-bar ``(key, q_start, n_components, n_levels)`` from ``Gp``/``cnms``."""
        Gp = self._re.Gp
        out = []
        for k, key in enumerate(self._re.cnms):
            start, end = Gp[k], Gp[k + 1]
            cnames = self._re.cnms[key]
            c = len(cnames) if isinstance(cnames, list) else 1
            out.append((key, start, c, (end - start) // c))
        return out

    def _bar_lambda_blocks(self):
        """Per-bar relative-covariance Cholesky factor Λ_g (lower-tri ``c×c``),
        filled column-major from that bar's θ slice — lme4's ``Tlist``."""
        theta = np.asarray(self.theta, dtype=float).ravel()
        out, off = [], 0
        for key, _start, c, _n in self._bar_layout():
            blk = np.zeros((c, c))
            for j in range(c):  # column-major lower triangle
                for i in range(j, c):
                    blk[i, j] = theta[off]
                    off += 1
            out.append((key, blk))
        return out

    def _bar_model_matrices(self):
        """Per-bar raw RE model matrix (``n×c``) recovered from ``Z`` — lme4's
        ``mmList``. Each row has one nonzero per component (its level), so a
        row-wise sum over that component's level-columns recovers the design."""
        Z = csc_array(self.Z)
        out = []
        for key, start, c, n_levels in self._bar_layout():
            mm = np.empty((Z.shape[0], c))
            for j in range(c):
                cols = start + j + c * np.arange(n_levels)
                mm[:, j] = np.asarray(Z[:, cols].sum(axis=1)).ravel()
            out.append((key, mm))
        return out

    def _L_dense(self) -> np.ndarray:
        """``self.L`` as a dense lower-triangular array."""
        L = self.L
        return np.asarray(L.toarray() if hasattr(L, "toarray") else L, dtype=float)

    def _getme_rx_rzx(self):
        """``RX`` (``p×p``, ``merPredD::RX()``, the upper Cholesky factor of
        the downdated ``VtV``) and ``RZX`` (``q×p``, ``L⁻¹P(ΛᵀZᵀ)V``), as
        ``getME`` reads them off ``pp``. A GLMM's ``pp`` holds them as its
        fit left them. An LMM's ``pp`` is at the fitted θ, where the lmer
        kernel's ``updateDecomp`` rebuilds them; RX is the transpose of the
        LLT's lower triangle."""
        if self._is_glmm():
            pp = self._pred
            return (
                np.ascontiguousarray(np.asarray(pp.RX, dtype=float).T),
                np.array(pp.RZX, dtype=float),
            )
        K = getattr(self, "_lmer", None)
        if K is not None:
            K.dev(np.ascontiguousarray(self.theta, dtype=float))
            q, p = int(self.q), int(self.p)
            m = np.asarray(K.rx, dtype=float).reshape((p, p), order="F")
            rzx = np.asarray(K.rzx, dtype=float).reshape((q, p), order="F")
            return np.ascontiguousarray(np.tril(m).T), rzx
        if not hasattr(self, "_X_solve"):
            raise ValueError(
                "getME('RX'/'RZX') is currently implemented for the LMM (lmer) "
                "path only"
            )
        F, LamtUt = self._mle_factor()
        return self._rx_rzx(F, LamtUt, self._X_solve, self._XtX)

    def _merpred_parts(self):
        """``getME(., c("L", "Lambdat", "Zt", "X", "RX", "RZX"))`` and the
        square roots of the prior weights: ``pp``'s factor, ``Λᵀ``, ``Zᵀ``,
        the model matrix and the RX/RZX of :meth:`_getme_rx_rzx` (for an LMM
        the kernel's factor, which that call leaves at θ̂). An LMM fit with a
        zero prior weight has no lmer kernel; its factor is refactorized at
        θ̂ from the weighted ``Z``."""
        RX, RZX = self._getme_rx_rzx()
        Zt = csc_array(self._Z_sp.T)
        Zt.sort_indices()
        if self._is_glmm():
            pp = self._pred
            return (
                pp.chol_factor,
                pp.lambdat_sp,
                Zt,
                np.asarray(pp.X, dtype=float),
                RX,
                RZX,
                np.sqrt(np.asarray(self.prior_weights, dtype=float)),
            )
        F = self._chol_factor if self._lmer is not None else self._mle_factor()[0]
        sw = self._sqrt_w
        return (
            F,
            self._build_Lt_sparse(self.theta),
            Zt,
            self.getME("X"),
            RX,
            RZX,
            np.ones(self.n) if sw is None else np.asarray(sw, dtype=float),
        )

    def _mle_factor(self):
        """``(F, LamtUt)`` at θ̂ — lme4's ``pp$L`` and ``pp$LamtUt``:
        ``_chol_factor`` factorized on ``ΛᵀUᵀUΛ + I`` and ``LamtUt = ΛᵀUᵀ``
        (``U`` the √w-scaled Z) kept sparse. ``profile()`` and ``_ranef()``
        leave ``_chol_factor`` at other θ, so it is refactorized here."""
        Lt = self._build_Lt_sparse(self.theta)
        ZL = self._Z_sp_solve @ Lt.T
        self._chol_factor.factorize((ZL.T @ ZL + self._eye_q_sp).tocsc())
        return self._chol_factor, csc_array(ZL.T)

    @staticmethod
    def _rx_rzx(F, LamtUt, V, VtV):
        """lme4's ``updateDecomp``: ``RZX = L⁻¹P (LamtUt V)`` by CHOLMOD's
        ``P`` then ``L`` solves against ``F``, and ``RX`` the upper Cholesky
        factor of ``VᵀV − RZXᵀRZX``."""
        RZX = np.asarray(LamtUt @ np.asarray(V, dtype=float), dtype=float)
        if RZX.shape[1] > 0:
            RZX = F.solve(F.solve(RZX, system="P"), system="L")
        RX = np.linalg.cholesky(np.asarray(VtV, dtype=float) - RZX.T @ RZX).T
        return RX, RZX

    def _getme_devcomp(self) -> dict:
        """``devcomp``: the ``cmp`` and ``dims`` vectors ``mkMerMod``
        (utilities.R) stores, read off ``pp`` and ``resp`` as the fit left
        them at θ̂ (an LMM's lmer kernel is evaluated there; a GLMM's
        predictor and response modules hold their last evaluation). An LMM
        fit with a zero prior weight has no lmer kernel: its ``ldL2``,
        ``ldRX2``, ``wrss`` and ``ussq`` come from the fitted factor, ``u``
        and the weighted residuals. Entries lme4 leaves NA are NaN; a
        GLMM's ``dims`` carry ``nAGQ`` and ``compDev`` and its ``cmp``
        ``tolPwrss``, which an LMM's ``rho`` lacks."""
        n, p, q = int(self.n), int(self.p), int(self.q)
        glmm = self._is_glmm()
        use_sc = not (glmm and _has_no_scale(self.family))
        reml = not glmm and bool(self.REML)
        fval = float(self._optim["fval"])
        drsum = math.nan
        K = None if glmm else getattr(self, "_lmer", None)
        if glmm:
            pp, resp = self._pred, self._resp
            ldL2, ldRX2 = float(pp.ldl2), float(pp.ldrx2)
            wrss, ussq = float(resp.wrss), float(pp.sqr_l(1.0))
            drsum = float(resp.deviance())
        elif K is not None:
            K.dev(np.ascontiguousarray(self.theta, dtype=float))
            ldL2, ldRX2 = float(K.ldl2), float(K.ldrx2)
            wrss, ussq = float(K.wrss), float(K.sqrl)
        else:
            ldL2 = 2.0 * float(np.log(np.abs(self.L.diagonal())).sum())
            RX, _ = self._getme_rx_rzx()
            ldRX2 = 2.0 * float(np.log(np.abs(np.diag(RX))).sum())
            ussq = float(self._u @ self._u)
            sw = getattr(self, "_sqrt_w", None)
            rr = self.residuals if sw is None else sw * self.residuals
            wrss = float(rr @ rr)
        pwrss = wrss + ussq
        sigma_ml = pwrss / n
        cmp = {
            "ldL2": ldL2,
            "ldRX2": ldRX2,
            "wrss": wrss,
            "ussq": ussq,
            "pwrss": pwrss,
            "drsum": drsum,
            "REML": fval if reml else math.nan,
            "dev": math.nan if reml else fval,
            "sigmaML": math.sqrt(sigma_ml) if use_sc else math.nan,
            "sigmaREML": math.nan if glmm else math.sqrt(sigma_ml * (n / (n - p))),
        }
        dims = {
            "N": n,
            "n": n,
            "p": p,
            "nmp": n - p,
            "q": q,
            "nth": int(np.asarray(self.theta).size),
        }
        if glmm:
            cmp["tolPwrss"] = float(self._fit_inputs.tol_pwrss)
            dims["nAGQ"] = int(self._fit_inputs.nAGQ)
            dims["compDev"] = int(self._fit_inputs.comp_dev)
        dims.update(
            useSc=int(use_sc),
            reTrms=len(self._re.cnms),
            spFe=0,
            REML=p if reml else 0,
            GLMM=int(glmm),
            NLMM=0,
        )
        return {"cmp": cmp, "dims": dims}

    def VarCorr(self) -> VarCorr:
        """``VarCorr()`` — the estimated random-effect (co)variances
        (``lme4::VarCorr.merMod``).

        Returns a :class:`VarCorr` object: per grouping-factor bar a covariance
        matrix ``σ²·Λ_gΛ_gᵀ`` with standard-deviation and correlation views,
        plus the residual SD ``sc``. Printing reproduces lme4's
        Groups / Name / Std.Dev. / Corr layout."""
        return VarCorr(self)

    def coef(self) -> dict[str, pl.DataFrame]:
        """``coef()`` — lme4's ``coef.merMod`` (``coefMer``): per grouping
        factor, the fixed effects at every level plus that factor's BLUPs.

        Returns one polars DataFrame per grouping factor (a level-label
        column named for the factor, then one column per coefficient). The
        columns are the names any factor's random effects have and the fixed
        effects lack, in order of appearance and zero before the BLUPs, then
        the fixed effects; every factor's frame has all of them. Each of the
        factor's random-effect columns adds its BLUPs to the column of that
        name; a name two of its terms share adds the first one twice, as
        ``refi[, nm]`` does in R."""
        fixef_names = list(self.column_names)
        fef = dict(zip(fixef_names, np.asarray(self._beta, dtype=float).ravel()))
        frames = self._ranef_frames()
        missnames: list[str] = []
        for _f, _levels, names, _b, _tt in frames:
            for nm in names:
                if nm not in fef and nm not in missnames:
                    missnames.append(nm)
        fef_names = missnames + fixef_names
        fef_vals = {nm: 0.0 for nm in missnames} | fef
        out: dict[str, pl.DataFrame] = {}
        for f, levels, names, b, _tt in frames:
            n_levels = len(levels)
            cols = {nm: np.full(n_levels, fef_vals[nm]) for nm in fef_names}
            for nm in names:
                cols[nm] = cols[nm] + b[:, names.index(nm)]
            data: dict[str, list] = {f: list(levels)}
            for nm in fef_names:
                data[nm] = cols[nm].tolist()
            out[f] = pl.DataFrame(data)
        return out

    def getData(self) -> pl.DataFrame:
        """``getData()`` — the data frame the model was fit to (``model.data``)."""
        return self.data

    def _na_pad(self, arr):
        """``na.action='na.exclude'`` (R's ``napredict`` / ``naresid``): re-insert
        NA at the rows dropped for missing data so the ``fitted()`` /
        ``residuals()`` generics return the full model-frame length. A no-op for
        an ``na.omit`` fit (no recorded mask)."""
        nm = getattr(self, "_na_exclude_mask", None)
        if nm is None:
            return arr
        arr = np.asarray(arr, dtype=float).ravel()
        out = np.full(nm.shape[0], NA_REAL)
        out[~nm] = arr
        return out

    def refit(self, newresp=None) -> gmm:
        """``refit()`` — refit this model, optionally to a new response vector
        (thin wrapper over :func:`hea.R.model_generics.refit`)."""
        from ..R.model_generics import refit as _refit

        return _refit(self, newresp)

    def refitML(self) -> gmm:
        """``refitML()`` — an ML-fit copy of a REML LMM (a no-op for an ML fit
        or any GLMM); thin wrapper over
        :func:`hea.R.model_generics.refitML`."""
        from ..R.model_generics import refitML as _refitML

        return _refitML(self)

    def extractAIC(self, scale: float = 0.0, k: float = 2.0) -> tuple[int, float]:
        """``extractAIC()`` — ``(edf, AIC)`` where ``edf`` is the number of
        estimated parameters and ``AIC = -2·logLik + k·edf`` on the fit's own
        criterion (REML for a REML fit), matching ``extractAIC.merMod``."""
        edf = int(self.npar)
        return (edf, float(-2.0 * self.logLik() + k * edf))

    def rePCA(self) -> PrcompList:
        """``rePCA()`` — lme4's ``rePCA.merMod``: for each grouping factor,
        ``svd(bdiag(Tlist[same factor]), nv = 0)`` of its terms' relative
        Cholesky factors, as a ``prcomp`` with ``sdev`` the singular values
        and ``rotation`` the left singular vectors. A near-zero ``sdev``
        flags a degenerate random-effects term."""
        from scipy.linalg import block_diag

        re = self._re
        names = [re.flist_names[a] for a in re.assign]
        blocks = [blk for _key, blk in self._bar_lambda_blocks()]
        out = PrcompList()
        for nm in dict.fromkeys(names):
            bd = block_diag(*[b for n, b in zip(names, blocks) if n == nm])
            sv = r_svd(bd, nv=0)
            out[nm] = Prcomp(sv["d"], sv["u"])
        return out

    def _hat_factors(self):
        """``hatvalues.merMod``'s right factors of the hat matrix: ``CL =
        solve(L, solve(L, Lambdat %*% Zt %*% sqrtW, "P"), "L")`` (CHOLMOD's
        ``ssmult``, a column scaling and two ``spsolve``s) and ``CR =
        solve(t(RX), t(X) %*% sqrtW - crossprod(RZX, CL))`` (``sdmult``, then
        Matrix's ``dgeMatrix`` solve). Returns ``CL`` sparse and ``CR``
        dense."""
        F, Lt, Zt, X, RX, RZX, sw = self._merpred_parts()
        T = _rfma_csr_spgemm(Zt.T, Lt.T)
        T.data = T.data * np.repeat(sw, np.diff(T.indptr))
        T = csc_array(T.T)
        P1 = csc_array(T[F.P])
        P1.sort_indices()
        CL = F.spsolve(P1, "L")
        X1 = X.T * sw[None, :]
        X2 = _rfma_csr_dense(csr_array(CL.T), RZX).T
        CR = r_matrix_solve(RX.T, X1 - X2)
        return CL, CR

    def hatvalues(self, fullHatMatrix: bool = False):
        """``hatvalues()`` — lme4's ``hatvalues.merMod``: the diagonal of the
        mixed-model hat matrix, ``colSums(CR^2) + colSums(CL^2)`` with the
        factors of :meth:`_hat_factors`, or with ``fullHatMatrix=True`` the
        ``n×n`` matrix ``crossprod(CL) + crossprod(CR)``. A GLMM warns, as R
        does, that the hat matrix may not make sense for it. An
        ``na.exclude`` fit pads the diagonal back with NA (``napredict``)."""
        if self._is_glmm():
            warnings.warn("the hat matrix may not make sense for GLMMs", stacklevel=2)
        CL, CR = self._hat_factors()
        if fullHatMatrix:
            from .._rblas import dsyrk

            H = _chm_crossprod(CL)[0]
            if CR.shape[0]:
                H = H + np.triu(np.asarray(dsyrk(1.0, np.asfortranarray(CR), trans=1)))
            lo = np.tril_indices(H.shape[0], -1)
            H[lo] = H.T[lo]
            return H
        CL2 = CL.copy()
        CL2.data = CL2.data * CL2.data
        return self._na_pad(_dense_colsums(CR * CR) + _csparse_colsums(CL2))

    def cooks_distance(self) -> np.ndarray:
        """``cooks.distance()`` — lme4's ``cooks.distance.merMod``:
        ``(res/(1 - hat))^2 * hat/(sigma^2 * p)`` with the Pearson residuals,
        :meth:`hatvalues` and ``p = rankMatrix(X)``; infinite values NaN."""
        hat = np.asarray(self.hatvalues(), dtype=float)
        p = _rank_matrix_tolnorm2(self._merpred_parts()[3])
        res = self._na_pad(self.residuals_of("pearson"))
        dispersion = self.sigma * self.sigma
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            x = res / (1.0 - hat)
            out = x * x * hat / (dispersion * p)
        out[np.isinf(out)] = np.nan
        return out

    def _sqrt_one_minus_hat(self) -> np.ndarray:
        """``sqrt(1 - hatvalues(model))`` with R's ``sqrt`` warning when a
        leverage above 1 gives NaN."""
        hat = np.asarray(self.hatvalues(), dtype=float)
        with np.errstate(invalid="ignore"):
            root = np.sqrt(1.0 - hat)
        if np.any(np.isnan(root) & ~np.isnan(hat)):
            warnings.warn("NaNs produced", RuntimeWarning, stacklevel=3)
        return root

    def rstandard(self, type: str = "pearson") -> np.ndarray:
        """``rstandard()`` — lme4's ``rstandard.glmerMod``: the Pearson or
        deviance residuals over ``sigma * sqrt(1 - hat)``, infinite values
        NaN. lme4 has no method for an LMM, and R stops there."""
        if not self._is_glmm():
            raise TypeError(
                "no applicable method for 'rstandard' applied to an object of "
                "class \"c('lmerMod', 'merMod')\""
            )
        type = match_arg(type, ("pearson", "deviance"))
        res = self._na_pad(self.residuals_of(type))
        with np.errstate(divide="ignore", invalid="ignore"):
            res = res / (self.sigma * self._sqrt_one_minus_hat())
        res[np.isinf(res)] = np.nan
        return res

    def rstudent(self) -> np.ndarray:
        """``rstudent()`` — for an LMM lme4's ``rstudent.merMod``: ``sign(r)
        * sqrt(r^2 + (hat * pr^2)/(1 - hat))`` over σ̂, with ``r`` the
        deviance and ``pr`` the Pearson residuals, infinite values NaN. For a
        GLMM ``rstudent.glmerMod``: :meth:`rstandard` when the family has a
        scale, else the Pearson residuals over ``sigma * sqrt(1 - hat)``."""
        if self._is_glmm():
            if not _has_no_scale(self.family):
                return self.rstandard("pearson")
            pr = self._na_pad(self.residuals_of("pearson"))
            with np.errstate(divide="ignore", invalid="ignore"):
                return pr / (self.sigma * self._sqrt_one_minus_hat())
        r = self._na_pad(self.residuals_of("deviance"))
        hat = np.asarray(self.hatvalues(), dtype=float)
        pr = self._na_pad(self.residuals_of("pearson"))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            arg = r * r + (hat * (pr * pr)) / (1.0 - hat)
            root = np.sqrt(arg)
            r = np.sign(r) * root
        if np.any(np.isnan(root) & ~np.isnan(arg)):
            warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
        r[np.isinf(r)] = np.nan
        return _ieee_div(r, self.sigma)

    def influence(
        self, groups=None, do_coef: bool = True, maxfun: int = 1000
    ) -> Influence:
        """``influence()`` — case/group-deletion influence (lme4's
        ``influence.merMod``). ``groups=None`` deletes each observation in turn;
        ``groups="<factor>"`` deletes each level of that grouping factor. Each
        reduced model is refit as lme4's ``update(model, subset=, start=,
        control=)`` does: same formula, family, REML flag, contrasts, prior
        weights and offset on the remaining rows, started from this fit's θ̂
        (and β̂ for a GLMM with ``nAGQ > 0``), under the default optimizer
        with ``optCtrl = list(maxfun = maxfun)`` — which lme4's ``nloptwrap``
        passes to nloptr, where it is not an option and is ignored, so it
        caps only a GLMM's refits. Returns an :class:`Influence` whose
        ``.dfbeta()`` / ``.dfbetas()`` / ``.cooks_distance()`` give the
        deletion diagnostics."""
        data = self.data
        if groups is None:
            labels = [str(i) for i in range(self.n)]
            masks = [np.arange(self.n) != i for i in range(self.n)]
        else:
            col = data[groups].to_numpy()
            levels = list(dict.fromkeys(col.tolist()))
            labels = [str(lev) for lev in levels]
            masks = [col != lev for lev in levels]
        cols = list(self.column_names)
        start: dict = {"theta": np.asarray(self.theta, dtype=float).copy()}
        control = None
        if self._is_glmm():
            control = {"optCtrl": {"maxfun": int(maxfun)}}
            if self._nAGQ > 0:
                start["fixef"] = self._beta_fitted().ravel().copy()
        w, off = self._weights_arg, self._offset_arg
        fixef_sub, vcov_sub = [], []
        for mask in masks:
            sub = data.filter(pl.Series(mask))
            mm = gmm(
                self.formula,
                sub,
                family=self.family,
                REML=self.REML,
                weights=None if w is None else w[mask],
                offset=None if off is None else off[mask],
                contrasts=self._contrasts_arg,
                start=start,
                control=control,
            )
            sub_map = {c: float(mm.bhat[c][0]) for c in mm.bhat.columns}
            fixef_sub.append([sub_map.get(c, np.nan) for c in cols])
            vcov_sub.append(np.asarray(mm._vcov_beta_arr))
        return Influence(
            cols,
            np.asarray(self._beta, dtype=float).ravel(),
            np.asarray(self._vcov_beta_arr),
            np.asarray(fixef_sub),
            vcov_sub,
            labels,
        )

    def _pooled_std_blups(self) -> np.ndarray:
        """All BLUPs concatenated, each component scaled by its model SD."""
        out = []
        for key, _levels, _cnames, b_mat in self._ranef():
            sds = self.sd_re[key]
            for j, sd in enumerate(sds):
                if sd > 0:
                    out.append(b_mat[:, j] / float(sd))
        if not out:
            return np.array([])
        return np.concatenate(out)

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
        y = np.asarray(self.y, dtype=float)
        yhat = np.asarray(self.fitted, dtype=float)
        ax.scatter(yhat, y, facecolor=facecolor, edgecolor=edgecolor)
        lo = float(min(y.min(), yhat.min()))
        hi = float(max(y.max(), yhat.max()))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--")
        _label_top_n(ax, yhat, y, scores=self.residuals, n=label_n)
        ax.set_xlabel("Fitted")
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
        yhat = np.asarray(self.fitted, dtype=float)
        r = np.asarray(self.residuals, dtype=float)
        ax.scatter(yhat, r, facecolor=facecolor, edgecolor=edgecolor)
        ax.axhline(0, color="black", linestyle="--")
        if smooth:
            xs, ys = _lowess(yhat, r)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, yhat, r, scores=r, n=label_n)
        ax.set_xlabel("Fitted")
        ax.set_ylabel("Residuals")
        ax.set_title("Residuals vs. Fitted Plot")
        return ax

    def plot_qq(self, ax=None, figsize=None, label_n=3):
        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        _qq_plot(ax, self.scaled_residuals, label_n=label_n)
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
        yhat = np.asarray(self.fitted, dtype=float)
        s = np.sqrt(np.abs(self.scaled_residuals))
        ax.scatter(yhat, s, facecolor=facecolor, edgecolor=edgecolor)
        if smooth:
            xs, ys = _lowess(yhat, s)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, yhat, s, scores=self.scaled_residuals, n=label_n)
        ax.set_xlabel("Fitted")
        ax.set_ylabel(r"$\sqrt{|\mathrm{Std.\ Residuals}|}$")
        ax.set_title("Scale-Location")
        return ax

    def plot_design(self, *, figsize=None, cmap: str = "BuPu", gamma: float = 0.5):
        """4-panel design-matrix diagnostic (Bates lme4 book Figs 2.3 + 2.4).

        Layout::

            AAA      A = Z'   — transpose of the random-effects design
            BCD      B = Λ    — relative covariance factor
                     C = Z'Z  — cross-product matrix
                     D = L    — sparse Cholesky factor of Λ′Z′ZΛ + I

        Renders each matrix's magnitudes (not just sparsity) with a
        cyan-purple sequential palette and a γ < 1 power norm — matches
        the lattice ``Matrix::image()`` look used in the lme4 book, where
        off-diagonal small values (e.g. plate-sample crossings in Z'Z)
        stay visible alongside the much larger diagonal counts.

        Parameters
        ----------
        cmap
            Sequential matplotlib colormap name. Default ``"BuPu"`` is
            the Brewer Blue-Purple ramp; ``"PuBu"`` / ``"Blues"`` are
            close alternatives.
        gamma
            Exponent for :class:`matplotlib.colors.PowerNorm` — values
            below 1 compress the high end so low non-zeros remain
            visible against a much larger diagonal. Set ``gamma=1`` for
            a linear scale, or pass a larger ``cmap`` if you want a
            stark binary look.
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import PowerNorm

        Z = csc_array(self.Z)
        ZtZ = Z.T @ Z

        if figsize is None:
            # Bottom row is q×q each; top row spans three columns wide.
            # 10×7 looks good for q in the 6..50 range Bates uses.
            figsize = (10, 7)

        fig = plt.figure(figsize=figsize)
        axd = fig.subplot_mosaic(
            """
            AAA
            BCD
            """,
            gridspec_kw={"height_ratios": [1, 2]},
        )

        def _show(ax, M, *, aspect=None):
            M = M.toarray() if hasattr(M, "toarray") else M
            vmax = float(np.abs(M).max() or 1.0)
            norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
            kwargs = {"cmap": cmap, "interpolation": "nearest", "norm": norm}
            if aspect is not None:
                kwargs["aspect"] = aspect
            ax.imshow(M, **kwargs)

        _show(axd["A"], Z.T, aspect="auto")
        axd["A"].set_ylabel("random-effect")
        axd["A"].set_xlabel("Z'")

        _show(axd["B"], self.Lambda)
        axd["B"].set_xlabel("Λ")

        _show(axd["C"], ZtZ)
        axd["C"].set_xlabel("Z'Z")

        _show(axd["D"], self.L)
        axd["D"].set_xlabel("L")

        fig.tight_layout()
        return fig

    def plot_qq_ranef(
        self,
        figsize=None,
        *,
        level: float = 0.95,
        strip: bool = True,
    ):
        """qqmath of BLUPs with conditional-variance bars (Bates Fig. 1.12).

        Pythonic ``qqmath(ranef(., condVar=TRUE), strip=...)``. BLUPs on the
        x-axis at y = Φ⁻¹((i−0.5)/n) (Hazen plotting position, matches
        lme4); horizontal bars of half-width Φ⁻¹((1+level)/2)·SE (default
        95%); vertical line at x=0. ``strip=False`` suppresses per-panel
        titles.
        """
        z = float(_nmath.qnorm5(0.5 + level / 2))
        panels = []
        for (key, _levels, cnames, b_mat), se_mat in zip(
            self._ranef(), self._ranef_se()
        ):
            for j, cname in enumerate(cnames):
                panels.append((f"{key}: {cname}", b_mat[:, j], se_mat[:, j]))
        n_panels = len(panels)
        if figsize is None:
            figsize = (3.2 * n_panels, 3.0)
        fig, axes = plt.subplots(1, n_panels, figsize=figsize, squeeze=False)
        axes = axes.ravel()
        for ax, (title, b, se) in zip(axes, panels):
            order = np.argsort(b)
            b_s = b[order]
            se_s = se[order]
            n = len(b_s)
            q = _nmath.qnorm5_vec((np.arange(1, n + 1) - 0.5) / n)
            ax.grid(True, color="lightgray", linewidth=0.4)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.errorbar(
                b_s,
                q,
                xerr=z * se_s,
                fmt="o",
                color="black",
                ecolor="black",
                markersize=3,
                linewidth=0.8,
                capsize=0,
            )
            ax.set_ylabel("Standard normal quantiles")
            ax.set_title(title if strip else "")
        fig.tight_layout()
        return fig

    def plot_ranef(
        self,
        figsize=None,
        *,
        level: float = 0.95,
        strip: bool = True,
        layout: str | tuple[int, int] = "horizontal",
        aspect: float | None = None,
        which: str | list[str] | None = None,
    ):
        """Caterpillar plot — BLUP ± Φ⁻¹((1+level)/2)·SE per level, sorted.

        Pythonic ``dotplot(ranef(., condVar=TRUE))``: defaults to 95%
        prediction intervals to match lme4. ``strip=False`` suppresses
        per-panel titles (Bates Fig. 1.5 convention).

        Parameters
        ----------
        layout : {"horizontal", "vertical"} or ``(nrow, ncol)``
            Panel arrangement. ``"horizontal"`` (default) lays panels in
            a single row — lme4-book convention. ``"vertical"`` stacks
            them in a single column. Pass an explicit ``(nrow, ncol)``
            tuple for a grid; ``nrow * ncol`` must hold every panel.
        aspect : float, optional
            Width-to-height ratio of each subplot in inches. When set,
            ``figsize`` is derived from it together with ``layout`` and
            the largest panel's level count. Ignored when ``figsize`` is
            passed explicitly.
        which : str or list of str, optional
            Restrict the figure to a subset of ranef panels. Accepts:

            * A term key (e.g. ``"Subject"``) — pulls every panel for
              that grouping factor (both the intercept and any slope
              columns of a vector bar).
            * A full panel title (e.g. ``"Subject: Days"``) — picks
              exactly one panel.
            * A list mixing the two forms.

            ``None`` (default) plots every panel.
        """
        z = float(_nmath.qnorm5(0.5 + level / 2))
        panels = []
        for (key, levels, cnames, b_mat), se_mat in zip(
            self._ranef(), self._ranef_se()
        ):
            for j, cname in enumerate(cnames):
                panels.append(
                    (f"{key}: {cname}", b_mat[:, j], se_mat[:, j], levels, key)
                )

        if which is not None:
            wanted = {which} if isinstance(which, str) else set(which)
            filtered = [p for p in panels if p[0] in wanted or p[4] in wanted]
            if not filtered:
                available = sorted({p[0] for p in panels}) + sorted(
                    {p[4] for p in panels}
                )
                raise KeyError(
                    f"plot_ranef(which={which!r}): no matching panel. "
                    f"Available term keys / panel titles: {available!r}."
                )
            panels = filtered

        n_panels = len(panels)

        if isinstance(layout, tuple):
            if len(layout) != 2 or not all(
                isinstance(x, int) and x > 0 for x in layout
            ):
                raise TypeError(
                    f"layout: tuple must be (nrow, ncol) of positive ints; got {layout!r}."
                )
            nrow, ncol = layout
            if nrow * ncol < n_panels:
                raise ValueError(
                    f"layout={layout!r}: holds {nrow * ncol} cells but the "
                    f"model has {n_panels} ranef panels."
                )
        elif layout == "horizontal":
            nrow, ncol = 1, n_panels
        elif layout == "vertical":
            nrow, ncol = n_panels, 1
        else:
            raise ValueError(
                f"layout: expected 'horizontal', 'vertical', or (nrow, ncol); got {layout!r}."
            )

        max_levels = max(len(p[3]) for p in panels)
        if figsize is None:
            subplot_h = max(2.5, min(0.18 * max_levels, 12.0))
            subplot_w = aspect * subplot_h if aspect is not None else 3.2
            figsize = (subplot_w * ncol, subplot_h * nrow)

        fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
        axes_flat = axes.ravel()
        for ax, (title, b, se, levels, _key) in zip(axes_flat, panels):
            order = np.argsort(b)
            b_sorted = b[order]
            se_sorted = se[order]
            labels_sorted = [str(levels[i]) for i in order]
            n = len(b)
            y_pos = np.arange(n)
            for y in y_pos:
                ax.axhline(y, color="lightgray", linewidth=0.4, zorder=0)
            ax.errorbar(
                b_sorted,
                y_pos,
                xerr=z * se_sorted,
                fmt="o",
                color="black",
                ecolor="black",
                markersize=3,
                capsize=0,
                linewidth=0.8,
            )
            ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
            ax.set_yticks(y_pos)
            if n <= 30:
                ax.set_yticklabels(labels_sorted, fontsize=7)
            else:
                ax.set_yticklabels([])
            ax.set_xlabel("Random Effect")
            ax.set_title(title if strip else "")
        for ax in axes_flat[n_panels:]:
            ax.set_visible(False)
        fig.tight_layout()
        return fig

    def plot(self, figsize=None, smooth=True, label_n=3):
        """4-panel diagnostic: Residuals, Q-Q residuals, Scale-Location, Q-Q BLUPs."""
        if figsize is None:
            figsize = (10, 8)
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        self.plot_residuals(ax=axes[0, 0], smooth=smooth, label_n=label_n)
        self.plot_qq(ax=axes[0, 1], label_n=label_n)
        self.plot_scale_location(ax=axes[1, 0], smooth=smooth, label_n=label_n)
        pooled = self._pooled_std_blups()
        if len(pooled) >= 4:
            _qq_plot(
                axes[1, 1],
                pooled,
                label_n=label_n,
                ylabel="Standardized BLUPs (pooled)",
                title="Random-Effects Q-Q",
            )
        else:
            axes[1, 1].set_title("Random-Effects Q-Q (n too small)")
        fig.tight_layout()
        return fig


def _r_log(x):
    """R's ``log``: ``log(0)`` is ``-Inf`` and a negative value ``NaN``,
    neither one a warning (numpy warns on both)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x)


def _resolve_transform(t):
    """Map a ``transform=`` argument to a (forward-fn, title-format) pair."""
    if t is None:
        return (lambda x: np.asarray(x)), "{}"
    if callable(t):
        return t, "{}"
    if t == "log":
        return _r_log, "log({})"
    if t in ("square", "sq"):
        return np.square, "{}²"
    raise ValueError(f"unknown transform {t!r}; use 'log', 'square', or a callable")


def _lower_pairs(nc: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column indices of the strict lower triangle of an
    ``nc x nc`` matrix, column by column — the order of a ``Covariance.us``
    bar's correlations."""
    ii = [i for j in range(nc) for i in range(j + 1, nc)]
    jj = [j for j in range(nc) for _ in range(j + 1, nc)]
    return np.array(ii, dtype=int), np.array(jj, dtype=int)


def _semichol(x: np.ndarray) -> np.ndarray:
    """lme4's ``semichol``: ``chol(x)`` when it succeeds; otherwise, from
    ``eigen(t(x), symmetric = TRUE)``, an error unless the smallest
    eigenvalue is at least ``-tol`` times the largest (``tol = 256 *
    .Machine$double.neg.eps``), the negative eigenvalues set to zero, and
    ``qr.R(qr(sqrt(values) * t(vectors)))``."""
    try:
        return r_chol(x)
    except ValueError:
        pass
    vals, vecs = r_eigen_sym(np.ascontiguousarray(x.T))
    lo, hi = float(np.min(vals)), float(np.max(vals))
    tol = 256 * 2.0**-53
    if not (hi >= 0 and lo >= -tol * hi):
        raise ValueError("'x' is not positive semidefinite")
    if lo < 0:
        vals = np.where(vals < 0, 0.0, vals)
    return r_qr_R(r_qr(np.sqrt(vals)[:, None] * vecs.T))


def _set_vc_us(vcomp: np.ndarray, ccomp: np.ndarray, nc: int) -> np.ndarray:
    """lme4's ``setVC`` for ``Covariance.us``: the par (θ) of the bar whose
    standard deviations are ``vcomp`` and correlations ``ccomp`` (lower
    triangle, column by column). One column is ``vcomp`` itself; otherwise
    the correlations fill the upper triangle of a unit-diagonal ``S`` row by
    row, and the par is the upper triangle, row by row, of ``semichol(S)``
    with column ``j`` scaled by ``vcomp[j]``."""
    vcomp = np.asarray(vcomp, dtype=float)
    if nc <= 1:
        return vcomp.copy()
    S = np.eye(nc)
    k = 0
    for r in range(nc - 1):
        for c in range(r + 1, nc):
            S[r, c] = ccomp[k]
            k += 1
    M = _semichol(S) * vcomp[None, :]
    return np.array([M[r, c] for r in range(nc) for c in range(r, nc)], dtype=float)


def _get_which(which, nvp: int, nptot: int, parnames: list, verbose: int = 0) -> list:
    """lme4's ``get.which``: the 0-based indices of the selected parameters
    — all for ``None``; for names (any string in ``which`` makes them all
    names, as ``c()`` would), the ``nvp`` variance parameters for
    ``"theta_"``, the rest for ``"beta_"`` and the named parameters, in
    order (with ``verbose`` a message of ``which`` and the 1-based
    selection, deparsed; a warning when nothing matches); indices as
    given."""
    if which is None:
        return list(range(nptot))
    wl = [which] if isinstance(which, (str, int, np.integer)) else list(which)
    if any(isinstance(w, str) for w in wl):
        wh = [w if isinstance(w, str) else r_as_character_double(float(w)) for w in wl]
        dep = _deparse_vector([r_deparse_scalar(w) for w in wh])
        wi: list = []
        if "theta_" in wh:
            wi = list(range(nvp))
            wh = [w for w in wh if w != "theta_"]
        if "beta_" in wh and nptot > nvp:
            wi += list(range(nvp, nptot))
            wh = [w for w in wh if w != "beta_"]
        named = [k for k, nm in enumerate(parnames) if nm in wh]
        if named:
            wi = sorted(set(wi) | set(named))
        if verbose:
            message(
                f"From original which = {dep}: new which <- "
                f"{_deparse_int_vector([k + 1 for k in wi])}"
            )
        if not wi:
            warnings.warn(f"Nothing selected by 'which={dep}'", stacklevel=3)
        return wi
    return [int(w) for w in wl]


def _deparse_vector(items: list) -> str:
    """``deparse(x, nlines = 1)`` of an atomic vector from its elements'
    deparsed text: the one element alone, else the first line of
    ``c(...)`` at deparse's cutoff of 60."""
    if len(items) == 1:
        return items[0]
    return r_dput_call("c", [(None, t) for t in items])[0]


def _deparse_int_vector(v: list) -> str:
    """``deparse(x, nlines = 1)`` of an integer vector: ``integer(0)``;
    ``5L``; ``a:b`` for an increasing run of two or more; else the
    ``L``-suffixed elements in ``c(...)``."""
    if not v:
        return "integer(0)"
    if len(v) == 1:
        return f"{v[0]}L"
    if all(b - a == 1 for a, b in itertools.pairwise(v)):
        return f"{v[0]}:{v[-1]}"
    return _deparse_vector([f"{k}L" for k in v])


def _format_perc(probs, digits: int = 3) -> list:
    """``stats:::format.perc``, which lme4 copies: ``paste(format(100 *
    probs, trim = TRUE, scientific = FALSE, digits = digits), "%")``."""
    xs = 100 * np.asarray(probs, dtype=float)
    return [s + " %" for s in r_format_num(xs, digits=digits, trim=True, scipen=100)]


def _ci_frame(rows: list, labels: list) -> pl.DataFrame:
    """A confidence-interval table from ``(parameter, lower, upper)`` rows,
    the bound columns named ``labels``."""
    lo, hi = labels
    return pl.DataFrame(
        {
            "parameter": [r[0] for r in rows],
            lo: [float(r[1]) for r in rows],
            hi: [float(r[2]) for r in rows],
        },
        schema={"parameter": pl.String, lo: pl.Float64, hi: pl.Float64},
    )


def _ci_rows(citab: pl.DataFrame, parm) -> pl.DataFrame:
    """``citab[parm, , drop = FALSE]``: the rows at 0-based positions or
    with the given names, in the order given."""
    names = citab["parameter"].to_list()
    items = [parm] if isinstance(parm, (str, int, np.integer)) else list(parm)
    idx = []
    for w in items:
        k = names.index(w) if isinstance(w, str) and w in names else w
        if isinstance(k, str) or not 0 <= int(k) < len(names):
            raise IndexError("subscript out of bounds")
        idx.append(int(k))
    return citab[idx]


def _r_sign(x: float) -> float:
    """R's ``sign``: -1, 0 or 1, and NaN for NaN."""
    if math.isnan(x):
        return x
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0


def _r_order(x) -> list:
    """R's ``order`` of one numeric vector: ascending, ties in their
    original order, NA last."""
    return [int(i) for i in np.argsort(np.asarray(x, dtype=float), kind="stable")]


def _r_unique_rows(rows: list) -> list:
    """R's ``unique`` of a numeric matrix's rows: a row is a duplicate when
    its ``paste(x, collapse = "\\r")`` (``as.character``, 15 significant
    digits) equals an earlier row's; the first of each is kept."""
    seen: set = set()
    out = []
    for row in rows:
        key = "\r".join(
            "NA" if math.isnan(v) else r_as_character_double(float(v)) for v in row
        )
        if key not in seen:
            seen.add(key)
            out.append(np.asarray(row, dtype=float))
    return out


def _all_equal_scalar(target: float, current: float, tolerance: float) -> bool:
    """``isTRUE(all.equal(target, current, tolerance))`` for two numbers:
    equal (or both NA), or the absolute difference divided by ``|target|``
    (left absolute when ``|target|`` is not finite or at most
    ``tolerance``) is at most ``tolerance``."""
    if math.isnan(target) or math.isnan(current):
        return math.isnan(target) and math.isnan(current)
    if target == current:
        return True
    xy = abs(target - current)
    xn = abs(target)
    if math.isfinite(xn) and xn > tolerance:
        xy = xy / xn
    return not (math.isnan(xy) or xy > tolerance)


def _thpr_splines(data: dict) -> tuple[dict, dict]:
    """``interpSpline(.zeta ~ <par>, na.action = na.omit)`` and its
    ``backSpline`` for each profiled parameter's rows, the error in place
    of the backward spline (with lme4's warning) when either fails."""
    forward: dict = {}
    backward: dict = {}
    for name, df in data.items():
        fwd = None
        try:
            fwd = interp_spline(
                df[name].to_numpy(), df["zeta"].to_numpy(), na_omit=True
            )
            bak = back_spline(fwd)
        except Exception as e:  # noqa: BLE001 - tryCatch(error = function(e) e)
            bak = e
            warnings.warn(f"non-monotonic profile for {name}", stacklevel=3)
        forward[name], backward[name] = fwd, bak
    return forward, backward


def _norm_inter(t: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Port of ``boot:::norm.inter`` — interpolated order statistics."""
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    R = t.size
    alpha = np.atleast_1d(np.asarray(alpha, float))
    tstar = np.sort(t)  # ascending; R's tstar[j] is tstar[j-1] here (0-indexed)
    rk = (R + 1) * alpha
    k = np.trunc(rk).astype(int)
    out = np.empty_like(alpha)
    for i in range(alpha.size):
        ki = int(k[i])
        if ki == rk[i]:  # exact order statistic
            out[i] = tstar[ki - 1]
        elif ki == 0:  # below the first order statistic
            out[i] = tstar[0]
        elif ki >= R:  # at/above the last
            out[i] = tstar[R - 1]
        else:
            t1 = _nmath.qnorm5(float(alpha[i]))
            t2 = _nmath.qnorm5(ki / (R + 1))
            t3 = _nmath.qnorm5((ki + 1) / (R + 1))
            tk, tk1 = tstar[ki - 1], tstar[ki]
            out[i] = tk + (t1 - t2) / (t3 - t2) * (tk1 - tk)
    return out


def _boot_ci_one(
    t0: float, t_col: np.ndarray, conf: float, kind: str
) -> tuple[float, float]:
    """One parameter's bootstrap CI: a port of ``boot::boot.ci`` for the three
    types ``confint.bootMer`` exposes (the last two columns of each method):

    * ``perc``  — ``boot:::perc.ci``: interpolated percentiles at ``α/1−α``.
    * ``basic`` — ``boot:::basic.ci``: ``2·t0 − perc`` (pivot reflection).
    * ``norm``  — ``boot:::norm.ci``: ``(t0 − bias) ± Φ⁻¹((1+conf)/2)·sd(t)``
      with ``bias = mean(t) − t0`` and ``sd`` the bootstrap-replicate SD
      (divisor ``R−1``).
    """
    t_col = np.asarray(t_col, float)
    finite = t_col[np.isfinite(t_col)]
    if kind == "norm":
        bias = float(finite.mean()) - t0
        merr = float(finite.std(ddof=1)) * float(_nmath.qnorm5((1 + conf) / 2))
        return (t0 - bias - merr, t0 - bias + merr)
    if kind == "perc":
        lo, hi = _norm_inter(t_col, np.array([(1 - conf) / 2, (1 + conf) / 2]))
        return (float(lo), float(hi))
    if kind == "basic":
        qq = _norm_inter(t_col, np.array([(1 + conf) / 2, (1 - conf) / 2]))
        return (float(2 * t0 - qq[0]), float(2 * t0 - qq[1]))
    raise ValueError(f"unknown boot CI type {kind!r}; use perc/basic/norm")


def _factory(fun, errval):
    """lme4's ``factory`` (``R/error_factory.R``) with its default ``types``:
    ``fun``'s warnings and messages are muffled and kept, and an error makes
    the result ``errval``. The wrapped function returns ``(result, attrs)``,
    ``attrs`` holding the ``message``, ``warning`` and ``error`` texts, as
    R's ``factory-*`` attributes."""

    def wrapped(*args):
        msg: list[str] = []
        err = []
        with (
            warnings.catch_warnings(record=True) as caught,
            handling_messages(msg.append),
        ):
            warnings.simplefilter("always")
            try:
                res = fun(*args)
            except Exception as e:  # noqa: BLE001
                err.append(str(e))
                res = errval
        warn = [str(w.message) for w in caught]
        return res, {"message": msg, "warning": warn, "error": err}

    return wrapped


def _bootmer_ret_str(ret, names):
    """``str(ret)`` of one bootMer replicate (bootMer.R's ``verbose``):
    ``FUN``'s values, ``names`` when ``FUN`` names them, or after a failed
    refit ``factory``'s ``errval``, a logical NA per value; then the
    ``factory-message``, ``-warning`` and ``-error`` attributes the refit
    left."""
    values, attrs = ret
    extra = [
        (f"factory-{k}", attrs[k]) for k in ("message", "warning", "error") if attrs[k]
    ]
    if attrs["error"]:
        return r_str([None] * len(values), "logi", attrs=extra)
    return r_str(
        np.asarray(values, dtype=float).tolist(), "num", names=names, attrs=extra
    )


def _r_table(values):
    """``table()`` of a character vector: each distinct value with its count,
    in the order of ``sort(unique(values))`` under R's collation."""
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return {k: counts[k] for k in sorted(counts, key=_factor_sort_key)}


_BOOT_WORKER: dict = {}


def _bootmer_init(state, inputs, FUN, t0_len):
    """``ProcessPoolExecutor`` initializer for :meth:`gmm._bootmer_parallel`:
    the fit rebuilt from its ``__init__`` state and inputs (the fit is
    deterministic, so it is the parent's), its warnings and messages
    dropped."""
    model = gmm.__new__(gmm)
    for a, v in state.items():
        setattr(model, a, v)
    model._fit_inputs = inputs
    with warnings.catch_warnings(), handling_messages(lambda _m: None):
        warnings.simplefilter("ignore")
        model._fit_from_components(inputs)
        model._undo_autoscale()
    _BOOT_WORKER.update(model=model, FUN=FUN, t0_len=t0_len)


def _bootmer_worker(y_k):
    """Top-level (picklable) bootstrap worker: the refit on one simulated
    response with ``FUN`` applied, inside lme4's ``factory(errval = NA)``;
    returns its ``(result, attrs)``."""
    model, FUN = _BOOT_WORKER["model"], _BOOT_WORKER["FUN"]
    return _factory(
        lambda y: gmm._boot_apply_fun(FUN, model._refit_response(y))[0],
        np.full(_BOOT_WORKER["t0_len"], np.nan),
    )(y_k)


class VarCorr:
    """Estimated random-effect (co)variances of a :class:`gmm` fit — the
    object ``lme4::VarCorr.merMod`` returns.

    Built from the fit's ``sd_re`` / ``corr_re`` / ``sigma``. For each
    grouping-factor bar it carries the covariance matrix ``σ²·Λ_gΛ_gᵀ``
    (``Λ_gΛ_gᵀ`` for a GLMM, as ``mkVarCorr`` gets ``relReCovs = FALSE``) with
    its standard-deviation (:meth:`stddev`) and correlation (:meth:`correlation`)
    views; ``sc`` is the residual SD. Indexing by bar name returns that bar's
    covariance ``ndarray``; :meth:`as_dict` gives every bar (plus ``"sc"``);
    :meth:`print` and ``repr`` write ``print.VarCorr.merMod``'s table.
    """

    def __init__(self, model: gmm):
        self._model = model
        self.sc = float(model.sigma)
        self._keys = list(model.sd_re.keys())
        self._cov: dict[str, np.ndarray] = {}
        self._sd: dict[str, np.ndarray] = {}
        self._corr: dict[str, np.ndarray] = {}
        self._names: dict[str, list] = {}
        for key in self._keys:
            sd = np.asarray(model.sd_re[key], dtype=float)
            corr = model.corr_re.get(key)
            corr = np.eye(len(sd)) if corr is None else np.asarray(corr, dtype=float)
            self._sd[key] = sd
            self._corr[key] = corr
            S = getattr(model, "_vc_S", {}).get(key)
            self._cov[key] = (
                np.asarray(S, dtype=float) if S is not None else np.outer(sd, sd) * corr
            )
            names = model._re.cnms[key]
            self._names[key] = list(names) if isinstance(names, list) else [names]

    def __getitem__(self, key: str) -> np.ndarray:
        return self._cov[key]

    def keys(self) -> list:
        return list(self._keys)

    def stddev(self, key: str) -> np.ndarray:
        """Per-component standard deviations of bar ``key`` (= ``sd_re``)."""
        return self._sd[key]

    def correlation(self, key: str) -> np.ndarray:
        """Component correlation matrix of bar ``key`` (identity for a
        single-component / uncorrelated bar)."""
        return self._corr[key]

    def as_dict(self) -> dict:
        """Per-bar covariance matrices keyed by grouping factor, plus the
        residual SD under ``"sc"``."""
        out: dict = {k: self._cov[k] for k in self._keys}
        out["sc"] = self.sc
        return out

    def _print_text(self, digits: int = 5, comp=("Std.Dev.",)) -> str:
        """``print.VarCorr.merMod``: reformulas' ``formatVC(x, digits,
        comp)`` printed unquoted; the residual row only for a model with a
        residual scale (``attr(x, "useSc")``, not a GLMM)."""
        comp = (comp,) if isinstance(comp, str) else tuple(comp)
        m = self._model
        rows, cl = _merprint.format_vc(
            m._vc_terms(), self.sc, not m._is_glmm(), digits=digits, comp=comp
        )
        return r_print_string_matrix(rows, [""] * len(rows), cl)

    def print(self, digits: int = 5, comp=("Std.Dev.",)) -> None:
        """``print(VarCorr(m), digits, comp)``; ``comp`` is ``"Std.Dev."``,
        ``"Variance"`` or both."""
        sys.stdout.write(self._print_text(digits, comp))

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def __str__(self) -> str:
        return self.__repr__()


class RanefResult(dict):
    """``ranef()`` return value — a ``dict`` of per-grouping-factor BLUP
    frames, optionally carrying the conditional variances under ``.postVar``
    (lme4's ``"postVar"`` attribute).

    ``.postVar[factor]`` is a ``(c, c, n_levels)`` ndarray, the per-level
    conditional covariance of the factor's ``c`` components, or, for a factor
    with several terms, a dict of one such array per term."""

    postVar: dict | None = None


class Influence:
    """Case/group-deletion influence of a :class:`gmm` fit — lme4's
    ``influence.merMod`` object.

    Holds the per-deletion refitted fixed effects (:attr:`fixef_sub`) and their
    covariances (:attr:`vcov_sub`) alongside the full-fit values; the methods
    reproduce lme4's deletion diagnostics. ``labels`` are the deleted
    observation indices (obs-level) or grouping-factor levels (group-level)."""

    def __init__(self, names, fixef_full, vcov_full, fixef_sub, vcov_sub, labels):
        self.names = list(names)
        self.fixef = np.asarray(fixef_full, dtype=float)
        self.vcov_full = np.asarray(vcov_full, dtype=float)
        self.fixef_sub = np.asarray(fixef_sub, dtype=float)  # (n_del × p)
        self.vcov_sub = [np.asarray(v, dtype=float) for v in vcov_sub]
        self.labels = list(labels)

    def dfbeta(self) -> np.ndarray:
        """Per-deletion change in the fixed effects, ``β̂[-i] − β̂`` (lme4's
        ``dfbeta.influence.merMod`` — deleted minus full)."""
        return self.fixef_sub - self.fixef[None, :]

    def dfbetas(self) -> np.ndarray:
        """``dfbeta`` scaled by each *deleted* model's fixed-effect SEs
        (``dfbetas.influence.merMod``)."""
        vmat = np.array([np.sqrt(np.diag(v)) for v in self.vcov_sub])
        return self.dfbeta() / vmat

    def cooks_distance(self) -> np.ndarray:
        """Multivariate Cook's distance per deletion — lme4's
        ``cooks.distance.influence.merMod``: ``vcov.inv = (n−p)/(n·p) *
        solve(V)``, ``V`` the full fit's fixed-effect covariance, then
        ``db[i, ] %*% vcov.inv %*% db[i, ]`` for each deletion, with R's
        ``solve`` and ``matprod``."""
        db = self.dfbeta()
        n, p = db.shape
        vinv = ((n - p) / (n * p)) * r_solve(self.vcov_full)
        return np.array(
            [
                r_matprod(r_matprod(db[i][None, :], vinv), db[i][:, None])[0, 0]
                for i in range(n)
            ]
        )


def _sacos(x) -> np.ndarray:
    """lme4's ``sacos``: ``acos`` of x clamped to [-0.999, 0.999], NaN
    staying NaN."""
    return np.array(
        [
            math.nan if math.isnan(v) else r_acos(max(-0.999, min(0.999, v)))
            for v in np.atleast_1d(np.asarray(x, dtype=float)).tolist()
        ]
    )


def _ad(xc, yc) -> np.ndarray:
    """lme4's ``ad``: the mean of the x- and y-angles and their difference,
    the difference made positive by moving its sign onto the mean, as the
    two columns of a matrix."""
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    a = (xc + yc) / 2
    d = xc - yc
    return np.column_stack(np.broadcast_arrays(np.sign(d) * a, np.abs(d)))


def _tauij(x, y, lev: float) -> np.ndarray:
    """lme4's ``tauij``: ``lev * cos(x + outer(y/2, c(-1, 1)))``, the
    contour points from the mean angle ``x`` and the difference ``y``; the
    first column is the column parameter's ζ, the second the row's."""
    h = np.asarray(y, dtype=float) / 2
    ang = np.column_stack([x + (-h), x + h])
    cos = np.array([r_cos(v) for v in ang.ravel().tolist()]).reshape(ang.shape)
    return lev * cos


def _cont(sij: PolySpline, sji: PolySpline, levels, nseg: int = 101) -> dict:
    """lme4's ``cont``: the contours of a pair of profile traces at the ζ
    ``levels``. ``sij`` is ζ_j along the profile of i as a function of ζ_i,
    ``sji`` the reverse. At each level the four points where the contour
    meets the traces become angles (``sacos``, ``ad``), the periodic spline
    through them (``periodicSpline``, ``predict`` at ``nseg + 1`` points)
    their interpolation round the circle, and ``tauij`` the points. Returns
    ``tki``/``tkj``, each trace at ``c(-rev(levels), 0, levels)`` as ``(x,
    y)``, and ``pts`` (levels x ``nseg + 1`` x 2)."""
    levels = np.asarray(levels, dtype=float)
    nl = levels.size
    ada = np.zeros((nl, 2, 4))
    ada[:, :, 0] = _ad(0.0, _sacos(sij.predict(levels) / levels))
    ada[:, :, 1] = _ad(_sacos(sji.predict(levels) / levels), 0.0)
    ada[:, :, 2] = _ad(math.pi, _sacos(sij.predict(-levels) / levels))
    ada[:, :, 3] = _ad(_sacos(sji.predict(-levels) / levels), math.pi)
    pts = np.zeros((nl, nseg + 1, 2))
    for i in range(nl):
        px, py = periodic_spline(ada[i, 0, :], ada[i, 1, :]).predict(nseg=nseg)
        pts[i] = _tauij(px, py, float(levels[i]))
    levs = np.concatenate([-levels[::-1], [0.0], levels])
    return {
        "tki": (levs, sij.predict(levs)),
        "tkj": (levs, sji.predict(levs)),
        "pts": pts,
    }


def _r_log_base(x: np.ndarray, base: float) -> np.ndarray:
    """R's ``log(x, base)`` (arithmetic.c ``logbase``): ``log10`` for base
    10, ``log2`` for base 2, else ``R_log(x) / R_log(base)``; -Inf at 0 and
    NaN below, with ``math2``'s warning when a NaN comes from a number."""

    def r_log(v: float, f) -> float:
        if math.isnan(v):
            return v
        return f(v) if v > 0 else (-math.inf if v == 0 else math.nan)

    vals = np.asarray(x, dtype=float).ravel().tolist()
    if base == 10:
        out = [r_log(v, math.log10) for v in vals]
    elif base == 2:
        out = [r_log(v, math.log2) for v in vals]
    else:
        lb = r_log(float(base), math.log)
        out = [c_div(r_log(v, math.log), lb) for v in vals]
    if any(math.isnan(o) and not math.isnan(v) for o, v in zip(out, vals)):
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=3)
    return np.array(out).reshape(np.shape(x))


class Profile:
    """Profile-likelihood output from :meth:`gmm.profile` — lme4's ``thpr``.

    Attributes
    ----------
    data : dict[str, polars.DataFrame]
        Per profiled parameter, its profile points: a column per model
        parameter (its value at the point) and ``zeta``. Keys are the
        variance parameters (``.sig01``, …, ``.sigma``, or ``sd_…``/``cor_…``
        and ``sigma``) and the fixed-effect names.
    estimate : dict[str, float]
        The optimum of every parameter, keyed the same way.
    forward, backward : dict
        Per profiled parameter, ``interpSpline`` of ζ on the parameter and
        its ``backSpline`` (:class:`hea._rsplines.PolySpline`). Where
        building them raised, the backward entry is the error, and the
        forward one ``None`` for a variance parameter or missing for a fixed
        effect, as in lme4.
    lower, upper : list[float]
        The bounds of the profiled variance parameters, in profile order:
        lme4's ``lower``/``upper`` attributes, which ``confint`` reads by
        position.
    """

    def __init__(
        self,
        data: dict[str, pl.DataFrame],
        estimate: dict[str, float],
        *,
        forward: dict | None = None,
        backward: dict | None = None,
        lower: list | None = None,
        upper: list | None = None,
    ):
        self.data = data
        self.estimate = estimate
        if forward is None or backward is None:
            forward, backward = _thpr_splines(data)
        self.forward = forward
        self.backward = backward
        self.lower = list(lower) if lower is not None else []
        self.upper = list(upper) if upper is not None else []

    def _predy(self, name: str, zeta) -> np.ndarray:
        """lme4's ``predy``: the backward spline of ``name`` at ``zeta``
        (NaN outside its knots), all NaN when the spline is an error."""
        zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
        b = self.backward.get(name)
        if b is None or isinstance(b, Exception):
            return np.full(zeta.shape, np.nan)
        return b.predict(zeta)

    def confint(
        self,
        level: float = 0.95,
        zeta=None,
        *,
        parm=None,
        non_mono_tol: float = 1e-2,
    ) -> pl.DataFrame:
        """lme4's ``confint.thpr``: each parameter's backward spline at
        ``qnorm((1 ± level) / 2)``, or at ``zeta`` when given (one value
        gives the bound at that ζ and the parameter's upper bound). An end
        the spline does not reach becomes the variance parameter's bound
        (``lower``/``upper``, by position in ``parm``; NaN past them). Where
        the spline failed: NaN with a warning when every ζ is NaN or every
        step of ζ falls by more than ``non_mono_tol``, else linear
        interpolation of the points (``approxfun``) with a warning.

        ``parm`` takes names, 0-based indices, ``"theta_"`` (the names of
        the form ``sd_…``, ``cor_…``, ``.sig…``, ``sigma``) or ``"beta_"``
        (the others); unknown names are dropped."""
        import re

        bnms = list(self.backward)
        if parm is None:
            pl_names = bnms
        elif isinstance(parm, (int, np.integer)):
            pl_names = [bnms[int(parm)]]
        elif isinstance(parm, str):
            pat = re.compile(r"^(sd_|cor_|.sig|sigma$)")
            if parm == "theta_":
                pl_names = [b for b in bnms if pat.search(b)]
            elif parm == "beta_":
                pl_names = [b for b in bnms if not pat.search(b)]
            else:
                pl_names = [parm] if parm in bnms else []
        else:
            items = list(parm)
            if items and all(isinstance(p, (int, np.integer)) for p in items):
                pl_names = [bnms[int(p)] for p in items]
            else:
                pl_names = list(dict.fromkeys(p for p in items if p in bnms))
        if zeta is None:
            a = (1 - level) / 2
            zt = np.array([_nmath.qnorm5(a), _nmath.qnorm5(1 - a)])
            labels = _format_perc([a, 1 - a])
        else:
            zt = np.atleast_1d(np.asarray(zeta, dtype=float))
            labels = ["[,1]", "[,2]"]
        rows = []
        for i, name in enumerate(pl_names):
            badprof = False
            b = self.backward.get(name)
            if b is not None and not isinstance(b, Exception):
                p = list(b.predict(zt))
            else:
                p = [math.nan, math.nan]
                df = self.data[name]
                z = df["zeta"].to_numpy()
                dz = np.diff(z)
                dz_ok = dz[~np.isnan(dz)]
                if np.all(np.isnan(z)):
                    badprof = True
                    warnings.warn(f"bad profile for {name}", stacklevel=2)
                elif dz_ok.size == 0 or bool(np.all(dz_ok < -non_mono_tol)):
                    if dz_ok.size == 0:
                        warnings.warn(
                            "no non-missing arguments to min; returning Inf",
                            stacklevel=2,
                        )
                    badprof = True
                    warnings.warn(f"non-monotonic profile for {name}", stacklevel=2)
                else:
                    warnings.warn(
                        f"bad spline fit for {name}: falling back to linear interpolation",
                        stacklevel=2,
                    )
                    p = list(approxfun(z, df[name].to_numpy())(zt))
            if len(p) > 2:
                raise ValueError(
                    "number of items to replace is not a multiple of replacement length"
                )
            p = p + [math.nan] * (2 - len(p))
            if not badprof:
                if math.isnan(p[0]):
                    p[0] = self.lower[i] if i < len(self.lower) else math.nan
                if math.isnan(p[1]):
                    p[1] = self.upper[i] if i < len(self.upper) else math.nan
            rows.append((name, p[0], p[1]))
        return _ci_frame(rows, labels)

    def dens(self, npts: int = 201, upper: float = 0.999) -> pl.DataFrame:
        """lme4's ``dens``: per profiled parameter, ``npts`` values from where
        the backward spline puts ζ at ``-qnorm(upper)`` to where it puts it
        at ``qnorm(upper)`` — 0 when the first is out of reach; for the
        second the first of ``qnorm(1 - 10^seq(-4, -1, length = 21))`` it
        reaches, the parameter skipped with a warning when none is — and the
        density ``dnorm(ζ(v)) * ζ'(v)`` from the forward spline there.
        Columns ``pval``, ``pnm`` and ``density``; a parameter whose spline
        failed is skipped (NaN rows) with a warning. Raises, as lme4's
        ``stopifnot`` does, when the forward splines do not name the same
        parameters as the backward ones (a fixed effect whose
        ``interpSpline`` failed has none)."""
        npts = int(npts)
        if not npts > 0:
            raise ValueError("npts > 0 is not TRUE")
        if not (0.5 < upper < 1):
            raise ValueError(
                "0.5 < upper is not TRUE" if upper <= 0.5 else "upper < 1 is not TRUE"
            )
        names = list(self.forward)
        if names != list(self.backward):
            raise ValueError("identical((vNms <- names(spl)), names(bspl)) is not TRUE")
        q = _nmath.qnorm5(upper)
        zeta = np.array([-1.0 * q, 1.0 * q])
        bad: list[str] = []
        rng: dict[str, np.ndarray] = {}
        for name in names:
            b = self.backward[name]
            if b is None or isinstance(b, Exception):
                rng[name] = np.full(npts, np.nan)
                bad.append(name)
                continue
            r0 = list(b.predict(zeta))
            if math.isnan(r0[0]):
                r0[0] = 0.0
            if math.isnan(r0[1]):
                for e in _seq_default_length_out(-4.0, -1.0, 21):
                    r0[1] = float(
                        b.predict([_nmath.qnorm5(1 - _r_pow_scalar(10.0, float(e)))])[0]
                    )
                    if not math.isnan(r0[1]):
                        break
                if math.isnan(r0[1]):
                    warnings.warn(
                        "can't find an upper bound for the profile", stacklevel=2
                    )
                    bad.append(name)
                    rng[name] = np.full(npts, np.nan)
                    continue
            rng[name] = _seq_default_length_out(r0[0], r0[1], npts)
        pval, pnm, dens = [], [], []
        for name in names:
            f = self.forward.get(name)
            v = rng[name]
            if f is None:
                d = np.full(npts, np.nan)
            else:
                d = _nmath.dnorm5_vec(f.predict(v)) * f.predict(v, deriv=1)
            pval.append(v)
            pnm += [name] * npts
            dens.append(d)
        if bad:
            warnings.warn(
                "unreliable profiles for some variables skipped: " + ", ".join(bad),
                stacklevel=2,
            )
        return pl.DataFrame(
            {
                "pval": np.concatenate(pval) if pval else np.empty(0),
                "pnm": pnm,
                "density": np.concatenate(dens) if dens else np.empty(0),
            }
        )

    def plot(
        self,
        absolute: bool = False,
        figsize: tuple[float, float] | None = None,
        levels: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.99),
        *,
        which: str | list[str] | None = None,
        transform: str | Callable[[np.ndarray], np.ndarray] | None = None,
        ax=None,
    ):
        """Profile zeta plot — lme4's ``xyplot(profile(...))`` in
        matplotlib. One subplot per parameter: the forward spline over its
        knots within the panel's range, and for each confidence level in
        ``levels`` (``conf``) segments from the backward spline's value at
        ζ = ±``sqrt(qchisq(conf, 1))`` down to ζ = 0 (``panel.thpr``); an
        end the spline does not reach collapses to ζ = 0 at the forward
        spline's smallest knot. A parameter without splines shows its
        points joined by lines, with a warning.

        With ``absolute=True`` plots ``|ζ|`` (matches book Fig. 1.6), joining
        each level's two ends.

        ``which`` restricts to one parameter (str) or a subset (list).
        ``transform`` re-scales the x-axis: ``"log"`` for log(v),
        ``"square"`` for v², or any callable. CI cutoff verticals are
        forward-transformed too.

        Pass ``ax`` to draw into a pre-existing Axes (requires ``which`` to
        resolve to a single parameter). Useful for Bates Fig. 1.7-style
        layouts::

            fig, axes = plt.subplots(1, 3, sharey=True)
            pr.plot(which=".sigma", transform="log",    ax=axes[0])
            pr.plot(which=".sigma",                     ax=axes[1])
            pr.plot(which=".sigma", transform="square", ax=axes[2])
        """
        import matplotlib.pyplot as plt

        if which is None:
            names = list(self.data.keys())
        elif isinstance(which, str):
            names = [which]
        else:
            names = list(which)
        unknown = [n for n in names if n not in self.data]
        if unknown:
            raise KeyError(
                f"unknown parameter(s) {unknown!r}; available: {list(self.data)!r}"
            )
        if ax is not None and len(names) != 1:
            raise ValueError("ax= requires a single parameter via which='...'")

        fwd, title_fmt = _resolve_transform(transform)

        if ax is not None:
            axes = [ax]
            fig = ax.figure
        elif len(names) == 1:
            from ..plot._util import resolve_ax

            ax_single = resolve_ax(None, figsize=figsize)
            axes = [ax_single]
            fig = ax_single.figure
        else:
            n = len(names)
            fig, axes_obj = plt.subplots(
                1,
                n,
                figsize=figsize or (3.2 * n, 3.0),
                sharey=False,
            )
            axes = list(axes_obj)

        from ..R import distributions as _dist

        conf = np.asarray(levels, dtype=float)
        if np.any(~np.isfinite(conf) | (conf <= 0) | (conf >= 1)):
            raise ValueError("values of 'conf' must be strictly between 0 and 1")
        zl = np.array([c_sqrt(_dist.qchisq(float(c), 1)) for c in conf])
        zl = np.sort(zl[np.isfinite(zl) & (zl > 0)])
        zeta = np.concatenate([-zl[::-1], [0.0], zl])
        for k, (ax_i, name) in enumerate(zip(axes, names)):
            f = self.forward.get(name)
            b = self.backward.get(name)
            df = self.data[name]
            if isinstance(f, PolySpline) and isinstance(b, PolySpline):
                pval = b.predict(zeta)
            else:
                pval = approxfun(df["zeta"].to_numpy(), df[name].to_numpy())(zeta)
            zz = zeta.copy()
            na = np.isnan(pval)
            zz[na] = 0.0
            if isinstance(f, PolySpline):
                pval[na] = float(np.min(f.knots))
            y = np.abs(zz) if absolute else zz
            x = fwd(pval)
            for x0, y0 in zip(x, y):
                ax_i.plot([x0, x0], [y0, 0.0], color="C0", lw=0.8)
            if absolute:
                yh = np.where(y == 0, np.nan, y)
                for x0, x1, y0 in zip(x, x[::-1], yh):
                    ax_i.plot([x0, x1], [y0, y0], color="C0", lw=0.8)
            else:
                ax_i.axhline(0, color="k", lw=0.4)
            if isinstance(f, PolySpline):
                lo, hi = float(np.nanmin(pval)), float(np.nanmax(pval))
                pad = 0.07 * (hi - lo)
                kmin, kmax = float(np.min(f.knots)), float(np.max(f.knots))
                grid = _seq_default_length_out(
                    max(lo - pad, kmin), min(hi + pad, kmax), 101
                )
                yc = f.predict(grid)
                ax_i.plot(fwd(grid), np.abs(yc) if absolute else yc, color="C0", lw=1)
            else:
                xs, ys = df[name].to_numpy(), df["zeta"].to_numpy()
                ys = np.abs(ys) if absolute else ys
                ax_i.plot(fwd(xs), ys, "+-", color="C0", lw=1)
                warnings.warn(
                    f"bad profile for variable {k + 1}: using linear interpolation",
                    stacklevel=2,
                )
            ax_i.set_title(title_fmt.format(name))
            ax_i.set_xlabel(name)
        if ax is None:
            axes[0].set_ylabel("|ζ|" if absolute else "ζ")
            fig.tight_layout()
        return fig

    def plot_density(
        self,
        npts: int = 201,
        upper: float = 0.999,
        figsize: tuple[float, float] | None = None,
    ):
        """Profile-implied density plot — Pythonic ``densityplot(profile(...))``:
        one panel per profiled parameter of :meth:`dens`'s density against
        the parameter value."""
        import matplotlib.pyplot as plt

        dd = self.dens(npts=npts, upper=upper)
        names = list(self.backward)
        n = len(names)
        fig, axes = plt.subplots(
            1,
            n,
            figsize=figsize or (3.2 * n, 3.0),
            sharey=False,
        )
        if n == 1:
            axes = [axes]
        for ax, name in zip(axes, names):
            sub = dd.filter(pl.col("pnm") == name)
            ax.plot(sub["pval"].to_numpy(), sub["density"].to_numpy(), lw=1)
            ax.set_title(name)
            ax.set_xlabel(name)
        axes[0].set_ylabel("density")
        fig.tight_layout()
        return fig

    def log_prof(
        self, base: float = math.e, ranef: bool = True, sig_ini: str | None = None
    ) -> Profile:
        """lme4's ``logProf``: the profile with every parameter whose name
        starts ``.sig`` (``ranef=False``: ``.sigma``) renamed ``.lsig…``
        (``.lsigma``) and taken to the log scale (``log(x, base)``) in every
        row. Each one's forward spline is ``interpSpline`` of ζ on the rows
        of its own profile with a finite log, its backward spline that
        spline's ``backSpline`` (either failing is an error); then the rows
        where any of them is not finite are dropped. The other parameters,
        their splines and ``lower``/``upper`` are kept as they are."""
        import re as regex

        if sig_ini is None:
            sig_ini = "sig" if ranef else "sigma"
        sig_p = regex.compile("^\\." + sig_ini)
        rep_p = sig_ini.replace("sig", ".lsig", 1)

        def ren(nm: str) -> str:
            return sig_p.sub(rep_p, nm, count=1)

        frames = list(self.data.values())
        cols = list(frames[0].columns) if frames else []
        sigs = [ren(c) for c in cols if sig_p.search(c)]
        if not sigs:
            return self
        data = {
            ren(pname): df.rename({c: ren(c) for c in df.columns})
            for pname, df in self.data.items()
        }
        forward = {ren(k): v for k, v in self.forward.items()}
        backward = {ren(k): v for k, v in self.backward.items()}
        for nm in sigs:
            col = [d[nm].to_numpy() for d in data.values()]
            logged = _r_log_base(np.concatenate(col), base)
            pos = 0
            for pname, d in data.items():
                h = d.height
                data[pname] = d.with_columns(pl.Series(nm, logged[pos : pos + h]))
                pos += h
            d = data.get(nm)
            v = d[nm].to_numpy() if d is not None else np.empty(0)
            z = d["zeta"].to_numpy() if d is not None else np.empty(0)
            fin = np.isfinite(v)
            isp = interp_spline(v[fin], z[fin])
            forward[nm] = isp
            backward[nm] = back_spline(isp)
        for pname, d in data.items():
            ok = np.isfinite(np.column_stack([d[nm].to_numpy() for nm in sigs]))
            data[pname] = d.filter(pl.Series(ok.all(axis=1)))
        estimate = {}
        for k, v in self.estimate.items():
            nk = ren(k)
            estimate[nk] = (
                float(_r_log_base(np.array([v]), base)[0]) if nk in sigs else v
            )
        return Profile(
            data,
            estimate,
            forward=forward,
            backward=backward,
            lower=self.lower,
            upper=self.upper,
        )

    def log(self, base: float = math.e) -> Profile:
        """lme4's ``log.thpr``: :meth:`log_prof` with ``base``."""
        return self.log_prof(base=base)

    def _splom(self, which=None, levels=None, conf=(0.5, 0.8, 0.9, 0.95, 0.99)):
        """``splom.thpr``'s computations. Rows with a NaN are dropped
        (``na.omit``); a profile row at ζ = 0 with a ``.sigNN``/``sd_``
        parameter at 0 warns that the fit is singular. ``which`` selects
        among the parameters with a forward spline (``get.which``, the
        variance parameters counted by their names); one alone is an error.
        ``levels`` are the contour ζ levels, by default ``sqrt(qchisq(conf,
        2))``. Each parameter's panel range is its backward spline at
        ``-/+ max(levels)``, kept within its forward spline's knots (``pfr``,
        2 x k). Every pair ``j > i`` gets its traces in ζ coordinates,
        ``interpSpline`` of ζ_j on ζ_i along the profile of i (``sij``) and
        the reverse (``sji``), each parameter's values taken to ζ by its
        forward spline, and :func:`_cont`'s contours."""
        import re as regex

        from ..R import distributions as _dist

        if levels is None:
            conf = np.atleast_1d(np.asarray(conf, dtype=float))
            levels = np.sqrt(_dist.qchisq(np.maximum(0.0, np.minimum(1.0, conf)), 2))
        levels = np.atleast_1d(np.asarray(levels, dtype=float))
        data = {}
        for pname, df in self.data.items():
            keep = ~np.isnan(df.to_numpy()).any(axis=1)
            data[pname] = df.filter(pl.Series(keep))
        nms = list(self.forward)
        nptot = len(nms)
        if nptot < 1:
            raise ValueError(
                '1 <= (nptot <- length(nms <- names(attr(x, "forward")))) is not TRUE'
            )
        cols = list(next(iter(data.values())).columns) if data else []
        singfit = False
        for c in cols:
            if regex.match(r"^(\.sig[0-9]+|sd_)", c):
                singfit = singfit or any(
                    bool(np.any((d["zeta"].to_numpy() == 0) & (d[c].to_numpy() == 0)))
                    for d in data.values()
                )
        if singfit:
            warnings.warn("splom is unreliable for singular fits", stacklevel=3)
        nvp = sum(1 for nm in nms if regex.match(r"^(\.sig[0-9]+|.sigma|sd_|cor_)", nm))
        wh = _get_which(which, nvp, nptot, nms)
        if len(wh) == 1:
            raise ValueError("can't draw a scatterplot matrix for a single variable")
        mlev = float(np.max(levels))
        names = [nms[k] for k in wh]
        pfr = np.empty((2, len(names)))
        for k, nm in enumerate(names):
            fwd = self.forward[nm]
            if fwd is None:
                warnings.warn(
                    "no non-missing arguments to min; returning Inf", stacklevel=3
                )
                warnings.warn(
                    "no non-missing arguments to max; returning -Inf", stacklevel=3
                )
                lo, hi = math.inf, -math.inf
            else:
                lo, hi = float(np.min(fwd.knots)), float(np.max(fwd.knots))
            b = self._predy(nm, [-mlev, mlev])
            pfr[0, k] = lo if math.isnan(b[0]) else max(b[0], lo)
            pfr[1, k] = hi if math.isnan(b[1]) else min(b[1], hi)
        zcols = {}
        for pname in names:
            d = data.get(pname)
            zcols[pname] = (
                None
                if d is None
                else {nm: self.forward[nm].predict(d[nm].to_numpy()) for nm in names}
            )
        traces = {}
        for j in range(1, len(names)):
            frj = zcols[names[j]]
            for i in range(j):
                fri = zcols[names[i]]
                sij = interp_spline(fri[names[i]], fri[names[j]])
                sji = interp_spline(frj[names[j]], frj[names[i]])
                traces[(j, i)] = (sij, sji, _cont(sij, sji, levels))
        return {
            "names": names,
            "levels": levels,
            "mlev": mlev,
            "pfr": pfr,
            "traces": traces,
        }

    def plot_pairs(
        self,
        *,
        which=None,
        levels=None,
        conf=(0.5, 0.8, 0.9, 0.95, 0.99),
        draw_lower: bool = True,
        draw_upper: bool = True,
        transform: str | None = None,
        figsize: tuple[float, float] | None = None,
    ):
        """lme4's ``splom.thpr``, the profile pairs plot (``splom(pr)``), on
        :meth:`_splom`'s traces and contours.

        The diagonal runs from the bottom-left panel to the top-right one
        and names the parameters. Below it (``draw_lower``) each panel is in
        ζ coordinates, the column parameter's ζ across and the row's up,
        within ``-/+ 1.07 max(levels)``: both profile traces, short ticks
        where each crosses ``c(-rev(levels), 0, levels)``, and the contours
        at ``levels``. Above it (``draw_upper``) the traces and contours are
        taken to the parameters' own scales by their backward splines.
        Every panel's scale is lattice ``panel.pairs``': the finite range of
        each parameter's ``pfr`` column widened by ``extend.limits`` (7% of
        it each side, or 0.5 when it is a point). ``transform="log"`` draws
        ``splom(log(pr))``: :meth:`log`'s profile."""
        import matplotlib.pyplot as plt

        if transform is not None:
            if transform != "log":
                raise ValueError(f"unknown transform {transform!r}; use 'log' or None")
            return self.log().plot_pairs(
                which=which,
                levels=levels,
                conf=conf,
                draw_lower=draw_lower,
                draw_upper=draw_upper,
                figsize=figsize,
            )
        sp = self._splom(which, levels, conf)
        names = sp["names"]
        n = len(names)
        mlev = sp["mlev"]
        pfr = sp["pfr"]
        traces = sp["traces"]
        zlim = (-1.07 * mlev, 1.07 * mlev)
        dd = (zlim[1] - zlim[0]) / 50

        def vlim(k):
            col = pfr[:, k]
            col = col[np.isfinite(col)]
            if col.size == 0:
                return None
            lo, hi = float(col.min()), float(col.max())
            if lo == hi:
                return lo - 0.5, hi + 0.5
            pad = 0.07 * (hi - lo)
            return lo - pad, hi + pad

        fig, axes = plt.subplots(
            n, n, figsize=figsize or (2.4 * n, 2.4 * n), squeeze=False
        )
        line = {"lw": 0.6, "color": "#0080ff"}
        for r in range(n):
            for c in range(n):
                ax = axes[r, c]
                ax.tick_params(labelsize=7)
                vr, vc = n - 1 - r, c
                if vr == vc:
                    ax.text(
                        0.5,
                        0.5,
                        names[vr],
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=11,
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue
                ax.grid(True, color="lightgray", lw=0.3)
                if vc > vr:
                    ax.set_xlim(*zlim)
                    ax.set_ylim(*zlim)
                    if not draw_lower:
                        continue
                    sij, sji, ll = traces[(vc, vr)]
                    x, y = sij.xy()
                    ax.plot(y, x, **line)
                    ax.plot(*sji.xy(), **line)
                    tx, ty = ll["tki"]
                    for a, b in zip(tx.tolist(), ty.tolist()):
                        ax.plot([b - dd, b + dd], [a, a], **line)
                    tx, ty = ll["tkj"]
                    for a, b in zip(tx.tolist(), ty.tolist()):
                        ax.plot([a, a], [b - dd, b + dd], **line)
                    for pts in ll["pts"]:
                        ax.plot(pts[:, 0], pts[:, 1], **line)
                else:
                    if (xl := vlim(vc)) is not None:
                        ax.set_xlim(*xl)
                    if (yl := vlim(vr)) is not None:
                        ax.set_ylim(*yl)
                    if not draw_upper:
                        continue
                    ni, nj = names[vc], names[vr]
                    sij, sji, ll = traces[(vr, vc)]
                    x, y = sij.xy()
                    ax.plot(self._predy(ni, x), self._predy(nj, y), **line)
                    x, y = sji.xy()
                    ax.plot(self._predy(ni, y), self._predy(nj, x), **line)
                    for pts in ll["pts"]:
                        ax.plot(
                            self._predy(ni, pts[:, 1]),
                            self._predy(nj, pts[:, 0]),
                            **line,
                        )
        fig.tight_layout()
        return fig

    def __repr__(self) -> str:
        return f"Profile({list(self.data)})"


def _deparse_fun(fun) -> str:
    """``FUN`` as the call shows it: the function's name, backquoted when it
    is not a syntactic R name (a lambda's ``<lambda>``), ``<function>``
    when it has none."""
    name = getattr(fun, "__name__", None)
    if name is None:
        return "<function>"
    return name if r_is_valid_name(name) else f"`{name}`"


def _deparse_re_form(v) -> str:
    """``re.form`` as the call shows it: a one-sided formula string as
    written, R's NA for the ``"NA"`` and NaN sentinels, any other value
    deparsed."""
    if isinstance(v, str) and v.strip().startswith("~"):
        return v.strip()
    if (isinstance(v, str) and v.strip() == "NA") or (
        isinstance(v, float) and math.isnan(v)
    ):
        return "NA"
    return r_deparse_scalar(v)


class BootMer:
    """Parametric-bootstrap output from :meth:`gmm.bootMer` — the analogue of
    lme4's ``"bootMer"`` / ``boot`` object.

    Attributes
    ----------
    t0 : numpy.ndarray
        ``FUN`` applied to the original fit (the point estimate).
    t : numpy.ndarray
        The ``R × len(t0)`` matrix of bootstrap replicates — ``FUN`` applied to
        each refit. Rows for failed refits are all-``NaN`` (lme4's
        ``factory(..., errval=NA)``).
    t0_names : list[str]
        Names of the ``t0`` entries (the row labels of a ``confint`` table).
    R : int
        Number of bootstrap samples (``nsim``).
    seed : int
        The seed that drove the simulation (echoes R's ``$seed``).
    nfail : int
        How many of the ``R`` refits failed (``attr(, "bootFail")``): the
        refits that raised.
    fail_msgs : dict or None
        The failures' error messages with their counts
        (``attr(, "boot.fail.msgs")``), ``None`` when none failed.
    all_msgs : dict
        Under ``"factory-message"``, ``"factory-warning"`` and
        ``"factory-error"``, every refit's conditions of that kind with their
        counts (``attr(, "boot.all.msgs")``).
    call : list
        The ``(name, deparsed value)`` arguments of the call that made it, as
        ``print`` shows it (``$call``).
    """

    def __init__(
        self,
        t0,
        t,
        t0_names,
        R,
        seed,
        nfail=0,
        fail_msgs=None,
        all_msgs=None,
        call=None,
    ):
        self.t0 = np.asarray(t0, dtype=float)
        self.t = np.asarray(t, dtype=float)
        self.t0_names = list(t0_names)
        self.R = int(R)
        self.seed = seed
        self.nfail = int(nfail)
        self.fail_msgs = fail_msgs
        self.all_msgs = (
            all_msgs
            if all_msgs is not None
            else {"factory-message": {}, "factory-warning": {}, "factory-error": {}}
        )

        self.call = list(call) if call is not None else []

    def _print_text(self, digits: int = 7, index=None) -> tuple[str, str]:
        """What lme4's ``print.bootMer`` writes: boot's ``print.boot``
        report, and the condition message of ``print.bootWarnings`` (empty
        when no refit raised one).

        ``print.boot`` for a ``"boot"``-type object with ``sim =
        "parametric"`` and no weights: the statistics ``index`` (1-based,
        all by default) whose replicates are not all NA, each row ``t0``,
        the bias ``mean(t, na.rm = TRUE) - t0`` and the standard error
        ``sqrt(var(t[!is.na(t)]))``, printed as a matrix at ``digits``; a
        line for each all-NA statistic. ``print.bootWarnings`` sorts each
        kind's table by count (stably, from R's table order) and names the
        least frequent condition."""
        t = np.asarray(self.t, dtype=float)
        if index is None:
            index = list(range(1, t.shape[1] + 1))
        index = [int(i) for i in index]
        tt = t[:, [i - 1 for i in index]].reshape(t.shape[0], len(index))
        all_na = np.isnan(tt).all(axis=0)
        ind1 = [i for i, a in zip(index, all_na) if a]
        index = [i for i, a in zip(index, all_na) if not a]
        tt = tt[:, ~all_na]
        out = ["\nPARAMETRIC BOOTSTRAP\n\n", "\nCall:\n"]
        out.extend(line + "\n" for line in r_dput_call("bootMer", self.call))
        out.append("\n\nBootstrap Statistics :\n")
        if index:
            t0 = self.t0[[i - 1 for i in index]]
            cols = [c[~np.isnan(c)] for c in tt.T]
            bias = np.array([r_mean(c) for c in cols]) - t0
            se = np.array([math.sqrt(r_var(c)) for c in cols])
            op = np.column_stack([t0, bias, se])
            out.append(
                r_print_matrix(
                    op,
                    [f"t{i}*" for i in index],
                    ["original", " bias  ", " std. error"],
                    digits=digits,
                )
            )
        out.extend(f"WARNING: All values of t{j}* are NA\n" for j in ind1)
        return "".join(out), self._boot_warnings_text()

    def _boot_warnings_text(self) -> str:
        """The message of lme4's ``print.bootWarnings(x, verbose = FALSE)``:
        per kind of condition the refits raised, its count and the least
        frequent one (each kind's table sorted by count, stably, from R's
        table order), or empty when there were none."""
        msgs = self.all_msgs or {}
        kinds = ("message", "warning", "error")
        if all(len(msgs.get(f"factory-{k}") or {}) == 0 for k in kinds):
            return ""
        wstr = ["\n"]
        for k in kinds:
            m = msgs.get(f"factory-{k}") or {}
            if m:
                first = min(m.items(), key=lambda kv: kv[1])[0]
                wstr.append(f"{sum(m.values())} {k}(s): {first}")
                if len(m) > 1:
                    wstr.append(" (and others)")
                wstr.append("\n")
        return "".join(wstr)

    def print(self, digits: int = 7, index=None) -> None:
        """lme4's ``print.bootMer``: boot's ``print.boot`` report on stdout,
        then ``print.bootWarnings``' summary of the refits' conditions as a
        ``message()`` (see :meth:`_print_text`)."""
        out, msg = self._print_text(digits, index)
        sys.stdout.write(out)
        if msg:
            message(msg)

    def __repr__(self) -> str:
        """The console text of :meth:`print`: the report, then the
        conditions message, without the final newline."""
        out, msg = self._print_text()
        return (out + (msg + "\n" if msg else "")).removesuffix("\n")

    def confint(
        self, parm=None, level: float = 0.95, type: str = "perc"
    ) -> pl.DataFrame:
        """Bootstrap CIs — port of ``confint.bootMer`` (bootMer.R:207-229).

        ``type`` ∈ ``{"perc","basic","norm"}`` selects the ``boot::boot.ci``
        method. ``parm`` restricts to a subset of statistics (names or 0-based
        indices); default is all. Returns a polars frame with a ``parameter``
        column and the two percentage-labelled bound columns, exactly like
        R's ``confint(bootMer(...))``.
        """
        names = self.t0_names
        if parm is None:
            idx = list(range(len(names)))
        elif isinstance(parm, (str, int)):
            parm = [parm]
            idx = None
        else:
            idx = None
        if idx is None:
            idx = []
            for p in parm:
                if isinstance(p, str):
                    idx.append(names.index(p))
                else:
                    idx.append(int(p))
        a = (1 - level) / 2
        rows = []
        for i in idx:
            lo, hi = _boot_ci_one(float(self.t0[i]), self.t[:, i], level, type)
            rows.append((names[i], lo, hi))
        return _ci_frame(rows, _format_perc([a, 1 - a]))

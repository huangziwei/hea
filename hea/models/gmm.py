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

import functools
import math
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
from scipy.optimize import minimize
from scipy.sparse import csc_array, csr_array, eye_array, issparse
from scipy.special import roots_hermite

from .. import family as _family_mod
from .._dispatch import rs_fn
from .._rcall import call_arg_names as _call_arg_names
from .._rfma import _rfma_csr_dense, _rfma_csr_spgemm, _rfma_vec
from .._rformat import (
    NA_REAL,
    r_deparse_scalar,
    r_dput_call,
    r_format_num,
    r_is_valid_name,
    r_make_names,
    r_print_matrix,
    r_print_string_matrix,
)
from .._rlinalg import r_crossprod, r_matprod, r_svd
from .._rmessage import handling_messages, message
from .._rsum import r_colsums, r_mean, r_mean_int, r_sum, r_var
from ..family import Family, Gaussian, _brent_fmin, _coerce_response
from ..formula import (
    CONTRAST_FN_NAMES,
    ExpandedFormula,
    Formula,
    ReTerms,
    _eval_atom,
    _eval_group,
    _factor_sort_key,
    _materialize_re_lhs,
    _re_bar_terms,
    _reorder_terms,
    deparse_lines,
    expand_double_verts,
    materialize,
    materialize_bars,
    prepare_design,
)
from ..formula import parse as _parse_formula
from ..R import nmath as _nmath
from ..R._prcomp import Prcomp, PrcompList
from ..R._shared import match_arg
from ..sparse import CholmodError, cho_factor
from . import _merprint
from ._lmer import _gemm, _ldet_a, _seq_sum, make_lmer_dev
from .lm import _apply_subset, _label_top_n, _lowess, _qq_plot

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
    """Response on the response scale (i.e. before offset subtraction)."""

    re_terms: ReTerms
    """Random-effects structure from :func:`materialize_bars`."""

    offset: np.ndarray
    """Per-row offset; zeros if none specified."""

    family: Family
    """GLM family. Gaussian-identity is the current implemented path;
    other families raise :class:`NotImplementedError` until the GLMM
    Laplace path lands."""

    reml: bool
    """``True`` for REML, ``False`` for ML."""

    weights: np.ndarray | None = None
    """Prior weights (``None`` ≡ unit weights)."""

    y_integer: bool = False
    """The response is an integer or logical column, R's integer storage
    mode, which ``mean`` sums in one pass rather than two."""

    mustart: np.ndarray | None = None
    """Starting μ for GLMM PIRLS."""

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
    ``>1`` is reserved for AGQ and currently raises."""

    tol_pwrss: float = 1e-7
    """PIRLS convergence tolerance — ``glmerControl(tolPwrss=)``."""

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


def _as_dense(a) -> np.ndarray:
    """``a`` as a dense float array, whether it is held sparse or dense."""
    return a.toarray() if issparse(a) else np.asarray(a, dtype=float)


# Doubles in one dense block of right-hand-side columns (32 MiB).
_SOLVE_BLOCK = 1 << 22


def _column_blocks(n: int, q: int):
    """``(i0, i1)`` spans of ``n`` columns, each wide enough to fill a
    ``q``-row dense block of :data:`_SOLVE_BLOCK` doubles. CHOLMOD's
    ``cholmod_spsolve`` likewise solves a sparse right-hand side a block of
    columns at a time; the block width bounds the dense workspace."""
    step = max(1, _SOLVE_BLOCK // max(q, 1))
    for i0 in range(0, n, step):
        yield i0, min(n, i0 + step)


# Largest dense L, in doubles (256 MiB), that _l_solver densifies.
_DENSE_L_MAX = 1 << 25


def _l_solver(F):
    """``B ↦ L⁻¹ P B`` — CHOLMOD's ``P`` then ``L`` systems — for dense
    blocks ``B`` of many columns. While ``L`` fits :data:`_DENSE_L_MAX`
    doubles it is densified once and every block goes through LAPACK's
    triangular solve, which on wide blocks outruns the supernodal solve;
    past that, the factor's own solves."""
    q = F.n
    if q * q <= _DENSE_L_MAX:
        Ld = F.L.toarray()
        perm = np.asarray(F.P, dtype=np.intp)
        return lambda B: solve_triangular(Ld, B[perm], lower=True)
    return lambda B: F.solve(F.solve(B, system="P"), system="L")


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


def _beta_sd_from_RX(RX: np.ndarray) -> np.ndarray:
    """Per-coefficient SD ``√diag((RX·RX')⁻¹)`` — port of lme4's ``pp$unsc()``.
    (lmer.R:2535).
    """
    p = RX.shape[0]
    A = solve_triangular(RX, np.eye(p), lower=True)
    return np.sqrt(np.sum(A * A, axis=0))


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

    The Gaussian-identity case (``lmerResp``) is a degenerate path through
    the same state — no link inverse, no working weights — handled by
    skipping :meth:`update_weights` and reading ``μ`` directly as ``η``
    minus offset. For now the class is used only by the non-Gaussian
    Laplace path; the LMM profiled-deviance code does not go
    through it.

    State (``snake_case`` mirrors of lme4's ``d_*`` members):

    * ``family``: a :class:`hea.family.Family` instance.
    * ``y``, ``weights``, ``offset``: arrays of length ``n``.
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

    * :meth:`working_residuals`, :meth:`working_response`,
      :meth:`weighted_working_response` — PIRLS RHS pieces.
    * :meth:`deviance_residuals`, :meth:`deviance`, :meth:`aic` — family-
      driven evaluators.
    * :meth:`laplace` — the Laplace approximation
      ``ldL2 + ||u||² + aic`` (port of ``respModule.cpp:161``).
    """

    __slots__ = (
        "eta",
        "family",
        "log_det_weights",
        "mu",
        "offset",
        "sqrt_r_wt",
        "sqrt_x_wt",
        "weights",
        "wrss",
        "wt_res",
        "y",
    )

    def __init__(
        self,
        family: Family,
        y: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        mustart: np.ndarray | None = None,
        etastart: np.ndarray | None = None,
    ):
        y = np.asarray(y, dtype=float)
        n = len(y)

        if weights is None:
            weights = np.ones(n)
        else:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (n,):
                raise ValueError(
                    f"weights shape {weights.shape} doesn't match y shape ({n},)"
                )

        if offset is None:
            offset = np.zeros(n)
        else:
            offset = np.asarray(offset, dtype=float)
            if offset.shape != (n,):
                raise ValueError(
                    f"offset shape {offset.shape} doesn't match y shape ({n},)"
                )

        # mkRespMod (utilities.R:236-245): family$initialize runs in the
        # response module's environment, whose y the module keeps; a user
        # mustart_update then replaces its mustart.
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
        self.y = y
        self.weights = weights
        self.offset = offset
        self.eta = np.zeros(n)
        self.mu = np.zeros(n)
        self.sqrt_x_wt = np.zeros(n)
        self.sqrt_r_wt = np.zeros(n)
        self.wt_res = np.zeros(n)
        self.wrss = 0.0
        self.log_det_weights = log_det_weights

        self.update_mu(initial_gamma)
        self.update_weights()

    def update_mu(self, gamma: np.ndarray) -> float:
        """Set ``η = offset + γ`` and refresh ``μ`` and ``wrss``.

        Port of ``glmResp::updateMu`` (respModule.cpp:169-177). ``γ`` is the
        offset-free linear predictor (typically ``X·β + Z·b`` from
        ``merPredD::linPred``); the offset is added here.
        """
        eta = self.offset + np.asarray(gamma, dtype=float)
        self.eta = eta
        self.mu = self.family.link.linkinv(eta)
        return self.update_wrss()

    def update_wrss(self) -> float:
        """Refresh ``wt_res = sqrt_r_wt · (y - μ)`` and ``wrss``.

        Port of ``lmResp::updateWrss`` (respModule.cpp:56-60). Called by
        both :meth:`update_mu` and :meth:`update_weights`; can also be
        called standalone when only the residual term needs refreshing
        (rare — kept for parity).
        """
        self.wt_res = self.sqrt_r_wt * (self.y - self.mu)
        self.wrss = float(np.dot(self.wt_res, self.wt_res))
        return self.wrss

    def update_weights(self) -> float:
        """Refresh working weights from the current μ and η.

        ``sqrt_r_wt = sqrt(weights / V(μ))``
        ``sqrt_x_wt = μ_η · sqrt_r_wt``

        Port of ``glmResp::updateWts`` (respModule.cpp:179-183). PIRLS
        calls this once per iteration after :meth:`update_mu`. Returns the
        new ``wrss`` (since ``sqrt_r_wt`` changed, the weighted residuals
        change too).
        """
        variance = self.family.variance(self.mu)
        self.sqrt_r_wt = np.sqrt(self.weights / variance)
        self.sqrt_x_wt = self.family.link.mu_eta(self.eta) * self.sqrt_r_wt
        return self.update_wrss()

    def working_residuals(self) -> np.ndarray:
        """``(y - μ) / μ_η`` — port of ``glmResp::wrkResids`` (respModule.cpp:140)."""
        return (self.y - self.mu) / self.family.link.mu_eta(self.eta)

    def working_response(self) -> np.ndarray:
        """``(η - offset) + working_residuals`` — port of ``wrkResp`` (respModule.cpp:144).

        The PIRLS working response ``z`` is what gets regressed against the
        weighted ``X`` in the inner loop.
        """
        return (self.eta - self.offset) + self.working_residuals()

    def weighted_working_response(self) -> np.ndarray:
        """``working_response · sqrt_x_wt`` — port of ``wtWrkResp`` (respModule.cpp:148).

        The right-hand side ``√W · z`` for the PIRLS weighted-LS step.
        """
        return self.working_response() * self.sqrt_x_wt

    def deviance_residuals(self) -> np.ndarray:
        """Family deviance contributions per observation.

        Port of ``glmResp::devResid`` (respModule.cpp:128). Delegates to
        :meth:`hea.family.Family.dev_resids`.
        """
        return self.family.dev_resids(self.y, self.mu, self.weights)

    def deviance(self) -> float:
        """Total deviance ``Σ devResid``.

        Port of ``glmResp::resDev`` (respModule.cpp:165). Matches what
        :func:`stats::deviance.merMod` returns for GLMM.

        Uses ``np.cumsum(...)[-1]`` (sequential left-to-right reduction),
        which empirically lands ~1 ULP from R's ``deviance(m)`` on
        n=1934 binomial GLMM (Contraception), while ``np.sum`` (pairwise)
        lands 3 ULP off in the opposite direction. The 1-ULP cumsum
        agreement is the closest reduction order to R; switching costs
        ~2 ULP per call and propagates to ~1e-6 in converged θ̂.
        """
        return float(np.cumsum(self.deviance_residuals())[-1])

    def aic(self) -> float:
        """Family AIC contribution ``family.aic(y, μ, dev, w, n)``.

        Port of ``glmResp::aic`` (respModule.cpp:124). ``n`` (the binomial
        denominator on R's side) is folded into ``weights`` in hea's
        :class:`Binomial` and ignored by other families, so we pass an
        all-ones array for compatibility with the family signature.
        """
        return float(
            self.family.aic(
                self.y,
                self.mu,
                self.deviance(),
                self.weights,
                np.ones(len(self.y)),
            )
        )

    def laplace(
        self, log_det_l_sq: float, log_det_rx_sq: float, sqr_len_u: float
    ) -> float:
        """GLMM Laplace approximation to ``-2 log L_marginal``.

        Port of ``glmResp::Laplace`` (respModule.cpp:161-163):

            laplace = log_det_l_sq + sqr_len_u + aic

        where ``log_det_l_sq = 2 log|L|`` from CHOLMOD's factor of
        ``Λ Z'WZ Λ' + I``, ``sqr_len_u = ||u||²`` is the random-effect
        penalty (from ``merPredD::sqrL(1)``), and ``aic`` carries the
        conditional log-likelihood contribution.

        ``log_det_rx_sq`` (the fixed-effect Cholesky log-det) is accepted
        for signature symmetry with the lmer path; lme4's glmResp Laplace
        does not use it.
        """
        del log_det_rx_sq  # unused in GLMM Laplace; here for signature parity
        return log_det_l_sq + sqr_len_u + self.aic()


class _PredState:
    """PIRLS predictor-side state — port of lme4's ``merPredD``.

    Carries the design pieces (``X``, ``Z``), the parameterised
    Cholesky factor ``Λᵀ(θ)``, the current "base" point ``(β0, u0)``, the
    step ``(δβ, δu)`` away from that base, and the CHOLMOD factor of
    ``M = Λ Z' W Z Λᵀ + I`` for the current working weights ``W``.

    The state is mutable: ``set_theta`` refreshes ``Λᵀ``,
    ``update_xwts_and_decomp`` refreshes the weighted decomposition, and
    ``solve`` writes new ``(δβ, δu)``. This mirrors lme4's C++ class
    (Eigen Maps over R-side memory) — PIRLS reads and rewrites the same
    state object across iterations, with the CHOLMOD symbolic factor
    cached for cheap numeric refactors when only weights change.

    PLS math is done via the Schur complement (single full-system CHOLMOD
    ``M⁻¹b`` solves), matching how the Gaussian path in
    :meth:`gmm._fit_from_components` already operates. Mathematically
    equivalent to lme4's staged ``P/L/Lt/Pt`` solveInPlace sequence in
    ``predModule.cpp:189-214``.
    """

    __slots__ = (
        "M_inv_RZX",  # (q, p) = M⁻¹ · RZX_unfactored
        "RX",  # (p, p) lower Cholesky of (V'V − RZX'·M⁻¹·RZX)
        "RZX_unfactored",  # (q, p) = lamt_ut · V
        "V",  # (n, p) = diag(sqrt_x_wt) · X
        "VtV",  # (p, p) = V'·V
        "X",  # (n, p) fixed-effect design
        "Z_sp",  # (n, q) sparse Z (CSC)
        "_eye_q_sp",
        "_lt_indices",
        "_lt_indptr",
        "_lt_shape",
        "_lt_theta_pos",
        "beta0",
        "chol_factor",  # CHOLMOD factor of M = LamtUt · LamtUt' + I
        "delb",
        "delu",
        "lambdat_sp",  # current Λᵀ as CSC (built by set_theta)
        "lamt_ut",  # (q, n) sparse = Λᵀ · √W · Z' (i.e. LamtUt)
        "log_det_l_sq",  # 2 log|L| from CHOLMOD
        "log_det_rx_sq",  # 2 log|RX|
        "n",
        "p",
        "q",
        "sqrt_x_wt",
        "theta",
        "u0",
    )

    def __init__(self, X: np.ndarray, Z_sp: csc_array, re_terms: ReTerms):
        n, p = X.shape
        q = Z_sp.shape[1]
        if Z_sp.shape[0] != n:
            raise ValueError(f"Z rows ({Z_sp.shape[0]}) don't match X rows ({n})")

        self.X = X
        self.Z_sp = Z_sp
        self.n, self.p, self.q = n, p, q

        lt_theta_pos, lt_indices, lt_indptr = _sparse_Lt_spec(re_terms.Lambdat)
        self._lt_theta_pos = lt_theta_pos
        self._lt_indices = lt_indices
        self._lt_indptr = lt_indptr
        self._lt_shape = re_terms.Lambdat.shape

        self.theta = re_terms.theta.astype(float).copy()
        self.beta0 = np.zeros(p)
        self.u0 = np.zeros(q)
        self.delb = np.zeros(p)
        self.delu = np.zeros(q)

        self.sqrt_x_wt = np.zeros(n)
        self.V = np.zeros((n, p))
        self.VtV = np.zeros((p, p))
        self.lamt_ut = None  # filled by set_theta + xwts
        self.RZX_unfactored = np.zeros((q, p))
        self.M_inv_RZX = np.zeros((q, p))
        self.RX = np.zeros((p, p))
        self.log_det_l_sq = 0.0
        self.log_det_rx_sq = 0.0
        self.chol_factor = None

        self._eye_q_sp = eye_array(q, format="csc")

        self.lambdat_sp = self._build_lambdat(self.theta)

    def _build_lambdat(self, theta: np.ndarray) -> csc_array:
        """Rebuild Λᵀ from a new θ vector. Sparse structure stays fixed —
        only the nonzero values change, which lets CHOLMOD reuse its
        symbolic factor across calls.
        """
        data = np.asarray(theta, dtype=float)[self._lt_theta_pos]
        return csc_array(
            (data, self._lt_indices, self._lt_indptr),
            shape=self._lt_shape,
            copy=False,
        )

    def set_theta(self, theta: np.ndarray) -> None:
        """Set new ``θ`` and refresh ``Λᵀ``. Doesn't touch the weighted
        decomposition — caller must call :meth:`update_xwts_and_decomp`
        next.
        """
        self.theta = np.asarray(theta, dtype=float).copy()
        self.lambdat_sp = self._build_lambdat(self.theta)

    def update_xwts_and_decomp(self, sqrt_x_wt: np.ndarray) -> None:
        """Apply new X-side √working weights and refresh the decomposition.

        Mirrors lme4's ``merPredD::updateXwts`` + ``updateDecomp``
        (predModule.cpp:216-301). Specifically:

        1. ``V = diag(sqrt_x_wt) · X``,
           ``Ut = diag(sqrt_x_wt) · Z'`` (sparse, in-place on Z's pattern),
           ``VtV = V'·V``.
        2. ``lamt_ut = Λᵀ · Ut``.
        3. ``M = lamt_ut · lamt_ut' + I``, factorize via CHOLMOD
           (re-uses symbolic factor when available).
        4. ``ldL2``: Matrix's ``cholmod_factor_ldetA`` of the factor.
        5. ``RZX_unfactored = lamt_ut · V``;
           ``M_inv_RZX = M⁻¹ · RZX_unfactored``.
        6. ``VtV_schur = VtV − RZX_unfactored' · M_inv_RZX``;
           ``RX = chol(VtV_schur)``; ``ldRX2 = 2 Σ log|diag RX|``.
        """
        sqrt_x_wt = np.asarray(sqrt_x_wt, dtype=float)
        if sqrt_x_wt.shape != (self.n,):
            raise ValueError(
                f"sqrt_x_wt shape {sqrt_x_wt.shape} doesn't match n={self.n}"
            )
        self.sqrt_x_wt = sqrt_x_wt

        self.V = sqrt_x_wt[:, None] * self.X
        self.VtV = self.V.T @ self.V

        Z_scaled = self.Z_sp.multiply(sqrt_x_wt[:, None]).tocsc()
        Ut = csc_array(Z_scaled.T)

        self.lamt_ut = (self.lambdat_sp @ Ut).tocsc()

        M = (self.lamt_ut @ self.lamt_ut.T + self._eye_q_sp).tocsc()
        if self.chol_factor is None:
            self.chol_factor = cho_factor(M)
        else:
            self.chol_factor.factorize(M)
        self.log_det_l_sq = _ldet_a(self.chol_factor)

        self.RZX_unfactored = np.asarray(self.lamt_ut @ self.V)

        if self.p > 0:
            self.M_inv_RZX = self.chol_factor.solve(self.RZX_unfactored)
            VtV_schur = self.VtV - np.einsum(
                "ij,ik->jk",
                self.RZX_unfactored,
                self.M_inv_RZX,
            )
            try:
                self.RX = np.linalg.cholesky(VtV_schur)
            except np.linalg.LinAlgError as exc:
                raise CholmodError(
                    "Fixed-effect Cholesky failed — Schur complement not "
                    "positive definite. Likely an ill-conditioned design "
                    "matrix or a θ that drove M close to singular."
                ) from exc
            # predModule.cpp: ``2. * RX.diagonal().array().abs().log().sum()``,
            # Eigen's unvectorized sum running left to right.
            lg = [math.log(abs(x)) for x in np.diag(self.RX).tolist()]
            self.log_det_rx_sq = 2.0 * _seq_sum(lg[0], lg[1:])
        else:
            self.M_inv_RZX = np.zeros((self.q, 0))
            self.RX = np.zeros((0, 0))
            self.log_det_rx_sq = 0.0

    def solve(self, weighted_response: np.ndarray, *, u_only: bool = False) -> float:
        """Solve the PLS step for ``(δβ, δu)``.

        Given the weighted working response ``z_w`` (length n), compute
        the right-hand side ``Vtr = V'·z_w``, ``Utr = Λᵀ·U·z_w``, then
        solve the block system via the Schur complement:

            δβ = (V'V − RZX'·M⁻¹·RZX)⁻¹ · (Vtr − RZX'·M⁻¹·(Utr − u0))
            δu = M⁻¹ · ((Utr − u0) − RZX·δβ)

        For ``u_only=True`` (used by nAGQ=0 GLMM where β is held fixed),
        skip the δβ step:

            δβ = 0
            δu = M⁻¹ · (Utr − u0)

        Returns ``CcNumer = ||L⁻¹·P·(Utr − u0)||² + ||δβ||²`` —
        lme4's convergence-criterion numerator (predModule.cpp:193, 196).
        We compute its value as ``(Utr − u0)'·M⁻¹·(Utr − u0) + ||δβ||²``
        (same quantity, equivalent under the Cholesky identity).
        """
        z = np.asarray(weighted_response, dtype=float)
        if z.shape != (self.n,):
            raise ValueError(
                f"weighted_response shape {z.shape} doesn't match n={self.n}"
            )
        Vtr = self.V.T @ z
        Utr = np.asarray(self.lamt_ut @ z).ravel()
        offset = Utr - self.u0

        if u_only or self.p == 0:
            self.delb = np.zeros(self.p)
            self.delu = self.chol_factor.solve(offset)
            cc_numer = float(np.einsum("i,i->", offset, self.delu))
            return cc_numer

        cu = self.chol_factor.solve(offset)
        rhs = Vtr - np.einsum("ij,i->j", self.RZX_unfactored, cu)
        cb = solve_triangular(self.RX, rhs, lower=True)
        self.delb = solve_triangular(self.RX.T, cb, lower=False)
        self.delu = cu - self.M_inv_RZX @ self.delb
        cu_sq = float(np.einsum("i,i->", offset, cu))
        cc_numer = cu_sq + float(np.einsum("i,i->", self.delb, self.delb))
        return cc_numer

    def install_pars(self, f: float = 1.0) -> None:
        """Snapshot the current step: ``u0 ← u0 + f·δu``, ``β0 ← β0 +
        f·δβ``, ``δu = δβ = 0``. Port of ``merPredD::installPars``
        (predModule.cpp:310-315).

        Called by the outer optimizer after PIRLS converges, to lock in
        the new "base" point for downstream solves.
        """
        self.u0 = self.u0 + f * self.delu
        self.beta0 = self.beta0 + f * self.delb
        self.delu = np.zeros(self.q)
        self.delb = np.zeros(self.p)

    def beta(self, f: float = 1.0) -> np.ndarray:
        """Fixed-effect coefficients at step factor ``f``: ``β0 + f·δβ``.

        Port of ``merPredD::beta(f)`` (predModule.cpp:92).
        """
        return self.beta0 + f * self.delb

    def u(self, f: float = 1.0) -> np.ndarray:
        """Spherical random effects at step factor ``f``: ``u0 + f·δu``.

        Port of ``merPredD::u(f)`` (predModule.cpp:138).
        """
        return self.u0 + f * self.delu

    def b(self, f: float = 1.0) -> np.ndarray:
        """Non-spherical random effects ``b = Λᵀ · u(f)`` — port of
        ``merPredD::b(f)`` (predModule.cpp:90).
        """
        return np.asarray(self.lambdat_sp.T @ self.u(f)).ravel()

    def lin_pred(self, f: float = 1.0) -> np.ndarray:
        """Offset-free linear predictor ``γ = X·β(f) + Z'·b(f)``.

        Port of ``merPredD::linPred(f)`` (predModule.cpp:94-96). The
        caller (``_GlmResponse.update_mu``) adds the offset to get ``η``.
        """
        return self.X @ self.beta(f) + np.asarray(self.Z_sp @ self.b(f)).ravel()

    def sqr_l_u(self, f: float = 1.0) -> float:
        """``||u(f)||²`` — RE penalty in the Laplace approximation.

        Port of ``merPredD::sqrL(f)`` (predModule.cpp:140). Uses
        sequential cumsum to keep within ~1 ULP of R for small u arrays
        (typical glmer has q = n_groups, often 60-1000); see
        :meth:`_GlmResponse.deviance` for the rationale.
        """
        u_f = self.u(f)
        return float(np.cumsum(u_f * u_f)[-1])


def _internal_glmer_wrk_iter(
    pred: _PredState,
    resp: _GlmResponse,
    *,
    u_only: bool,
) -> float:
    """One PIRLS iteration — port of ``internal_glmerWrkIter`` (external.cpp:268-295)."""
    resp.update_weights()
    pred.update_xwts_and_decomp(resp.sqrt_x_wt)
    pred.solve(resp.weighted_working_response(), u_only=u_only)
    resp.update_mu(pred.lin_pred(1.0))
    return resp.deviance() + pred.sqr_l_u(1.0)


def _pwrss_update(
    pred: _PredState,
    resp: _GlmResponse,
    *,
    u_only: bool,
    tol: float = 1e-7,
    maxit: int = 100,
    verbose: int = 0,
) -> float:
    """Outer PIRLS loop — port of ``pwrssUpdate`` (external.cpp:308-376)."""
    max_stephalfit = 20
    old_pdev = np.finfo(float).max
    pdev = old_pdev
    converged = False

    for i in range(maxit):
        old_delu = pred.delu.copy()
        old_delb = pred.delb.copy()
        pdev = _internal_glmer_wrk_iter(pred, resp, u_only=u_only)
        if verbose > 2:
            print(f"pwrss iter {i}: pdev={pdev:.10g}")
        if np.abs((old_pdev - pdev) / pdev) < tol:
            converged = True
            break

        if np.isnan(pdev) or pdev > old_pdev:
            if verbose > 2:
                print("  entering step-halving loop")
            for k in range(max_stephalfit):
                if not (np.isnan(pdev) or pdev > old_pdev):
                    break
                pred.delu = (old_delu + pred.delu) / 2.0
                if not u_only:
                    pred.delb = (old_delb + pred.delb) / 2.0
                resp.update_mu(pred.lin_pred(1.0))
                pdev = resp.deviance() + pred.sqr_l_u(1.0)
            if np.isnan(pdev):
                raise RuntimeError("PIRLS loop produced NaN pdev")
            if (pdev - old_pdev) > tol:
                raise RuntimeError(
                    f"PIRLS step-halving failed to reduce pdev after "
                    f"{max_stephalfit} halvings (pdev={pdev}, "
                    f"old_pdev={old_pdev})"
                )
        old_pdev = pdev

    if not converged:
        raise RuntimeError(
            f"PIRLS did not converge in {maxit} iterations (last pdev={pdev})"
        )
    return pdev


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


def _gh_rule(ord: int) -> np.ndarray:
    """Univariate Gauss-Hermite quadrature rule for adaptive GHQ (``nAGQ>1``)."""
    ord = int(ord)
    if ord < 0 or ord > 100:
        raise ValueError(f"GH rule order must be in [0, 100]; got {ord}")
    if ord == 0:
        return np.zeros((0, 3))
    x, w = roots_hermite(ord)
    z = x * np.sqrt(2.0)
    w = w / w.sum()
    z = (z - z[::-1]) / 2.0
    w = (w + w[::-1]) / 2.0
    ldnorm = -0.5 * np.log(2.0 * np.pi) - 0.5 * z**2
    return np.column_stack([z, w, ldnorm])


def _devc_col(
    fac: np.ndarray, u: np.ndarray, dev_res: np.ndarray, n_levels: int
) -> np.ndarray:
    """Per-level ``u² + Σ devResid`` — port of ``devcCol`` (external.cpp:398-406)."""
    ans = u * u
    np.add.at(ans, fac, dev_res)
    return ans


def _glmm_agq_deviance(
    pred: _PredState,
    resp: _GlmResponse,
    gqmat: np.ndarray,
    fac: np.ndarray,
    n_levels: int,
) -> float:
    """Adaptive Gauss-Hermite ``-2 log L`` for a single scalar RE."""
    sqrt2pi = np.sqrt(2.0 * np.pi)
    devc0 = _devc_col(fac, pred.u(1.0), resp.deviance_residuals(), n_levels)
    m_diag = np.asarray(pred.lamt_ut.multiply(pred.lamt_ut).sum(axis=1)).ravel() + 1.0
    sd = 1.0 / np.sqrt(m_diag)

    u0_saved = pred.u0.copy()
    mult = np.zeros(n_levels)
    for zknot, w, ldnorm in gqmat:
        if zknot == 0.0:
            mult += w
        else:
            pred.u0 = zknot * sd
            resp.update_mu(pred.lin_pred(1.0))
            devc = _devc_col(fac, pred.u(1.0), resp.deviance_residuals(), n_levels)
            mult += np.exp(-0.5 * (devc - devc0) - ldnorm) * w / sqrt2pi
    pred.u0 = u0_saved
    resp.update_mu(pred.lin_pred(1.0))
    return float(devc0.sum() + pred.log_det_l_sq - 2.0 * np.log(mult).sum())


def _glmm_devfun_factory(
    pred: _PredState,
    resp: _GlmResponse,
    *,
    nagq: int,
    tol_pwrss: float = 1e-7,
    maxit_pwrss: int = 100,
    verbose: int = 0,
    gqmat: np.ndarray | None = None,
    fac: np.ndarray | None = None,
    n_levels: int | None = None,
) -> Callable[[np.ndarray], float]:
    """Build the Laplace deviance evaluator for a given optimization stage.
    Port of ``mkdevfun`` (lmer.R:308-384) — the GLMM branch. Returns a closure
        ``mkGlmerDevfun``'s ``.Call(glmerLaplace, ...)`` at modular.R:888.
      (θ, β); β is folded into the offset (lmer.R:347 trick), so PIRLS only
    (``uOnly <- nAGQ == 0L``, lmer.R:447), a latent bug in lme4's
    seldom-used ``compDev=FALSE`` branch; this follows the C++ behaviour.
    """
    if nagq < 0:
        raise ValueError(f"nagq must be >= 0, got {nagq}")

    # lp0 — the offset-free linear predictor at the current pred state.
    # Each devfun call resets resp.update_mu(lp0) so PIRLS sees a fixed
    # starting η across optimizer calls (lmer.R:333, 344). Snapshot via
    # .copy() since lin_pred returns a fresh array, but be explicit.
    lp0 = pred.lin_pred(1.0).copy()
    u_only = nagq > 0

    if nagq == 0:

        def devfun_theta(theta: np.ndarray) -> float:
            resp.update_mu(lp0)
            pred.set_theta(np.asarray(theta, dtype=float))
            _pwrss_update(
                pred,
                resp,
                u_only=u_only,
                tol=tol_pwrss,
                maxit=maxit_pwrss,
                verbose=verbose,
            )
            # Refresh weights once more so post-fit reads see a state
            # consistent with the final μ (mkdevfun lmer.R:337).
            resp.update_weights()
            return resp.laplace(
                pred.log_det_l_sq,
                pred.log_det_rx_sq,
                pred.sqr_l_u(1.0),
            )

        return devfun_theta

    # nagq > 0 — Stage 1 closure. Take the current resp.offset as
    # base_offset; the outer optimizer's β slice is added to it via X·β
    # before each PIRLS run (lmer.R:347-348, modular.R:996).
    base_offset = resp.offset.copy()
    n_theta = len(pred.theta)
    is_agq = nagq > 1
    if is_agq and (gqmat is None or fac is None or n_levels is None):
        raise ValueError(
            "nagq > 1 requires gqmat, fac, and n_levels (the AGQ rule and "
            "single-scalar-RE grouping)"
        )

    def devfun_theta_beta(par: np.ndarray) -> float:
        par = np.asarray(par, dtype=float)
        theta = par[:n_theta]
        spars = par[n_theta:]
        # Order matters: reset offset → reset μ → THEN install the new
        # X·β offset. lme4 (lmer.R:343-348) leaves μ at
        # ``linkinv(baseOffset + lp0)`` deliberately, even though the new
        # offset is ``baseOffset + X·β`` — so the first PIRLS iteration's
        # working weights come from a μ that excludes ``X·β``, while the
        # in-loop ``update_mu`` then computes the next μ from
        # ``linkinv(new_offset + linPred)``. Swapping the order changes the
        # iteration trajectory and produces a ~1e-4 mismatch in ``ldL2``.
        resp.offset = base_offset.copy()
        resp.update_mu(lp0)
        if len(spars) > 0:
            resp.offset = base_offset + pred.X @ spars
        pred.set_theta(theta)
        _pwrss_update(
            pred,
            resp,
            u_only=u_only,
            tol=tol_pwrss,
            maxit=maxit_pwrss,
            verbose=verbose,
        )
        resp.update_weights()
        if is_agq:
            return _glmm_agq_deviance(pred, resp, gqmat, fac, n_levels)
        return resp.laplace(
            pred.log_det_l_sq,
            pred.log_det_rx_sq,
            pred.sqr_l_u(1.0),
        )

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


# NLopt's ``nlopt_result`` codes (nlopt.h).
_NLOPT_ROUNDOFF_LIMITED = -4
_NLOPT_INVALID_ARGS = -2
_NLOPT_SUCCESS = 1
_NLOPT_MINF_MAX_REACHED = 2
_NLOPT_FTOL_REACHED = 3
_NLOPT_XTOL_REACHED = 4
_NLOPT_MAXEVAL_REACHED = 5
_NLOPT_MAXTIME_REACHED = 6


def _bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w):
    """Update BMAT and ZMAT for the new KNEW-th interpolation point."""
    ONE = 1.0
    ZERO = 0.0
    nptm = npt - n - 1
    ztest = ZERO
    for k in range(1, npt + 1):
        for j in range(1, nptm + 1):
            ztest = _max2(ztest, abs(zmat[k, j]))
    ztest = 1.0e-20 * ztest
    jl = 1  # noqa: F841 — kept for fidelity with the F77 source
    for j in range(2, nptm + 1):
        if abs(zmat[knew, j]) > ztest:
            temp = np.sqrt(
                zmat[knew, 1] * zmat[knew, 1] + zmat[knew, j] * zmat[knew, j]
            )
            tempa = zmat[knew, 1] / temp
            tempb = zmat[knew, j] / temp
            for i in range(1, npt + 1):
                temp = tempa * zmat[i, 1] + tempb * zmat[i, j]
                zmat[i, j] = tempa * zmat[i, j] - tempb * zmat[i, 1]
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
        zmat[i, 1] = tempa * zmat[i, 1] - tempb * vlag[i]
    for j in range(1, n + 1):
        jp = npt + j
        w[jp] = bmat[knew, j]
        tempa = (alpha * vlag[jp] - tau * w[jp]) / denom
        tempb = (-beta * w[jp] - tau * vlag[jp]) / denom
        for i in range(1, jp + 1):
            bmat[i, j] = bmat[i, j] + tempa * vlag[i] + tempb * w[i]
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
                    stepb = _min2(TWO * rhobeg, su[nfx])
                if su[nfx] == ZERO:
                    stepb = _max2(-TWO * rhobeg, sl[nfx])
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
            x[j] = _min2(_max2(xl[j], xbase[j] + xpt[nf, j]), xu[j])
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
                gopt[nfx] = (gopt[nfx] * stepb - temp * stepa) / diff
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
):
    """Compute alternative geometry step. Port of ``altmov.f``; with
    ``nlopt`` NLopt's ``altmov_``, which keeps IBDSAV for the snap of XNEW
    onto the bound its line search stopped at. ``xbase_n`` is XBASE(N), the
    element before XPT in ``bobyqa()``'s workspace, which the C reads when no
    line search gives a positive PREDSQ."""
    HALF = 0.5
    ONE = 1.0
    ZERO = 0.0
    CONST = ONE + np.sqrt(2.0)
    for k in range(1, npt + 1):
        hcol[k] = ZERO
    for j in range(1, npt - n - 1 + 1):
        temp = zmat[knew, j]
        for k in range(1, npt + 1):
            hcol[k] = hcol[k] + temp * zmat[k, j]
    alpha = hcol[knew]
    ha = HALF * alpha
    for i in range(1, n + 1):
        glag[i] = bmat[knew, i]
    for k in range(1, npt + 1):
        temp = ZERO
        for j in range(1, n + 1):
            temp = temp + xpt[k, j] * xopt[j]
        temp = hcol[k] * temp
        for i in range(1, n + 1):
            glag[i] = glag[i] + temp * xpt[k, i]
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
            dderiv = dderiv + glag[i] * temp
            distsq = distsq + temp * temp
        subd = adelt / np.sqrt(distsq)
        slbd = -subd
        ilbd = 0
        iubd = 0
        sumin = _min2(ONE, subd)
        for i in range(1, n + 1):
            temp = xpt[k, i] - xopt[i]
            if temp > ZERO:
                if slbd * temp < sl[i] - xopt[i]:
                    slbd = (sl[i] - xopt[i]) / temp
                    ilbd = -i
                if subd * temp > su[i] - xopt[i]:
                    subd = _max2(sumin, (su[i] - xopt[i]) / temp)
                    iubd = i
            elif temp < ZERO:
                if slbd * temp > su[i] - xopt[i]:
                    slbd = (su[i] - xopt[i]) / temp
                    ilbd = i
                if subd * temp < sl[i] - xopt[i]:
                    subd = _max2(sumin, (sl[i] - xopt[i]) / temp)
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
        predsq = vlag_local * vlag_local * (vlag_local * vlag_local + ha * temp * temp)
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
        temp = xopt[i] + stpsav * (xk - xopt[i])
        xnew[i] = _max2(sl[i], _min2(su[i], temp))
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
            tempa = _min2(xopt[i] - sl[i], glag[i])
            tempb = _max2(xopt[i] - su[i], glag[i])
            if tempa > ZERO or tempb < ZERO:
                w[i] = bigstp
                ggfree = ggfree + glag[i] * glag[i]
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
                        temp = xopt[i] - step * glag[i]
                        if temp <= sl[i]:
                            w[i] = sl[i] - xopt[i]
                            wfixsq = wfixsq + w[i] * w[i]
                        elif temp >= su[i]:
                            w[i] = su[i] - xopt[i]
                            wfixsq = wfixsq + w[i] * w[i]
                        else:
                            ggfree = ggfree + glag[i] * glag[i]
                if wfixsq > wsqsav and ggfree > ZERO:
                    continue
            break
        gw = ZERO
        for i in range(1, n + 1):
            if w[i] == bigstp:
                w[i] = -step * glag[i]
                xalt[i] = _max2(sl[i], _min2(su[i], xopt[i] + w[i]))
            elif w[i] == ZERO:
                xalt[i] = xopt[i]
            elif glag[i] > ZERO:
                xalt[i] = sl[i]
            else:
                xalt[i] = su[i]
            gw = gw + glag[i] * w[i]
        curv = ZERO
        for k in range(1, npt + 1):
            temp = ZERO
            for j in range(1, n + 1):
                temp = temp + xpt[k, j] * w[j]
            curv = curv + hcol[k] * temp * temp
        if iflag == 1:
            curv = -curv
        if curv > -gw and curv < -CONST * gw:
            scale = -gw / curv
            for i in range(1, n + 1):
                temp = xopt[i] + scale * w[i]
                xalt[i] = _max2(sl[i], _min2(su[i], temp))
            d1 = HALF * gw * scale
            cauchy = d1 * d1
        else:
            d1 = gw + HALF * curv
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
    n, npt, xpt, xopt, gopt, hq, pq, sl, su, delta, xnew, d, gnew, xbdi, s, hs, hred
):
    """Trust-region step within bounds. Port of ``trsbox.f``."""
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
                    s[i] = beta * s[i] - gnew[i]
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
                    resid = resid - d[i] * d[i]
                    ds = ds + s[i] * d[i]
                    shs = shs + s[i] * hs[i]
            if resid <= ZERO:
                state = "L90"
                continue
            temp = np.sqrt(stepsq * resid + ds * ds)
            if ds < ZERO:
                blen = (temp - ds) / stepsq
            else:
                blen = resid / (temp + ds)
            stplen = blen
            if shs > ZERO:
                stplen = _min2(blen, gredsq / shs)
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
                    crvmin = _min2(crvmin, temp)
                    if crvmin == ONEMIN:
                        crvmin = temp
                ggsav = gredsq
                gredsq = ZERO
                for i in range(1, n + 1):
                    gnew[i] = gnew[i] + stplen * hs[i]
                    if xbdi[i] == ZERO:
                        gredsq = gredsq + gnew[i] * gnew[i]
                    d[i] = d[i] + stplen * s[i]
                sdec = _max2(stplen * (ggsav - HALF * stplen * shs), ZERO)
                qred = qred + sdec
            if iact > 0:
                nact = nact + 1
                xbdi[iact] = ONE
                if s[iact] < ZERO:
                    xbdi[iact] = ONEMIN
                delsq = delsq - d[iact] * d[iact]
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
                    dredsq = dredsq + d[i] * d[i]
                    dredg = dredg + d[i] * gnew[i]
                    gredsq = gredsq + gnew[i] * gnew[i]
                    s[i] = d[i]
                else:
                    s[i] = ZERO
            itcsav = iterc
            state = "L210"
        elif state == "L120":
            iterc = iterc + 1
            temp = gredsq * dredsq - dredg * dredg
            if temp <= 1.0e-4 * qred * qred:
                state = "L190"
                continue
            temp = np.sqrt(temp)
            for i in range(1, n + 1):
                if xbdi[i] == ZERO:
                    s[i] = (dredg * d[i] - dredsq * gnew[i]) / temp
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
                    ssq = d[i] * d[i] + s[i] * s[i]
                    d1 = xopt[i] - sl[i]
                    temp = ssq - d1 * d1
                    if temp > ZERO:
                        temp = np.sqrt(temp) - s[i]
                        if angbd * temp > tempa:
                            angbd = tempa / temp
                            iact = i
                            xsav = ONEMIN
                    d1 = su[i] - xopt[i]
                    temp = ssq - d1 * d1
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
                    shs = shs + s[i] * hs[i]
                    dhs = dhs + d[i] * hs[i]
                    dhd = dhd + d[i] * hred[i]
            redmax = ZERO
            isav = 0
            redsav = ZERO
            rdprev = 0.0
            rdnext = 0.0
            iu = int(17.0 * angbd + 3.1)
            for i in range(1, iu + 1):
                angt = angbd * float(i) / float(iu)
                sth = (angt + angt) / (ONE + angt * angt)
                temp = shs + angt * (angt * dhd - dhs - dhs)
                rednew = sth * (angt * dredg - sredg - HALF * sth * temp)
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
                temp = (rdnext - rdprev) / (redmax + redmax - rdprev - rdnext)
                angt = angbd * (float(isav) + HALF * temp) / float(iu)
            cth = (ONE - angt * angt) / (ONE + angt * angt)
            sth = (angt + angt) / (ONE + angt * angt)
            temp = shs + angt * (angt * dhd - dhs - dhs)
            sdec = sth * (angt * dredg - sredg - HALF * sth * temp)
            if sdec <= ZERO:
                state = "L190"
                continue
            dredg = ZERO
            gredsq = ZERO
            for i in range(1, n + 1):
                gnew[i] = gnew[i] + (cth - ONE) * hred[i] + sth * hs[i]
                if xbdi[i] == ZERO:
                    d[i] = cth * d[i] + sth * s[i]
                    dredg = dredg + d[i] * gnew[i]
                    gredsq = gredsq + gnew[i] * gnew[i]
                hred[i] = cth * hred[i] + sth * hs[i]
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
                xnew[i] = _max2(_min2(xopt[i] + d[i], su[i]), sl[i])
                if xbdi[i] == ONEMIN:
                    xnew[i] = sl[i]
                if xbdi[i] == ONE:
                    xnew[i] = su[i]
                d[i] = xnew[i] - xopt[i]
                dsq = dsq + d[i] * d[i]
            return dsq, crvmin
        elif state == "L210":
            ih = 0
            for j in range(1, n + 1):
                hs[j] = ZERO
                for i in range(1, j + 1):
                    ih = ih + 1
                    if i < j:
                        hs[j] = hs[j] + hq[ih] * s[i]
                    hs[i] = hs[i] + hq[ih] * s[j]
            for k in range(1, npt + 1):
                if pq[k] != ZERO:
                    temp = ZERO
                    for j in range(1, n + 1):
                        temp = temp + xpt[k, j] * s[j]
                    temp = temp * pq[k]
                    for i in range(1, n + 1):
                        hs[i] = hs[i] + temp * xpt[k, i]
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
            distsq = distsq + xpt[k, j] * xpt[k, j]
        sumpq = sumpq + pq[k]
        w[ndim + k] = distsq
        winc = _max2(winc, distsq)
        for j in range(1, nptm + 1):
            zmat[k, j] = ZERO
    ih = 0
    for j in range(1, n + 1):
        w[j] = HALF * sumpq * xopt[j]
        for k in range(1, npt + 1):
            w[j] = w[j] + pq[k] * xpt[k, j]
        for i in range(1, j + 1):
            ih = ih + 1
            hq[ih] = hq[ih] + w[i] * xopt[j] + w[j] * xopt[i]
    for j in range(1, n + 1):
        xbase[j] = xbase[j] + xopt[j]
        sl[j] = sl[j] - xopt[j]
        su[j] = su[j] - xopt[j]
        xopt[j] = ZERO
        ptsaux[1, j] = _min2(delta, su[j])
        ptsaux[2, j] = _max2(-delta, sl[j])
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
            _bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w)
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
                        sum_ = sum_ + w[npt + j] * xpt[k, j]
                else:
                    ip = int(ptsid[k])
                    if ip > 0:
                        sum_ = w[npt + ip] * ptsaux[1, ip]
                    iq = int(float(np_) * ptsid[k] - float(ip * np_))
                    if iq > 0:
                        iw = 1
                        if ip == 0:
                            iw = 2
                        sum_ = sum_ + w[npt + iq] * ptsaux[iw, iq]
                w[k] = HALF * sum_ * sum_
            for k in range(1, npt + 1):
                sum_ = ZERO
                for j in range(1, n + 1):
                    sum_ = sum_ + bmat[k, j] * w[npt + j]
                vlag[k] = sum_
            beta = ZERO
            for j in range(1, nptm + 1):
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = sum_ + zmat[k, j] * w[k]
                beta = beta - sum_ * sum_
                for k in range(1, npt + 1):
                    vlag[k] = vlag[k] + sum_ * zmat[k, j]
            bsum = ZERO
            distsq = ZERO
            for j in range(1, n + 1):
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = sum_ + bmat[k, j] * w[k]
                jp = j + npt
                bsum = bsum + sum_ * w[jp]
                for ip in range(npt + 1, ndim + 1):
                    sum_ = sum_ + bmat[ip, j] * w[ip]
                bsum = bsum + sum_ * w[jp]
                vlag[jp] = sum_
                distsq = distsq + xpt[knew, j] * xpt[knew, j]
            beta = HALF * distsq * distsq + beta - bsum
            vlag[kopt] = vlag[kopt] + ONE
            denom = ZERO
            vlmxsq = ZERO
            for k in range(1, npt + 1):
                if ptsid[k] != ZERO:
                    hdiag = ZERO
                    for j in range(1, nptm + 1):
                        hdiag = hdiag + zmat[k, j] * zmat[k, j]
                    den = beta * hdiag + vlag[k] * vlag[k]
                    if den > denom:
                        kold = k
                        denom = den
                vlmxsq = _max2(vlmxsq, vlag[k] * vlag[k])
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
                hq[ih] = hq[ih] + temp * w[i]
        pq[kpt] = ZERO
        ip = int(ptsid[kpt])
        iq = int(float(np_) * ptsid[kpt] - float(ip * np_))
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
            vquad = vquad + xp * (gopt[ip] + HALF * xp * hq[ihp])
        if iq > 0:
            ihq = (iq + iq * iq) // 2
            vquad = vquad + xq * (gopt[iq] + HALF * xq * hq[ihq])
            if ip > 0:
                iw = _max2(ihp, ihq) - abs(ip - iq)
                vquad = vquad + xp * xq * hq[iw]
        for k in range(1, npt + 1):
            temp = ZERO
            if ip > 0:
                temp = temp + xp * xpt[k, ip]
            if iq > 0:
                temp = temp + xq * xpt[k, iq]
            vquad = vquad + HALF * pq[k] * temp * temp
        for i in range(1, n + 1):
            w[i] = _min2(_max2(xl[i], xbase[i] + xpt[kpt, i]), xu[i])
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
            gopt[i] = gopt[i] + diff * bmat[kpt, i]
        for k in range(1, npt + 1):
            sum_ = ZERO
            for j in range(1, nptm + 1):
                sum_ = sum_ + zmat[k, j] * zmat[kpt, j]
            temp = diff * sum_
            if ptsid[k] == ZERO:
                pq[k] = pq[k] + temp
            else:
                ip_k = int(ptsid[k])
                iq_k = int(float(np_) * ptsid[k] - float(ip_k * np_))
                ihq_k = (iq_k * iq_k + iq_k) // 2
                if ip_k == 0:
                    hq[ihq_k] = hq[ihq_k] + temp * (ptsaux[2, iq_k] * ptsaux[2, iq_k])
                else:
                    ihp_k = (ip_k * ip_k + ip_k) // 2
                    hq[ihp_k] = hq[ihp_k] + temp * (ptsaux[1, ip_k] * ptsaux[1, ip_k])
                    if iq_k > 0:
                        hq[ihq_k] = hq[ihq_k] + temp * (
                            ptsaux[1, iq_k] * ptsaux[1, iq_k]
                        )
                        iw = _max2(ihp_k, ihq_k) - abs(iq_k - ip_k)
                        hq[iw] = hq[iw] + temp * ptsaux[1, ip_k] * ptsaux[1, iq_k]
        ptsid[kpt] = ZERO
    return nf, kopt, _NLOPT_SUCCESS


_rs_bobyqb = rs_fn("bobyqa_bobyqb")
_lmer_cond_var_rs = rs_fn("lmer_cond_var")


def _bobyqa_bobyqb(
    calfun, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su, stop=None
):
    """Main BOBYQA iteration loop. ``stop=None`` is minqa's ``bobyqb.f``
    (glmer's ``bobyqa``); an :class:`_NloptStopInfo` makes it NLopt's
    ``bobyqb_`` (lme4's default ``nloptwrap``), whose differences are its
    stopping tests (maxeval, ``minf_max``, the ``ftol`` test after an
    improving step), the exit on an infinite ZMAT product, the bound snap in
    ``altmov_``, and the final X taken from XOPT unconditionally.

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
        )
        x[1:] = xr
        return x, f, nf, code
    outer = np.geterr()

    def objective(xs):
        with np.errstate(**outer):
            return calfun(xs)

    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        return _bobyqa_bobyqb_py(
            objective, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su, stop
        )


def _bobyqa_bobyqb_py(calfun, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su, stop):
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
        xoptsq = xoptsq + xopt[i] * xopt[i]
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
                            gopt[j] = gopt[j] + hq[ih] * xopt[i]
                        gopt[i] = gopt[i] + hq[ih] * xopt[j]
                if nf > npt:
                    for k in range(1, npt + 1):
                        temp = ZERO
                        for j in range(1, n + 1):
                            temp = temp + xpt[k, j] * xopt[j]
                        temp = pq[k] * temp
                        for i in range(1, n + 1):
                            gopt[i] = gopt[i] + temp * xpt[k, i]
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
            )
            for jj in range(1, n + 1):
                w[jj] = gnew[jj]
            dnorm = _min2(delta, np.sqrt(dsq))
            if dnorm < HALF * rho:
                ntrits = -1
                d1 = TEN * rho
                distsq = d1 * d1
                if nf <= nfsav + 2:
                    state = "L650"
                    continue
                errbig = _max2(_max2(diffa, diffb), diffc)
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
                            curv = curv + pq[k] * (xpt[k, j] * xpt[k, j])
                        bdtest = bdtest + HALF * curv * rho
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
                        sum_ = sum_ + xpt[k, i] * xopt[i]
                    w[npt + k] = sum_
                    temp = fracsq - HALF * sum_
                    for i in range(1, n + 1):
                        w[i] = bmat[k, i]
                        vlag[i] = sum_ * xpt[k, i] + temp * xopt[i]
                        ip = npt + i
                        for j in range(1, i + 1):
                            bmat[ip, j] = bmat[ip, j] + w[i] * vlag[j] + vlag[i] * w[j]
                for jj in range(1, nptm + 1):
                    sumz = ZERO
                    sumw = ZERO
                    for k in range(1, npt + 1):
                        sumz = sumz + zmat[k, jj]
                        vlag[k] = w[npt + k] * zmat[k, jj]
                        sumw = sumw + vlag[k]
                    for j in range(1, n + 1):
                        sum_ = (fracsq * sumz - HALF * sumw) * xopt[j]
                        for k in range(1, npt + 1):
                            sum_ = sum_ + vlag[k] * xpt[k, j]
                        w[j] = sum_
                        for k in range(1, npt + 1):
                            bmat[k, j] = bmat[k, j] + sum_ * zmat[k, jj]
                    for i in range(1, n + 1):
                        ip = i + npt
                        temp = w[i]
                        for j in range(1, i + 1):
                            bmat[ip, j] = bmat[ip, j] + temp * w[j]
                ih = 0
                for j in range(1, n + 1):
                    w[j] = -HALF * sumpq * xopt[j]
                    for k in range(1, npt + 1):
                        w[j] = w[j] + pq[k] * xpt[k, j]
                        xpt[k, j] = xpt[k, j] - xopt[j]
                    for i in range(1, j + 1):
                        ih = ih + 1
                        hq[ih] = hq[ih] + w[i] * xopt[j] + xopt[i] * w[j]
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
                    xoptsq = xoptsq + xopt[i] * xopt[i]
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
                    suma = suma + xpt[k, j] * d[j]
                    sumb = sumb + xpt[k, j] * xopt[j]
                    sum_ = sum_ + bmat[k, j] * d[j]
                w[k] = suma * (HALF * suma + sumb)
                vlag[k] = sum_
                w[npt + k] = suma
            beta = ZERO
            for jj in range(1, nptm + 1):
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = sum_ + zmat[k, jj] * w[k]
                beta = beta - sum_ * sum_
                for k in range(1, npt + 1):
                    vlag[k] = vlag[k] + sum_ * zmat[k, jj]
            dsq = ZERO
            bsum = ZERO
            dx = ZERO
            for j in range(1, n + 1):
                dsq = dsq + d[j] * d[j]
                sum_ = ZERO
                for k in range(1, npt + 1):
                    sum_ = sum_ + w[k] * bmat[k, j]
                bsum = bsum + sum_ * d[j]
                jp = npt + j
                for i in range(1, n + 1):
                    sum_ = sum_ + bmat[jp, i] * d[i]
                vlag[jp] = sum_
                bsum = bsum + sum_ * d[j]
                dx = dx + d[j] * xopt[j]
            beta = dx * dx + dsq * (xoptsq + dx + dx + HALF * dsq) + beta - bsum
            vlag[kopt] = vlag[kopt] + ONE
            if ntrits == 0:
                denom = vlag[knew] * vlag[knew] + alpha * beta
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
                        hdiag = hdiag + zmat[k, jj] * zmat[k, jj]
                    den = beta * hdiag + vlag[k] * vlag[k]
                    distsq = ZERO
                    for j in range(1, n + 1):
                        d1 = xpt[k, j] - xopt[j]
                        distsq = distsq + d1 * d1
                    d1 = distsq / delsq
                    temp = _max2(ONE, d1 * d1)
                    if temp * den > scaden:
                        scaden = temp * den
                        knew = k
                        denom = den
                    biglsq = _max2(biglsq, temp * (vlag[k] * vlag[k]))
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
                x[i] = _min2(_max2(xl[i], xbase[i] + xnew[i]), xu[i])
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
                vquad = vquad + d[j] * gopt[j]
                for i in range(1, j + 1):
                    ih = ih + 1
                    temp = d[i] * d[j]
                    if i == j:
                        temp = HALF * temp
                    vquad = vquad + hq[ih] * temp
            for k in range(1, npt + 1):
                vquad = vquad + HALF * pq[k] * (w[npt + k] * w[npt + k])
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
                    delta = _min2(HALF * delta, dnorm)
                elif ratio <= 0.7:
                    delta = _max2(HALF * delta, dnorm)
                else:
                    delta = _max2(HALF * delta, dnorm + dnorm)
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
                            hdiag = hdiag + zmat[k, jj] * zmat[k, jj]
                        den = beta * hdiag + vlag[k] * vlag[k]
                        distsq = ZERO
                        for j in range(1, n + 1):
                            d1 = xpt[k, j] - xnew[j]
                            distsq = distsq + d1 * d1
                        d1 = distsq / delsq
                        temp = _max2(ONE, d1 * d1)
                        if temp * den > scaden:
                            scaden = temp * den
                            knew = k
                            denom = den
                        biglsq = _max2(biglsq, temp * (vlag[k] * vlag[k]))
                    if scaden <= HALF * biglsq:
                        knew = ksav
                        denom = densav
            _bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w)
            ih = 0
            pqold = pq[knew]
            pq[knew] = ZERO
            for i in range(1, n + 1):
                temp = pqold * xpt[knew, i]
                for j in range(1, i + 1):
                    ih = ih + 1
                    hq[ih] = hq[ih] + temp * xpt[knew, j]
            for jj in range(1, nptm + 1):
                temp = diff * zmat[knew, jj]
                for k in range(1, npt + 1):
                    pq[k] = pq[k] + temp * zmat[k, jj]
            fval[knew] = f
            for i in range(1, n + 1):
                xpt[knew, i] = xnew[i]
                w[i] = bmat[knew, i]
            singular = False
            for k in range(1, npt + 1):
                suma = ZERO
                for jj in range(1, nptm + 1):
                    suma = suma + zmat[knew, jj] * zmat[k, jj]
                if nlopt and math.isinf(suma):
                    singular = True
                    break
                sumb = ZERO
                for j in range(1, n + 1):
                    sumb = sumb + xpt[k, j] * xopt[j]
                temp = suma * sumb
                for i in range(1, n + 1):
                    w[i] = w[i] + temp * xpt[k, i]
            if singular:
                ierr = _NLOPT_ROUNDOFF_LIMITED
                state = "L720"
                continue
            for i in range(1, n + 1):
                gopt[i] = gopt[i] + diff * w[i]
            if f < fopt:
                kopt = knew
                xoptsq = ZERO
                ih = 0
                for j in range(1, n + 1):
                    xopt[j] = xnew[j]
                    xoptsq = xoptsq + xopt[j] * xopt[j]
                    for i in range(1, j + 1):
                        ih = ih + 1
                        if i < j:
                            gopt[j] = gopt[j] + hq[ih] * d[i]
                        gopt[i] = gopt[i] + hq[ih] * d[j]
                for k in range(1, npt + 1):
                    temp = ZERO
                    for j in range(1, n + 1):
                        temp = temp + xpt[k, j] * d[j]
                    temp = pq[k] * temp
                    for i in range(1, n + 1):
                        gopt[i] = gopt[i] + temp * xpt[k, i]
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
                        sum_ = sum_ + zmat[k, j] * vlag[k]
                    for k in range(1, npt + 1):
                        w[k] = w[k] + sum_ * zmat[k, j]
                for k in range(1, npt + 1):
                    sum_ = ZERO
                    for j in range(1, n + 1):
                        sum_ = sum_ + xpt[k, j] * xopt[j]
                    w[k + npt] = w[k]
                    w[k] = sum_ * w[k]
                gqsq = ZERO
                gisq = ZERO
                for i in range(1, n + 1):
                    sum_ = ZERO
                    for k in range(1, npt + 1):
                        sum_ = sum_ + bmat[k, i] * vlag[k] + xpt[k, i] * w[k]
                    if xopt[i] == sl[i]:
                        d1 = _min2(ZERO, gopt[i])
                        gqsq = gqsq + d1 * d1
                        d1 = _min2(ZERO, sum_)
                        gisq = gisq + d1 * d1
                    elif xopt[i] == su[i]:
                        d1 = _max2(ZERO, gopt[i])
                        gqsq = gqsq + d1 * d1
                        d1 = _max2(ZERO, sum_)
                        gisq = gisq + d1 * d1
                    else:
                        gqsq = gqsq + gopt[i] * gopt[i]
                        gisq = gisq + sum_ * sum_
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
            if f <= fopt + TENTH * vquad:
                state = "L60"
                continue
            d1 = TWO * delta
            d2 = TEN * rho
            distsq = _max2(d1 * d1, d2 * d2)
            state = "L650"
        elif state == "L650":
            knew = 0
            for k in range(1, npt + 1):
                sum_ = ZERO
                for j in range(1, n + 1):
                    d1 = xpt[k, j] - xopt[j]
                    sum_ = sum_ + d1 * d1
                if sum_ > distsq:
                    knew = k
                    distsq = sum_
            if knew > 0:
                dist = np.sqrt(distsq)
                if ntrits == -1:
                    delta = _min2(TENTH * delta, HALF * dist)
                    if delta <= 1.5 * rho:
                        delta = rho
                ntrits = 0
                adelt = _max2(_min2(TENTH * dist, delta), rho)
                dsq = adelt * adelt
                state = "L90"
                continue
            if ntrits == -1:
                state = "L680"
                continue
            if ratio > ZERO:
                state = "L60"
                continue
            if _max2(delta, dnorm) > rho:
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
                delta = _max2(delta, rho)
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
        for i in range(1, n + 1):
            x[i] = _min2(_max2(xl[i], xbase[i] + xopt[i]), xu[i])
            if xopt[i] == sl[i]:
                x[i] = xl[i]
            if xopt[i] == su[i]:
                x[i] = xu[i]
        f_out = fval[kopt]
    else:
        f_out = f if f is not None else fval[kopt]
    return x, f_out, nf, ierr


def _bobyqa_start(n, x, xl, xu, rhobeg, sl, su):
    """The bound check and initial X of ``bobyqa.f`` (NLopt's ``bobyqa()`` is
    the same): each X(J) closer than ``rhobeg`` to a bound moves onto it or
    ``rhobeg`` inside it, and SL/SU get the bounds relative to X. Returns the
    first J (1-based) whose range is below ``2 * rhobeg``, else 0; X, SL and
    SU are written for the J before it."""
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
                su[j] = _max2(xu[j] - x[j], rhobeg)
        elif su[j] <= rhobeg:
            if su[j] <= 0.0:
                x[j] = xu[j]
                sl[j] = -temp
                su[j] = 0.0
            else:
                x[j] = xu[j] - rhobeg
                sl[j] = _min2(xl[j] - x[j], -rhobeg)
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
    known = ("npt", "rhobeg", "rhoend", "iprint", "maxfun", "obstop", "force.start")
    ctrl = dict(control or {})
    if any(k not in known for k in ctrl):
        warnings.warn("unused control arguments ignored", stacklevel=2)
    npt = ctrl.get("npt", min(n + 2, 2 * n))
    rhobeg = ctrl.get("rhobeg")
    rhoend = ctrl.get("rhoend")
    maxfun = int(ctrl.get("maxfun", 10000))
    obstop = bool(ctrl.get("obstop", True))
    force_start = bool(ctrl.get("force.start", False))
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
    if (
        np.all(np.isfinite(upper))
        and np.all(np.isfinite(lower))
        and np.all(par >= lower)
        and np.all(par <= upper)
        and not force_start
    ):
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

    feval = 0
    dbl_max = float(np.finfo(float).max)

    def calfun(x):
        nonlocal feval
        feval += 1
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite x values not allowed in calfun")
        f = float(fn(np.array(x, dtype=float)))
        return f if math.isfinite(f) else dbl_max

    # bobyqa.f: the NPT check, then the bound check and initial X.
    x = np.concatenate(([0.0], par))
    xl = np.concatenate(([0.0], lower))
    xu = np.concatenate(([0.0], upper))
    if npt < n + 2 or npt > ((n + 2) * (n + 1)) // 2:
        ierr = 10
    else:
        sl = np.zeros(n + 1)
        su = np.zeros(n + 1)
        if _bobyqa_start(n, x, xl, xu, rhobeg, sl, su):
            ierr = 20
        else:
            x, _f, _nf, ierr = _bobyqa_bobyqb(
                calfun, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su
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
# References:
# - ``/tmp/lme4/src/optimizer.cpp`` — C++ implementation.
# - ``/tmp/lme4/src/optimizer.h`` — header with ``nm_status``/``nm_stage``
#   enums and the heuristic constants.
# - ``/tmp/lme4/R/optimizer.R`` — R wrapper exposing ``Nelder_Mead()``.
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
        Per-coordinate absolute xtol. Defaults to ``|xstep| * 5e-4``
        matching the R wrapper at optimizer.R:6.
    xtol_rel, ftol_abs, ftol_rel
        Relative/absolute tolerances. ``ftol_*`` are stored but never
        consulted by the C++ implementation — included for API parity.
    maxeval
        Maximum function evaluations. Default 10000 (R wrapper default).
    minf_max
        Optimizer terminates when the function dips below this.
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
    ):
        lb = np.asarray(lb, dtype=float)
        ub = np.asarray(ub, dtype=float)
        xstep = np.asarray(xstep, dtype=float)
        x0 = np.asarray(x0, dtype=float)
        n = x0.size
        if lb.size != n or ub.size != n or xstep.size != n:
            raise ValueError(
                f"lb/ub/xstep/x0 size mismatch: {lb.size}/{ub.size}/{xstep.size}/{n}"
            )
        if np.any(x0 - lb < 0) or np.any(ub - x0 < 0):
            raise ValueError("initial x0 is not a feasible point")
        if np.any(xstep == 0):
            raise ValueError("xstep must be nonzero for every coordinate")
        if xtol_abs is None:
            xtol_abs = np.abs(xstep) * 5e-4
        xtol_abs = np.asarray(xtol_abs, dtype=float)
        if xtol_abs.size != n:
            raise ValueError(f"xtol_abs size {xtol_abs.size} != n={n}")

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
        self.vals = np.full(n + 1, np.finfo(float).min, dtype=float)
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

        Port of ``Nelder_Mead::newf`` (optimizer.cpp:101-141).
        """
        self.nevals += 1
        if self.force_stop:
            return NMStatus.forced
        if f < self.minf:
            self.minf = f
            self.x = self.xeval_.copy()
            if self.minf < self.minf_max:
                return NMStatus.minf_max
        if self.maxeval > 0 and self.nevals > self.maxeval:
            return NMStatus.evals
        if self.init_pos <= self.n:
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
        (optimizer.cpp:167-192)."""
        self._il = int(np.argmin(self.vals))
        self._fl = float(self.vals[self._il])
        self._ih = int(np.argmax(self.vals))
        self._fh = float(self.vals[self._ih])
        self.c = (self.pts.sum(axis=1) - self.pts[:, self._ih]) / self.n
        deviations = np.abs(self.pts - self.c[:, None]).max(axis=1)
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
                target = np.empty(self.n)
                if not self._reflectpt(target, best, -_NM_DELTA, self.pts[:, i]):
                    return NMStatus.xcvg
                self.pts[:, i] = target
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


def _lme4_nelder_mead(fn, par, lower=-math.inf, upper=math.inf, control=None):
    """lme4's ``Nelder_Mead()`` (``R/optimizer.R``) over :class:`NelderMead`.

    ``control`` takes R's names: ``xst`` (default 0.02 per coordinate), ``xt``
    (default ``xst * 5e-4``), ``verbose``, ``iprint``, ``maxfun``,
    ``FtolAbs``, ``FtolRel``, ``XtolRel``, ``MinfMax``, ``warnOnly``.
    ``XtolRel`` is accepted and not used: the R wrapper never passes it to
    the C++ optimizer, which keeps ``nl_stop``'s 1e-7. Returns R's list as a
    dict: ``fval``, ``par``, ``convergence``, ``NM.result``, ``message``,
    ``control`` and ``feval`` (the number of evaluations).
    """
    par = np.array(par, dtype=float).ravel()
    n = par.size
    lower = np.resize(np.array(lower, dtype=float).ravel(), n)
    upper = np.resize(np.array(upper, dtype=float).ravel(), n)
    control = dict(control or {})
    xst = control.pop("xst", None)
    xst = np.full(n, 0.02) if xst is None else np.array(xst, dtype=float).ravel()
    xt = control.pop("xt", None)
    xt = xst * 5e-4 if xt is None else np.array(xt, dtype=float).ravel()
    verbose = control.pop("verbose", None)
    if verbose is None:
        verbose = 0
    if control.get("iprint") is None:
        control["iprint"] = {0: 0, 1: 20, 2: 10, 3: 1}[min(int(verbose), 3)]
    if xst.size != n or np.any(xst == 0) or xt.size != n:
        raise ValueError("length(xst) == n, all(xst != 0), length(xt) == n is not TRUE")
    if not (
        n > 0
        and np.all(lower < upper)
        and np.all(par >= lower)
        and np.all(par <= upper)
        and np.all(np.isfinite(par))
        and np.all(xt > 0)
    ):
        raise ValueError("NelderMead$new: the bounds, x0 or xt are not valid")
    known = ("iprint", "maxfun", "FtolAbs", "FtolRel", "XtolRel", "MinfMax", "warnOnly")
    if any(k not in known for k in control):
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
    cc.update({k: v for k, v in control.items() if k in known})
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
    its NA check. Returns R's list as a dict: ``par``, ``fval``, ``feval``
    (NLopt's count), ``conv`` (the status when negative or 5, else 0) and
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
    res = _nlopt_ln_bobyqa(
        fn,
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
    ``messages`` and, for a positive definite ``H``, ``cond.H``."""
    res = {"code": [], "messages": []}
    H = np.asarray(H, dtype=float)
    if not np.all(np.isfinite(H)):
        # eigen() stops on infinite or missing values.
        res["code"] = [-6]
        res["messages"] = ["Problem with Hessian check (infinite or missing values?)"]
    else:
        evd = np.linalg.eigvalsh(H)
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
                    np.linalg.cholesky(H)
                except np.linalg.LinAlgError:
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
    ``lbound``, which glmer's ``rho$lower`` (θ and β) never is. Each message
    is emitted at its action level. Returns R's ``res`` as a dict (``code``,
    ``messages``, either absent when unset) or ``None`` where R bails out.
    """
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
    is_singular = min(np.min(coefs - lbound), np.min(ubound - coefs)) < ccl["tol"]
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
            # solve(chol(Hessian), gradient): chol() reads the upper triangle.
            R = np.linalg.cholesky(np.triu(hessian).T + np.triu(hessian, 1)).T
            scgrad = np.linalg.solve(R, gradient)
            failed = bool(np.any(np.isnan(scgrad)))
        except np.linalg.LinAlgError:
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
            max_rel_grad = float(np.max(np.abs(gradient / coefs)))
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


def _check_zrank(Z, n: int, ctrl: dict, non_small=1e6, allow_n=False) -> list:
    """lme4's ``checkZrank`` (modular.R): rank(Z) against the number of
    observations, opt-in (``check.nobs.vs.rankZ`` defaults to ``"ignore"``);
    the ``*Small`` levels skip a Z with more than ``non_small`` entries.
    The rank is numpy's SVD rank of the dense Z, where lme4 takes Matrix's
    ``rankMatrix(method = "qr")``."""
    cstr = "check.nobs.vs.rankZ"
    cc = ctrl.get(cstr)
    if not _do_check(cc):
        return []
    _check_ctrl_levels(cstr, cc, small_ok=True)
    if "Small" in cc and Z.shape[0] * Z.shape[1] > non_small:
        return []
    rank_z = int(np.linalg.matrix_rank(_as_dense(Z)))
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


def _check_response(y: np.ndarray, ctrl: dict) -> list:
    """lme4's ``checkResponse`` (modular.R), run by ``mkGlmerDevfun`` only:
    a GLMM's response must take at least two values."""
    cstr = "check.response.not.const"
    cc = ctrl.get(cstr)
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
                    print("some theta parameters on the boundary, restarting")
                opt = _optwrap(
                    optimizer, devfun, opt["par"], lower, upper, control, **kw
                )
    if boundary_tol > 0:
        return _check_boundary(devfun, opt, lower, upper, boundary_tol)
    return opt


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
    2 * tol`` as ``initCtrl``). ``optTheta`` then runs R's ``optimize`` —
    ``Brent_fmin`` over ``interval`` (default ``log(θ) + c(-3, 3)``) and one
    more evaluation at the minimum — on ``-2 log L`` of the fit at
    ``exp(t)``, each fit's warnings and messages held back and those of the
    last re-emitted. The last fit is returned, ``m._nb_theta`` its θ and
    ``m._nb_nevals`` the number of fits, with ``npar`` counting θ (as
    ``npar.merMod`` does for this family).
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

    def nbfun(t):
        nonlocal nevals
        msgs: list[str] = []
        with (
            warnings.catch_warnings(record=True) as caught,
            handling_messages(msgs.append),
        ):
            warnings.simplefilter("always")
            fit = gmm(formula, data, family=_family_mod.nb(theta=math.exp(t)), **kw)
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
    m._nb_theta = math.exp(t_min)
    m._nb_nevals = nevals
    m.npar = m.npar + 1
    m.df_resid = m.n - m.npar
    m.AIC = m.deviance_laplace + 2.0 * m.npar
    m.BIC = m.deviance_laplace + np.log(m.n) * m.npar
    return m


def _simulate_family_draw(rng, family, ftd, wts, sigma, prior_weights):
    """lme4's per-family ``*_simfun`` (predict.R) as ``simulate.merMod`` calls
    it, ``sfun(object, nsim = 1, ftd = rep_len(musim, n*nsim), wts = weights)``:
    one response per element of ``ftd``, ``wts`` recycled over it, on R's
    nmath samplers. ``prior_weights`` is ``weights(object)``, which the
    Poisson simfun reads in place of ``wts``. A binomial draw is returned as a
    proportion of its ``wts`` trials.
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
        return rng.rbinom_n(w, ftd) / w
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
        a = np.empty_like(y)
        for lev in np.unique(codes).tolist():
            idx = np.flatnonzero(codes == lev)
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
        self._offset_arg = None if offset is None else np.asarray(offset, dtype=float)
        self._weights_arg = (
            None if weights is None else np.asarray(weights, dtype=float)
        )
        self._contrasts_arg = contrasts
        self._control_arg = control

        ctrl = (
            _normalize_lmer_control(control)
            if _is_gaussian_id
            else _normalize_glmer_control(control)
        )

        if subset is not None:
            data = _apply_subset(data, subset)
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
        _n_rows_before_na = data.height
        d = prepare_design(formula, data, contrasts=contrasts)
        if na_action == "na.fail" and d.data.height < _n_rows_before_na:
            raise ValueError(
                f"missing values in object ({_n_rows_before_na - d.data.height} "
                f"row(s) dropped due to NA); pass na_action='na.omit' to drop "
                f"them silently."
            )
        self._na_exclude_mask = None
        if na_action == "na.exclude" and d.data.height < data.height:
            import re as _re

            from ..formula import referenced_columns

            lhs = formula.split("~", 1)[0]
            lhs_cols = set(_re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", lhs))
            _ref = [
                c
                for c in (set(referenced_columns(d.expanded)) | lhs_cols)
                if c in data.columns
            ]
            if _ref:
                self._na_exclude_mask = (
                    data.select(pl.any_horizontal([pl.col(c).is_null() for c in _ref]))
                    .to_series()
                    .to_numpy()
                )
        if not d.expanded.bars:
            raise ValueError(
                f"gmm requires at least one random-effect bar; got formula={formula!r}"
            )
        re = materialize_bars(d.expanded, d.data)
        y = _coerce_response(d.y, family)

        n = len(y)
        off = np.zeros(n)
        for off_node in d.expanded.offsets:
            off = off + _eval_atom(off_node, d.data).values.flatten().astype(float)
        if offset is not None:
            offset_arr = np.asarray(offset, dtype=float)
            if offset_arr.shape != (n,):
                raise ValueError(
                    f"offset= must have length {n}; got {offset_arr.shape}"
                )
            off = off + offset_arr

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

        if not _is_gaussian_id:
            _check_response(y, ctrl)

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
            y=y,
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
            data=d.data,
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
        "REML",
        "_nAGQ",
        "_offset_arg",
        "_weights_arg",
        "_contrasts_arg",
        "_control_arg",
        "_na_exclude_mask",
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

        vv = np.array(self._vcov_beta_arr, dtype=float)
        other = [j for j in range(len(cols)) if j != icpt]
        if icpt is not None and ce is not None and other == idx:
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
        else:
            T = np.eye(len(cols))
            T[idx, idx] = 1.0 / s_v
            if icpt is not None and ce is not None:
                T[icpt, idx] = -c_v / s_v
            vv = T @ vv @ T.T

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
        sqrt_w = None
        if inputs.weights is not None:
            w_arr = np.asarray(inputs.weights, dtype=float)
            if w_arr.shape != (len(inputs.y),):
                raise ValueError(
                    f"weights= must have length {len(inputs.y)}; got "
                    f"{tuple(w_arr.shape)}"
                )
            if np.any(w_arr < 0):
                raise ValueError("weights= must be non-negative")
            sqrt_w = np.sqrt(w_arr)
        self._sqrt_w = sqrt_w
        self._log_det_weights = (
            0.0 if sqrt_w is None else float(np.sum(np.log(w_arr[w_arr > 0])))
        )

        re = inputs.re_terms
        X_df = inputs.X_df
        y = inputs.y
        X = X_df.to_numpy().astype(float)
        Z = re.Z
        n, p = X.shape
        q = Z.shape[1]
        off = inputs.offset
        y_solve = y - off
        yw = y_solve if sqrt_w is None else y_solve * sqrt_w
        REML = inputs.reml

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
            with np.errstate(divide="ignore", invalid="ignore"):
                self.scaled_residuals = np.asarray(K.wtres) / sigma
            unsc = np.asarray(K.unsc()).reshape(p, p, order="F")
            vcov_beta = (sigma * sigma) * unsc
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
            _pearson = self.residuals if sqrt_w is None else sqrt_w * self.residuals
            with np.errstate(divide="ignore", invalid="ignore"):
                self.scaled_residuals = _pearson / sigma

            Rx_inv = solve_triangular(Rx, np.eye(p), lower=True)
            vcov_beta = sigma2 * np.einsum("ij,ik->jk", Rx_inv, Rx_inv)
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

        pred = _PredState(X, Z_sp, re)
        resp = _GlmResponse(
            family,
            y,
            weights=inputs.weights,
            offset=off,
            mustart=inputs.mustart,
            etastart=inputs.etastart,
        )
        self.y = resp.y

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
        verbose_pirls = max(0, inputs.verbose - 2)  # PIRLS prints at v > 2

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
        )
        if inputs.dev_fun_only and n_agq == 0:
            tnames = [f"theta{i + 1}" for i in range(n_theta)]
            self.devfun = _DevFunHandle(devfun_stage0, tnames, lb_theta, ub_theta)
            self._dev_fun_only = True
            return

        def make_stage1():
            # updateGlmerDevfun: lp0 again, the base offset, and for nAGQ > 1
            # the GH rule over the single scalar random-effects term.
            agq_kwargs: dict = {}
            if n_agq > 1:
                if (
                    len(re.flist_levels) != 1
                    or len(re.cnms) != 1
                    or _bar_sizes(re.cnms)[0] != 1
                ):
                    raise ValueError(
                        "nAGQ > 1 is only available for models with a single, "
                        "scalar random-effects term"
                    )
                z_csr = Z_sp.tocsr()
                if z_csr.nnz != n:
                    raise ValueError(
                        "AGQ: random-effects design is not a clean indicator "
                        "(expected one nonzero per row)"
                    )
                agq_kwargs = {
                    "gqmat": _gh_rule(n_agq),
                    "fac": z_csr.indices.astype(np.intp),
                    "n_levels": q,
                }
            return resp.offset.copy(), _glmm_devfun_factory(
                pred,
                resp,
                nagq=n_agq,
                tol_pwrss=tol_pwrss,
                maxit_pwrss=maxit_pwrss,
                verbose=verbose_pirls,
                **agq_kwargs,
            )

        def last_theta():
            return pred.theta.copy()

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
                beta_sd=lambda: _beta_sd_from_RX(pred.RX) if p > 0 else np.zeros(0),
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
        lme4conv = (
            _check_conv(
                opt["derivs"],
                opt["par"],
                inputs.check_conv or _GLMER_CHECK_CONV,
                rho_lower,
                rho_upper,
                nobs=n,
                ndim=rho_lower.size,
            )
            if inputs.calc_derivs
            else None
        )
        self._optim_stage0 = opt0 if n_agq > 0 else None
        self._optim = opt
        self._devfun_stage1 = devfun_stage1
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
            wt_res = np.asarray(resp.wt_res, dtype=float)
            pwrss = float(np.cumsum(wt_res * wt_res)[-1]) + pred.sqr_l_u(1.0)
            self.sigma = math.sqrt(pwrss / n)
            self.sigma_squared = self.sigma * self.sigma
            use_sc = 1

        # ----- SE(β̂) / vcov_beta ------------------------------------------
        # ``calc_derivs=True`` (lme4 default): use the numerical Hessian of
        # the Stage 1 deviance at the optimum. lme4's vcov.merMod
        # (lmer.R:2211-2219): ``V = solve(H)[β,β] + t(solve(H)[β,β])``
        # which is ``2·solve(H)[β,β]`` when symmetric — the H is over
        # (θ, β) and H is the Hessian of the deviance ``-2·logL`` so
        # ``Var(β) = inv(H/2) = 2·inv(H)``.
        # ``calc_derivs=False`` (or Stage 1 unavailable, e.g. nAGQ=0):
        # fall back to the Schur-complement RX, ``Var(β̂) = σ²·RX⁻ᵀ·RX⁻¹``.
        vcov_beta_hess = None
        derivs = opt.get("derivs")
        deriv_hess = derivs[1] if derivs is not None else None
        if deriv_hess is not None and p > 0 and deriv_hess.shape[0] > n_theta:
            try:
                H_inv = np.linalg.solve(deriv_hess, np.eye(deriv_hess.shape[0]))
                bb = H_inv[n_theta:, n_theta:]
                V = bb + bb.T
                eig = np.linalg.eigvalsh(0.5 * (V + V.T))
                if eig.min() > 0:
                    vcov_beta_hess = V
            except np.linalg.LinAlgError:
                vcov_beta_hess = None
        if p == 0:
            vcov_beta = np.zeros((0, 0))
            se_beta = np.zeros(0)
        elif vcov_beta_hess is not None:
            vcov_beta = vcov_beta_hess
            se_beta = np.sqrt(np.diag(vcov_beta))
        else:
            Rx_inv = solve_triangular(pred.RX, np.eye(p), lower=True)
            vcov_beta = self.sigma_squared * np.einsum("ij,ik->jk", Rx_inv, Rx_inv)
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
        self.deviance = float(resp.deviance())  # = Σ dev_resids
        self.loglike = -0.5 * laplace
        self.df_resid = n - self.npar
        self.AIC = laplace + 2.0 * self.npar
        self.BIC = laplace + np.log(n) * self.npar

        self.optinfo = _optinfo(opt, lme4conv)
        self._assert_fit_contract()

    def _deviance_residuals_signed(self) -> np.ndarray:
        """Signed √dev_resid_i — what ``residuals(m, type="deviance")`` returns."""
        rp = getattr(self, "_resp", None)
        if rp is None:
            return np.asarray(self.y, dtype=float) - np.asarray(
                self.fitted, dtype=float
            )
        return np.sign(rp.y - rp.mu) * np.sqrt(rp.deviance_residuals())

    def residuals_of(self, type: str = "deviance", scaled: bool = False) -> np.ndarray:
        """Residuals on the chosen scale — mirrors ``residuals.merMod``.

        Types:

        - ``"deviance"`` (default): signed √dev_resid_i.
        - ``"pearson"``: ``(y − μ) · √w / √V(μ)``.
        - ``"working"``: ``(y − μ) / μ_η`` (PIRLS working residual).
        - ``"response"``: ``y − μ`` on the response scale.

        ``scaled=True`` divides by σ̂ (lme4's ``residuals(., scaled=TRUE)``).

        Port of ``residuals.glmResp`` (respModule.cpp / methods.R:1310-1349).
        For Gaussian-identity (LMM, or GLMM with the trivial family), all
        four collapse to ``y − μ``.
        """
        r = self._residuals_raw(type)
        if not scaled:
            return r
        with np.errstate(divide="ignore", invalid="ignore"):
            return r / self.sigma

    def _residuals_raw(self, type: str) -> np.ndarray:
        rp = getattr(self, "_resp", None)
        if rp is None:
            y = np.asarray(self.y, dtype=float)
            mu = np.asarray(self.fitted, dtype=float)
            if type == "response" or type == "deviance" or type == "working":
                return y - mu
            if type == "pearson":
                w = getattr(self, "prior_weights", None)
                if w is None:
                    return y - mu
                return (y - mu) * np.sqrt(np.asarray(w, dtype=float))
            raise ValueError(
                f"unknown residual type {type!r}; expected one of "
                "'deviance', 'pearson', 'working', 'response'"
            )
        if type == "deviance":
            return self._deviance_residuals_signed()
        if type == "pearson":
            return (rp.y - rp.mu) * np.sqrt(rp.weights / self.family.variance(rp.mu))
        if type == "working":
            return rp.working_residuals()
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

    def _refit_theta(self, obj_fn, theta_start: np.ndarray) -> tuple[float, np.ndarray]:
        """Re-optimize θ against ``obj_fn(theta) → deviance``."""
        res = minimize(
            obj_fn,
            theta_start,
            method="L-BFGS-B",
            bounds=self._theta_bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000},
        )
        return float(res.fun), res.x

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

    def _dev_with_beta_fixed(
        self,
        j: int,
        beta_j_tgt: float,
        theta_start: np.ndarray,
    ) -> tuple[float, np.ndarray, float, np.ndarray]:
        """Min ML deviance with β_j = ``beta_j_tgt``. Trick: subtract
        ``x_j · β_j_tgt`` from y and drop column j — the remaining fit has
        the same functional form. Returns ``(dev, θ̂, σ̂, β̂)`` where β̂ is
        in the full original column order with ``β_j = beta_j_tgt``."""
        X_full = self._X_solve  # √w-scaled design (weighted profile)
        x_j = X_full[:, j]
        X_rest = np.delete(X_full, j, axis=1)
        y_adj = self._y_solve - x_j * beta_j_tgt
        XtX_rest = X_rest.T @ X_rest
        Xty_rest = X_rest.T @ y_adj
        yty_adj = float(y_adj @ y_adj)
        dev, theta_opt = self._refit_theta(
            lambda th: self._ml_deviance(
                th,
                y=y_adj,
                X=X_rest,
                XtX=XtX_rest,
                Xty=Xty_rest,
                yty=yty_adj,
            ),
            theta_start,
        )
        sigma_opt, beta_rest = self._post_refit_state(
            theta_opt,
            y=y_adj,
            X=X_rest,
            XtX=XtX_rest,
            Xty=Xty_rest,
            yty=yty_adj,
        )
        beta_opt = np.empty(self.p)
        beta_opt[j] = beta_j_tgt
        rest_idx = [k for k in range(self.p) if k != j]
        beta_opt[rest_idx] = beta_rest
        return dev, theta_opt, sigma_opt, beta_opt

    def _dev_with_sigma_fixed(
        self,
        sigma_tgt: float,
        theta_start: np.ndarray,
    ) -> tuple[float, np.ndarray, float, np.ndarray]:
        """Min ML deviance with σ = ``sigma_tgt`` (β profiles out).
        Returns ``(dev, θ̂, σ_tgt, β̂)``."""
        dev, theta_opt = self._refit_theta(
            lambda th: self._ml_deviance(th, sigma_fix=sigma_tgt),
            theta_start,
        )
        _, beta_opt = self._post_refit_state(theta_opt, sigma_fix=sigma_tgt)
        return dev, theta_opt, float(sigma_tgt), beta_opt

    def _dev_with_sd_fixed(
        self,
        slot_i: int,
        sd_tgt: float,
        sigma_start: float,
        theta_start: np.ndarray,
    ) -> tuple[float, np.ndarray, float, np.ndarray]:
        """Min ML deviance with σ_i = σ · θ[slot_i] pinned at ``sd_tgt``."""
        other = np.delete(np.arange(len(self._theta_bounds)), slot_i)
        theta_rest0 = np.asarray(theta_start, dtype=float)[other]

        sigma_lb = max(1e-8, sd_tgt / 1e4)

        def obj(x):
            sigma = x[0]
            if sigma <= 0:
                return 1e15
            theta = np.zeros(len(self._theta_bounds))
            theta[slot_i] = sd_tgt / sigma
            for k, slot in enumerate(other):
                theta[slot] = x[1 + k]
            return self._ml_deviance(theta, sigma_fix=sigma)

        x0 = np.concatenate([[max(sigma_start, sigma_lb)], theta_rest0])
        bounds = [(sigma_lb, None)] + [self._theta_bounds[k] for k in other]
        res = minimize(
            obj,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000},
        )
        theta_opt = np.zeros(len(self._theta_bounds))
        sigma_opt = float(res.x[0])
        theta_opt[slot_i] = sd_tgt / sigma_opt
        for k, slot in enumerate(other):
            theta_opt[slot] = res.x[1 + k]
        _, beta_opt = self._post_refit_state(theta_opt, sigma_fix=sigma_opt)
        return float(res.fun), theta_opt, sigma_opt, beta_opt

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

    def _variance_component_specs(
        self, prof_scale: str = "sdcor", signames: bool = True
    ) -> list[tuple]:
        """Ordered profile specs for every variance component — per bar the
        diagonal terms (SDs, or variances on the ``"varcov"`` scale) then the
        off-diagonal terms (correlations / covariances), in lme4's ``.sig0i``
        order. Each is ``(label, mle_value, fit_at_v, value_func, v_min, v_max)``;
        ``label`` is ``.sig0i`` when ``signames`` else the descriptive
        ``sd_…``/``cor_…`` (``var_…``/``cov_…``) name. ``value_func(θ, σ)`` reads
        the component off the (θ, σ) state; ``fit_at_v(v, θ_warm, σ_warm)``
        minimises the deviance with it pinned."""
        varcov = prof_scale == "varcov"
        theta_hat = np.asarray(self.theta, dtype=float)
        sigma_hat = 1.0 if self.sigma is None else float(self.sigma)
        specs: list[tuple] = []
        sig_n = 0
        theta_off = 0
        for bi, (key, _start, c, _n) in enumerate(self._bar_layout()):
            gname = key
            if gname not in self.n_groups:
                base, _, tail = key.rpartition(".")
                if tail.isdigit() and base in self.n_groups:
                    gname = base
            cnames = self._re.cnms[key]
            cnames = list(cnames) if isinstance(cnames, list) else [cnames]
            mle_par = self._prof_par(theta_hat, bi, sigma_hat, varcov)
            k = 0
            for i in range(c):  # diagonal terms
                sig_n += 1
                pre = "var" if varcov else "sd"
                lbl = f".sig{sig_n:02d}" if signames else f"{pre}_{cnames[i]}|{gname}"
                val = functools.partial(
                    self._prof_par_at, bar_idx=bi, k=k, varcov=varcov
                )
                if c == 1 and not varcov:

                    def fit(v, th, sg, _s=theta_off):
                        return self._dev_with_sd_fixed(_s, v, sg, th)

                else:

                    def fit(v, th, sg, _val=val):
                        return self._dev_with_vc_fixed(_val, v, th, sg)

                specs.append((lbl, float(mle_par[k]), fit, val, 0.0, np.inf))
                k += 1
            for j in range(c):  # off-diagonal terms
                for i in range(j + 1, c):
                    sig_n += 1
                    pre = "cov" if varcov else "cor"
                    lbl = (
                        f".sig{sig_n:02d}"
                        if signames
                        else f"{pre}_{cnames[i]}.{cnames[j]}|{gname}"
                    )
                    vmin, vmax = (-np.inf, np.inf) if varcov else (-1.0, 1.0)
                    val = functools.partial(
                        self._prof_par_at, bar_idx=bi, k=k, varcov=varcov
                    )

                    def fit(v, th, sg, _val=val):
                        return self._dev_with_vc_fixed(_val, v, th, sg)

                    mle = float(np.nan_to_num(mle_par[k]))
                    specs.append((lbl, mle, fit, val, vmin, vmax))
                    k += 1
            theta_off += c * (c + 1) // 2
        return specs

    def _prof_par_at(self, theta, sc, *, bar_idx: int, k: int, varcov: bool) -> float:
        """Entry ``k`` of :meth:`_prof_par` at ``(θ, σ)``."""
        return float(self._prof_par(theta, bar_idx, sc, varcov)[k])

    def _prof_par(self, theta, bar_idx: int, sc: float, varcov: bool) -> np.ndarray:
        """lme4's ``getProfPar`` for an unstructured bar (``Covariance.us``):
        ``getVC``'s standard deviations — the θ entry itself for one
        column, else ``sqrt(diag(S))`` with ``S = tcrossprod(L)`` — times
        the scale ``sc``, then the correlations ``(S / v / rep(v, each =
        nc))`` of the lower triangle, column by column. On the ``varcov``
        scale the correlations become ``cor * v[i] * v[j]`` and the standard
        deviations ``v * v``."""
        L = self._theta_bar_block(theta, bar_idx)
        nc = L.shape[0]
        if nc <= 1:
            vcomp = np.array([L[0, 0]], dtype=float)
            ccomp = np.empty(0)
        else:
            S = L @ L.T
            vcomp = np.sqrt(np.diag(S).copy())
            with np.errstate(invalid="ignore", divide="ignore"):
                cor = S / vcomp[:, None] / vcomp[None, :]
            ii, jj = np.tril_indices(nc, -1)
            order = np.lexsort((ii, jj))
            ccomp = cor[ii[order], jj[order]]
        vcomp = vcomp * sc
        if varcov:
            if nc > 1:
                ii, jj = np.tril_indices(nc, -1)
                order = np.lexsort((ii, jj))
                ccomp = ccomp * vcomp[ii[order]] * vcomp[jj[order]]
            vcomp = vcomp * vcomp
        return np.concatenate([vcomp, ccomp])

    def _dev_with_vc_fixed(self, vc_func, v_tgt, theta_start, sigma_start):
        """Min the full ML deviance with one variance component
        ``vc_func(θ, σ) = v_tgt`` pinned — vector-bar profiling. SLSQP over
        ``(σ, θ)`` with a single nonlinear equality. Returns ``(dev, θ̂, σ̂, β̂)``."""
        from scipy.optimize import minimize

        def obj(x):
            sigma = x[0]
            if sigma <= 0:
                return 1e15
            return self._ml_deviance(x[1:], sigma_fix=sigma)

        x0 = np.concatenate(
            [[max(float(sigma_start), 1e-6)], np.asarray(theta_start, dtype=float)]
        )
        bounds = [(1e-8, None)] + [tuple(b) for b in self._theta_bounds]
        con = {"type": "eq", "fun": lambda x: vc_func(x[1:], x[0]) - v_tgt}
        res = minimize(
            obj,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=[con],
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        theta_opt = np.asarray(res.x[1:], dtype=float)
        sigma_opt = float(res.x[0])
        _, beta_opt = self._post_refit_state(theta_opt, sigma_fix=sigma_opt)
        return float(res.fun), theta_opt, sigma_opt, beta_opt

    def _fillmat_walk(
        self,
        *,
        direction: int,
        prev_v: float,
        prev_zeta: float,
        curr_v: float,
        curr_zeta: float,
        fit_at_v,
        theta_warm: np.ndarray,
        sigma_warm: float,
        d_hat: float,
        delta: float,
        cutoff: float,
        v_min: float = -np.inf,
        v_max: float = np.inf,
        max_steps: int = 100,
        maxmult: float = 10.0,
        minstep: float = 1e-6,
    ) -> list[tuple]:
        """One-direction profile walk — port of lme4's ``fillmat`` inner
        loop in ``profile.merMod``.
        """
        out: list[tuple] = []
        for _ in range(max_steps):
            if abs(curr_zeta) >= cutoff:
                break
            if curr_v <= v_min or curr_v >= v_max:
                break

            num = curr_v - prev_v
            denom = curr_zeta - prev_zeta
            if denom == 0.0 or not np.isfinite(denom):
                step = minstep
            else:
                step = delta * num / denom
                if step < 0:
                    step = minstep
                else:
                    maxstep = maxmult * abs(num)
                    if abs(step) > maxstep:
                        step = float(np.sign(step) * maxstep)

            v_new = curr_v + float(np.sign(num)) * step
            boundary_hit = False
            if v_new <= v_min:
                v_new = v_min + 1e-6 * max(abs(step), 1e-12)
                boundary_hit = True
            elif v_new >= v_max:
                v_new = v_max - 1e-6 * max(abs(step), 1e-12)
                boundary_hit = True

            d_new, theta_new, sigma_new, beta_new = fit_at_v(
                v_new,
                theta_warm,
                sigma_warm,
            )
            if not np.isfinite(d_new):
                break
            zeta_new = direction * float(np.sqrt(max(0.0, d_new - d_hat)))
            out.append((float(v_new), float(zeta_new), theta_new, sigma_new, beta_new))

            if boundary_hit:
                break

            prev_v, prev_zeta = curr_v, curr_zeta
            curr_v, curr_zeta = v_new, zeta_new
            theta_warm, sigma_warm = theta_new, sigma_new
        return out

    def _profile_param_adaptive(
        self,
        *,
        fit_at_v,
        v_start: float,
        theta_start: np.ndarray,
        sigma_start: float,
        beta_start: np.ndarray,
        d_hat: float,
        is_var_component: bool,
        cutoff: float,
        delta: float,
        se_for_init: float = 0.0,
        v_min: float = -np.inf,
        v_max: float = np.inf,
        max_steps_per_dir: int = 100,
    ) -> list[tuple]:
        """Profile one parameter — port of lme4's per-parameter loop in
        ``profile.merMod``.
        """
        if is_var_component:
            shift_v = 0.001 if v_start == 0.0 else v_start * 1.01
        else:
            shift_v = v_start + delta * se_for_init

        d_shift, theta_shift, sigma_shift, beta_shift = fit_at_v(
            shift_v,
            theta_start.copy(),
            sigma_start,
        )
        zeta_shift = float(np.sqrt(max(0.0, d_shift - d_hat)))

        mle_tup = (
            float(v_start),
            0.0,
            theta_start.copy(),
            float(sigma_start),
            beta_start.copy(),
        )
        shift_tup = (
            float(shift_v),
            zeta_shift,
            theta_shift,
            sigma_shift,
            beta_shift,
        )

        pos = self._fillmat_walk(
            direction=+1,
            prev_v=float(v_start),
            prev_zeta=0.0,
            curr_v=float(shift_v),
            curr_zeta=zeta_shift,
            fit_at_v=fit_at_v,
            theta_warm=theta_shift,
            sigma_warm=sigma_shift,
            d_hat=d_hat,
            delta=delta,
            cutoff=cutoff,
            v_min=v_min,
            v_max=v_max,
            max_steps=max_steps_per_dir,
        )
        neg = self._fillmat_walk(
            direction=-1,
            prev_v=float(shift_v),
            prev_zeta=zeta_shift,
            curr_v=float(v_start),
            curr_zeta=0.0,
            fit_at_v=fit_at_v,
            theta_warm=theta_start.copy(),
            sigma_warm=sigma_start,
            d_hat=d_hat,
            delta=delta,
            cutoff=cutoff,
            v_min=v_min,
            v_max=v_max,
            max_steps=max_steps_per_dir,
        )
        return list(reversed(neg)) + [mle_tup, shift_tup] + pos

    def _glmm_dev_with_theta_fixed(self, slot_i, v_tgt, theta_warm, beta_warm):
        """Profile a GLMM variance component: pin ``θ[slot_i] = v_tgt`` and
        re-optimise the remaining ``(θ_{-i}, β)`` over the Stage-1 Laplace
        devfun, returning ``(dev, θ̂, σ=1, β̂)``. For a scale-known GLMM σ≡1, so
        ``θ_i`` *is* the random-effect SD (the ``.sig0i`` profile axis)."""
        devfun = self._devfun_stage1
        n_theta = len(self.theta)
        free_t = [k for k in range(n_theta) if k != slot_i]
        nf = len(free_t)

        def obj(x):
            theta = np.empty(n_theta)
            theta[slot_i] = v_tgt
            for a, k in enumerate(free_t):
                theta[k] = x[a]
            return devfun(np.concatenate([theta, x[nf:]]))

        x0 = np.concatenate(
            [np.asarray(theta_warm, float)[free_t], np.asarray(beta_warm, float)]
        )
        bounds = [self._theta_bounds[k] for k in free_t] + [(None, None)] * self.p
        res = minimize(
            obj,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500},
        )
        theta_opt = np.empty(n_theta)
        theta_opt[slot_i] = v_tgt
        for a, k in enumerate(free_t):
            theta_opt[k] = res.x[a]
        return float(res.fun), theta_opt, 1.0, res.x[nf:].copy()

    def _glmm_dev_with_beta_fixed(self, j, v_tgt, theta_warm, beta_warm):
        """Profile a GLMM fixed effect: pin ``β[j] = v_tgt`` and re-optimise
        ``(θ, β_{-j})`` over the Stage-1 Laplace devfun. Returns ``(dev, θ̂, 1, β̂)``."""
        devfun = self._devfun_stage1
        n_theta = len(self.theta)
        p = self.p
        free_b = [k for k in range(p) if k != j]

        def obj(x):
            beta = np.empty(p)
            beta[j] = v_tgt
            for a, k in enumerate(free_b):
                beta[k] = x[n_theta + a]
            return devfun(np.concatenate([x[:n_theta], beta]))

        x0 = np.concatenate(
            [np.asarray(theta_warm, float), np.asarray(beta_warm, float)[free_b]]
        )
        bounds = list(self._theta_bounds) + [(None, None)] * len(free_b)
        res = minimize(
            obj,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500},
        )
        theta_opt = res.x[:n_theta].copy()
        beta_opt = np.empty(p)
        beta_opt[j] = v_tgt
        for a, k in enumerate(free_b):
            beta_opt[k] = res.x[n_theta + a]
        return float(res.fun), theta_opt, 1.0, beta_opt

    def _profile_glmm(self, n_grid: int, alphamax: float) -> Profile:
        """Profile a **scale-known** GLMM (Poisson/Binomial) — the
        constrained-Laplace path. Mirrors the Gaussian :meth:`profile` but over
        the Stage-1 ``[θ, β]`` Laplace devfun (no residual σ axis, ``useSc=0``),
        re-optimising the free coordinates at each grid point with one pinned."""
        from ..R import distributions as _dist

        if self._devfun_stage1 is None:
            raise NotImplementedError(
                "profile() needs the Stage-1 [θ,β] Laplace devfun, which "
                "nAGQ=0 fits don't build; refit with nAGQ>=1"
            )
        d_hat = float(self._optim["fval"])
        theta_hat = self.theta.copy()
        n_theta = len(theta_hat)
        nptot = n_theta + self.p
        cutoff = float(np.sqrt(_dist.qchisq(1.0 - alphamax, nptot)))
        delta = cutoff / 8.0

        bar_keys = list(self.sd_re.keys())
        bar_labels = [f".sig{i + 1:02d}" for i in range(len(bar_keys))]
        slot_offsets = list(np.cumsum([0] + self._bar_sizes[:-1]))
        bar_slots = [int(s) for s in slot_offsets]
        param_names: list[str] = bar_labels + list(self.column_names)

        estimate: dict[str, float] = {}
        for lbl, key in zip(bar_labels, bar_keys):
            estimate[lbl] = float(self.sd_re[key][0])
        for j, name in enumerate(self.column_names):
            estimate[name] = float(self._beta_fitted()[j])

        def _state_to_row(theta_opt, sigma_opt, beta_opt) -> dict[str, float]:
            row: dict[str, float] = {}
            for lbl, slot in zip(bar_labels, bar_slots):
                row[lbl] = float(theta_opt[slot])  # σ≡1 ⇒ SD = θ
            for j, name in enumerate(self.column_names):
                row[name] = float(beta_opt[j])
            return row

        rows_by_param: dict[str, list[dict[str, float]]] = {p: [] for p in param_names}
        zetas_by_param: dict[str, np.ndarray] = {}

        def _store(samples, lbl):
            zetas_by_param[lbl] = np.array([s[1] for s in samples])
            for s in samples:
                rows_by_param[lbl].append(_state_to_row(s[2], s[3], s[4]))

        for lbl, slot_i in zip(bar_labels, bar_slots):
            samples = self._profile_param_adaptive(
                fit_at_v=lambda v, th_w, sg_w, _slot=slot_i: (
                    self._glmm_dev_with_theta_fixed(_slot, v, th_w, self._beta_fitted())
                ),
                v_start=estimate[lbl],
                theta_start=theta_hat,
                sigma_start=1.0,
                beta_start=self._beta_fitted(),
                d_hat=d_hat,
                is_var_component=True,
                cutoff=cutoff,
                delta=delta,
                v_min=0.0,
                max_steps_per_dir=n_grid,
            )
            _store(samples, lbl)

        for j, name in enumerate(self.column_names):
            se_j = float(self._se_beta[j])
            samples = self._profile_param_adaptive(
                fit_at_v=lambda v, th_w, sg_w, _j=j: self._glmm_dev_with_beta_fixed(
                    _j, v, th_w, self._beta_fitted()
                ),
                v_start=estimate[name],
                theta_start=theta_hat,
                sigma_start=1.0,
                beta_start=self._beta_fitted(),
                d_hat=d_hat,
                is_var_component=False,
                se_for_init=max(se_j, 1e-3),
                cutoff=cutoff,
                delta=delta,
                max_steps_per_dir=n_grid,
            )
            _store(samples, name)

        self._devfun_stage1(self._optim["par"])

        data: dict[str, pl.DataFrame] = {}
        for p in param_names:
            cols = {q: [r[q] for r in rows_by_param[p]] for q in param_names}
            cols["zeta"] = list(zetas_by_param[p])
            data[p] = pl.DataFrame(cols)
        return Profile(data, estimate)

    def profile(
        self,
        n_grid: int = 100,
        alphamax: float = 0.01,
        *,
        maxpts: int | None = None,
        which=None,
        signames: bool = True,
        prof_scale: str = "sdcor",
    ) -> Profile:
        """Compute profile-likelihood curves for the variance components, σ,
        and each β_j — lme4's ``profile.merMod``.

        Walks ζ adaptively from the MLE using a linear ``Δv/Δζ`` slope estimate
        from the last two points, targeting |Δζ| ≈ ``cutoff/8`` per step. The
        cutoff is ``sqrt(qchisq(1 - alphamax, nptot))`` (``nptot`` = #variance
        components + σ + p). Walking stops when |ζ| ≥ cutoff or v hits a bound.

        Both scalar ``(1|g)`` **and** vector ``(1+x|g)`` bars are supported: a
        vector bar's component SDs and correlations are profiled on the sd/cor
        scale by minimising the deviance with each pinned (a constrained
        re-optimisation of the relative-Cholesky θ).

        ``maxpts`` is R's name for ``n_grid`` (max steps/direction; takes
        precedence). ``which`` restricts profiling to a subset of parameters
        (names or 0-based indices). ``signames`` selects the variance-component
        labelling (``True`` → ``.sig0i``; ``False`` → ``sd_…``/``cor_…``).
        ``prof_scale`` ∈ ``{"sdcor"`` (SDs/correlations), ``"varcov"`` (variances/
        covariances)``}``. For REML fits we first re-fit by ML (lme4's
        convention — the LRT statistic needs ML).
        """
        from ..R import distributions as _dist

        if maxpts is not None:
            n_grid = int(maxpts)
        if prof_scale not in ("sdcor", "varcov"):
            raise ValueError("profile: prof_scale must be 'sdcor' or 'varcov'")
        if self._is_glmm():
            # unknown-scale GLMM (Gamma/IG): lme4 itself refuses to
            # profile these (profile.R:74-75); match the message verbatim so
            # confint(method="profile") raises identically.
            if not _has_no_scale(self.family):
                raise NotImplementedError(
                    "can't (yet) profile GLMMs with non-fixed scale parameters"
                )
            return self._profile_glmm(n_grid, alphamax)
        if self.REML:
            # lme4's devfun2 profiles refitML(fm).
            from ..R.model_generics import refitML

            return refitML(self).profile(
                n_grid=n_grid,
                alphamax=alphamax,
                which=which,
                signames=signames,
                prof_scale=prof_scale,
            )

        d_hat = self.deviance
        theta_hat = self.theta.copy()
        sigma_hat = self.sigma

        nptot = len(theta_hat) + 1 + self.p
        cutoff = float(np.sqrt(_dist.qchisq(1.0 - alphamax, nptot)))
        delta = cutoff / 8.0

        varcov = prof_scale == "varcov"
        vc_specs = self._variance_component_specs(
            prof_scale=prof_scale, signames=signames
        )
        param_names: list[str] = (
            [s[0] for s in vc_specs] + [".sigma"] + list(self.column_names)
        )
        if which is None:
            want = set(param_names)
        else:
            wl = [which] if isinstance(which, (str, int)) else list(which)
            want = {
                param_names[w] if isinstance(w, (int, np.integer)) else w for w in wl
            }

        estimate: dict[str, float] = {}
        for lbl, mle, _fit, _val, _vmin, _vmax in vc_specs:
            estimate[lbl] = mle
        # convParToProfPar: sc^2 on the varcov scale
        estimate[".sigma"] = sigma_hat * sigma_hat if varcov else sigma_hat
        for j, name in enumerate(self.column_names):
            estimate[name] = float(self._beta_fitted()[j])

        def _state_to_row(theta_opt, sigma_opt, beta_opt) -> dict[str, float]:
            """Map (θ̂, σ̂, β̂) at a grid point into the per-parameter row."""
            row: dict[str, float] = {}
            for lbl, _mle, _fit, val, _vmin, _vmax in vc_specs:
                row[lbl] = float(val(theta_opt, sigma_opt))
            row[".sigma"] = float(sigma_opt * sigma_opt if varcov else sigma_opt)
            for j, name in enumerate(self.column_names):
                row[name] = float(beta_opt[j])
            return row

        rows_by_param: dict[str, list[dict[str, float]]] = {p: [] for p in param_names}
        zetas_by_param: dict[str, np.ndarray] = {}

        def _samples_to_storage(samples: list[tuple], lbl: str):
            zetas_by_param[lbl] = np.array([s[1] for s in samples])
            for s in samples:
                rows_by_param[lbl].append(_state_to_row(s[2], s[3], s[4]))

        for lbl, mle, fit, _val, vmin, vmax in vc_specs:
            if lbl not in want:
                continue
            samples = self._profile_param_adaptive(
                fit_at_v=fit,
                v_start=mle,
                theta_start=theta_hat,
                sigma_start=sigma_hat,
                beta_start=self._beta_fitted(),
                d_hat=d_hat,
                is_var_component=True,
                cutoff=cutoff,
                delta=delta,
                v_min=vmin,
                v_max=vmax,
                max_steps_per_dir=n_grid,
            )
            _samples_to_storage(samples, lbl)

        if ".sigma" in want:
            samples = self._profile_param_adaptive(
                fit_at_v=lambda v, th_w, sg_w: self._dev_with_sigma_fixed(v, th_w),
                v_start=sigma_hat,
                theta_start=theta_hat,
                sigma_start=sigma_hat,
                beta_start=self._beta_fitted(),
                d_hat=d_hat,
                is_var_component=True,
                cutoff=cutoff,
                delta=delta,
                v_min=0.0,
                max_steps_per_dir=n_grid,
            )
            _samples_to_storage(samples, ".sigma")

        for j, name in enumerate(self.column_names):
            if name not in want:
                continue
            beta_j = estimate[name]
            se_j = float(self._se_beta[j])
            samples = self._profile_param_adaptive(
                fit_at_v=lambda v, th_w, sg_w, _j=j: self._dev_with_beta_fixed(
                    _j, v, th_w
                ),
                v_start=beta_j,
                theta_start=theta_hat,
                sigma_start=sigma_hat,
                beta_start=self._beta_fitted(),
                d_hat=d_hat,
                is_var_component=False,
                se_for_init=max(se_j, 1e-3),
                cutoff=cutoff,
                delta=delta,
                max_steps_per_dir=n_grid,
            )
            _samples_to_storage(samples, name)

        data: dict[str, pl.DataFrame] = {}
        for p in param_names:
            if p not in zetas_by_param:  # skipped via which=
                continue
            cols: dict[str, list[float]] = {
                q: [r[q] for r in rows_by_param[p]] for q in param_names
            }
            cols["zeta"] = list(zetas_by_param[p])
            data[p] = pl.DataFrame(cols)

        clip_zero = {s[0] for s in vc_specs if s[4] >= 0.0} | {".sigma"}
        return Profile(data, estimate, clip_zero=clip_zero)

    def _ci_param_layout(self, signames: bool = True):
        """Shared parameter-row layout for ``confint`` — the variance-component
        SD names (``.sig01``, …), then ``.sigma`` if the family carries a scale
        (``useSc``: LMM, or scale-unknown GLMM), then the fixed-effect names.
        Mirrors lme4's ``profnames(object) ++ names(fixef)``. Returns
        ``(bar_keys, vc_names, use_sc, fixef_names, all_names)``."""
        bar_keys = list(self.sd_re.keys())
        vc_names = [s[0] for s in self._variance_component_specs(signames=signames)]
        use_sc = not (self._is_glmm() and _has_no_scale(self.family))
        fixef_names = list(self.column_names)
        all_names = vc_names + ([".sigma"] if use_sc else []) + fixef_names
        return bar_keys, vc_names, use_sc, fixef_names, all_names

    @staticmethod
    def _filter_parm(df: pl.DataFrame, parm, all_names) -> pl.DataFrame:
        """Subset a CI table by ``parm`` (names or 0-based indices into
        ``all_names``); ``None`` keeps every row, preserving order."""
        if parm is None:
            return df
        if isinstance(parm, (str, int)):
            parm = [parm]
        keep = [all_names[p] if isinstance(p, (int, np.integer)) else p for p in parm]
        order = {name: i for i, name in enumerate(keep)}
        return df.filter(pl.col("parameter").is_in(keep)).sort(
            pl.col("parameter").replace_strict(order, default=10**9)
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
        oldNames: bool = True,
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

        ``parm`` restricts to a subset (names or 0-based indices). Returns a
        polars frame: a ``parameter`` column + two ``%``-labelled bound columns.

        Variance-component labelling: ``oldNames=True`` and ``signames=True``
        (both default) give lme4's ``.sig0i`` / ``.sigma`` style; setting either
        to ``False`` switches to the descriptive ``sd_<comp>|<grp>`` /
        ``cor_<c2>.<c1>|<grp>`` names. ``zeta`` overrides the ``±Φ⁻¹((1+level)/2)``
        cutoff with the supplied ζ value(s) (profile method). ``quiet`` is a
        no-op (hea prints no profiling progress).
        """
        method = str(method).lower()
        use_signames = bool(signames and oldNames)
        if method == "wald":
            return self._confint_wald(parm, level, signames=use_signames)
        if method == "profile":
            prof = self.profile(signames=use_signames)
            df = prof.confint(level=level, zeta=zeta)
            all_names = list(prof.data.keys())
            if not use_signames:  # lme4 prints "sigma" here
                df = df.with_columns(pl.col("parameter").replace({".sigma": "sigma"}))
                all_names = ["sigma" if n == ".sigma" else n for n in all_names]
            return self._filter_parm(df, parm, all_names)
        if method == "boot":
            return self._confint_boot(
                parm, level, nsim, boot_type, FUN, seed, boot_scale, use_u
            )
        raise ValueError(
            f"confint: method must be 'profile'/'Wald'/'boot'; got {method!r}"
        )

    def _confint_wald(self, parm, level: float, signames: bool = True) -> pl.DataFrame:
        """``method="Wald"`` — ``β̂ ± z·SE`` for fixed effects; ``NaN`` rows for
        the variance components / σ (confint.merMod:843-857)."""
        _, vc_names, use_sc, fixef_names, all_names = self._ci_param_layout(
            signames=signames
        )
        z = float(_nmath.qnorm5((1 + level) / 2))
        a = (1 - level) / 2
        lo_lbl, hi_lbl = f"{100 * a:.1f}%", f"{100 * (1 - a):.1f}%"
        names, los, his = [], [], []
        for nm in vc_names + ([".sigma"] if use_sc else []):
            names.append(nm)
            los.append(float("nan"))
            his.append(float("nan"))
        for j, nm in enumerate(fixef_names):
            b, se = float(self._beta[j]), float(self._se_beta[j])
            names.append(nm)
            los.append(b - z * se)
            his.append(b + z * se)
        df = pl.DataFrame({"parameter": names, lo_lbl: los, hi_lbl: his})
        return self._filter_parm(df, parm, all_names)

    def _boot_profile_stat(self, boot_scale: str = "sdcor") -> dict:
        """Default ``confint(method="boot")`` statistic — the variance-component
        SDs (``.sig0i`` [+ ``.sigma``]) and fixed effects (confint.merMod:860-866's
        bootFun). Scalar bars only (like profile).
        """
        if boot_scale not in ("sdcor", "vcov"):
            raise NotImplementedError(
                f"confint(boot_scale={boot_scale!r}) not implemented; "
                "use 'sdcor' or 'vcov'"
            )
        if any(c > 1 for c in self._bar_sizes):
            raise NotImplementedError(
                "bootstrap confint requires scalar bars (1|g); pass a custom "
                "FUN for vector bars"
            )
        bar_keys, vc_names, use_sc, fixef_names, _ = self._ci_param_layout()
        sq = boot_scale == "vcov"  # variance = sd² on the vcov scale
        out: dict[str, float] = {}
        for nm, key in zip(vc_names, bar_keys):
            sd = float(self.sd_re[key][0])
            out[nm] = sd * sd if sq else sd
        if use_sc:
            s = float(self.sigma)
            out[".sigma"] = s * s if sq else s
        for j, nm in enumerate(fixef_names):
            out[nm] = float(self._beta[j])
        return out

    def _confint_boot(
        self, parm, level, nsim, boot_type, FUN, seed, boot_scale, use_u
    ) -> pl.DataFrame:
        """``method="boot"`` — bootstrap CIs via :meth:`bootMer` (confint.merMod:859)."""
        if FUN is None:

            def FUN(x):
                return x._boot_profile_stat(boot_scale)

        bb = self.bootMer(FUN, nsim=nsim, seed=seed, use_u=use_u)
        if np.all(np.isnan(bb.t)):
            raise RuntimeError("*all* bootstrap runs failed!")
        df = bb.confint(level=level, type=boot_type)
        _, _, _, _, all_names = self._ci_param_layout()
        return self._filter_parm(df, parm, all_names)

    def _build_X_for_newdata(self, newdata: pl.DataFrame) -> np.ndarray:
        """Materialize the fixed-effect design matrix on ``newdata`` using
        the cached expanded formula. Errors if the resulting column names
        don't match the fit's — that catches the common pitfall of a
        factor column with new or missing levels in ``newdata``."""
        X_new_df = materialize(self._expanded, newdata)
        if list(X_new_df.columns) != self.column_names:
            raise ValueError(
                f"predict: newdata's design matrix columns "
                f"{list(X_new_df.columns)!r} don't match the fit's "
                f"{self.column_names!r}. This usually means a factor column "
                f"in newdata has different levels than the fit's data."
            )
        return X_new_df.to_numpy().astype(float)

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
        type: str = "response",
        allow_new_levels: bool = False,
        na_action: str = "na.pass",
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
            ``"response"`` or ``"link"``. Identical for LMMs (identity link);
            kept for R-API compatibility.
        allow_new_levels
            If ``True``, group levels in ``newdata`` that weren't in the
            fit contribute 0 to ``Zb`` (population mean). If ``False``
            (R's default), unseen levels raise.
        na_action
            ``"na.pass"`` (default) keeps every newdata row; ``"na.omit"``
            drops rows with a missing model-frame value (output covers the kept
            rows); ``"na.exclude"`` drops them for computation then pads the
            output back to the full length with ``NaN`` (R's ``napredict``).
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
        if na_action not in ("na.pass", "na.omit", "na.exclude"):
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

        def _finish(cols: dict) -> pl.DataFrame:
            if na_idx is None or na_action != "na.exclude":
                return pl.DataFrame(cols)
            keep = np.setdiff1d(np.arange(n_full), na_idx)
            out = {}
            for k, v in cols.items():
                padded = np.full(n_full, np.nan)
                padded[keep] = np.asarray(v, dtype=float)
                out[k] = padded
            return pl.DataFrame(out)

        is_glmm = self.family.name != "gaussian" or self.family.link.name != "identity"

        if (
            newdata is None
            and include_re
            and not random_only
            and not se_fit
            and newparams is None
            and re_mask is None
        ):
            if is_glmm and type == "link":
                return pl.DataFrame({"fit": self.eta.copy()})
            return pl.DataFrame({"fit": self.fitted.copy()})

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

        # se.fit is lme4's quad.tdiag(vcov_full(), cbind(Z, X)): the diagonal
        # of σ² [ZΛ X] M⁻¹ [ZΛ X]ᵀ, M the Henderson matrix
        # [[ΛᵀUᵀUΛ + I, ΛᵀUᵀV], [VᵀUΛ, VᵀV]] (U, V the weighted Z, X).
        # vcov_full builds M⁻¹ from pp's L, RZX and RX, M's block Cholesky
        # factor; through them a prediction row [a, x] contributes
        # ‖CL‖² + ‖CR‖² with CL = L⁻¹P Λᵀa and CR = RX⁻ᵀ(x − RZXᵀ CL), so the
        # rows are taken a block at a time and no n×(q+p) array is formed.
        # A GLMM reads the weighted matrices its last PIRLS step cached, as
        # vcov_full reads pp: one updateXwts behind the converged μ.
        if is_glmm:
            pp = self._pred
            F = self._chol_factor
            F.factorize((pp.lamt_ut @ pp.lamt_ut.T + pp._eye_q_sp).tocsc())
            RX, RZX = self._rx_rzx(F, pp.lamt_ut, pp.V, pp.VtV)
        else:
            F, LamtUt = self._mle_factor()
            RX, RZX = self._rx_rzx(F, LamtUt, self._X_solve, self._XtX)

        X_for_se = np.zeros((n_pred, self.p)) if random_only else X_pred
        ZL_for_se = None if Z_pred is None else csr_array(Z_pred @ Lam_eff)
        l_solve = _l_solver(F)
        var_pred = np.empty(n_pred)
        for i0, i1 in _column_blocks(n_pred, self.q):
            if ZL_for_se is None:
                CL = np.zeros((self.q, i1 - i0))
            else:
                CL = l_solve(ZL_for_se[i0:i1].T.toarray())
            CR = solve_triangular(RX.T, X_for_se[i0:i1].T - RZX.T @ CL, lower=True)
            var_pred[i0:i1] = (CL**2).sum(axis=0) + (CR**2).sum(axis=0)
        var_pred = np.maximum(self.sigma_squared * var_pred, 0.0)
        se = np.sqrt(var_pred)
        # Delta method: SE on response scale = SE on link scale · |dμ/dη|.
        # lme4 does this at predict.R:654 for isGLMM + type=="response".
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

    def _summary_parts(self, digits: int = 4) -> tuple[str, str | None, str]:
        """What ``print(summary(m))`` writes, split around the message it
        sends when the correlation matrix is not shown: ``(head, message,
        tail)``."""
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
        p = len(self.column_names)
        if p > 0:
            use_sc = not (glmm and _has_no_scale(self.family))
            mat, cl = _merprint.coef_table(self._beta, self._se_beta, glmm, use_sc)
            head += _merprint.print_coefs(mat, self.column_names, cl, digits)
            if _merprint.show_correlation(p):
                head += _merprint.prt_fixef_corr(
                    self.column_names, np.asarray(self._vcov_beta_arr, dtype=float)
                )
            else:
                msg = _merprint.corr_not_shown_message(p)
        tail = "".join(line + "\n" for line in self._fit_msgs_lines())
        tail += "".join(
            line + "\n"
            for line in _prt_warn(getattr(self, "optinfo", None), summary=False)
        )
        return head, msg, tail

    def summary_text(self, digits: int = 4) -> str:
        """The text :meth:`summary` prints (without the message it sends to
        stderr)."""
        head, _msg, tail = self._summary_parts(digits)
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
        DataFrame with columns ``sim_1 … sim_nsim``.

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
            wts = pw if newdata is None else np.ones(n_eff)
            y_flat = _simulate_family_draw(rng, self.family, ftd, wts, sigma_eff, pw)
            y_mat = y_flat.reshape((nsim, n_eff)).T
        return pl.DataFrame({f"sim_{k + 1}": y_mat[:, k] for k in range(nsim)})

    def _refit_merMod(self, newresp=None, control=None) -> gmm:
        """lme4's ``refit.merMod`` for a linear mixed model: the fitted model
        with ``newresp`` as its response (the same one when ``None``),
        optimized by one ``optwrap`` from the fitted θ.

        ``control`` is the ``control`` passed to ``refit`` (bootMer passes the
        fit's own): when given, its ``optCtrl`` (the fit's ``optinfo$control``
        without ``xst``/``xt`` when it has none) and its optimizer's last
        element; when ``None``, ``lmerControl()``'s and the fit's optimizer.
        The derivatives are computed when the fit has them.
        """
        if self._is_glmm():
            raise NotImplementedError("refit.merMod is ported for lmer fits only")
        inputs = self._fit_inputs
        y = inputs.y
        data = inputs.data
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
        refit_inputs = replace(
            inputs,
            y=y,
            data=data,
            start={"theta": np.asarray(self.theta, dtype=float).copy()},
            optimizer=optimizer,
            opt_ctrl=full["optCtrl"],
            calc_derivs=self.optinfo["derivs"] is not None,
            force_calc_derivs=False,
            use_last_params=False,
            restart_edge=False,
            boundary_tol=0.0,
            check_conv={k: full[k] for k in _GLMER_CHECK_CONV},
            refit=True,
        )
        new = gmm.__new__(gmm)
        for a in self._INIT_STATE:
            setattr(new, a, getattr(self, a))
        new._fit_inputs = refit_inputs
        new._fit_from_components(refit_inputs)
        new._undo_autoscale()
        return new

    def _refit_response(self, newresp) -> gmm:
        """Refit this model to a new response vector, preserving family / REML
        / weights / offset / nAGQ / control — the engine behind :meth:`bootMer`
        and the ``refit(model, newresp=)`` generic. A linear mixed model goes
        through :meth:`_refit_merMod` with the fit's own control, as bootMer
        does; a GLMM is fitted afresh.
        """
        if not self._is_glmm():
            return self._refit_merMod(newresp, control=self._control_arg)
        resp = np.asarray(newresp, dtype=float).ravel()
        if resp.shape != (self.n,):
            raise ValueError(
                f"_refit_response: newresp must have length {self.n}; got {resp.shape}"
            )
        lhs = self.formula.split("~", 1)[0].strip()
        if lhs not in self.data.columns:
            raise NotImplementedError(
                f"refit(newresp=): response {lhs!r} is not a bare data column "
                f"(cbind() / transformed LHS not supported yet)"
            )
        data = self.data.with_columns(pl.Series(lhs, resp))
        w = getattr(self, "prior_weights", None)
        if w is not None and np.allclose(np.asarray(w, float), 1.0):
            w = None  # unit weights ⇒ pass None (avoids a spurious weighted fit)
        return gmm(
            self.formula,
            data,
            family=self.family,
            REML=self.REML,
            weights=w,
            offset=self._offset_arg,
            nAGQ=self._nAGQ,
            control=self._control_arg,
        )

    @staticmethod
    def _boot_apply_fun(FUN, model):
        """Apply a bootstrap statistic ``FUN`` to a fit, returning
        ``(values, names)``. A ``dict`` return carries its own names; anything
        else (ndarray / list / scalar) gets positional ``t1, t2, …`` labels —
        matching how R names an unnamed ``FUN`` result."""
        raw = FUN(model)
        if isinstance(raw, dict):
            return (
                np.asarray(list(raw.values()), dtype=float).ravel(),
                list(raw.keys()),
            )
        if isinstance(raw, pl.Series):
            return raw.to_numpy().astype(float).ravel(), [
                f"t{i + 1}" for i in range(raw.len())
            ]
        arr = np.asarray(raw, dtype=float).ravel()
        return arr, [f"t{i + 1}" for i in range(arr.size)]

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

        t0, t0_names = self._boot_apply_fun(FUN, self)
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
                    print(f"{i + 1:5d} : {res[-1][0]}")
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
        """Process-pool refit fan-out for ``parallel != "no"``. Ships a
        picklable fit-spec per simulation to top-level :func:`_bootmer_worker`.
        Falls back to a sequential run (with a warning) if the model / FUN
        can't be pickled — common when ``FUN`` is a lambda or closure."""
        import warnings
        from concurrent.futures import ProcessPoolExecutor

        lhs = self.formula.split("~", 1)[0].strip()
        w = getattr(self, "prior_weights", None)
        if w is not None and np.allclose(np.asarray(w, float), 1.0):
            w = None
        spec_base = (
            self.formula,
            lhs,
            self.data,
            self.family,
            self.REML,
            w,
            self._offset_arg,
            self._nAGQ,
            self._control_arg,
            FUN,
            int(t0.size),
        )
        try:
            with ProcessPoolExecutor(max_workers=int(ncpus)) as ex:
                return list(
                    ex.map(_bootmer_worker, [(*spec_base, y_k) for y_k in sims])
                )
        except Exception as exc:  # noqa: BLE001 — pickling / spawn failure
            warnings.warn(
                f"bootMer: parallel run failed ({exc!r}); falling back to sequential"
            )
            f1 = _factory(
                lambda y_k: self._boot_apply_fun(FUN, self._refit_response(y_k))[0],
                np.full(int(t0.size), np.nan),
            )
            return [f1(y_k) for y_k in sims]

    def summary(self, digits: int = 4) -> None:
        """``print(summary(m))``: lme4's ``print.summary.merMod`` with its
        defaults (``digits`` 4, significance stars, the correlation of the
        fixed effects up to ``lme4.summary.cor.max`` = 12 of them, the
        message beyond)."""
        head, msg, tail = self._summary_parts(digits)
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

        Default: the fixed-effect covariance ``σ̂² (XᵀX_eff)⁻¹`` (= the
        ``vcov_beta`` attribute, ``sqrt(diag(·))`` = ``se_bhat``).
        ``correlation=True`` returns the correlation matrix instead.

        ``full=True`` returns the **joint** conditional covariance of the
        random-effect modes and the fixed effects ``[b̂; β̂]`` (the
        ``(q+p)×(q+p)`` matrix lme4's ``vcov(full=TRUE)`` gives), keyed by
        ``"<grp>.<level>.<comp>"`` then the fixed-effect names. The bottom-right
        ``p×p`` block equals the default ``vcov``.

        ``use_hessian`` is accepted for lme4 compatibility; for a profiled LMM
        the Hessian-based and expected-information β covariances coincide, so it
        does not change the result (it bites only for the glmer joint-Hessian
        path)."""
        if full:
            V = self._joint_vcov()
            labels = self._joint_vcov_labels()
        else:
            V = self._vcov_beta_arr
            labels = list(self.column_names)
        if correlation:
            d = np.sqrt(np.diag(V))
            with np.errstate(invalid="ignore", divide="ignore"):
                V = V / np.outer(d, d)
            V = np.where(np.isfinite(V), V, 0.0)
            np.fill_diagonal(V, 1.0)
        return pl.DataFrame({lab: np.asarray(V[:, i]) for i, lab in enumerate(labels)})

    def _joint_vcov(self) -> np.ndarray:
        """Joint conditional covariance of ``[b̂; β̂]`` — ``σ̂²`` times the
        random-effect-mode block of the inverse Henderson coefficient matrix,
        with the fixed effects appended. ``Cov(β̂)`` is the usual ``σ̂²(XᵀX_eff)⁻¹``;
        ``Cov(b̂)`` is the per-level posterior covariance inflated by the fixed-
        effect uncertainty propagated through ``Λ M⁻¹ (ZΛ)ᵀX``."""
        Lt = self._build_Lt_sparse(self.theta)
        ZL = self._Z_sp_solve @ Lt.T
        M = (ZL.T @ ZL + self._eye_q_sp).tocsc()
        self._chol_factor.factorize(M)
        F = self._chol_factor
        q, p, s2 = self.q, self.p, self.sigma_squared
        Lam = self.Lambda
        B = np.asarray(ZL.T @ self._X_solve)  # (ZΛ)ᵀX  (q×p)
        Minv_B = F.solve(B)  # M⁻¹B
        S = self._XtX - B.T @ Minv_B  # XᵀX_eff (p×p Schur)
        Sinv = np.linalg.inv(S)
        Minv = F.solve(np.eye(q))  # dense M⁻¹ (q×q)
        Cuu = Minv + Minv_B @ Sinv @ Minv_B.T  # Cov(u)/σ²
        Cub = -Minv_B @ Sinv  # Cov(u,β)/σ²
        V = np.zeros((q + p, q + p))
        V[:q, :q] = s2 * (Lam @ Cuu @ Lam.T)  # Cov(b)
        V[:q, q:] = s2 * (Lam @ Cub)  # Cov(b,β)
        V[q:, :q] = V[:q, q:].T
        V[q:, q:] = s2 * Sinv  # Cov(β) = vcov_beta
        return V

    def _joint_vcov_labels(self) -> list[str]:
        """Row/col labels for :meth:`_joint_vcov`: ``"<grp>.<level>.<comp>"`` in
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
        """Log-likelihood — lme4's ``logLik.merMod(object, REML=NULL)``.

        ``REML=None`` uses the fit's own criterion (a REML fit reports the REML
        log-likelihood, an ML fit the ML one). ``REML=True`` / ``False``
        recompute the *other* criterion AT THE FITTED θ̂ — lme4's ``devCrit``,
        no refit — so a single REML fit yields both. The deviance for either
        mode is ``-2 * logLik(REML=...)``. For a GLMM (Laplace, ML-only),
        ``REML`` is ignored and the Laplace log-likelihood is returned."""
        if self._is_glmm():
            return -0.5 * self.deviance_laplace
        want_reml = self.REML if REML is None else bool(REML)
        dev = (
            self._reml_deviance(self.theta)
            if want_reml
            else self._ml_deviance(self.theta)
        )
        return -0.5 * dev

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
            return np.asarray(
                X.to_numpy() if hasattr(X, "to_numpy") else X, dtype=float
            )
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
        the downdated ``VtV``) and ``RZX`` (``q×p``, ``L⁻¹P(ΛᵀZᵀ)V``) at the
        fitted θ. A fitted merMod's ``pp`` rebuilds them by
        ``updateDecomp`` at its θ, which the lmer kernel computes as lme4
        does; RX is the transpose of the LLT's lower triangle. LMM path
        only."""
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
        """``devcomp`` — lme4's deviance-component list (``cmp`` + ``dims``)."""
        n, p, q = int(self.n), int(self.p), int(self.q)
        ldL2 = 2.0 * float(np.log(np.abs(self.L.diagonal())).sum())
        RX, _ = self._getme_rx_rzx() if hasattr(self, "_X_solve") else (None, None)
        ldRX2 = (
            2.0 * float(np.log(np.abs(np.diag(RX))).sum())
            if RX is not None
            else float("nan")
        )
        ussq = float(self._u @ self._u)
        sw = getattr(self, "_sqrt_w", None)
        rr = self.residuals if sw is None else sw * self.residuals
        wrss = float(rr @ rr)
        pwrss = wrss + ussq
        cmp = {
            "ldL2": ldL2,
            "ldRX2": ldRX2,
            "wrss": wrss,
            "ussq": ussq,
            "pwrss": pwrss,
            "drsum": float("nan"),
            "REML": float(self.REML_criterion) if self.REML else float("nan"),
            "dev": float("nan") if self.REML else float(self.deviance),
            "sigmaML": float(np.sqrt(pwrss / n)),
            "sigmaREML": float(np.sqrt(pwrss / (n - p))),
        }
        dims = {
            "N": n,
            "n": n,
            "p": p,
            "nmp": n - p,
            "q": q,
            "nth": int(np.asarray(self.theta).size),
            "useSc": 1,
            "reTrms": len(self._re.cnms),
            "spFe": 0,
            "REML": p if self.REML else 0,
            "GLMM": 0,
            "NLMM": 0,
        }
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

    def hatvalues(self, fullHatMatrix: bool = False):
        """``hatvalues()`` — leverages, the diagonal of the mixed-model hat
        matrix (lme4's ``hatvalues.merMod``): ``h = colSums(CL²)+colSums(CR²)``
        with ``CL = L⁻¹(Λᵀ Zᵀ√W)`` and ``CR = RX⁻ᵀ(Xᵀ√W − RZXᵀ CL)``.
        ``fullHatMatrix=True`` returns the full ``n×n`` hat matrix. LMM only
        (lme4 warns the hat matrix may not make sense for a GLMM)."""
        if not hasattr(self, "_X_solve"):
            raise NotImplementedError(
                "hatvalues() is implemented for the LMM (lmer) path only"
            )
        F, LamtUt = self._mle_factor()  # LamtUt = Λᵀ Zᵀ√W (q×n), sparse
        Xs = np.asarray(self._X_solve, dtype=float)  # √W X (n×p)
        RX, RZX = self._rx_rzx(F, LamtUt, Xs, self._XtX)

        l_solve = _l_solver(F)

        def _cl_cr(i0, i1):
            CL = l_solve(LamtUt[:, i0:i1].toarray())
            CR = solve_triangular(RX.T, Xs[i0:i1].T - RZX.T @ CL, lower=True)
            return CL, CR

        n = Xs.shape[0]
        if fullHatMatrix:
            CL, CR = _cl_cr(0, n)
            return CL.T @ CL + CR.T @ CR
        h = np.empty(n)
        for i0, i1 in _column_blocks(n, self.q):
            CL, CR = _cl_cr(i0, i1)
            h[i0:i1] = (CL**2).sum(axis=0) + (CR**2).sum(axis=0)
        return h

    def cooks_distance(self) -> np.ndarray:
        """``cooks.distance()`` — lme4's ``cooks.distance.merMod``:
        ``(pearson/(1−h))²·h/(σ̂²·rank(X))``."""
        h = self.hatvalues()
        p = int(np.linalg.matrix_rank(np.asarray(self._X_solve, dtype=float)))
        pr = self.residuals_of("pearson")
        with np.errstate(divide="ignore", invalid="ignore"):
            cd = (pr / (1.0 - h)) ** 2 * h / (self.sigma_squared * p)
        return np.where(np.isfinite(cd), cd, np.nan)

    def rstudent(self) -> np.ndarray:
        """``rstudent()`` — lme4's ``rstudent.merMod``:
        ``sign(r)·√(r² + h·pr²/(1−h)) / σ̂`` (``r`` = deviance, ``pr`` = Pearson
        residual; on the LMM path both are ``y−μ``)."""
        r = self.residuals_of("deviance")
        pr = self.residuals_of("pearson")
        h = self.hatvalues()
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.sign(r) * np.sqrt(r**2 + (h * pr**2) / (1.0 - h))
        return _ieee_div(np.where(np.isfinite(rr), rr, np.nan), self.sigma)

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


def _invert_zeta(
    vals: np.ndarray,
    zetas: np.ndarray,
    target: float,
    *,
    fallback: float = float("nan"),
) -> float:
    """Cubic-spline-interpolate the ζ-curve to find where ζ(v) = target."""
    if target < np.nanmin(zetas) or target > np.nanmax(zetas):
        return fallback
    if len(vals) < 4:
        order = np.argsort(zetas)
        return float(np.interp(target, zetas[order], vals[order]))
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq

    v_order = np.argsort(vals)
    v_sorted, z_sorted = vals[v_order], zetas[v_order]
    fwd = CubicSpline(v_sorted, z_sorted, bc_type="natural", extrapolate=False)
    diffs = z_sorted - target
    sign_change = np.where(diffs[:-1] * diffs[1:] <= 0)[0]
    if len(sign_change) == 0:
        return float(np.interp(target, np.sort(zetas), vals[np.argsort(zetas)]))
    i = int(sign_change[0])
    return float(brentq(lambda v: float(fwd(v)) - target, v_sorted[i], v_sorted[i + 1]))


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


def _r_table(values):
    """``table()`` of a character vector: each distinct value with its count,
    in the order of ``sort(unique(values))`` under R's collation."""
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return {k: counts[k] for k in sorted(counts, key=_factor_sort_key)}


def _bootmer_worker(spec):
    """Top-level (picklable) bootstrap worker for ``ProcessPoolExecutor`` —
    refit on one simulated response and apply ``FUN`` inside lme4's
    ``factory(errval = NA)``; returns its ``(result, attrs)``."""
    (
        formula,
        lhs,
        data,
        family,
        reml,
        weights,
        offset,
        nagq,
        control,
        FUN,
        t0_len,
        y_k,
    ) = spec

    def one(y):
        data_k = data.with_columns(pl.Series(lhs, np.asarray(y, dtype=float).ravel()))
        m = gmm(
            formula,
            data_k,
            family=family,
            REML=reml,
            weights=weights,
            offset=offset,
            nAGQ=nagq,
            control=control,
        )
        return gmm._boot_apply_fun(FUN, m)[0]

    return _factory(one, np.full(t0_len, np.nan))(y_k)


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
        ``cooks.distance.influence.merMod``: ``(n−p)/(n·p)·dbᵢᵀ V⁻¹ dbᵢ`` with
        ``V`` = the full-fit fixed-effect covariance."""
        db = self.dfbeta()
        n, p = db.shape
        Vinv = (n - p) / (n * p) * np.linalg.inv(self.vcov_full)
        return np.einsum("ij,jk,ik->i", db, Vinv, db)


class Profile:
    """Profile-likelihood output from :meth:`gmm.profile`.

    Attributes
    ----------
    data : dict[str, polars.DataFrame]
        Per-parameter table with columns ``value`` and ``zeta``. Keys are
        ``.sig01``, ``.sig02``, … for variance-component SDs, ``.sigma``
        for the residual SD, and the R-canonical fixed-effect names
        (``(Intercept)``, ``MachineB``, …).
    estimate : dict[str, float]
        MLE for each profiled parameter, keyed the same way.
    """

    def __init__(
        self,
        data: dict[str, pl.DataFrame],
        estimate: dict[str, float],
        clip_zero: set | None = None,
    ):
        self.data = data
        self.estimate = estimate
        self._clip_zero = (
            clip_zero
            if clip_zero is not None
            else {k for k in data if k.startswith(".sig") or k == ".sigma"}
        )

    def confint(self, level: float = 0.95, zeta=None) -> pl.DataFrame:
        """Profile-based confidence intervals at ``level`` (default 95%).

        Inverts each ζ-curve at ±Φ⁻¹((1+level)/2) — or, when ``zeta`` is given,
        at the supplied ζ cutoff(s) directly (a scalar ``z`` or a 2-vector
        ``[lo, hi]``), bypassing ``level`` (lme4's ``confint(zeta=)``). For the
        non-negative variance components the lower bound clips to 0 when the
        profile flattens to an asymptote above the threshold (matches lme4;
        book Fig. 1.8). Unbounded parameters return ``NaN`` if the curve doesn't
        cross the threshold within the grid.
        """
        if zeta is not None:
            zz = np.atleast_1d(np.asarray(zeta, dtype=float))
            z_lo = float(zz[0])
            z_hi = float(zz[1]) if zz.size > 1 else float(zz[0])
            z_lo, z_hi = -abs(z_lo), abs(z_hi)
        else:
            z = float(_nmath.qnorm5(0.5 + level / 2))
            z_lo, z_hi = -z, z
        lo_lbl = f"{100 * (1 - level) / 2:.1f}%"
        hi_lbl = f"{100 * (0.5 + level / 2):.1f}%"
        names: list[str] = []
        lo: list[float] = []
        hi: list[float] = []
        for name, df in self.data.items():
            v = df[name].to_numpy()
            s = df["zeta"].to_numpy()
            names.append(name)
            lo_fb = 0.0 if name in self._clip_zero else float("nan")
            lo.append(_invert_zeta(v, s, z_lo, fallback=lo_fb))
            hi.append(_invert_zeta(v, s, z_hi))
        return pl.DataFrame({"parameter": names, lo_lbl: lo, hi_lbl: hi})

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
        """Profile zeta plot — the Pythonic replacement for R's
        ``xyplot(profile(...))``. One subplot per parameter; vertical
        gray lines mark the CI cutoffs for each level in ``levels``.

        With ``absolute=True`` plots ``|ζ|`` (matches book Fig. 1.6).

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

        for ax_i, name in zip(axes, names):
            df = self.data[name]
            v = df[name].to_numpy()
            s = df["zeta"].to_numpy()
            x = fwd(v)
            y = np.abs(s) if absolute else s
            ax_i.plot(x, y, "o-", ms=3, lw=1)
            if not absolute:
                ax_i.axhline(0, color="k", lw=0.4)
            lo_fb = 0.0 if name.startswith(".sig") else float("nan")
            for lvl in levels:
                z = float(_nmath.qnorm5(0.5 + lvl / 2))
                for tgt in (-z, z):
                    fb = lo_fb if tgt < 0 else float("nan")
                    v_at = _invert_zeta(v, s, tgt, fallback=fb)
                    if np.isfinite(v_at):
                        x_at = fwd(np.asarray(v_at)).item()
                        if np.isfinite(x_at):
                            ax_i.axvline(x_at, color="gray", alpha=0.4, lw=0.5)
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
        """Profile-implied density plot — Pythonic ``densityplot(profile(...))``.

        For each parameter, plots φ(ζ(v))·|dζ/dv| against v: the Jacobian
        transform of N(0,1) in ζ to a density on the parameter scale.
        ζ(v) is interpolated with a PCHIP spline (monotone-preserving) and
        differentiated analytically. The x-range is restricted to ζ within
        ±Φ⁻¹(``upper``); for variance-component SDs the lower bound is
        clipped to 0.
        """
        import matplotlib.pyplot as plt
        from scipy.interpolate import PchipInterpolator

        names = list(self.data.keys())
        n = len(names)
        fig, axes = plt.subplots(
            1,
            n,
            figsize=figsize or (3.2 * n, 3.0),
            sharey=False,
        )
        if n == 1:
            axes = [axes]

        z_max = float(_nmath.qnorm5(upper))
        for ax, name in zip(axes, names):
            df = self.data[name]
            v = df[name].to_numpy()
            s = df["zeta"].to_numpy()
            order = np.argsort(v)
            v_s, s_s = v[order], s[order]
            spl = PchipInterpolator(v_s, s_s, extrapolate=True)
            lo_fb = 0.0 if name.startswith(".sig") else float("nan")
            v_lo = _invert_zeta(v, s, -z_max, fallback=lo_fb)
            v_hi = _invert_zeta(v, s, +z_max)
            if not np.isfinite(v_lo):
                v_lo = float(v_s[0])
            if not np.isfinite(v_hi):
                v_hi = float(v_s[-1])
            grid = np.linspace(v_lo, v_hi, npts)
            zeta_g = spl(grid)
            dz_dv = spl.derivative()(grid)
            density = _nmath.dnorm5_vec(zeta_g) * np.abs(dz_dv)
            ax.plot(grid, density, lw=1)
            ax.set_title(name)
            ax.set_xlabel(name)
        axes[0].set_ylabel("density")
        fig.tight_layout()
        return fig

    def plot_pairs(
        self,
        *,
        which: list[str] | None = None,
        transform: str | None = None,
        levels: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.99),
        figsize: tuple[float, float] | None = None,
    ):
        """Profile pairs plot — port of lme4's ``splom(profile(...))`` (Fig 2.6).

        Lower triangle: bivariate ζ-deviance contours and the two profile
        traces in *ζ-coordinates* ``(ζⱼ, ζᵢ)``, axes clamped to ±max(level).
        Upper triangle: same contours/traces mapped through each
        parameter's backward spline ``v(ζ)`` into *original* parameter
        space ``(vⱼ, vᵢ)``. Diagonal: parameter labels.

        Pass ``transform="log"`` to reproduce Bates Fig 2.7 — the
        equivalent of R's ``splom(log(profile(fm)))``. ζ is invariant
        under monotone reparameterization, so only the upper-triangle
        v-space panels and the diagonal/axis labels change; log is
        applied to variance-component SDs (``.sig*``, ``.sigma``) only,
        leaving fixed-effect parameters on their natural scale.

        The contour at confidence level α is built (Bates, lme4 § 1.5)
        from four anchor points where the level-α curve crosses the
        profile traces. A periodic cubic spline through ``(θ_mean,
        θ_diff)`` gives an angular parameterization; the curve closes
        smoothly via ``(ζᵢ, ζⱼ) = lev · (cos(θ_mean − θ_diff/2),
        cos(θ_mean + θ_diff/2))``. Contour levels default to the lme4
        defaults: √χ²₂(α) for α ∈ {0.50, 0.80, 0.90, 0.95, 0.99}.
        """
        import matplotlib.pyplot as plt
        from scipy.interpolate import CubicSpline, PchipInterpolator

        from ..R import distributions as _dist

        if which is None:
            names = list(self.data.keys())
        else:
            names = list(which)
            unknown = [n for n in names if n not in self.data]
            if unknown:
                raise KeyError(
                    f"unknown parameter(s) {unknown!r}; available: {list(self.data)!r}"
                )
        n = len(names)
        if n < 2:
            raise ValueError("plot_pairs needs at least 2 parameters")

        zeta_levels = np.sqrt(_dist.qchisq(np.asarray(levels), 2))
        mlev = float(zeta_levels.max())

        if transform is None:
            tx_fn: dict[str, Callable[[np.ndarray], np.ndarray]] = {
                name: (lambda x: np.asarray(x)) for name in names
            }
            tx_label = {name: name for name in names}
        elif transform == "log":
            tx_fn = {
                name: (np.log if name.startswith(".sig") else (lambda x: np.asarray(x)))
                for name in names
            }
            tx_label = {
                name: (f"log({name})" if name.startswith(".sig") else name)
                for name in names
            }
        else:
            raise ValueError(f"unknown transform {transform!r}; use 'log' or None")

        fwd: dict[str, PchipInterpolator] = {}
        bwd: dict[str, PchipInterpolator] = {}
        v_lim: dict[str, tuple[float, float]] = {}
        for name in names:
            df = self.data[name]
            v = df[name].to_numpy()
            s = df["zeta"].to_numpy()
            order = np.argsort(v)
            v_s, s_s = v[order], s[order]
            fwd[name] = PchipInterpolator(v_s, s_s, extrapolate=False)
            order_z = np.argsort(s_s)
            v_t = tx_fn[name](v_s)
            bwd[name] = PchipInterpolator(s_s[order_z], v_t[order_z], extrapolate=False)
            v_lo = bwd[name](-mlev)
            v_hi = bwd[name](+mlev)
            v_t_min, v_t_max = float(v_t.min()), float(v_t.max())
            v_lo = v_t_min if not np.isfinite(v_lo) else float(max(v_lo, v_t_min))
            v_hi = v_t_max if not np.isfinite(v_hi) else float(min(v_hi, v_t_max))
            v_lim[name] = (v_lo, v_hi)

        def _trace_zeta(
            prof_name: str, other_name: str
        ) -> tuple[np.ndarray, np.ndarray]:
            """Return (ζ_prof, ζ_other) along the trace of profile(prof_name)."""
            df = self.data[prof_name]
            zp = df["zeta"].to_numpy()
            zo = fwd[other_name](df[other_name].to_numpy())
            keep = ~np.isnan(zo)
            return zp[keep], zo[keep]

        def _sacos(x):
            return np.arccos(np.clip(x, -0.999, 0.999))

        def _ad(xc, yc):
            a = (xc + yc) / 2.0
            d = xc - yc
            return np.sign(d) * a, np.abs(d)

        def _contour_pts(sij, sji, level: float, nseg: int = 101):
            """Generate one bivariate-ζ contour at radius ``level``."""
            try:
                yc1 = _sacos(float(sij(+level)) / level)
                xc2 = _sacos(float(sji(+level)) / level)
                yc3 = _sacos(float(sij(-level)) / level)
                xc4 = _sacos(float(sji(-level)) / level)
            except Exception:  # noqa: BLE001
                return None
            if any(np.isnan(v) for v in (yc1, xc2, yc3, xc4)):
                return None
            xs = np.empty(4)
            ys = np.empty(4)
            xs[0], ys[0] = _ad(0.0, yc1)
            xs[1], ys[1] = _ad(xc2, 0.0)
            xs[2], ys[2] = _ad(np.pi, yc3)
            xs[3], ys[3] = _ad(xc4, np.pi)
            order = np.argsort(xs)
            xs_s = xs[order]
            ys_s = ys[order]
            xs_p = np.concatenate([xs_s, [xs_s[0] + 2 * np.pi]])
            ys_p = np.concatenate([ys_s, [ys_s[0]]])
            try:
                spl = CubicSpline(xs_p, ys_p, bc_type="periodic")
            except ValueError:
                return None
            theta = np.linspace(xs_s[0], xs_s[0] + 2 * np.pi, nseg + 1)
            tdiff = spl(theta)
            zj = level * np.cos(theta - tdiff / 2.0)
            zi = level * np.cos(theta + tdiff / 2.0)
            return np.column_stack([zi, zj])

        contours: dict[tuple[int, int], dict] = {}
        for jj in range(1, n):
            for ii in range(jj):
                ni, nj = names[ii], names[jj]
                zi_i, zj_i = _trace_zeta(ni, nj)  # along trace of i
                zj_j, zi_j = _trace_zeta(nj, ni)  # along trace of j
                if len(zi_i) < 4 or len(zj_j) < 4:
                    contours[(ii, jj)] = {}
                    continue
                o_i = np.argsort(zi_i)
                o_j = np.argsort(zj_j)
                sij = PchipInterpolator(zi_i[o_i], zj_i[o_i], extrapolate=True)
                sji = PchipInterpolator(zj_j[o_j], zi_j[o_j], extrapolate=True)
                pts_per_level = []
                for lev in zeta_levels:
                    pts = _contour_pts(sij, sji, float(lev))
                    pts_per_level.append(pts)
                contours[(ii, jj)] = {
                    "sij": sij,
                    "sji": sji,
                    "trace_i": (zi_i[o_i], zj_i[o_i]),
                    "trace_j": (zi_j[o_j], zj_j[o_j]),
                    "pts": pts_per_level,
                }

        fig, axes = plt.subplots(
            n,
            n,
            figsize=figsize or (2.4 * n, 2.4 * n),
            squeeze=False,
        )

        def _draw_zeta_panel(ax, info, x_is_i: bool):
            """ζ-space panel. ``x_is_i`` controls which axis is ζ_i."""
            zi_grid_i, zj_at_i = info["trace_i"]
            zi_at_j, zj_grid_j = info["trace_j"]
            if x_is_i:
                ax.plot(zi_grid_i, zj_at_i, "-", lw=0.5, color="black")
                ax.plot(zi_at_j, zj_grid_j, "-", lw=0.5, color="black")
            else:
                ax.plot(zj_at_i, zi_grid_i, "-", lw=0.5, color="black")
                ax.plot(zj_grid_j, zi_at_j, "-", lw=0.5, color="black")
            for pts in info["pts"]:
                if pts is None:
                    continue
                if x_is_i:
                    ax.plot(pts[:, 0], pts[:, 1], "-", lw=0.5, color="black")
                else:
                    ax.plot(pts[:, 1], pts[:, 0], "-", lw=0.5, color="black")
            ax.set_xlim(-1.05 * mlev, 1.05 * mlev)
            ax.set_ylim(-1.05 * mlev, 1.05 * mlev)

        def _draw_v_panel(ax, info, ni, nj, x_is_i: bool):
            """v-space panel. Maps each ζ-coordinate through its backward
            spline to recover v.  ``x_is_i`` controls which axis is v_i."""
            zi_grid_i, zj_at_i = info["trace_i"]
            zi_at_j, zj_grid_j = info["trace_j"]
            vi_i = bwd[ni](zi_grid_i)
            vj_i = bwd[nj](zj_at_i)
            vi_j = bwd[ni](zi_at_j)
            vj_j = bwd[nj](zj_grid_j)
            if x_is_i:
                ax.plot(vi_i, vj_i, "-", lw=0.5, color="black")
                ax.plot(vi_j, vj_j, "-", lw=0.5, color="black")
            else:
                ax.plot(vj_i, vi_i, "-", lw=0.5, color="black")
                ax.plot(vj_j, vi_j, "-", lw=0.5, color="black")
            for pts in info["pts"]:
                if pts is None:
                    continue
                vc_i = bwd[ni](pts[:, 0])
                vc_j = bwd[nj](pts[:, 1])
                ok = ~(np.isnan(vc_i) | np.isnan(vc_j))
                if not ok.any():
                    continue
                if x_is_i:
                    ax.plot(vc_i[ok], vc_j[ok], "-", lw=0.5, color="black")
                else:
                    ax.plot(vc_j[ok], vc_i[ok], "-", lw=0.5, color="black")
            ax.set_xlim(*(v_lim[ni] if x_is_i else v_lim[nj]))
            ax.set_ylim(*(v_lim[nj] if x_is_i else v_lim[ni]))

        for r in range(n):
            for c in range(n):
                ax = axes[r, c]
                ax.tick_params(labelsize=8)
                ax.grid(True, color="lightgray", lw=0.3)
                vid_row = n - 1 - r
                vid_col = c
                if vid_row == vid_col:
                    ax.text(
                        0.5,
                        0.5,
                        tx_label[names[vid_row]],
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=12,
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    for s in ("top", "right", "bottom", "left"):
                        ax.spines[s].set_visible(True)
                    continue
                ii = min(vid_row, vid_col)
                jj = max(vid_row, vid_col)
                info = contours.get((ii, jj), {})
                if not info:
                    continue
                ni, nj = names[ii], names[jj]
                x_is_i = vid_col == ii
                if vid_row < vid_col:
                    _draw_zeta_panel(ax, info, x_is_i=x_is_i)
                else:
                    _draw_v_panel(ax, info, ni, nj, x_is_i=x_is_i)
                if c == 0:
                    ax.set_ylabel(tx_label[names[vid_row]])
                if r == n - 1:
                    ax.set_xlabel(tx_label[names[vid_col]])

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
        msgs = self.all_msgs or {}
        kinds = ("message", "warning", "error")
        if all(len(msgs.get(f"factory-{k}") or {}) == 0 for k in kinds):
            return "".join(out), ""
        wstr = ["\n"]
        for k in kinds:
            m = msgs.get(f"factory-{k}") or {}
            if m:
                first = min(m.items(), key=lambda kv: kv[1])[0]
                wstr.append(f"{sum(m.values())} {k}(s): {first}")
                if len(m) > 1:
                    wstr.append(" (and others)")
                wstr.append("\n")
        return "".join(out), "".join(wstr)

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
        lo_lbl = f"{100 * a:.1f}%"
        hi_lbl = f"{100 * (1 - a):.1f}%"
        rows, los, his = [], [], []
        for i in idx:
            col = self.t[:, i]
            lo, hi = _boot_ci_one(float(self.t0[i]), col, level, type)
            rows.append(names[i])
            los.append(lo)
            his.append(hi)
        return pl.DataFrame({"parameter": rows, lo_lbl: los, hi_lbl: his})

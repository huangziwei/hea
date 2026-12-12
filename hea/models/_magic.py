"""mgcv's ``magic``: GCV/UBRE smoothing parameter selection for a penalized
least squares problem with several quadratic penalties.

``magic`` is mgcv's R wrapper (mgcv.r): starting values by ``initial.sp``,
penalty square roots by ``mroot``, linear constraints absorbed by a QR of
``t(C)``, weights, zero padding of a short design, then the C engine.
``magic_post_proc`` is ``magic.post.proc``: the covariance matrices, edf
and leverages from the engine's ``rV``.

The engine is mgcv's C ``magic`` (magic.c). With the Rust extension it is
the port in ``rust/src/magic.rs``, which reproduces R's arm64 mgcv.so bit
for bit; without it, ``_magic_c_py`` follows the same C line by line on
the LAPACK of :mod:`hea._rlinalg`.
"""

from __future__ import annotations

import math

import numpy as np

from .._dispatch import rs_fn
from .._rfma import _rfma, _rfma_dot, _rfma_vec
from .._rlinalg import (
    r_chol,
    r_crossprod,
    r_matprod,
    r_mgcv_symeig,
    r_qr,
    r_qr_qy,
    r_qr_R,
    r_tcrossprod,
)
from .._rmath1 import r_exp
from .._rsum import r_colsums, r_rowsums
from ._mgcv_c import (
    _inorder,
    dot_s8,
    get_xtx,
    mat,
    mgcv_mmult,
    mgcv_qr,
    mgcv_qrqy_left,
    mgcv_svd_full,
    sumsq_s4,
)

_magic_c_rs = rs_fn("magic_c")


# ---------------------------------------------------------------------------
# The C engine (magic.c) without the extension.
# ---------------------------------------------------------------------------


def _mroot_c(a: np.ndarray, n: int) -> int:
    """mgcv's C ``mroot`` at its numerical rank, in place on the flat
    column-major ``n``-by-``n`` ``a``: ``mgcv_chol`` (``dpstrf('U')`` at
    LAPACK's default tolerance, the subdiagonal zeroed), the factor
    unpivoted and cut to its first ``rank`` rows, left in ``a`` as ``B``
    (``rank``-by-``n``, leading dimension ``rank``) with ``B'B = A``.
    Returns the rank."""
    R, piv, rank = r_chol(mat(a, n, n), pivot=True, tol=-1.0, r_layout=False)
    B = np.zeros((rank, n))
    B[:, np.asarray(piv) - 1] = np.triu(R)[:rank]
    a[: rank * n] = B.ravel(order="F")
    return rank


class _MagicFit:
    """``fit_magic``'s results, in buffers it overwrites on each call:
    ``y1 = U1'Q1'y``, ``U1`` and ``V`` (flat, ``q``-by-``rank`` at leading
    dimension ``q``), the singular values ``d``, the coefficients ``b``
    (pivoted), the score, ``||y - Ay||^2`` (``norm``), ``n - gamma tr(A)``
    (``delta``) and the rank."""

    __slots__ = ("b", "d", "delta", "norm", "rank", "score", "u1", "v", "y1")

    def __init__(self, q: int):
        self.y1 = np.zeros(q)
        self.u1 = np.zeros(q * q)
        self.v = np.zeros(q * q)
        self.d = np.zeros(q)
        self.b = np.zeros(q)
        self.score = self.norm = self.delta = 0.0
        self.rank = 0


def _fit_magic(P: dict, sp: np.ndarray, scale: float, f: _MagicFit) -> float:
    """magic.c ``fit_magic``: the fit at log smoothing parameters ``sp``
    from the SVD of the QR factor stacked on a square root of ``H + sum_i
    exp(sp_i) S_i``, truncated at ``rank_tol`` times the largest singular
    value, with the GCV score and scale estimate or the UBRE score at
    ``scale``. Fills ``f``; returns the scale."""
    q = P["q"]
    m = len(P["Si"])
    st = P["H"].copy() if P["H"] is not None else np.zeros(q * q)
    for k in range(m):
        st = _rfma_vec(P["Si"][k], math.exp(sp[k]), st)
    rank_s = _mroot_c(st, q) if (m > 0 or P["H"] is not None) else 0
    # the augmented R: getRpqr's upper triangle over the penalty root
    r = rank_s + q
    rm = np.zeros(r * q)
    Rm = mat(rm, r, q)
    Rm[:q, :] = P["R"]
    Rm[q:, :] = mat(st, rank_s, q)
    vt = np.zeros(q * q)
    mgcv_svd_full(rm, vt, f.d, r, q)
    d = f.d
    rank = q
    xx = d[0] * P["rank_tol"]
    while d[rank - 1] < xx:
        rank -= 1
    f.v[: q * rank] = mat(vt, q, q)[:rank, :].T.ravel(order="F")
    f.u1[: q * rank] = mat(rm, r, q)[:q, :rank].ravel(order="F")
    U1 = mat(f.u1, q, rank)
    y0 = P["y0"]
    for i in range(rank):
        f.y1[i] = dot_s8(f.u1[i * q : i * q + q], y0[:q])
    y1 = f.y1[:rank]
    y_ay = sumsq_s4(y1)
    b = np.zeros(q)
    for j in range(rank):
        b = _rfma_vec(U1[:, j], y1[j], b)
    f.b[:] = b
    y_aay = sumsq_s4(f.b)
    norm = _rfma(y_ay, -2.0, P["yy"]) + y_aay
    norm = max(norm, 0.0)
    tr_a = sumsq_s4(f.u1[: q * rank])
    a = y1 / d[:rank]
    V = mat(f.v, q, rank)
    b = np.zeros(q)
    for j in range(rank):
        b = _rfma_vec(V[:, j], a[j], b)
    f.b[:] = b
    nn = float(P["n_score"])
    xx = _rfma(-P["gamma"], tr_a, nn)
    f.delta = xx
    rss = norm + P["norm_const"]
    if P["gcv"]:
        f.score = rss * nn / (xx * xx)
        scale = rss / (nn - tr_a)
    else:
        f.score = scale + _rfma((scale * -2.0) / nn, xx, rss / nn)
    f.norm = norm
    f.rank = rank
    return scale


class _MagicDeriv:
    """``magic_gH``'s workspace and results."""

    def __init__(self, q: int, m: int):
        self.u1u1 = np.zeros(q * q)
        self.mm = [np.zeros(q * q) for _ in range(m)]
        self.kk = [np.zeros(q * q) for _ in range(m)]
        self.vs = np.zeros(q * q)
        self.my = np.zeros((m, q))
        self.ky = np.zeros((m, q))
        self.yk = np.zeros((m, q))
        self.hess = np.zeros((m, m))
        self.grad = np.zeros(m)
        self.dnorm = np.zeros(m)
        self.ddelta = np.zeros(m)
        self.d2norm = np.zeros((m, m))
        self.d2delta = np.zeros((m, m))


def _magic_gH(g: _MagicDeriv, f: _MagicFit, sp: np.ndarray, scale: float, P: dict):
    """magic.c ``magic_gH``: the gradient and Hessian of the GCV or UBRE
    score with respect to the log smoothing parameters ``sp``, from
    ``fit_magic``'s SVD, into ``g``. ``P["S"]`` holds the pivoted penalty
    roots side by side (``q`` rows, ``cS[i]`` columns each, starting at
    column ``cucS[i]``)."""
    q, s, cS, cucS = P["q"], P["S"], P["cS"], P["cucS"]
    gamma, n = P["gamma"], float(P["n_score"])
    rank = f.rank
    m = len(cS)
    y1 = f.y1[:rank]
    get_xtx(g.u1u1, f.u1, q, rank)
    for i in range(m):
        ci = cS[i]
        # V'S_i^0.5 (rank by cS[i]), then D^{-1} V'S_i^0.5
        mgcv_mmult(g.vs, f.v, s[cucS[i] * q :], True, False, rank, ci, q)
        VS = mat(g.vs, rank, ci)
        VS /= f.d[:rank, None]
        mgcv_mmult(g.mm[i], g.vs, g.u1u1, True, False, ci, rank, rank)
        mgcv_mmult(g.kk[i], g.vs, g.mm[i], False, False, rank, rank, ci)
        mgcv_mmult(g.mm[i], g.vs, g.vs, False, True, rank, rank, ci)
        for k in range(rank):
            g.my[i, k] = dot_s8(y1, g.mm[i][k * rank : k * rank + rank])
        for k in range(rank):
            g.yk[i, k] = dot_s8(y1, g.kk[i][k * rank : k * rank + rank])
        K = mat(g.kk[i], rank, rank)
        ky = np.zeros(rank)
        for c in range(rank):
            ky = _rfma_vec(y1[c], K[:, c], ky)
        g.ky[i, :rank] = ky
    for i in range(m):
        xx = _inorder(np.diagonal(mat(g.kk[i], rank, rank)))
        g.ddelta[i] = gamma * xx * math.exp(sp[i])
        for j in range(i + 1):
            xx = dot_s8(g.mm[j][: rank * rank], g.kk[i][: rank * rank])
            v = gamma * -2.0 * math.exp(sp[i] + sp[j]) * xx
            g.d2delta[j, i] = v
            g.d2delta[i, j] = v
        g.d2delta[i, i] += g.ddelta[i]
        xx = dot_s8(y1, g.my[i, :rank] - g.ky[i, :rank])
        e = math.exp(sp[i])
        g.dnorm[i] = (e + e) * xx
        for j in range(i + 1):
            p1, p2 = g.my[i, :rank], g.my[j, :rank]
            p3, p4, p = g.ky[i, :rank], g.ky[j, :rank], g.yk[i, :rank]
            t = _rfma_vec(p1, p4, p2 * p3)
            t = _rfma_vec(p1 * -2.0, p2, t)
            xx = _inorder(_rfma_vec(p, p2, t))
            v = (xx + xx) * math.exp(sp[i] + sp[j])
            g.d2norm[i, j] = v
            g.d2norm[j, i] = v
        g.d2norm[i, i] += g.dnorm[i]
    if P["gcv"]:
        norm = f.norm + P["norm_const"]
        delta = f.delta
        xx = n / (delta * delta)
        xx1 = (xx + xx) * norm / delta
        x1 = xx * -2.0 / delta
        x2 = xx1 * 3.0 / delta
        for i in range(m):
            g.grad[i] = _rfma(xx, g.dnorm[i], g.ddelta[i] * -xx1)
            for j in range(i + 1):
                sd = _rfma(g.ddelta[j], g.dnorm[i], g.ddelta[i] * g.dnorm[j])
                h = _rfma(x1, sd, xx * g.d2norm[i, j])
                h = _rfma(x2 * g.ddelta[i], g.ddelta[j], h)
                h = _rfma(-xx1, g.d2delta[i, j], h)
                g.hess[i, j] = h
                g.hess[j, i] = h
    else:
        for i in range(m):
            g.grad[i] = _rfma(scale * -2.0, g.ddelta[i], g.dnorm[i]) / n
            for j in range(i + 1):
                h = _rfma(scale * -2.0, g.d2delta[i, j], g.d2norm[i, j]) / n
                g.hess[i, j] = h
                g.hess[j, i] = h


def _map_sp(sp: np.ndarray, L, sp0: np.ndarray, lsp0: np.ndarray) -> None:
    """``sp = L sp0 + lsp0`` (or ``sp = sp0`` without ``L``), in place."""
    m = sp.size
    if L is None:
        sp[:] = sp0[:m]
        return
    mp = sp0.size
    sp[:] = 0.0
    if mp > 0:
        mgcv_mmult(sp, L, sp0, False, False, m, 1, mp)
    sp += lsp0[:m]


def _magic_c_py(
    y,
    X,
    sp0,
    def_sp,
    S,
    H,
    L,
    lsp0,
    gamma,
    scale,
    gcv,
    max_half,
    cS,
    rank_tol,
    tol,
    norm_const,
    n_score,
):
    """magic.c ``magic`` on the twins of :mod:`hea.models._mgcv_c` and the
    LAPACK of :mod:`hea._rlinalg`: same inputs, outputs and arithmetic as
    the Rust ``magic_c``."""
    n, q = X.shape
    m = len(cS)
    L_exists = L is not None
    mp = len(sp0) if L_exists else m
    Lf = None if L is None else np.asarray(L, dtype=float).ravel(order="F")
    # the pivoted QR of X (mgcv_pqr with one thread: dgeqp3, every column free)
    x = np.asarray(X, dtype=float).ravel(order="F")
    tau = np.zeros(max(q, 1))
    piv = np.zeros(max(q, 1), dtype=np.int64)
    mgcv_qr(x, n, q, piv, tau)
    pivot = piv[:q].copy()
    cucS = [0] * m
    for i in range(1, m):
        cucS[i] = cucS[i - 1] + cS[i - 1]
    s = np.asarray(S, dtype=float)[pivot, :].ravel(order="F")
    h = None
    if H is not None:
        h = np.asarray(H, dtype=float)[np.ix_(pivot, pivot)].ravel(order="F")
    # y0 = Q'y (its first q entries are Q_1'y), and y'y
    y = np.asarray(y, dtype=float)
    y0 = y[:n].copy()
    mgcv_qrqy_left(y0, x, tau, n, 1, q, True)
    yy = sumsq_s4(y[:n])
    Si = []
    for k in range(m):
        p = s[cucS[k] * q :]
        sik = np.zeros(q * q)
        mgcv_mmult(sik, p, p, False, True, q, q, cS[k])
        Si.append(sik)
    sp0 = np.array(sp0[:mp], dtype=float)
    def_sp = np.array(def_sp[:mp], dtype=float)
    autoinit = bool(np.any(sp0 <= 0.0))
    def_supplied = not bool(np.any(def_sp <= 0.0))
    if L_exists and not def_supplied:
        raise RuntimeError(
            "magic requires smoothing parameter starting values if L supplied"
        )
    # the R factor, for a norm of X and for the output
    rq = np.triu(mat(x, n, q)[:q, :])
    if m > 0 and not def_supplied:
        xms = _rfma_dot(*(2 * (rq.T[np.tril_indices(q)],)))
        xms /= float(n * q)
        for i in range(m):
            xx = _inorder(np.diagonal(mat(Si[i], q, q)))
            r_sms = xx / float(q * cS[i])
            def_sp[i] = xms / r_sms
    for i in range(mp):
        sp0[i] = math.log(def_sp[i]) if autoinit else math.log(sp0[i])
    sp = np.zeros(m)
    _map_sp(sp, Lf, sp0, lsp0)

    P = {
        "q": q,
        "R": rq,
        "Si": Si,
        "S": s,
        "cS": [int(c) for c in cS],
        "cucS": cucS,
        "H": h,
        "rank_tol": rank_tol,
        "y0": y0,
        "yy": yy,
        "gamma": gamma,
        "gcv": gcv,
        "norm_const": norm_const,
        "n_score": n_score,
    }
    f = _MagicFit(q)
    scale = _fit_magic(P, sp, scale, f)
    fit_call = 1
    g = _MagicDeriv(q, m)
    grad = np.zeros(mp)

    def lt_grad(grad, g1):
        if Lf is not None:
            mgcv_mmult(grad, Lf, g1, True, False, mp, 1, m)
        else:
            grad[:] = g1[:mp]

    # reset to the default any smoothing parameter the score is flat in
    if mp > 0 and not autoinit:
        _magic_gH(g, f, sp, scale, P)
        xx = 1e-4 * (1.0 + abs(f.score))
        ok = True
        lt_grad(grad, g.grad)
        for i in range(mp):
            if abs(grad[i]) < xx:
                sp0[i] = math.log(def_sp[i])
                ok = False
        _map_sp(sp, Lf, sp0, lsp0)
        if not ok:
            scale = _fit_magic(P, sp, scale, f)
            fit_call += 1

    min_score = f.score
    sd_step = np.zeros(mp)
    n_step = np.zeros(mp)
    use_sd = False
    it = 0
    step_fail = False
    msg = 0.0
    d_score = 1e10

    if autoinit and not def_supplied:
        # second guesses: scale rank(S_i) / b'S_i b
        col = 0
        for k in range(m):
            ck = cS[k]
            for j in range(ck):
                f.d[j] = dot_s8(s[(col + j) * q : (col + j) * q + q], f.b[:q])
            col += ck
            xx = _rfma_dot(f.d[:ck], f.d[:ck])
            sd_step[k] = math.log(scale * cS[k] / xx) - sp[k]
        use_sd = True

    if mp > 0:
        converged = False
        nsp = np.zeros(mp)
        u = np.zeros((m, m))
        while not converged:
            it += 1
            if it > 400:
                raise RuntimeError(
                    "magic, the gcv/ubre optimizer, failed to converge after 400 iterations."
                )
            ok = it > 1 or (autoinit and not def_supplied)
            try_ = 0
            step_sd = use_sd
            while ok:
                try_ += 1
                if try_ == 4 and not use_sd:
                    use_sd = True
                    step_sd = True
                step = sd_step if step_sd else n_step
                nsp[:] = sp0 + step
                _map_sp(sp, Lf, nsp, lsp0)
                scale = _fit_magic(P, sp, scale, f)
                fit_call += 1
                if f.score < min_score:
                    ok = False
                    d_score = min_score - f.score
                    min_score = f.score
                    sp0[:] = nsp
                else:
                    step /= 2.0
                if try_ == max_half - 1 and ok:
                    step[:] = 0.0
                if try_ == max_half:
                    ok = False
            if it > 3:
                converged = True
                if d_score > tol * (1.0 + min_score):
                    converged = False
                xx = math.sqrt(_rfma_dot(grad, grad))
                if xx > tol ** (1.0 / 3.0) * (1.0 + abs(min_score)):
                    converged = False
                if try_ == max_half:
                    converged = True
                if converged:
                    msg = math.sqrt(xx * xx / mp)
                    if try_ == max_half:
                        step_fail = True

            # the derivatives at the new point, and the search directions
            _map_sp(sp, Lf, sp0, lsp0)
            _magic_gH(g, f, sp, scale, P)
            u[:, :] = g.hess
            lt_grad(grad, g.grad)
            if Lf is not None:
                uf = u.ravel(order="F")
                u0 = np.zeros(m * mp)
                mgcv_mmult(u0, Lf, uf, True, False, mp, m, m)
                uh = np.zeros(mp * mp)
                mgcv_mmult(uh, u0, Lf, False, False, mp, mp, m)
                U = mat(uh, mp, mp)
            else:
                U = u.copy()
            ev, U = r_mgcv_symeig(U)
            ev, U = ev[::-1].copy(), np.asfortranarray(U[:, ::-1])
            use_sd = bool(np.any(ev < 0.0))
            if not use_sd:
                for i in range(mp):
                    sd_step[i] = dot_s8(U[:, i], grad) / ev[i]
                x_ = np.zeros(mp)
                for j in range(mp):
                    x_ = _rfma_vec(U[:, j], sd_step[j], x_)
                n_step[:] = -x_
                xx = abs(n_step[0])
                for v in n_step[1:]:
                    xx = max(xx, abs(v))
                if xx > 5.0:
                    xx = 5.0 / xx
                    n_step *= xx
            xx = abs(grad[0])
            for v in grad[1:]:
                xx = max(xx, abs(v))
            sd_step[:] = -grad / xx

        # check that no smoothing parameter's optimum is at +/- infinity
        for k in range(mp):
            ok = 5
            xx = 2.0
            sign = 1.0 if grad[k] < 0.0 else -1.0
            while ok > 0:
                sp0[k] += sign * xx
                _map_sp(sp, Lf, sp0, lsp0)
                ok -= 1
                scale = _fit_magic(P, sp, scale, f)
                if f.score < min_score:
                    min_score = f.score
                else:
                    ok = 0
                    sp0[k] += -sign * xx
        _map_sp(sp, Lf, sp0, lsp0)
        scale = _fit_magic(P, sp, scale, f)

    # rV = V D^{-1}, unpivoted; the parameters unpivoted
    rank = f.rank
    V = mat(f.v, q, rank)
    V /= f.d[:rank][None, :]
    rV = np.zeros((q, rank))
    rV[pivot, :] = V
    b = np.zeros(q)
    b[pivot] = f.b
    Rout = np.zeros((q, q))
    Rout[:, pivot] = rq
    info = (rank, not step_fail, not use_sd, it, fit_call)
    return b, np.exp(sp0), f.score, scale, info, msg, rV, Rout


def _magic_c(
    y,
    X,
    sp0,
    def_sp,
    S,
    H,
    L,
    lsp0,
    gamma,
    scale,
    gcv,
    max_half,
    cS,
    rank_tol,
    tol,
    norm_const,
    n_score,
):
    """mgcv's C ``magic`` as the R wrapper's ``.C(C_magic, ...)`` call makes
    it (one thread): returns ``(b, sp, score, scale, info, rms_grad, rV,
    R)`` with ``info = (rank, converged, hess_pos_def, iter,
    score_calls)``."""
    args = (
        np.ascontiguousarray(y, dtype=float),
        np.ascontiguousarray(X, dtype=float),
        np.ascontiguousarray(sp0, dtype=float),
        np.ascontiguousarray(def_sp, dtype=float),
        np.ascontiguousarray(S, dtype=float),
        None if H is None else np.ascontiguousarray(H, dtype=float),
        None if L is None else np.ascontiguousarray(L, dtype=float),
        np.ascontiguousarray(lsp0, dtype=float),
        float(gamma),
        float(scale),
        bool(gcv),
        int(max_half),
        [int(c) for c in cS],
        float(rank_tol),
        float(tol),
        float(norm_const),
        int(n_score),
    )
    if _magic_c_rs is not None:
        b, sp, score, scale, info, rms, rV, R = _magic_c_rs(*args)
        return (
            np.asarray(b),
            np.asarray(sp),
            score,
            scale,
            info,
            rms,
            np.asarray(rV),
            np.asarray(R),
        )
    return _magic_c_py(*args)


# ---------------------------------------------------------------------------
# The R wrapper (mgcv.r).
# ---------------------------------------------------------------------------


def magic(
    y,
    X,
    sp,
    slots,
    *,
    L=None,
    lsp0=None,
    rank=None,
    H=None,
    C=None,
    w=None,
    gamma: float = 1.0,
    scale: float = 1.0,
    gcv: bool = True,
    ridge_parameter: float | None = None,
    control: dict | None = None,
    extra_rss: float = 0.0,
    n_score: int | None = None,
) -> dict:
    """mgcv ``magic(y, X, sp, S, off, L, lsp0, rank, H, C, w, gamma, scale,
    gcv, ridge.parameter, control, extra.rss, n.score)``. The penalties come
    as ``slots`` (``S`` and the 0-based first column ``col_start``, mgcv's
    ``S`` and ``off``); ``rank`` is mgcv's ``rank`` (``None``: square roots
    by ``mroot(S, method = "svd")``, else ``mroot(S, rank, "chol")``); ``C``
    is a constraint matrix (rows are constraints) and ``w`` the square root
    weights (a vector) or a weight matrix. Any non-positive ``sp`` entry
    starts from ``initial.sp``.

    Returns R's list: ``b``, ``scale``, ``score``, ``sp``, ``sp_full``
    (``exp(L %*% log(sp))``), ``R`` (the unpivoted QR factor of the weighted
    design), ``rV`` (``cov(b) = rV rV' scale``) and ``gcv_info``
    (``full_rank``, ``rank``, ``fully_converged``, ``hess_pos_def``,
    ``iter``, ``score_calls``, ``rms_grad``)."""
    from .gam import _initial_sp, _lm_on_L, _mroot

    ctrl = {"tol": 1e-6, "step_half": 25, "rank_tol": float(np.finfo(float).eps) ** 0.5}
    if control:
        ctrl.update({k: v for k, v in control.items() if v is not None})
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if n_score is None:
        n_score = y.size
    sp = np.asarray(sp, dtype=float).ravel()
    n_p = len(slots)
    n_b = X.shape[1]
    def_sp = _initial_sp(X, slots) if n_p else sp.copy()

    if L is not None:
        L = np.asarray(L, dtype=float)
        if L.ndim != 2:
            raise ValueError("L must be a matrix.")
        if L.shape[0] < L.shape[1]:
            raise ValueError("L must have at least as many rows as columns.")
        if L.shape[0] != n_p or L.shape[1] != sp.size:
            raise ValueError("L has inconsistent dimensions.")
        if lsp0 is None:
            lsp0 = np.zeros(L.shape[0])
        if L.shape[1]:
            def_sp = r_exp(_lm_on_L(np.log(def_sp), L, lsp0))

    S = []
    for i, slot in enumerate(slots):
        B = (
            _mroot(slot.S, method="svd")
            if rank is None
            else _mroot(slot.S, rank=int(rank[i]), method="chol")
        )
        Ri = np.zeros((n_b, B.shape[1]))
        Ri[slot.col_start : slot.col_start + B.shape[0], :] = B
        S.append(Ri)

    n_con = 0
    ns_qr = None
    if C is not None:
        C = np.asarray(C, dtype=float)
        n_con = C.shape[0]
        if n_con > 0:
            # The null space of C is the last n.b - n.con columns of Q from
            # qr(t(C)); with no rows Q is the identity.
            ns_qr = r_qr(np.ascontiguousarray(C.T))
            X = np.ascontiguousarray(
                r_qr_qy(ns_qr, np.ascontiguousarray(X.T), transpose=True).T[
                    :, n_con:n_b
                ]
            )
            for i in range(n_p):
                Si = r_qr_qy(ns_qr, S[i], transpose=True)[n_con:n_b, :]
                if Si.shape[1] > Si.shape[0]:
                    Si = np.ascontiguousarray(
                        r_qr_R(r_qr(np.ascontiguousarray(Si.T))).T
                    )
                S[i] = Si
            if H is not None:
                H = r_qr_qy(ns_qr, np.asarray(H, dtype=float), transpose=True)[
                    n_con:n_b, :
                ]
                H = np.ascontiguousarray(
                    r_qr_qy(ns_qr, np.ascontiguousarray(H.T), transpose=True)[
                        n_con:n_b, :
                    ].T
                )
        full_rank = n_b - n_con
    else:
        full_rank = n_b

    if w is not None:
        w = np.asarray(w, dtype=float)
        if w.ndim == 2:
            if w.shape[0] != w.shape[1] or w.shape[1] != X.shape[0]:
                raise ValueError("dimensions of supplied w wrong.")
            y = r_matprod(w, y.reshape(-1, 1))[:, 0]
            X = r_matprod(w, X)
        else:
            if y.size != w.size:
                raise ValueError("w different length from y!")
            y = y * w
            X = w.ravel()[:, None] * X

    cS = [Si.shape[1] for Si in S]
    q = X.shape[1]
    Sall = np.concatenate(S, axis=1) if n_p else np.zeros((q, 0))
    rdef = X.shape[1] - X.shape[0]
    if rdef > 0:
        X = np.vstack([X, np.zeros((rdef, X.shape[1]))])
        y = np.concatenate([y, np.zeros(rdef)])

    if ridge_parameter is not None and ridge_parameter > 0:
        H = (
            np.diag(np.full(q, float(ridge_parameter)))
            if H is None
            else H + np.diag(np.full(q, float(ridge_parameter)))
        )
    L_full = np.eye(n_p) if L is None else L
    if lsp0 is None:
        lsp0 = np.zeros(L_full.shape[0])
    lsp0 = np.asarray(lsp0, dtype=float)

    b, sp_out, score, scale_out, info, rms, rV, R = _magic_c(
        y,
        X,
        sp,
        def_sp,
        Sall,
        H,
        L,
        lsp0,
        gamma,
        scale,
        gcv,
        ctrl["step_half"],
        cS,
        ctrl["rank_tol"],
        ctrl["tol"],
        extra_rss,
        n_score,
    )
    sp_full = r_exp(r_matprod(L_full, np.log(sp_out).reshape(-1, 1))[:, 0])
    rank_out = int(info[0])
    res = {
        "b": np.asarray(b, dtype=float),
        "scale": float(scale_out),
        "score": float(score),
        "sp": np.asarray(sp_out, dtype=float),
        "sp_full": sp_full,
        "R": np.asarray(R, dtype=float),
        "rV": np.asarray(rV, dtype=float)[:, :rank_out],
        "gcv_info": {
            "full_rank": full_rank,
            "rank": rank_out,
            "fully_converged": bool(info[1]),
            "hess_pos_def": bool(info[2]),
            "iter": int(info[3]),
            "score_calls": int(info[4]),
            "rms_grad": float(rms),
        },
    }
    if ns_qr is not None:
        bb = np.concatenate([np.zeros(n_con), res["b"]])
        res["b"] = r_qr_qy(ns_qr, bb)
        bm = np.zeros((n_b, res["rV"].shape[1]))
        bm[n_con:n_b, :] = res["rV"]
        res["rV"] = r_qr_qy(ns_qr, bm)
    return res


def magic_post_proc(X, obj: dict, w=None) -> dict:
    """mgcv ``magic.post.proc(X, object, w)``: from ``magic``'s ``rV``, the
    Bayesian covariance ``Vb = rV rV' scale``, the frequentist ``Ve``, the
    per-coefficient ``edf`` (``diag(V X'WX)``), ``edf1 = 2 edf -
    diag(F F)`` with ``F = V X'WX``, and the leverages ``hat``. ``w`` is a
    weight vector (``W = diag(w)``) or a matrix square root."""
    X = np.asarray(X, dtype=float)
    V = r_tcrossprod(np.asarray(obj["rV"], dtype=float))
    if w is not None:
        w = np.asarray(w, dtype=float)
        if w.ndim == 2:
            WX = X = r_matprod(w, X)
        else:
            WX = w.ravel()[:, None] * X
    else:
        WX = X
    M = r_matprod(WX, V)
    XWX = r_crossprod(np.asarray(obj["R"], dtype=float))
    F = Ve = r_matprod(V, XWX)
    edf1 = r_rowsums(np.ascontiguousarray(Ve.T) * Ve)
    Ve = r_matprod(Ve, V) * obj["scale"]
    B = X * M
    hat = r_rowsums(B)
    edf = r_colsums(B)
    Vb = V * obj["scale"]
    return {"Ve": Ve, "Vb": Vb, "hat": hat, "edf": edf, "edf1": 2 * edf - edf1, "F": F}

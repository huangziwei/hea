"""quantreg's ``rqfnb`` (rqfnb.f, quantreg 6.1, GPL >= 2): Portnoy and
Koenker's Frisch-Newton interior point method for a regression quantile,
``lpfnb``'s primal-dual predictor-corrector iterations on the bounded
dual ``max c'x  s.t.  A x = b, 0 <= x <= u`` with ``A = t(X)``, ``c =
-y`` and ``b = (1 - tau) colSums(X)``; its dual vector ``y`` is minus the
coefficients.

Each step solves ``A diag(d) A' dy = r`` by ``stepy``: ``n`` rank-one
``DSYR('U')`` updates, then LAPACK ``DPOSV``; the corrector reuses that
Cholesky factor through ``DPOTRS``. R's BLAS (Accelerate on arm64 macOS)
forms each ``DSYR`` entry as one fused multiply-add of ``alpha*x(i)`` and
``x(j)``, so an entry of ``A diag(d) A'`` is one in-order chain of fused
products over the observations, computed here without the ``n`` calls.
The other BLAS calls go to the library R links (:mod:`hea._rblas`); the
work vectors lie where R's ``.Fortran`` puts them, since ``ddot`` rounds
by its second operand's address. Where R's arm64 build contracts ``a*b +
c`` (the step-length polynomial ``g``, the corrector's ``dr``, ``dx``,
``dz`` and ``dw``, including across ``dxdz`` and ``dsdw``) the copy
contracts it too (:func:`hea._rfma._rfma`); ``dmin1``/``dmax1`` are
``fminnm``/``fmaxnm``.
"""

from __future__ import annotations

import numpy as np

from .._dispatch import rs_fn
from .._rblas import daxpy, ddot, dgemv, dtrsm
from .._rfma import _rfma, _rfma_dot, _rfma_vec
from .._rlapack import fmin, r_vec
from .._rlinalg import r_dpotrf

_rqfnb_rs = rs_fn("rqfnb_impl")

_BIG = 1.0e20
_MAXIT = 500


def rqfnb(x, c, rhs, x0: float, beta: float, eps: float):
    """``.Fortran("rqfnb", ...)`` as ``rq.fit.fnb`` calls it: ``x`` the
    ``n x p`` design (passed as ``t(x)``), ``c = -y``, ``rhs`` the dual's
    right-hand side, ``d = u = rep(1, n)`` and the dual start ``x0 = 1 -
    tau``. Returns what R reads: ``wp[1:p]`` (minus the coefficients),
    ``nit`` (the iterations, the corrector steps and ``n``) and
    ``info`` (non-zero when a Cholesky factorization failed)."""
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    at = np.ascontiguousarray(x).ravel()
    c = np.ascontiguousarray(c, dtype=float).ravel()
    rhs = np.ascontiguousarray(rhs, dtype=float).ravel()
    if _rqfnb_rs is not None:
        y, nit, info = _rqfnb_rs(at, c, rhs, n, p, float(x0), float(beta), float(eps))
        return np.asarray(y), [int(v) for v in nit], int(info)
    return _rqfnb_py(at, c, rhs, n, p, float(x0), float(beta), float(eps))


def _fmaxnm0(v: np.ndarray) -> np.ndarray:
    """``dmax1(v, 0)`` elementwise as ``fmaxnm`` forms it: NaN gives 0
    and a zero is +0."""
    out = np.fmax(v, 0.0)
    out[out == 0.0] = 0.0
    return out


def _fminnm_over(start: float, *cands: np.ndarray) -> float:
    """``start`` lowered by ``fminnm`` with each candidate in turn: NaNs
    are passed over and -0 is below +0."""
    m = start
    for v in cands:
        if v.size:
            m = float(np.fmin.reduce(v, initial=m))
    if m == 0.0:
        neg = any((v.size and bool(np.any((v == 0.0) & np.signbit(v)))) for v in cands)
        m = -0.0 if neg or np.signbit(start) else 0.0
    return m


def _stepy(A: np.ndarray, d: np.ndarray, b: np.ndarray, ada: np.ndarray) -> int:
    """``stepy``: ``ada = A diag(d) A'`` in its upper triangle, then
    ``DPOSV('U')`` on ``b``, written over ``b``; the factor is left in
    ``ada``. Returns ``INFO``."""
    p = A.shape[0]
    ax = d[None, :] * A
    ada[:, :] = 0.0
    for col in range(p):
        for row in range(col + 1):
            ada[row, col] = _rfma_dot(ax[row], A[col])
    u, info = r_dpotrf(ada)
    if info != 0:
        return info
    ada[:, :] = u
    _dpotrs(ada, b)
    return 0


def _dpotrs(ada: np.ndarray, b: np.ndarray) -> None:
    """``DPOTRS('U', p, 1, ada, p, b, p, info)``: two ``DTRSM`` solves with
    the upper Cholesky factor, written over ``b``."""
    p = ada.shape[0]
    v = dtrsm(1.0, ada, b.reshape(p, 1), trans_a=1)
    b[:] = dtrsm(1.0, ada, v)[:, 0]


def _rqfnb_py(at, c_in, rhs, n: int, p: int, x0: float, beta: float, eps: float):
    """The Python copy of the extension's ``rqfnb_impl``."""
    a = r_vec(n * p)
    a[:] = at
    A = a.reshape((p, n), order="F")
    c = r_vec(n)
    c[:] = c_in
    b = r_vec(p)
    b[:] = rhs
    d = r_vec(n)
    u = r_vec(n)
    u[:] = 1.0
    wn = r_vec(10 * n)
    wn[:n] = x0
    wp = r_vec((p + 3) * p)
    X, S, Z, W, DX, DS, DZ, DW, DR = (wn[k * n : (k + 1) * n] for k in range(9))
    Y, DY, RHS = wp[:p], wp[p : 2 * p], wp[2 * p : 3 * p]
    ADA = wp[3 * p :].reshape((p, p), order="F")
    nit = [0, 0, n]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        Y[:] = dgemv(1.0, A, c)
        d[:] = 1.0
        info = _stepy(A, d, Y, ADA)
        if info != 0:
            return Y.copy(), nit, info
        S[:] = c
        S[:] = dgemv(-1.0, A, Y, 1.0, S, trans=1)
        small = np.abs(S) < eps
        Z[:] = _fmaxnm0(S)
        W[:] = _fmaxnm0(-S)
        Z[small] += eps
        W[small] += eps
        S[:] = u - X
        gap = ddot(Z, X) + ddot(W, S)
        while gap > eps and nit[0] < _MAXIT:
            nit[0] += 1
            d[:] = 1.0 / (Z / X + W / S)
            DS[:] = Z - W
            DZ[:] = d * DS
            DY[:] = b
            DY[:] = dgemv(-1.0, A, X, 1.0, DY)
            DY[:] = dgemv(1.0, A, DZ, 1.0, DY)
            RHS[:] = DY
            info = _stepy(A, d, DY, ADA)
            if info != 0:
                return Y.copy(), nit, info
            DS[:] = dgemv(1.0, A, DY, -1.0, DS, trans=1)
            DX[:] = d * DS
            DS[:] = -DX
            DZ[:] = -(Z * (DX / X + 1.0))
            DW[:] = -(W * (DS / S + 1.0))
            deltap, deltad = _step_lengths(X, S, Z, W, DX, DS, DZ, DW)
            deltap = fmin(beta * deltap, 1.0)
            deltad = fmin(beta * deltad, 1.0)
            if fmin(deltap, deltad) < 1.0:
                nit[1] += 1
                mu = ddot(X, Z) + ddot(S, W)
                g = _rfma(ddot(DX, Z), deltap, mu)
                g = _rfma(ddot(DZ, X), deltad, g)
                dpd = deltap * deltad
                g = _rfma(dpd, ddot(DZ, DX), g)
                g = _rfma(ddot(DS, W), deltap, g)
                g = _rfma(ddot(DW, S), deltad, g)
                g = _rfma(dpd, ddot(DS, DW), g)
                t = g / mu
                mu = (((t * t) * t) * mu) / float(2 * n)
                DR[:] = d * (
                    _rfma_vec(1.0 / S - 1.0 / X, mu, (DX * DZ) / X) - (DS * DW) / S
                )
                swap = RHS.copy()
                RHS[:] = DY
                DY[:] = swap
                DY[:] = dgemv(1.0, A, DR, 1.0, DY)
                _dpotrs(ADA, DY)
                u[:] = dgemv(1.0, A, DY, trans=1)
                dx0, dz0, ds0, dw0 = DX.copy(), DZ.copy(), DS.copy(), DW.copy()
                DX[:] = _rfma_vec(d, (u - Z) + W, -DR)
                DS[:] = -DX
                DZ[:] = _rfma_vec(-dx0, dz0, _rfma_vec(-Z, DX, mu)) / X - Z
                DW[:] = _rfma_vec(-ds0, dw0, _rfma_vec(W, DX, mu)) / S - W
                deltap, deltad = _step_lengths(X, S, Z, W, DX, DS, DZ, DW)
                deltap = fmin(beta * deltap, 1.0)
                deltad = fmin(beta * deltad, 1.0)
            daxpy(DX, X, deltap)
            daxpy(DS, S, deltap)
            daxpy(DY, Y, deltad)
            daxpy(DZ, Z, deltad)
            daxpy(DW, W, deltad)
            gap = ddot(Z, X) + ddot(W, S)
        daxpy(W, Z, -1.0)
        swap = Z.copy()
        Z[:] = X
        X[:] = swap
    return Y.copy(), nit, 0


def _step_lengths(X, S, Z, W, DX, DS, DZ, DW) -> tuple[float, float]:
    """The largest steps keeping ``x``, ``s`` (primal) and ``z``, ``w``
    (dual) non-negative, from ``big``."""
    mx, ms, mz, mw = DX < 0, DS < 0, DZ < 0, DW < 0
    deltap = _fminnm_over(_BIG, -X[mx] / DX[mx], -S[ms] / DS[ms])
    deltad = _fminnm_over(_BIG, -Z[mz] / DZ[mz], -W[mw] / DW[mw])
    return deltap, deltad

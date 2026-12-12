"""lme4's profiled LMM deviance, ``lmer_dev``, on ``merPredD``/``lmerResp``
state: the pure-Python copy of ``hea._rs.LmerDev``.

Both compute what lme4's compiled code computes, operation for operation, so
the deviance at a given ``theta`` is lme4's to the last bit. lme4 builds Eigen
with ``-DEIGEN_DONT_VECTORIZE``, which fixes the arithmetic of every dense
step: the GEBP register block is ``mr = 1`` by ``nr = 4`` with the non-x86
cache defaults, GEBP's ``madd`` and Eigen's generic ``pmadd`` are a multiply
and an add (two roundings), and a column in a full panel of four accumulates
even and odd depth in separate registers. A one-statement ``x += a*b`` in
lme4's loops and in Eigen's sparse products is clang-contracted, which
:func:`hea._rfma._rfma` reproduces per architecture.

The factor is CHOLMOD's as lme4 drives it: analyzed once on the formed
``LamtUt LamtUt'`` (lower), factorized from ``LamtUt`` with ``beta = 1``.
:func:`lmer_factor` makes it.

``V``, ``Ut``, ``VtV`` and the residuals at ``linPred(0)`` depend only on the
prior weights, so they are computed once; lme4 recomputes the same values on
every call. They are recomputed when ``delb`` or ``delu`` holds a non-finite
value, where ``0 * delb`` is not zero.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csc_array

from hea._dispatch import rs_fn
from hea._libm import c_log
from hea._rfma import _rfma
from hea.sparse import cho_factor

__all__ = ["LmerDevPy", "lamtut_pattern", "lmer_factor", "make_lmer_dev"]

_LmerDevRs = rs_fn("LmerDev")

_L1, _L2, _L3 = 16 * 1024, 512 * 1024, 512 * 1024
_MR, _NR = 1, 4
_TRI_BLOCK = 4
_PANEL = 8


_lamtut_pattern_rs = rs_fn("lamtut_pattern")


def lamtut_pattern(lt_p, lt_i, zt_p, zt_i, q):
    """The structural product ``Lambdat %*% Ut``: per column of ``Zt``, the
    sorted union of ``Lambdat``'s columns its rows name. The compiled
    ``hea._rs.lamtut_pattern`` when the extension is there, else
    :func:`_lamtut_pattern_py`."""
    if _lamtut_pattern_rs is not None:
        lt_p, lt_i, zt_p, zt_i = (
            np.ascontiguousarray(a, dtype=np.int64) for a in (lt_p, lt_i, zt_p, zt_i)
        )
        return _lamtut_pattern_rs(lt_p, lt_i, zt_p, zt_i, int(q))
    return _lamtut_pattern_py(lt_p, lt_i, zt_p, zt_i, q)


def _lamtut_pattern_py(lt_p, lt_i, zt_p, zt_i, q):
    """:func:`lamtut_pattern` in Python."""
    n = len(zt_p) - 1
    lu_p = np.zeros(n + 1, dtype=np.int64)
    rows = []
    for j in range(n):
        seen = set()
        for k in zt_i[zt_p[j] : zt_p[j + 1]]:
            seen.update(lt_i[lt_p[k] : lt_p[k + 1]].tolist())
        col = sorted(seen)
        rows.extend(col)
        lu_p[j + 1] = lu_p[j] + len(col)
    return lu_p, np.asarray(rows, dtype=np.int64)


def lmer_factor(lu_p, lu_i, q, n):
    """CHOLMOD's symbolic analysis of the formed ``LamtUt LamtUt'``, lower
    stored half (``merPredD``'s ``analyzePattern``); the values handed in are
    the pattern's product plus the identity, which only makes the first
    numeric factorization defined. A supernodal factor issues its dense calls
    as R's CHOLMOD does (``r_blas``)."""
    ones = csc_array((np.ones(lu_i.size), lu_i, lu_p), shape=(q, n))
    M = (ones @ ones.T + csc_array(np.eye(q))).tocsc()
    return cho_factor(M, lower=True, r_blas=True)


def _blocking_sizes(k, m, n, kc_factor=1):
    """``evaluateProductBlockingSizesHeuristic``: ``(kc, mc)``; products use
    ``kc_factor = 1``, triangular solves 4."""
    if max(k, m, n) < 48:
        return k, m
    k_peeling = 8
    k_div = kc_factor * (_MR * 8 + _NR * 8)
    k_sub = _MR * _NR * 8
    max_kc = max(((_L1 - k_sub) // k_div) & ~(k_peeling - 1), 1)
    old_k = k
    if k > max_kc:
        k = (
            max_kc
            if k % max_kc == 0
            else max_kc
            - k_peeling
            * ((max_kc - 1 - (k % max_kc)) // (k_peeling * (k // max_kc + 1)))
        )
    actual_l2 = 1572864
    remaining_l1 = _L1 - k_sub - m * k * 8
    if remaining_l1 >= _NR * 8 * k:
        max_nc = remaining_l1 // (k * 8)
    else:
        max_nc = (3 * actual_l2) // (2 * 2 * max_kc * 8)
    nc = min(actual_l2 // (2 * k * 8), max_nc) & ~(_NR - 1)
    if n > nc or old_k != k:
        return k, m
    problem_size = k * n * 8
    actual_lm = actual_l2
    max_mc = m
    if problem_size <= 1024:
        actual_lm = _L1
    elif _L3 != 0 and problem_size <= 32768:
        actual_lm = _L2
        max_mc = min(576, max_mc)
    mc = min(actual_lm // (3 * k * 8), max_mc)
    if mc > _MR:
        mc -= mc % _MR
    elif mc == 0:
        return k, m
    m = mc if m % mc == 0 else mc - _MR * ((mc - (m % mc)) // (_MR * (m // mc + 1)))
    return k, m


def _seq_sum(start, terms):
    """``s = start; s = s + t`` for each term in order."""
    return float(np.add.accumulate(np.concatenate(([start], terms)))[-1])


def _gebp_acc(a, b, split):
    """One output of ``lhs_process_one_packet`` over a depth panel."""
    prod = a * b
    if split:
        pk = len(a) & ~7
        c = _seq_sum(0.0, prod[0:pk:2])
        d = _seq_sum(0.0, prod[1:pk:2])
        return _seq_sum(c + d, prod[pk:])
    return _seq_sum(0.0, prod)


def _gebp(out, A, k2, akc, rows, cols, alpha):
    packet_cols4 = (len(cols) // 4) * 4
    for jj, j in enumerate(cols):
        b = A[k2 : k2 + akc, j]
        for i in rows:
            acc = _gebp_acc(A[k2 : k2 + akc, i], b, jj < packet_cols4)
            out[i, j] = acc * alpha + out[i, j]


def _gemm(lhs, rhs):
    """Eigen's ``MatrixXd(lhs * rhs)`` (``generic_product_impl::evalTo``):
    below ``rhs.rows() + dst.rows() + dst.cols() < 20`` the lazy product,
    each coefficient the redux of its products from the first; otherwise a
    zeroed destination plus the sequential GEMM through GEBP, depth-blocked
    by ``kc``, with ``alpha = 1``."""
    m, k = lhs.shape
    n = rhs.shape[1]
    out = np.zeros((m, n))
    if k + m + n < 20 and k > 0:
        for i in range(m):
            for j in range(n):
                prod = lhs[i, :] * rhs[:, j]
                out[i, j] = _seq_sum(prod[0], prod[1:])
        return out
    if m == 0 or n == 0 or k == 0:
        return out
    kc, _mc = _blocking_sizes(k, m, n)
    packet_cols4 = (n // 4) * 4
    for k2 in range(0, k, kc):
        akc = min(k2 + kc, k) - k2
        for j in range(n):
            b = rhs[k2 : k2 + akc, j]
            for i in range(m):
                acc = _gebp_acc(lhs[i, k2 : k2 + akc], b, j < packet_cols4)
                out[i, j] = acc * 1.0 + out[i, j]
    return out


def _rank_update_upper(out, A, alpha):
    """``out.selfadjointView<Upper>().rankUpdate(A.adjoint(), alpha)``."""
    depth, size = A.shape
    if size == 0 or depth == 0:
        return
    kc, mc = _blocking_sizes(depth, size, size)
    mc = min(size, mc)
    if mc > _NR:
        mc = (mc // _NR) * _NR
    for k2 in range(0, depth, kc):
        akc = min(k2 + kc, depth) - k2
        for i2 in range(0, size, mc):
            amc = min(i2 + mc, size) - i2
            for j in range(0, amc, _TRI_BLOCK):
                bs = min(_TRI_BLOCK, amc - j)
                c0 = i2 + j
                _gebp(out, A, k2, akc, range(i2, c0), range(c0, c0 + bs), alpha)
                packet_cols4 = (bs // 4) * 4
                buf = np.zeros((_TRI_BLOCK, _TRI_BLOCK))
                for jj in range(bs):
                    b = A[k2 : k2 + akc, c0 + jj]
                    for ii in range(jj + 1):
                        acc = _gebp_acc(A[k2 : k2 + akc, c0 + ii], b, jj < packet_cols4)
                        buf[ii, jj] = acc * alpha + 0.0
                for j1 in range(bs):
                    for i1 in range(j1 + 1):
                        out[c0 + i1, c0 + j1] = out[c0 + i1, c0 + j1] + buf[i1, j1]
            _gebp(out, A, k2, akc, range(i2, i2 + amc), range(i2 + amc, size), alpha)


def _rank_update_lower(out, A, alpha):
    """``out.selfadjointView<Lower>().rankUpdate(A', alpha)``: column ``i`` of
    ``A`` is row ``i`` of the operand."""
    depth, size = A.shape
    if size == 0 or depth == 0:
        return
    kc, mc = _blocking_sizes(depth, size, size)
    mc = min(size, mc)
    if mc > _NR:
        mc = (mc // _NR) * _NR
    for k2 in range(0, depth, kc):
        akc = min(k2 + kc, depth) - k2
        for i2 in range(0, size, mc):
            amc = min(i2 + mc, size) - i2
            _gebp(out, A, k2, akc, range(i2, i2 + amc), range(i2), alpha)
            for j in range(0, amc, _TRI_BLOCK):
                bs = min(_TRI_BLOCK, amc - j)
                c0, c1 = i2 + j, i2 + j + bs
                packet_cols4 = (bs // 4) * 4
                buf = np.zeros((_TRI_BLOCK, _TRI_BLOCK))
                for jj in range(bs):
                    b = A[k2 : k2 + akc, c0 + jj]
                    for ii in range(jj, bs):
                        acc = _gebp_acc(A[k2 : k2 + akc, c0 + ii], b, jj < packet_cols4)
                        buf[ii, jj] = acc * alpha + 0.0
                for j1 in range(bs):
                    for i1 in range(j1, bs):
                        out[c0 + i1, c0 + j1] = out[c0 + i1, c0 + j1] + buf[i1, j1]
                _gebp(out, A, k2, akc, range(c1, i2 + amc), range(c0, c1), alpha)


def _unsc(rx):
    """``merPredD::unsc()``: ``tcrossprod(RXi)`` with ``RXi =
    RX.matrixU().solve(I)`` for the ``LLT`` factor ``rx`` (lower triangle),
    the unscaled covariance of the fixed effects; the lower triangle from
    Eigen's ``rankUpdate``, mirrored to the upper."""
    p = rx.shape[0]
    rxi = _trsm_upper_inverse(rx)
    out = np.zeros((p, p))
    _rank_update_lower(out, np.ascontiguousarray(rxi.T), 1.0)
    return np.tril(out) + np.tril(out, -1).T


def _trsm_upper_inverse(L):
    """``RX.matrixU().solve(I)`` for the ``LLT`` factor ``L`` (lower
    triangle): ``triangular_solve_matrix`` on the left with the row-major
    upper ``tri(i, j) = L[j, i]``, panels of four rows from the bottom."""
    p = L.shape[0]
    other = np.eye(p)
    if p == 0:
        return other
    kc, mc = _blocking_sizes(p, p, p, 4)
    mc = min(mc, p)
    subcols = max(((_L2 // (4 * 8 * p)) // _NR) * _NR, _NR)
    small = max(_MR, _NR)
    k2 = p
    while k2 > 0:
        akc = min(k2, kc)
        for j2 in range(0, p, subcols):
            acols = min(p - j2, subcols)
            pc4 = (acols // 4) * 4
            for k1 in range(0, akc, small):
                pw = min(akc - k1, small)
                for k in range(pw):
                    i = k2 - k1 - k - 1
                    s = i + 1
                    a = 1.0 / L[i, i]
                    for j in range(j2, j2 + acols):
                        b = 0.0
                        for i3 in range(k):
                            b = _rfma(float(L[s + i3, i]), float(other[s + i3, j]), b)
                        other[i, j] = (other[i, j] - b) * a
                length_target = akc - k1 - pw
                start_block = k2 - k1 - pw
                if length_target > 0:
                    start_target = k2 - akc
                    blk = slice(start_block, start_block + pw)
                    for jj, j in enumerate(range(j2, j2 + acols)):
                        for r in range(start_target, start_target + length_target):
                            acc = _gebp_acc(L[blk, r], other[blk, j], jj < pc4)
                            other[r, j] = other[r, j] - acc
        if k2 > kc:
            end = k2 - kc
            pc4 = (p // 4) * 4
            blk = slice(k2 - akc, k2)
            for i2 in range(0, end, mc):
                amc = min(mc, end - i2)
                for j in range(p):
                    for r in range(i2, i2 + amc):
                        acc = _gebp_acc(L[blk, r], other[blk, j], j < pc4)
                        other[r, j] = other[r, j] - acc
        k2 -= akc
    return other


def _gemv_col(A, x, res, alpha, lda):
    """Column-major GEMV: ``res[i] = (sum_j A[i, j] x[j]) * alpha + res[i]``
    per block of columns."""
    rows, cols = A.shape
    if cols == 0:
        return
    block_cols = cols if cols < 128 else (16 if lda * 8 < 32000 else 4)
    for j2 in range(0, cols, block_cols):
        jend = min(j2 + block_cols, cols)
        prod = A[:, j2:jend] * x[j2:jend]
        c = np.add.accumulate(
            np.concatenate((np.zeros((rows, 1)), prod), axis=1), axis=1
        )[:, -1]
        res[:rows] = c * alpha + res[:rows]


def _gemv_row_t(M, x, res, alpha):
    """``M.adjoint() * x`` by the row-major GEMV: ``res[c] += alpha * sum``,
    fused."""
    for c in range(M.shape[1]):
        res[c] = _rfma(alpha, _seq_sum(0.0, M[:, c] * x), res[c])


def _llt_unblocked(m, ld=None):
    """``llt_inplace<Lower>::unblocked`` in place on ``m``, a block of a
    column-major matrix with leading dimension ``ld``; returns the failing
    column or -1."""
    p = m.shape[0]
    ld = p if ld is None else ld
    for k in range(p):
        rs = p - k - 1
        x = m[k, k]
        if k > 0:
            sq = m[k, :k] * m[k, :k]
            x -= _seq_sum(sq[0], sq[1:])
        if x <= 0.0:
            return k
        x = math.sqrt(x)
        m[k, k] = x
        if k > 0 and rs > 0:
            if rs == 1:
                # GemvProduct's scaleAndAddTo: the inner product for one row,
                # dst += alpha * dot contracted
                prod = m[k + 1, :k] * m[k, :k]
                m[k + 1, k] = _rfma(-1.0, _seq_sum(prod[0], prod[1:]), m[k + 1, k])
            else:
                col = m[k + 1 :, k].copy()
                _gemv_col(m[k + 1 :, :k], m[k, :k].copy(), col, -1.0, ld)
                m[k + 1 :, k] = col
        if rs > 0:
            m[k + 1 :, k] = m[k + 1 :, k] / x
    return -1


def _trsm_right_upper(T, other):
    """``T.triangularView<Upper>().solveInPlace<OnTheRight>(other)`` with the
    row-major upper ``T``: ``triangular_solve_matrix<OnTheRight, Upper,
    RowMajor, ColMajor>``, column panels of four from the left."""
    size = T.shape[0]
    rows = other.shape[0]
    if size == 0 or rows == 0:
        return
    kc, mc = _blocking_sizes(size, rows, size, 4)
    mc = min(rows, mc)
    small = max(_MR, _NR)
    for k2 in range(0, size, kc):
        akc = min(size - k2, kc)
        start_panel = k2 + akc
        rs = size - k2 - akc
        for i2 in range(0, rows, mc):
            amc = min(mc, rows - i2)
            for j2 in range(0, akc, small):
                pw = min(akc - j2, small)
                abs_j2 = k2 + j2
                if j2 > 0:
                    pc4 = (pw // 4) * 4
                    for jj in range(pw):
                        b = T[k2 : k2 + j2, abs_j2 + jj]
                        for i in range(i2, i2 + amc):
                            acc = _gebp_acc(other[i, k2 : k2 + j2], b, jj < pc4)
                            other[i, abs_j2 + jj] = other[i, abs_j2 + jj] - acc
                for k in range(pw):
                    j = abs_j2 + k
                    for k3 in range(k):
                        b = float(T[abs_j2 + k3, j])
                        for i in range(i2, i2 + amc):
                            other[i, j] = _rfma(
                                -float(other[i, abs_j2 + k3]), b, float(other[i, j])
                            )
                    inv = 1.0 / T[j, j]
                    other[i2 : i2 + amc, j] = other[i2 : i2 + amc, j] * inv
            if rs > 0:
                pc4 = (rs // 4) * 4
                for jj in range(rs):
                    c = start_panel + jj
                    b = T[k2 : k2 + akc, c]
                    for i in range(i2, i2 + amc):
                        acc = _gebp_acc(other[i, k2 : k2 + akc], b, jj < pc4)
                        other[i, c] = other[i, c] - acc


def _llt_blocked(m):
    """``llt_inplace<Lower>::blocked`` in place; returns the failing column
    or -1. Below 32 the unblocked factorization; otherwise per block of
    ``size / 8`` rounded down to a multiple of 16 (between 8 and 128) the
    diagonal block unblocked, ``A21`` solved against ``A11'`` on the right
    and ``A22`` downdated by ``A21 A21'``."""
    size = m.shape[0]
    if size < 32:
        return _llt_unblocked(m)
    block_size = min(max(((size // 8) // 16) * 16, 8), 128)
    for k in range(0, size, block_size):
        bs = min(block_size, size - k)
        rs = size - k - bs
        ret = _llt_unblocked(m[k : k + bs, k : k + bs], size)
        if ret >= 0:
            return k + ret
        if rs > 0:
            a21 = m[k + bs :, k : k + bs]
            _trsm_right_upper(np.tril(m[k : k + bs, k : k + bs]).T, a21)
            _rank_update_lower(m[k + bs :, k + bs :], np.ascontiguousarray(a21.T), -1.0)
    return -1


def _trsv_lower(L, r):
    """``triangular_solve_vector<OnTheLeft, Lower, ColMajor>``."""
    size = L.shape[0]
    for pi in range(0, size, _PANEL):
        apw = min(size - pi, _PANEL)
        for k in range(apw):
            i = pi + k
            if r[i] != 0.0:
                r[i] = r[i] / L[i, i]
                ri = r[i]
                for t in range(i + 1, pi + apw):
                    r[t] = r[t] - ri * L[t, i]
        end = pi + apw
        if size > end:
            tail = r[end:].copy()
            _gemv_col(L[end:, pi:end], r[pi:end].copy(), tail, -1.0, size)
            r[end:] = tail


def _trsv_upper_of_lower(L, r):
    """``triangular_solve_vector<OnTheLeft, Upper, RowMajor>`` on ``L'``."""
    size = L.shape[0]
    pi = size
    while pi > 0:
        apw = min(pi, _PANEL)
        if size > pi:
            start = pi - apw
            head = r[start:pi].copy()
            _gemv_row_t(L[pi:, start:pi], r[pi:].copy(), head, -1.0)
            r[start:pi] = head
        for k in range(apw):
            i = pi - k - 1
            s0 = i + 1
            if k > 0:
                prod = L[s0 : s0 + k, i] * r[s0 : s0 + k]
                r[i] = r[i] - _seq_sum(prod[0], prod[1:])
            if r[i] != 0.0:
                r[i] = r[i] / L[i, i]
        pi -= apw


def _sum_sq(v):
    """``squaredNorm()``: the first square, then each square added."""
    if v.size == 0:
        return 0.0
    sq = v * v
    return _seq_sum(sq[0], sq[1:])


def _ldet_a(F):
    """Matrix's ``cholmod_factor_ldetA``: ``2 log|d|`` per column of a
    supernodal factor, ``log(d*d)`` of a simplicial ``LL'`` one."""
    d = np.asarray(F.L.diagonal(), dtype=float)
    ans = 0.0
    if F.is_super:
        for x in d.tolist():
            ans += 2.0 * c_log(abs(x))
    else:
        for x in d.tolist():
            ans += c_log(x * x)
    return ans


class LmerDevPy:
    """The state of one LMM's ``merPredD`` and ``lmerResp``, and ``lmer_dev``
    on it. Arguments are :class:`hea._rs.LmerDev`'s, with ``factor`` the
    :class:`hea.sparse.Factor` from :func:`lmer_factor`."""

    def __init__(
        self,
        x,
        n,
        p,
        y,
        offset,
        weights,
        zt_p,
        zt_i,
        zt_x,
        lt_p,
        lt_i,
        lind,
        lu_p,
        lu_i,
        reml,
        factor,
    ):
        self.n, self.p = int(n), int(p)
        self.q = len(lt_p) - 1
        self._reml = int(reml)
        self.X = np.asarray(x, dtype=float).reshape((self.n, self.p), order="F")
        self.y = np.asarray(y, dtype=float)
        self._offset = np.asarray(offset, dtype=float)
        w = np.asarray(weights, dtype=float)
        self.sqrtrwt = np.sqrt(w)
        lw = np.array([c_log(v) for v in w.tolist()])
        self._ldw = _seq_sum(lw[0], lw[1:]) if lw.size else 0.0
        self.zt_p, self.zt_i = np.asarray(zt_p), np.asarray(zt_i)
        self.zt_x = np.asarray(zt_x, dtype=float)
        self.lt_p, self.lt_i = np.asarray(lt_p), np.asarray(lt_i)
        self.lind = np.asarray(lind, dtype=np.int64)
        self.lu_p, self.lu_i = np.asarray(lu_p), np.asarray(lu_i)
        self.F = factor
        if factor.n != self.q:
            raise ValueError("LmerDev: the factor's order must be q")
        self.lt_x = np.zeros(self.lind.size)
        self.lu_x = np.zeros(self.lu_i.size)
        col_of = np.repeat(np.arange(self.n), np.diff(self.zt_p))
        self.ut_x = self.zt_x * self.sqrtrwt[col_of]
        self.V = self.sqrtrwt[:, None] * self.X
        self._vtv = np.zeros((self.p, self.p))
        _rank_update_upper(self._vtv, self.V, 1.0)
        self._rzx = np.zeros((self.q, self.p))
        self._rx = np.zeros((self.p, self.p))
        self._utr = np.zeros(self.q)
        self._delu = np.zeros(self.q)
        self._delb = np.zeros(self.p)
        self._mu = np.zeros(self.n)
        self._wtres = np.zeros(self.n)
        self._ldl2 = self._ldrx2 = self._wrss = self._sqrl = 0.0
        self._wtres0 = self._lin_pred_mu(0.0)[1]
        self._vtr0 = np.zeros(self.p)
        _gemv_row_t(self.V, self._wtres0, self._vtr0, 1.0)

    def _lin_pred_mu(self, f):
        """``linPred(f)`` at ``beta0 = u0 = 0``, then ``updateMu``:
        ``(mu, wtres, wrss)``."""
        n, q = self.n, self.q
        beta = 0.0 + f * self._delb
        u = 0.0 + f * self._delu
        xb = np.zeros(n)
        _gemv_col(self.X, beta, xb, 1.0, n)
        b = np.zeros(q)
        for j in range(q):
            tmp = 0.0
            for k in range(self.lt_p[j], self.lt_p[j + 1]):
                tmp = _rfma(self.lt_x[k], u[self.lt_i[k]], tmp)
            b[j] = _rfma(1.0, tmp, b[j])
        zb = np.zeros(n)
        for j in range(n):
            tmp = 0.0
            for k in range(self.zt_p[j], self.zt_p[j + 1]):
                tmp = _rfma(self.zt_x[k], b[self.zt_i[k]], tmp)
            zb[j] = _rfma(1.0, tmp, 0.0)
        mu = self._offset + (xb + zb)
        wtres = self.sqrtrwt * (self.y - mu)
        return mu, wtres, _sum_sq(wtres)

    def _update_lamtut(self):
        """``merPredD::updateLamtUt``."""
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

    def _evaluate(self, theta):
        n, p, q = self.n, self.p, self.q
        self.lt_x[:] = np.asarray(theta, dtype=float)[self.lind]
        self._update_lamtut()
        LU = csc_array((self.lu_x, self.lu_i, self.lu_p), shape=(q, n))
        self.F.factorize(LU, 1.0, sym_kind="row")
        self._ldl2 = _ldet_a(self.F)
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
            down = self._vtv.copy()
            _rank_update_upper(down, rzx, -1.0)
            m = np.triu(down) + np.triu(down, 1).T
            if _llt_blocked(m) >= 0:
                raise ValueError("Downdated VtV is not positive definite")
            self._rx = m
            logs = np.array([c_log(abs(v)) for v in np.diag(m).tolist()])
            self._ldrx2 = 2.0 * _seq_sum(logs[0], logs[1:])
        self._rzx = rzx
        if np.all(np.isfinite(self._delb)) and np.all(np.isfinite(self._delu)):
            wtres0, vtr = self._wtres0, self._vtr0
        else:
            wtres0 = self._lin_pred_mu(0.0)[1]
            vtr = np.zeros(p)
            _gemv_row_t(self.V, wtres0, vtr, 1.0)
        utr = np.zeros(q)
        for j in range(n):
            rhs_j = 1.0 * wtres0[j]
            for k in range(self.lu_p[j], self.lu_p[j + 1]):
                i = self.lu_i[k]
                utr[i] = _rfma(self.lu_x[k], rhs_j, utr[i])
        delu = self.F.solve(self.F.solve(utr - 0.0, system="P"), system="L")
        delb = np.zeros(p)
        if p > 0:
            tmp = np.zeros(p)
            _gemv_row_t(rzx, delu, tmp, 1.0)
            delb = vtr - tmp
            L = np.tril(self._rx)
            _trsv_lower(L, delb)
            _trsv_upper_of_lower(L, delb)
            tmp2 = np.zeros(q)
            _gemv_col(rzx, delb, tmp2, 1.0, q)
            delu = delu - tmp2
        delu = self.F.solve(self.F.solve(delu, system="Lt"), system="Pt")
        self._utr, self._delu, self._delb = utr, delu, delb
        self._mu, self._wtres, self._wrss = self._lin_pred_mu(1.0)
        self._sqrl = _sum_sq(0.0 + 1.0 * self._delu)

    def _laplace(self):
        n = float(self.n)
        lnum = c_log(2.0 * math.pi * (self._wrss + self._sqrl))
        if self._reml == 0:
            return _rfma(n, 1.0 + lnum - c_log(n), self._ldl2 - self._ldw)
        nmp = n - self._reml
        return _rfma(nmp, 1.0 + lnum - c_log(nmp), self._ldl2 - self._ldw + self._ldrx2)

    def dev(self, theta):
        """``lmer_dev(theta)``."""
        self._evaluate(theta)
        return self._laplace()

    @property
    def reml(self):
        """``p`` for the REML criterion, 0 for the deviance."""
        return self._reml

    @reml.setter
    def reml(self, value):
        """``lmerResp::setReml``."""
        self._reml = int(value)

    @property
    def offset(self):
        """The offset the linear predictor adds, ``lmResp::offset``."""
        return self._offset.copy()

    @offset.setter
    def offset(self, value):
        """``lmResp::setOffset``: replaces the offset, and with it the
        residual at ``linPred(0)`` (the offset alone) that ``dev`` starts
        each solve from."""
        o = np.asarray(value, dtype=float).ravel()
        if o.shape != self._offset.shape:
            raise ValueError("setOffset: Size mismatch")
        self._offset = o.copy()
        self._wtres0 = self._lin_pred_mu(0.0)[1]
        self._vtr0 = np.zeros(self.p)
        _gemv_row_t(self.V, self._wtres0, self._vtr0, 1.0)

    ldl2 = property(lambda self: self._ldl2)
    ldrx2 = property(lambda self: self._ldrx2)
    ldw = property(lambda self: self._ldw)
    wrss = property(lambda self: self._wrss)
    sqrl = property(lambda self: self._sqrl)
    delu = property(lambda self: self._delu.copy())
    delb = property(lambda self: self._delb.copy())
    mu = property(lambda self: self._mu.copy())
    wtres = property(lambda self: self._wtres.copy())
    utr = property(lambda self: self._utr.copy())
    vtr = property(lambda self: self._vtr0.copy())
    vtv = property(lambda self: self._vtv.ravel(order="F").copy())
    rzx = property(lambda self: self._rzx.ravel(order="F").copy())
    rx = property(lambda self: self._rx.ravel(order="F").copy())

    def unsc(self):
        """``merPredD::unsc()`` (:func:`_unsc`), column-major."""
        return _unsc(self._rx).ravel(order="F")

    lamtut = property(lambda self: self.lu_x.copy())
    lambdat = property(lambda self: self.lt_x.copy())


def make_lmer_dev(X, y, offset, weights, Zt, lt_p, lt_i, lind, reml, *, backend=None):
    """The ``lmer_dev`` kernel for one LMM and its CHOLMOD factor.

    ``X`` is the ``n``-by-``p`` model matrix, ``Zt`` the ``q``-by-``n``
    random-effects matrix (sparse), ``lt_p``/``lt_i`` ``Lambdat``'s CSC
    pattern and ``lind`` the 0-based ``theta`` index of each of its entries;
    ``offset`` and ``weights`` may be ``None``. ``reml`` is ``p`` for REML and
    0 for ML. ``backend`` pins ``"rs"`` or ``"py"``; by default the extension
    runs when it is there. Returns ``(kernel, factor)``.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    y = np.asarray(y, dtype=float)
    offset = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    Zt = csc_array(Zt)
    Zt.sort_indices()
    q = Zt.shape[0]
    zt_p = np.ascontiguousarray(Zt.indptr, dtype=np.int64)
    zt_i = np.ascontiguousarray(Zt.indices, dtype=np.int64)
    zt_x = np.ascontiguousarray(Zt.data, dtype=float)
    lt_p = np.ascontiguousarray(lt_p, dtype=np.int64)
    lt_i = np.ascontiguousarray(lt_i, dtype=np.int64)
    lind = np.ascontiguousarray(lind, dtype=np.int64)
    lu_p, lu_i = lamtut_pattern(lt_p, lt_i, zt_p, zt_i, q)
    F = lmer_factor(lu_p, lu_i, q, n)
    args = (
        np.ascontiguousarray(X.ravel(order="F")),
        n,
        p,
        np.ascontiguousarray(y),
        np.ascontiguousarray(offset),
        np.ascontiguousarray(weights),
        zt_p,
        zt_i,
        zt_x,
        lt_p,
        lt_i,
        lind,
        lu_p,
        lu_i,
        int(reml),
    )
    use_rs = _LmerDevRs is not None if backend is None else backend == "rs"
    if use_rs:
        if _LmerDevRs is None:
            raise RuntimeError("the compiled extension is not available")
        return _LmerDevRs(*args, F._F), F
    return LmerDevPy(*args, F), F

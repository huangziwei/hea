"""R's loess kernel: the dloess Fortran of stats (loessf.f), the LINPACK
``dqrdc``, ``dqrsl`` and ``dsvdc`` it calls, and the C driver around it
(loessc.c), as R 4.6.0 builds them.

The Fortran routines work on R's workspace: ``iv`` is one-based (``iv[k]``
is the Fortran ``iv(k)``) and ``v`` the zero-based block
``loess_workspace`` allocates, 512-byte aligned as macOS's allocator
aligns a block that size. Arrays the Fortran passes as ``wv(iv(11))`` or
``iv(iv(7))`` are numpy views starting there. The BLAS is the one R links,
reached through :func:`hea._rblas.blas_fn` with each operand at the address
R's has modulo 16, because Accelerate's ``drot`` and ``ddot`` round by it:
the stack arrays ``ehg139`` and ``ehg136`` hand to ``ehg127`` (:class:`_Frame`)
sit at the offsets R's build gives them.

gfortran contracts these products into fused multiply-adds (``_rfma``):
``ehg127``'s squared distances and column norms and its ``1 - w**3``, the
box expansion of ``ehg126``, ``ehg124``'s cell diameter, every Hermite
combination in ``ehg128`` (``1 + 2h``, ``3 - 2h`` and ``phi0*a + phi1*b``
with ``phi1*b`` rounded), the ``lf`` update of ``ehg139``, ``ehg136``'s
``dgamma`` and ``o`` updates, ``ehg192``'s ``vval`` update, ``n -
trl*exp(...)`` and the ``d > 4`` coefficients of ``ehg141``, the
interpolations of ``lowesa`` and ``ehg196``, ``ehg197``'s ``g1``,
``lowesw``'s ``1 - t**2``, ``lowesp``'s pseudovalues, and in ``dsvdc``'s QR
sweep the shift's ``b`` and ``sqrt(b**2 + c)``, ``f``, and each rotation's
``cs*`` product with the ``sn*`` product rounded.

The public drivers (``loess_raw``, ``loess_dfit``, ``loess_dfitse``,
``loess_ifit``, ``loess_ise``, ``lowesw``, ``lowesp``) call the compiled
twin of this module in ``hea._rs`` when the extension carries it (built
with the BLAS R links), and these routines otherwise. The warnings the
kernel raises come back in order and are issued here.
"""

from __future__ import annotations

import ctypes
import math
import sys
import warnings

import numpy as np

from .._dispatch import rs_fn
from .._rblas import blas_fn
from .._rfma import _rfma, _rfma_dot, _rfma_vec

_P = ctypes.c_void_p
_D = ctypes.c_double
_ddot_ = blas_fn("ddot", _D, _P, _P, _P, _P, _P)
_dnrm2_ = blas_fn("dnrm2", _D, _P, _P, _P)
_dscal_ = blas_fn("dscal", None, _P, _P, _P, _P)
_daxpy_ = blas_fn("daxpy", None, _P, _P, _P, _P, _P, _P)
_dswap_ = blas_fn("dswap", None, _P, _P, _P, _P, _P)
_drot_ = blas_fn("drot", None, _P, _P, _P, _P, _P, _P, _P)
_drotg_ = blas_fn("drotg", None, _P, _P, _P, _P)
_idamax_ = blas_fn("idamax", ctypes.c_int, _P, _P, _P)


def _addr(a: np.ndarray, off: int) -> int:
    return int(a.ctypes.data) + 8 * int(off)


def ddot(n, x, ox, incx, y, oy, incy) -> float:
    nn, ix, iy = ctypes.c_int(n), ctypes.c_int(incx), ctypes.c_int(incy)
    return float(
        _ddot_(
            ctypes.byref(nn),
            _addr(x, ox),
            ctypes.byref(ix),
            _addr(y, oy),
            ctypes.byref(iy),
        )
    )


def dnrm2(n, x, ox, incx) -> float:
    nn, ix = ctypes.c_int(n), ctypes.c_int(incx)
    return float(_dnrm2_(ctypes.byref(nn), _addr(x, ox), ctypes.byref(ix)))


def dscal(n, a, x, ox, incx) -> None:
    nn, aa, ix = ctypes.c_int(n), ctypes.c_double(a), ctypes.c_int(incx)
    _dscal_(ctypes.byref(nn), ctypes.byref(aa), _addr(x, ox), ctypes.byref(ix))


def daxpy(n, a, x, ox, incx, y, oy, incy) -> None:
    nn, aa = ctypes.c_int(n), ctypes.c_double(a)
    ix, iy = ctypes.c_int(incx), ctypes.c_int(incy)
    _daxpy_(
        ctypes.byref(nn),
        ctypes.byref(aa),
        _addr(x, ox),
        ctypes.byref(ix),
        _addr(y, oy),
        ctypes.byref(iy),
    )


def dswap(n, x, ox, incx, y, oy, incy) -> None:
    nn, ix, iy = ctypes.c_int(n), ctypes.c_int(incx), ctypes.c_int(incy)
    _dswap_(
        ctypes.byref(nn), _addr(x, ox), ctypes.byref(ix), _addr(y, oy), ctypes.byref(iy)
    )


def drot(n, x, ox, incx, y, oy, incy, c, s) -> None:
    nn, ix, iy = ctypes.c_int(n), ctypes.c_int(incx), ctypes.c_int(incy)
    cc, ss = ctypes.c_double(c), ctypes.c_double(s)
    _drot_(
        ctypes.byref(nn),
        _addr(x, ox),
        ctypes.byref(ix),
        _addr(y, oy),
        ctypes.byref(iy),
        ctypes.byref(cc),
        ctypes.byref(ss),
    )


def drotg(a, b):
    """``drotg(a, b, c, s)``: returns the overwritten ``a`` (r) and ``b``
    (z) with ``c`` and ``s``."""
    aa, bb, cc, ss = (
        ctypes.c_double(a),
        ctypes.c_double(b),
        ctypes.c_double(),
        ctypes.c_double(),
    )
    _drotg_(ctypes.byref(aa), ctypes.byref(bb), ctypes.byref(cc), ctypes.byref(ss))
    return aa.value, bb.value, cc.value, ss.value


def idamax(n, x, ox, incx) -> int:
    nn, ix = ctypes.c_int(n), ctypes.c_int(incx)
    return int(_idamax_(ctypes.byref(nn), _addr(x, ox), ctypes.byref(ix)))


def _dsign(a, b):
    return math.copysign(abs(a), b)


def dqrdc0(x, ox, ldx, n, p, qraux, oq):
    """LINPACK ``dqrdc(x, ldx, n, p, qraux, jpvt, work, 0)``: Householder QR
    without pivoting of the ``n`` by ``p`` matrix at ``x[ox:]``."""
    lup = min(n, p)
    for l in range(1, lup + 1):
        qraux[oq + l - 1] = 0.0
        if l == n:
            continue
        xll = ox + (l - 1) + (l - 1) * ldx
        nrmxl = dnrm2(n - l + 1, x, xll, 1)
        if nrmxl == 0.0:
            continue
        if x[xll] != 0.0:
            nrmxl = _dsign(nrmxl, x[xll])
        dscal(n - l + 1, 1.0 / nrmxl, x, xll, 1)
        x[xll] = 1.0 + x[xll]
        for j in range(l + 1, p + 1):
            xlj = ox + (l - 1) + (j - 1) * ldx
            t = -(ddot(n - l + 1, x, xll, 1, x, xlj, 1) / x[xll])
            daxpy(n - l + 1, t, x, xll, 1, x, xlj, 1)
        qraux[oq + l - 1] = x[xll]
        x[xll] = -nrmxl


def dqrsl_qty(x, ox, ldx, n, k, qraux, oq, qty, oy):
    """LINPACK ``dqrsl`` with ``job = 1000`` and ``qty`` the ``y`` passed:
    ``qty`` overwritten by ``Q'y``."""
    ju = min(k, n - 1)
    if ju == 0:
        return
    for j in range(1, ju + 1):
        if qraux[oq + j - 1] == 0.0:
            continue
        xjj = ox + (j - 1) + (j - 1) * ldx
        temp = x[xjj]
        x[xjj] = qraux[oq + j - 1]
        t = -(ddot(n - j + 1, x, xjj, 1, qty, oy + j - 1, 1) / x[xjj])
        daxpy(n - j + 1, t, x, xjj, 1, qty, oy + j - 1, 1)
        x[xjj] = temp


def dqrsl_qy(x, ox, ldx, n, k, qraux, oq, qy, oy):
    """LINPACK ``dqrsl`` with ``job = 10000`` and ``qy`` the ``y`` passed:
    ``qy`` overwritten by ``Qy``."""
    ju = min(k, n - 1)
    if ju == 0:
        return
    for jj in range(1, ju + 1):
        j = ju - jj + 1
        if qraux[oq + j - 1] == 0.0:
            continue
        xjj = ox + (j - 1) + (j - 1) * ldx
        temp = x[xjj]
        x[xjj] = qraux[oq + j - 1]
        t = -(ddot(n - j + 1, x, xjj, 1, qy, oy + j - 1, 1) / x[xjj])
        daxpy(n - j + 1, t, x, xjj, 1, qy, oy + j - 1, 1)
        x[xjj] = temp


def dsvdc21(x, ox, ldx, n, p, s, os_, e, oe, u, ou, ldu, v, ov, ldv, work, ow):
    """LINPACK ``dsvdc`` with ``job = 21``: the first ``min(n, p)`` left
    singular vectors in ``u`` and the right ones in ``v``. Returns ``info``.
    Arrays are flat with offsets; ``x`` and ``u`` may be the same array."""

    def X(i, j):
        return ox + (i - 1) + (j - 1) * ldx

    def U(i, j):
        return ou + (i - 1) + (j - 1) * ldu

    def V(i, j):
        return ov + (i - 1) + (j - 1) * ldv

    def S(i):
        return os_ + i - 1

    def E(i):
        return oe + i - 1

    def W(i):
        return ow + i - 1

    maxit = 30
    ncu = min(n, p)  # jobu = 2
    wantu = True
    wantv = True
    info = 0
    nct = min(n - 1, p)
    nrt = max(0, min(p - 2, n))
    lu = max(nct, nrt)
    if lu >= 1:
        for l in range(1, lu + 1):
            lp1 = l + 1
            if l <= nct:
                s[S(l)] = dnrm2(n - l + 1, x, X(l, l), 1)
                if s[S(l)] != 0.0:
                    if x[X(l, l)] != 0.0:
                        s[S(l)] = _dsign(s[S(l)], x[X(l, l)])
                    dscal(n - l + 1, 1.0 / s[S(l)], x, X(l, l), 1)
                    x[X(l, l)] = 1.0 + x[X(l, l)]
                s[S(l)] = -s[S(l)]
            if p >= lp1:
                for j in range(lp1, p + 1):
                    if l <= nct and s[S(l)] != 0.0:
                        t = -(
                            ddot(n - l + 1, x, X(l, l), 1, x, X(l, j), 1) / x[X(l, l)]
                        )
                        daxpy(n - l + 1, t, x, X(l, l), 1, x, X(l, j), 1)
                    e[E(j)] = x[X(l, j)]
            if wantu and l <= nct:
                for i in range(l, n + 1):
                    u[U(i, l)] = x[X(i, l)]
            if l <= nrt:
                e[E(l)] = dnrm2(p - l, e, E(lp1), 1)
                if e[E(l)] != 0.0:
                    if e[E(lp1)] != 0.0:
                        e[E(l)] = _dsign(e[E(l)], e[E(lp1)])
                    dscal(p - l, 1.0 / e[E(l)], e, E(lp1), 1)
                    e[E(lp1)] = 1.0 + e[E(lp1)]
                e[E(l)] = -e[E(l)]
                if not (lp1 > n or e[E(l)] == 0.0):
                    for i in range(lp1, n + 1):
                        work[W(i)] = 0.0
                    for j in range(lp1, p + 1):
                        daxpy(n - l, e[E(j)], x, X(lp1, j), 1, work, W(lp1), 1)
                    for j in range(lp1, p + 1):
                        daxpy(
                            n - l,
                            -e[E(j)] / e[E(lp1)],
                            work,
                            W(lp1),
                            1,
                            x,
                            X(lp1, j),
                            1,
                        )
                if wantv:
                    for i in range(lp1, p + 1):
                        v[V(i, l)] = e[E(i)]
    m = min(p, n + 1)
    nctp1 = nct + 1
    nrtp1 = nrt + 1
    if nct < p:
        s[S(nctp1)] = x[X(nctp1, nctp1)]
    if n < m:
        s[S(m)] = 0.0
    if nrtp1 < m:
        e[E(nrtp1)] = x[X(nrtp1, m)]
    e[E(m)] = 0.0
    if wantu:
        if ncu >= nctp1:
            for j in range(nctp1, ncu + 1):
                for i in range(1, n + 1):
                    u[U(i, j)] = 0.0
                u[U(j, j)] = 1.0
        if nct >= 1:
            for ll in range(1, nct + 1):
                l = nct - ll + 1
                if s[S(l)] != 0.0:
                    lp1 = l + 1
                    if ncu >= lp1:
                        for j in range(lp1, ncu + 1):
                            t = -(
                                ddot(n - l + 1, u, U(l, l), 1, u, U(l, j), 1)
                                / u[U(l, l)]
                            )
                            daxpy(n - l + 1, t, u, U(l, l), 1, u, U(l, j), 1)
                    dscal(n - l + 1, -1.0, u, U(l, l), 1)
                    u[U(l, l)] = 1.0 + u[U(l, l)]
                    for i in range(1, l):
                        u[U(i, l)] = 0.0
                else:
                    for i in range(1, n + 1):
                        u[U(i, l)] = 0.0
                    u[U(l, l)] = 1.0
    if wantv:
        for ll in range(1, p + 1):
            l = p - ll + 1
            lp1 = l + 1
            if l <= nrt and e[E(l)] != 0.0:
                for j in range(lp1, p + 1):
                    t = -(ddot(p - l, v, V(lp1, l), 1, v, V(lp1, j), 1) / v[V(lp1, l)])
                    daxpy(p - l, t, v, V(lp1, l), 1, v, V(lp1, j), 1)
            for i in range(1, p + 1):
                v[V(i, l)] = 0.0
            v[V(l, l)] = 1.0
    mm = m
    it = 0
    while True:
        if m == 0:
            break
        if it >= maxit:
            info = m
            break
        l = 0
        for ll in range(1, m + 1):
            l = m - ll
            if l == 0:
                break
            test = abs(s[S(l)]) + abs(s[S(l + 1)])
            ztest = test + abs(e[E(l)])
            acc = abs(test - ztest) / (1.0e-100 + test)
            if not acc > 1.0e-15:
                e[E(l)] = 0.0
                break
        if l == m - 1:
            kase = 4
        else:
            lp1 = l + 1
            mp1 = m + 1
            ls = l
            for lls in range(lp1, mp1 + 1):
                ls = m - lls + lp1
                if ls == l:
                    break
                test = 0.0
                if ls != m:
                    test = test + abs(e[E(ls)])
                if ls != l + 1:
                    test = test + abs(e[E(ls - 1)])
                ztest = test + abs(s[S(ls)])
                acc = abs(test - ztest) / (1.0e-100 + test)
                if not acc > 1.0e-15:
                    s[S(ls)] = 0.0
                    break
            if ls == l:
                kase = 3
            elif ls == m:
                kase = 1
            else:
                kase = 2
                l = ls
        l = l + 1
        if kase == 1:
            mm1 = m - 1
            f = e[E(m - 1)]
            e[E(m - 1)] = 0.0
            for kk in range(l, mm1 + 1):
                k = mm1 - kk + l
                t1, f, cs, sn = drotg(s[S(k)], f)
                s[S(k)] = t1
                if k != l:
                    f = -sn * e[E(k - 1)]
                    e[E(k - 1)] = cs * e[E(k - 1)]
                if wantv:
                    drot(p, v, V(1, k), 1, v, V(1, m), 1, cs, sn)
        elif kase == 2:
            f = e[E(l - 1)]
            e[E(l - 1)] = 0.0
            for k in range(l, m + 1):
                t1, f, cs, sn = drotg(s[S(k)], f)
                s[S(k)] = t1
                f = -sn * e[E(k)]
                e[E(k)] = cs * e[E(k)]
                if wantu:
                    drot(n, u, U(1, k), 1, u, U(1, l - 1), 1, cs, sn)
        elif kase == 3:
            scale = max(
                abs(s[S(m)]),
                abs(s[S(m - 1)]),
                abs(e[E(m - 1)]),
                abs(s[S(l)]),
                abs(e[E(l)]),
            )
            sm = s[S(m)] / scale
            smm1 = s[S(m - 1)] / scale
            emm1 = e[E(m - 1)] / scale
            sl = s[S(l)] / scale
            el = e[E(l)] / scale
            b = _rfma(emm1, emm1, (smm1 + sm) * (smm1 - sm)) / 2.0
            c = (sm * emm1) * (sm * emm1)
            shift = 0.0
            if not (b == 0.0 and c == 0.0):
                shift = math.sqrt(_rfma(b, b, c))
                if b < 0.0:
                    shift = -shift
                shift = c / (b + shift)
            f = _rfma(sl + sm, sl - sm, shift)
            g = sl * el
            mm1 = m - 1
            for k in range(l, mm1 + 1):
                f, g, cs, sn = drotg(f, g)
                if k != l:
                    e[E(k - 1)] = f
                f = _rfma(cs, s[S(k)], sn * e[E(k)])
                e[E(k)] = _rfma(cs, e[E(k)], -(sn * s[S(k)]))
                g = sn * s[S(k + 1)]
                s[S(k + 1)] = cs * s[S(k + 1)]
                if wantv:
                    drot(p, v, V(1, k), 1, v, V(1, k + 1), 1, cs, sn)
                f, g, cs, sn = drotg(f, g)
                s[S(k)] = f
                f = _rfma(cs, e[E(k)], sn * s[S(k + 1)])
                s[S(k + 1)] = _rfma(cs, s[S(k + 1)], -(sn * e[E(k)]))
                g = sn * e[E(k + 1)]
                e[E(k + 1)] = cs * e[E(k + 1)]
                if wantu and k < n:
                    drot(n, u, U(1, k), 1, u, U(1, k + 1), 1, cs, sn)
            e[E(m - 1)] = f
            it = it + 1
        else:
            if not s[S(l)] >= 0.0:
                s[S(l)] = -s[S(l)]
                if wantv:
                    dscal(p, -1.0, v, V(1, l), 1)
            while l != mm:
                if s[S(l)] >= s[S(l + 1)]:
                    break
                t = s[S(l)]
                s[S(l)] = s[S(l + 1)]
                s[S(l + 1)] = t
                if wantv and l < p:
                    dswap(p, v, V(1, l), 1, v, V(1, l + 1), 1)
                if wantu and l < n:
                    dswap(n, u, U(1, l), 1, u, U(1, l + 1), 1)
                l = l + 1
            it = 0
            m = m - 1
    return info


_DBL_MAX = sys.float_info.max
_DBL_MIN = sys.float_info.min
_DBL_EPS = sys.float_info.epsilon

_MSG = {
    100: "wrong version number in lowesd.   Probably typo in caller.",
    101: "d>dMAX in ehg131.  Need to recompile with increased dimensions.",
    102: "liv too small.    (Discovered by lowesd)",
    103: "lv too small.     (Discovered by lowesd)",
    104: "span too small.   fewer data values than degrees of freedom.",
    105: "k>d2MAX in ehg136.  Need to recompile with increased dimensions.",
    106: "lwork too small",
    107: "invalid value for kernel",
    108: "invalid value for ideg",
    109: "lowstt only applies when kernel=1.",
    110: "not enough extra workspace for robustness calculation",
    120: "zero-width neighborhood. make span bigger",
    121: "all data on boundary of neighborhood. make span bigger",
    122: "extrapolation not allowed with blending",
    123: "ihat=1 (diag L) in l2fit only makes sense if z=x (eval=data).",
    171: "lowesd must be called first.",
    172: "lowesf must not come between lowesb and lowese, lowesr, or lowesl.",
    173: "lowesb must come before lowese, lowesr, or lowesl.",
    174: "lowesb need not be called twice.",
    175: "need setLf=.true. for lowesl.",
    180: "nv>nvmax in cpvert.",
    181: "nt>20 in eval.",
    182: "svddc failed in l2fit.",
    183: "didn't find edge in vleaf.",
    184: "zero-width cell found in vleaf.",
    185: "trouble descending to leaf in vleaf.",
    186: "insufficient workspace for lowesf.",
    187: "insufficient stack space",
    188: "lv too small for computing explicit L",
    191: "computed trace L was negative; something is wrong!",
    192: "computed delta was negative; something is wrong!",
    193: "workspace in loread appears to be corrupted",
    194: "trouble in l2fit/l2tr",
    195: "only constant, linear, or quadratic local models allowed",
    196: "degree must be at least 1 for vertex influence matrix",
    999: "not yet implemented",
}


def _loesswarn(i: int) -> None:
    warnings.warn(_MSG.get(i, f"Assert failed; error code {i}\n"), stacklevel=3)


def _ehg184(s: str, x, ox: int, n: int, inc: int) -> None:
    """``ehg184a``: the text and each number as C's ``" %.5g"``."""
    mess = s + "".join(f" {float(x[ox + j * inc]):.5g}" for j in range(n)) + "\n"
    warnings.warn(mess, stacklevel=3)


def _ehg183(s: str, i, oi: int, n: int, inc: int) -> None:
    """``ehg183a``: the text and each integer as C's ``" %d"``."""
    mess = s + "".join(f" {int(i[oi + j * inc])}" for j in range(n)) + "\n"
    warnings.warn(mess, stacklevel=3)


def _ifloor(x: float) -> int:
    i = int(x)
    if i > x:
        i = i - 1
    return i


def _aligned(n: int, align: int = 512) -> np.ndarray:
    buf = np.zeros(n + align // 8, dtype=np.float64)
    off = (-buf.ctypes.data % align) // 8
    return buf[off : off + n]


def _ehg126(d, n, vc, x, v, nvmax):
    machin = _DBL_MAX
    for k in range(1, d + 1):
        alpha = machin
        beta = -machin
        for i in range(1, n + 1):
            t = x[(i - 1) + (k - 1) * n]
            alpha = min(alpha, t)
            beta = max(beta, t)
        mm = max(beta - alpha, _rfma(max(abs(alpha), abs(beta)), 1.0e-10, 1.0e-30))
        alpha = _rfma(-mm, 0.005, alpha)
        beta = _rfma(mm, 0.005, beta)
        v[(k - 1) * nvmax] = alpha
        v[(vc - 1) + (k - 1) * nvmax] = beta
    for i in range(2, vc):
        j = i - 1
        for k in range(1, d + 1):
            v[(i - 1) + (k - 1) * nvmax] = v[(j % 2) * (vc - 1) + (k - 1) * nvmax]
            j = int(float(j) / 2.0)


def _ehg125(p, nv, v, vhit, nvmax, d, k, t, r, s, f, l, u):
    h = nv
    for i in range(1, r + 1):
        for j in range(1, s + 1):
            h = h + 1
            f0 = f[(i - 1) + (j - 1) * 2 * r]
            for i3 in range(1, d + 1):
                v[(h - 1) + (i3 - 1) * nvmax] = v[(f0 - 1) + (i3 - 1) * nvmax]
            v[(h - 1) + (k - 1) * nvmax] = t
            match = False
            m = 1
            while (not match) and m <= nv:
                match = v[m - 1] == v[h - 1]
                mm = 2
                while match and mm <= d:
                    match = (
                        v[(m - 1) + (mm - 1) * nvmax] == v[(h - 1) + (mm - 1) * nvmax]
                    )
                    mm = mm + 1
                m = m + 1
            m = m - 1
            if match:
                h = h - 1
            else:
                m = h
                if vhit[0] >= 0:
                    vhit[m - 1] = p
            l[(i - 1) + (j - 1) * 2 * r] = f0
            l[(i - 1) + r + (j - 1) * 2 * r] = m
            u[(i - 1) + (j - 1) * 2 * r] = m
            u[(i - 1) + r + (j - 1) * 2 * r] = f[(i - 1) + r + (j - 1) * 2 * r]
    nv = h
    if not nv <= nvmax:
        _loesswarn(180)
    return nv


def _ehg106(il, ir, k, nk, p, pi, n):
    l = il
    r = ir
    while l < r:
        t = p[(pi[k - 1] - 1) * nk]
        i = l
        j = r
        ii = pi[l - 1]
        pi[l - 1] = pi[k - 1]
        pi[k - 1] = ii
        if t < p[(pi[r - 1] - 1) * nk]:
            ii = pi[l - 1]
            pi[l - 1] = pi[r - 1]
            pi[r - 1] = ii
        while i < j:
            ii = pi[i - 1]
            pi[i - 1] = pi[j - 1]
            pi[j - 1] = ii
            i = i + 1
            j = j - 1
            while p[(pi[i - 1] - 1) * nk] < t:
                i = i + 1
            while t < p[(pi[j - 1] - 1) * nk]:
                j = j - 1
        if p[(pi[l - 1] - 1) * nk] == t:
            ii = pi[l - 1]
            pi[l - 1] = pi[j - 1]
            pi[j - 1] = ii
        else:
            j = j + 1
            ii = pi[r - 1]
            pi[r - 1] = pi[j - 1]
            pi[j - 1] = ii
        if j <= k:
            l = j + 1
        if k <= j:
            r = j - 1


# Where R's arm64 build of stats.so keeps the arrays ehg139 and ehg136 hand
# to ehg127 (and ehg127's own g and colnor), in bytes below the caller's
# stack pointer on entry. ``u`` and ``e`` are ehg127's names: ehg136 passes
# its e as u and its g as e.
_EHG139_FRAME = {
    "dgamma": 0x13F0,
    "qraux": 0x1378,
    "sigma": 0x1300,
    "work": 0x1288,
    "e": 0xE10,
    "u": 0x708,
    "g": 0x1728,
    "colnor": 0x17A0,
}
_EHG136_FRAME = {
    "dgamma": 0xFF0,
    "qraux": 0xF78,
    "sigma": 0xF00,
    "work": 0xE88,
    "u": 0xE10,
    "e": 0x708,
    "g": 0x12A8,
    "colnor": 0x1320,
}


class _Frame:
    """The stack arrays ``ehg127`` fills: ``sigma``, ``u`` and ``e`` (15 by
    15), ``dgamma``, ``qraux``, ``work``, ``g`` and ``colnor``. Accelerate's
    ``drot`` and ``ddot`` round by an operand's address modulo 16, so each
    array sits at the offset R's build gives it from a 16-byte aligned stack
    pointer."""

    def __init__(self, layout):
        top = 0x1800 // 8
        stack = _aligned(top, 64)
        for name, off in layout.items():
            i = top - off // 8
            size = 225 if name in ("u", "e") else 15
            setattr(self, name, stack[i : i + size])


def _ehg127(
    q,
    n,
    d,
    nf,
    f,
    x,
    psi,
    y,
    rw,
    kernel,
    k,
    dist,
    eta,
    b,
    od,
    w,
    rcond,
    sing,
    fr,
    dd,
    tdeg,
    cdeg,
    s,
    os_,
):
    """``ehg127``, the local fit at ``q``: the ``nf`` nearest points by
    ``ehg106``, their tricube (or, for ``kernel = 2``, uniform) weights, the
    weighted design of degree ``tdeg`` (columns per ``cdeg``) with its
    columns equilibrated, ``dqrdc`` and then ``dsvdc`` of the triangle, and
    the coefficients into ``s[os_ : os_ + od + 1]``. The elementwise loops
    run as numpy expressions with the same operations in the same order.
    Returns ``(k, rcond, sing, tol)``."""
    machep = _DBL_EPS
    sigma, u, e, dgamma = fr.sigma, fr.u, fr.e, fr.dgamma
    dist[:n] = 0.0
    for j in range(dd):
        t = x[j * n : (j + 1) * n] - q[j]
        dist[:n] = _rfma_vec(t, t, dist[:n])
    _ehg106(1, n, nf, 1, dist, psi, n)
    rho = dist[psi[nf - 1] - 1] * max(1.0, f)
    if rho <= 0:
        _loesswarn(120)
    pidx = np.asarray(psi[:nf], dtype=np.intp) - 1
    dsel = dist[pidx]
    with np.errstate(divide="ignore", invalid="ignore"):
        if kernel == 2:
            w[:nf] = np.where(dsel < rho, np.sqrt(rw[pidx]), 0.0)
        else:
            wv = np.sqrt(dsel / rho)
            t = _rfma_vec(-wv, wv * wv, 1.0)
            w[:nf] = np.sqrt(rw[pidx] * ((t * t) * t))
    if abs(w[idamax(nf, w, 0, 1) - 1]) == 0:
        _ehg184("at ", q, 0, dd, 1)
        _ehg184("radius ", [rho], 0, 1, 1)
        _loesswarn(121)
    wn = w[:nf]
    column = 1
    b[:nf] = wn
    if tdeg >= 1:
        for j in range(d):
            if cdeg[j] >= 1:
                column = column + 1
                xj = x[j * n : (j + 1) * n][pidx]
                b[(column - 1) * nf : column * nf] = wn * (xj - q[j])
    if tdeg >= 2:
        for j in range(d):
            if cdeg[j] >= 1:
                xj = x[j * n : (j + 1) * n][pidx]
                if cdeg[j] >= 2:
                    column = column + 1
                    t = xj - q[j]
                    b[(column - 1) * nf : column * nf] = wn * (t * t)
                for jj in range(j + 1, d):
                    if cdeg[jj] >= 1:
                        column = column + 1
                        xjj = x[jj * n : (jj + 1) * n][pidx]
                        b[(column - 1) * nf : column * nf] = (wn * (xj - q[j])) * (
                            xjj - q[jj]
                        )
        k = column
    eta[:nf] = wn * y[pidx]
    colnor = fr.colnor
    for j in range(k):
        col = b[j * nf : (j + 1) * nf]
        scal = math.sqrt(_rfma_dot(col, col))
        if 0 < scal:
            col /= scal
            colnor[j] = scal
        else:
            colnor[j] = 1.0
    dqrdc0(b, 0, nf, nf, k, fr.qraux, 0)
    dqrsl_qty(b, 0, nf, nf, k, fr.qraux, 0, eta, 0)
    for i9 in range(1, k + 1):
        for i3 in range(1, k + 1):
            u[(i3 - 1) + (i9 - 1) * 15] = 0.0
    for i in range(1, k + 1):
        for j in range(i, k + 1):
            u[(i - 1) + (j - 1) * 15] = b[(i - 1) + (j - 1) * nf]
    info = dsvdc21(u, 0, 15, k, k, sigma, 0, fr.g, 0, u, 0, 15, e, 0, 15, fr.work, 0)
    if info != 0:
        _loesswarn(182)
    tol = sigma[0] * (100 * machep)
    rcond = min(rcond, sigma[k - 1] / sigma[0])
    if sigma[k - 1] <= tol:
        sing = sing + 1
        if sing == 1:
            _ehg184("pseudoinverse used at", q, 0, d, 1)
            _ehg184("neighborhood radius", [math.sqrt(rho)], 0, 1, 1)
            _ehg184("reciprocal condition number ", [rcond], 0, 1, 1)
        elif sing == 2:
            _ehg184("There are other near singularities as well.", [rho], 0, 1, 1)
    for j in range(1, k + 1):
        i10 = colnor[j - 1]
        for i3 in range(1, k + 1):
            e[(j - 1) + (i3 - 1) * 15] = e[(j - 1) + (i3 - 1) * 15] / i10
    for j in range(1, k + 1):
        if tol < sigma[j - 1]:
            i2 = ddot(k, u, (j - 1) * 15, 1, eta, 0, 1) / sigma[j - 1]
        else:
            i2 = 0.0
        dgamma[j - 1] = i2
    for j in range(od + 1):
        if j < k:
            s[os_ + j] = ddot(k, e, j, 15, dgamma, 0, 1)
        else:
            s[os_ + j] = 0.0
    return k, rcond, sing, tol


def _ehg129(l, u, d, x, pi, n, sigma):
    machin = _DBL_MAX
    for k in range(1, d + 1):
        alpha = machin
        beta = -machin
        for i in range(l, u + 1):
            t = x[(pi[i - 1] - 1) + (k - 1) * n]
            alpha = min(alpha, x[(pi[i - 1] - 1) + (k - 1) * n])
            beta = max(beta, t)
        sigma[k - 1] = beta - alpha


def _ehg124(
    ll, uu, d, n, nv, nc, ncmax, vc, x, pi, a, xi, lo, hi, c, v, vhit, nvmax, fc, fd, dd
):
    """Returns ``(nv, nc)``."""
    sigma = _aligned(8, 64)
    diag = [0.0] * 8
    p = 1
    l = ll
    u = uu
    lo[p - 1] = l
    hi[p - 1] = u
    while p <= nc:
        c1 = c[(p - 1) * vc] - 1
        cv = c[(vc - 1) + (p - 1) * vc] - 1
        for i4 in range(1, dd + 1):
            diag[i4 - 1] = v[cv + (i4 - 1) * nvmax] - v[c1 + (i4 - 1) * nvmax]
        diam = 0.0
        for inorm2 in range(1, dd + 1):
            diam = _rfma(diag[inorm2 - 1], diag[inorm2 - 1], diam)
        diam = math.sqrt(diam)
        if (u - l) + 1 <= fc:
            i1 = True
        else:
            i1 = diam <= fd
        if i1 or ncmax < nc + 2:
            leaf = True
        else:
            leaf = nvmax < nv + float(vc) / 2.0
        if not leaf:
            _ehg129(l, u, dd, x, pi, n, sigma)
            k = idamax(dd, sigma, 0, 1)
            m = int(float(l + u) / 2.0)
            xk = x[(k - 1) * n :]
            _ehg106(l, u, m, 1, xk, pi, n)
            offset = 0
            while not (((m + offset) >= u) or ((m + offset) < l)):
                if offset < 0:
                    lower = l
                    check = m + offset
                    upper = check
                else:
                    lower = m + offset + 1
                    check = lower
                    upper = u
                _ehg106(lower, upper, check, 1, xk, pi, n)
                if xk[pi[m + offset - 1] - 1] == xk[pi[m + offset] - 1]:
                    offset = -offset
                    if offset >= 0:
                        offset = offset + 1
                else:
                    m = m + offset
                    break
            if v[c1 + (k - 1) * nvmax] == xk[pi[m - 1] - 1]:
                leaf = True
            else:
                leaf = v[cv + (k - 1) * nvmax] == xk[pi[m - 1] - 1]
        if leaf:
            a[p - 1] = 0
        else:
            a[p - 1] = k
            xi[p - 1] = xk[pi[m - 1] - 1]
            nc = nc + 1
            lo[p - 1] = nc
            lo[nc - 1] = l
            hi[nc - 1] = m
            nc = nc + 1
            hi[p - 1] = nc
            lo[nc - 1] = m + 1
            hi[nc - 1] = u
            nv = _ehg125(
                p,
                nv,
                v,
                vhit,
                nvmax,
                d,
                k,
                xi[p - 1],
                2 ** (k - 1),
                2 ** (d - k),
                c[(p - 1) * vc :],
                c[(lo[p - 1] - 1) * vc :],
                c[(hi[p - 1] - 1) * vc :],
            )
        p = p + 1
        if p <= len(lo):
            l = lo[p - 1]
            u = hi[p - 1]
    return nv, nc


def _ehg137(z, d, ncmax, a, xi, lo, hi):
    """The leaf cells ``z`` touches."""
    pstack = [0] * 20
    leaf = []
    stackt = 0
    p = 1
    while 0 < p:
        if a[p - 1] == 0:
            leaf.append(p)
            if stackt >= 1:
                p = pstack[stackt - 1]
            else:
                p = 0
            stackt = max(0, stackt - 1)
        elif z[a[p - 1] - 1] == xi[p - 1]:
            stackt = stackt + 1
            if not stackt <= 20:
                _loesswarn(187)
            pstack[stackt - 1] = hi[p - 1]
            p = lo[p - 1]
        elif z[a[p - 1] - 1] <= xi[p - 1]:
            p = lo[p - 1]
        else:
            p = hi[p - 1]
    if not len(leaf) <= 256:
        _loesswarn(185)
    return leaf


def _hermite(h):
    t = 1.0 - h
    t2 = t * t
    h2 = h * h
    phi0 = _rfma(h, 2.0, 1.0) * t2
    phi1 = _rfma(-h, 2.0, 3.0) * h2
    psi0 = h * t2
    psi1 = (h - 1.0) * h2
    return phi0, phi1, psi0, psi1


def _ehg128(z, d, ncmax, vc, a, xi, lo, hi, c, v, nvmax, vval):
    t = [0] * 20
    nt = 1
    t[0] = 1
    j = 1
    while a[j - 1] != 0:
        nt = nt + 1
        if z[a[j - 1] - 1] <= xi[j - 1]:
            i1 = lo[j - 1]
        else:
            i1 = hi[j - 1]
        t[nt - 1] = i1
        if not nt < 20:
            _loesswarn(181)
        j = t[nt - 1]
    d1 = d + 1
    g = [[0.0] * (d1) for _ in range(vc)]
    for i12 in range(1, vc + 1):
        cc = c[(i12 - 1) + (j - 1) * vc] - 1
        for i11 in range(d + 1):
            g[i12 - 1][i11] = vval[i11 + cc * d1]
    lg = vc
    ll = c[(j - 1) * vc] - 1
    ur = c[(vc - 1) + (j - 1) * vc] - 1
    for i in range(d, 0, -1):
        vll = v[ll + (i - 1) * nvmax]
        vur = v[ur + (i - 1) * nvmax]
        h = (z[i - 1] - vll) / (vur - vll)
        if h < -0.001:
            _ehg184("eval ", z, 0, d, 1)
            _ehg184("lowerlimit ", v, ll, d, nvmax)
        elif 1.001 < h:
            _ehg184("eval ", z, 0, d, 1)
            _ehg184("upperlimit ", v, ur, d, nvmax)
        if -0.001 <= h:
            i2 = h <= 1.001
        else:
            i2 = False
        if not i2:
            _loesswarn(122)
        lg = int(float(lg) / 2.0)
        phi0, phi1, psi0, psi1 = _hermite(h)
        dv = vur - vll
        for ig in range(1, lg + 1):
            ga = g[ig - 1]
            gb = g[ig + lg - 1]
            g0 = _rfma(phi0, ga[0], phi1 * gb[0])
            gi = _rfma(psi0, ga[i], psi1 * gb[i])
            ga[0] = _rfma(gi, dv, g0)
            for ii in range(1, i):
                ga[ii] = _rfma(phi0, ga[ii], phi1 * gb[ii])
    s = g[0][0]
    if d == 2:

        def col(m):
            return [vval[i11 + (m - 1) * d1] for i11 in range(d + 1)]

        def V(m, kk):
            return v[(m - 1) + (kk - 1) * nvmax]

        def C(jj, p):
            return c[(jj - 1) + (p - 1) * vc]

        def descend(m):
            while a[m - 1] != 0:
                if z[a[m - 1] - 1] <= xi[m - 1]:
                    m = lo[m - 1]
                else:
                    m = hi[m - 1]
            return m

        def up(axis, xibar):
            m = nt - 1
            while not (
                m == 0 or (a[t[m - 1] - 1] == axis and xi[t[m - 1] - 1] == xibar)
            ):
                m = m - 1
            return m

        def edge(h, g0, g1, dv, kd, kp):
            phi0, phi1, psi0, psi1 = _hermite(h)
            gx = _rfma(
                _rfma(psi0, g0[kd], psi1 * g1[kd]), dv, _rfma(phi0, g0[0], phi1 * g1[0])
            )
            gpx = _rfma(phi0, g0[kp], phi1 * g1[kp])
            return gx, gpx

        llp, urp = ll + 1, ur + 1
        # North
        v0 = V(llp, 1)
        v1 = V(urp, 1)
        g0 = col(C(3, j))
        g1 = col(C(4, j))
        m = up(2, V(urp, 2))
        if m >= 1:
            m = descend(hi[t[m - 1] - 1])
            if v0 < V(C(1, m), 1):
                v0 = V(C(1, m), 1)
                g0 = col(C(1, m))
            if V(C(2, m), 1) < v1:
                v1 = V(C(2, m), 1)
                g1 = col(C(2, m))
        h = (z[0] - v0) / (v1 - v0)
        gn, gpn = edge(h, g0, g1, v1 - v0, 1, 2)
        # South
        v0 = V(llp, 1)
        v1 = V(urp, 1)
        g0 = col(C(1, j))
        g1 = col(C(2, j))
        m = up(2, V(llp, 2))
        if m >= 1:
            m = descend(lo[t[m - 1] - 1])
            if v0 < V(C(3, m), 1):
                v0 = V(C(3, m), 1)
                g0 = col(C(3, m))
            if V(C(4, m), 1) < v1:
                v1 = V(C(4, m), 1)
                g1 = col(C(4, m))
        h = (z[0] - v0) / (v1 - v0)
        gs, gps = edge(h, g0, g1, v1 - v0, 1, 2)
        # East
        v0 = V(llp, 2)
        v1 = V(urp, 2)
        g0 = col(C(2, j))
        g1 = col(C(4, j))
        m = up(1, V(urp, 1))
        if m >= 1:
            m = descend(hi[t[m - 1] - 1])
            if v0 < V(C(1, m), 2):
                v0 = V(C(1, m), 2)
                g0 = col(C(1, m))
            if V(C(3, m), 2) < v1:
                v1 = V(C(3, m), 2)
                g1 = col(C(3, m))
        h = (z[1] - v0) / (v1 - v0)
        ge, gpe = edge(h, g0, g1, v1 - v0, 2, 1)
        # West
        v0 = V(llp, 2)
        v1 = V(urp, 2)
        g0 = col(C(1, j))
        g1 = col(C(3, j))
        m = up(1, V(llp, 1))
        if m >= 1:
            m = descend(lo[t[m - 1] - 1])
            if v0 < V(C(2, m), 2):
                v0 = V(C(2, m), 2)
                g0 = col(C(2, m))
            if V(C(4, m), 2) < v1:
                v1 = V(C(4, m), 2)
                g1 = col(C(4, m))
        h = (z[1] - v0) / (v1 - v0)
        gw, gpw = edge(h, g0, g1, v1 - v0, 2, 1)
        # NS
        dv2 = V(urp, 2) - V(llp, 2)
        h = (z[1] - V(llp, 2)) / dv2
        phi0, phi1, psi0, psi1 = _hermite(h)
        sns = _rfma(_rfma(psi0, gps, psi1 * gpn), dv2, _rfma(phi0, gs, phi1 * gn))
        # EW
        dv1 = V(urp, 1) - V(llp, 1)
        h = (z[0] - V(llp, 1)) / dv1
        phi0, phi1, psi0, psi1 = _hermite(h)
        sew = _rfma(_rfma(psi0, gpw, psi1 * gpe), dv1, _rfma(phi0, gw, phi1 * ge))
        s = (sns + sew) - s
    return s


def _ehg133(d, vc, nvmax, ncmax, a, c, hi, lo, v, vval, xi, m, z, s):
    for i in range(1, m + 1):
        delta = [z[(i - 1) + (i1 - 1) * m] for i1 in range(1, d + 1)]
        s[i - 1] = _ehg128(delta, d, ncmax, vc, a, xi, lo, hi, c, v, nvmax, vval)


_C141 = (
    0.2971620,
    0.3802660,
    0.5886043,
    0.4263766,
    0.3346498,
    0.6271053,
    0.5241198,
    0.3484836,
    0.6687687,
    0.6338795,
    0.4076457,
    0.7207693,
    0.1611761,
    0.3091323,
    0.4401023,
    0.2939609,
    0.3580278,
    0.5555741,
    0.3972390,
    0.4171278,
    0.6293196,
    0.4675173,
    0.4699070,
    0.6674802,
    0.2848308,
    0.2254512,
    0.2914126,
    0.5393624,
    0.2517230,
    0.3898970,
    0.7603231,
    0.2969113,
    0.4740130,
    0.9664956,
    0.3629838,
    0.5348889,
    0.2075670,
    0.2822574,
    0.2369957,
    0.3911566,
    0.2981154,
    0.3623232,
    0.5508869,
    0.3501989,
    0.4371032,
    0.7002667,
    0.4291632,
    0.4930370,
)

# ehg176's fitted surface (a 1-d k-d tree on 10 vertices)
_E176_A = (1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0)
_E176_HI = (3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0)
_E176_LO = (2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0)
_E176_XI = (
    0.3705,
    0.2017,
    0.5591,
    0.1204,
    0.2815,
    0.4536,
    0.7132,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.8751,
    0.0,
    0.0,
)
_E176_C = (
    1,
    2,
    1,
    3,
    3,
    2,
    1,
    4,
    4,
    3,
    3,
    5,
    5,
    2,
    1,
    6,
    6,
    4,
    4,
    7,
    7,
    3,
    3,
    8,
    8,
    5,
    5,
    9,
    9,
    2,
    9,
    10,
    10,
    2,
)
_E176_V = (
    -5.0e-3,
    1.005,
    0.3705,
    0.2017,
    0.5591,
    0.1204,
    0.2815,
    0.4536,
    0.7132,
    0.8751,
)
_E176_VVAL = (
    -9.0572e-2,
    4.4844,
    -1.0856e-2,
    -0.7736,
    -5.3718e-2,
    -0.3495,
    2.6152e-2,
    -0.7286,
    -5.8387e-2,
    0.1611,
    9.5807e-2,
    -0.7978,
    -3.1926e-2,
    -0.4457,
    -6.4170e-2,
    3.2813e-2,
    -2.0636e-2,
    0.3350,
    4.0172e-2,
    -4.1032e-2,
)


def _ehg176(z):
    return _ehg128(
        z,
        1,
        17,
        2,
        _E176_A,
        _E176_XI,
        _E176_LO,
        _E176_HI,
        _E176_C,
        _E176_V,
        10,
        _E176_VVAL,
    )


def _ehg141(trl, n, deg, k, d, nsing):
    """Returns ``(dk, delta1, delta2)``."""
    c = _C141
    dk = 0
    if deg == 0:
        dk = 1
    if deg == 1:
        dk = d + 1
    if deg == 2:
        dk = int(float((d + 2) * (d + 1)) / 2.0)
    corx = math.sqrt(k / float(n))
    z = (math.sqrt(k / trl) - corx) / (1 - corx)
    if nsing == 0 and 1 < z:
        _ehg184("Chernobyl! trL<k", [trl], 0, 1, 1)
    elif z < 0:
        _ehg184("Chernobyl! trL>n", [trl], 0, 1, 1)
    z = min(1.0, max(0.0, z))
    c4 = math.exp(_ehg176([z]))
    out = []
    i = 1 + 3 * (min(d, 4) - 1 + 4 * (deg - 1))
    for _ in range(2):
        if d <= 4:
            c1, c2, c3 = c[i - 1], c[i], c[i + 1]
        else:
            dm4 = float(d - 4)
            c1 = _rfma(dm4, c[i - 1] - c[i - 4], c[i - 1])
            c2 = _rfma(dm4, c[i] - c[i - 3], c[i])
            c3 = _rfma(dm4, c[i + 1] - c[i - 2], c[i + 1])
        e = math.exp(((c1 * math.pow(z, c2)) * math.pow(1 - z, c3)) * c4)
        out.append(_rfma(-trl, e, float(n)))
        i = i + 24
    return dk, out[0], out[1]


def _lowesa(trl, n, d, tau, nsing):
    dka, d1a, d2a = _ehg141(trl, n, 1, tau, d, nsing)
    dkb, d1b, d2b = _ehg141(trl, n, 2, tau, d, nsing)
    alpha = float(tau - dka) / float(dkb - dka)
    delta1 = _rfma(1 - alpha, d1a, alpha * d1b)
    delta2 = _rfma(1 - alpha, d2a, alpha * d2b)
    return delta1, delta2


def _ehg197(deg, d, f):
    dk = 0
    if deg == 1:
        dk = d + 1
    if deg == 2:
        dk = int(float((d + 2) * (d + 1)) / 2.0)
    dd = float(d)
    g1 = _rfma(dd, _rfma(-0.08125, dd, 0.13), 1.05)
    trl = dk * (1 + max(0.0, (g1 - f) / f))
    return dk, trl


def _ehg196(tau, d, f):
    dka, trla = _ehg197(1, d, f)
    dkb, trlb = _ehg197(2, d, f)
    alpha = float(tau - dka) / float(dkb - dka)
    return _rfma(1 - alpha, trla, alpha * trlb)


def _lowesc(n, l, ll):
    """``l`` and ``ll`` are n by n, column-major. Returns
    ``(trl, delta1, delta2)``."""
    for i in range(1, n + 1):
        l[(i - 1) * (n + 1)] = l[(i - 1) * (n + 1)] - 1
    for i in range(1, n + 1):
        for j in range(1, i + 1):
            ll[(i - 1) + (j - 1) * n] = ddot(n, l, i - 1, n, l, j - 1, n)
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            ll[(i - 1) + (j - 1) * n] = ll[(j - 1) + (i - 1) * n]
    for i in range(1, n + 1):
        l[(i - 1) * (n + 1)] = l[(i - 1) * (n + 1)] + 1
    trl = 0.0
    delta1 = 0.0
    for i in range(1, n + 1):
        trl = trl + l[(i - 1) * (n + 1)]
        delta1 = delta1 + ll[(i - 1) * (n + 1)]
    delta2 = 0.0
    for i in range(1, n + 1):
        delta2 = delta2 + ddot(n, ll, i - 1, n, ll, (i - 1) * n, 1)
    return trl, delta1, delta2


def _ehg169(d, vc, nc, ncmax, nv, nvmax, v, a, xi, c, hi, lo):
    for i in range(2, vc):
        j = i - 1
        for k in range(1, d + 1):
            v[(i - 1) + (k - 1) * nvmax] = v[(j % 2) * (vc - 1) + (k - 1) * nvmax]
            j = _ifloor(float(j) / 2.0)
    mc = 1
    mv = vc
    novhit = [-1]
    for j in range(1, vc + 1):
        c[(j - 1) + (mc - 1) * vc] = j
    p = 1
    while p <= nc:
        if a[p - 1] != 0:
            k = a[p - 1]
            mc = mc + 1
            lo[p - 1] = mc
            mc = mc + 1
            hi[p - 1] = mc
            mv = _ehg125(
                p,
                mv,
                v,
                novhit,
                nvmax,
                d,
                k,
                xi[p - 1],
                2 ** (k - 1),
                2 ** (d - k),
                c[(p - 1) * vc :],
                c[(lo[p - 1] - 1) * vc :],
                c[(hi[p - 1] - 1) * vc :],
            )
        p = p + 1
    if mc != nc:
        _loesswarn(193)
    if mv != nv:
        _loesswarn(193)


def _ehg191(
    m, z, l, d, n, nf, nv, ncmax, vc, a, xi, lo, hi, c, v, nvmax, vval2, lf, lq
):
    d1 = d + 1
    zi = [0.0] * d
    for j in range(1, n + 1):
        for i2 in range(1, nv + 1):
            for i1 in range(d + 1):
                vval2[i1 + (i2 - 1) * d1] = 0.0
        for i in range(1, nv + 1):
            lq1 = lq[i - 1]
            lq[i - 1] = j
            p = nf
            while lq[(i - 1) + (p - 1) * nvmax] != j:
                p = p - 1
            lq[i - 1] = lq1
            if lq[(i - 1) + (p - 1) * nvmax] == j:
                for i1 in range(d + 1):
                    vval2[i1 + (i - 1) * d1] = lf[
                        i1 + (i - 1) * d1 + (p - 1) * d1 * nvmax
                    ]
        for i in range(1, m + 1):
            for i1 in range(1, d + 1):
                zi[i1 - 1] = z[(i - 1) + (i1 - 1) * m]
            l[(i - 1) + (j - 1) * m] = _ehg128(
                zi, d, ncmax, vc, a, xi, lo, hi, c, v, nvmax, vval2
            )


def _ehg136(
    u,
    lm,
    m,
    n,
    d,
    nf,
    f,
    x,
    psi,
    y,
    rw,
    kernel,
    k,
    dist,
    eta,
    b,
    od,
    o,
    ihat,
    w,
    rcond,
    sing,
    dd,
    tdeg,
    cdeg,
    s,
):
    """Returns ``(rcond, sing)``."""
    fr = _Frame(_EHG136_FRAME)
    # ehg136's e and g, which it passes to ehg127 as u and e
    sigma, e, g, dgamma = fr.sigma, fr.u, fr.e, fr.dgamma
    if k > nf - 1:
        _loesswarn(104)
    if k > 15:
        _loesswarn(105)
    for identi in range(1, n + 1):
        psi[identi - 1] = identi
    q = [0.0] * 8
    for l in range(1, m + 1):
        for i1 in range(1, d + 1):
            q[i1 - 1] = u[(l - 1) + (i1 - 1) * lm]
        k, rcond, sing, tol = _ehg127(
            q,
            n,
            d,
            nf,
            f,
            x,
            psi,
            y,
            rw,
            kernel,
            k,
            dist,
            eta,
            b,
            od,
            w,
            rcond,
            sing,
            fr,
            dd,
            tdeg,
            cdeg,
            s,
            (l - 1) * (od + 1),
        )
        if ihat == 1:
            if m != n:
                _loesswarn(123)
            i = 1
            while l != psi[i - 1]:
                i = i + 1
                if not i < nf:
                    _loesswarn(123)
                    break
            for i1 in range(1, nf + 1):
                eta[i1 - 1] = 0.0
            eta[i - 1] = w[i - 1]
            dqrsl_qty(b, 0, nf, nf, k, fr.qraux, 0, eta, 0)
            for i1 in range(1, k + 1):
                dgamma[i1 - 1] = 0.0
            for j in range(1, k + 1):
                i2 = eta[j - 1]
                for i1 in range(1, k + 1):
                    dgamma[i1 - 1] = _rfma(
                        i2, e[(j - 1) + (i1 - 1) * 15], dgamma[i1 - 1]
                    )
            for j in range(1, k + 1):
                if tol < sigma[j - 1]:
                    dgamma[j - 1] = dgamma[j - 1] / sigma[j - 1]
                else:
                    dgamma[j - 1] = 0.0
            o[l - 1] = ddot(k, g, 0, 15, dgamma, 0, 1)
        elif ihat == 2:
            for i1 in range(1, n + 1):
                o[(l - 1) + (i1 - 1) * m] = 0.0
            for j in range(1, k + 1):
                for i1 in range(1, nf + 1):
                    eta[i1 - 1] = 0.0
                for i1 in range(1, k + 1):
                    eta[i1 - 1] = e[(i1 - 1) + (j - 1) * 15]
                dqrsl_qy(b, 0, nf, nf, k, fr.qraux, 0, eta, 0)
                if tol < sigma[j - 1]:
                    scale = 1.0 / sigma[j - 1]
                else:
                    scale = 0.0
                for i1 in range(1, nf + 1):
                    eta[i1 - 1] = eta[i1 - 1] * (scale * w[i1 - 1])
                for i in range(1, nf + 1):
                    oo = (l - 1) + (psi[i - 1] - 1) * m
                    o[oo] = _rfma(g[(j - 1) * 15], eta[i - 1], o[oo])
    return rcond, sing


def _ehg139(
    v,
    nvmax,
    nv,
    n,
    d,
    nf,
    f,
    x,
    pi,
    psi,
    y,
    rw,
    trl,
    kernel,
    k,
    dist,
    phi,
    eta,
    b,
    od,
    w,
    diagl,
    vval2,
    ncmax,
    vc,
    a,
    xi,
    lo,
    hi,
    c,
    rcond,
    sing,
    dd,
    tdeg,
    cdeg,
    lq,
    lf,
    setlf,
    s,
):
    """Returns ``(trl, k, rcond, sing)``."""
    fr = _Frame(_EHG139_FRAME)
    sigma, u, e, dgamma = fr.sigma, fr.u, fr.e, fr.dgamma
    d1 = d + 1
    if k > nf - 1:
        _loesswarn(104)
    if k > 15:
        _loesswarn(105)
    if trl != 0:
        for i5 in range(n):
            diagl[i5] = 0.0
        for i6 in range(1, nv + 1):
            for i5 in range(d + 1):
                vval2[i5 + (i6 - 1) * d1] = 0.0
    for identi in range(1, n + 1):
        psi[identi - 1] = identi
    q = [0.0] * 8
    z = [0.0] * 8
    tol = 0.0
    for l in range(1, nv + 1):
        for i5 in range(1, d + 1):
            q[i5 - 1] = v[(l - 1) + (i5 - 1) * nvmax]
        k, rcond, sing, tol = _ehg127(
            q,
            n,
            d,
            nf,
            f,
            x,
            psi,
            y,
            rw,
            kernel,
            k,
            dist,
            eta,
            b,
            od,
            w,
            rcond,
            sing,
            fr,
            dd,
            tdeg,
            cdeg,
            s,
            (l - 1) * (od + 1),
        )
        if trl != 0:
            for i5 in range(n):
                phi[i5] = 0.0
            for i in range(1, nf + 1):
                phi[psi[i - 1] - 1] = float(i)
            for i5 in range(1, d + 1):
                z[i5 - 1] = v[(l - 1) + (i5 - 1) * nvmax]
            leaf = _ehg137(z, d, ncmax, a, xi, lo, hi)
            for lf_ in leaf:
                for ii in range(lo[lf_ - 1], hi[lf_ - 1] + 1):
                    i = int(phi[pi[ii - 1] - 1])
                    if i != 0:
                        if psi[i - 1] != pi[ii - 1]:
                            _loesswarn(194)
                        for i5 in range(nf):
                            eta[i5] = 0.0
                        eta[i - 1] = w[i - 1]
                        dqrsl_qty(b, 0, nf, nf, k, fr.qraux, 0, eta, 0)
                        for j in range(1, k + 1):
                            if tol < sigma[j - 1]:
                                i4 = (
                                    ddot(k, u, (j - 1) * 15, 1, eta, 0, 1)
                                    / sigma[j - 1]
                                )
                            else:
                                i4 = 0.0
                            dgamma[j - 1] = i4
                        for j in range(1, d + 2):
                            if j <= k:
                                vval2[(j - 1) + (l - 1) * d1] = ddot(
                                    k, e, j - 1, 15, dgamma, 0, 1
                                )
                            else:
                                vval2[(j - 1) + (l - 1) * d1] = 0.0
                        for i5 in range(1, d + 1):
                            z[i5 - 1] = x[(pi[ii - 1] - 1) + (i5 - 1) * n]
                        term = _ehg128(
                            z, d, ncmax, vc, a, xi, lo, hi, c, v, nvmax, vval2
                        )
                        diagl[pi[ii - 1] - 1] = diagl[pi[ii - 1] - 1] + term
                        for i5 in range(d + 1):
                            vval2[i5 + (l - 1) * d1] = 0.0
        if setlf:
            if not k >= d + 1:
                _loesswarn(196)
            for i5 in range(1, nf + 1):
                lq[(l - 1) + (i5 - 1) * nvmax] = psi[i5 - 1]
            for i6 in range(1, nf + 1):
                for i5 in range(d + 1):
                    lf[i5 + (l - 1) * d1 + (i6 - 1) * d1 * nvmax] = 0.0
            for j in range(1, k + 1):
                for i5 in range(nf):
                    eta[i5] = 0.0
                for i5 in range(1, k + 1):
                    eta[i5 - 1] = u[(i5 - 1) + (j - 1) * 15]
                dqrsl_qy(b, 0, nf, nf, k, fr.qraux, 0, eta, 0)
                if tol < sigma[j - 1]:
                    scale = 1.0 / sigma[j - 1]
                else:
                    scale = 0.0
                for i5 in range(1, nf + 1):
                    eta[i5 - 1] = eta[i5 - 1] * (scale * w[i5 - 1])
                for i in range(1, nf + 1):
                    i7 = eta[i - 1]
                    for i5 in range(d + 1):
                        o = i5 + (l - 1) * d1 + (i - 1) * d1 * nvmax
                        if i5 < k:
                            lf[o] = _rfma(e[i5 + (j - 1) * 15], i7, lf[o])
                        else:
                            lf[o] = 0.0
    if trl != 0:
        if n <= 0:
            trl = 0.0
        else:
            i1 = diagl[n - 1]
            for i2 in range(n - 1, 0, -1):
                i1 = diagl[i2 - 1] + i1
            trl = i1
    return trl, k, rcond, sing


def _ehg131(
    x,
    y,
    rw,
    trl,
    diagl,
    kernel,
    k,
    n,
    d,
    nc,
    ncmax,
    vc,
    nv,
    nvmax,
    nf,
    f,
    a,
    c,
    hi,
    lo,
    pi,
    psi,
    v,
    vhit,
    vval,
    xi,
    dist,
    eta,
    b,
    ntol,
    fd,
    w,
    vval2,
    rcond,
    sing,
    dd,
    tdeg,
    cdeg,
    lq,
    lf,
    setlf,
):
    """Returns ``(k, nc, nv, fd, rcond, sing)``."""
    if not d <= 8:
        _loesswarn(101)
    _ehg126(d, n, vc, x, v, nvmax)
    nv = vc
    nc = 1
    for j in range(1, vc + 1):
        c[(j - 1) + (nc - 1) * vc] = j
        vhit[j - 1] = 0
    delta = _aligned(8, 64)
    for i1 in range(1, d + 1):
        delta[i1 - 1] = v[(vc - 1) + (i1 - 1) * nvmax] - v[(i1 - 1) * nvmax]
    fd = fd * dnrm2(d, delta, 0, 1)
    for identi in range(1, n + 1):
        pi[identi - 1] = identi
    nv, nc = _ehg124(
        1,
        n,
        d,
        n,
        nv,
        nc,
        ncmax,
        vc,
        x,
        pi,
        a,
        xi,
        lo,
        hi,
        c,
        v,
        vhit,
        nvmax,
        ntol,
        fd,
        dd,
    )
    if trl != 0:
        for i2 in range(1, nv + 1):
            for i1 in range(d + 1):
                vval2[i1 + (i2 - 1) * (d + 1)] = 0.0
    _, k, rcond, sing = _ehg139(
        v,
        nvmax,
        nv,
        n,
        d,
        nf,
        f,
        x,
        pi,
        psi,
        y,
        rw,
        trl,
        kernel,
        k,
        dist,
        dist,
        eta,
        b,
        d,
        w,
        diagl,
        vval2,
        nc,
        vc,
        a,
        xi,
        lo,
        hi,
        c,
        rcond,
        sing,
        dd,
        tdeg,
        cdeg,
        lq,
        lf,
        setlf,
        vval,
    )
    return k, nc, nv, fd, rcond, sing


class _Workspace:
    """``loess_workspace``'s globals: ``iv`` (one-based), ``v``, ``tau``."""

    def __init__(
        self, D, N, span, degree, nonparametric, drop_square, sum_drop_sqr, setLf
    ):
        nvmax = max(200, N)
        nf = min(N, math.floor(N * span + 1e-5))
        if nf <= 0:
            raise ValueError("span is too small")
        tau0 = ((D + 2) * (D + 1)) // 2 if degree > 1 else (D + 1)
        self.tau = tau0 - sum_drop_sqr
        dlv = 50 + (3 * D + 3) * float(nvmax) + N + (tau0 + 2.0) * nf
        dliv = 50 + (2.0**D + 4.0) * nvmax + 2.0 * N
        if setLf:
            dlv += (D + 1.0) * nf * float(nvmax)
            dliv += nf * float(nvmax)
        INT_MAX = 2**31 - 1
        if dlv < INT_MAX and dliv < INT_MAX:
            self.lv = int(dlv)
            self.liv = int(dliv)
        else:
            raise ValueError(
                f"workspace required ({max(dlv, dliv):.0f}) is too large"
                + (" probably because of setting 'se = TRUE'." if setLf else ".")
            )
        self.iv = np.zeros(self.liv + 1, dtype=np.int64)
        self.v = _aligned(self.lv, 512)
        _lowesd(
            self.iv,
            self.liv,
            self.lv,
            self.v,
            D,
            N,
            span,
            degree,
            nf,
            nvmax,
            int(setLf),
        )
        self.iv[33] = nonparametric
        for i in range(D):
            self.iv[i + 41] = drop_square[i]


def _lowesd(iv, liv, lv, v, d, n, f, ideg, nf, nvmax, setlf):
    iv[28] = 171
    iv[2] = d
    iv[3] = n
    vc = 2**d
    iv[4] = vc
    if not 0 < f:
        _loesswarn(120)
    iv[19] = nf
    iv[20] = 1
    i1 = 0
    if ideg == 0:
        i1 = 1
    elif ideg == 1:
        i1 = d + 1
    elif ideg == 2:
        i1 = int(float((d + 2) * (d + 1)) / 2.0)
    iv[29] = i1
    iv[21] = 1
    iv[14] = nvmax
    ncmax = nvmax
    iv[17] = ncmax
    iv[30] = 0
    iv[32] = ideg
    if not ideg >= 0:
        _loesswarn(195)
    if not ideg <= 2:
        _loesswarn(195)
    iv[33] = d
    for i2 in range(41, 50):
        iv[i2] = ideg
    iv[7] = 50
    iv[8] = iv[7] + ncmax
    iv[9] = iv[8] + vc * ncmax
    iv[10] = iv[9] + ncmax
    iv[22] = iv[10] + ncmax
    j = iv[22] - 1
    for i in range(1, n + 1):
        iv[j + i] = i
    iv[23] = iv[22] + n
    iv[25] = iv[23] + nvmax
    if setlf != 0:
        iv[27] = iv[25] + nvmax * nf
    else:
        iv[27] = iv[25]
    bound = iv[27] + n
    if not bound - 1 <= liv:
        _loesswarn(102)
    iv[11] = 50
    iv[13] = iv[11] + nvmax * d
    iv[12] = iv[13] + (d + 1) * nvmax
    iv[15] = iv[12] + ncmax
    iv[16] = iv[15] + n
    iv[18] = iv[16] + nf
    iv[24] = iv[18] + iv[29] * nf
    iv[34] = iv[24] + (d + 1) * nvmax
    if setlf != 0:
        iv[26] = iv[34] + (d + 1) * nvmax * nf
    else:
        iv[26] = iv[34]
    bound = iv[26] + nf
    if not bound - 1 <= lv:
        _loesswarn(103)
    v[0] = f
    v[1] = 0.05
    v[2] = 0.0
    v[3] = 1.0


def _wv(ws, k):
    """``wv(iv(k))``: the view of ``v`` from that one-based position."""
    return ws.v[ws.iv[k] - 1 :]


def _ivv(ws, k):
    """``iv(iv(k))``."""
    return ws.iv[ws.iv[k] :]


def _lowesb(xx, yy, ww, diagl, infl, ws):
    iv, wv = ws.iv, ws.v
    if iv[28] == 173:
        _loesswarn(174)
    if iv[28] != 172 and iv[28] != 171:
        _loesswarn(171)
    iv[28] = 173
    trl = 1.0 if infl != 0 else 0.0
    setlf = iv[27] != iv[25]
    k, nc, nv, fd, rcond, sing = _ehg131(
        xx,
        yy,
        ww,
        trl,
        diagl,
        iv[20],
        iv[29],
        iv[3],
        iv[2],
        iv[5],
        iv[17],
        iv[4],
        iv[6],
        iv[14],
        iv[19],
        wv[0],
        _ivv(ws, 7),
        _ivv(ws, 8),
        _ivv(ws, 9),
        _ivv(ws, 10),
        _ivv(ws, 22),
        _ivv(ws, 27),
        _wv(ws, 11),
        _ivv(ws, 23),
        _wv(ws, 13),
        _wv(ws, 12),
        _wv(ws, 15),
        _wv(ws, 16),
        _wv(ws, 18),
        _ifloor(iv[3] * wv[1]),
        wv[2],
        _wv(ws, 26),
        _wv(ws, 24),
        wv[3],
        iv[30],
        iv[33],
        iv[32],
        iv[41:],
        _ivv(ws, 25),
        _wv(ws, 34),
        setlf,
    )
    iv[29] = k
    iv[5] = nc
    iv[6] = nv
    wv[2] = fd
    wv[3] = rcond
    iv[30] = sing
    if iv[14] < iv[6] + float(iv[4]) / 2.0:
        _ehg183("k-d tree limited by memory; nvmax=", iv, 14, 1, 1)
    elif iv[17] < iv[5] + 2:
        _ehg183("k-d tree limited by memory. ncmax=", iv, 17, 1, 1)


def _lowese(ws, m, z, s):
    iv = ws.iv
    if iv[28] == 172:
        _loesswarn(172)
    if iv[28] != 173:
        _loesswarn(173)
    _ehg133(
        iv[2],
        iv[4],
        iv[14],
        iv[17],
        _ivv(ws, 7),
        _ivv(ws, 8),
        _ivv(ws, 9),
        _ivv(ws, 10),
        _wv(ws, 11),
        _wv(ws, 13),
        _wv(ws, 12),
        m,
        z,
        s,
    )


def _lowesf(xx, yy, ww, ws, m, z, l, ihat, s):
    iv, wv = ws.iv, ws.v
    if 171 <= iv[28]:
        i1 = iv[28] <= 174
    else:
        i1 = False
    if not i1:
        _loesswarn(171)
    iv[28] = 172
    if not iv[14] >= iv[19]:
        _loesswarn(186)
    rcond, sing = _ehg136(
        z,
        m,
        m,
        iv[3],
        iv[2],
        iv[19],
        wv[0],
        xx,
        _ivv(ws, 22),
        yy,
        ww,
        iv[20],
        iv[29],
        _wv(ws, 15),
        _wv(ws, 16),
        _wv(ws, 18),
        0,
        l,
        ihat,
        _wv(ws, 26),
        wv[3],
        iv[30],
        iv[33],
        iv[32],
        iv[41:],
        s,
    )
    wv[3] = rcond
    iv[30] = sing


def _lowesl(ws, m, z, l):
    iv = ws.iv
    if iv[28] == 172:
        _loesswarn(172)
    if iv[28] != 173:
        _loesswarn(173)
    if iv[26] == iv[34]:
        _loesswarn(175)
    _ehg191(
        m,
        z,
        l,
        iv[2],
        iv[3],
        iv[19],
        iv[6],
        iv[17],
        iv[4],
        _ivv(ws, 7),
        _wv(ws, 12),
        _ivv(ws, 10),
        _ivv(ws, 9),
        _ivv(ws, 8),
        _wv(ws, 11),
        iv[14],
        _wv(ws, 24),
        _wv(ws, 34),
        _ivv(ws, 25),
    )


_RS_RAW = rs_fn("loess_raw")
_RS_DFIT = rs_fn("loess_dfit")
_RS_DFITSE = rs_fn("loess_dfitse")
_RS_IFIT = rs_fn("loess_ifit")
_RS_ISE = rs_fn("loess_ise")
_RS_LOWESW = rs_fn("loess_lowesw")
_RS_LOWESP = rs_fn("loess_lowesp")


def _f(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _i(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int32)


def _emit(msgs) -> None:
    """The kernel's warnings, in the order it raised them."""
    for m in msgs:
        warnings.warn(m, stacklevel=3)


def lowesw(res, n):
    """R's ``lowesw``: the bisquare robustness weights of the residuals."""
    if _RS_LOWESW is not None:
        return _RS_LOWESW(_f(res)[:n])
    rw = np.abs(np.asarray(res, dtype=float))
    rw = [float(r) for r in rw]
    pi = list(range(1, n + 1))
    nh = _ifloor(float(n) / 2.0) + 1
    _ehg106(1, n, nh, 1, rw, pi, n)
    if (n - nh) + 1 < nh:
        _ehg106(1, nh - 1, nh - 1, 1, rw, pi, n)
        cmad = 3 * (rw[pi[nh - 1] - 1] + rw[pi[nh - 2] - 1])
    else:
        cmad = 6 * rw[pi[nh - 1] - 1]
    rsmall = _DBL_MIN
    if cmad < rsmall:
        for i1 in range(n):
            rw[i1] = 1.0
    else:
        for i in range(n):
            if cmad * 0.999 < rw[i]:
                rw[i] = 0.0
            elif cmad * 0.001 < rw[i]:
                t = rw[i] / cmad
                t = _rfma(-t, t, 1.0)
                rw[i] = t * t
            else:
                rw[i] = 1.0
    return np.array(rw)


def lowesp(n, y, yhat, pwgts, rwgts):
    """R's ``lowesp``: the pseudovalues of a robust fit."""
    if _RS_LOWESP is not None:
        return _RS_LOWESP(_f(y)[:n], _f(yhat)[:n], _f(pwgts)[:n], _f(rwgts)[:n])
    y = [float(t) for t in y]
    yhat = [float(t) for t in yhat]
    pwgts = [float(t) for t in pwgts]
    rwgts = [float(t) for t in rwgts]
    ytilde = [0.0] * n
    pi = [0] * n
    for i in range(n):
        ytilde[i] = abs(y[i] - yhat[i]) * math.sqrt(pwgts[i])
        pi[i] = i + 1
    m = _ifloor(float(n) / 2.0) + 1
    _ehg106(1, n, m, 1, ytilde, pi, n)
    if (n - m) + 1 < m:
        _ehg106(1, m - 1, m - 1, 1, ytilde, pi, n)
        mad = (ytilde[pi[m - 2] - 1] + ytilde[pi[m - 1] - 1]) / 2
    else:
        mad = ytilde[pi[m - 1] - 1]
    c = (6 * mad) * (6 * mad) / 5
    for i in range(n):
        r = y[i] - yhat[i]
        ytilde[i] = 1 - ((r * r) * pwgts[i]) / c
    for i in range(n):
        ytilde[i] = ytilde[i] * math.sqrt(rwgts[i])
    if n <= 0:
        i4 = 0.0
    else:
        i1 = ytilde[n - 1]
        for i2 in range(n - 1, 0, -1):
            i1 = ytilde[i2 - 1] + i1
        i4 = i1
    c = n / i4
    for i in range(n):
        ytilde[i] = _rfma(c * rwgts[i], y[i] - yhat[i], yhat[i])
    return np.array(ytilde)


def _prune(ws):
    iv, v = ws.iv, ws.v
    d = iv[2]
    vc = iv[4] - 1
    nc = iv[5]
    nv = iv[6]
    a1 = iv[7] - 1
    v1 = iv[11] - 1
    xi1 = iv[12] - 1
    vv1 = iv[13] - 1
    nvmax = iv[14]
    parameter = [int(iv[i + 2]) for i in range(5)] + [int(iv[22] - 1), int(iv[15] - 1)]
    vert = np.zeros(2 * d)
    for i in range(d):
        k = nvmax * i
        vert[i] = v[v1 + k]
        vert[i + d] = v[v1 + vc + k]
    xi = np.array(v[xi1 : xi1 + nc])
    a = np.array(iv[a1 + 1 : a1 + 1 + nc])
    vval = np.array(v[vv1 : vv1 + (d + 1) * nv])
    return parameter, a, xi, vert, vval


def _grow(parameter, a, xi, vert, vval):
    """``loess_grow``: a workspace holding the k-d tree and vertex values."""
    d = parameter[0]
    vc = parameter[2]
    nc = parameter[3]
    nv = parameter[4]
    ws = _Workspace.__new__(_Workspace)
    ws.liv = parameter[5]
    ws.lv = parameter[6]
    ws.iv = np.zeros(ws.liv + 1, dtype=np.int64)
    ws.v = _aligned(ws.lv, 512)
    iv, v = ws.iv, ws.v
    iv[2] = d
    iv[3] = parameter[1]
    iv[4] = vc
    iv[6] = iv[14] = nv
    iv[5] = iv[17] = nc
    iv[7] = 50
    iv[8] = iv[7] + nc
    iv[9] = iv[8] + vc * nc
    iv[10] = iv[9] + nc
    iv[11] = 50
    iv[13] = iv[11] + nv * d
    iv[12] = iv[13] + (d + 1) * nv
    iv[28] = 173
    v1 = iv[11] - 1
    xi1 = iv[12] - 1
    a1 = iv[7] - 1
    vv1 = iv[13] - 1
    for i in range(d):
        k = nv * i
        v[v1 + k] = vert[i]
        v[v1 + vc - 1 + k] = vert[i + d]
    for i in range(nc):
        v[xi1 + i] = xi[i]
        iv[a1 + 1 + i] = a[i]
    k = (d + 1) * nv
    v[vv1 : vv1 + k] = vval[:k]
    _ehg169(
        d,
        vc,
        nc,
        nc,
        nv,
        nv,
        v[v1:],
        iv[a1 + 1 :],
        v[xi1:],
        iv[iv[8] :],
        iv[iv[9] :],
        iv[iv[10] :],
    )
    return ws


def loess_raw(
    y,
    x,
    weights,
    robust,
    d,
    n,
    span,
    degree,
    nonparametric,
    drop_square,
    sum_drop_sqr,
    cell,
    surf_stat,
    setLf,
):
    """``loess_raw``. Returns a dict with ``fitted``, ``parameter``, ``a``,
    ``xi``, ``vert``, ``vval``, ``diagonal``, ``trL``, ``one_delta`` and
    ``two_delta``."""
    if _RS_RAW is not None:
        fitted, diagonal, trl, one, two, kd, msgs = _RS_RAW(
            _f(y),
            _f(x),
            _f(weights),
            _f(robust),
            d,
            n,
            span,
            degree,
            nonparametric,
            _i(drop_square),
            sum_drop_sqr,
            cell,
            surf_stat,
            bool(setLf),
        )
        _emit(msgs)
        if kd is not None:
            parameter, a, xi, vert, vval = kd
            kd = ([int(t) for t in parameter], a.astype(np.int64), xi, vert, vval)
        return {
            "trL": trl,
            "one_delta": one,
            "two_delta": two,
            "fitted": fitted,
            "diagonal": diagonal,
            "kd": kd,
        }
    surface = np.zeros(n)
    diagonal = np.zeros(n)
    out = {"trL": 0.0, "one_delta": 0.0, "two_delta": 0.0}
    ws = _Workspace(
        d, n, span, degree, nonparametric, drop_square, sum_drop_sqr, bool(setLf)
    )
    ws.v[1] = cell
    kd = None
    if surf_stat == "interpolate/none":
        _lowesb(x, y, robust, [0.0], 0, ws)
        _lowese(ws, n, x, surface)
        kd = _prune(ws)
    elif surf_stat == "direct/none":
        _lowesf(x, y, robust, ws, n, x, [0.0], 0, surface)
    elif surf_stat == "interpolate/1.approx":
        _lowesb(x, y, weights, diagonal, 1, ws)
        _lowese(ws, n, x, surface)
        nsing = int(ws.iv[30])
        trL = 0.0
        for i in range(n):
            trL = trL + diagonal[i]
        out["trL"] = trL
        out["one_delta"], out["two_delta"] = _lowesa(trL, n, d, ws.tau, nsing)
        kd = _prune(ws)
    elif surf_stat == "interpolate/2.approx":
        _lowesb(x, y, weights, [0.0], 0, ws)
        _lowese(ws, n, x, surface)
        nsing = int(ws.iv[30])
        trL = _ehg196(ws.tau, d, span)
        out["trL"] = trL
        out["one_delta"], out["two_delta"] = _lowesa(trL, n, d, ws.tau, nsing)
        kd = _prune(ws)
    elif surf_stat == "direct/approximate":
        _lowesf(x, y, weights, ws, n, x, diagonal, 1, surface)
        nsing = int(ws.iv[30])
        trL = 0.0
        for i in range(n):
            trL = trL + diagonal[i]
        out["trL"] = trL
        out["one_delta"], out["two_delta"] = _lowesa(trL, n, d, ws.tau, nsing)
    elif surf_stat == "interpolate/exact":
        hat = np.zeros(n * n)
        LL = np.zeros(n * n)
        _lowesb(x, y, weights, diagonal, 1, ws)
        _lowesl(ws, n, x, hat)
        out["trL"], out["one_delta"], out["two_delta"] = _lowesc(n, hat, LL)
        _lowese(ws, n, x, surface)
        kd = _prune(ws)
    elif surf_stat == "direct/exact":
        hat = np.zeros(n * n)
        LL = np.zeros(n * n)
        _lowesf(x, y, weights, ws, n, x, hat, 2, surface)
        out["trL"], out["one_delta"], out["two_delta"] = _lowesc(n, hat, LL)
        for i in range(n):
            diagonal[i] = hat[i * (n + 1)]
    out["fitted"] = surface
    out["diagonal"] = diagonal
    out["kd"] = kd
    return out


def loess_dfit(
    y,
    x,
    x_evaluate,
    weights,
    span,
    degree,
    nonparametric,
    drop_square,
    sum_drop_sqr,
    d,
    n,
    m,
):
    if _RS_DFIT is not None:
        fit, msgs = _RS_DFIT(
            _f(y),
            _f(x),
            _f(x_evaluate),
            _f(weights),
            span,
            degree,
            nonparametric,
            _i(drop_square),
            sum_drop_sqr,
            d,
            n,
            m,
        )
        _emit(msgs)
        return fit
    ws = _Workspace(d, n, span, degree, nonparametric, drop_square, sum_drop_sqr, False)
    fit = np.zeros(m)
    _lowesf(x, y, weights, ws, m, x_evaluate, [0.0], 0, fit)
    return fit


def loess_dfitse(
    y,
    x,
    x_evaluate,
    weights,
    robust,
    family_gaussian,
    span,
    degree,
    nonparametric,
    drop_square,
    sum_drop_sqr,
    d,
    n,
    m,
):
    if _RS_DFITSE is not None:
        fit, L, msgs = _RS_DFITSE(
            _f(y),
            _f(x),
            _f(x_evaluate),
            _f(weights),
            _f(robust),
            bool(family_gaussian),
            span,
            degree,
            nonparametric,
            _i(drop_square),
            sum_drop_sqr,
            d,
            n,
            m,
        )
        _emit(msgs)
        return fit, L
    ws = _Workspace(d, n, span, degree, nonparametric, drop_square, sum_drop_sqr, False)
    fit = np.zeros(m)
    L = np.zeros(n * m)
    if family_gaussian:
        _lowesf(x, y, weights, ws, m, x_evaluate, L, 2, fit)
    else:
        _lowesf(x, y, weights, ws, m, x_evaluate, L, 2, fit)
        _lowesf(x, y, robust, ws, m, x_evaluate, [0.0], 0, fit)
    return fit, L


def loess_ifit(parameter, a, xi, vert, vval, m, x_evaluate):
    if _RS_IFIT is not None:
        fit, msgs = _RS_IFIT(
            _i(parameter), _i(a), _f(xi), _f(vert), _f(vval), m, _f(x_evaluate)
        )
        _emit(msgs)
        return fit
    ws = _grow(parameter, a, xi, vert, vval)
    fit = np.zeros(m)
    _lowese(ws, m, x_evaluate, fit)
    return fit


def loess_ise(
    y,
    x,
    x_evaluate,
    weights,
    span,
    degree,
    nonparametric,
    drop_square,
    sum_drop_sqr,
    cell,
    d,
    n,
    m,
):
    if _RS_ISE is not None:
        L, msgs = _RS_ISE(
            _f(y),
            _f(x),
            _f(x_evaluate),
            _f(weights),
            span,
            degree,
            nonparametric,
            _i(drop_square),
            sum_drop_sqr,
            cell,
            d,
            n,
            m,
        )
        _emit(msgs)
        return L
    ws = _Workspace(d, n, span, degree, nonparametric, drop_square, sum_drop_sqr, True)
    ws.v[1] = cell
    _lowesb(x, y, weights, [0.0], 0, ws)
    L = np.zeros(n * m)
    _lowesl(ws, m, x_evaluate, L)
    return L

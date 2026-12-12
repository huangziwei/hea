"""stats' kernel density estimate ``density.default`` (density.R), the
bandwidth rules of bandwidths.R and bandwidths.c, and ``fft`` (fourier.c,
fft.c).

The kernels run in the Rust extension; the functions named after their C
counterparts here are the pure-Python copies that compute the same
expressions, each multiply-add fused as R's arm64 build contracts it.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .._dispatch import rs_fn
from .._rformat import r_deparse_scalar, r_dput_call
from .._rmath1 import r_cos
from .._rpow import _r_pow_scalar
from .._rquantile import r_quantile
from .._rsum import r_sum, r_var
from ._shared import _rfma, match_arg
from .nmath import dnorm5_vec, uniroot
from .optimize import optimize
from .vector import _seq_int_length_out, approx

__all__ = [
    "Density",
    "bandwidth_nrd",
    "bw_SJ",
    "bw_bcv",
    "bw_nrd",
    "bw_nrd0",
    "bw_ucv",
    "density",
    "fft",
    "kde2d",
]

_rs_fft = rs_fn("fft_complex")
_rs_bin_dist = rs_fn("bin_dist")
_rs_bw_den = rs_fn("bw_den")
_rs_bw_den_binned = rs_fn("bw_den_binned")
_rs_bw_stat = rs_fn("bw_stat")
_rs_density_core = rs_fn("density_core")

_INT_MAX = 2147483647
_INT_MIN = -2147483648
_M_SQRT_3 = 1.732050807568877293527446341506
_M_SQRT_PI = 1.772453850905516027298167483341
_M_1_SQRT_2PI = 0.398942280401432677939946059934
_SQRT8 = math.sqrt(8.0)
_DELMAX = 1000.0
_SQRT_EPS = math.sqrt(2.220446049250313e-16)

# ---------------------------------------------------------------- fft


def _fft_factor(n: int):
    """fft.c's ``fft_factor``: the factors of ``n`` (square factors first
    and last, ``kt`` on each side of the square-free ones), their count
    ``m``, and the scratch sizes ``maxf`` and ``maxp``; ``None`` where R's
    ``maxf`` is 0."""
    if n <= 0:
        return None
    nfac = [0] * 21
    m = kt = maxf = maxp = 0
    k = n
    if k == 1:
        return nfac, m, kt, maxf, maxp
    while k % 16 == 0:
        nfac[m] = 4
        m += 1
        k //= 16
    kchanged = False
    sqrtk = int(math.sqrt(k))
    j = 3
    while j <= sqrtk:
        jj = j * j
        while k % jj == 0:
            nfac[m] = j
            m += 1
            k //= jj
            kchanged = True
        if kchanged:
            kchanged = False
            sqrtk = int(math.sqrt(k))
        j += 2
    if k <= 4:
        kt = m
        nfac[m] = k
        if k != 1:
            m += 1
    else:
        if k % 4 == 0:
            nfac[m] = 2
            m += 1
            k //= 4
        kt = m
        maxp = max(kt + kt + 2, k - 1)
        j = 2
        while True:
            if k % j == 0:
                nfac[m] = j
                m += 1
                k //= j
            if j > _INT_MAX - 2:
                break
            j = ((j + 1) // 2) * 2 + 1
            if j > k:
                break
    if m <= kt + 1:
        maxp = m + kt + 1
    if m + kt > 20:
        return None
    if kt != 0:
        j = kt
        while j != 0:
            j -= 1
            nfac[m] = nfac[j]
            m += 1
    maxf = nfac[m - kt - 1]
    if kt > 0:
        maxf = max(maxf, nfac[kt - 1])
    if kt > 1:
        maxf = max(maxf, nfac[kt - 2])
    if kt > 2:
        maxf = max(maxf, nfac[kt - 3])
    return nfac, m, kt, maxf, maxp


def _fftmx(z: list, n: int, isn: int, fac) -> None:
    """fft.c's ``fftmx`` on ``z``, the real and imaginary parts interleaved
    (``a[k]`` is ``z[k - 1]``, ``b[k]`` is ``z[k]``, indexed in steps of
    ``|isn| = 2``), for one vector (``ntot = nspan = n``), in place. Its
    ``goto`` labels are the states of the loop; arrays are 1-based."""
    nfac, m, kt, maxf0, maxp = fac
    nfac = list(nfac)
    mf = max(maxf0, 1)
    at = [0.0] * (mf + 1)
    ck = [0.0] * (mf + 1)
    bt = [0.0] * (mf + 1)
    sk = [0.0] * (mf + 1)
    np_ = [0] * (max(maxp, 1) + 2)
    fma = _rfma

    aa = aj = ajm = ajp = ak = akm = akp = 0.0
    bb = bj = bjm = bjp = bk = bkm = bkp = 0.0
    c1 = c2 = c3 = cd = dr = s1 = s2 = s3 = sd = 0.0
    j = jj = k = k1 = k2 = k3 = k4 = kk = 0
    kspnn = mm = 0
    ntot = nspan = n
    inc = abs(isn)
    nt = inc * ntot
    ks = inc * nspan
    rad = math.pi / 4.0
    s72 = rad / 0.625
    c72 = math.cos(s72)
    s72 = math.sin(s72)
    s120 = 0.5 * _M_SQRT_3
    if isn <= 0:
        s72 = -s72
        s120 = -s120
        rad = -rad
    kspan = ks
    nn = nt - inc
    jc = ks // n
    klim = 32 * jc
    i = 0
    jf = 0
    maxf = nfac[m - kt - 1]
    if kt > 0:
        maxf = max(maxf, nfac[kt - 1])

    s = "start"
    while True:
        if s == "start":
            dr = (8.0 * jc) / kspan
            cd = math.sin(0.5 * dr * rad)
            cd = 2.0 * cd * cd
            sd = math.sin(dr * rad)
            kk = 1
            i += 1
            if nfac[i - 1] != 2:
                s = "L110"
                continue
            kspan //= 2
            k1 = kspan + 2
            while True:
                while True:
                    k2 = kk + kspan
                    ak = z[k2 - 1]
                    bk = z[k2]
                    z[k2 - 1] = z[kk - 1] - ak
                    z[k2] = z[kk] - bk
                    z[kk - 1] += ak
                    z[kk] += bk
                    kk = k2 + kspan
                    if kk > nn:
                        break
                kk -= nn
                if kk > jc:
                    break
            s = "fin" if kk > kspan else "L60"
        elif s == "L60":
            c1 = 1.0 - cd
            s1 = sd
            mm = min(k1 // 2, klim)
            s = "L80"
        elif s == "L70":
            ak = c1 - fma(cd, c1, sd * s1)
            s1 = fma(sd, c1, -(cd * s1)) + s1
            c1 = ak
            s = "L80"
        elif s == "L80":
            while True:
                k2 = kk + kspan
                ak = z[kk - 1] - z[k2 - 1]
                bk = z[kk] - z[k2]
                z[kk - 1] += z[k2 - 1]
                z[kk] += z[k2]
                z[k2 - 1] = fma(c1, ak, -(s1 * bk))
                z[k2] = fma(s1, ak, c1 * bk)
                kk = k2 + kspan
                if kk >= nt:
                    break
            k2 = kk - nt
            c1 = -c1
            kk = k1 - k2
            if kk > k2:
                continue
            kk += jc
            if kk <= mm:
                s = "L70"
                continue
            if kk >= k2:
                k1 = k1 + inc + inc
                kk = (k1 - kspan) // 2 + jc
                s = "L60" if kk <= jc + jc else "start"
                continue
            s1 = ((kk - 1) // jc) * dr * rad
            c1 = math.cos(s1)
            s1 = math.sin(s1)
            mm = min(k1 // 2, mm + klim)
        elif s == "L100":
            k1 = kk + kspan
            k2 = k1 + kspan
            ak = z[kk - 1]
            bk = z[kk]
            aj = z[k1 - 1] + z[k2 - 1]
            bj = z[k1] + z[k2]
            z[kk - 1] = ak + aj
            z[kk] = bk + bj
            ak = fma(-0.5, aj, ak)
            bk = fma(-0.5, bj, bk)
            aj = (z[k1 - 1] - z[k2 - 1]) * s120
            bj = (z[k1] - z[k2]) * s120
            z[k1 - 1] = ak - bj
            z[k1] = bk + aj
            z[k2 - 1] = ak + bj
            z[k2] = bk - aj
            kk = k2 + kspan
            if kk < nn:
                continue
            kk -= nn
            s = "L100" if kk <= kspan else "L290"
        elif s == "L110":
            if nfac[i - 1] != 4:
                s = "fodd"
                continue
            kspnn = kspan
            kspan //= 4
            s = "L120"
        elif s == "L120":
            c1 = 1.0
            s1 = 0.0
            mm = min(kspan, klim)
            s = "L150"
        elif s == "L130":
            c2 = c1 - fma(cd, c1, sd * s1)
            s1 = fma(sd, c1, -(cd * s1)) + s1
            c1 = c2
            s = "L140"
        elif s == "L140":
            c2 = fma(c1, c1, -(s1 * s1))
            s2 = c1 * s1 * 2.0
            c3 = fma(c2, c1, -(s2 * s1))
            s3 = fma(c2, s1, s2 * c1)
            s = "L150"
        elif s == "L150":
            k1 = kk + kspan
            k2 = k1 + kspan
            k3 = k2 + kspan
            akp = z[kk - 1] + z[k2 - 1]
            akm = z[kk - 1] - z[k2 - 1]
            ajp = z[k1 - 1] + z[k3 - 1]
            ajm = z[k1 - 1] - z[k3 - 1]
            z[kk - 1] = akp + ajp
            ajp = akp - ajp
            bkp = z[kk] + z[k2]
            bkm = z[kk] - z[k2]
            bjp = z[k1] + z[k3]
            bjm = z[k1] - z[k3]
            z[kk] = bkp + bjp
            bjp = bkp - bjp
            if isn < 0:
                s = "L180"
                continue
            akp = akm - bjm
            akm = akm + bjm
            bkp = bkm + ajm
            bkm = bkm - ajm
            s = "L190" if s1 == 0.0 else "L160"
        elif s == "L160":
            z[k1 - 1] = fma(akp, c1, -(bkp * s1))
            z[k1] = fma(akp, s1, bkp * c1)
            z[k2 - 1] = fma(ajp, c2, -(bjp * s2))
            z[k2] = fma(ajp, s2, bjp * c2)
            z[k3 - 1] = fma(akm, c3, -(bkm * s3))
            z[k3] = fma(akm, s3, bkm * c3)
            kk = k3 + kspan
            s = "L150" if kk <= nt else "L170"
        elif s == "L170":
            kk = kk - nt + jc
            if kk <= mm:
                s = "L130"
                continue
            if kk < kspan:
                s = "L200"
                continue
            kk = kk - kspan + inc
            if kk <= jc:
                s = "L120"
                continue
            s = "fin" if kspan == jc else "start"
        elif s == "L180":
            akp = akm + bjm
            akm = akm - bjm
            bkp = bkm - ajm
            bkm = bkm + ajm
            s = "L160" if s1 != 0.0 else "L190"
        elif s == "L190":
            z[k1 - 1] = akp
            z[k1] = bkp
            z[k2 - 1] = ajp
            z[k2] = bjp
            z[k3 - 1] = akm
            z[k3] = bkm
            kk = k3 + kspan
            s = "L150" if kk <= nt else "L170"
        elif s == "L200":
            s1 = ((kk - 1) // jc) * dr * rad
            c1 = math.cos(s1)
            s1 = math.sin(s1)
            mm = min(kspan, mm + klim)
            s = "L140"
        elif s == "f5":
            c2 = fma(c72, c72, -(s72 * s72))
            s2 = 2.0 * c72 * s72
            s = "L220"
        elif s == "L220":
            k1 = kk + kspan
            k2 = k1 + kspan
            k3 = k2 + kspan
            k4 = k3 + kspan
            akp = z[k1 - 1] + z[k4 - 1]
            akm = z[k1 - 1] - z[k4 - 1]
            bkp = z[k1] + z[k4]
            bkm = z[k1] - z[k4]
            ajp = z[k2 - 1] + z[k3 - 1]
            ajm = z[k2 - 1] - z[k3 - 1]
            bjp = z[k2] + z[k3]
            bjm = z[k2] - z[k3]
            aa = z[kk - 1]
            bb = z[kk]
            z[kk - 1] = aa + akp + ajp
            z[kk] = bb + bkp + bjp
            ak = fma(akp, c72, ajp * c2) + aa
            bk = fma(bkp, c72, bjp * c2) + bb
            aj = fma(akm, s72, ajm * s2)
            bj = fma(bkm, s72, bjm * s2)
            z[k1 - 1] = ak - bj
            z[k4 - 1] = ak + bj
            z[k1] = bk + aj
            z[k4] = bk - aj
            ak = fma(akp, c2, ajp * c72) + aa
            bk = fma(bkp, c2, bjp * c72) + bb
            aj = fma(akm, s2, -(ajm * s72))
            bj = fma(bkm, s2, -(bjm * s72))
            z[k2 - 1] = ak - bj
            z[k3 - 1] = ak + bj
            z[k2] = bk + aj
            z[k3] = bk - aj
            kk = k4 + kspan
            if kk < nn:
                continue
            kk -= nn
            s = "L220" if kk <= kspan else "L290"
        elif s == "fodd":
            k = nfac[i - 1]
            kspnn = kspan
            kspan //= k
            if k == 3:
                s = "L100"
                continue
            if k == 5:
                s = "f5"
                continue
            if k == jf:
                s = "L250"
                continue
            jf = k
            s1 = rad / (k / 8.0)
            c1 = math.cos(s1)
            s1 = math.sin(s1)
            ck[jf] = 1.0
            sk[jf] = 0.0
            j = 1
            while j < k:
                ck[j] = fma(ck[k], c1, sk[k] * s1)
                sk[j] = fma(ck[k], s1, -(sk[k] * c1))
                k -= 1
                ck[k] = ck[j]
                sk[k] = -sk[j]
                j += 1
            s = "L250"
        elif s == "L250":
            k1 = kk
            k2 = kk + kspnn
            aa = z[kk - 1]
            bb = z[kk]
            ak = aa
            bk = bb
            j = 1
            k1 += kspan
            s = "L260"
        elif s == "L260":
            k2 -= kspan
            j += 1
            at[j] = z[k1 - 1] + z[k2 - 1]
            ak = at[j] + ak
            bt[j] = z[k1] + z[k2]
            bk = bt[j] + bk
            j += 1
            at[j] = z[k1 - 1] - z[k2 - 1]
            bt[j] = z[k1] - z[k2]
            k1 += kspan
            if k1 < k2:
                continue
            z[kk - 1] = ak
            z[kk] = bk
            k1 = kk
            k2 = kk + kspnn
            j = 1
            s = "L270"
        elif s == "L270":
            k1 += kspan
            k2 -= kspan
            jj = j
            ak = aa
            bk = bb
            aj = 0.0
            bj = 0.0
            k = 2
            while k < jf:
                ak = fma(at[k], ck[jj], ak)
                bk = fma(bt[k], ck[jj], bk)
                k += 1
                aj = fma(at[k], sk[jj], aj)
                bj = fma(bt[k], sk[jj], bj)
                jj += j
                if jj > jf:
                    jj -= jf
                k += 1
            k = jf - j
            z[k1 - 1] = ak - bj
            z[k1] = bk + aj
            z[k2 - 1] = ak + bj
            z[k2] = bk - aj
            j += 1
            if j < k:
                continue
            kk += kspnn
            if kk <= nn:
                s = "L250"
                continue
            kk -= nn
            s = "L250" if kk <= kspan else "L290"
        elif s == "L290":
            if i == m:
                s = "fin"
                continue
            kk = jc + 1
            s = "L300"
        elif s == "L300":
            c2 = 1.0 - cd
            s1 = sd
            mm = min(kspan, klim)
            while True:
                c1 = c2
                s2 = s1
                kk += kspan
                while True:
                    while True:
                        ak = z[kk - 1]
                        z[kk - 1] = fma(c2, ak, -(s2 * z[kk]))
                        z[kk] = fma(s2, ak, c2 * z[kk])
                        kk += kspnn
                        if kk > nt:
                            break
                    ak = s1 * s2
                    s2 = fma(s1, c2, c1 * s2)
                    c2 = fma(c1, c2, -ak)
                    kk += -nt + kspan
                    if kk > kspnn:
                        break
                kk += -kspnn + jc
                if kk <= mm:
                    c2 = c1 - fma(cd, c1, sd * s1)
                    s1 += fma(sd, c1, -(cd * s1))
                    continue
                if kk >= kspan:
                    kk = kk - kspan + jc + inc
                    s = "L300" if kk <= jc + jc else "start"
                    break
                s1 = ((kk - 1) // jc) * dr * rad
                c2 = math.cos(s1)
                s1 = math.sin(s1)
                mm = min(kspan, mm + klim)
        elif s == "fin":
            np_[1] = ks
            if kt == 0:
                s = "L440"
                continue
            k = kt + kt + 1
            if m < k:
                k -= 1
            np_[k + 1] = jc
            j = 1
            while j < k:
                np_[j + 1] = np_[j] // nfac[j - 1]
                np_[k] = np_[k + 1] * nfac[j - 1]
                j += 1
                k -= 1
            k3 = np_[k + 1]
            kspan = np_[2]
            kk = jc + 1
            k2 = kspan + 1
            j = 1
            s = "L370" if n == ntot else "L400"
        elif s == "L370":
            while True:
                z[kk - 1], z[k2 - 1] = z[k2 - 1], z[kk - 1]
                z[kk], z[k2] = z[k2], z[kk]
                kk += inc
                k2 += kspan
                if k2 >= ks:
                    break
            s = "L380"
        elif s == "L380":
            while True:
                k2 -= np_[j]
                j += 1
                k2 += np_[j + 1]
                if k2 <= np_[j]:
                    break
            j = 1
            back = False
            while True:
                if kk < k2:
                    back = True
                    break
                kk += inc
                k2 += kspan
                if k2 >= ks:
                    break
            if back:
                s = "L370"
                continue
            if kk < ks:
                continue
            jc = k3
            s = "L440"
        elif s == "L400":
            k = kk + jc
            while True:
                z[kk - 1], z[k2 - 1] = z[k2 - 1], z[kk - 1]
                z[kk], z[k2] = z[k2], z[kk]
                kk += inc
                k2 += inc
                if kk >= k:
                    break
            kk += ks - jc
            k2 += ks - jc
            if kk < nt:
                continue
            k2 += -nt + kspan
            kk += -nt + jc
            s = "L400" if k2 < ks else "L400loop"
        elif s == "L400loop":
            while True:
                k2 -= np_[j]
                j += 1
                k2 += np_[j + 1]
                if k2 <= np_[j]:
                    break
            j = 1
            back = False
            while True:
                if kk < k2:
                    back = True
                    break
                kk += jc
                k2 += kspan
                if k2 >= ks:
                    break
            if back:
                s = "L400"
                continue
            if kk < ks:
                continue
            jc = k3
            s = "L440"
        elif s == "L440":
            if 2 * kt + 1 >= m:
                return
            kspnn = np_[kt + 1]
            nn = m - kt
            nfac[nn] = 1
            j = nn
            while j > kt:
                nfac[j - 1] *= nfac[j]
                j -= 1
            kt += 1
            nn = nfac[kt - 1] - 1
            jj = 0
            j = 0
            s = "L480"
        elif s == "L460":
            jj -= k2
            k2 = kk
            k += 1
            kk = nfac[k - 1]
            s = "L470"
        elif s == "L470":
            jj += kk
            if jj >= k2:
                s = "L460"
                continue
            np_[j] = jj
            s = "L480"
        elif s == "L480":
            k2 = nfac[kt - 1]
            k = kt + 1
            kk = nfac[k - 1]
            j += 1
            if j <= nn:
                s = "L470"
                continue
            j = 0
            s = "L500"
        elif s == "L500":
            while True:
                j += 1
                kk = np_[j]
                if kk >= 0:
                    break
            s = "L500cycle" if kk != j else "L500end"
        elif s == "L500cycle":
            while True:
                k = kk
                kk = np_[k]
                np_[k] = -kk
                if kk == j:
                    break
            k3 = kk
            s = "L500"
        elif s == "L500end":
            np_[j] = -j
            if j != nn:
                s = "L500"
                continue
            maxf *= inc
            s = "L570"
        elif s == "ord":
            while True:
                j -= 1
                if np_[j] >= 0:
                    break
            jj = jc
            s = "L520"
        elif s == "L520":
            kspan = min(jj, maxf)
            jj -= kspan
            k = np_[j]
            kk = jc * k + i + jj
            k1 = kk + kspan
            k2 = 1
            while k1 != kk:
                at[k2] = z[k1 - 1]
                bt[k2] = z[k1]
                k1 -= inc
                k2 += 1
            while True:
                k1 = kk + kspan
                k2 = k1 - jc * (k + np_[k])
                k = -np_[k]
                while True:
                    z[k1 - 1] = z[k2 - 1]
                    z[k1] = z[k2]
                    k1 -= inc
                    k2 -= inc
                    if k1 == kk:
                        break
                kk = k2
                if k == j:
                    break
            k1 = kk + kspan
            k2 = 1
            while k1 > kk:
                z[k1 - 1] = at[k2]
                z[k1] = bt[k2]
                k1 -= inc
                k2 += 1
            if jj != 0:
                continue
            s = "ord" if j != 1 else "L570"
        elif s == "L570":
            j = k3 + 1
            nt -= kspnn
            i = nt - inc + 1
            if nt >= 0:
                s = "ord"
                continue
            return


def fft(z, inverse: bool = False) -> np.ndarray:
    """R's ``fft(z, inverse)`` of a vector (fourier.c, Singleton's
    mixed-radix transform of fft.c): ``sum_k z[k] exp(∓2πi jk/n)``, the
    sign ``-`` for the forward transform, unnormalized both ways. Numbers
    and logicals are taken as complex; a matrix is not ported."""
    a = np.asarray(z)
    if not (np.issubdtype(a.dtype, np.number) or a.dtype == np.bool_):
        raise TypeError("non-numeric argument")
    if a.ndim > 1:
        raise NotImplementedError("fft of an array (the spatial transform)")
    zc = a.astype(complex).ravel()
    n = zc.size
    if n <= 1:
        return zc.copy()
    re = np.ascontiguousarray(zc.real, dtype=float)
    im = np.ascontiguousarray(zc.imag, dtype=float)
    if _rs_fft is not None:
        re, im = _rs_fft(re, im, bool(inverse))
    else:
        fac = _fft_factor(n)
        if fac is None or fac[3] == 0:
            raise ValueError("fft factorization error")
        buf = np.empty(2 * n)
        buf[0::2] = re
        buf[1::2] = im
        lst = buf.tolist()
        _fftmx(lst, n, 2 if inverse else -2, fac)
        buf = np.asarray(lst)
        re, im = buf[0::2], buf[1::2]
    out = np.empty(n, dtype=complex)
    out.real = re
    out.imag = im
    return out


# ---------------------------------------------------------------- massdist.c


def _bin_dist(x, w, xlo: float, xhi: float, n: int) -> np.ndarray:
    """massdist.c's ``BinDist``: the weight of each finite ``x`` shared
    linearly between the two of ``n`` equally spaced points from ``xlo`` to
    ``xhi`` around it, in order; a point within one spacing outside the
    ends gives the end its share. ``2 n`` long, the upper half zero."""
    x = np.ascontiguousarray(x, dtype=float)
    w = np.ascontiguousarray(w, dtype=float)
    if _rs_bin_dist is not None:
        return _rs_bin_dist(x, w, float(xlo), float(xhi), int(n))
    if n <= 0:
        raise ValueError("invalid 'n' argument")
    y = [0.0] * (2 * n)
    ixmin, ixmax = 0, n - 2
    xdelta = (xhi - xlo) / (n - 1)
    for xi, wi in zip(x.tolist(), w.tolist(), strict=True):
        if not math.isfinite(xi):
            continue
        xpos = (xi - xlo) / xdelta
        if xpos > _INT_MAX or xpos < _INT_MIN:
            continue
        ix = math.floor(xpos)
        fx = xpos - ix
        if ixmin <= ix <= ixmax:
            y[ix] = _rfma(1.0 - fx, wi, y[ix])
            y[ix + 1] = _rfma(fx, wi, y[ix + 1])
        elif ix == -1:
            y[0] = _rfma(fx, wi, y[0])
        elif ix == ixmax + 1:
            y[ix] = _rfma(1.0 - fx, wi, y[ix])
    return np.asarray(y)


# ---------------------------------------------------------------- bandwidths.c


def _bw_den(nb: int, x: np.ndarray) -> tuple[float, np.ndarray]:
    """bandwidths.c's ``bw_den``: the bin width ``dd = 1.01 (max - min) /
    nb`` and the counts of the pairs of ``x`` whose bin indices (``x / dd``,
    or ``(x - min) / dd`` when ``x / dd`` leaves the int range, truncated)
    are each distance apart; a distance past the last bin, which R counts
    out of bounds, is dropped. The counts are whole numbers, exact in any
    order."""
    x = np.ascontiguousarray(x, dtype=float)
    if _rs_bw_den is not None:
        return _rs_bw_den(int(nb), x)
    bad = np.flatnonzero(~np.isfinite(x))
    if bad.size:
        raise ValueError(f"non-finite x[{bad[0] + 1}] in bandwidth calculation")
    xmin, xmax = float(x.min()), float(x.max())
    rang = (xmax - xmin) * 1.01
    if rang == 0.0:
        raise ValueError("data are constant in bandwidth calculation")
    dd = rang / nb
    shift = xmin / dd < _INT_MIN or xmax / dd > _INT_MAX
    idx = np.trunc((x - xmin) / dd if shift else x / dd).astype(np.int64)
    cnt = np.zeros(nb)
    for i in range(1, idx.size):
        d = np.abs(idx[i] - idx[:i])
        cnt += np.bincount(d[d < nb], minlength=nb)
    return dd, cnt


def _bw_den_binned(counts: np.ndarray) -> np.ndarray:
    """bandwidths.c's ``bw_den_binned``: the pair counts by bin distance of
    the bin counts, the pairs within a bin counted once. Every term is a
    whole number, so while the squared total stays below 2^53 each sum is
    exact in any order; past that, R's loop as written."""
    counts = np.ascontiguousarray(counts, dtype=np.int32)
    if _rs_bw_den_binned is not None:
        return _rs_bw_den_binned(counts)
    w = counts.astype(float)
    nb = w.size
    total = float(w.sum())
    if total * total < 2.0**53:
        cnt = np.correlate(w, w, mode="full")[nb - 1 :].copy()
        cnt[0] = float(np.sum(w * (w - 1.0))) * 0.5
        return cnt
    c = [0.0] * nb
    wl = w.tolist()
    for ii in range(nb):
        wi = wl[ii]
        c[0] = _rfma(wi, wi - 1.0, c[0])
        for jj in range(ii):
            c[ii - jj] = _rfma(wi, wl[jj], c[ii - jj])
    c[0] *= 0.5
    return np.asarray(c)


def _bw_stat(kind: int, n: int, d: float, cnt: np.ndarray, h: float) -> float:
    """bandwidths.c's ``bw_ucv`` (``kind`` 0), ``bw_bcv`` (1), ``bw_phi4``
    (2) and ``bw_phi6`` (3) of the pair counts ``cnt`` (bin width ``d``) at
    bandwidth ``h``, the sum cut off where ``(i d / h)^2`` reaches
    ``DELMAX``."""
    if _rs_bw_stat is not None:
        return _rs_bw_stat(int(kind), int(n), float(d), cnt, float(h))
    nf = float(n)
    s = 0.0
    for i, xi in enumerate(cnt.tolist()):
        delta = i * d / h
        delta *= delta
        if delta >= _DELMAX:
            break
        if kind == 0:
            term = _rfma(-_SQRT8, math.exp(-delta / 2.0), math.exp(-delta / 4.0))
        elif kind == 1:
            term = math.exp(-delta / 4.0) * (
                _rfma(delta, delta, -(12.0 * delta)) + 12.0
            )
        elif kind == 2:
            term = math.exp(-delta / 2.0) * (_rfma(delta, delta, -(6.0 * delta)) + 3.0)
        else:
            t = _rfma(delta * delta, delta, -(15.0 * delta * delta))
            term = math.exp(-delta / 2.0) * (_rfma(45.0, delta, t) - 15.0)
        s = _rfma(term, xi, s)
    nn1 = nf * float(n - 1)
    if kind == 0:
        return (0.5 + s / nf) / (nf * h * _M_SQRT_PI)
    if kind == 1:
        return (1.0 + s / (32.0 * nf)) / (2.0 * nf * h * _M_SQRT_PI)
    if kind == 2:
        return _rfma(2.0, s, nf * 3.0) / (nn1 * math.pow(h, 5.0)) * _M_1_SQRT_2PI
    return _rfma(2.0, s, -(15.0 * nf)) / (nn1 * math.pow(h, 7.0)) * _M_1_SQRT_2PI


# ---------------------------------------------------------------- bandwidths.R


def _as_numeric(x, logical: bool = False) -> np.ndarray:
    """``x`` as a double vector, a polars null or NumPy NaN as R's NA. A
    logical vector is not numeric in R, so it is refused unless
    ``logical``."""
    import polars as pl

    if isinstance(x, pl.Series):
        ok = x.dtype.is_numeric() or (logical and x.dtype == pl.Boolean)
        if not ok:
            raise TypeError("argument 'x' must be numeric")
        return x.cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(float)
    a = np.asarray(x)
    ok = np.issubdtype(a.dtype, np.number) and not np.issubdtype(
        a.dtype, np.complexfloating
    )
    if not (ok or (logical and a.dtype == np.bool_)):
        raise TypeError("argument 'x' must be numeric")
    return a.astype(float).ravel()


def _sd(x: np.ndarray) -> float:
    return math.sqrt(r_var(x))


def _column_reduction(fn):
    """Let ``fn(x, ...)`` take a ``pl.Expr``: the result is an Expr of the
    one value ``fn`` gives for the column (per group under ``group_by``)."""
    import functools

    @functools.wraps(fn)
    def wrapper(x, *args, **kwargs):
        import polars as pl

        if isinstance(x, pl.Expr):
            return x.map_batches(
                lambda s: pl.Series([fn(s, *args, **kwargs)], dtype=pl.Float64),
                return_dtype=pl.Float64,
                returns_scalar=True,
            )
        return fn(x, *args, **kwargs)

    return wrapper


def _iqr(x: np.ndarray) -> float:
    q = r_quantile(x, (0.25, 0.75))
    return float(q[1] - q[0])


@_column_reduction
def bw_nrd0(x) -> float:
    """``bw.nrd0``: Silverman's rule of thumb ``0.9 lo n^-0.2``, ``lo`` the
    smaller of ``sd(x)`` and ``IQR(x)/1.34``, or where that is 0 the first
    nonzero of ``sd(x)``, ``|x[1]|`` and 1."""
    x = _as_numeric(x)
    if x.size < 2:
        raise ValueError("need at least 2 data points")
    hi = _sd(x)
    lo = min(hi, _iqr(x) / 1.34)
    if not lo:
        lo = hi or abs(float(x[0])) or 1.0
    return 0.9 * lo * _r_pow_scalar(float(x.size), -0.2)


@_column_reduction
def bandwidth_nrd(x) -> float:
    """MASS's ``bandwidth.nrd`` (hist.scott.R): the normal reference
    bandwidth on S's scale, ``4 * 1.06 * min(sqrt(var(x)), IQR(x)/1.34) *
    n^(-1/5)``, a NaN ``var`` (one point) giving NaN."""
    x = _as_numeric(x)
    r = r_quantile(x, (0.25, 0.75))
    h = float(r[1] - r[0]) / 1.34
    s = math.sqrt(r_var(x))
    lo = s if math.isnan(s) or math.isnan(h) else min(s, h)
    return 4 * 1.06 * lo * _r_pow_scalar(float(x.size), -1 / 5)


def kde2d(x, y, h=None, n=25, lims=None) -> dict:
    """MASS's ``kde2d`` (kde2d.R): the bivariate normal kernel density of
    ``(x, y)`` on an ``n[0]`` by ``n[1]`` grid over ``lims`` (``x``'s range
    then ``y``'s by default), each axis ``seq.int`` from its lower to upper
    limit. ``h`` (``bandwidth_nrd`` of each by default, recycled to two)
    is on S's scale, a quarter of it the kernels' standard deviation; ``z``
    is ``tcrossprod`` of the kernel weights of the grid points against the
    data along each axis, over ``n h[0] h[1]``. Returns ``{"x", "y",
    "z"}``, ``z[i, j]`` the density at ``(x[i], y[j])``."""
    from .._rlinalg import r_tcrossprod

    x = _as_numeric(x)
    y = _as_numeric(y)
    nx = x.size
    if y.size != nx:
        raise ValueError("data vectors must be the same length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("missing or infinite values in the data are not allowed")
    if lims is None:
        lims = (x.min(), x.max(), y.min(), y.max())
    lims = np.asarray(lims, dtype=float).ravel()
    if not np.isfinite(lims).all():
        raise ValueError("only finite values are allowed in 'lims'")
    n = np.resize(np.asarray(n).ravel(), 2)
    gx = _seq_int_length_out(float(lims[0]), float(lims[1]), int(np.ceil(n[0])))
    gy = _seq_int_length_out(float(lims[2]), float(lims[3]), int(np.ceil(n[1])))
    if h is None:
        h = np.array([bandwidth_nrd(x), bandwidth_nrd(y)])
    else:
        h = np.resize(np.asarray(h, dtype=float).ravel(), 2)
    if (h <= 0).any():
        raise ValueError("bandwidths must be strictly positive")
    h = h / 4
    ax = np.subtract.outer(gx, x) / h[0]
    ay = np.subtract.outer(gy, y) / h[1]
    z = r_tcrossprod(dnorm5_vec(ax), dnorm5_vec(ay)) / (nx * h[0] * h[1])
    return {"x": gx, "y": gy, "z": z}


@_column_reduction
def bw_nrd(x) -> float:
    """``bw.nrd``: Scott's variation ``1.06 min(sd(x), IQR(x)/1.34)
    n^-1/5``."""
    x = _as_numeric(x)
    if x.size < 2:
        raise ValueError("need at least 2 data points")
    r = r_quantile(x, (0.25, 0.75))
    h = float(r[1] - r[0]) / 1.34
    return 1.06 * min(math.sqrt(r_var(x)), h) * _r_pow_scalar(float(x.size), -1 / 5)


def _bw_pair_cnts(x: np.ndarray, nb: int, binned: bool) -> tuple[float, np.ndarray]:
    """``bw_pair_cnts``: the bin width and pair counts, from the bin counts
    of ``x`` (truncated ``|x| / d`` with its sign, shifted to start at 1,
    tabulated into ``nb`` bins) when ``binned``, else from ``bw_den``."""
    if binned:
        d = (float(x.max()) - float(x.min())) * 1.01 / nb
        xx = np.trunc(np.abs(x) / d) * np.sign(x)
        xx = xx - xx.min() + 1.0
        b = xx.astype(np.int64)
        b = b[(b >= 1) & (b <= nb)]
        xxx = np.bincount(b - 1, minlength=nb)[:nb]
        return d, _bw_den_binned(xxx)
    return _bw_den(nb, x)


def _bw_check(x, nb) -> tuple[np.ndarray, int, int]:
    x = _as_numeric(x)
    n = x.size
    if n < 2:
        raise ValueError("need at least 2 data points")
    if nb is None or (isinstance(nb, float) and math.isnan(nb)) or int(nb) <= 0:
        raise ValueError("invalid 'nb'")
    return x, n, int(nb)


def _bw_cv(x, kind: int, nb, lower, upper, tol) -> float:
    x, n, nb = _bw_check(x, nb)
    hmax = 1.144 * math.sqrt(r_var(x)) * _r_pow_scalar(float(n), -1 / 5)
    d, cnt = _bw_pair_cnts(x, nb, n > nb / 2)
    if lower is None:
        lower = 0.1 * hmax
    if upper is None:
        upper = hmax
    if tol is None:
        tol = 0.1 * lower
    h = optimize(lambda h: _bw_stat(kind, n, d, cnt, h), (lower, upper), tol=tol)[
        "minimum"
    ]
    if h < lower + tol or h > upper - tol:
        warnings.warn("minimum occurred at one end of the range", stacklevel=3)
    return h


@_column_reduction
def bw_ucv(x, nb: int = 1000, lower=None, upper=None, tol=None) -> float:
    """``bw.ucv``: the bandwidth minimizing the unbiased cross-validation
    criterion of the binned pair counts, by ``optimize`` over ``[lower,
    upper]`` (``0.1 hmax`` and ``hmax = 1.144 sd(x) n^-1/5`` unless given)
    to ``tol`` (``0.1 lower``); warns when it lands within ``tol`` of an
    end."""
    return _bw_cv(x, 0, nb, lower, upper, tol)


@_column_reduction
def bw_bcv(x, nb: int = 1000, lower=None, upper=None, tol=None) -> float:
    """``bw.bcv``: :func:`bw_ucv` with the biased cross-validation
    criterion."""
    return _bw_cv(x, 1, nb, lower, upper, tol)


@_column_reduction
def bw_SJ(
    x, nb: int = 1000, lower=None, upper=None, method: str = "ste", tol=None
) -> float:
    """``bw.SJ``: Sheather & Jones' bandwidth, ``"ste"`` solving the
    equation by ``uniroot`` (the interval ``[0.1 hmax, hmax]``, ``hmax =
    1.144 scale n^-1/5``, widened in turns by 1.2 until it brackets a root
    when neither end is given), ``"dpi"`` the direct plug-in."""
    x, n, nb = _bw_check(x, nb)
    method = match_arg(method, ["ste", "dpi"])
    d, cnt = _bw_pair_cnts(x, nb, n > nb / 2)

    def sdh(h):
        return _bw_stat(2, n, d, cnt, h)

    def tdh(h):
        return _bw_stat(3, n, d, cnt, h)

    scale = min(_sd(x), _iqr(x) / 1.349)
    a = 1.24 * scale * _r_pow_scalar(float(n), -1 / 7)
    b = 1.23 * scale * _r_pow_scalar(float(n), -1 / 9)
    c1 = 1 / (2 * math.sqrt(math.pi) * n)
    td = -tdh(b)
    if not math.isfinite(td) or td <= 0:
        raise ValueError("sample is too sparse to find TD")
    if method == "dpi":
        return _r_pow_scalar(c1 / sdh(_r_pow_scalar(2.394 / (n * td), 1 / 7)), 1 / 5)
    bnd_miss = lower is None or upper is None
    if bnd_miss:
        hmax = 1.144 * scale * _r_pow_scalar(float(n), -1 / 5)
        if lower is None:
            lower = 0.1 * hmax
        if upper is None:
            upper = hmax
    alph2 = 1.357 * _r_pow_scalar(sdh(a) / td, 1 / 7)
    if not math.isfinite(alph2):
        raise ValueError("sample is too sparse to find alph2")

    def fsd(h):
        return _r_pow_scalar(c1 / sdh(alph2 * _r_pow_scalar(h, 5 / 7)), 1 / 5) - h

    itry = 1
    while True:
        prod = fsd(lower) * fsd(upper)
        if math.isnan(prod):
            raise ValueError("missing value where TRUE/FALSE needed")
        if not prod > 0:
            break
        if itry > 99 or not bnd_miss:
            raise ValueError("no solution in the specified range of bandwidths")
        if itry % 2:
            upper = upper * 1.2
        else:
            lower = lower / 1.2
        itry += 1
    if tol is None:
        tol = 0.1 * lower
    return uniroot(fsd, lower, upper, tol=tol)


# ---------------------------------------------------------------- density.R

_KERNELS = [
    "gaussian",
    "epanechnikov",
    "rectangular",
    "triangular",
    "biweight",
    "cosine",
    "optcosine",
]
_TOLERANCE = _SQRT_EPS


def _all_equal_one(s: float) -> bool:
    """``isTRUE(all.equal(1, s))`` of a number: the relative difference
    ``|1 - s|`` at most ``sqrt(.Machine$double.eps)``."""
    return abs(1.0 - s) <= _TOLERANCE


def _rkern(kernel: str) -> float:
    pi2 = math.pi * math.pi
    return {
        "gaussian": 1 / (2 * math.sqrt(math.pi)),
        "rectangular": math.sqrt(3) / 6,
        "triangular": math.sqrt(6) / 9,
        "epanechnikov": 3 / (5 * math.sqrt(5)),
        "biweight": 5 * math.sqrt(7) / 49,
        "cosine": 3 / 4 * math.sqrt(1 / 3 - 2 / pi2),
        "optcosine": math.sqrt(1 - 8 / pi2) * pi2 / 16,
    }[kernel]


def _width_factor(kernel: str) -> float:
    pi2 = math.pi * math.pi
    return {
        "gaussian": 4.0,
        "rectangular": 2 * math.sqrt(3),
        "triangular": 2 * math.sqrt(6),
        "epanechnikov": 2 * math.sqrt(5),
        "biweight": 2 * math.sqrt(7),
        "cosine": 2 / math.sqrt(1 / 3 - 2 / pi2),
        "optcosine": 2 / math.sqrt(1 - 8 / pi2),
    }[kernel]


def _kernel_ords(kernel: str, kords: np.ndarray, bw: float) -> np.ndarray:
    """``density.default``'s kernel at the ordinates ``kords``, each R
    operation rounded on its own, the zero outside the support as
    ``ifelse`` gives it."""
    if kernel == "gaussian":
        return dnorm5_vec(kords, 0.0, bw)
    pi2 = math.pi * math.pi
    ax = np.abs(kords)
    if kernel == "rectangular":
        a = bw * math.sqrt(3)
        return np.where(ax < a, 0.5 / a, 0.0)
    if kernel == "triangular":
        a = bw * math.sqrt(6)
        return np.where(ax < a, (1 - ax / a) / a, 0.0)
    if kernel == "epanechnikov":
        a = bw * math.sqrt(5)
        t = ax / a
        return np.where(ax < a, 3 / 4 * (1 - t * t) / a, 0.0)
    if kernel == "biweight":
        a = bw * math.sqrt(7)
        t = ax / a
        u = 1 - t * t
        return np.where(ax < a, 15 / 16 * (u * u) / a, 0.0)
    if kernel == "cosine":
        a = bw / math.sqrt(1 / 3 - 2 / pi2)
        return np.where(ax < a, (1 + r_cos(math.pi * kords / a)) / (2 * a), 0.0)
    a = bw / math.sqrt(1 - 8 / pi2)
    return np.where(ax < a, math.pi / 4 * r_cos(math.pi * kords / (2 * a)) / a, 0.0)


def _density_core(x, w, tot_mass, lo, up, n, kernel, bw, old_coords, from_, to, n_user):
    """``density.default`` after the bandwidth: ``BinDist`` of ``x`` with
    weights ``w`` onto ``n`` points from ``lo`` to ``up`` scaled by
    ``tot_mass``, the kernel at the ``2 n`` ordinates ``seq.int(0, span
    (up - lo))`` mirrored, ``fft(fft(y) * Conj(fft(kords)), inverse =
    TRUE)`` (the complex product unfused, as R's C99 multiplication), its
    real part over ``2 n`` floored at 0, ``approx``'d from ``seq.int(lo,
    up, n)`` onto ``seq.int(from, to, n_user)``. Returns ``(x, y)``."""
    if _rs_density_core is not None:
        r = _rs_density_core(
            np.ascontiguousarray(x, dtype=float),
            np.ascontiguousarray(w, dtype=float),
            float(tot_mass),
            float(lo),
            float(up),
            int(n),
            _KERNELS.index(kernel),
            float(bw),
            bool(old_coords),
            float(from_),
            float(to),
            int(n_user),
        )
        if r is not None:
            return r
    y = _bin_dist(x, w, lo, up, n) * tot_mass
    span = 2.0 if old_coords else (2 * n - 1) / (n - 1)
    kords = _seq_int_length_out(0.0, span * (up - lo), 2 * n)
    kords[n + 1 :] = -kords[n - 1 : 0 : -1]
    kords = _kernel_ords(kernel, kords, bw)
    fy = fft(y)
    fk = fft(kords)
    ar, ai = fy.real, fy.imag
    br, bi = fk.real, -fk.imag
    prod = np.empty(2 * n, dtype=complex)
    prod.real = ar * br - ai * bi
    prod.imag = ar * bi + ai * br
    conv = fft(prod, inverse=True).real[:n] / (2 * n)
    dens = np.where((conv > 0) | np.isnan(conv), conv, 0.0)
    xords = _seq_int_length_out(lo, up, n)
    xs = _seq_int_length_out(from_, to, n_user)
    return xs, approx(xords, dens, xs)["y"]


@dataclass
class Density:
    """The ``"density"`` list ``density.default`` returns: the grid ``x``,
    the estimate ``y`` there, the bandwidth ``bw``, the sample size ``n``,
    ``old_coords``, the deparsed ``call``, ``data_name`` and ``has_na``."""

    x: np.ndarray
    y: np.ndarray
    bw: float
    n: int
    old_coords: bool = False
    call: list[str] = field(default_factory=list)
    data_name: str = "x"
    has_na: bool = False

    def plot(self, **kwargs):
        """``plot.density``; see :func:`hea.plot.density.plot_density`."""
        from ..plot.density import plot_density

        return plot_density(self, **kwargs)

    def __repr__(self) -> str:
        """``print.density``: the call, the data's name and size, the
        bandwidth as ``formatC`` gives it, then ``summary`` of ``x`` and
        ``y``."""
        import polars as pl

        from .._rformat import r_formatC
        from .shape import summary

        table = summary(pl.DataFrame({"x": self.x, "y": self.y}))
        return (
            f"\nCall:\n\t{''.join(self.call)}\n\nData: {self.data_name} "
            f"({self.n} obs.);\tBandwidth 'bw' = {r_formatC([self.bw])[0]}\n\n"
            f"{table!r}"
        )


_MISSING = object()


def density(
    x,
    bw=_MISSING,
    adjust=1,
    kernel=_MISSING,
    weights=None,
    window=_MISSING,
    width=_MISSING,
    give_Rkern: bool = False,
    subdensity: bool = False,
    warnWbw=None,
    n=512,
    from_=None,
    to=None,
    cut=3,
    ext=4,
    old_coords: bool = False,
    na_rm=_MISSING,
    data_name: str | None = None,
):
    """``density.default``: the kernel density estimate of ``x`` on ``n``
    equally spaced points from ``from_`` to ``to`` (``cut`` bandwidths past
    the data by default). The weights (``1/nx`` each unless given) are
    binned linearly onto ``max(n, 512)`` points (the next power of two
    above 512) spanning ``ext`` bandwidths more on each side, convolved
    with the kernel by ``fft``, and interpolated back by ``approx``.

    ``bw`` is a number or a rule (``"nrd0"``, ``"nrd"``, ``"ucv"``,
    ``"bcv"``, ``"SJ"``, ``"SJ-ste"``, ``"SJ-dpi"``), multiplied by
    ``adjust``; ``kernel`` (or ``window``) partially matches one of
    ``"gaussian"``, ``"epanechnikov"``, ``"rectangular"``,
    ``"triangular"``, ``"biweight"``, ``"cosine"``, ``"optcosine"``.
    Missing values are dropped (``na_rm``, ``True`` by default as in
    hea's other summaries; R's default ``FALSE`` raises on them), and the
    call then records ``na.rm = TRUE``. ``data_name`` stands in for R's
    deparsed argument: a polars Series' name, else ``"x"``. Returns a :class:`Density`, or with ``give_Rkern``
    the kernel's canonical bandwidth ``sigma(K) R(K)``."""
    given = {}
    if kernel is not _MISSING:
        given["kernel"] = kernel
    if not (window is _MISSING) and kernel is _MISSING:
        kernel = window
    kernel = match_arg("gaussian" if kernel is _MISSING else kernel, _KERNELS)
    if give_Rkern:
        return _rkern(kernel)

    if data_name is None:
        data_name = getattr(x, "name", None) or "x"
    x = _as_numeric(x)
    N = x.size
    has_wts = weights is not None
    if has_wts:
        weights = _as_numeric(weights, logical=True)
        if weights.size != N:
            raise ValueError("'x' and 'weights' have unequal length")
    na_rm_given = na_rm is not _MISSING
    na_rm = bool(na_rm) if na_rm_given else True
    x_na = np.isnan(x)
    if x_na.any():
        if na_rm:
            x = x[~x_na]
            N = x.size
            if has_wts:
                true_d = _all_equal_one(r_sum(weights))
                weights = weights[~x_na]
                if true_d:
                    weights = weights / r_sum(weights)
        else:
            raise ValueError("'x' contains missing values")
    nx = N
    x_finite = np.isfinite(x)
    if not x_finite.all():
        x = x[x_finite]
        nx = x.size

    if not has_wts:
        weights = np.full(nx, 1 / nx) if nx else np.zeros(0)
        tot_mass = nx / N
    else:
        if not np.isfinite(weights).all():
            raise ValueError("'weights' must all be finite")
        if (weights < 0).any():
            raise ValueError("'weights' must not be negative")
        wsum = r_sum(weights)
        if not x_finite.all():
            weights = weights[x_finite]
            tot_mass = r_sum(weights) / wsum
        else:
            tot_mass = 1.0
        if not subdensity and not _all_equal_one(wsum):
            warnings.warn(
                "sum(weights) != 1  -- will not get true density", stacklevel=2
            )

    n_user = n
    n = max(n, 512)
    if n > 512:
        n = 2 ** math.ceil(math.log2(n))
    n = int(n)

    if bw is _MISSING and width is not _MISSING:
        if isinstance(width, str):
            bw = width
        else:
            bw = float(width) / _width_factor(kernel)
    if bw is _MISSING:
        bw = "nrd0"
    else:
        given["bw"] = bw
    if isinstance(bw, str):
        if nx < 2:
            raise ValueError(
                "need at least 2 points to select a bandwidth automatically"
            )
        if has_wts and (warnWbw if warnWbw is not None else r_var(weights) > 0):
            warnings.warn("Selecting bandwidth *not* using 'weights'", stacklevel=2)
        rule = bw.lower()
        if rule == "nrd0":
            bw = bw_nrd0(x)
        elif rule == "nrd":
            bw = bw_nrd(x)
        elif rule == "ucv":
            bw = bw_ucv(x)
        elif rule == "bcv":
            bw = bw_bcv(x)
        elif rule in ("sj", "sj-ste"):
            bw = bw_SJ(x, method="ste")
        elif rule == "sj-dpi":
            bw = bw_SJ(x, method="dpi")
        else:
            raise ValueError("unknown bandwidth rule")
    bw = float(bw)
    if not math.isfinite(bw):
        raise ValueError("non-finite 'bw'")
    bw = adjust * bw
    if bw <= 0:
        raise ValueError("'bw' is not positive.")

    if from_ is None:
        from_ = (float(x.min()) if nx else math.inf) - cut * bw
    else:
        given["from"] = from_
    if to is None:
        to = (float(x.max()) if nx else -math.inf) + cut * bw
    else:
        given["to"] = to
    if not math.isfinite(from_):
        raise ValueError("non-finite 'from'")
    if not math.isfinite(to):
        raise ValueError("non-finite 'to'")
    lo = from_ - ext * bw
    up = to + ext * bw
    xs, ys = _density_core(
        x,
        weights,
        tot_mass,
        lo,
        up,
        n,
        kernel,
        bw,
        old_coords,
        float(from_),
        float(to),
        math.ceil(n_user),
    )

    for name, val in (
        ("adjust", adjust),
        ("n", n_user),
        ("cut", cut),
        ("ext", ext),
    ):
        if val != {"adjust": 1, "n": 512, "cut": 3, "ext": 4}[name]:
            given[name] = val
    if has_wts:
        given["weights"] = _MISSING
    if old_coords:
        given["old.coords"] = True
    if na_rm and (na_rm_given or x_na.any()):
        given["na.rm"] = True
    order = [
        "bw",
        "adjust",
        "kernel",
        "weights",
        "n",
        "from",
        "to",
        "cut",
        "ext",
        "old.coords",
        "na.rm",
    ]
    args = [("x", data_name)] + [
        (k, "weights" if given[k] is _MISSING else r_deparse_scalar(given[k]))
        for k in order
        if k in given
    ]
    return Density(
        x=xs,
        y=ys,
        bw=bw,
        n=int(N),
        old_coords=bool(old_coords),
        call=r_dput_call("density.default", args),
        data_name=data_name,
        has_na=False,
    )

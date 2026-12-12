"""R's random number generator — a bit-exact port.

Reproduces R >= 3.6 defaults: ``RNGkind("Mersenne-Twister", normal.kind =
"Inversion", sample.kind = "Rejection")``. ``RMersenneTwister(seed)``
matches ``set.seed(seed)`` and then draws the identical stream R would,
so R results that depend on ``runif()`` / ``sample()`` can be pinned
bit-for-bit from Python.

Direct port of R's ``src/main/RNG.c`` and ``src/main/random.c``:

* ``RNG_Init`` — 50× LCG warm-up of the user seed, then 625 further LCG
  draws fill ``i_seed[0..624]``; ``FixupSeeds(initial=TRUE)`` overwrites
  ``i_seed[0]`` (the ``mti`` slot) with N=624 so the first draw
  regenerates the whole state.
* ``MT_genrand`` — MT19937 twist + R's tempering masks, scaled by the
  IEEE-754 nearest-double to 2⁻³². The twist here is vectorized over
  the 624-word block (tempering is a pure function of the stored word,
  so block-tempering equals R's per-draw tempering bit-for-bit).
* ``unif_rand`` — the MT output through R's ``fixup`` (keeps draws
  strictly inside (0, 1)).
* ``R_unif_index`` (``Sample_kind = REJECTION``) — ``bits =
  ceil(log2(dn))``, draw ``rbits(bits)`` until < dn.
* ``sample(n, k, replace=FALSE)`` — ``do_sample``'s shrinking-pool walk;
  ``replace=TRUE`` — one ``R_unif_index(n)`` per draw.

Index results are 0-based (R returns 1-based; callers adjust).

In-tree consumers: tp/ds/sos knot subsampling (``temp.seed(1)`` +
``sample()``, smooth.r:1286 via hea.formula), qq.gam's ``sample(U)``
randomization and k.check's permutation null (hea.models.gam), and
bam's ``compress.df`` / ``discrete.mf`` (``temp.seed(8547)``,
hea.models.bam).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from .._dispatch import rs as _rs_mod
from .._rpow import _r_pow_di
from .._rsort import revsort
from ._shared import _rfma, _rfma_vec

__all__ = ["RGenerator", "RMersenneTwister"]


def _make_impl(seed):
    """The compiled Rust MT (``hea._rs.RsMt``) for ``seed``, or ``None`` when the
    extension is unavailable / disabled — in which case the pure-Python stream
    runs. Both are bit-exact to R; the Rust path just skips the per-draw Python
    overhead in the rejection-sampling loops."""
    m = _rs_mod()
    return m.RsMt(int(seed)) if m is not None else None


# Period parameters (RNG.c:646-650).
_N = 624
_M = 397
_MATRIX_A = np.uint32(0x9908B0DF)
_UPPER = np.uint32(0x80000000)
_LOWER = np.uint32(0x7FFFFFFF)
# MT_genrand scale factor (RNG.c:722) — IEEE-754 nearest-double to 2^-32.
_INV_2P32 = 2.3283064365386963e-10
# fixup() boundary epsilon (RNG.c:86) — R's i2_32m1, a distinct constant
# (1/(2^32-1)-ish); only reachable when a tempered word is exactly 0.
_I2_32M1 = 2.328306437080797e-10
_EXPMAX = 1024 * 0.6931471805599453
_DBL_MAX = 1.7976931348623157e308
_INT_MAX = 2147483647  # C INT_MAX — rhyper's large-n threshold

_QN_A = (
    2509.0809287301226727,
    33430.575583588128105,
    67265.770927008700853,
    45921.953931549871457,
    13731.693765509461125,
    1971.5909503065514427,
    133.14166789178437745,
    3.387132872796366608,
)
_QN_B = (
    5226.495278852854561,
    28729.085735721942674,
    39307.89580009271061,
    21213.794301586595867,
    5394.1960214247511077,
    687.1870074920579083,
    42.313330701600911252,
    1.0,
)
_QN_C = (
    7.7454501427834140764e-4,
    0.0227238449892691845833,
    0.24178072517745061177,
    1.27045825245236838258,
    3.64784832476320460504,
    5.7694972214606914055,
    4.6303378461565452959,
    1.42343711074968357734,
)
_QN_D = (
    1.05075007164441684324e-9,
    5.475938084995344946e-4,
    0.0151986665636164571966,
    0.14810397642748007459,
    0.68976733498510000455,
    1.6763848301838038494,
    2.05319162663775882187,
    1.0,
)
_QN_E = (
    2.01033439929228813265e-7,
    2.71155556874348757815e-5,
    0.0012426609473880784386,
    0.026532189526576123093,
    0.29656057182850489123,
    1.7848265399172913358,
    5.4637849111641143699,
    6.6579046435011037772,
)
_QN_F = (
    2.04426310338993978564e-15,
    1.4215117583164458887e-7,
    1.8463183175100546818e-5,
    7.868691311456132591e-4,
    0.0148753612908506148525,
    0.13692988092273580531,
    0.59983220655588793769,
    1.0,
)


def _qn_horner(r, c, fma=_rfma):
    v = c[0]
    for k in c[1:]:
        v = fma(v, r, k)
    return v


def _qnorm5(p: float) -> float:
    """R's ``qnorm5(p, mu=0, sigma=1, lower_tail=TRUE, log_p=FALSE)``
    (nmath/qnorm.c), bit-exact: same AS-241 coefficients and Horner nesting R
    uses. Boundaries return ±Inf at 0/1 and NaN outside [0, 1] / for NaN."""
    if math.isnan(p):
        return math.nan
    if p <= 0.0:
        return -math.inf if p == 0.0 else math.nan
    if p >= 1.0:
        return math.inf if p == 1.0 else math.nan
    q = p - 0.5
    if abs(q) <= 0.425:
        r = _rfma(-q, q, 0.180625)
        return q * _qn_horner(r, _QN_A) / _qn_horner(r, _QN_B)
    r = (1.0 - p) if q > 0.0 else p
    r = math.sqrt(-math.log(r))
    if r <= 5.0:
        r += -1.6
        val = _qn_horner(r, _QN_C) / _qn_horner(r, _QN_D)
    else:
        r += -5.0
        val = _qn_horner(r, _QN_E) / _qn_horner(r, _QN_F)
    return -val if q < 0.0 else val


def _qnorm5_vec(p: np.ndarray) -> np.ndarray:
    """Vectorized :func:`_qnorm5` for ``p`` strictly in (0, 1) — the only range
    the Inversion deviates feed it. Bit-identical to the scalar version
    elementwise (same AS-241 coefficients, Horner nesting, and op order;
    ``_qn_horner`` is array-polymorphic). Both tail branches are evaluated and
    selected with ``np.where``; for any ``p`` in (0, 1) all three branches are
    finite (``min(p, 1-p)`` in (0, 0.5] ⇒ ``sqrt(-log)`` is real), so no NaNs
    leak through the discarded lanes."""
    p = np.asarray(p, dtype=float)
    q = p - 0.5
    rc = _rfma_vec(-q, q, 0.180625)
    val_c = q * _qn_horner(rc, _QN_A, _rfma_vec) / _qn_horner(rc, _QN_B, _rfma_vec)
    rt = np.sqrt(-np.log(np.where(q > 0.0, 1.0 - p, p)))
    rn = rt - 1.6
    rf = rt - 5.0
    val_t = np.where(
        rt <= 5.0,
        _qn_horner(rn, _QN_C, _rfma_vec) / _qn_horner(rn, _QN_D, _rfma_vec),
        _qn_horner(rf, _QN_E, _rfma_vec) / _qn_horner(rf, _QN_F, _rfma_vec),
    )
    val_t = np.where(q < 0.0, -val_t, val_t)
    return np.where(np.abs(q) <= 0.425, val_c, val_t)


def _beta_vw(AA: float, u1: float, beta: float) -> tuple[float, float]:
    """Cheng's ``v`` / ``w`` step shared by rbeta's BB and BC branches
    (rbeta.c ``v_w_from__u1_bet``), with R's overflow guard."""
    v = beta * math.log(u1 / (1.0 - u1))
    if v <= _EXPMAX:
        w = AA * math.exp(v)
        if not math.isfinite(w):
            w = _DBL_MAX
    else:
        w = _DBL_MAX
    return v, w


def _revsort(a: np.ndarray, ib: np.ndarray) -> None:
    """R's ``revsort`` (sort.c) on arrays, in place: heapsort ``a`` into
    descending order and ``ib`` alongside, in R's (non-stable) tie order, so
    weighted ``sample`` is bit-exact."""
    al = [float(v) for v in a]
    bl = [int(v) for v in ib]
    revsort(al, bl)
    a[:] = al
    ib[:] = bl


def _mroot_chol(V: np.ndarray) -> np.ndarray:
    """mgcv's ``mroot(V, rank = ncol(V), method = "chol")``: R's
    ``chol(V, pivot = TRUE, tol = 0)`` (:func:`hea._rlinalg.r_chol`) with the
    block past its rank zeroed, its columns put back in the original order
    (``L[, order(attr(L, "pivot"))]``) and transposed, so ``R R' = V``.
    ``V`` must be symmetric to ``all.equal``."""
    from .._rlinalg import r_chol
    from .._rsum import r_all_equal

    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.shape[0] != V.shape[1]:
        raise ValueError("V must be a square matrix")
    if not r_all_equal(V, V.T):
        raise ValueError("Supplied matrix not symmetric")
    L, piv, r = r_chol(V, pivot=True, tol=0.0)
    p = L.shape[1]
    if r < p:
        L[r:p, r:p] = 0.0
    L = L[:, np.argsort(piv, kind="stable")]
    return np.ascontiguousarray(L[:p, :].T)


_M_LN_SQRT_2PI = 0.918938533204672741780329736406

_AFC_AL = (
    0.0,
    0.0,
    0.69314718055994530941723212145817,
    1.79175946922805500081247735838070,
    3.17805383034794561964694160129705,
    4.78749174278204599424770093452324,
    6.57925121201010099506017829290394,
    8.52516136106541430016553103634712,
)


def _afc(i: int) -> float:
    """``afc(i) = ln(i!)`` (rhyper.c) — table lookup for i <= 7, else Stirling,
    whose leading ``(di + 0.5) * log(di) - di`` R's build fuses."""
    if i <= 7:
        return _AFC_AL[i]
    di = float(i)
    i2 = di * di
    return (
        _rfma(di + 0.5, math.log(di), -di)
        + _M_LN_SQRT_2PI
        + (0.0833333333333333 - 0.00277777777777778 / i2) / di
    )


def _h2pe_bounds(ix: int, m: int, n1: int, n2: int, k: int) -> tuple[float, float]:
    """rhyper.c's H2PE squeeze for candidate ``ix``: the upper bound ``ub``
    on ``log f(ix)/f(m)`` and the lower bound it is tested against after.
    R's arm64 build fuses each ``a * b + c`` below."""
    deltal = 0.0078
    deltau = 0.0034
    y = float(ix)
    y1 = y + 1.0
    ym = y - m
    yn = n1 - y + 1.0
    yk = k - y + 1.0
    nk = n2 - k + y1
    r = -ym / y1
    sq = ym / yn
    t = ym / yk
    e = -ym / nk
    g = yn * yk / (y1 * nk) - 1.0
    dg = 1.0 + g if g < 0.0 else 1.0
    gu = g * _rfma(g, -0.5 + g / 3.0, 1.0)
    gl = gu - 0.25 * (g * g * g * g) / dg
    xm = m + 0.5
    xn = n1 - m + 0.5
    xk = k - m + 0.5
    nm = n2 - k + xm
    ub = _rfma(y, gu, -(m * gl)) + deltau
    ub = _rfma(xm * r, _rfma(r, -0.5 + r / 3.0, 1.0), ub)
    ub = _rfma(xn * sq, _rfma(sq, -0.5 + sq / 3.0, 1.0), ub)
    ub = _rfma(xk * t, _rfma(t, -0.5 + t / 3.0, 1.0), ub)
    ub = _rfma(nm * e, _rfma(e, -0.5 + e / 3.0, 1.0), ub)
    dr = xm * (r * r * r * r)
    if r < 0.0:
        dr /= 1.0 + r
    ds = xn * (sq * sq * sq * sq)
    if sq < 0.0:
        ds /= 1.0 + sq
    dt = xk * (t * t * t * t)
    if t < 0.0:
        dt /= 1.0 + t
    de = nm * (e * e * e * e)
    if e < 0.0:
        de /= 1.0 + e
    lb = _rfma(y + m, gl - gu, _rfma(dr + ds + dt + de, -0.25, ub)) - deltal
    return ub, lb


class RMersenneTwister:
    """R's default RNG after ``set.seed(seed)``, bit-exact and
    platform-independent."""

    # rgamma.c's q1..q7 (q0 = sum q_k a^-k) and a1..a7 (q = q0 + t²/2 sum a_k v^k).
    _GA_Q = (
        0.04166669,
        0.02083148,
        0.00801191,
        0.00144121,
        -7.388e-5,
        2.4511e-4,
        2.424e-4,
    )
    _GA_A = (
        0.3333333,
        -0.250003,
        0.2000062,
        -0.1662921,
        0.1423657,
        -0.1367177,
        0.1233795,
    )

    __slots__ = ("_buf", "_impl", "_mt", "_pos")

    def __init__(self, seed: int, *, force_py: bool = False):
        self._impl = None
        self.set_seed(seed, force_py=force_py)

    def set_seed(self, seed: int, *, force_py: bool = False) -> None:
        """R's ``set.seed(seed)`` (Mersenne-Twister kind).

        When the Rust extension is present (and ``force_py`` is False) the whole
        stream — uniforms, normals, and every ``r*`` sampler — runs natively via
        ``self._impl`` (an ``hea._rs.RsMt``). Otherwise the pure-Python state set
        up below is used; it is the bit-exact reference and fallback. The Python
        methods that aren't individually ported (weighted ``sample_prob``,
        ``rmvn``) still work in either mode because they consume the stream only
        through the delegating primitives. ``force_py=True`` pins the pure-Python
        path (used by the 3-way Rust/Python/R parity gate)."""
        self._impl = None if force_py else _make_impl(seed)
        if self._impl is not None:
            return
        s = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            s = (69069 * s + 1) & 0xFFFFFFFF
        fills = np.empty(625, dtype=np.uint32)
        for j in range(625):
            s = (69069 * s + 1) & 0xFFFFFFFF
            fills[j] = s
        self._mt = fills[1:].copy()
        self._buf = np.empty(0)
        self._pos = 0

    def _refill(self) -> None:
        mt = self._mt
        y = (mt[: _N - 1] & _UPPER) | (mt[1:] & _LOWER)
        mag = np.where((y & np.uint32(1)) != 0, _MATRIX_A, np.uint32(0))
        yshift = (y >> np.uint32(1)) ^ mag
        new = np.empty(_N, dtype=np.uint32)
        new[: _N - _M] = mt[_M:] ^ yshift[: _N - _M]
        new[_N - _M : 2 * (_N - _M)] = new[: _N - _M] ^ yshift[_N - _M : 2 * (_N - _M)]
        new[2 * (_N - _M) : _N - 1] = new[_N - _M : _M - 1] ^ yshift[2 * (_N - _M) :]
        y_last = (mt[_N - 1] & _UPPER) | (new[0] & _LOWER)
        mag_last = _MATRIX_A if (int(y_last) & 1) else np.uint32(0)
        new[_N - 1] = new[_M - 1] ^ (y_last >> np.uint32(1)) ^ mag_last
        self._mt = new
        # Tempering (RNG.c:716-719) + fixup to the open interval (0, 1).
        t = new.copy()
        t ^= t >> np.uint32(11)
        t ^= (t << np.uint32(7)) & np.uint32(0x9D2C5680)
        t ^= (t << np.uint32(15)) & np.uint32(0xEFC60000)
        t ^= t >> np.uint32(18)
        u = t.astype(np.float64) * _INV_2P32
        u = np.where(u <= 0.0, 0.5 * _I2_32M1, u)
        u = np.where(1.0 - u <= 0.0, 1.0 - 0.5 * _I2_32M1, u)
        self._buf = u
        self._pos = 0

    def unif_rand(self, n: int | None = None):
        """R's ``runif`` stream: one draw (``n=None``) or a length-``n``
        array — consuming the identical sequence either way."""
        if self._impl is not None:
            return (
                self._impl.unif_rand() if n is None else self._impl.unif_rand_n(int(n))
            )
        if n is None:
            if self._pos >= self._buf.size:
                self._refill()
            v = float(self._buf[self._pos])
            self._pos += 1
            return v
        n = int(n)
        out = np.empty(n)
        filled = 0
        while filled < n:
            if self._pos >= self._buf.size:
                self._refill()
            take = min(n - filled, self._buf.size - self._pos)
            out[filled : filled + take] = self._buf[self._pos : self._pos + take]
            self._pos += take
            filled += take
        return out

    def norm_rand(self) -> float:
        """R's ``norm_rand`` with ``normal.kind = "Inversion"`` (R's default).

        One standard normal = ``qnorm`` of two combined uniforms for 53-bit
        precision (``snorm.c`` INVERSION case): ``u = floor(2^27·u1) + u2``,
        return ``qnorm(u / 2^27)``. So each normal consumes **two**
        ``unif_rand`` draws. The MT uniforms are bit-exact to R, and ``qnorm``
        here is a bit-exact port of R's ``qnorm5`` (AS-241, see ``_qnorm5``),
        so each normal is 0-ulp to ``set.seed(); rnorm()``.
        """
        if self._impl is not None:
            return self._impl.norm_rand()
        big = 134217728.0  # 2^27
        u1 = self.unif_rand()
        u1 = float(int(big * u1)) + self.unif_rand()
        return _qnorm5(u1 / big)

    def _norm_rand_n(self, n: int) -> np.ndarray:
        """``n`` standard normals: ``norm_rand`` repeated, vectorized. The 2n
        Inversion uniforms are drawn in one batch (the stream of 2n scalar
        draws) and run through ``_qnorm5_vec``."""
        if self._impl is not None:
            return np.asarray(self._impl.rnorm_n(int(n)))
        big = 134217728.0  # 2^27
        u = self.unif_rand(2 * int(n))
        comb = np.floor(big * u[0::2]) + u[1::2]
        return _qnorm5_vec(comb / big)

    def rnorm(self, n: int | None = None, mean=0.0, sd=1.0):
        """R's ``rnorm(n, mean, sd)`` on R's MT stream (Inversion normals).

        Per element, nmath's ``rnorm``: NaN for a NaN ``mean`` or a non-finite
        or negative ``sd``; ``mean`` itself, drawing nothing, when ``sd`` is 0
        or ``mean`` is infinite; otherwise ``mean + sd*norm_rand()``, fused
        as R's arm64 build computes it. ``mean`` and ``sd`` recycle to ``n``.
        ``n=None`` returns one draw. Use this (not numpy / ``hea.R.rnorm``)
        whenever the draws must line up with R's ``set.seed(); rnorm()``.
        """
        if n is None:
            return float(self.rnorm(1, mean, sd)[0])
        n = int(n)
        if n == 0:
            return np.zeros(0)
        if np.ndim(mean) == 0 and np.ndim(sd) == 0 and mean == 0.0 and sd == 1.0:
            return self._norm_rand_n(n)
        mu = np.asarray(mean, dtype=float).ravel()
        sigma = np.asarray(sd, dtype=float).ravel()
        if mu.size == 0 or sigma.size == 0:
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
            return np.full(n, np.nan)
        mu = np.resize(mu, n)
        sigma = np.resize(sigma, n)
        nan = np.isnan(mu) | ~np.isfinite(sigma) | (sigma < 0.0)
        draw = ~nan & (sigma != 0.0) & np.isfinite(mu)
        out = np.where(nan, np.nan, mu)
        out[draw] = _rfma_vec(sigma[draw], self._norm_rand_n(int(draw.sum())), mu[draw])
        if nan.any():
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
        return out

    def runif(self, n: int | None = None, a=0.0, b=1.0):
        """R's ``runif(n, a, b)`` on R's MT stream.

        Per element, nmath's ``runif``: NaN for a non-finite bound or
        ``b < a``; ``a`` itself, drawing nothing, when ``a == b``; otherwise
        ``a + (b - a)*u``, fused as R's arm64 build computes it. ``a`` and
        ``b`` recycle to ``n``; ``n=None`` returns one draw.
        """
        if n is None:
            return float(self.runif(1, a, b)[0])
        n = int(n)
        if n == 0:
            return np.zeros(0)
        lo = np.asarray(a, dtype=float).ravel()
        hi = np.asarray(b, dtype=float).ravel()
        if lo.size == 0 or hi.size == 0:
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
            return np.full(n, np.nan)
        lo = np.resize(lo, n)
        hi = np.resize(hi, n)
        nan = ~np.isfinite(lo) | ~np.isfinite(hi) | (hi < lo)
        draw = ~nan & (lo != hi)
        out = np.where(nan, np.nan, lo)
        if draw.any():
            u = np.asarray(self.unif_rand(int(draw.sum())), dtype=float)
            out[draw] = _rfma_vec(hi[draw] - lo[draw], u, lo[draw])
        if nan.any():
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
        return out

    def _rbits(self, bits: int) -> int:
        # rbits (RNG.c:875-885): 16 bits per unif_rand draw.
        v = 0
        nb = 0
        while nb <= bits:
            v1 = int(np.floor(self.unif_rand() * 65536.0))
            v = 65536 * v + v1
            nb += 16
        return v & ((1 << bits) - 1)

    def unif_index(self, dn: int) -> int:
        """``R_unif_index(dn)``, ``Sample_kind = REJECTION`` — an integer
        in [0, dn). R computes ``bits = ceil(log2(dn))`` in C-double
        arithmetic; kept literally for fidelity."""
        if self._impl is not None:
            return self._impl.unif_index(int(dn))
        if dn <= 0:
            return 0
        bits = int(np.ceil(np.log2(dn)))
        while True:
            dv = self._rbits(bits)
            if dv < dn:
                return dv

    def sample_int(self, n: int, k: int, replace: bool = False) -> np.ndarray:
        """R's ``sample(1:n, k, replace=)`` as 0-based indices.

        Without replacement: ``do_sample``'s shrinking-pool walk
        (src/main/random.c). With replacement: independent
        ``R_unif_index(n)`` per draw."""
        if self._impl is not None:
            return self._impl.sample_int(int(n), int(k), bool(replace))
        if replace:
            out = np.empty(k, dtype=np.int64)
            for i in range(k):
                out[i] = self.unif_index(n)
            return out
        if k < 0 or k > n:
            raise ValueError(f"k={k} not in [0, n={n}]")
        pool = np.arange(n, dtype=np.int64)
        out = np.empty(k, dtype=np.int64)
        m = n
        for i in range(k):
            j = self.unif_index(m)
            out[i] = pool[j]
            m -= 1
            pool[j] = pool[m]
        return out

    def sample_no_replace(self, n: int, k: int) -> np.ndarray:
        return self.sample_int(n, k)

    def sample_replace(self, n: int, k: int) -> np.ndarray:
        return self.sample_int(n, k, replace=True)

    def permute(self, x: np.ndarray) -> np.ndarray:
        """R's ``sample(x)`` — a full permutation of ``x``."""
        x = np.asarray(x)
        return x[self.sample_int(len(x), len(x))]

    _EXP_Q = (
        0.6931471805599453,
        0.9333736875190459,
        0.9888777961838675,
        0.9984959252914960040,
        0.9998292811061389,
        0.9999833164100727,
        0.9999985691438767,
        0.9999998906925558,
        0.9999999924734159,
        0.9999999995283275,
        0.9999999999728814,
        0.9999999999985598,
        0.9999999999999289,
        0.9999999999999968,
        0.9999999999999999,
        1.0000000000000000,
    )

    def exp_rand(self) -> float:
        """R's ``exp_rand`` (standard exponential) — sexp.c (Ahrens-Dieter)."""
        if self._impl is not None:
            return self._impl.exp_rand()
        q = self._EXP_Q
        a = 0.0
        u = self.unif_rand()
        while u <= 0.0 or u >= 1.0:
            u = self.unif_rand()
        while True:
            u += u
            if u > 1.0:
                break
            a += q[0]
        u -= 1.0
        if u <= q[0]:
            return a + u
        i = 0
        ustar = self.unif_rand()
        umin = ustar
        while True:
            ustar = self.unif_rand()
            umin = min(umin, ustar)
            i += 1
            if u <= q[i]:
                break
        return _rfma(umin, q[0], a)

    def rpois(self, mu: float) -> float:
        """R's ``rpois(mu)`` — rpois.c: the inversion table for ``mu < 10``
        (redrawing past ``pp[35]``), Ahrens & Dieter's PD otherwise. R's
        persistent table and parameters hold values a fresh call recomputes
        identically, so they are recomputed."""
        if self._impl is not None:
            return self._impl.rpois(float(mu))
        if not math.isfinite(mu) or mu < 0.0:
            return math.nan
        if mu <= 0.0:
            return 0.0
        if mu < 10.0:
            p0 = math.exp(-mu)
            while True:
                u = self.unif_rand()
                if u <= p0:
                    return 0.0
                p = q = p0
                for k in range(1, 36):
                    p *= mu / k
                    q += p
                    if u <= q:
                        return float(k)
        M_1_SQRT_2PI = 0.398942280401432677939946059934
        a0, a1, a2, a3 = -0.5, 0.3333333, -0.2500068, 0.2000118
        a4, a5, a6, a7 = -0.1661269, 0.1421878, -0.1384794, 0.1250060
        fact = (1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0)
        one_7, one_12, one_24 = (
            0.1428571428571428571,
            0.0833333333333333333,
            0.0416666666666666667,
        )
        s = math.sqrt(mu)
        d = 6.0 * mu * mu
        big_l = math.floor(mu - 1.1484)
        omega = M_1_SQRT_2PI / s
        b1 = one_24 / mu
        b2 = 0.3 * b1 * b1
        c3 = one_7 * b1 * b2
        c2 = _rfma(-15.0, c3, b2)
        c1 = _rfma(45.0, c3, _rfma(-6.0, b2, b1))
        c0 = _rfma(-15.0, c3, _rfma(3.0, b2, 1.0 - b1))
        c = 0.1069 / mu

        def step_f(pois, fk, difmuk):
            if pois < 10:
                px = -mu
                py = math.pow(mu, pois) / fact[int(pois)]
            else:
                del_ = one_12 / fk
                del_ *= _rfma(-4.8 * del_, del_, 1.0)
                v = difmuk / fk
                if abs(v) <= 0.25:
                    poly = _rfma(_rfma(_rfma(_rfma(a7, v, a6), v, a5), v, a4), v, a3)
                    poly = _rfma(_rfma(_rfma(poly, v, a2), v, a1), v, a0)
                    px = _rfma(fk * v * v, poly, -del_)
                else:
                    px = _rfma(fk, math.log(1.0 + v), -difmuk) - del_
                py = M_1_SQRT_2PI / math.sqrt(fk)
            x = (0.5 - difmuk) / s
            x *= x
            fx = -0.5 * x
            fy = omega * _rfma(_rfma(_rfma(c3, x, c2), x, c1), x, c0)
            return px, py, fx, fy

        g = _rfma(s, self.norm_rand(), mu)
        if g >= 0.0:
            pois = math.floor(g)
            if pois >= big_l:
                return float(pois)
            fk = float(pois)
            difmuk = mu - fk
            u = self.unif_rand()
            if d * u >= difmuk * difmuk * difmuk:
                return float(pois)
            px, py, fx, fy = step_f(pois, fk, difmuk)
            if _rfma(-u, fy, fy) <= py * math.exp(px - fx):
                return float(pois)
        while True:
            e = self.exp_rand()
            u = _rfma(2.0, self.unif_rand(), -1.0)
            t = 1.8 + (abs(e) if u >= 0.0 else -abs(e))
            if t > -0.6744:
                pois = math.floor(_rfma(s, t, mu))
                fk = float(pois)
                difmuk = mu - fk
                px, py, fx, fy = step_f(pois, fk, difmuk)
                if c * abs(u) <= _rfma(py, math.exp(px + e), -(fy * math.exp(fx + e))):
                    return float(pois)

    def rbinom(self, size: float, prob: float) -> float:
        """R's ``rbinom(size, prob)`` — rbinom.c: inversion for
        ``size·min(p, 1-p) < 30``, BTPE rejection otherwise. A non-integer
        ``size`` is NaN, as in R."""
        if self._impl is not None:
            return self._impl.rbinom(float(size), float(prob))
        if not math.isfinite(size):
            return math.nan
        rn = float(np.rint(size))
        if rn != size or not math.isfinite(prob) or rn < 0.0 or not 0.0 <= prob <= 1.0:
            return math.nan
        if rn == 0.0 or prob == 0.0:
            return 0.0
        if prob == 1.0:
            return rn
        if rn >= 2147483647.0:
            from .distributions import qbinom

            u = self.unif_rand()
            return float(qbinom(u, rn, prob, lower_tail=False))
        n = int(rn)

        def finis(ix):
            return float(n - ix if prob > 0.5 else ix)

        p = min(prob, 1.0 - prob)
        q = 1.0 - p
        np_ = n * p
        r = p / q
        g = r * (n + 1)
        if np_ < 30.0:
            qn = _r_pow_di(q, n)
            while True:
                ix = 0
                f = qn
                u = self.unif_rand()
                while True:
                    if u < f:
                        return finis(ix)
                    if ix > 110:
                        break
                    u -= f
                    ix += 1
                    f *= g / ix - r
        ffm = np_ + p
        m = int(ffm)
        fm = float(m)
        npq = np_ * q
        p1 = int(_rfma(math.sqrt(npq), 2.195, -4.6 * q)) + 0.5
        xm = fm + 0.5
        xl = xm - p1
        xr = xm + p1
        c = 0.134 + 20.5 / (15.3 + fm)
        al = (ffm - xl) / _rfma(-xl, p, ffm)
        xll = al * _rfma(al, 0.5, 1.0)
        al = (xr - ffm) / (xr * q)
        xlr = al * _rfma(al, 0.5, 1.0)
        p2 = p1 * (1.0 + c + c)
        p3 = p2 + c / xll
        p4 = p3 + c / xlr
        while True:
            u = self.unif_rand() * p4
            v = self.unif_rand()
            if u <= p1:  # triangular region
                return finis(int(_rfma(-p1, v, xm) + u))
            if u <= p2:  # parallelogram region
                x = xl + (u - p1) / c
                v = _rfma(v, c, 1.0) - abs(xm - x) / p1
                if v > 1.0 or v <= 0.0:
                    continue
                ix = int(x)
            elif u > p3:  # right tail
                ix = int(xr - math.log(v) / xlr)
                if ix > n:
                    continue
                v = v * (u - p3) * xlr
            else:  # left tail
                ix = int(xl + math.log(v) / xll)
                if ix < 0:
                    continue
                v = v * (u - p2) * xll
            k = abs(ix - m)
            if k <= 20 or k >= npq / 2 - 1:  # explicit evaluation
                f = 1.0
                if m < ix:
                    for i in range(m + 1, ix + 1):
                        f *= g / i - r
                elif m != ix:
                    for i in range(ix + 1, m + 1):
                        f /= g / i - r
                if v <= f:
                    return finis(ix)
            else:  # squeeze with bounds on log(f(x))
                amaxp = (k / npq) * (
                    _rfma(k, k / 3.0 + 0.625, 0.1666666666666) / npq + 0.5
                )
                ynorm = -k * k / (2.0 * npq)
                alv = math.log(v)
                if alv < ynorm - amaxp:
                    return finis(ix)
                if alv <= ynorm + amaxp:  # Stirling's formula
                    x1 = ix + 1.0
                    f1 = fm + 1.0
                    z = n + 1 - fm
                    w = n - ix + 1.0
                    z2 = z * z
                    x2 = x1 * x1
                    f2 = f1 * f1
                    w2 = w * w
                    head = _rfma(
                        float(ix - m),
                        math.log(w * p / (x1 * q)),
                        _rfma(xm, math.log(f1 / x1), (n - m + 0.5) * math.log(z / w)),
                    )
                    bound = (
                        head
                        + (
                            13860.0
                            - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2
                        )
                        / f1
                        / 166320.0
                        + (
                            13860.0
                            - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2
                        )
                        / z
                        / 166320.0
                        + (
                            13860.0
                            - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2
                        )
                        / x1
                        / 166320.0
                        + (
                            13860.0
                            - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2
                        )
                        / w
                        / 166320.0
                    )
                    if alv <= bound:
                        return finis(ix)

    def rgamma(self, shape: float, scale: float = 1.0) -> float:
        """R's ``rgamma(shape, scale=)`` — rgamma.c (GD for a>=1, GS for a<1)."""
        if self._impl is not None:
            return self._impl.rgamma(float(shape), float(scale))
        a = float(shape)
        if a < 1.0:  # GS algorithm
            if a == 0.0:
                return 0.0
            e1 = 0.36787944117144232159  # exp(-1)
            e = _rfma(e1, a, 1.0)
            while True:
                p = e * self.unif_rand()
                if p >= 1.0:
                    x = -math.log((e - p) / a)
                    if self.exp_rand() >= (1.0 - a) * math.log(x):
                        break
                else:
                    x = math.exp(math.log(p) / a)
                    if self.exp_rand() >= x:
                        break
            return scale * x
        sqrt32 = 5.656854
        s2 = a - 0.5
        s = math.sqrt(s2)
        d = _rfma(-12.0, s, sqrt32)
        t = self.norm_rand()
        x = _rfma(0.5, t, s)
        ret = x * x
        if t >= 0.0:
            return scale * ret
        u = self.unif_rand()
        if d * u <= t * t * t:
            return scale * ret
        r = 1.0 / a
        q = self._GA_Q
        q0 = _qn_horner(r, q[::-1]) * r
        if a <= 3.686:
            b = _rfma(0.178, s2, 0.463 + s)
            si = 1.235
            c = _rfma(0.16, s, 0.195 / s - 0.079)
        elif a <= 13.022:
            b = _rfma(0.0076, s2, 1.654)
            si = 1.68 / s + 0.275
            c = 0.062 / s + 0.024
        else:
            b = 1.77
            si = 0.75
            c = 0.1515 / s
        aa = self._GA_A
        if x > 0.0:
            v = t / (s + s)
            if abs(v) <= 0.25:
                qq = _rfma(0.5 * t * t * _qn_horner(v, aa[::-1]), v, q0)
            else:
                qq = _rfma(
                    s2 + s2, math.log(1.0 + v), _rfma(0.25 * t, t, _rfma(-s, t, q0))
                )
            if math.log(1.0 - u) <= qq:
                return scale * ret
        while True:
            e = self.exp_rand()
            u = 2.0 * self.unif_rand() - 1.0
            t = _rfma(-si, e, b) if u < 0.0 else _rfma(si, e, b)
            if t >= -0.71874483771719:
                v = t / (s + s)
                if abs(v) <= 0.25:
                    qq = _rfma(0.5 * t * t * _qn_horner(v, aa[::-1]), v, q0)
                else:
                    qq = _rfma(
                        s2 + s2, math.log(1.0 + v), _rfma(0.25 * t, t, _rfma(-s, t, q0))
                    )
                if qq > 0.0:
                    w = math.expm1(qq)
                    if c * abs(u) <= w * math.exp(_rfma(-(0.5 * t), t, e)):
                        break
        x = _rfma(0.5, t, s)
        return scale * x * x

    def rnbinom(self, size: float, mu: float) -> float:
        """R's ``rnbinom(size, mu=)`` — a Poisson-Gamma mixture
        ``rpois(rgamma(size, scale=mu/size))`` (rnbinom.c)."""
        if self._impl is not None:
            return self._impl.rnbinom(float(size), float(mu))
        if mu <= 0.0:
            return 0.0
        return self.rpois(self.rgamma(size, scale=mu / size))

    def rchisq(self, df: float, ncp: float = 0.0) -> float:
        """R's ``rchisq(df, ncp=0)`` — central ``rgamma(df/2, 2)``; noncentral
        ``rnchisq`` = ``rpois(ncp/2)`` → ``rchisq(2·that)`` + ``rgamma(df/2, 2)``
        (rchisq.c / rnchisq.c)."""
        if self._impl is not None:
            return self._impl.rchisq(float(df), float(ncp))
        if ncp == 0.0:
            return 0.0 if df == 0.0 else self.rgamma(df / 2.0, scale=2.0)
        r = self.rpois(ncp / 2.0)
        out = self.rgamma(r, scale=2.0) if r > 0.0 else 0.0  # rchisq(2r)=rgamma(r,2)
        if df > 0.0:
            out += self.rgamma(df / 2.0, scale=2.0)
        return out

    def rt(self, df: float) -> float:
        """R's central ``rt(df)`` = ``norm_rand() / sqrt(rchisq(df)/df)`` (rt.c).
        Noncentral t is block-ordered at the vector level (see distributions)."""
        if self._impl is not None:
            return self._impl.rt(float(df))
        if not math.isfinite(df):
            return self.norm_rand()
        return self.norm_rand() / math.sqrt(self.rchisq(df) / df)

    def rf(self, df1: float, df2: float) -> float:
        """R's central ``rf(df1, df2)`` = ``(rchisq(df1)/df1)/(rchisq(df2)/df2)``
        (rf.c). Noncentral F is block-ordered at the vector level."""
        if self._impl is not None:
            return self._impl.rf(float(df1), float(df2))
        v1 = self.rchisq(df1) / df1 if math.isfinite(df1) else 1.0
        v2 = self.rchisq(df2) / df2 if math.isfinite(df2) else 1.0
        return v1 / v2

    def rbeta(self, aa: float, bb: float) -> float:
        """R's ``rbeta(aa, bb)`` — rbeta.c, Cheng's BB (``min > 1``) and BC
        (``min <= 1``) algorithms on R's uniform stream."""
        if self._impl is not None:
            return self._impl.rbeta(float(aa), float(bb))
        if math.isnan(aa) or math.isnan(bb) or aa < 0.0 or bb < 0.0:
            return math.nan
        if not math.isfinite(aa) and not math.isfinite(bb):
            return 0.5
        if aa == 0.0 and bb == 0.0:
            return 0.0 if self.unif_rand() < 0.5 else 1.0
        if not math.isfinite(aa) or bb == 0.0:
            return 1.0
        if not math.isfinite(bb) or aa == 0.0:
            return 0.0
        a = min(aa, bb)
        b = max(aa, bb)
        alpha = a + b
        if a <= 1.0:  # Algorithm BC
            beta = 1.0 / a
            delta = 1.0 + b - a
            k1 = delta * _rfma(a, 0.0416667, 0.0138889) / _rfma(b, beta, -0.777778)
            k2 = _rfma(0.5 + 0.25 / delta, a, 0.25)
            while True:
                u1 = self.unif_rand()
                u2 = self.unif_rand()
                if u1 < 0.5:
                    y = u1 * u2
                    z = u1 * y
                    if _rfma(0.25, u2, z) - y >= k1:
                        continue
                else:
                    z = u1 * u1 * u2
                    if z <= 0.25:
                        v, w = _beta_vw(b, u1, beta)
                        break
                    if z >= k2:
                        continue
                v, w = _beta_vw(b, u1, beta)
                if _rfma(alpha, math.log(alpha / (a + w)) + v, -1.3862944) >= math.log(
                    z
                ):
                    break
            return a / (a + w) if aa == a else w / (a + w)
        # Algorithm BB
        beta = math.sqrt((alpha - 2.0) / _rfma(2.0 * a, b, -alpha))
        gamma = a + 1.0 / beta
        while True:
            u1 = self.unif_rand()
            u2 = self.unif_rand()
            v, w = _beta_vw(a, u1, beta)
            z = u1 * u1 * u2
            r = _rfma(gamma, v, -1.3862944)
            s = a + r - w
            if s + 2.609438 >= 5.0 * z:
                break
            t = math.log(z)
            if s > t:
                break
            if _rfma(alpha, math.log(alpha / (b + w)), r) >= t:
                break
        return b / (b + w) if aa != a else w / (b + w)

    def rnbinom_prob(self, size: float, prob: float) -> float:
        """R's ``rnbinom(size, prob)`` — Poisson-Gamma mixture
        ``rpois(rgamma(size, (1-prob)/prob))`` (rnbinom.c). The mu-parameterised
        variant is :meth:`rnbinom`."""
        if (
            not math.isfinite(prob)
            or math.isnan(size)
            or size <= 0.0
            or prob <= 0.0
            or prob > 1.0
        ):
            return math.nan
        if not math.isfinite(size):
            size = _DBL_MAX / 2.0
        if prob == 1.0:
            return 0.0
        return self.rpois(self.rgamma(size, scale=(1.0 - prob) / prob))

    def rsignrank(self, n: float) -> float:
        """R's ``rsignrank(nn)`` — one Wilcoxon signed-rank variate,
        ``sum_{i=1}^{n} i * floor(unif_rand() + 0.5)`` (signrank.c)."""
        if math.isnan(n):
            return n
        n = float(np.rint(n))
        if n < 0.0:
            return math.nan
        if n == 0.0:
            return 0.0
        r = 0.0
        for i in range(1, int(n) + 1):
            r += i * math.floor(self.unif_rand() + 0.5)
        return r

    def rwilcox(self, m: float, n: float) -> float:
        """R's ``rwilcox(m, n)`` — one Wilcoxon rank-sum variate via a partial
        Fisher-Yates draw of ``n`` ranks from ``0..m+n-1`` (wilcox.c)."""
        if math.isnan(m) or math.isnan(n):
            return m + n
        m = float(np.rint(m))
        n = float(np.rint(n))
        if m < 0.0 or n < 0.0:
            return math.nan
        if m == 0.0 or n == 0.0:
            return 0.0
        r = 0.0
        k = int(m + n)
        x = list(range(k))
        nn = int(n)
        for _ in range(nn):
            j = self.unif_index(k)
            r += x[j]
            k -= 1
            x[j] = x[k]
        return r - n * (n - 1.0) / 2.0

    def rmultinom(self, n: int, size: int, prob) -> np.ndarray:
        """R's ``rmultinom(n, size, prob)`` — a (K x n) integer matrix whose
        columns are independent Multinomial(size, prob) draws (rmultinom.c).
        ``prob`` is normalised via ``FixupProb`` (plain-double sum of the
        positive entries), then each column fills the first K-1 cells with
        sequential ``rbinom`` on the shrinking remainder."""
        p = np.asarray(prob, dtype=float).ravel()
        K = p.size
        s = 0.0  # FixupProb: sum only p[i] > 0
        for x in p:
            if not math.isfinite(x):
                raise ValueError("NA in probability vector")
            if x < 0.0:
                raise ValueError("negative probability")
            if x > 0.0:
                s += x
        if s == 0.0:
            raise ValueError("no positive probabilities")
        p = p / s
        nn = int(n)
        out = np.zeros((K, nn), dtype=np.int64)
        for col in range(nn):
            out[:, col] = self._rmultinom_col(int(size), p, K)
        return out

    def _rmultinom_col(self, size: int, prob: np.ndarray, K: int) -> np.ndarray:
        """One Multinomial column: rN[0:K], sum == size (rmultinom.c inner)."""
        rN = [0] * K
        p_tot = np.longdouble(0.0)  # R accumulates in LDOUBLE
        for k in range(K):
            p_tot += np.longdouble(prob[k])
        n = size
        if n == 0:
            return np.array(rN, dtype=np.int64)
        if K == 1 and p_tot == 0.0:
            return np.array(rN, dtype=np.int64)
        for k in range(K - 1):
            if prob[k] != 0.0:
                pp = float(np.longdouble(prob[k]) / p_tot)
                rN[k] = n if pp >= 1.0 else int(self.rbinom(n, pp))
                n -= rN[k]
            else:
                rN[k] = 0
            if n <= 0:  # all drawn
                return np.array(rN, dtype=np.int64)
            p_tot -= np.longdouble(prob[k])
        rN[K - 1] = n
        return np.array(rN, dtype=np.int64)

    def rhyper(self, nn1in: float, nn2in: float, kkin: float) -> float:
        """R's ``rhyper(m, n, k)`` — number of white balls when ``k`` are drawn
        from an urn of ``m`` white + ``n`` black (rhyper.c, Kachitvichyanukul-
        Schmeiser H2PE). Consumes the uniform stream in the same order as C."""
        if not (math.isfinite(nn1in) and math.isfinite(nn2in) and math.isfinite(kkin)):
            return math.nan
        nn1in = float(np.rint(nn1in))
        nn2in = float(np.rint(nn2in))
        kkin = float(np.rint(kkin))
        if nn1in < 0 or nn2in < 0 or kkin < 0 or kkin > nn1in + nn2in:
            return math.nan
        if nn1in >= _INT_MAX or nn2in >= _INT_MAX or kkin >= _INT_MAX:
            if kkin == 1.0:
                return self.rbinom(kkin, nn1in / (nn1in + nn2in))
            from . import nmath as _nm

            return _nm.qhyper(self.unif_rand(), nn1in, nn2in, kkin, False, False)

        nn1 = int(nn1in)
        nn2 = int(nn2in)
        kk = int(kkin)
        N = nn1 + float(nn2)
        if nn1 <= nn2:
            n1, n2 = nn1, nn2
        else:
            n1, n2 = nn2, nn1
        k = int(N - kk) if (kk + kk >= N) else kk  # now k < N/2
        m = int((k + 1.0) * (n1 + 1.0) / (N + 2.0))  # floor(adjusted mean)
        minjx = max(0, k - n2)
        maxjx = min(n1, k)

        if minjx == maxjx:  # I: degenerate
            ix = maxjx
        elif m - minjx < 10:  # II: scaled HIN inverse
            con = 57.5646273248511421
            scale = 1e25
            if k < n2:
                lw = _afc(n2) + _afc(n1 + n2 - k) - _afc(n2 - k) - _afc(n1 + n2)
            else:
                lw = _afc(n1) + _afc(k) - _afc(k - n2) - _afc(n1 + n2)
            w = math.exp(lw + con)
            while True:  # L10
                p = w
                ix = minjx
                u = self.unif_rand() * scale
                resample = False
                while u > p:
                    u -= p
                    p *= (float(n1) - ix) * (k - ix)
                    ix += 1
                    p = p / ix / (n2 - k + ix)
                    if ix > maxjx:
                        resample = True
                        break
                if not resample:
                    break
        else:  # III: H2PE
            s = math.sqrt((N - k) * k * n1 * n2 / (N - 1) / N / N)
            d = float(int(1.5 * s)) + 0.5
            xl = m - d + 0.5
            xr = m + d + 0.5
            a = _afc(m) + _afc(n1 - m) + _afc(k - m) + _afc(n2 - k + m)
            kl = math.exp(
                a
                - _afc(int(xl))
                - _afc(int(n1 - xl))
                - _afc(int(k - xl))
                - _afc(int(n2 - k + xl))
            )
            kr = math.exp(
                a
                - _afc(int(xr - 1))
                - _afc(int(n1 - xr + 1))
                - _afc(int(k - xr + 1))
                - _afc(int(n2 - k + xr - 1))
            )
            lamdl = -math.log(xl * (n2 - k + xl) / (n1 - xl + 1) / (k - xl + 1))
            lamdr = -math.log((n1 - xr + 1) * (k - xr + 1) / xr / (n2 - k + xr))
            p1 = d + d
            p2 = p1 + kl / lamdl
            p3 = p2 + kr / lamdr
            n_uv = 0
            while True:  # L30: accept/reject
                u = self.unif_rand() * p3
                v = self.unif_rand()
                n_uv += 1
                if n_uv >= 10000:
                    return math.nan
                if u < p1:  # rectangular
                    ix = int(xl + u)
                elif u <= p2:  # left tail
                    ix = int(xl + math.log(v) / lamdl)
                    if ix < minjx:
                        continue
                    v = v * (u - p1) * lamdl
                else:  # right tail
                    ix = int(xr - math.log(v) / lamdr)
                    if ix > maxjx:
                        continue
                    v = v * (u - p2) * lamdr
                if m < 100 or ix <= 50:  # explicit evaluation
                    f = 1.0
                    if m < ix:
                        for i in range(m + 1, ix + 1):
                            f = f * (n1 - i + 1) * (k - i + 1) / (n2 - k + i) / i
                    elif m > ix:
                        for i in range(ix + 1, m + 1):
                            f = f * i * (n2 - k + i) / (n1 - i + 1) / (k - i + 1)
                    if v <= f:
                        break
                    continue
                ub, lb = _h2pe_bounds(ix, m, n1, n2, k)
                alv = math.log(v)
                if alv > ub:  # test upper bound
                    continue
                if alv < lb:
                    break  # test lower bound
                if alv <= (
                    a - _afc(ix) - _afc(n1 - ix) - _afc(k - ix) - _afc(n2 - k + ix)
                ):
                    break

        if kk + kk >= N:
            ix = (kk - nn2 + ix) if (nn1 > nn2) else (nn1 - ix)
        elif nn1 > nn2:
            ix = kk - ix
        return float(ix)

    def rcont2(self, nrowt, ncolt, ntotal, fact):
        """R's ``rcont2`` (rcont.c, AS 159) — one random 2-way table with the
        given row/column margins. ``fact[i] = lgamma(i+1)``. Returns an
        nrow×ncol integer matrix; consumes the uniform stream as the C code."""
        nrowt = [int(v) for v in nrowt]
        ncolt = [int(v) for v in ncolt]
        nrow = len(nrowt)
        ncol = len(ncolt)
        nr_1 = nrow - 1
        nc_1 = ncol - 1
        jwork = [0] * ncol
        for j in range(nc_1):
            jwork[j] = ncolt[j]
        matrix = [[0] * ncol for _ in range(nrow)]
        ib = 0
        jc = ntotal
        for lr in range(nr_1):  # rows 0..nrow-2
            ia = nrowt[lr]
            ic = jc
            jc -= ia
            for m in range(nc_1):
                id_ = jwork[m]
                ie = ic
                ib = ie - ia
                ii = ib - id_
                ic -= id_
                if ie == 0:  # row full → zero the rest
                    for j in range(m, nc_1):
                        matrix[lr][j] = 0
                    ia = 0
                    break
                u = self.unif_rand()
                nlm = self._rcont2_cell(ia, id_, ie, ii, ib, ic, u, fact)
                matrix[lr][m] = nlm
                ia -= nlm
                jwork[m] -= nlm
            matrix[lr][nc_1] = ia  # last column of row lr
        for m in range(nc_1):  # last row = leftover margins
            matrix[nr_1][m] = jwork[m]
        matrix[nr_1][nc_1] = ib - matrix[nr_1][nc_1 - 1]
        return matrix

    def _rcont2_cell(self, ia, id_, ie, ii, ib, ic, u, fact):
        """The AS 159 inner search for one cell value (rcont.c 'Outer Loop')."""
        while True:  # (A) outer loop
            nlm = int(ia * (id_ / float(ie)) + 0.5)
            x = math.exp(
                fact[ia]
                + fact[ib]
                + fact[ic]
                + fact[id_]
                - fact[ie]
                - fact[nlm]
                - fact[id_ - nlm]
                - fact[ia - nlm]
                - fact[ii + nlm]
            )
            if x >= u:
                return nlm
            if x == 0.0:
                raise RuntimeError("rcont2: exp underflow to 0; algorithm failure")
            sumprb = x
            y = x
            nll = nlm
            lsp = False
            while not lsp:  # (B) do..while(!lsp)
                j = (id_ - nlm) * float(ia - nlm)
                lsp = (nlm == ia) or (nlm == id_)
                if not lsp:
                    nlm += 1
                    x *= j / (float(nlm) * (ii + nlm))
                    sumprb += x
                    if sumprb >= u:
                        return nlm
                lsm = False
                while not lsm:  # (C) do..while(!lsm)
                    j = nll * float(ii + nll)
                    lsm = nll == 0
                    if not lsm:
                        nll -= 1
                        y *= j / (float(id_ - nll) * (ia - nll))
                        sumprb += y
                        if sumprb >= u:
                            return nll  # nlm = nll; goto L160
                        if not lsp:
                            break  # back to (B) condition
            u = sumprb * self.unif_rand()

    def std_rwishart_factor(self, nu: float, p: int) -> np.ndarray:
        """R's ``std_rWishart_factor(nu, p, upper=1)`` (rWishart.c) — a p×p
        upper-triangular Bartlett factor: diagonal ``sqrt(rchisq(nu-j))``,
        strict-upper ``norm_rand()``. Draw order matches the C column sweep."""
        if nu < float(p) or p <= 0:
            raise ValueError("inconsistent degrees of freedom and dimension")
        ans = np.zeros((p, p), dtype=float)  # column-major (i, j) → ans[i, j]
        for j in range(p):  # jth column
            ans[j, j] = math.sqrt(self.rchisq(nu - float(j)))
            for i in range(j):
                ans[i, j] = self.norm_rand()  # upper triangle
        return ans

    def rpois_n(self, mu) -> np.ndarray:
        mu = np.ascontiguousarray(mu, dtype=float)
        if self._impl is not None:
            return self._impl.rpois_n(mu)
        return np.array([self.rpois(float(m)) for m in mu])

    def rbinom_n(self, size, prob) -> np.ndarray:
        size = np.ascontiguousarray(size, dtype=float)
        prob = np.ascontiguousarray(prob, dtype=float)
        if self._impl is not None:
            return self._impl.rbinom_n(size, prob)
        return np.array(
            [self.rbinom(round(float(s)), float(p)) for s, p in zip(size, prob)]
        )

    def rgamma_n(self, shape, scale) -> np.ndarray:
        shape = np.ascontiguousarray(shape, dtype=float)
        scale = np.ascontiguousarray(scale, dtype=float)
        if self._impl is not None:
            return self._impl.rgamma_n(shape, scale)
        return np.array(
            [self.rgamma(float(a), scale=float(c)) for a, c in zip(shape, scale)]
        )

    def rt_n(self, df) -> np.ndarray:
        df = np.ascontiguousarray(df, dtype=float)
        if self._impl is not None:
            return self._impl.rt_n(df)
        return np.array([self.rt(float(d)) for d in df])

    def rf_n(self, df1, df2) -> np.ndarray:
        df1 = np.ascontiguousarray(df1, dtype=float)
        df2 = np.ascontiguousarray(df2, dtype=float)
        if self._impl is not None:
            return self._impl.rf_n(df1, df2)
        return np.array([self.rf(float(a), float(b)) for a, b in zip(df1, df2)])

    def rchisq_n(self, df, ncp) -> np.ndarray:
        df = np.ascontiguousarray(df, dtype=float)
        ncp = np.ascontiguousarray(ncp, dtype=float)
        if self._impl is not None:
            return self._impl.rchisq_n(df, ncp)
        return np.array([self.rchisq(float(d), float(c)) for d, c in zip(df, ncp)])

    def rnbinom_n(self, size, mu) -> np.ndarray:
        size = np.ascontiguousarray(size, dtype=float)
        mu = np.ascontiguousarray(mu, dtype=float)
        if self._impl is not None:
            return self._impl.rnbinom_n(size, mu)
        return np.array([self.rnbinom(float(s), float(m)) for s, m in zip(size, mu)])

    def rbeta_n(self, aa, bb) -> np.ndarray:
        aa = np.ascontiguousarray(aa, dtype=float)
        bb = np.ascontiguousarray(bb, dtype=float)
        if self._impl is not None:
            return self._impl.rbeta_n(aa, bb)
        return np.array([self.rbeta(float(a), float(b)) for a, b in zip(aa, bb)])

    def exp_rand_n(self, n: int) -> np.ndarray:
        if self._impl is not None:
            return self._impl.exp_rand_n(int(n))
        return np.array([self.exp_rand() for _ in range(int(n))])

    def sample_prob(self, prob, k: int, replace: bool = False) -> np.ndarray:
        """R's weighted ``sample(n, k, replace=, prob=)`` as 0-based indices.
        Replicates ``FixupProb`` + ``revsort`` + ``ProbSample[No]Replace`` and,
        for replacement when >200 weights are sizeable, the Walker alias method
        — matching R's algorithm selection (``do_sample``, random.c)."""
        p = np.asarray(prob, dtype=float).copy()
        n = p.size
        if not np.all(np.isfinite(p)):
            raise ValueError("sample: NA/Inf in prob")
        if np.any(p < 0.0):
            raise ValueError("sample: negative prob")
        npos = int(np.count_nonzero(p > 0.0))
        if npos == 0 or (not replace and k > npos):
            raise ValueError("sample: too few positive probabilities")
        tot = 0.0
        for v in p.tolist():
            if v > 0.0:
                tot += v
        p /= tot
        perm = np.arange(n, dtype=np.int64)
        if replace:
            if int(np.count_nonzero(n * p > 0.1)) > 200:
                return self._walker_sample(p, k)
            pw = p.copy()
            pm = perm.copy()
            _revsort(pw, pm)
            cs = np.cumsum(pw)
            out = np.empty(k, dtype=np.int64)
            nm1 = n - 1
            for i in range(k):
                rU = self.unif_rand()
                j = 0
                while j < nm1 and rU > cs[j]:
                    j += 1
                out[i] = pm[j]
            return out
        pw = p.copy()
        pm = perm.copy()
        _revsort(pw, pm)
        out = np.empty(k, dtype=np.int64)
        totalmass = 1.0
        n1 = n - 1
        for i in range(k):
            rT = totalmass * self.unif_rand()
            mass = 0.0
            j = 0
            while j < n1:
                mass += pw[j]
                if rT <= mass:
                    break
                j += 1
            out[i] = pm[j]
            totalmass -= pw[j]
            for kk in range(j, n1):
                pw[kk] = pw[kk + 1]
                pm[kk] = pm[kk + 1]
            n1 -= 1
        return out

    def _walker_sample(self, p: np.ndarray, k: int) -> np.ndarray:
        """Walker alias method (``walker_ProbSampleReplace``, random.c) — R's
        with-replacement weighted path when >200 weights are sizeable."""
        n = p.size
        q = np.empty(n)
        a = np.zeros(n, dtype=np.int64)
        HL = np.empty(n, dtype=np.int64)
        hpos = -1  # H = HL-1; ``*++H`` fills HL[0..] (low, q<1)
        lpos = n  # L = HL+n; ``*--L`` fills HL[n-1..] (high, q>=1)
        for i in range(n):
            q[i] = p[i] * n
            if q[i] < 1.0:
                hpos += 1
                HL[hpos] = i
            else:
                lpos -= 1
                HL[lpos] = i
        if hpos >= 0 and lpos < n:
            for kk in range(n - 1):
                i = int(HL[kk])
                j = int(HL[lpos])
                a[i] = j
                q[j] += q[i] - 1.0
                if q[j] < 1.0:
                    lpos += 1
                if lpos >= n:
                    break
        for i in range(n):
            q[i] += i
        out = np.empty(k, dtype=np.int64)
        for i in range(k):
            kk = int(self.unif_index(n))
            rU = kk + self.unif_rand()
            out[i] = kk if rU < q[kk] else int(a[kk])
        return out

    def rmvn(self, n: int, mu, V) -> np.ndarray:
        """``mgcv::rmvn(n, mu, V)`` on R's MT stream — multivariate normals via
        the pivoted-Cholesky root :func:`_mroot_chol`.

        ``mu`` is either a length-``p`` vector — returns an ``(n, p)`` array
        (a length-``p`` vector when ``n == 1``, matching R's ``as.numeric``) —
        or an ``n×p`` matrix, returning ``(n, p)``. The ``p*n`` standard
        normals are drawn with bit-exact :meth:`rnorm` in R's column-major
        ``matrix(rnorm(p*n), ...)`` order, so ``set.seed(k)`` reproduces R's
        draws, and multiplied by the root as R's ``%*%`` does
        (:func:`hea._rlinalg.r_matprod`)."""
        from .._rlinalg import r_matprod

        V = np.asarray(V, dtype=float)
        p = V.shape[1]
        R = _mroot_chol(V)
        mu = np.asarray(mu, dtype=float)
        n = int(n)
        z = self.rnorm(p * n)
        if mu.ndim == 2:
            if mu.shape != (n, p):
                raise ValueError("mu dimensions wrong")
            return r_matprod(z.reshape((n, p), order="F"), R.T) + mu
        if mu.shape[0] != p:
            raise ValueError("mu dimensions wrong")
        out = (r_matprod(R, z.reshape((p, n), order="F")) + mu[:, None]).T
        return out.ravel() if n == 1 else out


def _rgen_resolve(size, *params):
    """Shared shape logic for :class:`RGenerator`: returns ``(n, scalar, cols)``
    where each ``col`` is the param broadcast to a length-``n`` 1-D array, and
    ``scalar`` flags numpy's "all-scalar input, no size → return a scalar"
    convention so the facade matches ``numpy.random.Generator``'s return type."""
    arrs = [np.asarray(p, dtype=float) for p in params]
    if size is None:
        b = np.broadcast(*arrs)
        n = b.size
        scalar = b.ndim == 0
    else:
        n = int(size)
        scalar = False
    cols = [np.ravel(np.broadcast_to(a, (n,))) for a in arrs]
    return n, scalar, cols


class RGenerator:
    """A numpy-``Generator``-compatible facade over :class:`RMersenneTwister`.

    Code written against numpy's RNG API — notably ``family.py``'s ``rd`` hooks,
    which call ``rng.normal`` / ``gamma`` / ``poisson`` / ``binomial`` /
    ``standard_t`` / ``uniform`` — draws from R's bit-exact stream instead when
    handed one of these. Each method maps to the matching R sampler in R's
    vectorised (per-element) order and mirrors numpy's scalar-vs-array return,
    so ``set.seed(k)``-pinned R results (e.g. ``qq.gam(rep>0)``) reproduce
    bit-for-bit. (Inverse-Gaussian deviates use mgcv's ``rig`` — n ``normal`` +
    n ``uniform`` — and tweedie uses ``poisson`` + ``gamma``, so no dedicated
    ``wald``/``rTweedie`` method is needed.) ``multivariate_normal`` maps to
    ``mgcv::rmvn`` for itsadug's simultaneous-CI draws."""

    __slots__ = ("mt",)

    def __init__(self, seed_or_mt):
        self.mt = (
            seed_or_mt
            if isinstance(seed_or_mt, RMersenneTwister)
            else RMersenneTwister(int(seed_or_mt))
        )

    def normal(self, loc=0.0, scale=1.0, size=None):
        n, scalar, (loc, scale) = _rgen_resolve(size, loc, scale)
        out = self.mt.rnorm(n, loc, scale)
        return float(out[0]) if scalar else out

    def gamma(self, shape, scale=1.0, size=None):
        _n, scalar, (shape, scale) = _rgen_resolve(size, shape, scale)
        out = self.mt.rgamma_n(shape, scale)
        return float(out[0]) if scalar else out

    def poisson(self, lam=1.0, size=None):
        _n, scalar, (lam,) = _rgen_resolve(size, lam)
        out = self.mt.rpois_n(lam)
        return float(out[0]) if scalar else out

    def binomial(self, n, p, size=None):
        _m, scalar, (nt, pp) = _rgen_resolve(size, n, p)
        out = self.mt.rbinom_n(nt, pp)  # rounds size per-element
        return float(out[0]) if scalar else out

    def standard_t(self, df, size=None):
        _n, scalar, (df,) = _rgen_resolve(size, df)
        out = self.mt.rt_n(df)
        return float(out[0]) if scalar else out

    def uniform(self, low=0.0, high=1.0, size=None):
        n, scalar, (low, high) = _rgen_resolve(size, low, high)
        out = self.mt.runif(n, low, high)
        return float(out[0]) if scalar else out

    def multivariate_normal(self, mean, cov, size=None, method=None):
        """Facade over :meth:`RMersenneTwister.rmvn` (``mgcv::rmvn``) matching
        ``numpy.random.Generator.multivariate_normal``'s signature/return: a
        ``(p,)`` vector when ``size is None``, else ``(size, p)``. ``method`` is
        accepted for drop-in compatibility and ignored — ``rmvn`` always uses
        the pivoted-Cholesky root, as itsadug does. Routes draws through R's
        bit-exact stream so ``set_seed(k)`` reproduces R+itsadug's MVN draws."""
        mean = np.asarray(mean, dtype=float)
        if size is None:
            return self.mt.rmvn(1, mean, cov)
        return self.mt.rmvn(int(size), mean, cov)

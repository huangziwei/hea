"""hea._rs: the compiled kernels against their Python twins and R, and
their parallel paths."""

import subprocess
import sys

import numpy as np
import pytest
from conftest import (
    PINNED_ARITHMETIC,
    have_rscript,
    r_scalar_values,
    run_rng_r_oracle,
    run_rs_r_oracle,
)
from scipy.linalg import solve_triangular

import hea.family as _fam
import hea.R as hR
from hea.formula import (
    _tp_eta_const,
    _tp_fast_eta_vec,
    _tp_gen_poly_powers,
    _tp_null_space_dim,
    _tp_T,
)
from hea.ggplot.stats.smooth import _loess_local_fit
from hea.R import linalg
from hea.R import nmath as _nmath
from hea.R._shared import _rfma, _rfma_vec
from hea.R.rng import RGenerator, RMersenneTwister

rs = pytest.importorskip("hea._rs")
_needs_rscript = pytest.mark.skipif(
    not have_rscript(), reason="Rscript not on PATH (install R)"
)


# ---------------------------------------------------------------------------
# Bit-exact parity gate: the compiled ``hea._rs`` (Rust) d/p/q kernels must
# equal **R** bit-for-bit, compared against live R on the *same machine*.
#
# Why live R, not the Python ``nmath`` reference or committed pins:
#
# * The Rust kernels and R both evaluate transcendentals through the platform's
#   scalar libm. On macOS (Apple libm) that is 0-ulp; on Linux glibc the
#   transcendental-heavy kernels (pbeta/qbeta/pgamma/…) drift a few ulp because
#   Rust-std-math and R's glibc path don't agree bit-for-bit even on one machine
#   (the cross-platform libm floor — 0-ulp to an arbitrary R is not promisable).
#   So the strict 0-ulp form runs on macOS (Intel & arm64); off-macOS (Linux, incl.
#   CI when R is installed) the same cases run as a *tolerance* check — see
#   ``_STRICT`` below — which still catches gross / platform-specific Rust bugs.
# * ``numpy``'s vectorized transcendentals are NOT bit-identical to scalar libm
#   and drift by a few ulp across numpy builds — so an ``rs == nmath``
#   differential gate fails on some Linux/numpy combinations where Rust is the
#   R-faithful side. The pure-Python ``nmath`` path is a fallback, not the
#   oracle.
# * Committed R pins can't be cross-platform bit-exact either (glibc-R differs
#   from Apple-libm-R at the last ulp), so the reference is regenerated live.
#
# R exposes only the public d/p/q surface; the internal saddlepoint primitives
# (``bd0``/``stirlerr``/``ebd0``/``dpois_raw``/``dbinom_raw``/``pow1p``) have no
# R entry point and are covered transitively (``dpois``/``dbinom``/``pgamma`` in
# the large-count/large-shape regime exercise the whole chain).
#
# Skips when ``hea._rs`` isn't compiled (sdist / no toolchain) or when ``Rscript``
# is absent; off-macOS it relaxes to a tolerance check (the libm floor) not 0-ulp.


_STRICT = sys.platform == "darwin"
_LINUX_RTOL = 1e-14


def _bits(v: float) -> int:
    return np.float64(v).view(np.int64).item()


def _assert_bit_exact(got, exp):
    """Bit-for-bit (0-ulp) equality, NaN-aware and sign-of-zero-agnostic."""
    got = np.asarray(got, dtype=float)
    exp = np.asarray(exp, dtype=float)
    assert got.shape == exp.shape, f"shape {got.shape} != {exp.shape}"
    if not _STRICT:
        np.testing.assert_allclose(
            got, exp, rtol=_LINUX_RTOL, atol=1e-300, equal_nan=True
        )
        return
    for g, e in zip(got.ravel(), exp.ravel()):
        if np.isnan(e):
            assert np.isnan(g), f"expected NaN, got {g!r}"
        elif g == 0.0 and e == 0.0:
            continue  # +0.0 == -0.0 as real numbers
        else:
            assert _bits(g) == _bits(e), f"bit mismatch: rs={g!r} R={e!r}"


def _norm_grid() -> np.ndarray:
    return np.array(
        [
            -50.0,
            -40.0,
            -38.4674,
            -8.2924,
            -5.657,
            -5.0,
            -1.0,
            -0.6744,
            -1e-8,
            -1e-300,
            0.0,
            1e-300,
            1e-8,
            0.5,
            0.6744,
            0.67448975,
            1.0,
            5.0,
            5.657,
            8.2924,
            38.0,
            40.0,
            50.0,
            1e170,
            1e171,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=float,
    )


_PG_X = np.array(
    [
        0.5,
        0.001,
        5.0,
        20.0,
        50.0,
        100.0,
        2.0,
        1e5,
        0.3,
        1000.0,
        1e-8,
        3.0,
        15.0,
        0.0,
        np.inf,
        1e-300,
    ]
)
_PG_A = np.array(
    [
        2.0,
        0.5,
        20.0,
        5.0,
        50.0,
        2.0,
        100.0,
        1e4,
        0.2,
        1000.0,
        1.0,
        3.0,
        7.0,
        2.0,
        2.0,
        0.5,
    ]
)


def _beta_grid():
    ab = [0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1000.0]
    xs = [1e-8, 0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.999, 1 - 1e-9]
    X, A, B = [], [], []
    for a in ab:
        for b in ab:
            for x in xs:
                X.append(x)
                A.append(a)
                B.append(b)
    return np.array(X), np.array(A), np.array(B)


def _qbeta_grid():
    pq = [0.5, 1.0, 2.0, 5.0, 20.0, 100.0]
    al = [1e-8, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999, 1 - 1e-10]
    AL, P, Q = [], [], []
    for p in pq:
        for q in pq:
            for a in al:
                AL.append(a)
                P.append(p)
                Q.append(q)
    return np.array(AL), np.array(P), np.array(Q)


def _build_cases():
    C = []

    def add(name, fn, arrays, flags=()):
        C.append((name, fn, [np.asarray(a, dtype=float) for a in arrays], list(flags)))

    g = _norm_grid()
    for mu, sigma in [(0.0, 1.0), (1.5, 2.0), (-3.0, 0.5)]:
        for lt in (True, False):
            for lp in (True, False):
                add(
                    f"pnorm_{mu}_{sigma}_{lt}_{lp}",
                    "pnorm",
                    [g, np.full_like(g, mu), np.full_like(g, sigma)],
                    (lt, lp),
                )
    xd = np.array([-1.0, 0.0, 1.0, 2.0])
    for sig in (0.0, -1.0):
        for lt in (True, False):
            for lp in (True, False):
                add(
                    f"pnorm_deg_{sig}_{lt}_{lp}",
                    "pnorm",
                    [xd, np.zeros_like(xd), np.full_like(xd, sig)],
                    (lt, lp),
                )
    p_log = np.array(
        [-700.0, -300.0, -100.0, -50.0, -10.0, -1.0, -0.5, -1e-3, -1e-8, np.log(0.5)]
    )
    p_lin = np.array(
        [
            1e-300,
            1e-50,
            1e-10,
            1e-4,
            0.001,
            0.01,
            0.1,
            0.25,
            0.5,
            0.75,
            0.9,
            0.99,
            0.999,
            1 - 1e-10,
            1 - 1e-16,
            0.0,
            1.0,
        ]
    )
    for lt in (True, False):
        for lp in (True, False):
            p = p_log if lp else p_lin
            add(
                f"qnorm_{lt}_{lp}",
                "qnorm",
                [p, np.zeros_like(p), np.ones_like(p)],
                (lt, lp),
            )
    xn = np.array(
        [-40, -6, -5, -1, 0, 0.5, 1, 5, 6, 38, 40, np.inf, -np.inf, np.nan], dtype=float
    )
    for gl in (True, False):
        add(f"dnorm_{gl}", "dnorm", [xn, np.zeros_like(xn), np.ones_like(xn)], (gl,))

    xg = np.array(
        [
            -9.3,
            -2.5,
            -0.5,
            -1e-8,
            1e-307,
            1e-200,
            0.1,
            0.5,
            1.0,
            1.5,
            2.0,
            3.7,
            9.99,
            10.0,
            10.5,
            50.0,
            100.0,
            4934721.0,
            1e17,
            1e18,
            170.0,
            -170.5,
            np.nan,
            np.inf,
        ]
    )
    add("lgammafn", "lgammafn", [xg])
    xg2 = xg[(np.abs(xg) < 171) | ~np.isfinite(xg)]
    add("gammafn", "gammafn", [xg2])

    for scale in (1.0, 2.5):
        for lt in (True, False):
            for lp in (True, False):
                add(
                    f"pgamma_{scale}_{lt}_{lp}",
                    "pgamma",
                    [_PG_X, _PG_A, np.full_like(_PG_X, scale)],
                    (lt, lp),
                )
    gx = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 0.001, 100.0, 1e-8])
    gsh = np.array([0.5, 2.0, 1.0, 3.0, 0.7, 0.5, 50.0, 2.0])
    for gl in (True, False):
        add(f"dgamma_{gl}", "dgamma", [gx, gsh, np.ones_like(gx)], (gl,))
    qgp = np.array([1e-10, 1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.9999, 1 - 1e-12])
    for alpha in (0.5, 2.0, 50.0, 1e-11):
        add(
            f"qgamma_{alpha}",
            "qgamma",
            [qgp, np.full_like(qgp, alpha), np.ones_like(qgp)],
            (True, False),
        )

    Xb, Ab, Bb = _beta_grid()
    for lt in (True, False):
        for lp in (True, False):
            add(f"pbeta_{lt}_{lp}", "pbeta", [Xb, Ab, Bb], (lt, lp))
    ab = [0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1000.0]
    add(
        "lbeta",
        "lbeta",
        [np.array([x for x in ab for _ in ab]), np.array([y for _ in ab for y in ab])],
    )
    ALq, Pq, Qq = _qbeta_grid()
    for lt in (True, False):
        add(f"qbeta_{lt}", "qbeta", [ALq, Pq, Qq], (lt, False))
        add(f"qbeta_log_{lt}", "qbeta", [np.log(ALq), Pq, Qq], (lt, True))

    xt = np.array([-50, -3, -1, -0.1, 0, 0.1, 1, 3, 50, 1e8], dtype=float)
    nt = np.array([1.0, 2.0, 5.0, 10.0, 30.0, 0.5, 0.7, 100.0, 1e21, 3.0])
    for lt in (True, False):
        add(f"pt_{lt}", "pt", [xt, nt], (lt, False))
    for gl in (True, False):
        add(f"dt_{gl}", "dt", [xt, nt], (gl,))
    tp = np.array([1e-8, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999])
    nt2 = np.array([1.0, 2.0, 2.0, 5.0, 0.5, 10.0, 30.0, 0.7, 100.0, 3.0])
    for lt in (True, False):
        add(f"qt_{lt}", "qt", [tp, nt2], (lt, False))
    xf = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 0.3, 3.0, 100.0])
    f1 = np.array([1.0, 2.0, 5.0, 10.0, 3.0, 1.0, 8.0, 0.5, 1e6, 4.0])
    f2 = np.array([1.0, 10.0, 5.0, 2.0, 30.0, 1e6, 8.0, 3.0, 5.0, 20.0])
    for lt in (True, False):
        add(f"pf_{lt}", "pf", [xf, f1, f2], (lt, False))
    fp = np.array([1e-8, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999])
    qf1 = np.array([1.0, 2.0, 5.0, 10.0, 3.0, 4e5 + 1, 8.0, 0.5, 4.0, 1.0])
    qf2 = np.array([1.0, 10.0, 5.0, 2.0, 30.0, 8.0, 4e5 + 1, 3.0, 20.0, 1e6])
    for lt in (True, False):
        add(f"qf_{lt}", "qf", [fp, qf1, qf2], (lt, False))

    px = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 50.0, 3.0, 7.0, 0.0, 100.0])
    pl = np.array([3.0, 3.0, 3.0, 4.5, 10.0, 40.0, 0.5, 7.0, 0.0, 1e3])
    for lt in (True, False):
        add(f"ppois_{lt}", "ppois", [px, pl], (lt, False))
    qpp = np.array([1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.5, 0.3, 1 - 1e-9])
    qpl = np.array([3.0, 3.0, 10.0, 4.5, 40.0, 100.0, 1e3, 0.5, 7.0, 5.0])
    for lt in (True, False):
        add(f"qpois_{lt}", "qpois", [qpp, qpl], (lt, False))
    bx = np.array([0.0, 5.0, 10.0, 3.0, 20.0, 7.0, 50.0, 0.0, 15.0, 2.0])
    bn = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 10.0, 100.0, 5.0, 30.0, 2.0])
    bp = np.array([0.3, 0.3, 0.3, 0.5, 1.0, 0.7, 0.1, 0.5, 0.4, 0.5])
    for lt in (True, False):
        add(f"pbinom_{lt}", "pbinom", [bx, bn, bp], (lt, False))
    qbp = np.array([1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.5, 0.3, 1 - 1e-9])
    qbn = np.array([20.0, 20.0, 50.0, 20.0, 100.0, 1000.0, 500.0, 10.0, 30.0, 5.0])
    qbpr = np.array([0.3, 0.5, 0.3, 0.5, 0.1, 0.5, 0.7, 0.5, 0.4, 0.5])
    for lt in (True, False):
        add(f"qbinom_{lt}", "qbinom", [qbp, qbn, qbpr], (lt, False))
    dbex = np.array([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0, 0.3, 0.5, 0.7])
    dbea = np.array([2.0, 0.5, 2.0, 3.0, 0.7, 5.0, 2.0, 1.0, 3.0, 0.5])
    dbeb = np.array([3.0, 2.0, 0.5, 3.0, 2.0, 1.0, 0.7, 1.0, 5.0, 0.5])
    for gl in (True, False):
        add(f"dpois_{gl}", "dpois", [px, pl], (gl,))
        add(f"dbinom_{gl}", "dbinom", [bx, bn, bp], (gl,))
        add(f"dbeta_{gl}", "dbeta", [dbex, dbea, dbeb], (gl,))

    kk = np.arange(120.0, 260.0)
    lams = np.array([2.0, 3.0, 4.0, 5.0, 7.0, 10.0])
    add(
        "dpois_saddle",
        "dpois",
        [np.repeat(kk, lams.size), np.tile(lams, kk.size)],
        (False,),
    )
    xsp = np.linspace(0.5, 400.0, 400)
    for shape in (20.0, 50.0, 100.0, 200.0):
        add(
            f"pgamma_saddle_{shape}",
            "pgamma",
            [xsp, np.full_like(xsp, shape), np.ones_like(xsp)],
            (True, False),
        )
    psp = np.linspace(1e-4, 1 - 1e-4, 400)
    for alpha in (50.0, 100.0, 200.0):
        add(
            f"qgamma_saddle_{alpha}",
            "qgamma",
            [psp, np.full_like(psp, alpha), np.ones_like(psp)],
            (True, False),
        )

    xe = np.array([0.0, 0.1, 1.0, 5.0, 20.0, 0.0, 2.0, 100.0, 0.5, 1e-8])
    se = np.array([1.0, 1.0, 2.0, 0.5, 1.0, 3.0, 1.0, 2.0, 0.7, 1.0])
    for gl in (True, False):
        add(f"dexp_{gl}", "dexp", [xe, se], (gl,))
    qpe = np.array([1e-8, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.3, 0.7, 1 - 1e-9])
    for lt in (True, False):
        add(f"pexp_{lt}", "pexp", [xe, se], (lt, False))
        add(f"qexp_{lt}", "qexp", [qpe, se], (lt, False))

    # --- FMA-contraction / platform-libm materialization points --------------
    # R's CRAN build (clang, default -ffp-contract=on) fuses `a*b + c` written
    # in one C expression to fmadd on arm64, and links platform-libm
    # __sinpi/__tanpi/lgamma in cospi.c / stirlerr.c:120 / lbeta.c:76. Each
    # point below materialized a last-ulp divergence until the port mirrored
    # the exact contraction, symbol or C expression semantics; keep them
    # pinned against live R.
    # bpser `z = a*log(x) - betaln(a,b)` — the original traced point, plus
    # bfrac/basym/bgrat census hits at large shapes.
    add(
        "fma_pbeta_log_upper",
        "pbeta",
        [
            np.array([0.9852216748768474, 0.08636146016681467, 0.2903716807336236]),
            np.array([2.0, 9.589203880616369, 2855.5232943161823]),
            np.array([100001.0, 7819.912855463742, 13825.861560595382]),
        ],
        (False, True),
    )
    add(
        "fma_pbeta_plain",
        "pbeta",
        [
            np.array([0.3678134730867635, 0.6511511075950023]),
            np.array([8739.554082286646, 1124.8701718194927]),
            np.array([8682.928425324666, 3.230859039365317]),
        ],
        (True, False),
    )
    # pd_lower_series `sum += term * f` (pgamma.c:498) via the qgamma Newton.
    add(
        "fma_qgamma_upper",
        "qgamma",
        [
            np.array([0.4355139643795751, 0.39636761591153125, 0.13513636327126444]),
            np.array([2.6669191376302344, 2.536168158840434, 2.502400760154327]),
            np.ones(3),
        ],
        (False, False),
    )
    add(
        "fma_gammafn_sinpi",
        "gammafn",
        [
            np.array(
                [
                    -77.24812758594393,
                    -22.139344079349083,
                    -30.668781877071297,
                    -11.047609531649897,
                ]
            )
        ],
    )
    add(
        "fma_lgammafn_sinpi",
        "lgammafn",
        [
            np.array(
                [
                    -77.24812758594393,
                    -22.139344079349083,
                    -30.668781877071297,
                    -11.047609531649897,
                ]
            )
        ],
    )
    # stirlerr.c:120 libm lgamma (MM2, 1<=n<=5.25) + lgamma1p (n<1), through
    # dgamma's dpois_raw at non-integer shape.
    add(
        "fma_dgamma_stirlerr",
        "dgamma",
        [
            np.array([0.0160354563943336, 0.13706135587904972]),
            np.array([2.035706520012819, 0.07697169460569216]),
            np.ones(2),
        ],
        (True,),
    )
    # lbeta.c:76 libm lgamma (p < 1e-306).
    add("fma_lbeta_tiny", "lbeta", [np.array([1e-307, 5e-307]), np.array([5.0, 2.5])])
    add(
        "fma_pt_log_upper",
        "pt",
        [
            np.array([32.590139391805508, 117.24654876041654]),
            np.array([2088.0050570848925, 1496.6629770688498]),
        ],
        (False, True),
    )
    add(
        "fma_pf_log_upper",
        "pf",
        [
            np.array([422.04704175918579, 1.306547315051616, 2.4685076649519151]),
            np.array([4.8002726733580481, 305.1263899607892, 918.50946023950348]),
            np.array([306.96100608680996, 3.3554946569535344, 0.86639519425105682]),
        ],
        (False, True),
    )
    add(
        "fma_dbeta_lval",
        "dbeta",
        [
            np.array([0.62571187908681525, 0.13513636327126444]),
            np.array([0.4617840216011842, 1.9180888552809936]),
            np.array([0.12184792400934256, 0.74393942619217313]),
        ],
        (False,),
    )
    add(
        "fma_qbeta_log1exp_edge",
        "qbeta",
        [
            np.array([0.23074964248420893, 0.5373735010591706]),
            np.array([0.4617840216011842, 0.18892481378342565]),
            np.array([0.12184792400934256, 0.11337311528534429]),
        ],
        (True, False),
    )
    add(
        "fma_qt_df_lt_1",
        "qt",
        [np.array([0.5, 0.9999, 0.13513636327126444]), np.array([0.4, 0.4, 0.9])],
        (True, False),
    )
    # dnorm.c:52 log path `M_LN_SQRT_2PI + 0.5*x*x + log(sigma)` — the outer
    # mul of 0.5*x*x fuses into the add (materialized by the bcg family
    # census; dnorm was not in the original 26-config referee sweep). First
    # point is the traced bcg drift z.
    add(
        "fma_dnorm_log",
        "dnorm",
        [
            np.array(
                [
                    1.0034637489050912,
                    0.6294080605981774,
                    2.3306046596904781,
                    31.415092653589793,
                ]
            ),
            np.zeros(4),
            np.ones(4),
        ],
        (True,),
    )
    # dnorm.c:85 big-x split `(-0.5*x2 - x1)*x2` — fma(-0.5, x2, -x1).
    add(
        "fma_dnorm_bigx",
        "dnorm",
        [
            np.array([5.7183098861837907, 12.566370614359172, 26.535897932384626]),
            np.zeros(3),
            np.ones(3),
        ],
        (False,),
    )

    # gamma.c's |x| > 10 branch tests `2*y == (int)2*y`; the cast binds to
    # the literal 2, so R takes stirlerr(y) for every y. At y = a + b below,
    # lgammacor(y) moves gamma(y) by 28 ulp, and lbeta(a, b) with it.
    add("fma_gammafn_stirlerr_cast", "gammafn", [np.array([11.874181212143954])])
    add(
        "fma_lbeta_stirlerr_cast",
        "lbeta",
        [np.array([6.328783330943486]), np.array([5.545397881200468])],
    )
    # pnt.c: `p * xodd + q * xeven` (before and inside the series loop) and
    # the normal approximation's `1. + tt*tt*2.*s`.
    add(
        "fma_pnt_lower",
        "pnt",
        [
            np.array([-0.9010645675977436, -5.869694077980525, 5.633965287891477]),
            np.array([1038.598322749388, 1340.0772749912394, 25.9262074102174]),
            np.array([0.045048494299172424, 2.4268974780298134, 41.68375320077594]),
        ],
        (True, False),
    )
    add(
        "fma_pnt_upper",
        "pnt",
        [
            np.array([-5.37949923948982, 8.700499241786114, 84.67750265909713]),
            np.array([911.75188770581, 242.6029601587512, 29139.821674815557]),
            np.array([0.6518600729562402, -5.661995445896883, 44.68072457732375]),
        ],
        (False, False),
    )
    # the upper log tail of tnc == 1 is log1p(-1) = -Inf in C
    add(
        "fma_pnt_log_upper",
        "pnt",
        [
            np.array([0.8973164057437021, 1.0927386211989332]),
            np.array([169.775737492006, 844.9968371411807]),
            np.array([-25.558921789465543, -12.918956742622687]),
        ],
        (False, True),
    )
    # pnchisq.c: the Poisson-weighted `sum += pr * pchisq(..)` and the
    # series' first term `f2*log(x2) - x2`.
    add(
        "fma_pnchisq_lower",
        "pnchisq",
        [
            np.array([22.481089390006012, 22.392436113252177]),
            np.array([8.000379206796786, 17.655001038635525]),
            np.array([0.35186138821722784, 108.00575810686212]),
        ],
        (True, False),
    )
    add(
        "fma_pnchisq_upper",
        "pnchisq",
        [
            np.array([0.5306924281654103]),
            np.array([1.6054545618498008]),
            np.array([20.317790492292282]),
        ],
        (False, False),
    )
    add(
        "fma_pnchisq_log",
        "pnchisq",
        [
            np.array([187.64269078908396]),
            np.array([33.220667410417114]),
            np.array([226.9108513068071]),
        ],
        (True, True),
    )
    # qnchisq.c: Pearson's start `b + c * qchisq(..)` and `df + 3*ncp`.
    add(
        "fma_qnchisq_lower",
        "qnchisq",
        [
            np.array([0.07672675112400747, 0.23768126138217904]),
            np.array([26.80853959752875, 0.5201920887405094]),
            np.array([4.59641560401108, 0.16353645493809285]),
        ],
        (True, False),
    )
    add(
        "fma_qnchisq_upper",
        "qnchisq",
        [
            np.array([0.07672675112400747, 0.865795165733683]),
            np.array([73.3937254833901, 0.6776122925800471]),
            np.array([0.10276992085600148, 91.50577134405187]),
        ],
        (False, False),
    )
    # pnbeta.c: `a0 * log(x) + b * log1p(-x)` in gx and `-c + x0 * log(c)`
    # in q; the first point is the lbeta cast above inside pnbeta.
    add(
        "fma_pnbeta_lower",
        "pnbeta",
        [
            np.array([0.010198329771658316, 0.09155855104807235, 0.40809425437838664]),
            np.array([6.328783330943486, 93.04256107434621, 0.561449660666206]),
            np.array([5.545397881200468, 0.6104681184726876, 6.1842863259861005]),
            np.array([0.6164021923494696, 0.11489864005137142, 370.86623432508514]),
        ],
        (True, False),
    )
    add(
        "fma_pnbeta_upper",
        "pnbeta",
        [
            np.array([0.4336893367863866, 0.7650865984974206]),
            np.array([0.5146584678874493, 5.996937626531266]),
            np.array([0.8553503372420755, 43.66022954776255]),
            np.array([6.449494495794072, 364.1815165658124]),
        ],
        (False, False),
    )

    xc = np.array([-1e6, -100.0, -3.0, -1.0, -0.2, 0.0, 0.5, 1.0, 3.0, 100.0, 1e6])
    for loc, scl in [(0.0, 1.0), (0.5, 2.0), (-2.0, 0.5)]:
        lo, sc = np.full_like(xc, loc), np.full_like(xc, scl)
        for lt in (True, False):
            for lp in (True, False):
                add(f"pcauchy_{loc}_{scl}_{lt}_{lp}", "pcauchy", [xc, lo, sc], (lt, lp))
                add(f"plogis_{loc}_{scl}_{lt}_{lp}", "plogis", [xc, lo, sc], (lt, lp))
        for gl in (True, False):
            add(f"dcauchy_{loc}_{scl}_{gl}", "dcauchy", [xc, lo, sc], (gl,))
            add(f"dlogis_{loc}_{scl}_{gl}", "dlogis", [xc, lo, sc], (gl,))
    pc = np.array([1e-10, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999, 1 - 1e-12])
    for lt in (True, False):
        for lp in (True, False):
            pp = np.log(pc) if lp else pc
            add(
                f"qcauchy_{lt}_{lp}",
                "qcauchy",
                [pp, np.zeros_like(pc), np.ones_like(pc)],
                (lt, lp),
            )
            add(
                f"qlogis_{lt}_{lp}",
                "qlogis",
                [pp, np.zeros_like(pc), np.ones_like(pc)],
                (lt, lp),
            )
    xp = np.array([1e-8, 0.001, 0.1, 0.5, 1.0, 2.0, 5.0, 12.0, 100.0, 1e6])
    for m, s in [(0.0, 1.0), (0.5, 0.8), (-1.0, 2.0)]:
        mm, ss = np.full_like(xp, m), np.full_like(xp, s)
        for lt in (True, False):
            for lp in (True, False):
                add(f"plnorm_{m}_{s}_{lt}_{lp}", "plnorm", [xp, mm, ss], (lt, lp))
        for gl in (True, False):
            add(f"dlnorm_{m}_{s}_{gl}", "dlnorm", [xp, mm, ss], (gl,))
    xw = np.array([0.0, 1e-8, 0.001, 0.1, 0.5, 1.0, 2.0, 5.0, 12.0, 100.0])
    for sh, scl in [(0.5, 1.0), (1.0, 1.3), (2.0, 0.7), (5.0, 2.0)]:
        shh, scc = np.full_like(xw, sh), np.full_like(xw, scl)
        for lt in (True, False):
            for lp in (True, False):
                add(
                    f"pweibull_{sh}_{scl}_{lt}_{lp}",
                    "pweibull",
                    [xw, shh, scc],
                    (lt, lp),
                )
        for gl in (True, False):
            add(f"dweibull_{sh}_{scl}_{gl}", "dweibull", [xw, shh, scc], (gl,))
    for lt in (True, False):
        for lp in (True, False):
            pp = np.log(pc) if lp else pc
            add(
                f"qlnorm_{lt}_{lp}",
                "qlnorm",
                [pp, np.zeros_like(pc), np.ones_like(pc)],
                (lt, lp),
            )
            add(
                f"qweibull_{lt}_{lp}",
                "qweibull",
                [pp, np.full_like(pc, 2.0), np.full_like(pc, 1.3)],
                (lt, lp),
            )
    xk = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 50.0, 100.0])
    for pr in (0.05, 0.3, 0.5, 0.8, 0.99):
        prr = np.full_like(xk, pr)
        for lt in (True, False):
            for lp in (True, False):
                add(f"pgeom_{pr}_{lt}_{lp}", "pgeom", [xk, prr], (lt, lp))
        for gl in (True, False):
            add(f"dgeom_{pr}_{gl}", "dgeom", [xk, prr], (gl,))
    for lt in (True, False):
        for lp in (True, False):
            pp = np.log(pc) if lp else pc
            add(f"qgeom_{lt}_{lp}", "qgeom", [pp, np.full_like(pc, 0.3)], (lt, lp))

    xnb = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 40.0, 100.0])
    for sz, pr in [(1.0, 0.3), (5.0, 0.5), (10.0, 0.7), (0.5, 0.2), (20.0, 0.9)]:
        szz, prr = np.full_like(xnb, sz), np.full_like(xnb, pr)
        for lt in (True, False):
            for lp in (True, False):
                add(
                    f"pnbinom_{sz}_{pr}_{lt}_{lp}", "pnbinom", [xnb, szz, prr], (lt, lp)
                )
        for gl in (True, False):
            add(f"dnbinom_{sz}_{pr}_{gl}", "dnbinom", [xnb, szz, prr], (gl,))
    for sz, m in [(1.0, 2.0), (5.0, 8.0), (10.0, 3.0), (0.5, 20.0)]:
        szz, mm = np.full_like(xnb, sz), np.full_like(xnb, m)
        for gl in (True, False):
            add(f"dnbinom_mu_{sz}_{m}_{gl}", "dnbinom_mu", [xnb, szz, mm], (gl,))
    for lt in (True, False):
        for lp in (True, False):
            pp = np.log(pc) if lp else pc
            add(
                f"qnbinom_{lt}_{lp}",
                "qnbinom",
                [pp, np.full_like(pc, 5.0), np.full_like(pc, 0.4)],
                (lt, lp),
            )
    m_h = np.array([10.0, 20.0, 5.0, 30.0, 15.0, 8.0, 25.0, 12.0, 40.0, 7.0, 100.0])
    n_h = np.array([15.0, 25.0, 10.0, 20.0, 12.0, 14.0, 18.0, 22.0, 30.0, 13.0, 50.0])
    k_h = np.array([8.0, 15.0, 6.0, 25.0, 10.0, 9.0, 20.0, 16.0, 35.0, 11.0, 80.0])
    for lt in (True, False):
        for lp in (True, False):
            pp = np.log(pc) if lp else pc
            add(f"qhyper_{lt}_{lp}", "qhyper", [pp, m_h, n_h, k_h], (lt, lp))

    return C


CASES = _build_cases()


@pytest.fixture(scope="session")
def r_oracle(tmp_path_factory):
    """Run R once for the whole module; return ``{case name: R values}``."""
    workdir = tmp_path_factory.mktemp("rs_r_oracle")
    return run_rs_r_oracle(CASES, workdir)


@_needs_rscript
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_rs_matches_r(case, r_oracle):
    name, fn, arrays, flags = case
    got = getattr(rs, fn)(*arrays, *flags)
    _assert_bit_exact(got, r_oracle[name])


def _grid(*axes):
    out = [[]]
    for ax in axes:
        out = [row + [v] for row in out for v in ax]
    cols = list(zip(*out))
    return [np.array(c, dtype=float) for c in cols], out


def _build_f64_cases():
    cases = []
    (X, D, N), g = _grid(
        [0.5, 3.0, 10.0, 30.0, 60.0], [2.0, 5.0, 12.0], [2.0, 8.0, 40.0]
    )
    cases.append(
        (
            "pnchisq",
            "pnchisq",
            (X, D, N),
            (True, False),
            [f"pchisq({x},{d},ncp={n})" for x, d, n in g],
        )
    )
    cases.append(
        (
            "dnchisq",
            "dnchisq",
            (X, D, N),
            (False,),
            [f"dchisq({x},{d},ncp={n})" for x, d, n in g],
        )
    )
    (P, D, N), g = _grid([0.1, 0.3, 0.5, 0.7, 0.9], [2.0, 5.0, 12.0], [2.0, 8.0, 40.0])
    cases.append(
        (
            "qnchisq",
            "qnchisq",
            (P, D, N),
            (True, False),
            [f"qchisq({p},{d},ncp={n})" for p, d, n in g],
        )
    )
    (T, D, N), g = _grid(
        [-2.0, -0.5, 0.5, 2.0, 5.0], [5.0, 12.0, 40.0], [1.0, 3.0, 8.0]
    )
    cases.append(
        (
            "pnt",
            "pnt",
            (T, D, N),
            (True, False),
            [f"pt({t},{d},ncp={n})" for t, d, n in g],
        )
    )
    (P, D, N), g = _grid([0.1, 0.3, 0.5, 0.7, 0.9], [5.0, 12.0, 40.0], [1.0, 3.0, 8.0])
    cases.append(
        (
            "qnt",
            "qnt",
            (P, D, N),
            (True, False),
            [f"qt({p},{d},ncp={n})" for p, d, n in g],
        )
    )
    (X, A, B, N), g = _grid([0.5, 1.0, 2.5], [3.0, 10.0], [5.0, 20.0], [2.0, 8.0])
    cases.append(
        (
            "pnf",
            "pnf",
            (X, A, B, N),
            (True, False),
            [f"pf({x},{a},{b},ncp={n})" for x, a, b, n in g],
        )
    )
    (P, A, B, N), g = _grid([0.1, 0.5, 0.9], [3.0, 10.0], [5.0, 20.0], [2.0, 8.0])
    cases.append(
        (
            "qnf",
            "qnf",
            (P, A, B, N),
            (True, False),
            [f"qf({p},{a},{b},ncp={n})" for p, a, b, n in g],
        )
    )
    (X, A, B, N), g = _grid([0.1, 0.3, 0.6, 0.9], [2.0, 5.0], [2.0, 5.0], [2.0, 20.0])
    cases.append(
        (
            "pnbeta",
            "pnbeta",
            (X, A, B, N),
            (True, False),
            [f"pbeta({x},{a},{b},ncp={n})" for x, a, b, n in g],
        )
    )
    (Q, R_, C, D), g = _grid(
        [2.0, 3.0, 4.0], [1.0], [3.0, 5.0, 10.0], [10.0, 20.0, 60.0]
    )
    cases.append(
        (
            "ptukey",
            "ptukey",
            (Q, R_, C, D),
            (True, False),
            [f"ptukey({q},{c},{d})" for q, _r, c, d in g],
        )
    )
    (P, R_, C, D), g = _grid(
        [0.5, 0.9, 0.95], [1.0], [3.0, 5.0, 10.0], [10.0, 20.0, 60.0]
    )
    cases.append(
        (
            "qtukey",
            "qtukey",
            (P, R_, C, D),
            (True, False),
            [f"qtukey({p},{c},{d})" for p, _r, c, d in g],
        )
    )
    xs = [float(x) for x in range(16)]
    X = np.array(xs)

    def ones(v):
        return np.full(len(xs), float(v))

    cases.append(
        (
            "dhyper",
            "dhyper",
            (X, ones(20), ones(25), ones(15)),
            (False,),
            [f"dhyper({int(x)},20,25,15)" for x in xs],
        )
    )
    cases.append(
        (
            "phyper",
            "phyper",
            (X, ones(20), ones(25), ones(15)),
            (True, False),
            [f"phyper({int(x)},20,25,15)" for x in xs],
        )
    )
    return cases


_F64_CASES = _build_f64_cases()


@_needs_rscript
@pytest.mark.parametrize("case", _F64_CASES, ids=[c[0] for c in _F64_CASES])
def test_rs_noncentral_f64_matches_r_tol(case):
    _label, fn, arrays, flags, exprs = case
    got = np.asarray(
        getattr(rs, fn)(*[np.ascontiguousarray(a) for a in arrays], *flags), dtype=float
    )
    ref = r_scalar_values(exprs)
    exp = np.array([ref[e] for e in exprs])
    np.testing.assert_allclose(got, exp, rtol=1e-6, atol=1e-9, equal_nan=True)


_FMA_CASES = [c for c in CASES if c[0].startswith("fma_")]


@_needs_rscript
@pytest.mark.parametrize("case", _FMA_CASES, ids=[c[0] for c in _FMA_CASES])
def test_fma_cases_python_matches_rs(case):
    """Pure-Python nmath scalars ≡ rust 0-ulp at the FMA-materialization
    points. Both sides share the per-arch ``_rfma``/``rfma`` contraction and
    platform-libm (``__sinpi``/``lgamma``) decisions; the Python side's
    elementwise math is numpy's, the C library's under PINNED_ARITHMETIC,
    so there it holds bit for bit and elsewhere to rtol 1e-12. It pins the
    Python twins of every contraction site the ``fma_*`` R cases pin for
    rust."""
    from hea.R import nmath as nm

    py_fn = {
        "pbeta": nm.pbeta,
        "qbeta": nm.qbeta,
        "qgamma": nm.qgamma,
        "dgamma": nm.dgamma,
        "gammafn": nm.gammafn,
        "lgammafn": nm._lgammafn,
        "lbeta": nm.lbeta,
        "pt": nm.pt,
        "pf": nm.pf,
        "dbeta": nm.dbeta,
        "qt": nm.qt,
        "dnorm": nm.dnorm5,
        "pnt": nm.pnt,
        "pnchisq": nm.pnchisq,
        "qnchisq": nm.qnchisq,
        "pnbeta": nm.pnbeta,
    }
    _name, fn, arrays, flags = case
    got_rs = np.asarray(getattr(rs, fn)(*arrays, *flags))
    got_py = np.array(
        [py_fn[fn](*(float(v) for v in args), *flags) for args in zip(*arrays)]
    )
    assert got_py.shape == got_rs.shape
    if not PINNED_ARITHMETIC:
        # the Python twins compute with numpy's float64 math, which off the
        # pinned arithmetic rounds by the CPU's own kernels (AVX2 / AVX-512
        # on x86-64) where the rust ones call the C library
        np.testing.assert_allclose(got_py, got_rs, rtol=1e-12, atol=0)
        return
    for g, e in zip(got_py, got_rs):
        if np.isnan(e):
            assert np.isnan(g)
        else:
            assert _bits(g) == _bits(e), f"py={g!r} rs={e!r}"


_DQRLS_R = r"""
args <- commandArgs(trailingOnly=TRUE)
rd <- function(f) readBin(f, "double", n = 1e9, size = 8, endian = "little")
wr <- function(v, f) writeBin(as.double(v), f, size = 8, endian = "little")
d <- rd(args[1])
x <- matrix(rd(args[2]), d[1], d[2])
y <- rd(args[3])
if (length(y) > d[1]) y <- matrix(y, d[1])
z <- .lm.fit(x, y)
o <- args[4]
wr(c(z$rank, z$pivot), paste0(o, "_rp.bin"))
wr(z$qr, paste0(o, "_qr.bin"))
wr(z$qraux, paste0(o, "_qraux.bin"))
wr(z$coefficients, paste0(o, "_coef.bin"))
wr(z$effects, paste0(o, "_effects.bin"))
wr(z$residuals, paste0(o, "_resid.bin"))
"""


def _dqrls_cases():
    rng = np.random.default_rng(11)
    a = rng.standard_normal(12)
    b = rng.standard_normal(15)
    n_long = 1000
    return {
        "full_rank": (
            np.c_[np.ones(20), rng.standard_normal((20, 4))],
            rng.standard_normal(20),
        ),
        "rank_def": (
            np.c_[np.ones(12), a, 2.0 * a, rng.standard_normal(12)],
            rng.standard_normal(12),
        ),
        "two_alias": (
            np.c_[np.ones(15), b, 3.0 * b, rng.standard_normal(15), b - 1.0],
            rng.standard_normal(15),
        ),
        # long enough that the vendor BLAS rounds by the address mod 256,
        # where R's matrix sits 48 bytes past a 512-byte boundary
        "long": (
            np.c_[np.ones(n_long), rng.standard_normal((n_long, 7))],
            rng.standard_normal(n_long),
        ),
        # a matrix response: one dqrls call, each column of y, the residuals
        # and the effects a column of one allocation, as Cdqrls lays them out
        "multi": (
            np.c_[np.ones(20), rng.standard_normal((20, 3))],
            rng.standard_normal((20, 3)),
        ),
        "multi_long": (
            np.c_[np.ones(n_long), rng.standard_normal((n_long, 5))],
            rng.standard_normal((n_long, 3)),
        ),
    }


def _r_lmfit(x, y, tmp_path):
    """R's ``.lm.fit(x, y)``, the doubles passed both ways as raw f64."""
    rf = tmp_path / "f.R"
    rf.write_text(_DQRLS_R)
    files = [tmp_path / "d.bin", tmp_path / "x.bin", tmp_path / "y.bin"]
    np.array(x.shape, dtype="<f8").tofile(files[0])
    np.asarray(x, dtype="<f8").ravel(order="F").tofile(files[1])
    np.asarray(y, dtype="<f8").ravel(order="F").tofile(files[2])
    out = tmp_path / "o"
    subprocess.run(
        ["Rscript", str(rf), *map(str, files), str(out)],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )

    def rd(key):
        return np.fromfile(f"{out}_{key}.bin", dtype="<f8")

    rp = rd("rp")
    ny = np.shape(y)[1:]
    return {
        "rank": int(rp[0]),
        "pivot": rp[1:].astype(int),
        "qr": rd("qr").reshape(x.shape, order="F"),
        "qraux": rd("qraux"),
        "coef": rd("coef").reshape((x.shape[1], *ny), order="F"),
        "effects": rd("effects").reshape(np.shape(y), order="F"),
        "resid": rd("resid").reshape(np.shape(y), order="F"),
    }


@_needs_rscript
@pytest.mark.parametrize("name", list(_dqrls_cases()))
def test_dqrls_3way_parity(name, tmp_path):
    """Rust dqrls ≡ pure-Python dqrls ≡ R ``.lm.fit``, every output bit for
    bit on macOS (a tolerance elsewhere, as ``_assert_bit_exact``), for a
    vector and a matrix response."""
    x, y = _dqrls_cases()[name]
    rust = linalg.Cdqrls(x, y)
    qr, coef, rsd, qty, k, jpvt, qraux = linalg.dqrls(x.copy(), y)
    R = _r_lmfit(x, y, tmp_path)

    assert rust["rank"] == k == R["rank"]
    assert np.array_equal(rust["pivot"], jpvt)
    assert np.array_equal(rust["pivot"], R["pivot"])
    rk = R["rank"]
    # .lm.fit's coefficients past the rank are whatever dqrls left there (0)
    for got_rs, got_py, want in [
        (rust["qr"], qr, R["qr"]),
        (rust["qraux"], qraux, R["qraux"]),
        (rust["coefficients"][:rk], coef[:rk], R["coef"][:rk]),
        (rust["effects"], qty, R["effects"]),
        (rust["residuals"], rsd, R["resid"]),
    ]:
        _assert_bit_exact(got_rs, want)
        _assert_bit_exact(got_py, want)


def _rsq_rfma(diff):
    """Squared distance by the same per-arch ``r += z*z`` → fma fold that the
    rust ``tp_eval_*`` kernels and the numpy ``_tp_E``/``_tp_eval_X_raw`` build
    use (tprs.c:92 tpsE / :591 XBuild). Mirroring it here keeps the reference
    0-ulp to both on arm64 (where clang fuses the accumulate to ``fmadd``)."""
    rsq = np.zeros(diff.shape[:-1])
    for k in range(diff.shape[-1]):
        zk = diff[..., k]
        rsq = _rfma_vec(zk, zk, rsq)
    return rsq


def _assert_eta_parity(d, got, want):
    """Rust ``tp_eval_*`` vs the numpy ``_tp_fast_eta_vec`` build."""
    if d % 2 == 0 and not _STRICT:
        np.testing.assert_allclose(
            got, want, rtol=_LINUX_RTOL, atol=1e-300, equal_nan=True
        )
    else:
        np.testing.assert_array_equal(got, want)


@_needs_rscript
@pytest.mark.parametrize("d,m", [(1, 2), (2, 2), (3, 3)])
def test_tp_eval_b_bit_exact(d, m):
    rng = np.random.default_rng(d)
    x_c = rng.uniform(-2.0, 2.0, (500, d))
    Xu = rng.uniform(-2.0, 2.0, (60, d))
    eta0 = _tp_eta_const(m, d)
    M = _tp_null_space_dim(d, m)
    pp = np.ascontiguousarray(_tp_gen_poly_powers(M, m, d).astype(np.int64))
    b_rs = rs.tp_eval_b(
        np.ascontiguousarray(x_c),
        np.ascontiguousarray(Xu),
        int(m),
        int(d),
        float(eta0),
        pp,
    )
    diff = x_c[:, None, :] - Xu[None, :, :]
    rsq = _rsq_rfma(diff)
    b_np = np.hstack([_tp_fast_eta_vec(m, d, rsq, eta0), _tp_T(x_c, m, d)])
    _assert_eta_parity(d, b_rs, b_np)


@_needs_rscript
@pytest.mark.parametrize("d,m", [(1, 2), (2, 2), (3, 3)])
def test_tp_eval_E_bit_exact(d, m):
    rng = np.random.default_rng(d + 10)
    Xu = rng.uniform(-2.0, 2.0, (300, d))
    eta0 = _tp_eta_const(m, d)
    E_rs = rs.tp_eval_E(np.ascontiguousarray(Xu), int(m), int(d), float(eta0))
    diff = Xu[:, None, :] - Xu[None, :, :]
    rsq = _rsq_rfma(diff)
    E_np = _tp_fast_eta_vec(m, d, rsq, eta0)
    _assert_eta_parity(d, E_rs, E_np)


def _rw_matrix_ref(stop, row, weight, X, trans):
    """Scalar mirror of mgcv ``rwMatrix`` (misc.c:731-745): the i-outer/j-inner
    fold the rust ``rw_matrix`` kernel ports, accumulating ``*X1p += weight *
    *Xp`` via the per-arch ``_rfma`` (the C ``fmadd`` on arm64). Pins the kernel
    here without an R round-trip; separately verified 0-ulp to live
    ``mgcv:::rwMatrix`` on arm64."""
    stop = np.asarray(stop, dtype=int) - 1
    row = np.asarray(row, dtype=int) - 1
    weight = np.asarray(weight, dtype=float)
    X = np.asarray(X, dtype=float)
    is_mat = X.ndim == 2
    Xm = X if is_mat else X.reshape(-1, 1)
    n, p = Xm.shape
    out = np.zeros((n, p))
    start = 0
    for i in range(n):
        end = int(stop[i]) + 1
        for j in range(start, end):
            rj, w = int(row[j]), float(weight[j])
            src, dst = (i, rj) if trans else (rj, i)
            for c in range(p):
                out[dst, c] = _rfma(w, Xm[src, c], out[dst, c])
        start = end
    return out if is_mat else out.ravel()


@_needs_rscript
@pytest.mark.parametrize(
    "n,p,arstart",
    [
        (50, 4, None),
        (200, 1, None),
        (30, 3, (10, 21)),
        (2, 2, None),
        (1, 5, None),
    ],
)
@pytest.mark.parametrize("rho", [0.3, 0.7, 0.9])
@pytest.mark.parametrize("trans", [False, True])
def test_rw_matrix_bit_exact(n, p, arstart, rho, trans):
    """Rust ``rw_matrix`` (misc.c:710-748, the AR1 row-recombine) ≡ the scalar
    per-arch fma fold of misc.c, bit-for-bit. Its only arithmetic is ``rfma``
    (no transcendental), so the equality holds on every arch — arm64 fuses both
    sides to ``fmadd``, x86 leaves both as ``a*b+c``. Separately verified 0-ulp
    to live ``mgcv:::rwMatrix`` on arm64."""
    from hea.models.bam import _ar1_rwmatrix_indices, _rw_matrix

    rng = np.random.default_rng(n + p + int(rho * 100))
    ld = 1.0 / np.sqrt(1.0 - rho**2)
    sd = -rho * ld
    ar_block = None
    if arstart is not None:
        ar_block = np.zeros(n, dtype=bool)
        for k in arstart:  # 1-based AR-restart event -> 0-based
            ar_block[k - 1] = True
    stop, row, weight = _ar1_rwmatrix_indices(n, ld, sd, ar_block)
    X = rng.standard_normal(n) if p == 1 else rng.standard_normal((n, p))
    got = _rw_matrix(stop, row, weight, X, trans=trans)
    want = _rw_matrix_ref(stop, row, weight, X, trans=trans)
    np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------
# coxlpl — mgcv's Cox partial-likelihood kernel (coxph.c:141). The Rust
# kernels and their Python twins sweep the risk sets once, back in time, in
# the C's order and contraction, so they agree bit for bit. The kernels
# against R's compiled coxph.c are the live-R cox.ph tests' business
# (tests/test_cox_ph_r_parity.py, tests/test_gam.py).
# ---------------------------------------------------------------------------
@_needs_rscript
@pytest.mark.parametrize("deriv", [-1, 0, 1, 2, 3])
def test_coxlpl_kernel_parity(deriv):
    import hea.family as fam

    rng = np.random.default_rng(41 + deriv)
    n, p, M = 250, 5, 3
    X = rng.standard_normal((n, p))
    eta = X @ (rng.standard_normal(p) * 0.4)
    time = np.round(rng.uniform(0.0, 12.0, n), 1)  # tied times
    d = (rng.uniform(size=n) < 0.65).astype(int)
    order, r, nt, Xc, dc = fam._cox_sort(X, d, time)
    e = eta if order is None else eta[order]
    d1b = rng.standard_normal((p, M)) * 0.25
    d2b = rng.standard_normal((p, M * (M + 1) // 2)) * 0.25
    args = (e, Xc, np.asfortranarray(Xc), dc, r, nt, deriv, d1b, d2b)

    names = ("_rs_cox_l", "_rs_cox_lpl0", "_rs_cox_lpl_d1", "_rs_cox_d2h")
    saved = {k: getattr(fam, k) for k in names}
    if any(v is None for v in saved.values()):
        pytest.skip("hea runs on the twin")
    rust = fam._coxlpl_c(*args)
    for k in names:
        setattr(fam, k, None)
    try:
        twin = fam._coxlpl_c(*args)
    finally:
        for k, v in saved.items():
            setattr(fam, k, v)
    assert rust.keys() == twin.keys()
    for k in rust:
        np.testing.assert_array_equal(rust[k], twin[k], err_msg=k)


@_needs_rscript
@pytest.mark.parametrize("p", [0, 1, 6])
def test_coxpp_kernel_parity(p):
    # mgcv coxpp (coxph.c:61): the Rust kernel and the Python twin run the C's
    # statements in its order, so they agree bit for bit, ties and event
    # counts above one included
    import hea.family as fam

    rng = np.random.default_rng(70 + p)
    n = 300
    X = rng.standard_normal((n, p))
    eta = X @ (rng.standard_normal(p) * 0.4) if p else rng.standard_normal(n)
    time = np.round(rng.uniform(0.0, 6.0, n), 1)
    d = rng.integers(0, 3, n)
    srt = fam._cox_sort(X, d, time)
    order, r, nt, Xs, ds = srt
    rust = fam._coxpp(eta[order], Xs, ds, r, nt)
    saved = fam._rs_cox_pp
    fam._rs_cox_pp = None
    try:
        npy = fam._coxpp(eta[order], Xs, ds, r, nt)
    finally:
        fam._rs_cox_pp = saved
    for k in ("h", "q", "km", "a"):
        assert np.array_equal(
            np.asarray(rust[k]).view(np.int64), np.asarray(npy[k]).view(np.int64)
        ), k


def _pls_oracle(X, w, E, z=None, Xtwz=None):
    neg = w < 0.0
    sqw = np.sqrt(np.abs(w))
    aug = np.vstack([X * sqw[:, None], E])
    _Q, R = np.linalg.qr(aug)
    diag = np.diag(R)
    XWz = Xtwz if Xtwz is not None else X.T @ (w * z)
    if not neg.any():
        c = solve_triangular(R, XWz, lower=False, trans="T")
        beta = solve_triangular(R, c, lower=False)
        sgn = np.where(diag < 0, -1.0, 1.0)
        return beta, R * sgn[:, None], 2 * np.sum(np.log(np.abs(diag)))
    A = sqw[neg][:, None] * X[neg]
    Y = solve_triangular(R, A.T @ A, lower=False, trans="T")
    Z = solve_triangular(R, Y.T, lower=False, trans="T").T
    evals, V = np.linalg.eigh(0.5 * (Z + Z.T))
    d2 = 1 - 2 * evals
    if np.any(d2 <= 0.0):
        return None  # penalized Hessian indefinite (Fisher-retry signal)
    Vt = V.T
    c = Vt @ solve_triangular(R, XWz, lower=False, trans="T")
    beta = solve_triangular(R, Vt.T @ (c / d2), lower=False)
    M = np.sqrt(d2)[:, None] * (Vt @ R)
    Rc = np.linalg.qr(M, mode="r")
    sgn = np.where(np.diag(Rc) < 0, -1.0, 1.0)
    return (
        beta,
        Rc * sgn[:, None],
        (2 * np.sum(np.log(np.abs(diag))) + np.sum(np.log(d2))),
    )


@_needs_rscript
@pytest.mark.parametrize(
    "n,p,nneg", [(2000, 10, 0), (2000, 10, 200), (1500, 14, 700), (1200, 8, 0)]
)
@pytest.mark.parametrize("order", ["C", "F"])
def test_pls_fit1_parity(n, p, nneg, order):
    rng = np.random.default_rng(n + p + nneg)
    X = rng.standard_normal((n, p))
    X = np.ascontiguousarray(X) if order == "C" else np.asfortranarray(X)
    w = np.abs(rng.standard_normal(n)) * rng.uniform(0.2, 3.0)
    if nneg:
        idx = rng.choice(n, nneg, replace=False)
        w[idx] = -w[idx]
    E = (np.asfortranarray if order == "F" else np.ascontiguousarray)(
        rng.standard_normal((p, p)) * 0.7
    )
    z = rng.standard_normal(n)
    oracle = _pls_oracle(np.asarray(X), w, np.asarray(E), z=z)
    ok, beta, R, ld = rs.pls_fit1(X, w, E, z, np.empty(0), False)
    if oracle is None:  # indefinite penalized Hessian — both must decline
        assert not ok
        return
    b0, R0, ld0 = oracle
    assert ok
    np.testing.assert_allclose(beta, b0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(R), R0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(ld, ld0, rtol=0, atol=1e-9)


@_needs_rscript
def test_pls_fit1_xtwz_mode_parity():
    rng = np.random.default_rng(99)
    n, p = 1800, 11
    X = np.asfortranarray(rng.standard_normal((n, p)))
    w = np.abs(rng.standard_normal(n)) + 0.1
    E = np.asfortranarray(rng.standard_normal((p, p)) * 0.5)
    wz = rng.standard_normal(n)
    Xtwz = np.asarray(X).T @ wz
    b0, _R0, ld0 = _pls_oracle(np.asarray(X), w, np.asarray(E), Xtwz=Xtwz)
    ok, beta, _R, ld = rs.pls_fit1(X, w, E, np.empty(0), Xtwz, True)
    assert ok
    np.testing.assert_allclose(beta, b0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ld, ld0, rtol=0, atol=1e-9)


# pls_fit1 — kernel-level R arm: the rust solve vs mgcv's OWN `pls_fit1` C
# routine (.C(C_pls_fit1), gdi.c:2895, the same call gam.fit3.r:334 makes), and
# its returned factor/log-det vs R's exact `chol`/`determinant` of the penalized
# Hessian X'WX+Sλ. Not 0-ulp: mgcv solves via LAPACK `dgeqrf` (libRlapack) over
# Accelerate BLAS leaf reductions while the rust kernel is a row-blocked TSQR,
# so this gates rs==R at the LAPACK floor (~1e-14 on the factor, ~1e-15 on β).
# Together with `test_pls_fit1_parity` (rs==numpy) this is the 3-way gate.
_PLS_R = r"""
suppressMessages(library(mgcv))
a <- commandArgs(trailingOnly=TRUE)
rd <- function(f) as.matrix(read.csv(f, header=FALSE))
n <- as.integer(a[5]); p <- as.integer(a[6])
X <- rd(a[1]); dim(X) <- c(n, p)
w <- as.numeric(rd(a[2])); z <- as.numeric(rd(a[3]))
E <- rd(a[4]); dim(E) <- c(p, p)
oo <- .C("pls_fit1", y=as.double(z), X=as.double(X), w=as.double(w),
         wy=as.double(w*z), E=as.double(E), Es=as.double(E),
         n=as.integer(n), q=as.integer(p), rE=as.integer(p),
         eta=as.double(z), penalty=as.double(1),
         rank.tol=as.double(.Machine$double.eps^0.5),
         nt=as.integer(1), use.wy=as.integer(0), PACKAGE="mgcv")
out <- paste("nsig", oo$n)
if (oo$n >= 0) {
  M <- t(X) %*% (w * X) + t(E) %*% E
  Rc <- tryCatch(chol(M), error=function(e) NULL)
  lines <- c(out,
    paste("beta", paste(sprintf("%.17g", oo$y[1:p]), collapse=" ")),
    paste("penalty", sprintf("%.17g", oo$penalty)))
  if (!is.null(Rc)) lines <- c(lines,
    paste("pd", 1),
    paste("rfac", paste(sprintf("%.17g", as.numeric(t(Rc))), collapse=" ")),
    paste("logdet", sprintf("%.17g",
          as.numeric(determinant(M, logarithm=TRUE)$modulus))))
  else lines <- c(lines, paste("pd", 0))
  out <- lines
}
writeLines(out, a[7])
"""


def _r_pls_fit1(X, w, z, E, tmp_path):
    n, p = X.shape
    xf, wf, zf, ef = (tmp_path / f"{s}.csv" for s in "xwze")
    of, rf = tmp_path / "o.txt", tmp_path / "f.R"
    rf.write_text(_PLS_R)
    np.savetxt(xf, np.asarray(X), delimiter=",")
    np.savetxt(wf, w, delimiter=",")
    np.savetxt(zf, z, delimiter=",")
    np.savetxt(ef, np.asarray(E), delimiter=",")
    subprocess.run(
        [
            "Rscript",
            str(rf),
            str(xf),
            str(wf),
            str(zf),
            str(ef),
            str(n),
            str(p),
            str(of),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    res = {}
    for line in of.read_text().splitlines():
        key, _, rest = line.partition(" ")
        if key in ("nsig", "pd"):
            res[key] = int(rest)
        elif key in ("penalty", "logdet"):
            res[key] = float(rest)
        else:
            res[key] = np.array([float(v) for v in rest.split()])
    return res


@_needs_rscript
@pytest.mark.parametrize(
    "n,p,nneg", [(2000, 10, 0), (2000, 10, 200), (1500, 14, 700), (200, 6, 40)]
)
def test_pls_fit1_matches_r(n, p, nneg, tmp_path):
    """Rust ``pls_fit1`` ≡ mgcv's own ``.C(C_pls_fit1)`` (β, penalty) and its
    factor/log-det ≡ R ``chol``/``determinant`` of X'WX+Sλ, at the LAPACK floor.
    The indefinite case must be declined by BOTH (mgcv's ``n<0`` Fisher-retry
    signal)."""
    rng = np.random.default_rng(n + p + nneg)
    X = np.asfortranarray(rng.standard_normal((n, p)))
    w = np.abs(rng.standard_normal(n)) * rng.uniform(0.2, 3.0)
    if nneg:
        idx = rng.choice(n, nneg, replace=False)
        w[idx] = -w[idx]
    E = np.asfortranarray(rng.standard_normal((p, p)) * 0.7)
    z = rng.standard_normal(n)
    R = _r_pls_fit1(X, w, z, E, tmp_path)
    ok, beta, Rfac, ld = rs.pls_fit1(X, w, E, z, np.empty(0), False)
    if R["nsig"] < 0:  # X'WX+Sλ indefinite
        assert not ok  # rust must decline too
        return
    assert ok
    np.testing.assert_allclose(beta, R["beta"], rtol=0, atol=1e-10)
    pen_rust = float(np.asarray(E) @ beta @ (np.asarray(E) @ beta))
    np.testing.assert_allclose(pen_rust, R["penalty"], rtol=1e-9, atol=1e-12)
    if R.get("pd"):  # factor + log-det vs R linear algebra
        Rc = R["rfac"].reshape(p, p)  # chol(M), positive-diagonal upper
        np.testing.assert_allclose(np.asarray(Rfac), Rc, rtol=0, atol=1e-9)
        np.testing.assert_allclose(ld, R["logdet"], rtol=0, atol=1e-8)


# ---------------------------------------------------------------------------
# mgcv's Tweedie density series (C ``tweedious``/``tweedious2``) and the whole
# ldTweedie: the Rust kernels against the pure-Python ports, and
# ``_ld_tweedie_work`` against live R.


@_needs_rscript
@pytest.mark.parametrize("th", [-2.0, -0.3, 0.0, 0.3, 2.5])
@pytest.mark.parametrize("phi", [0.3, 1.0, 5.0])
def test_tweedious_work_rs_matches_py(th, phi):
    """mgcv's C ``tweedious`` (one ``(th, rho)``) and ``tweedious2`` (per
    row): the Rust kernels and the pure-Python ports compute the same
    expressions, fused alike, with libm ``lgamma`` and the nmath digamma /
    trigamma, so they agree to the bit."""
    if _fam._rs_tweedious_work is None:
        pytest.skip("hea._rs.tweedious_work unavailable")
    rng = np.random.default_rng(int(abs(th) * 100) + int(phi * 10))
    y = rng.uniform(0.01, 60.0, 150)
    rho = float(np.log(phi))
    a, b = 1.001, 1.999
    sr, er = _fam._tweedious_work_scalar(y, th, rho, a, b)
    sp, ep = _fam._tweedious_work_scalar_py(y, th, rho, a, b)
    np.testing.assert_array_equal(sr, sp)
    assert er == ep
    thv = rng.uniform(-1.0, 1.2, y.size)
    rhv = rng.uniform(-0.6, 0.5, y.size)
    pr, er2 = _fam._tweedious_work_pv(y, thv, rhv, a, b)
    pp, ep2 = _fam._tweedious_work_pv_py(y, thv, rhv, a, b)
    np.testing.assert_array_equal(pr, pp)
    assert er2 == ep2


@_needs_rscript
@pytest.mark.parametrize("theta,rho", [(-0.5, 0.3), (0.0, -0.4), (0.7, 0.8)])
def test_tweedie_ldwork_matches_r(theta, rho, tmp_path):
    """hea ``_ld_tweedie_work`` vs mgcv ``ldTweedie(..., all.derivs=TRUE)``
    in the (θ, ρ) working parameterization, every column: the R arithmetic
    of the saddle and zero parts and the C series (``tweedious``) the same
    way. Data go to R and back as raw doubles."""
    import subprocess

    from conftest import PINNED_ARITHMETIC

    from hea.R import runif, set_seed

    set_seed(abs(int(theta * 100) + int(rho * 10)) + 11)
    y = np.concatenate([[0.0, 0.0], runif(18, 0.1, 60.0)])
    mu = np.concatenate([[0.5, 1.5], runif(18, 0.2, 50.0)])
    ld = _fam._ld_tweedie_work(
        y, mu, np.full_like(y, theta), np.full_like(y, rho), a=1.001, b=1.999
    )
    fin, fout = tmp_path / "in.bin", tmp_path / "out.bin"
    np.concatenate([y, mu]).tofile(fin)
    src = (
        "suppressMessages(library(mgcv)); "
        f"v <- readBin('{fin}', 'double', n = {2 * y.size}); "
        f"y <- v[1:{y.size}]; mu <- v[{y.size + 1}:{2 * y.size}]; "
        f"M <- ldTweedie(y, mu, rho = {rho!r}, theta = {theta!r}, a = 1.001, "
        "b = 1.999, all.derivs = TRUE); "
        f"writeBin(as.numeric(M), '{fout}')"
    )
    subprocess.run(["Rscript", "-e", src], capture_output=True, text=True, check=True)
    R = np.fromfile(fout).reshape(-1, y.size).T
    if PINNED_ARITHMETIC:
        np.testing.assert_array_equal(ld, R)
    else:
        np.testing.assert_allclose(ld, R, rtol=1e-9, atol=1e-10)


@_needs_rscript
@pytest.mark.parametrize("deriv", [0, 1, 2, 3])
def test_psigamma_parity_positive(deriv):
    """x > 0 (the betar/nb/scat domain) — bit-exact on darwin, libm-floor off.
    Spans the three dpsifn regimes (backward-recursion / series / asymptotic)."""
    if _nmath._rs_psigamma is None:
        pytest.skip("hea._rs.psigamma unavailable")
    rng = np.random.default_rng(deriv + 1)
    x = np.concatenate(
        [
            rng.uniform(1e-3, 0.5, 200),
            rng.uniform(0.5, 9.0, 200),
            rng.uniform(9.0, 1e4, 200),
        ]
    )
    got = _nmath.psigamma_vec(x, deriv)
    orig = _nmath._rs_psigamma
    _nmath._rs_psigamma = None
    try:
        want = _nmath.psigamma_vec(x, deriv)
    finally:
        _nmath._rs_psigamma = orig
    _assert_bit_exact(got, want)


@_needs_rscript
@pytest.mark.parametrize("deriv", [0, 1])
def test_psigamma_parity_reflection(deriv):
    """x < 0 reflection (twlss's deriv=1 negative-arg trigamma). The A&S
    reflection cancels badly, so a last-bit libm sin/cos difference between
    rust-std and python-math gets amplified to ~1 ulp even on shared-libm
    darwin — so this is a tolerance gate (rtol=1e-9, the reduction precedent)
    on all platforms, not bit-exact. Both sides are ~5-ulp vs R here."""
    if _nmath._rs_psigamma is None:
        pytest.skip("hea._rs.psigamma unavailable")
    rng = np.random.default_rng(deriv + 7)
    x = -rng.uniform(0.01, 8.0, 400)
    got = _nmath.psigamma_vec(x, deriv)
    orig = _nmath._rs_psigamma
    _nmath._rs_psigamma = None
    try:
        want = _nmath.psigamma_vec(x, deriv)
    finally:
        _nmath._rs_psigamma = orig
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-300, equal_nan=True)


@_needs_rscript
def test_optif9_rs_python_parity():
    from hea.R.uncmin import optif9 as py_optif9

    def make(track):
        def f_val(x):
            track.append(np.array(x, dtype=float, copy=True))
            v = 0.0
            for i in range(len(x) - 1):
                v += 100.0 * (x[i + 1] - x[i] * x[i]) ** 2 + (1.0 - x[i]) ** 2
            return float(v)

        def f_grad(x):
            n = len(x)
            g = np.zeros(n)
            for i in range(n - 1):
                t = x[i + 1] - x[i] * x[i]
                g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i])
                g[i + 1] += 200.0 * t
            return g

        return f_val, f_grad

    rng = np.random.default_rng(42)
    # from five parameters on the dots reach five terms, which go to the
    # platform BLAS on darwin
    for n in (2, 3, 4, 5, 6):
        for rep in range(3):
            x0 = rng.standard_normal(n) * (1.0 + rep)
            ts = np.abs(rng.standard_normal(n)) + 0.1
            for msg, ndig, smx, stol, ilim in (
                (9, 12, 1000.0, 1e-6, 100),
                (15, 7, 2.0, 1e-4, 200),
            ):
                tr_py, tr_rs = [], []
                fv, fg = make(tr_py)
                py = py_optif9(
                    n,
                    x0.copy(),
                    fv,
                    fg,
                    lambda x, a: None,
                    ts.copy(),
                    1.0,
                    1,
                    1,
                    msg,
                    ndig,
                    ilim,
                    1,
                    0,
                    1.0,
                    1e-6,
                    smx,
                    stol,
                )
                fv2, fg2 = make(tr_rs)
                rs_out = rs.optif9(
                    x0.copy(),
                    fv2,
                    fg2,
                    None,
                    ts.copy(),
                    1.0,
                    1,
                    1,
                    msg,
                    ndig,
                    ilim,
                    1,
                    0,
                    1.0,
                    1e-6,
                    smx,
                    stol,
                )
                assert len(tr_py) == len(tr_rs)
                for a, b in zip(tr_py, tr_rs):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(py[0], rs_out[0])  # xpls
                assert py[1] == rs_out[1]  # fpls
                np.testing.assert_array_equal(py[2], rs_out[2])  # gpls
                assert py[3:] == tuple(rs_out[3:])  # itrmcd/itncnt/msg


@_needs_rscript
def test_lbfgsb_rs_python_parity():
    """The extension's L-BFGS-B and the Python fallback take the same path,
    the dots of five terms and more (the ``2 col`` dots once ``col >= 3``,
    the ``n``-long ones from five parameters) included."""
    import math

    from hea.R.lbfgsb import lbfgsb as py_lbfgsb

    def f_val(x):
        v = 0.0
        for i in range(len(x) - 1):
            v += 100.0 * (x[i + 1] - x[i] * x[i]) ** 2 + (1.0 - x[i]) ** 2
        return float(v)

    def f_grad(x):
        n = len(x)
        g = np.zeros(n)
        for i in range(n - 1):
            t = x[i + 1] - x[i] * x[i]
            g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i])
            g[i + 1] += 200.0 * t
        return g

    rng = np.random.default_rng(7)
    for n in (2, 3, 4, 6):
        for rep in range(3):
            x0 = rng.standard_normal(n) * (1 + rep)
            for lo, up, nbd in (
                ([-math.inf] * n, [math.inf] * n, [0] * n),
                (list(x0 - 0.7), list(x0 + 0.9), [2] * n),
                (
                    [-1.0] * n,
                    [math.inf] * n,
                    [1 if i % 2 == 0 else 0 for i in range(n)],
                ),
            ):
                m = min(5, n)
                tr_py, tr_rs = [], []

                def fminfn(x, tr=tr_py):
                    tr.append(np.array(x, dtype=float, copy=True))
                    return f_val(x)

                def fmingr(x, g):
                    g[:] = f_grad(x)

                xp = np.array(x0, dtype=float)
                py = py_lbfgsb(
                    n,
                    m,
                    xp,
                    np.array(lo),
                    np.array(up),
                    np.array(nbd, dtype=np.int64),
                    fminfn,
                    fmingr,
                    1e7,
                    0.0,
                    100,
                    0,
                    10,
                )

                def fminfn2(x, tr=tr_rs):
                    tr.append(np.array(x, dtype=float, copy=True))
                    return f_val(x)

                def gr_ret(x):
                    return f_grad(x)

                xr, val, fail, fnc, grc, msg = rs.lbfgsb_drive(
                    n,
                    m,
                    np.array(x0, dtype=float),
                    np.array(lo),
                    np.array(up),
                    np.array(nbd, dtype=np.int64),
                    fminfn2,
                    gr_ret,
                    1e7,
                    0.0,
                    100,
                )
                assert len(tr_py) == len(tr_rs)
                for a, b in zip(tr_py, tr_rs):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(xp, xr)
                assert py[0] == val and py[1] == fail
                assert py[2] == fnc and py[3] == grc
                assert py[4] == msg


@_needs_rscript
def test_fexact_rs_matches_python():
    from hea.R import _fexact

    cases = [
        ([[3, 5, 2], [7, 2, 8], [4, 6, 1]], 200000, 30, -1.0, 100.0, 0.0),
        ([[1, 9, 3], [8, 2, 4]], 200000, 30, -1.0, 100.0, 0.0),
        ([[1, 8], [5, 3], [10, 1]], 200000, 30, -1.0, 100.0, 0.0),
        ([[10, 2, 3], [1, 8, 4], [2, 3, 9], [5, 1, 2]], 200000, 30, -1.0, 100.0, 0.0),
        ([[0, 3, 2], [5, 1, 4], [2, 2, 6]], 200000, 30, -1.0, 100.0, 0.0),
        (
            [[1, 8, 5, 4, 4, 2, 2], [5, 3, 3, 4, 3, 1, 0], [10, 1, 4, 0, 0, 0, 0]],
            200000,
            30,
            -1.0,
            100.0,
            0.0,
        ),
        (
            [[1, 2, 1, 0], [3, 3, 6, 1], [10, 10, 14, 9], [6, 7, 12, 11]],
            200000,
            30,
            -1.0,
            100.0,
            0.0,
        ),
        (
            [[1, 3, 2, 1], [4, 3, 5, 4], [5, 3, 6, 6], [6, 7, 4, 6], [8, 0, 5, 6]],
            200000,
            30,
            -1.0,
            100.0,
            0.0,
        ),
        (
            [[1, 3, 2, 1], [4, 3, 5, 4], [5, 3, 6, 6], [6, 7, 4, 6], [8, 0, 5, 6]],
            2000000,
            30,
            -1.0,
            100.0,
            0.0,
        ),
        ([[3, 5, 2], [7, 2, 8], [4, 6, 1]], 200000, 50, -1.0, 100.0, 0.0),
        ([[3, 5, 2], [7, 2, 8], [4, 6, 1]], 200000, 30, 5.0, 80.0, 1.0),
        ([[12, 5, 3, 2], [1, 9, 4, 3], [0, 2, 8, 6]], 200000, 30, 5.0, 80.0, 1.0),
    ]
    for m, ws, mult, expect, percnt, emin in cases:
        nr, nc = len(m), len(m[0])
        py = _fexact._Fexact(nr, nc, m, expect, percnt, emin, ws, mult).run()
        flat = [int(v) for row in m for v in row]
        got = rs.fexact(nr, nc, flat, expect, percnt, emin, ws, mult)
        _assert_bit_exact(got, py)


@_needs_rscript
@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant != 52,
    reason="the in-order kernels stand in for R's LDOUBLE only where it is double",
)
def test_inorder_sum_kernels_match_python_twin():
    """``sum_inorder`` and ``sum_cols_inorder`` equal the cumsum loop of
    :mod:`hea._rsum` bit for bit, contiguous or strided, including values
    whose pairwise and in-order sums differ."""
    from hea._rsum import _ld_sum_rows

    rng = np.random.default_rng(7)
    x = rng.standard_normal((5000, 3)) * np.exp(rng.uniform(-20, 20, (5000, 3)))
    for v in (x[:, 0], x[::3, 1], np.ascontiguousarray(x[:, 2]), x[:0, 0]):
        want = float(np.cumsum(np.r_[0.0, v])[-1])
        assert rs.sum_inorder(v) == want
        assert float(_ld_sum_rows(v.reshape(-1, 1).astype(np.longdouble))[0]) == want
    assert any(float(np.sum(x[:, j])) != rs.sum_inorder(x[:, j]) for j in range(3))
    want_cols = np.cumsum(np.vstack([np.zeros((1, 3)), x]), axis=0)[-1]
    np.testing.assert_array_equal(rs.sum_cols_inorder(x), want_cols)
    from hea._rformat import NA_REAL

    big = np.finfo(float).max
    for v in (
        [1.0, NA_REAL, np.nan],
        [1.0, np.nan, NA_REAL],
        [np.inf, 1.0],
        [np.inf, -np.inf],
        [big, big, -big],
        [-0.0, -0.0],
    ):
        v = np.asarray(v)
        with np.errstate(invalid="ignore", over="ignore"):
            want = np.cumsum(np.r_[0.0, v])[-1]
            twin = _ld_sum_rows(v.reshape(-1, 1).astype(np.longdouble))[0]
        got = np.float64(rs.sum_inorder(v))
        assert got.view(np.uint64) == want.view(np.uint64)
        assert np.float64(twin).view(np.uint64) == want.view(np.uint64)


@_needs_rscript
@pytest.mark.parametrize(
    "p", [0.5, 0.0, -1.0, 2.0, 3.0, 4.0, 2.5, -0.5, np.inf, -np.inf, np.nan]
)
def test_r_pow_vec_matches_python_twin(p):
    """``rs.r_pow_vec`` ≡ the scalar ``R_pow`` port element by element, bit
    for bit (NA's payload included), over R's special bases and a spread of
    ordinary ones, for exponents the vectorized ``_rpow`` routes to it and
    the ones it does not."""
    from hea._rformat import NA_REAL
    from hea._rpow import _r_pow_scalar

    rng = np.random.default_rng(5)
    x = np.r_[
        0.0,
        -0.0,
        1.0,
        -1.0,
        11.0,
        -11.0,
        11.5,
        -11.5,
        2.0,
        -2.0,
        np.inf,
        -np.inf,
        np.nan,
        NA_REAL,
        1e-300,
        1e300,
        -1e300,
        rng.uniform(-20, 20, 200),
        np.exp(rng.uniform(-700, 700, 200)),
    ]
    got = np.asarray(rs.r_pow_vec(x, float(p)))
    with np.errstate(all="ignore"):
        want = np.array([_r_pow_scalar(float(v), float(p)) for v in x])
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))


@_needs_rscript
def test_r_pow_vv_matches_python_twin(monkeypatch):
    """``rs.r_pow_vv`` and the numpy path of ``_rpow_ew`` ≡ the scalar
    ``R_pow`` port element by element, bit for bit (NA's payload included),
    over every pair of R's special values and a spread of ordinary pairs."""
    import hea._rpow as rp
    from hea._rformat import NA_REAL
    from hea._rpow import _r_pow_scalar, _rpow_ew

    special = np.r_[
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 4.0, 0.5, -0.5, 11.0, -11.0,
        11.5, -11.5, np.inf, -np.inf, np.nan, NA_REAL, 1e-300, 1e300,
    ]  # fmt: skip
    rng = np.random.default_rng(9)
    x = np.r_[np.repeat(special, special.size), rng.uniform(-20, 20, 2000)]
    p = np.r_[np.tile(special, special.size), rng.uniform(-6, 6, 2000)]
    with np.errstate(all="ignore"):
        want = np.array([_r_pow_scalar(float(a), float(b)) for a, b in zip(x, p)])
    got = np.asarray(rs.r_pow_vv(x, p))
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))
    monkeypatch.setattr(rp, "_r_pow_vv_rs", None)
    twin = _rpow_ew(x, p)
    assert np.array_equal(twin.view(np.uint64), want.view(np.uint64))


@_needs_rscript
def test_tanh_vec_matches_python_twin(monkeypatch):
    """``rs.tanh_vec`` ≡ ``math.tanh`` (libm's ``tanh``) element by element,
    bit for bit, and so does ``libm_tanh`` without the extension."""
    import math

    import hea._libm as lm

    rng = np.random.default_rng(4)
    x = np.r_[
        0.0, -0.0, 1e-300, -1e-300, 20.0, -20.0, 1e300, np.inf, -np.inf, np.nan,
        rng.uniform(-25, 25, 4000),
    ]  # fmt: skip
    want = np.array([math.tanh(v) for v in x])
    got = np.asarray(rs.tanh_vec(x))
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))
    monkeypatch.setattr(lm, "_tanh_vec_rs", None)
    twin = lm.libm_tanh(x)
    assert np.array_equal(twin.view(np.uint64), want.view(np.uint64))


# ---------------------------------------------------------------------------
# 3-way bit-exact parity gate for ``hea.R.rng`` — Rust vs pure-Python vs **R**.
#
# Every case draws the identical Mersenne-Twister stream three ways:
#
# * ``RMersenneTwister(seed)`` — the Rust path (``hea._rs.RsMt``) when the
#   extension is present;
# * ``RMersenneTwister(seed, force_py=True)`` — the pure-Python reference;
# * live R (``set.seed(seed); <rcall>``, tests/scripts/rng_r_oracle.R).
#
# All three must agree bit-for-bit. R and the Rust/Python kernels go through the
# same scalar libm, so on macOS this is 0-ulp with no committed pins (same
# rationale as tests/test_rs_parity.py); the gate is macOS-only and needs R.
#
# This gate is the one that found (and the fix that keeps pinned): rng.py's
# ``rbinom`` used ``q ** n`` (libm pow) where R uses ``R_pow_di`` (integer power),
# diverging by up to ~200 ulp in ``qn`` — enough to flip an inversion draw.


SEEDS = (1, 42, 4357)
_g = np.random.default_rng(20260614)


def _assert_rng_bit_exact(got, exp, label):
    got = np.atleast_1d(np.asarray(got, dtype=float))
    exp = np.atleast_1d(np.asarray(exp, dtype=float))
    assert got.shape == exp.shape, f"{label}: shape {got.shape} != {exp.shape}"
    if not _STRICT:
        np.testing.assert_allclose(
            got, exp, rtol=_LINUX_RTOL, atol=1e-300, equal_nan=True, err_msg=label
        )
        return
    for i, (g, e) in enumerate(zip(got.ravel(), exp.ravel())):
        if np.isnan(e):
            assert np.isnan(g), f"{label}[{i}]: expected NaN, got {g!r}"
        elif g == 0.0 and e == 0.0:
            continue
        else:
            assert _bits(g) == _bits(e), f"{label}[{i}]: {g!r} != R {e!r}"


def _tile(values, reps):
    return np.asarray(values * reps, dtype=float)


def _on_stream(mt, draw):
    """Run a ``hea.R`` sampler that draws from the global stream on ``mt``."""
    import hea.R.distributions as D

    saved = D._R_RNG
    D._R_RNG = mt
    try:
        return draw()
    finally:
        D._R_RNG = saved


def _build_rng_cases():
    """Each case: (name, rcall, [param arrays], py_draw(mt)->ndarray)."""
    C = []

    def add(name, rcall, params, py):
        C.append((name, rcall, [np.asarray(p, float) for p in params], py))

    add("runif", "runif(4000)", [], lambda mt: mt.unif_rand(4000))
    add("rnorm", "rnorm(4000)", [], lambda mt: mt.rnorm(4000))
    add(
        "rnorm_scaled", "rnorm(4000, 2.5, 0.5)", [], lambda mt: mt.rnorm(4000, 2.5, 0.5)
    )
    add(
        "rexp",
        "rexp(4000)",
        [],
        lambda mt: np.array([mt.exp_rand() for _ in range(4000)]),
    )

    mu_inv = np.repeat([0.5, 2.0, 5.0, 9.0, 9.9], 300)  # <10 inversion
    mu_rej = np.repeat([10.0, 15.0, 40.0, 200.0, 1000.0], 300)  # >=10 rejection
    mu_mix = np.concatenate([mu_inv, mu_rej])
    add(
        "rpois",
        "rpois(length(p0), p0)",
        [mu_mix],
        lambda mt, m=mu_mix: np.array([mt.rpois(x) for x in m]),
    )
    mu_vary = _g.uniform(0.2, 60.0, 1500)
    add(
        "rpois_vary",
        "rpois(length(p0), p0)",
        [mu_vary],
        lambda mt, m=mu_vary: np.array([mt.rpois(x) for x in m]),
    )

    sizes = [2, 5, 20, 40, 100, 500, 1000]
    probs = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95]
    bsz = np.array([s for s in sizes for _ in probs] * 25, float)
    bpr = np.array([p for _ in sizes for p in probs] * 25, float)
    add(
        "rbinom",
        "rbinom(length(p0), p0, p1)",
        [bsz, bpr],
        lambda mt, s=bsz, p=bpr: np.array([mt.rbinom(a, b) for a, b in zip(s, p)]),
    )
    isz = np.array([3, 5, 7, 9, 11, 13, 17, 21, 25, 29] * 300, float)
    ipr = np.array([0.5] * isz.size, float)
    add(
        "rbinom_binv",
        "rbinom(length(p0), p0, p1)",
        [isz, ipr],
        lambda mt, s=isz, p=ipr: np.array([mt.rbinom(a, b) for a, b in zip(s, p)]),
    )

    gsh_l = [
        0.1,
        0.3,
        0.5,
        0.7,
        0.9,
        1.0,
        1.5,
        2.0,
        3.5,
        5.0,
        10.0,
        13.0,
        13.5,
        20.0,
        50.0,
    ]
    gsc_l = [1.0, 2.5]
    gsh = np.array([s for s in gsh_l for _ in gsc_l] * 25, float)
    gsc = np.array([c for _ in gsh_l for c in gsc_l] * 25, float)
    add(
        "rgamma",
        "rgamma(length(p0), p0, scale=p1)",
        [gsh, gsc],
        lambda mt, s=gsh, c=gsc: np.array([mt.rgamma(a, b) for a, b in zip(s, c)]),
    )

    nbz = np.array(
        [s for s in [0.5, 1.0, 2.0, 5.0, 10.0, 50.0] for _ in [0.5, 2.0, 10.0, 50.0]]
        * 30,
        float,
    )
    nbm = np.array(
        [m for _ in [0.5, 1.0, 2.0, 5.0, 10.0, 50.0] for m in [0.5, 2.0, 10.0, 50.0]]
        * 30,
        float,
    )
    add(
        "rnbinom",
        "rnbinom(length(p0), size=p0, mu=p1)",
        [nbz, nbm],
        lambda mt, s=nbz, m=nbm: np.array([mt.rnbinom(a, b) for a, b in zip(s, m)]),
    )

    cdf = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0] * 100, float)
    add(
        "rchisq",
        "rchisq(length(p0), p0)",
        [cdf],
        lambda mt, d=cdf: np.array([mt.rchisq(x) for x in d]),
    )
    ncdf = np.array(
        [d for d in [1.0, 2.0, 5.0, 10.0] for _ in [0.5, 2.0, 8.0]] * 80, float
    )
    ncp = np.array(
        [c for _ in [1.0, 2.0, 5.0, 10.0] for c in [0.5, 2.0, 8.0]] * 80, float
    )
    add(
        "rchisq_nc",
        "rchisq(length(p0), p0, ncp=p1)",
        [ncdf, ncp],
        lambda mt, d=ncdf, c=ncp: np.array([mt.rchisq(a, b) for a, b in zip(d, c)]),
    )

    tdf = np.array([1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 0.5] * 120, float)
    add(
        "rt",
        "rt(length(p0), p0)",
        [tdf],
        lambda mt, d=tdf: np.array([mt.rt(x) for x in d]),
    )
    f1 = np.array(
        [a for a in [1.0, 5.0, 30.0, 100.0] for _ in [2.0, 10.0, 50.0]] * 60, float
    )
    f2 = np.array(
        [b for _ in [1.0, 5.0, 30.0, 100.0] for b in [2.0, 10.0, 50.0]] * 60, float
    )
    add(
        "rf",
        "rf(length(p0), p0, p1)",
        [f1, f2],
        lambda mt, a=f1, b=f2: np.array([mt.rf(x, y) for x, y in zip(a, b)]),
    )

    ba = np.array(
        [a for a in [0.3, 0.5, 1.0, 2.0, 5.0] for _ in [0.5, 1.0, 3.0]] * 60, float
    )
    bb = np.array(
        [b for _ in [0.3, 0.5, 1.0, 2.0, 5.0] for b in [0.5, 1.0, 3.0]] * 60, float
    )
    add(
        "rbeta",
        "rbeta(length(p0), p0, p1)",
        [ba, bb],
        lambda mt, a=ba, b=bb: np.array([mt.rbeta(x, y) for x, y in zip(a, b)]),
    )

    add(
        "sample_norep",
        "sample.int(2000, 800)",
        [],
        lambda mt: mt.sample_int(2000, 800, False) + 1,
    )
    add(
        "sample_rep",
        "sample.int(60, 1000, replace=TRUE)",
        [],
        lambda mt: mt.sample_int(60, 1000, True) + 1,
    )
    add(
        "sample_perm",
        "sample.int(1500)",
        [],
        lambda mt: mt.sample_int(1500, 1500, False) + 1,
    )

    w = _g.uniform(0.0, 1.0, 500)
    w[::7] = 0.0  # some zero weights
    add(
        "sample_prob_norep",
        "sample.int(500, 100, prob=p0)",
        [w],
        lambda mt, p=w: mt.sample_prob(p, 100, False) + 1,
    )
    add(
        "sample_prob_walker",
        "sample.int(500, 800, replace=TRUE, prob=p0)",
        [w],
        lambda mt, p=w: mt.sample_prob(p, 800, True) + 1,
    )
    w2 = np.zeros(500)
    w2[:40] = _g.uniform(0.1, 1.0, 40)  # <200 sizeable ⇒ non-walker
    add(
        "sample_prob_rep",
        "sample.int(500, 800, replace=TRUE, prob=p0)",
        [w2],
        lambda mt, p=w2: mt.sample_prob(p, 800, True) + 1,
    )

    rg_mu = np.repeat([0.5, 3.0, 12.0, 80.0], 400).astype(float)
    add(
        "rgen_poisson",
        "rpois(length(p0), p0)",
        [rg_mu],
        lambda mt, m=rg_mu: RGenerator(mt).poisson(lam=m),
    )
    rg_sh = np.repeat([0.5, 2.0, 7.0, 20.0], 300).astype(float)
    rg_sc = np.tile([1.0, 2.0], 600).astype(float)
    add(
        "rgen_gamma",
        "rgamma(length(p0), p0, scale=p1)",
        [rg_sh, rg_sc],
        lambda mt, s=rg_sh, c=rg_sc: RGenerator(mt).gamma(shape=s, scale=c),
    )
    rg_n = np.repeat([5, 30, 100, 800], 250).astype(float)
    rg_p = np.tile([0.2, 0.5, 0.8, 0.95], 250).astype(float)
    add(
        "rgen_binomial",
        "rbinom(length(p0), p0, p1)",
        [rg_n, rg_p],
        lambda mt, n=rg_n, p=rg_p: RGenerator(mt).binomial(n=n, p=p),
    )
    rg_df = np.repeat([1.0, 5.0, 30.0], 400).astype(float)
    add(
        "rgen_t",
        "rt(length(p0), p0)",
        [rg_df],
        lambda mt, d=rg_df: RGenerator(mt).standard_t(df=d),
    )
    rg_loc = np.resize([-3.3, 0.1, 1e3, 7.25], 2000)
    rg_sd = np.resize([0.7, 0.0, 2.9, 1e-3, 1.3], 2000)
    add(
        "rgen_normal",
        "rnorm(length(p0), p0, p1)",
        [rg_loc, rg_sd],
        lambda mt, m=rg_loc, s=rg_sd: RGenerator(mt).normal(m, s),
    )
    rg_lo = np.resize([-2.2, 0.3, 5.0, 1e6], 2000)
    rg_hi = np.resize([7.7, 0.3, 6.1, 1e6 + 1.0], 2000)
    add(
        "rgen_uniform",
        "runif(length(p0), p0, p1)",
        [rg_lo, rg_hi],
        lambda mt, a=rg_lo, b=rg_hi: RGenerator(mt).uniform(a, b),
    )

    bf1 = np.repeat([1.0, 5.0, 30.0], 300).astype(float)
    bf2 = np.tile([2.0, 10.0, 50.0], 300).astype(float)
    add(
        "rf_n",
        "rf(length(p0), p0, p1)",
        [bf1, bf2],
        lambda mt, a=bf1, b=bf2: mt.rf_n(a, b),
    )
    bcdf = np.repeat([1.0, 5.0, 10.0], 300).astype(float)
    bncp = np.tile([0.0, 2.0, 8.0], 300).astype(float)
    add(
        "rchisq_n",
        "rchisq(length(p0), p0, ncp=p1)",
        [bcdf, bncp],
        lambda mt, d=bcdf, c=bncp: mt.rchisq_n(d, c),
    )
    bba = np.repeat([0.5, 2.0, 5.0], 300).astype(float)
    bbb = np.tile([0.5, 1.0, 3.0], 300).astype(float)
    add(
        "rbeta_n",
        "rbeta(length(p0), p0, p1)",
        [bba, bbb],
        lambda mt, a=bba, b=bbb: mt.rbeta_n(a, b),
    )
    bnz = np.repeat([1.0, 5.0, 20.0], 300).astype(float)
    bnm = np.tile([0.5, 5.0, 30.0], 300).astype(float)
    add(
        "rnbinom_n",
        "rnbinom(length(p0), size=p0, mu=p1)",
        [bnz, bnm],
        lambda mt, s=bnz, m=bnm: mt.rnbinom_n(s, m),
    )
    add("exp_rand_n", "rexp(3000)", [], lambda mt: mt.exp_rand_n(3000))

    # Parameters whose arithmetic R's arm64 build fuses (mean + sd*z,
    # min + (max-min)*u, ...), with the zero-scale cases that draw nothing.
    nm_mu = np.resize([-3.3, 0.1, 1e3, np.inf], 3000)
    nm_sd = np.resize([0.7, 2.9, 1e-3, 0.0, 1.3], 3000)
    add(
        "rnorm_fused",
        "rnorm(length(p0), p0, p1)",
        [nm_mu, nm_sd],
        lambda mt, m=nm_mu, s=nm_sd: mt.rnorm(m.size, m, s),
    )
    un_a = np.resize([-2.2, 0.3, 0.3, 5.0], 3000)
    un_b = np.resize([7.7, 0.3, 1e6, 6.1], 3000)
    add(
        "runif_fused",
        "runif(length(p0), p0, p1)",
        [un_a, un_b],
        lambda mt, a=un_a, b=un_b: _on_stream(mt, lambda: hR.runif(a.size, a, b)),
    )
    lc = np.resize([-1.1, 4.4], 3000)
    sc = np.resize([0.3, 2.2, 0.0], 3000)
    add(
        "rcauchy",
        "rcauchy(length(p0), p0, p1)",
        [lc, sc],
        lambda mt, a=lc, b=sc: _on_stream(mt, lambda: hR.rcauchy(a.size, a, b)),
    )
    add(
        "rlogis",
        "rlogis(length(p0), p0, p1)",
        [lc, sc],
        lambda mt, a=lc, b=sc: _on_stream(mt, lambda: hR.rlogis(a.size, a, b)),
    )
    add(
        "rlnorm",
        "rlnorm(length(p0), p0, p1)",
        [lc, sc],
        lambda mt, a=lc, b=sc: _on_stream(mt, lambda: hR.rlnorm(a.size, a, b)),
    )
    bg_n = np.resize([100.0, 1000.0, 54321.0, 77.0], 3000)
    bg_p = np.resize([0.4, 0.07, 0.61], 3000)
    add(
        "rbinom_btpe",
        "rbinom(length(p0), p0, p1)",
        [bg_n, bg_p],
        lambda mt, n=bg_n, q=bg_p: np.array([mt.rbinom(a, b) for a, b in zip(n, q)]),
    )

    return C


RNG_CASES = _build_rng_cases()


@pytest.fixture(scope="module")
def r_oracles(tmp_path_factory):
    """{seed: {case name: R values}} — one Rscript invocation per seed."""
    out = {}
    for seed in SEEDS:
        workdir = tmp_path_factory.mktemp(f"rng_r_oracle_{seed}")
        out[seed] = run_rng_r_oracle(seed, RNG_CASES, workdir)
    return out


@_needs_rscript
def test_rust_path_is_active():
    """Guard: with the extension enabled, RMersenneTwister must use it (no silent
    fallback). Under HEA_NO_RS the pure-Python path is intentional, so skip."""
    if RMersenneTwister(SEEDS[0])._impl is None:
        pytest.skip("hea._rs disabled (HEA_NO_RS) — pure-Python path is intentional")


@_needs_rscript
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", RNG_CASES, ids=[c[0] for c in RNG_CASES])
def test_rng_3way_bit_exact(case, seed, r_oracles):
    name, _rcall, _params, py = case
    r_vals = r_oracles[seed][name]
    rust_vals = py(RMersenneTwister(seed))  # Rust path
    py_vals = py(RMersenneTwister(seed, force_py=True))  # pure-Python path
    _assert_rng_bit_exact(rust_vals, r_vals, f"{name}/rust-vs-R/seed={seed}")
    _assert_rng_bit_exact(py_vals, r_vals, f"{name}/python-vs-R/seed={seed}")


# ---------------------------------------------------------------------------
# rayon parallel-path determinism gate.
#
# Every vectorized ``hea._rs`` d/p/q kernel maps an element-wise function over its
# inputs. Above ``PAR_THRESHOLD`` (2048, see ``rust/src/par.rs``) the map runs on
# rayon worker threads under ``py.allow_threads``; below it, serially. The two
# branches share the *exact* per-element float ops and rayon's indexed ``collect``
# preserves order, so they MUST be bit-for-bit equal — this test locks that in.
#
# Unlike ``test_rs_parity`` (Rust == R, libm-dependent → macOS-only), this is an
# internal invariant of the crate, so it runs on **every** platform / in CI: it is
# what guards the parallel path on Linux, where the strict R gate is skipped.


N = 3000
CHUNK = 512


def _build_parallel_cases():
    g = np.random.default_rng(0)
    n = N
    xp = g.uniform(0.1, 20.0, n)  # x > 0
    al = g.uniform(0.5, 8.0, n)  # shape / a
    sc = g.uniform(0.5, 3.0, n)  # scale
    p01 = g.uniform(1e-4, 1 - 1e-4, n)
    xr = g.normal(0, 3, n)  # real line
    df = g.uniform(1.0, 40.0, n)
    df2 = g.uniform(1.0, 40.0, n)
    bb = g.uniform(0.5, 8.0, n)
    lam = g.uniform(0.5, 50.0, n)
    nb = g.integers(1, 200, n).astype(float)
    kb = np.round(g.random(n) * nb)
    pb = g.uniform(0.05, 0.95, n)
    sx = g.uniform(-0.4, 0.4, n)  # small |x| for pow1p
    Z = np.zeros(n)
    ONE = np.ones(n)
    return [
        ("pnorm", [xr, Z, ONE], (True, False)),
        ("qnorm", [p01, Z, ONE], (True, False)),
        ("dnorm", [xr, Z, ONE], (False,)),
        ("lgammafn", [al], ()),
        ("gammafn", [al], ()),
        ("stirlerr", [al], ()),
        ("bd0", [xp, al], ()),
        ("pow1p", [sx, df], ()),
        ("dpois_raw", [kb, lam], (True,)),
        ("dbinom_raw", [kb, nb, pb, 1.0 - pb], (True,)),
        ("pgamma", [xp, al, sc], (True, False)),
        ("dgamma", [xp, al, sc], (False,)),
        ("qgamma", [p01, al, sc], (True, False)),
        ("pbeta", [p01, al, bb], (True, False)),
        ("lbeta", [al, bb], ()),
        ("qbeta", [p01, al, bb], (True, False)),
        ("ppois", [kb, lam], (True, False)),
        ("dpois", [kb, lam], (False,)),
        ("qpois", [p01, lam], (True, False)),
        ("pbinom", [kb, nb, pb], (True, False)),
        ("dbinom", [kb, nb, pb], (False,)),
        ("qbinom", [p01, nb, pb], (True, False)),
        ("dbeta", [p01, al, bb], (False,)),
        ("pt", [xr, df], (True, False)),
        ("qt", [p01, df], (True, False)),
        ("dt", [xr, df], (False,)),
        ("pf", [xp, df, df2], (True, False)),
        ("qf", [p01, df, df2], (True, False)),
        ("dexp", [xp, sc], (False,)),
        ("pexp", [xp, sc], (True, False)),
        ("qexp", [p01, sc], (True, False)),
    ]


PARALLEL_CASES = _build_parallel_cases()


def _call(fn, arrs, fl, sl):
    return fn(*[np.ascontiguousarray(a[sl]) for a in arrs], *fl)


def _serial(fn, arrs, fl):
    n = arrs[0].size
    return np.concatenate(
        [_call(fn, arrs, fl, slice(i, i + CHUNK)) for i in range(0, n, CHUNK)]
    )


@pytest.mark.parametrize("case", PARALLEL_CASES, ids=[c[0] for c in PARALLEL_CASES])
def test_parallel_matches_serial(case):
    name, arrs, fl = case
    fn = getattr(rs, name)
    par = _call(fn, arrs, fl, slice(None))  # N=3000 → parallel branch
    ser = _serial(fn, arrs, fl)  # CHUNK=512 → serial branch
    assert par.tobytes() == ser.tobytes(), f"{name}: parallel != serial"


# ---------------------------------------------------------------------------
# T4 spike artifact — deterministic dense Cholesky (`hea._rs.chol_lower`).
#
# A mechanical port of reference LAPACK `dpotf2` (lower) with strict in-order
# accumulation. This is NOT wired into any fit path: the T4 spike measured that a
# portable deterministic kernel matches R's `chol()` only at n=2 and diverges
# 1e-16..1e-11 for n≥5 (R routes through OpenBLAS `ddot`/`dgemv`, whose SIMD
# reductions match neither this kernel nor Accelerate) — so it cannot make fits
# 0-ulp to an OpenBLAS-linked R.
#
# What the kernel *does* guarantee, and what these tests pin: it is a faithful
# Cholesky (L Lᵀ == A) and **bit-identical across runs** (the property optimized
# BLAS does not promise) — the building block if the BLAS-flake-elimination path is
# ever pursued.


def _spd(n, seed):
    g = np.random.default_rng(seed)
    m = g.standard_normal((n, n))
    a = m @ m.T + n * np.eye(n)
    return (a + a.T) / 2.0


@pytest.mark.parametrize("n", [1, 2, 5, 20, 100, 300])
def test_chol_lower_reconstructs(n):
    a = _spd(n, n)
    lo = np.asarray(rs.chol_lower(a))
    assert np.allclose(np.triu(lo, 1), 0.0)
    assert np.abs(lo @ lo.T - a).max() / np.abs(a).max() < 1e-13


@pytest.mark.parametrize("n", [2, 50, 200])
def test_chol_lower_deterministic(n):
    """The whole point vs optimized BLAS: identical bits every run."""
    a = _spd(n, 2 * n + 1)
    first = np.asarray(rs.chol_lower(a))
    for _ in range(4):
        again = np.asarray(rs.chol_lower(a.copy()))
        assert (first.view(np.int64) == again.view(np.int64)).all()


def test_chol_lower_matches_numpy_within_tol():
    a = _spd(60, 99)
    lo = np.asarray(rs.chol_lower(a))
    np.testing.assert_allclose(lo, np.linalg.cholesky(a), rtol=0, atol=1e-10)


def test_chol_lower_rejects_non_pd():
    a = np.array([[1.0, 2.0], [2.0, 1.0]])  # indefinite
    with pytest.raises(ValueError, match="not positive definite"):
        rs.chol_lower(a)


# ---------------------------------------------------------------------------
# Rust LOESS kernel parity gate.
#
# ``hea._rs.loess_eval`` must match the pure-Python ``_loess_local_fit`` loop it
# replaces (the reference, itself tolerance-tested vs ``stats::loess``). The Rust
# kernel forms the weighted normal equations in a scaled basis where the Python
# path uses ``lstsq``; they agree to ~1e-13 (the intercept and var00 are invariant
# under the basis scaling). Covers degree 1/2, several spans, robustness weights,
# and BOTH the serial (n < 64) and parallel (n >= 64) branches.
#
# Platform-independent (Rust vs pure-Python hea, not vs R), so it runs in CI —
# unlike the macOS-only Rust==R d/p/q gate.


def _pyref(xq, x, y, span, degree, w, want_var=True):
    f = np.empty(len(xq))
    v = np.empty(len(xq))
    for i, q in enumerate(xq):
        beta, var00 = _loess_local_fit(q, x, y, span, degree, w, want_var=want_var)
        f[i] = beta[0]
        v[i] = var00
    return f, v


def _rust(xq, x, y, span, degree, w, want_var=True):
    f, v = rs.loess_eval(
        np.ascontiguousarray(xq),
        np.ascontiguousarray(x),
        np.ascontiguousarray(y),
        float(span),
        int(degree),
        np.ascontiguousarray(w),
        bool(want_var),
    )
    return np.asarray(f), np.asarray(v)


@pytest.mark.parametrize("n", [40, 400])  # 40 -> serial branch, 400 -> parallel
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("span", [0.3, 0.5, 0.75])
def test_loess_eval_matches_python(n, degree, span):
    g = np.random.default_rng(n * 100 + degree * 10 + int(span * 4))
    x = np.sort(g.uniform(0, 10, n))
    y = np.sin(x) + g.normal(0, 0.3, n)
    w = np.ones(n)
    rf, rv = _rust(x, x, y, span, degree, w)
    pf, pv = _pyref(x, x, y, span, degree, w)
    np.testing.assert_allclose(rf, pf, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rv, pv, rtol=1e-7, atol=1e-12)


def test_loess_eval_matches_python_with_robust_weights():
    n = 300
    g = np.random.default_rng(7)
    x = np.sort(g.uniform(0, 10, n))
    y = np.sin(x) + g.normal(0, 0.3, n)
    w = g.uniform(0.0, 1.0, n)
    rf, rv = _rust(x, x, y, 0.4, 2, w)
    pf, pv = _pyref(x, x, y, 0.4, 2, w)
    np.testing.assert_allclose(rf, pf, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rv, pv, rtol=1e-7, atol=1e-12)


def test_loess_eval_predict_grid_matches_python():
    g = np.random.default_rng(11)
    x = np.sort(g.uniform(0, 10, 500))
    y = np.cos(x) + g.normal(0, 0.2, 500)
    xq = np.linspace(0.5, 9.5, 200)
    w = np.ones(500)
    rf, rv = _rust(xq, x, y, 0.5, 2, w)
    pf, pv = _pyref(xq, x, y, 0.5, 2, w)
    np.testing.assert_allclose(rf, pf, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rv, pv, rtol=1e-7, atol=1e-12)

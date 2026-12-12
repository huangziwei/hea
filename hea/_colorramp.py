"""grDevices' ``colorRamp`` (colorRamp.R) and the part of ``convertColor``
(convertColor.R) it uses: the sRGB and CIE Lab colour spaces under the D65
white point.

``colorspaces$sRGB`` is created by ``make.rgb`` when grDevices is
installed, so its matrix ``M`` comes from R's own reference BLAS and LAPACK
(``solve`` as LAPACK ``dgetrf2``/``dgetrs``, ``%*%`` of a vector as BLAS
``dgemv``), not from the BLAS R runs with. Those routines are ported here
for that one matrix, each multiply-add fused as gfortran contracts it on
arm64. Conversions at call time multiply and solve through R's runtime
``%*%`` and ``solve`` (:func:`hea._rlinalg.r_matprod`,
:func:`hea._rlinalg.r_solve`).
"""

from __future__ import annotations

import sys

import numpy as np

from ._rfma import _rfma
from ._rlinalg import r_matprod, r_solve
from ._rpow import _rpow

WHITE_POINTS = {
    "A": (0.44757, 0.40745),
    "B": (0.34842, 0.35161),
    "C": (0.31006, 0.31616),
    "D50": (0.34574, 0.35867),
    "D55": (0.33250, 0.34761),
    "D65": (0.3137, 0.3291),
    "E": (1 / 3, 1 / 3),
}

_EPSILON = 216 / 24389
_KAPPA = 24389 / 27
# LAPACK dlamch('S'), the smallest normal double
_SFMIN = sys.float_info.min


def _c2to3(col) -> np.ndarray:
    """``c2to3``: chromaticity ``(x, y)`` as XYZ with ``Y = 1``."""
    x, y = col
    return np.array([x / y, 1.0, (1 - (x + y)) / y])


def _ref_solve(a: np.ndarray) -> np.ndarray:
    """``solve(a)`` on R's reference LAPACK and BLAS: ``dgetrf2``'s
    recursive LU with partial pivoting (``idamax``, ``dscal`` by the
    reciprocal pivot, ``dlaswp``, ``dtrsm``, ``dgemm``), then ``dgetrs``
    on the identity (``dlaswp``, unit-lower then upper ``dtrsm``)."""
    n = a.shape[0]
    A = [[float(v) for v in row] for row in a]
    piv = list(range(n))

    def getrf2(r0: int, c0: int, m: int, nc: int) -> None:
        if m == 1:
            piv[r0] = r0
            return
        if nc == 1:
            best, k = -1.0, r0
            for t in range(r0, r0 + m):
                if abs(A[t][c0]) > best:
                    best, k = abs(A[t][c0]), t
            piv[r0] = k
            if A[k][c0] != 0.0:
                if k != r0:
                    A[r0][c0], A[k][c0] = A[k][c0], A[r0][c0]
                if abs(A[r0][c0]) >= _SFMIN:
                    s = 1.0 / A[r0][c0]
                    for t in range(r0 + 1, r0 + m):
                        A[t][c0] = s * A[t][c0]
                else:
                    for t in range(r0 + 1, r0 + m):
                        A[t][c0] = A[t][c0] / A[r0][c0]
            return
        n1 = min(m, nc) // 2
        n2 = nc - n1
        getrf2(r0, c0, m, n1)
        for k in range(r0, r0 + n1):
            p = piv[k]
            if p != k:
                for j in range(c0 + n1, c0 + nc):
                    A[k][j], A[p][j] = A[p][j], A[k][j]
        for j in range(c0 + n1, c0 + nc):
            for k in range(n1):
                if A[r0 + k][j] != 0.0:
                    for i in range(k + 1, n1):
                        A[r0 + i][j] = _rfma(
                            -A[r0 + k][j], A[r0 + i][c0 + k], A[r0 + i][j]
                        )
        for j in range(c0 + n1, c0 + nc):
            for l in range(n1):
                temp = -1.0 * A[r0 + l][j]
                for i in range(r0 + n1, r0 + m):
                    A[i][j] = _rfma(temp, A[i][c0 + l], A[i][j])
        getrf2(r0 + n1, c0 + n1, m - n1, n2)
        for k in range(r0 + n1, r0 + min(m, nc)):
            p = piv[k]
            if p != k:
                for j in range(c0, c0 + n1):
                    A[k][j], A[p][j] = A[p][j], A[k][j]

    getrf2(0, 0, n, n)
    B = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for k in range(n):
        p = piv[k]
        if p != k:
            B[k], B[p] = B[p], B[k]
    for j in range(n):
        for k in range(n):
            if B[k][j] != 0.0:
                for i in range(k + 1, n):
                    B[i][j] = _rfma(-B[k][j], A[i][k], B[i][j])
        for k in range(n - 1, -1, -1):
            if B[k][j] != 0.0:
                B[k][j] = B[k][j] / A[k][k]
                for i in range(k):
                    B[i][j] = _rfma(-B[k][j], A[i][k], B[i][j])
    return np.array(B)


def _ref_vecmat(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """``x %*% a`` for a vector ``x`` on R's reference BLAS: ``dgemv('T')``,
    each column's dot product accumulated in order from zero."""
    out = np.empty(a.shape[1])
    for j in range(a.shape[1]):
        t = 0.0
        for i in range(a.shape[0]):
            t = _rfma(a[i, j], x[i], t)
        out[j] = _rfma(1.0, t, 0.0)
    return out


def _make_rgb(red, green, blue, white: str = "D65") -> np.ndarray:
    """``make.rgb``'s matrix ``M = S * rgb`` with ``S = whitexyz %*%
    solve(rgb)``, the primaries' XYZ rows scaled to sum to the white."""
    whitexyz = _c2to3(WHITE_POINTS[white])
    rgb = np.vstack([_c2to3(red), _c2to3(green), _c2to3(blue)])
    s = _ref_vecmat(whitexyz, _ref_solve(rgb))
    return s[:, None] * rgb


SRGB_M = _make_rgb((0.6400, 0.3300), (0.3000, 0.6000), (0.1500, 0.0600))
WHITE_D65 = _c2to3(WHITE_POINTS["D65"])


def _srgb_dogamma(x: np.ndarray) -> np.ndarray:
    return np.where(x < 0.04045, x / 12.92, _rpow((x + 0.055) / 1.055, 2.4))


def _srgb_ungamma(x: np.ndarray) -> np.ndarray:
    """``.ifelse(x <= 0.0031308, 12.92*x, 1.055*x %^% (1/2.4)-0.055)``,
    where ``a %^% b`` is ``sign(a) * (abs(a) ^ b)``."""
    with np.errstate(invalid="ignore"):
        hi = 1.055 * (np.sign(x) * _rpow(np.abs(x), 1 / 2.4)) - 0.055
    return np.where(x <= 0.0031308, 12.92 * x, hi)


def _lab_from_xyz(xyz: np.ndarray, white: np.ndarray) -> np.ndarray:
    xyzr = xyz / white
    with np.errstate(invalid="ignore"):
        cube = _rpow(xyzr, 1 / 3)
    fxyz = np.where(xyzr <= _EPSILON, (_KAPPA * xyzr + 16) / 116, cube)
    return np.column_stack(
        [
            116 * fxyz[:, 1] - 16,
            500 * (fxyz[:, 0] - fxyz[:, 1]),
            200 * (fxyz[:, 1] - fxyz[:, 2]),
        ]
    )


def _pow3(x: np.ndarray) -> np.ndarray:
    return x * x * x


def _xyz_from_lab(lab: np.ndarray, white: np.ndarray) -> np.ndarray:
    L = lab[:, 0]
    yr = np.where(L < _KAPPA * _EPSILON, L / _KAPPA, _pow3((L + 16) / 116))
    fy = (np.where(yr <= _EPSILON, _KAPPA * yr, L) + 16) / 116
    fx = lab[:, 1] / 500 + fy
    fz = fy - lab[:, 2] / 200
    fz3 = _pow3(fz)
    fx3 = _pow3(fx)
    zr = np.where(fz3 <= _EPSILON, (116 * fz - 16) / _KAPPA, fz3)
    xr = np.where(fx3 <= _EPSILON, (116 * fx - 16) / _KAPPA, fx3)
    return np.column_stack([xr * white[0], yr * white[1], zr * white[2]])


def srgb_to_lab(rgb) -> np.ndarray:
    """``convertColor(rgb, from = "sRGB", to = "Lab")``: rows of sRGB in
    [0, 1] to CIE Lab, through ``dogamma(rgb) %*% M``."""
    rgb = np.asarray(rgb, dtype=float).reshape(-1, 3)
    return _lab_from_xyz(r_matprod(_srgb_dogamma(rgb), SRGB_M), WHITE_D65)


def lab_to_srgb(lab) -> np.ndarray:
    """``convertColor(lab, from = "Lab", to = "sRGB")``: rows of CIE Lab to
    sRGB through ``ungamma(xyz %*% solve(M))``, rounded to 5 decimals and
    clipped to [0, 1] (``clip = TRUE``)."""
    from .R.nmath import fround_vec

    lab = np.asarray(lab, dtype=float).reshape(-1, 3)
    xyz = _xyz_from_lab(lab, WHITE_D65)
    rgb = fround_vec(_srgb_ungamma(r_matprod(xyz, r_solve(SRGB_M))), 5.0)
    rgb = np.where(rgb < 0, 0.0, rgb)
    return np.where(rgb > 1, 1.0, rgb)


def color_ramp(
    colors,
    bias: float = 1.0,
    space: str | None = None,
    interpolate: str = "linear",
    alpha: bool = False,
):
    """grDevices ``colorRamp``: a function mapping values in [0, 1] to rows
    of red, green, blue (and alpha with ``alpha``) on 0 to 255, interpolated
    between ``colors`` at ``seq(0, 1, length.out = n)^bias`` linearly
    (``approxfun``) or by an fmm spline (``splinefun``), in sRGB or in
    CIE Lab (``space = "Lab"``), the result clipped to [0, 1] before the
    scaling. ``space = None`` is the default ``"rgb"`` left unspecified,
    the only space ``alpha`` is allowed with."""
    from ._rcolor import code2rgba, col2code
    from .R._shared import match_arg
    from .R.vector import _seq_int_length_out, approxfun, splinefun

    if bias <= 0:
        raise ValueError("'bias' must be positive")
    if space is not None and alpha:
        raise ValueError("'alpha' must be false if 'space' is specified")
    if isinstance(colors, str):
        colors = [colors]
    rows = [code2rgba(col2code(c)) for c in colors]
    k = 4 if alpha else 3
    cols = np.array([r[:k] for r in rows], dtype=float).reshape(-1, k) / 255
    space = match_arg(space, ("rgb", "Lab"))
    interp = {"linear": approxfun, "spline": splinefun}[
        match_arg(interpolate, ("linear", "spline"))
    ]
    if space == "Lab":
        cols = srgb_to_lab(cols)
    nc = cols.shape[0]
    if nc == 1:
        cols = cols[[0, 0], :]
        nc = 2
    x = _rpow(_seq_int_length_out(0.0, 1.0, nc), bias)
    palette = [interp(x, cols[:, j]) for j in range(k)]

    def ramp(v) -> np.ndarray:
        v = np.asarray(v, dtype=float).ravel()
        out = np.column_stack(
            [np.asarray(f(v), dtype=float).reshape(-1) for f in palette]
        )
        if space == "Lab":
            out = lab_to_srgb(out)
        return np.maximum(np.minimum(out, 1), 0) * 255

    return ramp

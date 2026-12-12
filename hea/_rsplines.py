"""R's ``splines::splineDesign`` and the C ``spline_basis`` beneath it,
and the ``splines`` classes built on them: ``interpSpline``, ``backSpline``
and ``periodicSpline``.

Every B-spline design matrix mgcv builds (``ps``, ``bs``, ``cp`` via
``cSplineDes``, ``ad``) and R's ``bs()``/``ns()`` come from these, so the
evaluation follows ``splines.c`` statement by statement, vectorized over
``x``: ``set_cursor``, ``diff_table``, the de Boor recurrence of
``basis_funcs`` for values and ``evaluate`` for derivatives. On arm64 R's
``splines.so`` fuses ``saved + rdel[r]*term`` in ``basis_funcs`` and the
left product of ``a[k+1]*ldel + a[k]*rdel`` in ``evaluate``; ``_rfma_vec``
reproduces that per architecture. Divisions by a zero knot span stay
silent IEEE arithmetic, as in the C.

A leaf module, so :mod:`hea.formula` can use it without importing
:mod:`hea.R`.
"""

from __future__ import annotations

import math

import numpy as np

from ._libm import c_div
from ._rfma import _rfma, _rfma_vec
from ._rpow import _r_pow_scalar

_DBL_EPS = float(np.finfo(float).eps)


def _seq_int_len(frm: float, to: float, lout: int) -> np.ndarray:
    """base's ``seq.int(from, to, length.out = lout)`` of doubles (seq.c):
    the ends as given and ``from + i * by`` between, with ``by = (to -
    from) / (lout - 1)`` and the product added as R's compiled C adds it
    (:func:`hea._rfma._rfma_vec`). When ``to - from`` overflows, ``by`` is
    ``to/(lout - 1) - from/(lout - 1)`` and the points are taken at a
    quarter of the scale and multiplied back by 4."""
    frm, to, lout = float(frm), float(to), int(lout)
    if not math.isfinite(frm):
        raise ValueError("'from' must be a finite number")
    if not math.isfinite(to):
        raise ValueError("'to' must be a finite number")
    out = np.empty(lout)
    if lout > 0:
        out[0] = frm
    if lout > 1:
        out[lout - 1] = to
    if lout > 2:
        nint = float(lout - 1)
        i = np.arange(1, lout - 1, dtype=float)
        rby = to - frm
        if math.isfinite(rby):
            out[1 : lout - 1] = _rfma_vec(i, rby / nint, frm)
        else:
            rby = to / nint - frm / nint
            out[1 : lout - 1] = np.ldexp(_rfma_vec(i, rby / 4.0, frm / 4.0), 2)
    return out


def _r_floor_div(x1: float, x2: float) -> float:
    """R's ``x1 %/% x2`` of doubles (arithmetic.c ``myfloor``): ``floor(q)``
    of ``q = x1 / x2``, corrected by the floor of the remainder over
    ``x2``; ``q`` itself when ``x2`` is zero, ``q`` is not finite or past
    ``1 / DBL_EPSILON``; -1 or 0 for ``|q| < 1``. C's ``long double`` is
    taken as wide as ``double``, as on arm64."""
    q = c_div(x1, x2)
    if x2 == 0.0 or abs(q) * _DBL_EPS > 1 or not math.isfinite(q):
        return q
    if abs(q) < 1:
        if q < 0:
            return -1.0
        return -1.0 if (x1 < 0 < x2) or (x2 < 0 < x1) else 0.0
    fq = math.floor(q)
    return fq + math.floor(c_div(_rfma(-fq, x2, x1), x2))


def _set_cursor(knots: np.ndarray, x: np.ndarray, order: int):
    """``set_cursor``: the index of the first knot greater than each x
    (the last knot equal to x when none is greater, -1 when every knot is
    below x), moved back to ``nknots - order`` with ``boundary`` set when x
    is that knot."""
    nk = knots.size
    above = np.searchsorted(knots, x, side="right")
    curs = np.where(above < nk, above, -1)
    at_end = (above == nk) & (nk > 0)
    if nk:
        curs = np.where(at_end & (knots[nk - 1] >= x), nk - 1, curs)
    last_legit = nk - order
    boundary = np.zeros(x.shape, dtype=bool)
    if 0 <= last_legit < nk:
        move = (curs > last_legit) & (x == knots[last_legit])
        boundary = move
        curs = np.where(move, last_legit, curs)
    return curs, boundary


def _diff_table(knots: np.ndarray, curs: np.ndarray, x: np.ndarray, ndiff: int):
    """``diff_table``: ``rdel[i] = knots[curs+i] - x`` and
    ``ldel[i] = x - knots[curs-(i+1)]`` for ``i < ndiff``."""
    hi = knots.size - 1
    rdel = [knots[np.clip(curs + i, 0, hi)] - x for i in range(ndiff)]
    ldel = [x - knots[np.clip(curs - (i + 1), 0, hi)] for i in range(ndiff)]
    return rdel, ldel


def _basis_funcs(knots, curs, x, ordm1: int) -> list[np.ndarray]:
    """``basis_funcs``: the ``ordm1 + 1`` non-zero B-splines at each x."""
    rdel, ldel = _diff_table(knots, curs, x, ordm1)
    b = [np.ones(x.shape)] + [np.zeros(x.shape) for _ in range(ordm1)]
    for j in range(1, ordm1 + 1):
        saved = np.zeros(x.shape)
        for r in range(j):
            den = rdel[r] + ldel[j - 1 - r]
            nz = den != 0
            term = b[r] / np.where(nz, den, 1.0)
            b_nz = _rfma_vec(rdel[r], term, saved)
            keep = np.zeros(x.shape, dtype=bool) if r != 0 else (rdel[r] == 0.0)
            b_z = np.where(keep, b[r], saved)
            b[r] = np.where(nz, b_nz, b_z)
            saved = np.where(nz, ldel[j - 1 - r] * term, 0.0)
        b[j] = saved
    return b


def _evaluate(knots, curs, boundary, x, a: list[np.ndarray], ordm1: int, nder: int):
    """``evaluate``: derivative ``nder`` of the spline with local
    coefficients ``a`` (overwritten), at each x."""
    outer = ordm1
    hi = knots.size - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(nder):
            for k in range(outer):
                span = (
                    knots[np.clip(curs + k, 0, hi)]
                    - knots[np.clip(curs - outer + k, 0, hi)]
                )
                a[k] = outer * (a[k + 1] - a[k]) / span
            outer -= 1
        rdel, ldel = _diff_table(knots, curs, x, outer)
        while outer:
            outer -= 1
            for k in range(outer + 1):
                lft = ldel[outer - k]
                rgt = rdel[k]
                a[k] = _rfma_vec(a[k + 1], lft, a[k] * rgt) / (rgt + lft)
    if nder == ordm1:
        return np.where(boundary, 0.0, a[0])
    return a[0]


def spline_basis(knots, order: int, x, derivs) -> tuple[np.ndarray, np.ndarray]:
    """C ``spline_basis(knots, order, xvals, derivs)``: the ``order``
    non-zero B-splines (or their derivatives ``derivs``, recycled along x)
    at each x, as an ``(len(x), order)`` array, and each row's offset
    ``curs - order`` (rows whose offset is outside ``0..len(knots)`` are
    NaN)."""
    knots = np.asarray(knots, dtype=float)
    x = np.asarray(x, dtype=float).ravel()
    ders = np.asarray(derivs, dtype=int).ravel()
    nx, nd, nk = x.size, ders.size, knots.size
    ord_ = int(order)
    ordm1 = ord_ - 1
    out = np.full((nx, ord_), np.nan)
    if nx == 0:
        return out, np.zeros(0, dtype=int)
    curs, boundary = _set_cursor(knots, x, ord_)
    io = curs - ord_
    der = ders[np.arange(nx) % nd]
    valid = (io >= 0) & (io <= nk)
    bad = valid & (der >= ord_)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        if nd == 1:
            raise ValueError(
                f"derivs = {der[i]} >= ord = {ord_}, but should be in {{0,..,ord-1}}"
            )
        raise ValueError(
            f"derivs[{i + 1}] = {der[i]} >= ord = {ord_}, but should be in {{0,..,ord-1}}"
        )
    for d in np.unique(der[valid]):
        rows = valid & (der == d)
        xr, cr, br = x[rows], curs[rows], boundary[rows]
        if d == 0:
            cols = _basis_funcs(knots, cr, xr, ordm1)
        else:
            cols = []
            for ii in range(ord_):
                a = [np.full(xr.shape, 1.0 if j == ii else 0.0) for j in range(ord_)]
                cols.append(_evaluate(knots, cr, br, xr, a, ordm1, int(d)))
        out[rows] = np.column_stack(cols)
    return out, io


def spline_design(
    knots, x, ord: int = 4, derivs=0, outer_ok: bool = False
) -> np.ndarray:
    """R ``splines::splineDesign(knots, x, ord, derivs, outer.ok)`` (dense):
    the ``len(x) x (len(knots) - ord)`` B-spline design matrix. With
    ``outer_ok``, x outside the boundary knots gives zero rows and the knot
    vector is extended by repeating its end knots for the evaluation."""
    knots = np.asarray(knots, dtype=float).ravel()
    nk = knots.size
    if nk <= 0:
        raise ValueError("must have at least 'ord' knots")
    if np.any(np.diff(knots) < 0):
        knots = np.sort(knots, kind="stable")
    x = np.asarray(x, dtype=float).ravel()
    nx = x.size
    derivs = np.atleast_1d(np.asarray(derivs, dtype=int)).ravel()
    if derivs.size > nx:
        raise ValueError("length of 'derivs' is larger than length of 'x'")
    if derivs.size < 1:
        raise ValueError("empty 'derivs'")
    ord_ = int(ord)
    if ord_ > nk or ord_ < 1:
        raise ValueError("'ord' must be positive integer, at most the number of knots")
    if not outer_ok and nk < 2 * ord_ - 1:
        raise ValueError(f"need at least 2*ord -1 (={2 * ord_ - 1}) knots")
    degree = ord_ - 1
    need_outer = bool(np.any((x < knots[ord_ - 1]) | (knots[nk - degree - 1] < x)))
    x_out = False
    in_x = None
    if need_outer:
        if not outer_ok:
            raise ValueError(
                f"the 'x' data must be in the range {knots[ord_ - 1]:g} to "
                f"{knots[nk - degree - 1]:g} unless you set 'outer.ok = TRUE'"
            )
        in_x = (knots[0] <= x) & (x <= knots[nk - 1])
        x_out = not bool(np.all(in_x))
        if x_out:
            x = x[in_x]
        dkn = np.diff(knots)[::-1]
        pos = np.flatnonzero(dkn > 0)
        first = int(pos[0]) + 1 if pos.size else None
        n_right = max(0, ord_ - first) if first is not None else 0
        idx = np.concatenate(
            [np.zeros(degree, dtype=int), np.arange(nk), np.full(n_right, nk - 1)]
        )
        knots = knots[idx]
    temp, offsets = spline_basis(knots, ord_, x, derivs)
    ncoef = nk - ord_
    rows = np.flatnonzero(in_x) if (need_outer and x_out) else np.arange(nx)
    ii = np.repeat(rows, ord_)
    jj = (np.arange(ord_)[None, :] + offsets[:, None]).ravel()
    vals = temp.ravel()
    design = np.zeros((nx, ncoef))
    if need_outer:
        jj = jj - degree
        ok = (jj >= 0) & (jj < ncoef)
        design[ii[ok], jj[ok]] = vals[ok]
    else:
        design[ii, jj] = vals
    return design


def spline_value(knots, coeff, ord: int, x, deriv: int = 0) -> np.ndarray:
    """C ``spline_value(knots, coeff, order, x, deriv)``: derivative
    ``deriv`` of the B-spline with coefficients ``coeff`` at each x, NaN
    where the cursor falls outside ``ord..len(knots) - ord``."""
    knots = np.asarray(knots, dtype=float).ravel()
    coeff = np.asarray(coeff, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    ord_ = int(ord)
    if ord_ <= 0:
        raise ValueError("'ord' must be a positive integer")
    nk = knots.size
    out = np.full(x.shape, np.nan)
    if x.size == 0:
        return out
    curs, boundary = _set_cursor(knots, x, ord_)
    ok = (curs >= ord_) & (curs <= nk - ord_)
    if ok.any():
        c = curs[ok]
        a = [coeff[c - ord_ + j] for j in range(ord_)]
        out[ok] = _evaluate(knots, c, boundary[ok], x[ok], a, ord_ - 1, int(deriv))
    return out


class PolySpline:
    """R's ``polySpline`` (``splines``): on ``(knots[i], knots[i+1]]`` the
    spline is ``sum_j coefficients[i, j] * (x - knots[i])**j``. ``natural``
    marks an ``npolySpline``, which ``predict`` extends linearly past the
    end knots; a plain ``polySpline`` is NaN there."""

    def __init__(self, knots, coefficients, natural: bool):
        self.knots = np.asarray(knots, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.natural = bool(natural)

    def xy(self, nseg: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """``predict(spline)`` without ``x``: the spline at ``nseg + 1``
        points from its first knot to its last (``seq.int``), as ``(x,
        y)``."""
        x = _seq_int_len(self.knots[0], self.knots[self.knots.size - 1], nseg + 1)
        return x, self.predict(x)

    def predict(self, x, deriv: int = 0) -> np.ndarray:
        """``predict.polySpline`` (``predict.npolySpline`` when natural):
        ``cut(x, knots)`` picks each x's piece (the first piece for x at the
        first knot), Horner's rule evaluates it after ``deriv`` rounds of
        ``t(t(coeff[, -1]) * seq_len(ord))``."""
        knots = self.knots
        coeff = self.coefficients
        x = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        ord_ = coeff.shape[1]
        deriv = int(deriv)
        if deriv < 0 or deriv >= ord_:
            raise ValueError(f"'deriv' must be between 0 and {ord_ - 1}")
        brk = np.sort(knots)
        nb = brk.size
        if np.unique(brk).size != nb:
            raise ValueError("'breaks' are not unique")
        idx = np.searchsorted(brk, x, side="left")
        piece = np.where((idx >= 1) & (idx <= nb - 1) & ~np.isnan(x), idx - 1, -1)
        piece = np.where(x == knots[0], 0, piece)
        inside = piece >= 0
        k = np.where(inside, piece, 0)
        delx = np.where(inside, x - knots[k], np.nan)
        d = deriv
        cf = coeff
        while d > 0:
            ord_ -= 1
            cf = cf[:, 1:] * np.arange(1, ord_ + 1, dtype=float)
            d -= 1
        y = np.where(inside, cf[k, ord_ - 1], np.nan)
        for j in range(ord_ - 2, -1, -1):
            y = y * delx + np.where(inside, cf[k, j], np.nan)
        if not self.natural or not np.isnan(y).any():
            return y
        nk = knots.size
        ends = coeff[[0, nk - 1], :].copy()
        o = ends.shape[1]
        if o >= 3:
            ends[:, 2:] = 0.0
        d = deriv
        while d:
            o -= 1
            ends = ends[:, 1:] * np.arange(1, o + 1, dtype=float)
            d -= 1
        nc = ends.shape[1]
        lo = (x < knots[0]) & np.isnan(y)
        if lo.any():
            y[lo] = (
                0.0
                if nc == 0
                else ends[0, 0]
                if nc == 1
                else ends[0, 0] + ends[0, 1] * (x[lo] - knots[0])
            )
        hi = (x > knots[nk - 1]) & np.isnan(y)
        if hi.any():
            # R's nc == 1 branch reads the first row here too
            y[hi] = (
                0.0
                if nc == 0
                else ends[0, 0]
                if nc == 1
                else ends[1, 0] + ends[1, 1] * (x[hi] - knots[nk - 1])
            )
        return y


def interp_spline(x, y, *, na_omit: bool = False) -> PolySpline:
    """``interpSpline(x, y)`` of order 4 (``interpSpline.default``): the
    natural interpolating cubic spline through the points sorted by x,
    returned in its ``npolySpline`` form. The B-spline coefficients solve
    ``splineDesign`` on the knots ``x`` extended by three shifted copies at
    each end, with zero second derivatives at the ends; ``polySpline`` then
    reads the values and scaled derivatives at the data knots, puts back
    ``y`` as the values and zeroes the end pieces' quadratic terms.
    ``na_omit`` drops pairs with an NA (``na.omit``), else they raise
    (``na.fail``)."""
    from ._rlinalg import r_solve

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    bad = np.isnan(x) | np.isnan(y)
    if bad.any():
        if not na_omit:
            raise ValueError("missing values in object")
        x, y = x[~bad], y[~bad]
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    ndat = x.size
    ord_, degree = 4, 3
    if np.unique(x).size != ndat:
        raise ValueError("values of 'x' must be distinct")
    if ndat < ord_:
        raise ValueError(f"must have at least 'ord'={ord_} points")
    knots = np.concatenate(
        [
            (x[:degree] + x[0]) - x[ord_ - 1],
            x,
            (x[ndat - degree :] + x[ndat - 1]) - x[ndat - 1 - degree],
        ]
    )
    nu = ord_ // 2
    derivs = np.concatenate([[nu], np.zeros(ndat, dtype=int), [nu]])
    xd = np.concatenate([[x[0]], x, [x[ndat - 1]]])
    des = spline_design(knots, xd, ord_, derivs)
    bcoef = r_solve(des, np.concatenate([[0.0], y, [0.0]]))
    kn = knots[ord_ - 1 : knots.size - ord_ + 1]
    coeff = np.zeros((kn.size, ord_))
    coeff[:, 0] = spline_value(knots, bcoef, ord_, kn, 0)
    fact = 1.0
    for i in range(1, ord_):
        fact *= i
        coeff[:, i] = spline_value(knots, bcoef, ord_, kn, i) / fact
    coeff[:, 0] = y
    coeff[0, degree - 1] = 0.0
    coeff[coeff.shape[0] - 1, degree - 1] = 0.0
    return PolySpline(kn, coeff, natural=True)


def back_spline(spl: PolySpline) -> PolySpline:
    """``backSpline.npolySpline``: the inverse of a monotone natural cubic
    spline as a ``polySpline`` whose knots are the spline's values. Each
    piece's quadratic and cubic terms solve the 2x2 system matching the
    inverse slopes at both ends; the end pieces are refitted as
    quadratics, their curvature dropped when it has the wrong sign."""
    from ._rlinalg import r_solve

    knots = spl.knots
    nk = knots.size
    nkm1 = nk - 1
    kdiff = np.diff(knots)
    if np.any(kdiff <= 0):
        raise ValueError("knot positions must be strictly increasing")
    coeff = spl.coefficients
    if coeff.shape[1] != 4:
        raise ValueError("currently implemented only for cubic splines")
    bknots = coeff[:, 0]
    adiff = np.diff(bknots)
    if np.all(adiff < 0):
        rev = True
    elif np.all(adiff > 0):
        rev = False
    else:
        raise ValueError("spline must be monotone")
    bcoeff = np.zeros(coeff.shape)
    bcoeff[:, 0] = knots
    bcoeff[:, 1] = 1.0 / coeff[:, 1]
    a2 = adiff * adiff
    a3 = np.array([_r_pow_scalar(v, 3.0) for v in adiff.tolist()])
    b1 = kdiff - adiff * bcoeff[: nk - 1, 1]
    b2 = bcoeff[1:, 1] - bcoeff[: nk - 1, 1]
    for i in range(nkm1):
        a = np.array([[a2[i], a3[i]], [2.0 * adiff[i], 3.0 * a2[i]]])
        bcoeff[i, 2:4] = r_solve(a, np.array([b1[i], b2[i]]))
    bcoeff[nk - 1, 1:4] = np.nan
    if nk > 2:
        bcoeff[0, 3] = 0.0
        bcoeff[nkm1 - 1, 3] = 0.0
        a = np.array([[adiff[0], adiff[0] * adiff[0]], [1.0, 2.0 * adiff[0]]])
        bcoeff[0, 1:3] = r_solve(a, np.array([kdiff[0], 1.0 / coeff[1, 1]]))
        last = nkm1 - 1
        bcoeff[last, 2] = (kdiff[last] - adiff[last] * bcoeff[last, 1]) / (
            adiff[last] * adiff[last]
        )
    if bcoeff[0, 2] > 0:
        bcoeff[0, 2] = 0.0
        bcoeff[0, 1] = kdiff[0] / adiff[0]
    if bcoeff[nkm1 - 1, 2] < 0:
        bcoeff[nkm1 - 1, 2] = 0.0
        bcoeff[nkm1 - 1, 1] = kdiff[nkm1 - 1] / adiff[nkm1 - 1]
    if rev:
        return PolySpline(bknots[::-1].copy(), bcoeff[::-1].copy(), natural=False)
    return PolySpline(bknots.copy(), bcoeff, natural=False)


class PeriodicBSpline:
    """R's ``pbSpline`` (``splines``), what ``periodicSpline`` returns: the
    B-spline of order ``order`` on ``knots`` with ``coefficients``, periodic
    with ``period``."""

    def __init__(self, knots, coefficients, order: int, period: float):
        self.knots = np.asarray(knots, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.order = int(order)
        self.period = float(period)

    def predict(
        self, x=None, nseg: int = 50, deriv: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """``predict.pbSpline``: ``(x, y)``, the spline (its derivative
        ``deriv``) at ``x``, by default at ``nseg + 1`` points over one
        period from the ``order``-th knot. ``spline_value`` takes each ``x``
        outside the knots after moving it whole periods inside, as R does;
        ``x`` is returned as given."""
        knots = self.knots
        ord_ = self.order
        period = self.period
        ncoeff = self.coefficients.size
        lo = knots[ord_ - 1]
        if x is None:
            x = _seq_int_len(lo, lo + period, nseg + 1)
        x = np.array(x, dtype=float).ravel()
        x_orig = x.copy()
        ind = x < lo
        if ind.any():
            k = np.array([_r_floor_div(v, period) for v in (lo - x[ind]).tolist()])
            x[ind] = x[ind] + period * (1 + k)
        hi = knots[ncoeff]
        ind = x > hi
        if ind.any():
            k = np.array([_r_floor_div(v, period) for v in (x[ind] - hi).tolist()])
            x[ind] = x[ind] - period * (1 + k)
        return x_orig, spline_value(knots, self.coefficients, ord_, x, deriv)


def periodic_spline(
    x, y, *, period: float = 2 * math.pi, order: int = 4
) -> PeriodicBSpline:
    """``periodicSpline(x, y, period, ord)`` (``periodicSpline.default``,
    its knots left to it): the periodic interpolating spline through the
    points sorted by x. The knots are x with its last ``order - 1`` values
    a period down in front and its first ``order`` a period up behind; the
    coefficients solve ``splineDesign`` at x with the
    columns of the basis functions that wrap round added onto the first
    ``order - 1``, by ``qr.coef(qr(.), y)`` (LINPACK), and repeat their
    first ``order - 1`` at the end. R's checks and messages: equal lengths,
    distinct and strictly increasing x, ``order >= 2``, a range of x under
    one period."""
    from ._rlinalg import r_qr, r_qr_coef

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    lenx = x.size
    if lenx != y.size:
        raise ValueError("lengths of 'x' and 'y' must match")
    ind = np.argsort(x, kind="stable")
    x = x[ind]
    if np.unique(x).size != lenx:
        raise ValueError("values of 'x' must be distinct")
    dx = x[1:] - x[: lenx - 1]
    if np.any(dx <= 0):
        raise ValueError("values of 'x' must be strictly increasing")
    if np.isnan(dx).any():
        raise ValueError("missing value where TRUE/FALSE needed")
    ord_ = int(order)
    if ord_ < 2:
        raise ValueError("'ord' must be >= 2")
    degree = ord_ - 1
    start = lenx - (ord_ - 2)
    if start < 0:
        raise ValueError("only 0's may be mixed with negative subscripts")
    head = x[max(start, 1) - 1 :]
    tail = np.full(ord_, np.nan)
    tail[: min(ord_, lenx)] = x[: min(ord_, lenx)]
    knots = np.concatenate([head - period, x, tail + period])
    if (x[lenx - 1] - x[0]) >= period:
        raise ValueError("the range of 'x' values exceeds one period")
    y = y[ind]
    coeff_mat = spline_design(knots, x, ord_)
    sys_mat = coeff_mat[:, :lenx].copy()
    sys_mat[:, :degree] = sys_mat[:, :degree] + coeff_mat[:, lenx : lenx + degree]
    coeff = r_qr_coef(r_qr(sys_mat), y)
    coeff = np.concatenate([coeff, coeff[:degree]])
    return PeriodicBSpline(knots, coeff, ord_, period)

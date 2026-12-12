"""grDevices' ``chull`` (chull.c, calc.R): the convex hull of points in the
plane by Eddy's algorithm (ACM TOMS 523, f2c'd and adapted by B. D.
Ripley), then ordered by angle about the hull's centroid.

The C works on 1-based arrays carved out of one buffer and passes
pointers into them (some of them both input and output of one ``split``
call, and counts stored in the upper end of ``ia``); the port keeps that
buffer, its offsets and its aliasing. Which points lie above a
partitioning line is decided by the C's slope-intercept arithmetic, fused
as R's arm64 build fuses it.
"""

from __future__ import annotations

import math

import numpy as np

from ._rfma import _rfma


class _Ref:
    """A C ``int *``: one slot of a list."""

    __slots__ = ("arr", "i")

    def __init__(self, arr: list, i: int) -> None:
        self.arr = arr
        self.i = i

    def get(self) -> int:
        return self.arr[self.i]

    def set(self, v: int) -> None:
        self.arr[self.i] = v


def _split(X, Y, m, ina, ino, ii, jj, s, abv, abvo, na, maxa, bel, belo, nb, maxb):
    """chull.c's ``split``: of the ``m`` points ``ina[ino:ino + m]``, those
    above the line through points ``ii`` and ``jj`` into ``abv`` from
    ``abvo`` (their number in ``na``, the 1-based position of the farthest
    in ``maxa``) and those below into ``bel`` (``nb``, ``maxb``); ``s = 2``
    keeps only the points above and ``s = -2`` only those below. A
    vertical line orders by ``x`` instead, its side set by ``s`` and the
    line's direction."""
    xt = X[ii]
    vert = X[jj] == xt
    d1 = Y[jj] - Y[ii]
    a = b = 0.0
    neg_dir = False
    if vert:
        neg_dir = (s > 0 and d1 < 0.0) or (s < 0 and d1 > 0.0)
    else:
        a = d1 / (X[jj] - xt)
        b = _rfma(-a, xt, Y[ii])
    up = 0.0
    na.set(0)
    maxa.set(0)
    down = 0.0
    nb.set(0)
    maxb.set(0)
    for i in range(m):
        is_ = ina[ino + i]
        if vert:
            z = xt - X[is_] if neg_dir else X[is_] - xt
        else:
            z = _rfma(-a, X[is_], Y[is_]) - b
        if z > 0.0:
            if s == -2:
                continue
            k = na.get()
            abv[abvo + k] = is_
            na.set(k + 1)
            if z >= up:
                up = z
                maxa.set(k + 1)
        elif s != 2 and z < 0.0:
            k = nb.get()
            bel[belo + k] = is_
            nb.set(k + 1)
            if z <= down:
                down = z
                maxb.set(k + 1)


def _in_chull(n: int, X, Y, m: int, inp: list, buf: list) -> int:
    """chull.c's ``in_chull`` over ``inp`` (1-based subscripts in
    ``inp[0:m]``) with ``buf`` the 4n-int buffer R allocates: ``ih`` at
    0, ``ia`` at n, ``ib`` at 2n, ``il`` at 3n. Returns ``nh``, the
    number of hull vertices, left in counter-clockwise order in ``ih``."""
    # 1-based views: name[k] is buf[base + k - 1]
    IH, IA, IB, IL = 0, n, 2 * n, 3 * n

    def g(base, k):
        return buf[base + k - 1]

    def p(base, k, v):
        buf[base + k - 1] = v

    def ref(base, k):
        return _Ref(buf, base + k - 1)

    def IN(k):
        return inp[k - 1]

    def IN_set(k, v):
        inp[k - 1] = v

    nh = 0
    mx = mn = 0
    if m == 1:
        state = "1pt"
    else:
        p(IL, 1, 2)
        p(IL, 2, 1)
        kn = IN(1)
        kx = IN(2)
        if m == 2:
            state = "2pts"
        else:
            state = "main"
    if state == "main":
        mp1 = m + 1
        mn = 1
        mx = 1
        kx = IN(1)
        maxe = False
        mine = False
        for i in range(2, m + 1):
            j = IN(i)
            d1 = X[j] - X[kx]
            if d1 < 0.0:
                pass
            elif d1 == 0:
                maxe = True
            else:
                maxe = False
                mx = i
                kx = j
            d1 = X[j] - X[kn]
            if d1 < 0.0:
                mine = False
                mn = i
                kn = j
            elif d1 == 0:
                mine = True
        if kx == kn:
            state = "vertical"
        else:
            if maxe or mine:
                if maxe:
                    for i in range(1, m + 1):
                        j = IN(i)
                        if X[j] != X[kx]:
                            continue
                        if Y[j] <= Y[kx]:
                            continue
                        mx = i
                        kx = j
                if mine:
                    for i in range(1, m + 1):
                        j = IN(i)
                        if X[j] != X[kn]:
                            continue
                        if Y[j] >= Y[kn]:
                            continue
                        mn = i
                        kn = j
            p(IH, 1, kx)
            p(IH, 2, kn)
            nh = 3
            inh = 1
            nib = 1
            ma = m
            IN_set(mx, IN(m))
            IN_set(m, kx)
            mm = m - 2
            if mn == m:
                mn = mx
            IN_set(mn, IN(m - 1))
            IN_set(m - 1, kn)
            mb_ = [0]
            mxa_ = [0]
            mxbb_ = [0]
            mbb_ = [0]
            mxb_ = [0]
            _split(
                X, Y, mm, inp, 0, g(IH, 1), g(IH, 2), 0,
                buf, IA, _Ref(mb_, 0), _Ref(mxa_, 0),
                buf, IB, ref(IA, ma), _Ref(mxbb_, 0),
            )  # fmt: skip
            # the left half of the tree
            at_l8 = True
            while True:
                if at_l8:
                    nib += g(IA, ma)
                    ma -= 1
                    at_l8 = False
                if mxa_[0] != 0:
                    p(IL, nh, g(IL, inh))
                    p(IL, inh, nh)
                    p(IH, nh, g(IA, mxa_[0]))
                    p(IA, mxa_[0], g(IA, mb_[0]))
                    mb_[0] -= 1
                    nh += 1
                    if mb_[0] != 0:
                        ilinh = g(IL, inh)
                        _split(
                            X, Y, mb_[0], buf, IA, g(IH, inh), g(IH, ilinh), 1,
                            buf, IA, _Ref(mbb_, 0), _Ref(mxa_, 0),
                            buf, IB + nib - 1, ref(IA, ma), _Ref(mxb_, 0),
                        )  # fmt: skip
                        mb_[0] = mbb_[0]
                        at_l8 = True
                        continue
                    inh = g(IL, inh)
                to_l12 = False
                while True:
                    inh = g(IL, inh)
                    ma += 1
                    nib -= g(IA, ma)
                    if ma >= m:
                        to_l12 = True
                        break
                    if g(IA, ma) != 0:
                        break
                if to_l12:
                    break
                ilinh = g(IL, inh)
                _split(
                    X, Y, g(IA, ma), buf, IB + nib - 1, g(IH, inh), g(IH, ilinh), 2,
                    buf, IA, _Ref(mb_, 0), _Ref(mxa_, 0),
                    buf, IB + nib - 1, _Ref(mbb_, 0), _Ref(mxb_, 0),
                )  # fmt: skip
                p(IA, ma, mbb_[0])
            # the right half of the tree
            mxb_[0] = mxbb_[0]
            ma = m
            mb_[0] = g(IA, ma)
            nia = 1
            p(IA, ma, 0)
            at_l13 = True
            while True:
                if at_l13:
                    nia += g(IA, ma)
                    ma -= 1
                    at_l13 = False
                if mxb_[0] != 0:
                    p(IL, nh, g(IL, inh))
                    p(IL, inh, nh)
                    p(IH, nh, g(IB, mxb_[0]))
                    p(IB, mxb_[0], g(IB, mb_[0]))
                    mb_[0] -= 1
                    nh += 1
                    if mb_[0] != 0:
                        ilinh = g(IL, inh)
                        _split(
                            X, Y, mb_[0], buf, IB + nib - 1, g(IH, inh), g(IH, ilinh), -1,
                            buf, IA + nia - 1, ref(IA, ma), _Ref(mxa_, 0),
                            buf, IB + nib - 1, _Ref(mbb_, 0), _Ref(mxb_, 0),
                        )  # fmt: skip
                        mb_[0] = mbb_[0]
                        at_l13 = True
                        continue
                    inh = g(IL, inh)
                finis = False
                while True:
                    inh = g(IL, inh)
                    ma += 1
                    if ma == mp1:
                        finis = True
                        break
                    nia -= g(IA, ma)
                    if g(IA, ma) != 0:
                        break
                if finis:
                    break
                ilinh = g(IL, inh)
                _split(
                    X, Y, g(IA, ma), buf, IA + nia - 1, g(IH, inh), g(IH, ilinh), -2,
                    buf, IA + nia - 1, _Ref(mbb_, 0), _Ref(mxa_, 0),
                    buf, IB + nib - 1, _Ref(mb_, 0), _Ref(mxb_, 0),
                )  # fmt: skip
            state = "finis"
    if state == "vertical":
        kx = IN(1)
        kn = IN(1)
        for i in range(1, m + 1):
            j = IN(i)
            if Y[j] > Y[kx]:
                mx = i
                kx = j
            if Y[j] < Y[kn]:
                mn = i
                kn = j
        state = "1pt" if kx == kn else "2pts"
    if state == "2pts":
        p(IH, 1, kx)
        p(IH, 2, kn)
        nh = 2 if (X[kn] == X[kx] and Y[kn] == Y[kx]) else 3
    elif state == "1pt":
        nh = 2
        p(IH, 1, IN(1))
        p(IL, 1, 1)
    nh -= 1
    for i in range(1, nh + 1):
        p(IA, i, g(IH, i))
    j = g(IL, 1)
    for i in range(2, nh + 1):
        p(IH, i, g(IA, j))
        j = g(IL, j)
    return nh


def chull(x, y) -> np.ndarray:
    """grDevices' ``chull(x, y)``: the 1-based indices of the points on the
    convex hull, from C ``chull`` (the vertices ``in_chull`` finds, in
    reverse), then ordered by the angle ``atan2(y - ȳ, -(x - x̄))`` about
    the ``colMeans`` of the hull's vertices. Points on an edge are not
    vertices."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = max(x.size, y.size)
    if x.size != y.size:
        x = np.resize(x, n)
        y = np.resize(y, n)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("finite coordinates are needed")
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if n == 1:
        return np.ones(1, dtype=np.int32)
    X = [0.0, *x.tolist()]
    Y = [0.0, *y.tolist()]
    inp = list(range(1, n + 1))
    buf = [0] * (4 * n)
    nh = _in_chull(n, X, Y, n, inp, buf)
    res = np.array([buf[nh - 1 - i] for i in range(nh)], dtype=np.int32)
    if res.size < 2:
        return res
    from ._rsum import r_colsums

    hx, hy = x[res - 1], y[res - 1]
    cx, cy = r_colsums(np.column_stack([hx, hy]), mean=True).tolist()
    angs = np.array([math.atan2(b - cy, -(a - cx)) for a, b in zip(hx, hy)])
    return res[np.argsort(angs, kind="stable")]

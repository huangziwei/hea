"""quantreg's ``rqbr`` (rqbr.f, quantreg 6.1, GPL >= 2): Koenker and
d'Orey's version of the Barrodale-Roberts simplex for a regression
quantile (algorithm AS 229), with the whole quantile process when ``t`` is
outside [0, 1] and the rank-inversion confidence intervals when ``lci1``.

The Python copy follows the compiled Ratfor output label by label: a
``label`` names the statement the Fortran's next ``go to`` reaches. Loops
whose iterations are independent (the pivot, the sign flips, the row and
column swaps) run as array operations; every running sum keeps the
Fortran's order. Where R's arm64 build of quantreg contracts ``a + b*c``
into one ``fmadd``/``fmsub`` (the marginal costs ``wa(m2,j) +
wa(m3,j)*t``, the pivot's ``wa(i,j) - d*wa(out,j)``, the sums of the
primal and dual objectives, the next ``t`` and the rank statistics), the
copy contracts it too (:func:`hea._rfma._rfma`); its products by a sign
or by one half are exact either way. ``float(m)`` is the single-precision
REAL of ``m``. Division by zero and overflow give IEEE's results silently,
as the Fortran's do.
"""

from __future__ import annotations

import math

import numpy as np

from .._dispatch import rs_fn
from .._rfma import _rfma, _rfma_dot, _rfma_vec

_rqbr_rs = rs_fn("rqbr_impl")


def rqbr(a, b, t, toler, nsol, ndsol, qn, cutoff, big, lci1) -> dict:
    """``.Fortran("rqbr", ...)`` as ``rq.fit.br`` calls it: ``a`` the
    ``m x nn`` design and ``b`` the response. Returns the outputs R reads:
    ``flag`` (``ift``), ``coef`` (``x``), ``resid`` (``e``), ``sol``
    (``nn + 3`` rows by ``nsol``), ``dsol`` (``m`` by ``ndsol``),
    ``lsol``, ``h`` (``nn`` by ``nsol``), ``ci`` and ``tnmat`` (4 by
    ``nn``), each array column-major as R holds it."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    qn = np.asarray(qn, dtype=float).ravel()
    m, nn = a.shape
    if _rqbr_rs is not None:
        out = _rqbr_rs(
            np.asfortranarray(a).ravel(order="F"),
            b,
            m,
            nn,
            float(t),
            float(toler),
            int(nsol),
            int(ndsol),
            qn,
            float(cutoff),
            float(big),
            bool(lci1),
        )
        flag, coef, resid, sol, dsol, lsol, h, ci, tnmat = out
        return {
            "flag": int(flag),
            "coef": np.asarray(coef),
            "resid": np.asarray(resid),
            "sol": np.asarray(sol).reshape((nn + 3, nsol), order="F"),
            "dsol": np.asarray(dsol).reshape((m, ndsol), order="F"),
            "lsol": int(lsol),
            "h": np.asarray(h).reshape((nn, nsol), order="F"),
            "ci": np.asarray(ci).reshape((4, nn), order="F"),
            "tnmat": np.asarray(tnmat).reshape((4, nn), order="F"),
        }
    return _rqbr_py(a, b, t, toler, nsol, ndsol, qn, cutoff, big, lci1)


def _sign(x):
    """Fortran's ``sign(one, x)``: 1 with the sign bit of ``x``."""
    return np.copysign(1.0, x)


@np.errstate(all="ignore")
def _rqbr_py(a_in, b_in, t, toler, nsol, ndsol, qn_in, cutoff, big, lci1) -> dict:
    m, nn = a_in.shape
    # the dimension arguments R passes, fixed for the arrays' layouts
    m5, n3, n4 = m + 5, nn + 3, nn + 4
    # 1-based copies of R's arguments, zero-filled as R allocates them
    a = np.zeros((m + 1, nn + 1))
    a[1:, 1:] = a_in
    b = np.zeros(m + 1)
    b[1:] = b_in
    qn = np.zeros(nn + 1)
    qn[1:] = qn_in
    x = np.zeros(nn + 1)
    e = np.zeros(m + 1)
    s = np.zeros(m + 1, dtype=np.int64)
    wa = np.zeros((m5 + 1, n4 + 1))
    wb = np.zeros(m + 1)
    sol = np.zeros((n3 + 1, nsol + 1))
    dsol = np.zeros((m + 1, ndsol + 1))
    h = np.zeros((nn + 1, nsol + 1), dtype=np.int64)
    ci = np.zeros((5, nn + 1))
    tnmat = np.zeros((5, nn + 1))
    lsol = 0

    n = nn
    ift = 0
    wa[m + 2, nn + 1] = 1.0
    if m <= 0 or n <= 0:
        ift = 6
    if ift <= 2:
        half = 0.5
        iend = True
        lci2 = False
        lup = True
        idxcf = 0
        tnew = 0.0
        tn = 0.0
        told = 0.0
        m1, m2, m3, m4 = m + 1, m + 2, m + 3, m + 4
        n1, n2 = n + 1, n + 2
        x[1 : n + 1] = 0.0
        e[1 : m + 1] = 0.0
        t1 = 0.0
        if t < 0.0 or t > 1.0:
            t0 = 1.0 / (2.0 * float(np.float32(m)))
            t1 = 1.0 - t0
            t = t0
            iend = False
            lci1 = False
        smax = 0.0
        dif = 0.0
        init = stage = test = False
        kr = kl = kount = k = 1
        in_ = out = jmin = 1
        pivot = 0.0
        label = "23016"
        while True:
            if label == "23016":
                # the tableau: the design without column idxcf, the rows'
                # labels, b, tnew * a(., idxcf) and their difference
                cols = [j for j in range(1, nn + 1) if j != idxcf][:nn]
                wa[1 : m + 1, 1 : len(cols) + 1] = a[1 : m + 1, cols]
                wa[1 : m + 1, n4] = n + np.arange(1, m + 1)
                wa[1 : m + 1, n2] = b[1 : m + 1]
                if idxcf != 0:
                    wa[1 : m + 1, n3] = tnew * a[1 : m + 1, idxcf]
                else:
                    wa[1 : m + 1, n3] = 0.0
                wa[1 : m + 1, n1] = wa[1 : m + 1, n2] - wa[1 : m + 1, n3]
                neg = np.nonzero(wa[1 : m + 1, n1] < 0.0)[0] + 1
                wa[neg, 1 : n4 + 1] = -wa[neg, 1 : n4 + 1]
                wa[m4, 1 : n + 1] = np.arange(1, n + 1)
                wa[m2, 1 : n + 1] = 0.0
                wa[m3, 1 : n + 1] = 0.0
                sg4 = _sign(wa[m4, 1 : n + 1])
                for i in range(1, m + 1):
                    aux = sg4 * wa[i, 1 : n + 1]
                    si = math.copysign(1.0, wa[i, n4])
                    wa[m2, 1 : n + 1] = _rfma_vec(aux, 1.0 - si, wa[m2, 1 : n + 1])
                    wa[m3, 1 : n + 1] = wa[m3, 1 : n + 1] + aux * si
                wa[m3, 1 : n + 1] = wa[m3, 1 : n + 1] + wa[m3, 1 : n + 1]
                dif = 0.0
                init = False
                if not lci2:
                    acc = np.zeros(n)
                    for i in range(1, m + 1):
                        acc = acc + a[i, 1 : n + 1]
                    wa[m5, 1 : n + 1] = acc / float(np.float32(m))
                lsol = 1
                kount = 0
                label = "23045"
            elif label == "23045":
                # the marginal costs
                wa[m1, 1 : n + 1] = _rfma_vec(wa[m3, 1 : n + 1], t, wa[m2, 1 : n + 1])
                if not init:
                    stage = True
                    kr = 1
                    kl = 1
                    label = "30"
                else:
                    label = "23052"
            elif label == "23052":
                stage = False
                label = "23055"
            elif label == "23055":
                # the vector to enter the basis
                mx = -big
                for j in range(kr, n + 1):
                    d = wa[m1, j]
                    if d < 0.0:
                        if d > -2.0:
                            continue
                        d = -d - 2.0
                    if d > mx:
                        mx = d
                        in_ = j
                if mx <= toler:
                    label = "23054"
                    continue
                if wa[m1, in_] <= 0.0:
                    wa[1 : m4 + 1, in_] = -wa[1 : m4 + 1, in_]
                    wa[m1, in_] = wa[m1, in_] - 2.0
                    wa[m2, in_] = wa[m2, in_] - 2.0
                label = "23072"
            elif label == "23072":
                # the vector to leave the basis: the ratios of the rows
                # kl..m whose entry in column in exceeds toler
                col = wa[kl : m + 1, in_]
                rows = np.nonzero(col > toler)[0]
                k = int(rows.size)
                if k:
                    wb[1 : k + 1] = wa[rows + kl, n1] / col[rows]
                    s[1 : k + 1] = rows + kl
                    test = True
                label = "23079"
            elif label == "23079":
                if k <= 0:
                    test = False
                else:
                    mn = big
                    for i in range(1, k + 1):
                        if wb[i] < mn:
                            jmin = i
                            mn = wb[i]
                            out = int(s[i])
                    wb[jmin] = wb[k]
                    s[jmin] = s[k]
                    k -= 1
                if not test and stage:
                    label = "23081"
                    continue
                if not test:
                    label = "23047"
                    continue
                pivot = wa[out, in_]
                if wa[m1, in_] - pivot - pivot <= toler:
                    label = "10"
                    continue
                d = wa[out, kr : n3 + 1].copy()
                wa[m1, kr : n3 + 1] = wa[m1, kr : n3 + 1] - d - d
                wa[m2, kr : n3 + 1] = wa[m2, kr : n3 + 1] - d - d
                wa[out, kr : n3 + 1] = -d
                wa[out, n4] = -wa[out, n4]
            elif label == "23081":
                # linear dependence in stage 1: column in to position kr
                tmp = wa[1 : m4 + 1, kr].copy()
                wa[1 : m4 + 1, kr] = wa[1 : m4 + 1, in_]
                wa[1 : m4 + 1, in_] = tmp
                kr += 1
                label = "20"
            elif label == "10":
                # pivot on wa(out, in)
                cols = np.array(
                    [j for j in range(kr, n3 + 1) if j != in_], dtype=np.intp
                )
                rows = np.array(
                    [i for i in range(1, m3 + 1) if i != out], dtype=np.intp
                )
                wa[out, cols] = wa[out, cols] / pivot
                dcol = wa[rows, in_].copy()
                blk = np.ix_(rows, cols)
                wa[blk] = _rfma_vec(-dcol[:, None], wa[out, cols][None, :], wa[blk])
                wa[rows, in_] = -wa[rows, in_] / pivot
                wa[out, in_] = 1.0 / pivot
                d = wa[out, n4]
                wa[out, n4] = wa[m4, in_]
                wa[m4, in_] = d
                kount += 1
                if not stage:
                    label = "23055"
                    continue
                # interchange rows in stage 1
                kl += 1
                tmp = wa[out, kr : n4 + 1].copy()
                wa[out, kr : n4 + 1] = wa[kount, kr : n4 + 1]
                wa[kount, kr : n4 + 1] = tmp
                label = "20"
            elif label == "20":
                if kount + kr == n1:
                    label = "23052"
                    continue
                label = "30"
            elif label == "30":
                mx = -1.0
                for j in range(kr, n + 1):
                    if abs(wa[m4, j]) <= n:
                        d = abs(wa[m1, j])
                        if d > mx:
                            mx = d
                            in_ = j
                if wa[m1, in_] < 0.0:
                    wa[1 : m4 + 1, in_] = -wa[1 : m4 + 1, in_]
                label = "23072"
            elif label == "23054":
                if kr == 1:
                    for j in range(1, n + 1):
                        d = abs(wa[m1, j])
                        if d <= toler or 2.0 - d <= toler:
                            ift = 1
                            wa[m2, nn + 1] = 0.0
                            break
                label = "80"
            elif label == "80":
                kount = 0
                total = 0.0
                if not lci2:
                    for i in range(1, kl):
                        kk = int(abs(wa[i, n4]))
                        x[kk] = wa[i, n1] * math.copysign(1.0, wa[i, n4])
                for i in range(1, n + 1):
                    kd = int(abs(wa[m4, i]) - n)
                    dsol[kd, lsol] = _rfma(wa[m1, i], 0.5, 1.0)
                    if wa[m4, i] < 0.0:
                        dsol[kd, lsol] = 1.0 - dsol[kd, lsol]
                    if not lci2:
                        total = _rfma(x[i], wa[m5, i], total)
                        sol[i + 3, lsol] = x[i]
                        h[i, lsol] = kd
                lab = wa[kl : m + 1, n4]
                kds = (np.abs(lab) - n).astype(np.int64)
                dsol[kds[lab < 0.0], lsol] = 0.0
                dsol[kds[lab > 0.0], lsol] = 1.0
                if not lci2:
                    sol[1, lsol] = smax
                    sol[2, lsol] = total
                    d = wa[kl : m + 1, n1] * _sign(wa[kl : m + 1, n4])
                    f = _rfma_vec(_sign(d) - 1.0, half, smax)
                    sol[3, lsol] = _rfma_dot(f, d)
                    dsol[1 : m + 1, lsol + 1] = dsol[1 : m + 1, lsol]
                if lci2:
                    # the next theta
                    a1 = _rfma_dot(
                        a[1 : m + 1, idxcf], (dsol[1 : m + 1, lsol] + t) - 1.0
                    )
                    tn = a1 / math.sqrt(qn[idxcf] * t * (1.0 - t))
                    if abs(tn) < cutoff:
                        smax = big if lup else -big
                        for i in range(1, kl):
                            kk = int(abs(wa[i, n4]))
                            sg = math.copysign(1.0, wa[i, n4])
                            sol[kk, 1] = wa[i, n2] * sg
                            sol[kk, 2] = wa[i, n3] * sg / tnew
                        for i in range(kl, m + 1):
                            a1 = 0.0
                            b1 = 0.0
                            kk = int(abs(wa[i, n4]) - n)
                            col = 1
                            for j in range(1, n + 1):
                                if j == idxcf:
                                    col += 1
                                a1 = _rfma(a[kk, col], sol[j, 1], a1)
                                b1 = _rfma(a[kk, col], sol[j, 2], b1)
                                col += 1
                            tnt = (b[kk] - a1) / (a[kk, idxcf] - b1)
                            if lup:
                                if tnt > tnew and tnt < smax:
                                    smax = tnt
                                    out = i
                            elif tnt < tnew and tnt > smax:
                                smax = tnt
                                out = i
                        if lup:
                            told = tnew
                            tnew = smax + toler
                            ci[3, idxcf] = told - toler
                            tnmat[3, idxcf] = tn
                            if not (tnew < big - toler):
                                ci[3, idxcf] = big
                                ci[4, idxcf] = big
                                tnmat[3, idxcf] = tn
                                tnmat[4, idxcf] = tn
                                lup = False
                                label = "70"
                                continue
                        else:
                            told = tnew
                            tnew = smax - toler
                            ci[2, idxcf] = told + toler
                            tnmat[2, idxcf] = tn
                            if not (tnew > -big + toler):
                                ci[2, idxcf] = -big
                                ci[1, idxcf] = -big
                                tnmat[2, idxcf] = tn
                                tnmat[1, idxcf] = tn
                                lup = True
                                label = "60"
                                continue
                        # the new marginal costs
                        wa[1 : m + 1, n3] = wa[1 : m + 1, n3] / told * tnew
                        wa[1 : m + 1, n1] = wa[1 : m + 1, n2] - wa[1 : m + 1, n3]
                        d = wa[out, kr : n3 + 1].copy()
                        wa[m1, kr : n3 + 1] = wa[m1, kr : n3 + 1] - d - d
                        wa[m2, kr : n3 + 1] = wa[m2, kr : n3 + 1] - d - d
                        wa[out, kr : n3 + 1] = -d
                        wa[out, n4] = -wa[out, n4]
                        init = True
                    elif lup:
                        ci[4, idxcf] = tnew - toler
                        tnmat[4, idxcf] = tn
                        lup = False
                        label = "70"
                        continue
                    else:
                        ci[1, idxcf] = tnew + toler
                        tnmat[1, idxcf] = tn
                        lup = True
                        label = "60"
                        continue
                if iend and not lci2:
                    label = "40"
                    continue
                if not lci2:
                    init = True
                    lsol += 1
                    s[1 : m + 1] = 0
                    x[1 : n + 1] = 0.0
                    # the next t
                    smax = 2.0
                    for j in range(1, n + 1):
                        b1 = wa[m3, j]
                        a1 = (-2.0 - wa[m2, j]) / b1
                        b1 = -(wa[m2, j] / b1)
                        if a1 >= t and a1 < smax:
                            smax = a1
                            dif = (b1 - a1) / 2.0
                        if b1 > t and b1 < smax:
                            smax = b1
                            dif = (b1 - a1) / 2.0
                    tnt = _rfma(1.0 + abs(dif), toler, smax)
                    if tnt >= t1 + toler:
                        iend = True
                    t = tnt
                    if iend:
                        t = t1
                label = "23045"
            elif label == "23047":
                wa[m2, nn + 1] = 2.0
                ift = 2
                label = "50"
            elif label == "40":
                if lsol > 2:
                    sol[1, 1] = 0.0
                    sol[3, 1] = 0.0
                    sol[1, lsol] = 1.0
                    sol[3, lsol] = 0.0
                    dsol[1 : m + 1, 1] = 1.0
                    dsol[1 : m + 1, lsol] = 0.0
                    dsol[1 : m + 1, lsol + 1] = 0.0
                rows = np.nonzero(wa[1:kl, n1] < 0.0)[0] + 1
                wa[rows, kr : n4 + 1] = -wa[rows, kr : n4 + 1]
                label = "50"
            elif label == "50":
                if not lci2:
                    lab = wa[kl : m + 1, n4]
                    d = wa[kl : m + 1, n1] * _sign(lab)
                    sd = _sign(d)
                    total = _rfma_dot(d * sd, _rfma_vec(sd, t - half, half))
                    e[(np.abs(lab).astype(np.int64) - n)] = d
                    wa[m2, n2] = kount
                    wa[m1, n2] = n1 - kr
                    wa[m1, n1] = total
                if wa[m2, nn + 1] == 2.0 or not lci1:
                    break
                if lci2:
                    label = "23016"
                    continue
                lci2 = True
                n = nn - 1
                n1, n2, n3, n4 = n + 1, n + 2, n + 3, n + 4
                label = "60"
            elif label == "60":
                idxcf += 1
                if idxcf > nn:
                    break
                label = "70"
            elif label == "70":
                if lup:
                    tnew = x[idxcf] + toler
                    told = tnew
                    ci[3, idxcf] = x[idxcf]
                    tnmat[3, idxcf] = 0.0
                else:
                    tnew = x[idxcf] - toler
                    told = tnew
                    ci[2, idxcf] = x[idxcf]
                    tnmat[2, idxcf] = 0.0
                label = "23016"
        # the dual solution as it was before the intervals
        dsol[1 : m + 1, lsol] = dsol[1 : m + 1, lsol + 1]
    return {
        "flag": ift,
        "coef": x[1:].copy(),
        "resid": e[1:].copy(),
        "sol": sol[1:, 1:].copy(),
        "dsol": dsol[1:, 1:].copy(),
        "lsol": lsol,
        "h": h[1:, 1:].copy(),
        "ci": ci[1:, 1:].copy(),
        "tnmat": tnmat[1:, 1:].copy(),
    }

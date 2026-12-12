"""CXSparse's sparse QR as Matrix's ``qr()`` factors a ``dgCMatrix``
(``dgCMatrix_orf``): ``cs_sqr`` — the column ordering, the elimination tree of
``A'A`` and the row permutation — then ``cs_qr``'s Householder factorization.

The Python twin of the extension's ``cs_qr`` (``rust/src/csparse.rs``), statement
for statement: ``cs_amd`` at ``order = 3`` keeps ``int`` arithmetic where it can
wrap (the hash of a node's adjacency and the mark counter), the two reductions
of ``cs_happly`` and ``cs_house`` add their first ``4 floor(len/4)`` products
rounded and in order and fuse the rest, as clang compiles Matrix.so on arm64,
and ``x -= v*tau`` is one fused multiply-subtract (:func:`hea._rfma._rfma`,
unfused off arm64). ``cs_post`` and ``cs_counts`` only size ``R``'s
allocation and are not ported; nor is ``R`` above its diagonal, which
``rankMatrix`` does not read.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ._libm import c_div, c_sqrt
from ._rfma import _rfma


def _i32(v: int) -> int:
    """``v`` wrapped to a C ``int``."""
    return ((v + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def _flip(i: int) -> int:
    """``CS_FLIP``."""
    return -i - 2


class _Cs:
    """A compressed-column ``cs`` (``nz == -1``), ``cs_spalloc (m, n, nzmax,
    values, 0)``; ``nzmax`` is upstream's, which ``cs_amd``'s garbage
    collection reads."""

    __slots__ = ("i", "m", "n", "nzmax", "p", "x")

    def __init__(self, m: int, n: int, nzmax: int, values: bool):
        nzmax = max(nzmax, 1)
        self.m, self.n, self.nzmax = m, n, nzmax
        self.p = [0] * (n + 1)
        self.i = [0] * nzmax
        self.x = [0.0] * nzmax if values else None

    def sprealloc(self, nzmax: int) -> None:
        """``cs_sprealloc (A, nzmax)`` on a compressed-column matrix."""
        nzmax = max(self.p[self.n] if nzmax <= 0 else nzmax, 1)
        self.i = (self.i + [0] * nzmax)[:nzmax]
        if self.x is not None:
            self.x = (self.x + [0.0] * nzmax)[:nzmax]
        self.nzmax = nzmax


def _cumsum(p: list, c: list, n: int) -> None:
    """``cs_cumsum``: ``p[0..n]`` the cumulative sum of ``c``, copied back
    into ``c``."""
    nz = 0
    for i in range(n):
        p[i] = nz
        nz += c[i]
        c[i] = p[i]
    p[n] = nz


def _transpose(a: _Cs, values: bool) -> _Cs:
    """``cs_transpose``."""
    m, n = a.m, a.n
    c = _Cs(n, m, a.p[n], values and a.x is not None)
    w = [0] * m
    for p in range(a.p[n]):
        w[a.i[p]] += 1
    _cumsum(c.p, w, m)
    for j in range(n):
        for p in range(a.p[j], a.p[j + 1]):
            q = w[a.i[p]]
            w[a.i[p]] += 1
            c.i[q] = j
            if c.x is not None and a.x is not None:
                c.x[q] = a.x[p]
    return c


def _scatter_pattern(a: _Cs, j: int, w: list, mark: int, ci: list, nz: int) -> int:
    """``cs_scatter`` without values: append ``A(:,j)``'s rows not yet marked
    with ``mark`` to ``ci``, from ``nz``."""
    for p in range(a.p[j], a.p[j + 1]):
        i = a.i[p]
        if w[i] < mark:
            w[i] = mark
            if len(ci) <= nz:
                ci.extend([0] * (nz + 1 - len(ci)))
            ci[nz] = i
            nz += 1
    return nz


def _multiply_pattern(a: _Cs, b: _Cs) -> _Cs:
    """``cs_multiply (A, B)`` for two pattern matrices."""
    m, n = a.m, b.n
    w = [0] * m
    c = _Cs(m, n, a.p[a.n] + b.p[n], False)
    nz = 0
    for j in range(n):
        c.p[j] = nz
        for p in range(b.p[j], b.p[j + 1]):
            nz = _scatter_pattern(a, b.i[p], w, j + 1, c.i, nz)
    c.p[n] = nz
    del c.i[max(nz, 1) :]
    c.sprealloc(0)
    return c


def _drop_diag(c: _Cs) -> None:
    """``cs_fkeep (C, &cs_diag, NULL)`` on a pattern matrix."""
    n = c.n
    nz = 0
    for j in range(n):
        p = c.p[j]
        c.p[j] = nz
        while p < c.p[j + 1]:
            if c.i[p] != j:
                c.i[nz] = c.i[p]
                nz += 1
            p += 1
    c.p[n] = nz
    c.sprealloc(0)


def _permute_cols(a: _Cs, q: list) -> _Cs:
    """``cs_permute (A, NULL, q, 0)``: ``A(:,q)``, pattern only."""
    n = a.n
    c = _Cs(a.m, n, a.p[n], False)
    nz = 0
    for k in range(n):
        c.p[k] = nz
        j = q[k]
        for t in range(a.p[j], a.p[j + 1]):
            c.i[nz] = a.i[t]
            nz += 1
    c.p[n] = nz
    return c


def _tdfs(j: int, k: int, head: list, nxt: list, post: list, stack: list) -> int:
    """``cs_tdfs``: postorder the tree rooted at ``j``, from position ``k``."""
    top = 0
    stack[0] = j
    while top >= 0:
        p = stack[top]
        i = head[p]
        if i == -1:
            top -= 1
            post[k] = p
            k += 1
        else:
            head[p] = nxt[i]
            top += 1
            stack[top] = i
    return k


def _wclear(mark: int, lemax: int, w: list, n: int) -> int:
    """``cs_wclear``, its ``mark + lemax`` in ``int``."""
    if mark < 2 or _i32(mark + lemax) < 0:
        for k in range(n):
            if w[k] != 0:
                w[k] = 1
        return 2
    return mark


def _amd_ata(a: _Cs) -> list:
    """``cs_amd (3, A)``: the approximate minimum degree ordering of
    ``A'A``."""
    n = a.n
    at = _transpose(a, False)
    dense = min(int(max(16.0, 10.0 * math.sqrt(n))), n - 2)
    c = _multiply_pattern(at, a)
    del at
    _drop_diag(c)
    cnz = c.p[n]
    c.sprealloc(cnz + cnz // 5 + 2 * n)
    nzmax = c.nzmax
    cp, ci = c.p, c.i

    np1 = n + 1
    pv = [0] * np1
    length = [0] * np1
    nv = [0] * np1
    nxt = [0] * np1
    head = [0] * np1
    elen = [0] * np1
    degree = [0] * np1
    w = [0] * np1
    hhead = [0] * np1
    last = pv

    for k in range(n):
        length[k] = cp[k + 1] - cp[k]
    length[n] = 0
    for i in range(n + 1):
        head[i] = -1
        last[i] = -1
        nxt[i] = -1
        hhead[i] = -1
        nv[i] = 1
        w[i] = 1
        elen[i] = 0
        degree[i] = length[i]
    lemax = 0
    mark = _wclear(0, 0, w, n)
    elen[n] = -2
    cp[n] = -1
    w[n] = 0
    nel = 0
    for i in range(n):
        d = degree[i]
        if d == 0:
            elen[i] = -2
            nel += 1
            cp[i] = -1
            w[i] = 0
        elif d > dense:
            nv[i] = 0
            elen[i] = -1
            nel += 1
            cp[i] = _flip(n)
            nv[n] += 1
        else:
            if head[d] != -1:
                last[head[d]] = i
            nxt[i] = head[d]
            head[d] = i
    mindeg = 0
    while nel < n:
        # --- Select node of minimum approximate degree
        k = -1
        while mindeg < n:
            k = head[mindeg]
            if k != -1:
                break
            mindeg += 1
        if nxt[k] != -1:
            last[nxt[k]] = -1
        head[mindeg] = nxt[k]
        elenk = elen[k]
        nvk = nv[k]
        nel += nvk
        # --- Garbage collection
        if elenk > 0 and cnz + mindeg >= nzmax:
            for j in range(n):
                p = cp[j]
                if p >= 0:
                    cp[j] = ci[p]
                    ci[p] = _flip(j)
            q = p = 0
            while p < cnz:
                j = _flip(ci[p])
                p += 1
                if j >= 0:
                    ci[q] = cp[j]
                    cp[j] = q
                    q += 1
                    for _ in range(max(length[j] - 1, 0)):
                        ci[q] = ci[p]
                        q += 1
                        p += 1
            cnz = q
        # --- Construct new element
        dk = 0
        nv[k] = -nvk
        p = cp[k]
        pk1 = p if elenk == 0 else cnz
        pk2 = pk1
        for k1 in range(1, elenk + 2):
            if k1 > elenk:
                e = k
                pj = p
                ln = length[k] - elenk
            else:
                e = ci[p]
                p += 1
                pj = cp[e]
                ln = length[e]
            for _ in range(ln):
                i = ci[pj]
                pj += 1
                nvi = nv[i]
                if nvi <= 0:
                    continue
                dk += nvi
                nv[i] = -nvi
                ci[pk2] = i
                pk2 += 1
                if nxt[i] != -1:
                    last[nxt[i]] = last[i]
                if last[i] != -1:
                    nxt[last[i]] = nxt[i]
                else:
                    head[degree[i]] = nxt[i]
            if e != k:
                cp[e] = _flip(k)
                w[e] = 0
        if elenk != 0:
            cnz = pk2
        degree[k] = dk
        cp[k] = pk1
        length[k] = pk2 - pk1
        elen[k] = -2
        # --- Find set differences
        mark = _wclear(mark, _i32(lemax), w, n)
        for pk in range(pk1, pk2):
            i = ci[pk]
            eln = elen[i]
            if eln <= 0:
                continue
            nvi = -nv[i]
            wnvi = mark - nvi
            start = cp[i]
            for pp in range(start, start + eln):
                e = ci[pp]
                if w[e] >= mark:
                    w[e] -= nvi
                elif w[e] != 0:
                    w[e] = degree[e] + wnvi
        # --- Degree update
        for pk in range(pk1, pk2):
            i = ci[pk]
            p1 = cp[i]
            p2 = p1 + elen[i] - 1
            pn = p1
            h = 0
            d = 0
            for pp in range(p1, p2 + 1):
                e = ci[pp]
                if w[e] != 0:
                    dext = w[e] - mark
                    if dext > 0:
                        d += dext
                        ci[pn] = e
                        pn += 1
                        h = _i32(h + e)
                    else:
                        cp[e] = _flip(k)
                        w[e] = 0
            elen[i] = pn - p1 + 1
            p3 = pn
            p4 = p1 + length[i]
            pp = p2 + 1
            while pp < p4:
                j = ci[pp]
                pp += 1
                nvj = nv[j]
                if nvj <= 0:
                    continue
                d += nvj
                ci[pn] = j
                pn += 1
                h = _i32(h + j)
            if d == 0:
                cp[i] = _flip(k)
                nvi = -nv[i]
                dk -= nvi
                nvk += nvi
                nel += nvi
                nv[i] = 0
                elen[i] = -1
            else:
                degree[i] = min(degree[i], d)
                ci[pn] = ci[p3]
                ci[p3] = ci[p1]
                ci[p1] = k
                length[i] = pn - p1 + 1
                hpos = _i32(-h) if h < 0 else h
                hh = abs(hpos) % n
                if hpos < 0:
                    hh = -hh
                nxt[i] = hhead[hh]
                hhead[hh] = i
                last[i] = hh
        degree[k] = dk
        lemax = max(lemax, dk)
        mark = _wclear(_i32(mark + _i32(lemax)), _i32(lemax), w, n)
        # --- Supernode detection
        for pk in range(pk1, pk2):
            i = ci[pk]
            if nv[i] >= 0:
                continue
            h = last[i]
            i = hhead[h]
            hhead[h] = -1
            while i != -1 and nxt[i] != -1:
                ln = length[i]
                eln = elen[i]
                for pp in range(cp[i] + 1, cp[i] + ln):
                    w[ci[pp]] = mark
                jlast = i
                j = nxt[i]
                while j != -1:
                    ok = length[j] == ln and elen[j] == eln
                    pp = cp[j] + 1
                    while ok and pp <= cp[j] + ln - 1:
                        if w[ci[pp]] != mark:
                            ok = False
                        pp += 1
                    if ok:
                        cp[j] = _flip(i)
                        nv[i] += nv[j]
                        nv[j] = 0
                        elen[j] = -1
                        j = nxt[j]
                        nxt[jlast] = j
                    else:
                        jlast = j
                        j = nxt[j]
                i = nxt[i]
                mark = _i32(mark + 1)
        # --- Finalize new element
        p = pk1
        for pk in range(pk1, pk2):
            i = ci[pk]
            nvi = -nv[i]
            if nvi <= 0:
                continue
            nv[i] = nvi
            d = degree[i] + dk - nvi
            d = min(d, n - nel - nvi)
            if head[d] != -1:
                last[head[d]] = i
            nxt[i] = head[d]
            last[i] = -1
            head[d] = i
            mindeg = min(mindeg, d)
            degree[i] = d
            ci[p] = i
            p += 1
        nv[k] = nvk
        length[k] = p - pk1
        if length[k] == 0:
            cp[k] = -1
            w[k] = 0
        if elenk != 0:
            cnz = p
    # --- Postordering
    for j in range(n):
        cp[j] = _flip(cp[j])
    for j in range(n + 1):
        head[j] = -1
    for j in range(n, -1, -1):
        if nv[j] > 0:
            continue
        parent = cp[j]
        nxt[j] = head[parent]
        head[parent] = j
    for e in range(n, -1, -1):
        if nv[e] <= 0:
            continue
        if cp[e] != -1:
            parent = cp[e]
            nxt[e] = head[parent]
            head[parent] = e
    k = 0
    for i in range(n + 1):
        if cp[i] == -1:
            k = _tdfs(i, k, head, nxt, pv, w)
    return pv


def _etree_ata(a: _Cs) -> list:
    """``cs_etree (A, 1)``: the elimination tree of ``A'A``."""
    m, n = a.m, a.n
    parent = [0] * n
    ancestor = [0] * n
    prev = [-1] * m
    for k in range(n):
        parent[k] = -1
        ancestor[k] = -1
        for p in range(a.p[k], a.p[k + 1]):
            i = prev[a.i[p]]
            while i != -1 and i < k:
                inext = ancestor[i]
                ancestor[i] = k
                if inext == -1:
                    parent[i] = k
                i = inext
            prev[a.i[p]] = k
    return parent


def _vcount(a: _Cs, parent: list) -> tuple[list, list, int]:
    """``cs_vcount``: ``pinv``, ``leftmost`` and ``m2`` from ``C = A(:,q)``
    and its tree."""
    m, n = a.m, a.n
    pinv = [0] * (m + n)
    leftmost = [-1] * m
    nxt = [0] * m
    head = [-1] * n
    tail = [-1] * n
    nque = [0] * n
    for k in range(n - 1, -1, -1):
        for p in range(a.p[k], a.p[k + 1]):
            leftmost[a.i[p]] = k
    for i in range(m - 1, -1, -1):
        pinv[i] = -1
        k = leftmost[i]
        if k == -1:
            continue
        if nque[k] == 0:
            tail[k] = i
        nque[k] += 1
        nxt[i] = head[k]
        head[k] = i
    m2 = m
    for k in range(n):
        i = head[k]
        if i < 0:
            i = m2
            m2 += 1
        pinv[i] = k
        nque[k] -= 1
        if nque[k] <= 0:
            continue
        pa = parent[k]
        if pa != -1:
            if nque[pa] == 0:
                tail[pa] = tail[k]
            nxt[tail[k]] = head[pa]
            head[pa] = nxt[i]
            nque[pa] += nque[k]
    k = n
    for i in range(m):
        if pinv[i] < 0:
            pinv[i] = k
            k += 1
    return pinv, leftmost, m2


def _sqr(order: int, a: _Cs):
    """``cs_sqr (order, A, 1)`` for ``order`` 0 (natural) or 3 (``A'A``):
    ``(q, parent, pinv, leftmost, m2)``, ``q`` ``None`` at ``order = 0``."""
    n = a.n
    q = _amd_ata(a)[:n] if order == 3 else None
    c = _permute_cols(a, q) if q is not None else a
    parent = _etree_ata(c)
    pinv, leftmost, m2 = _vcount(c, parent)
    return q, parent, pinv, leftmost, m2


def _strict4(a: list, b: list) -> float:
    """``s = 0; for (k < len) s += a(k)*b(k)`` as clang interleaves it by
    four: with four or more terms the first ``4 floor(len/4)`` products are
    rounded and added in order, unfused; the rest are fused."""
    n = len(a)
    nv = n - n % 4 if n >= 4 else 0
    s = 0.0
    for k in range(nv):
        s += a[k] * b[k]
    for k in range(nv, n):
        s = _rfma(a[k], b[k], s)
    return s


def _happly(vi: list, vx: list, beta: float, x: list) -> None:
    """``cs_happly (V, i, beta, x)``: ``x -= v (beta (v'x))``, the dot
    product ordered as :func:`_strict4` and each update one fused
    multiply-subtract."""
    tau = _strict4(vx, [x[r] for r in vi])
    tau *= beta
    for q, r in enumerate(vi):
        x[r] = _rfma(-vx[q], tau, x[r])


def _house(x: list) -> tuple[float, float]:
    """``cs_house``: overwrite ``x`` with the Householder vector; returns
    ``(-s, beta)``."""
    s = c_sqrt(_strict4(x, x))
    if s == 0.0:
        beta = 0.0
        x[0] = 1.0
    else:
        if x[0] != 0.0:
            s *= c_div(x[0], abs(x[0]))
        x[0] += s
        beta = c_div(1.0, s * x[0])
    return -s, beta


def _pattern(a: _Cs, q, parent: list, pinv: list, leftmost: list, m2: int):
    """``cs_qr``'s column loop without its arithmetic: the pattern of each
    column of ``V`` (``vp``, ``vi``) in the order ``cs_qr`` inserts it, and
    the reflections applied to each column (``rp``, ``rs``) in the order it
    applies them."""
    n = a.n
    w = [-1] * m2
    stack = [0] * n
    vp = [0] * (n + 1)
    vi: list = []
    rp = [0] * (n + 1)
    rs: list = []
    for k in range(n):
        vp[k] = len(vi)
        rp[k] = len(rs)
        w[k] = k
        vi.append(k)
        top = n
        col = k if q is None else q[k]
        for p in range(a.p[col], a.p[col + 1]):
            i = leftmost[a.i[p]]
            ln = 0
            while w[i] != k:
                stack[ln] = i
                ln += 1
                w[i] = k
                i = parent[i]
            while ln > 0:
                top -= 1
                ln -= 1
                stack[top] = stack[ln]
            i = pinv[a.i[p]]
            if i > k and w[i] < k:
                vi.append(i)
                w[i] = k
        for i in stack[top:n]:
            rs.append(i)
            if parent[i] == k:
                for r in vi[vp[i] : vp[i + 1]]:
                    if w[r] < k:
                        w[r] = k
                        vi.append(r)
        vp[k + 1] = len(vi)
    rp[n] = len(rs)
    return vp, vi, rp, rs


def _qr(m: int, n: int, ap, ai, ax, order: int):
    """``dgCMatrix_orf``'s ``cs_sqr (order, A, 1)`` and ``cs_qr (A, S)``:
    ``(q, p, m2, rdiag, beta)``."""
    if m < n:
        raise ValueError(
            "cs_qr: QR factorization of m-by-n matrix requires m >= n "
            f"(m = {m}, n = {n})"
        )
    ap = [int(v) for v in ap]
    if len(ap) != n + 1 or ap[0] != 0 or any(b < a for a, b in itertools.pairwise(ap)):
        raise ValueError("cs_qr: invalid column pointers")
    nnz = ap[n]
    ai = [int(v) for v in ai[:nnz]]
    ax = [float(v) for v in ax[:nnz]]
    if len(ai) < nnz or len(ax) < nnz or any(i < 0 or i >= m for i in ai):
        raise ValueError("cs_qr: invalid row indices or values")
    for j in range(n):
        col = ai[ap[j] : ap[j + 1]]
        if any(b <= a for a, b in itertools.pairwise(col)):
            raise ValueError("cs_qr: row indices not increasing within a column")
    a = _Cs(m, n, nnz, True)
    a.p, a.i, a.x = ap, ai, ax
    q, parent, pinv, leftmost, m2 = _sqr(order, a)
    if any(r < 0 or r >= m2 for r in pinv[:m]):
        raise ValueError("cs_qr: row permutation out of range")
    vp, vi, rp, rs = _pattern(a, q, parent, pinv, leftmost, m2)
    vx = [0.0] * len(vi)
    beta = [0.0] * n
    rdiag = [0.0] * n
    x = [0.0] * m2
    for k in range(n):
        col = k if q is None else q[k]
        for p in range(a.p[col], a.p[col + 1]):
            x[pinv[a.i[p]]] = a.x[p]
        for i in rs[rp[k] : rp[k + 1]]:
            _happly(vi[vp[i] : vp[i + 1]], vx[vp[i] : vp[i + 1]], beta[i], x)
            x[i] = 0.0
        vk = []
        for r in vi[vp[k] : vp[k + 1]]:
            vk.append(x[r])
            x[r] = 0.0
        rdiag[k], beta[k] = _house(vk)
        vx[vp[k] : vp[k + 1]] = vk
    p = [0] * m2
    for k, pk in enumerate(pinv[:m2]):
        p[pk] = k
    return q or [], p, m2, rdiag, beta


def cs_qr(m: int, n: int, ap, ai, ax, order: int = 3):
    """The extension's ``cs_qr``: ``(q, p, m2, rdiag, beta)`` for the
    ``m``-by-``n`` compressed-column ``(ap, ai, ax)``, ``m >= n``, its row
    indices increasing within each column — the column ordering (empty at
    ``order = 0``), ``cs_pinv (S->pinv, S->m2)`` (Matrix's ``p`` slot), the
    rows of ``V`` and ``R``, ``R(k,k)`` and ``N->B``."""
    if order not in (0, 3):
        raise ValueError("cs_qr: order must be 0 or 3")
    q, p, m2, rdiag, beta = _qr(int(m), int(n), ap, ai, ax, int(order))
    return (
        np.asarray(q, dtype=np.int64),
        np.asarray(p, dtype=np.int64),
        m2,
        np.asarray(rdiag, dtype=np.float64),
        np.asarray(beta, dtype=np.float64),
    )

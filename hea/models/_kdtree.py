"""mgcv's kd tree and k nearest neighbours (sparse-smooth.c): ``k_order``,
``kd_tree``, ``which_box``, ``update_heap``, ``box_dist``, ``ijdist`` and
``k_nn_work``, which ``nearest()`` (sparse.r:129) reaches through ``k_nn``.

Each point's neighbours come back in the order of the distance heap
``k_nn_work`` leaves them in (the farthest of the ``k`` first), not sorted.
Distances accumulate one fused multiply-add per coordinate, as clang
compiles ``dist += x*x`` in ``ijdist`` and ``box_dist``.
"""

from __future__ import annotations

import math

import numpy as np

from .._dispatch import rs_fn
from .._rfma import _rfma

_HUGE = 1e100

_k_nn_rs = rs_fn("k_nn")


def _k_order(k: int, ind: np.ndarray, x: np.ndarray, n: int) -> None:
    """``k_order``: permute ``ind[0:n]`` so ``x[ind[k]]`` is the ``k``th
    smallest, those before it no larger and those after no smaller."""
    l, r = 0, n - 1
    while True:
        if r > l + 1:
            m = (l + r) // 2
            ind[l + 1], ind[m] = ind[m], ind[l + 1]
            if x[ind[l]] > x[ind[r]]:
                ind[r], ind[l] = ind[l], ind[r]
            if x[ind[l]] > x[ind[l + 1]]:
                ind[l], ind[l + 1] = ind[l + 1], ind[l]
            elif x[ind[l + 1]] > x[ind[r]]:
                ind[l + 1], ind[r] = ind[r], ind[l + 1]
            ip = ind[l + 1]
            xp = x[ip]
            ri = r
            li = l + 1
            while True:
                li += 1
                ri -= 1
                while x[ind[li]] < xp:
                    li += 1
                while x[ind[ri]] > xp:
                    ri -= 1
                if ri < li:
                    break
                ind[ri], ind[li] = ind[li], ind[ri]
            ind[l + 1] = ind[ri]
            ind[ri] = ip
            if ri >= k:
                r = ri - 1
            if ri <= k:
                l = li
        else:
            if r == l + 1 and x[ind[r]] < x[ind[l]]:
                ind[r], ind[l] = ind[l], ind[r]
            return


class _KdTree:
    """``kd_tree``'s boxes: bounds ``lo``/``hi``, ``parent``, ``child1``,
    ``child2``, and the range ``ind[p0..p1]`` of the points each holds."""

    def __init__(self, X: np.ndarray) -> None:
        n, d = X.shape
        ind = np.arange(n)
        m = 2
        while m < n:
            m *= 2
        nb = n * 2 - m // 2 - 1
        nb = min(nb, m - 1)
        lo = np.zeros((nb, d))
        hi = np.zeros((nb, d))
        parent = np.zeros(nb, dtype=np.int64)
        child1 = np.zeros(nb, dtype=np.int64)
        child2 = np.zeros(nb, dtype=np.int64)
        p0 = np.zeros(nb, dtype=np.int64)
        p1 = np.zeros(nb, dtype=np.int64)
        lo[0, :] = -_HUGE
        hi[0, :] = _HUGE
        p1[0] = n - 1
        todo = [0] * 50
        todo_d = [0] * 50
        item = 0
        bi = 0
        while item >= 0:
            b = todo[item]
            dim = todo_d[item]
            b0, b1 = int(p0[b]), int(p1[b])
            npt = b1 - b0 + 1
            x = X[:, dim]
            k = (npt - 1) // 2
            _k_order(k, ind[b0 : b0 + npt], x, npt)
            item -= 1
            split = x[ind[b0 + k]]
            bi += 1
            child1[b] = bi
            lo[bi] = lo[b]
            hi[bi] = hi[b]
            hi[bi, dim] = split
            parent[bi] = b
            p0[bi] = b0
            p1[bi] = b0 + k
            if k > 1:
                item += 1
                todo[item] = bi
                todo_d[item] = dim + 1 if dim + 1 < d else 0
            bi += 1
            child2[b] = bi
            lo[bi] = lo[b]
            hi[bi] = hi[b]
            lo[bi, dim] = split
            parent[bi] = b
            p1[bi] = b1
            p0[bi] = b0 + k + 1
            if npt - k > 3:
                item += 1
                todo[item] = bi
                todo_d[item] = dim + 1 if dim + 1 < d else 0
        rind = np.empty(n, dtype=np.int64)
        rind[ind] = np.arange(n)
        self.ind, self.rind = ind, rind
        self.lo, self.hi = lo, hi
        self.parent, self.child1, self.child2 = parent, child1, child2
        self.p0, self.p1 = p0, p1

    def which_box(self, j: int) -> int:
        """The smallest box holding point ``j``."""
        i = self.rind[j]
        bi = 0
        while self.child1[bi]:
            b1 = self.child1[bi]
            bi = b1 if self.p1[b1] >= i else self.child2[bi]
        return int(bi)

    def box_dist(self, b: int, x: list[float]) -> float:
        """Distance from point ``x`` to box ``b``."""
        d2 = 0.0
        lo, hi = self.lo[b], self.hi[b]
        for j, xj in enumerate(x):
            if xj < lo[j]:
                z = xj - lo[j]
                d2 = _rfma(z, z, d2)
            if xj > hi[j]:
                z = xj - hi[j]
                d2 = _rfma(z, z, d2)
        return math.sqrt(d2)


def _update_heap(h: list[float], ind: list[int], n: int) -> None:
    """``update_heap``: sift ``h[0]`` down the max-heap ``h``, moving
    ``ind`` with it."""
    h0 = h[0]
    ind0 = ind[0]
    i0 = 0
    i = 1
    while i < n:
        if i < n - 1 and h[i] < h[i + 1]:
            i += 1
        if h0 > h[i]:
            break
        h[i0] = h[i]
        ind[i0] = ind[i]
        i0 = i
        i = 2 * i + 1
    h[i0] = h0
    ind[i0] = ind0


def _ijdist(Xr: list[list[float]], i: int, j: int) -> float:
    """Euclidean distance between rows ``i`` and ``j``."""
    dist = 0.0
    for a, b in zip(Xr[i], Xr[j]):
        x = a - b
        dist = _rfma(x, x, dist)
    return math.sqrt(dist)


def _k_nn_py(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``k_nn`` without areas: for each row of ``X`` the 0-based rows of its
    ``k`` nearest other rows and their distances, in heap order."""
    X = np.ascontiguousarray(X, dtype=float)
    n = X.shape[0]
    kd = _KdTree(X)
    Xr = X.tolist()
    ind = kd.ind.tolist()
    p0, p1 = kd.p0.tolist(), kd.p1.tolist()
    parent, child1, child2 = kd.parent.tolist(), kd.child1.tolist(), kd.child2.tolist()
    dist = np.empty((n, k))
    ni = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        x = Xr[i]
        dk = [_HUGE] * k
        ik = [0] * k
        bi = kd.which_box(i)
        while p1[bi] - p0[bi] < k:
            bi = parent[bi]
        for j in range(p0[bi], p1[bi] + 1):
            if ind[j] != i:
                dij = _ijdist(Xr, i, ind[j])
                if dij < dk[0]:
                    dk[0] = dij
                    ik[0] = ind[j]
                    if k > 1:
                        _update_heap(dk, ik, k)
        todo = [0] * 100
        item = 0
        bii = bi
        while item >= 0:
            if todo[item] == bii:
                item -= 1
                continue
            bi = todo[item]
            item -= 1
            if kd.box_dist(bi, x) < dk[0]:
                if child1[bi]:
                    item += 1
                    todo[item] = child1[bi]
                    item += 1
                    todo[item] = child2[bi]
                else:
                    for j in range(p0[bi], p1[bi] + 1):
                        dij = _ijdist(Xr, i, ind[j])
                        if dij < dk[0]:
                            dk[0] = dij
                            ik[0] = ind[j]
                            if k > 1:
                                _update_heap(dk, ik, k)
        dist[i] = dk
        ni[i] = ik
    return ni, dist


def nearest(k: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mgcv's ``nearest(k, X)`` (sparse.r:129) with ``gt.zero = FALSE``:
    ``(ni, dist)``, each ``n`` by ``k``, ``ni`` 0-based."""
    X = np.asarray(X, dtype=float)
    if k > X.shape[0]:
        raise ValueError("not enough unique values to find k nearest")
    if _k_nn_rs is not None:
        ni, dist = _k_nn_rs(np.ascontiguousarray(X), int(k))
        return np.asarray(ni, dtype=np.int64), np.asarray(dist)
    return _k_nn_py(X, k)

"""isoband's marching squares (isoband.cpp, isoband 0.3.0, MIT): the
``isoliner`` that ``isoband::isolines`` runs and the ``isobander`` of
``isoband::isobands``.

Each cell crossing a level contributes a segment between two edge
intersections (a band, the polygons between its two levels), merged into
lines (polygons) in a map from grid point to its neighbours. ``collect``
walks that map in its iteration order, so the order and the starting
points of the lines and rings are those of the ``std::unordered_map`` R's
binary was built with: libc++'s, whose node list, bucket growth and removal
:class:`_LibcxxMap` reproduces.
"""

from __future__ import annotations

import math

import numpy as np

from .._dispatch import rs_fn
from .._rfma import _rfma

_isolines_rs = rs_fn("isolines_impl")
_isobands_rs = rs_fn("isobands_impl")

# point_type
_GRID, _HLO, _HHI, _VLO, _VHI = 0, 1, 2, 3, 4
# point_connect's fields, a list in the map
_PREV, _NEXT, _PREV2, _NEXT2, _ALT, _COLLECTED, _COLLECTED2 = range(7)
# grid_point(): the "no point" marker
_NONE = (-1, -1, _GRID)
# the hash table's before-begin node
_BB = ("before-begin",)


def _next_prime(n: int) -> int:
    """libc++'s ``__next_prime``: the smallest prime at least ``n``."""
    if n <= 2:
        return 2
    if n % 2 == 0:
        n += 1
    while True:
        r = math.isqrt(n)
        if all(n % d for d in range(3, r + 1, 2)):
            return n
        n += 2


def _constrain(h: int, bc: int) -> int:
    """libc++'s ``__constrain_hash``: a mask for a power-of-two bucket
    count, else the remainder."""
    if not bc & (bc - 1):
        return h & (bc - 1)
    return h if h < bc else h % bc


def _is_hash_power2(bc: int) -> bool:
    return bc > 2 and not bc & (bc - 1)


def _new_connect() -> list:
    """``point_connect()``: no neighbours, nothing collected."""
    return [_NONE, _NONE, _NONE, _NONE, False, False, False]


def _f32(n: int) -> float:
    """``float(n)``: an unsigned count as the ``float`` libc++ compares it
    in, exact below 2**24."""
    return n if n < 16777216 else float(np.float32(n))


class _LibcxxMap:
    """libc++'s ``unordered_map<grid_point, point_connect,
    grid_point_hasher>``: values by key, and the singly linked node list
    whose order iteration follows. A new key goes first in its bucket, or
    first in the list when its bucket is empty; past a load factor of 1
    the buckets grow to the next prime above twice their number and the
    list is regrouped bucket by bucket (``__do_rehash``); the load is
    compared in ``float``, as libc++ does. ``clear`` keeps the bucket
    count."""

    __slots__ = ("bc", "buckets", "hashes", "nxt", "size", "values")

    def __init__(self) -> None:
        self.values: dict = {}
        self.hashes: dict = {}
        self.nxt: dict = {_BB: None}
        self.buckets: list = []
        self.bc = 0
        self.size = 0

    @staticmethod
    def _hash(key) -> int:
        """grid_point_hasher: ``hash<long long>`` (the identity) of
        ``(r << 30) ^ (c << 3) ^ type``."""
        r, c, t = key
        return ((r << 30) ^ (c << 3) ^ t) & 0xFFFFFFFFFFFFFFFF

    def clear(self) -> None:
        if self.size:
            self.values.clear()
            self.hashes.clear()
            self.nxt = {_BB: None}
            self.buckets = [None] * self.bc
            self.size = 0

    def _rehash(self, n: int) -> None:
        if n == 1:
            n = 2
        elif n & (n - 1):
            n = _next_prime(n)
        if n > self.bc:
            self._do_rehash(n)

    def _do_rehash(self, nbc: int) -> None:
        nxt, hashes = self.nxt, self.hashes
        buckets = [None] * nbc
        self.buckets = buckets
        self.bc = nbc
        pp = _BB
        cp = nxt[pp]
        if cp is None:
            return
        chash = _constrain(hashes[cp], nbc)
        buckets[chash] = pp
        phash = chash
        pp = cp
        cp = nxt[cp]
        while cp is not None:
            chash = _constrain(hashes[cp], nbc)
            if chash == phash:
                pp = cp
            elif buckets[chash] is None:
                buckets[chash] = pp
                pp = cp
                phash = chash
            else:
                nxt[pp] = nxt[cp]
                head = buckets[chash]
                nxt[cp] = nxt[head]
                nxt[head] = cp
            cp = nxt[pp]

    def get(self, key) -> list:
        """``operator[]``: the value of ``key``, inserted as a new
        ``point_connect`` (``[prev, next, collected]``) when absent."""
        v = self.values.get(key)
        if v is not None:
            return v
        h = self._hash(key)
        # size() + 1 > bc * max_load_factor(), a float comparison
        n = _f32(self.size + 1)
        if n > _f32(self.bc):
            bc = self.bc
            grow = 2 * bc + (not _is_hash_power2(bc))
            self._rehash(max(grow, math.ceil(n)))
        bc, nxt = self.bc, self.nxt
        chash = _constrain(h, bc)
        pn = self.buckets[chash]
        if pn is None:
            nxt[key] = nxt[_BB]
            nxt[_BB] = key
            self.buckets[chash] = _BB
            following = nxt[key]
            if following is not None:
                self.buckets[_constrain(self.hashes[following], bc)] = key
        else:
            nxt[key] = nxt[pn]
            nxt[pn] = key
        self.hashes[key] = h
        v = _new_connect()
        self.values[key] = v
        self.size += 1
        return v

    def erase(self, key) -> None:
        """``erase(key)`` (``__erase_unique``, ``remove``): the node of
        ``key`` unlinked, the buckets of it and of the node after it fixed
        up."""
        if key not in self.values:
            return
        nxt, hashes, buckets, bc = self.nxt, self.hashes, self.buckets, self.bc
        chash = _constrain(hashes[key], bc)
        pn = buckets[chash]
        while nxt[pn] != key:
            pn = nxt[pn]
        cn_next = nxt[key]
        if (pn == _BB or _constrain(hashes[pn], bc) != chash) and (
            cn_next is None or _constrain(hashes[cn_next], bc) != chash
        ):
            buckets[chash] = None
        if cn_next is not None:
            nhash = _constrain(hashes[cn_next], bc)
            if nhash != chash:
                buckets[nhash] = pn
        nxt[pn] = cn_next
        del nxt[key], hashes[key], self.values[key]
        self.size -= 1

    def __contains__(self, key) -> bool:
        return key in self.values

    def __iter__(self):
        """The keys in iteration order."""
        key = self.nxt[_BB]
        while key is not None:
            yield key
            key = self.nxt[key]


class Isoliner:
    """isoband's ``isoliner`` over the grid ``x`` (columns), ``y`` (rows)
    and the ``len(y)`` by ``len(x)`` matrix ``z``; one map reused across
    levels, as ``isolines_impl`` does."""

    def __init__(self, x, y, z) -> None:
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.z = np.asarray(z, dtype=float)
        nrow, ncol = self.z.shape
        if self.x.size != ncol:
            raise ValueError(
                "Number of x coordinates must match number of columns in density matrix."
            )
        if self.y.size != nrow:
            raise ValueError(
                "Number of y coordinates must match number of rows in density matrix."
            )
        self.grid = _LibcxxMap()
        self.vlo = 0.0

    def _merge(self, p0, p1) -> None:
        """``isoliner::line_merge``: the segment ``p0``–``p1`` joined to the
        lines either end already belongs to, reversing a line where both
        ends meet head to head or tail to tail."""
        grid = self.grid
        score = 2 * (p1 in grid) + (p0 in grid)
        if score == 0:
            grid.get(p0)[1] = p1
            grid.get(p1)[0] = p0
        elif score == 1:
            if grid.get(p0)[1] == _NONE:
                grid.get(p0)[1] = p1
                grid.get(p1)[0] = p0
            elif grid.get(p0)[0] == _NONE:
                grid.get(p0)[0] = p1
                grid.get(p1)[1] = p0
            else:
                raise ValueError(
                    "cannot merge line segment at interior of existing line segment"
                )
        elif score == 2:
            if grid.get(p1)[1] == _NONE:
                grid.get(p1)[1] = p0
                grid.get(p0)[0] = p1
            elif grid.get(p1)[0] == _NONE:
                grid.get(p1)[0] = p0
                grid.get(p0)[1] = p1
            else:
                raise ValueError(
                    "cannot merge line segment at interior of existing line segment"
                )
        else:
            v0, v1 = grid.get(p0), grid.get(p1)
            score2 = (
                8 * (v0[1] == _NONE)
                + 4 * (v0[0] == _NONE)
                + 2 * (v1[1] == _NONE)
                + (v1[0] == _NONE)
            )
            if score2 == 9:
                v0[1] = p1
                v1[0] = p0
            elif score2 == 6:
                v0[0] = p1
                v1[1] = p0
            elif score2 == 10:
                v0[1] = p1
                v1[1] = p0
                cur = p1
                while True:
                    v = grid.get(cur)
                    tmp = v[0]
                    v[0] = v[1]
                    v[1] = tmp
                    cur = tmp
                    if cur == _NONE:
                        break
            elif score2 == 5:
                v0[0] = p1
                v1[0] = p0
                cur = p0
                while True:
                    v = grid.get(cur)
                    tmp = v[1]
                    v[1] = v[0]
                    v[0] = tmp
                    cur = tmp
                    if cur == _NONE:
                        break
            else:
                raise ValueError(
                    "cannot merge line segment at interior of existing line segment"
                )

    def calculate_contour(self, value: float) -> None:
        """``isoliner::calculate_contour`` at ``value``: each cell's corners
        binarized (``z >= value``) into a marching-squares index (0 where a
        corner is not finite), a saddle resolved by the mean of its corners,
        and the cells' segments merged in row-major order."""
        self.vlo = value
        self.grid.clear()
        z = self.z
        nrow, ncol = z.shape
        if nrow < 2 or ncol < 2:
            return
        b = (z >= value).astype(np.int64)
        tl, tr = b[:-1, :-1], b[:-1, 1:]
        bl, br = b[1:, :-1], b[1:, 1:]
        index = 8 * tl + 4 * tr + 2 * br + bl
        finite = np.isfinite(z)
        ok = finite[:-1, :-1] & finite[:-1, 1:] & finite[1:, :-1] & finite[1:, 1:]
        index[~ok] = 0
        with np.errstate(invalid="ignore"):
            central = (((z[:-1, :-1] + z[:-1, 1:]) + z[1:, :-1]) + z[1:, 1:]) / 4
        low = central < value
        saddle5 = (index == 5) & low
        saddle10 = (index == 10) & low
        index[saddle5] = 10
        index[saddle10] = 5
        merge = self._merge
        rows, cols = np.nonzero((index != 0) & (index != 15))
        for r, c, k in zip(rows.tolist(), cols.tolist(), index[rows, cols].tolist()):
            if k in (1, 14):
                merge((r, c, _VLO), (r + 1, c, _HLO))
            elif k in (2, 13):
                merge((r, c + 1, _VLO), (r + 1, c, _HLO))
            elif k in (3, 12):
                merge((r, c, _VLO), (r, c + 1, _VLO))
            elif k in (4, 11):
                merge((r, c, _HLO), (r, c + 1, _VLO))
            elif k == 5:
                merge((r, c + 1, _VLO), (r + 1, c, _HLO))
                merge((r, c, _HLO), (r, c, _VLO))
            elif k in (6, 9):
                merge((r, c, _HLO), (r + 1, c, _HLO))
            elif k in (7, 8):
                merge((r, c, _HLO), (r, c, _VLO))
            elif k == 10:
                merge((r, c, _VLO), (r + 1, c, _HLO))
                merge((r, c, _HLO), (r, c + 1, _VLO))

    def _coords(self, p) -> tuple[float, float]:
        """``calc_point_coords``: a grid point, or the linear interpolation
        to the level along a horizontal or vertical edge (``x0 + d * (x1 -
        x0)``, fused on arm64)."""
        r, c, t = p
        x, y, z, v = self.x, self.y, self.z, self.vlo
        if t == _HLO:
            z0, z1 = z[r, c], z[r, c + 1]
            d = (v - z0) / (z1 - z0)
            return _rfma(d, x[c + 1] - x[c], x[c]), y[r]
        if t == _VLO:
            z0, z1 = z[r, c], z[r + 1, c]
            d = (v - z0) / (z1 - z0)
            return x[c], _rfma(d, y[r + 1] - y[r], y[r])
        return x[c], y[r]

    def collect(self) -> dict[str, np.ndarray]:
        """``isoliner::collect``: in the map's iteration order, each point
        not yet collected starts a new line: back along ``prev`` to its
        start (or once round a loop), then forward along ``next``, a closed
        line ending on its first point again."""
        grid = self.grid
        values = grid.values
        xs: list[float] = []
        ys: list[float] = []
        ids: list[int] = []
        cur_id = 0
        coords = self._coords
        for key in grid:
            if values[key][_COLLECTED]:
                continue
            cur_id += 1
            start = key
            cur = start
            if values[cur][0] != _NONE:
                while True:
                    cur = values[cur][0]
                    if cur == start or values[cur][0] == _NONE:
                        break
            start = cur
            while True:
                px, py = coords(cur)
                xs.append(px)
                ys.append(py)
                ids.append(cur_id)
                v = values[cur]
                v[_COLLECTED] = True
                cur = v[1]
                if cur == start or cur == _NONE:
                    break
            if cur == start:
                px, py = coords(cur)
                xs.append(px)
                ys.append(py)
                ids.append(cur_id)
        return {
            "x": np.asarray(xs, dtype=float),
            "y": np.asarray(ys, dtype=float),
            "id": np.asarray(ids, dtype=np.int32),
        }


# ``calculate_contour``'s cases, by the ternary index of a cell's corners,
# ``27*tl + 9*tr + 3*br + bl``, each 0 under the low level, 1 in the band
# and 2 at or over the high level: the cell's elementary polygons, all
# drawn clockwise, as vertices (row offset, column offset, point type);
# for a saddle, by the cell's central value: under the low level
# ("lt_lo"), at or over the high level ("ge_hi"), or otherwise ("else").
# fmt: off
_BANDS = {
    0: (("all", ()), ),
    1: (("all", (((0, 0, 3), (1, 0, 1), (1, 0, 0), ), )), ),
    2: (("all", (((0, 0, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), )), ),
    3: (("all", (((0, 1, 3), (1, 1, 0), (1, 0, 1), ), )), ),
    4: (("all", (((0, 0, 3), (0, 1, 3), (1, 1, 0), (1, 0, 0), ), )), ),
    5: (("all", (((0, 0, 3), (0, 1, 3), (1, 1, 0), (1, 0, 2), (0, 0, 4), ), )), ),
    6: (("all", (((1, 0, 1), (0, 1, 3), (0, 1, 4), (1, 0, 2), ), )), ),
    7: (("all", (((1, 0, 0), (0, 0, 3), (0, 1, 3), (0, 1, 4), (1, 0, 2), ), )), ),
    8: (("all", (((0, 0, 3), (0, 1, 3), (0, 1, 4), (0, 0, 4), ), )), ),
    9: (("all", (((0, 0, 1), (0, 1, 0), (0, 1, 3), ), )), ),
    10: (("lt_lo", (((1, 0, 0), (0, 0, 3), (1, 0, 1), ), ((0, 1, 0), (0, 1, 3), (0, 0, 1), ), )), ("else", (((1, 0, 0), (0, 0, 3), (0, 0, 1), (0, 1, 0), (0, 1, 3), (1, 0, 1), ), )), ),
    11: (("lt_lo", (((0, 1, 0), (0, 1, 3), (0, 0, 1), ), ((0, 0, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), )), ("else", (((0, 1, 0), (0, 1, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), (0, 0, 3), (0, 0, 1), ), )), ),
    12: (("all", (((0, 0, 1), (0, 1, 0), (1, 1, 0), (1, 0, 1), ), )), ),
    13: (("all", (((1, 0, 0), (0, 0, 3), (0, 0, 1), (0, 1, 0), (1, 1, 0), ), )), ),
    14: (("all", (((0, 1, 0), (1, 1, 0), (1, 0, 2), (0, 0, 4), (0, 0, 3), (0, 0, 1), ), )), ),
    15: (("all", (((0, 1, 0), (0, 1, 4), (1, 0, 2), (1, 0, 1), (0, 0, 1), ), )), ),
    16: (("all", (((0, 1, 0), (0, 1, 4), (1, 0, 2), (1, 0, 0), (0, 0, 3), (0, 0, 1), ), )), ),
    17: (("all", (((0, 1, 0), (0, 1, 4), (0, 0, 4), (0, 0, 3), (0, 0, 1), ), )), ),
    18: (("all", (((0, 1, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), ), )), ),
    19: (("lt_lo", (((1, 0, 0), (0, 0, 3), (1, 0, 1), ), ((0, 1, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), ), )), ("else", (((1, 0, 0), (0, 0, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), (0, 1, 3), (1, 0, 1), ), )), ),
    20: (("lt_lo", (((0, 0, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), ((0, 1, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), ), )), ("ge_hi", (((0, 0, 3), (0, 0, 1), (0, 0, 2), (0, 0, 4), ), ((0, 1, 3), (1, 0, 1), (1, 0, 2), (0, 1, 4), ), )), ("else", (((0, 0, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), (0, 1, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), )), ),
    21: (("all", (((1, 1, 0), (1, 0, 1), (0, 0, 1), (0, 0, 2), (0, 1, 4), ), )), ),
    22: (("all", (((1, 0, 0), (0, 0, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), (1, 1, 0), ), )), ),
    23: (("ge_hi", (((1, 1, 0), (1, 0, 2), (0, 1, 4), ), ((0, 0, 2), (0, 0, 4), (0, 0, 3), (0, 0, 1), ), )), ("else", (((1, 1, 0), (1, 0, 2), (0, 0, 4), (0, 0, 3), (0, 0, 1), (0, 0, 2), (0, 1, 4), ), )), ),
    24: (("all", (((0, 0, 1), (0, 0, 2), (1, 0, 2), (1, 0, 1), ), )), ),
    25: (("all", (((1, 0, 0), (0, 0, 3), (0, 0, 1), (0, 0, 2), (1, 0, 2), ), )), ),
    26: (("all", (((0, 0, 2), (0, 0, 4), (0, 0, 3), (0, 0, 1), ), )), ),
    27: (("all", (((0, 0, 3), (0, 0, 0), (0, 0, 1), ), )), ),
    28: (("all", (((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0), ), )), ),
    29: (("all", (((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), )), ),
    30: (("lt_lo", (((0, 0, 0), (0, 0, 1), (0, 0, 3), ), ((1, 1, 0), (1, 0, 1), (0, 1, 3), ), )), ("else", (((0, 0, 0), (0, 0, 1), (0, 1, 3), (1, 1, 0), (1, 0, 1), (0, 0, 3), ), )), ),
    31: (("all", (((0, 0, 0), (0, 0, 1), (0, 1, 3), (1, 1, 0), (1, 0, 0), ), )), ),
    32: (("all", (((0, 0, 0), (0, 0, 1), (0, 1, 3), (1, 1, 0), (1, 0, 2), (0, 0, 4), ), )), ),
    33: (("lt_lo", (((0, 0, 0), (0, 0, 1), (0, 0, 3), ), ((1, 0, 1), (0, 1, 3), (0, 1, 4), (1, 0, 2), ), )), ("else", (((0, 0, 0), (0, 0, 1), (0, 1, 3), (0, 1, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), )), ),
    34: (("all", (((0, 0, 0), (0, 0, 1), (0, 1, 3), (0, 1, 4), (1, 0, 2), (1, 0, 0), ), )), ),
    35: (("all", (((0, 0, 0), (0, 0, 1), (0, 1, 3), (0, 1, 4), (0, 0, 4), ), )), ),
    36: (("all", (((0, 0, 0), (0, 1, 0), (0, 1, 3), (0, 0, 3), ), )), ),
    37: (("all", (((0, 0, 0), (0, 1, 0), (0, 1, 3), (1, 0, 1), (1, 0, 0), ), )), ),
    38: (("all", (((0, 0, 0), (0, 1, 0), (0, 1, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), )), ),
    39: (("all", (((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 0, 3), ), )), ),
    40: (("all", (((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0), ), )), ),
    41: (("all", (((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 2), (0, 0, 4), ), )), ),
    42: (("all", (((0, 0, 0), (0, 1, 0), (0, 1, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), )), ),
    43: (("all", (((0, 0, 0), (0, 1, 0), (0, 1, 4), (1, 0, 2), (1, 0, 0), ), )), ),
    44: (("all", (((0, 0, 0), (0, 1, 0), (0, 1, 4), (0, 0, 4), ), )), ),
    45: (("all", (((0, 0, 0), (0, 0, 2), (0, 1, 4), (0, 1, 3), (0, 0, 3), ), )), ),
    46: (("all", (((0, 0, 0), (0, 0, 2), (0, 1, 4), (0, 1, 3), (1, 0, 1), (1, 0, 0), ), )), ),
    47: (("ge_hi", (((0, 0, 0), (0, 0, 2), (0, 0, 4), ), ((1, 0, 2), (0, 1, 4), (0, 1, 3), (1, 0, 1), ), )), ("else", (((0, 0, 0), (0, 0, 2), (0, 1, 4), (0, 1, 3), (1, 0, 1), (1, 0, 2), (0, 0, 4), ), )), ),
    48: (("all", (((0, 0, 0), (0, 0, 2), (0, 1, 4), (1, 1, 0), (1, 0, 1), (0, 0, 3), ), )), ),
    49: (("all", (((0, 0, 0), (0, 0, 2), (0, 1, 4), (1, 1, 0), (1, 0, 0), ), )), ),
    50: (("ge_hi", (((0, 0, 0), (0, 0, 2), (0, 0, 4), ), ((1, 1, 0), (1, 0, 2), (0, 1, 4), ), )), ("else", (((0, 0, 0), (0, 0, 2), (0, 1, 4), (1, 1, 0), (1, 0, 2), (0, 0, 4), ), )), ),
    51: (("all", (((0, 0, 0), (0, 0, 2), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), )), ),
    52: (("all", (((0, 0, 2), (1, 0, 2), (1, 0, 0), (0, 0, 0), ), )), ),
    53: (("all", (((0, 0, 4), (0, 0, 0), (0, 0, 2), ), )), ),
    54: (("all", (((0, 0, 1), (0, 0, 3), (0, 0, 4), (0, 0, 2), ), )), ),
    55: (("all", (((1, 0, 0), (0, 0, 4), (0, 0, 2), (0, 0, 1), (1, 0, 1), ), )), ),
    56: (("all", (((0, 0, 2), (0, 0, 1), (1, 0, 1), (1, 0, 2), ), )), ),
    57: (("lt_lo", (((1, 1, 0), (1, 0, 1), (0, 1, 3), ), ((0, 0, 1), (0, 0, 3), (0, 0, 4), (0, 0, 2), ), )), ("else", (((1, 1, 0), (1, 0, 1), (0, 0, 3), (0, 0, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), ), )), ),
    58: (("all", (((1, 0, 0), (0, 0, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), (1, 1, 0), ), )), ),
    59: (("all", (((1, 1, 0), (1, 0, 2), (0, 0, 2), (0, 0, 1), (0, 1, 3), ), )), ),
    60: (("lt_lo", (((0, 0, 4), (0, 0, 2), (0, 0, 1), (0, 0, 3), ), ((0, 1, 4), (1, 0, 2), (1, 0, 1), (0, 1, 3), ), )), ("ge_hi", (((0, 0, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), ((0, 1, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), ), )), ("else", (((0, 0, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), (0, 1, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), )), ),
    61: (("ge_hi", (((1, 0, 0), (0, 0, 4), (1, 0, 2), ), ((0, 1, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), ), )), ("else", (((1, 0, 0), (0, 0, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), (0, 1, 4), (1, 0, 2), ), )), ),
    62: (("all", (((0, 1, 4), (0, 0, 2), (0, 0, 1), (0, 1, 3), ), )), ),
    63: (("all", (((0, 1, 0), (0, 1, 3), (0, 0, 3), (0, 0, 4), (0, 0, 2), ), )), ),
    64: (("all", (((1, 0, 0), (0, 0, 4), (0, 0, 2), (0, 1, 0), (0, 1, 3), (1, 0, 1), ), )), ),
    65: (("all", (((0, 1, 0), (0, 1, 3), (1, 0, 1), (1, 0, 2), (0, 0, 2), ), )), ),
    66: (("all", (((0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 0, 3), (0, 0, 4), (0, 0, 2), ), )), ),
    67: (("all", (((1, 0, 0), (0, 0, 4), (0, 0, 2), (0, 1, 0), (1, 1, 0), ), )), ),
    68: (("all", (((0, 0, 2), (0, 1, 0), (1, 1, 0), (1, 0, 2), ), )), ),
    69: (("ge_hi", (((0, 1, 0), (0, 1, 4), (0, 0, 2), ), ((0, 0, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), )), ("else", (((0, 1, 0), (0, 1, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), (0, 0, 4), (0, 0, 2), ), )), ),
    70: (("ge_hi", (((1, 0, 0), (0, 0, 4), (1, 0, 2), ), ((0, 1, 0), (0, 1, 4), (0, 0, 2), ), )), ("else", (((1, 0, 0), (0, 0, 4), (0, 0, 2), (0, 1, 0), (0, 1, 4), (1, 0, 2), ), )), ),
    71: (("all", (((0, 0, 2), (0, 1, 0), (0, 1, 4), ), )), ),
    72: (("all", (((0, 0, 4), (0, 1, 4), (0, 1, 3), (0, 0, 3), ), )), ),
    73: (("all", (((1, 0, 0), (0, 0, 4), (0, 1, 4), (0, 1, 3), (1, 0, 1), ), )), ),
    74: (("all", (((1, 0, 2), (0, 1, 4), (0, 1, 3), (1, 0, 1), ), )), ),
    75: (("all", (((0, 0, 4), (0, 1, 4), (1, 1, 0), (1, 0, 1), (0, 0, 3), ), )), ),
    76: (("all", (((0, 0, 4), (0, 1, 4), (1, 1, 0), (1, 0, 0), ), )), ),
    77: (("all", (((0, 1, 4), (1, 1, 0), (1, 0, 2), ), )), ),
    78: (("all", (((0, 0, 4), (1, 0, 2), (1, 0, 1), (0, 0, 3), ), )), ),
    79: (("all", (((0, 0, 4), (1, 0, 2), (1, 0, 0), ), )), ),
    80: (("all", ()), ),
}
# fmt: on


class Isobander:
    """isoband's ``isobander`` over the grid ``x`` (columns), ``y`` (rows)
    and the ``len(y)`` by ``len(x)`` matrix ``z``; one map reused across
    bands, as ``isobands_impl`` does."""

    def __init__(self, x, y, z) -> None:
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.z = np.asarray(z, dtype=float)
        nrow, ncol = self.z.shape
        if self.x.size != ncol:
            raise ValueError(
                "Number of x coordinates must match number of columns in density matrix."
            )
        if self.y.size != nrow:
            raise ValueError(
                "Number of y coordinates must match number of rows in density matrix."
            )
        self.grid = _LibcxxMap()
        self.vlo = self.vhi = 0.0
        self.tmp_point_connect = [_new_connect() for _ in range(8)]

    def _poly_merge(self, poly: list) -> None:
        """``poly_merge``: the elementary polygon ``poly`` joined to the
        polygons already in the map. A point whose two neighbours both
        cancel is removed; one that continues an existing ring in one
        direction takes that ring's neighbour; and two rings meeting at one
        point without merging keep both pairs of neighbours (``altpoint``)."""
        grid = self.grid
        n = len(poly)
        to_delete = [False] * n
        for i in range(n):
            tc = self.tmp_point_connect[i]
            tc[_ALT] = False
            tc[_NEXT] = poly[i + 1 if i + 1 < n else 0]
            tc[_PREV] = poly[i - 1 if i >= 1 else n - 1]
            p = poly[i]
            if p not in grid:
                continue
            g = grid.values[p]
            if not g[_ALT]:
                score = 2 * (tc[_NEXT] == g[_PREV]) + (tc[_PREV] == g[_NEXT])
                if score == 3:
                    to_delete[i] = True
                elif score == 2:
                    tc[_NEXT] = g[_NEXT]
                elif score == 1:
                    tc[_PREV] = g[_PREV]
                else:
                    tc[_PREV2] = g[_PREV]
                    tc[_NEXT2] = g[_NEXT]
                    tc[_ALT] = True
            else:
                score = (
                    8 * (tc[_NEXT] == g[_PREV2])
                    + 4 * (tc[_PREV] == g[_NEXT2])
                    + 2 * (tc[_NEXT] == g[_PREV])
                    + (tc[_PREV] == g[_NEXT])
                )
                if score == 9:
                    tc[_NEXT] = g[_NEXT2]
                    tc[_PREV] = g[_PREV]
                elif score == 6:
                    tc[_NEXT] = g[_NEXT]
                    tc[_PREV] = g[_PREV2]
                elif score == 8:
                    tc[_NEXT2] = g[_NEXT2]
                    tc[_PREV2] = tc[_PREV]
                    tc[_PREV] = g[_PREV]
                    tc[_NEXT] = g[_NEXT]
                    tc[_ALT] = True
                elif score == 4:
                    tc[_PREV2] = g[_PREV2]
                    tc[_NEXT2] = tc[_NEXT]
                    tc[_PREV] = g[_PREV]
                    tc[_NEXT] = g[_NEXT]
                    tc[_ALT] = True
                elif score == 2:
                    tc[_NEXT] = g[_NEXT]
                    tc[_PREV2] = g[_PREV2]
                    tc[_NEXT2] = g[_NEXT2]
                    tc[_ALT] = True
                elif score == 1:
                    tc[_PREV] = g[_PREV]
                    tc[_PREV2] = g[_PREV2]
                    tc[_NEXT2] = g[_NEXT2]
                    tc[_ALT] = True
                else:
                    raise ValueError(f"undefined merging configuration: {score}\n")
        for i in range(n):
            if to_delete[i]:
                grid.erase(poly[i])
            else:
                grid.get(poly[i])[:] = self.tmp_point_connect[i]

    def calculate_contour(self, vlo: float, vhi: float) -> None:
        """``calculate_contour`` between ``vlo`` and ``vhi``: the map and
        the scratch connections reset, each cell's corners ternarized into
        its index in :data:`_BANDS` (0 where a corner is not finite), and
        the cells' elementary polygons merged row by row."""
        self.vlo, self.vhi = vlo, vhi
        self.grid.clear()
        self.tmp_point_connect = [_new_connect() for _ in range(8)]
        z = self.z
        nrow, ncol = z.shape
        if nrow < 2 or ncol < 2:
            return
        t = ((z >= vlo) & (z < vhi)).astype(np.int64) + 2 * (z >= vhi)
        index = 27 * t[:-1, :-1] + 9 * t[:-1, 1:] + 3 * t[1:, 1:] + t[1:, :-1]
        finite = np.isfinite(z)
        ok = finite[:-1, :-1] & finite[:-1, 1:] & finite[1:, :-1] & finite[1:, 1:]
        index[~ok] = 0
        with np.errstate(invalid="ignore"):
            central = (((z[:-1, :-1] + z[:-1, 1:]) + z[1:, :-1]) + z[1:, 1:]) / 4
        rows, cols = np.nonzero((index != 0) & (index != 80))
        for r, c, k in zip(rows.tolist(), cols.tolist(), index[rows, cols].tolist()):
            branches = _BANDS[k]
            polys = branches[-1][1]
            if len(branches) > 1:
                vc = float(central[r, c])
                for cond, ps in branches[:-1]:
                    if (cond == "lt_lo" and vc < vlo) or (
                        cond == "ge_hi" and vc >= vhi
                    ):
                        polys = ps
                        break
            for poly in polys:
                self._poly_merge([(r + dr, c + dc, tp) for dr, dc, tp in poly])

    def _coords(self, p) -> tuple[float, float]:
        """``calc_point_coords``: a grid point, or the interpolation to the
        low or high level along a horizontal or vertical edge (``x0 + d *
        (x1 - x0)``, fused on arm64)."""
        r, c, t = p
        x, y, z = self.x, self.y, self.z
        if t in (_HLO, _HHI):
            v = self.vlo if t == _HLO else self.vhi
            z0, z1 = z[r, c], z[r, c + 1]
            d = (v - z0) / (z1 - z0)
            return _rfma(d, x[c + 1] - x[c], x[c]), y[r]
        if t in (_VLO, _VHI):
            v = self.vlo if t == _VLO else self.vhi
            z0, z1 = z[r, c], z[r + 1, c]
            d = (v - z0) / (z1 - z0)
            return x[c], _rfma(d, y[r + 1] - y[r], y[r])
        return x[c], y[r]

    def collect(self) -> dict[str, np.ndarray]:
        """``collect``: in the map's iteration order, each point with a pair
        of neighbours not yet collected starts a ring (from its second pair
        when that is the one left), followed by ``next`` (``next2`` where
        the point's second pair is the one entered from) back to its
        start."""
        grid = self.grid
        values = grid.values
        xs: list[float] = []
        ys: list[float] = []
        ids: list[int] = []
        cur_id = 0
        for key in grid:
            v = values[key]
            if (v[_COLLECTED] and not v[_ALT]) or (
                v[_COLLECTED] and v[_COLLECTED2] and v[_ALT]
            ):
                continue
            cur_id += 1
            start = cur = key
            prev = v[_PREV2] if v[_ALT] and not v[_COLLECTED2] else v[_PREV]
            while True:
                px, py = self._coords(cur)
                xs.append(px)
                ys.append(py)
                ids.append(cur_id)
                g = grid.get(cur)
                if g[_ALT] and g[_PREV2] == prev:
                    g[_COLLECTED2] = True
                    newcur = g[_NEXT2]
                else:
                    g[_COLLECTED] = True
                    newcur = g[_NEXT]
                prev = cur
                cur = newcur
                if cur == start:
                    break
        return {
            "x": np.asarray(xs, dtype=float),
            "y": np.asarray(ys, dtype=float),
            "id": np.asarray(ids, dtype=np.int32),
        }


def isolines(x, y, z, levels) -> list[dict[str, np.ndarray]]:
    """``isoband::isolines``: for each level, the lines where the
    ``len(y)`` by ``len(x)`` matrix ``z`` crosses it, as ``x``, ``y`` and
    the line ``id`` of each point (``isolines_impl``); R names the list by
    ``as.character(levels)``."""
    values = np.asarray(levels, dtype=float).ravel()
    if _isolines_rs is not None:
        xs, ys, ids, counts = _isolines_rs(
            np.ascontiguousarray(x, dtype=float).ravel(),
            np.ascontiguousarray(y, dtype=float).ravel(),
            np.asarray(z, dtype=float),
            values,
        )
        ends = np.cumsum(counts)
        return [
            {"x": xs[a:b], "y": ys[a:b], "id": ids[a:b]}
            for a, b in zip((ends - counts).tolist(), ends.tolist())
        ]
    il = Isoliner(x, y, z)
    out = []
    for value in values.tolist():
        il.calculate_contour(value)
        out.append(il.collect())
    return out


def _r_bool_any(v: np.ndarray) -> bool:
    """``if (any(v))`` of a comparison with possible NA (NaN) results."""
    if np.any(v == 1):
        return True
    if np.any(np.isnan(v)):
        raise ValueError("missing value where TRUE/FALSE needed")
    return False


def band_levels(levels_low, levels_high) -> tuple[np.ndarray, np.ndarray]:
    """``isoband::isobands``' levels: both recycled to the longer
    (``rep_len``) from length 1, and swapped where the high is under the
    low."""
    lo = np.asarray(levels_low, dtype=float).ravel()
    hi = np.asarray(levels_high, dtype=float).ravel()
    nlow, nhigh = lo.size, hi.size
    nmax = max(nlow, nhigh)
    if (nlow not in (nmax, 1)) or (nhigh not in (nmax, 1)):
        raise ValueError(
            "Vectors specifying isoband levels must be of equal length or of length 1"
        )
    if not nmax:
        return lo, hi
    lo, hi = np.resize(lo, nmax), np.resize(hi, nmax)
    with np.errstate(invalid="ignore"):
        idx = np.where(np.isnan(lo) | np.isnan(hi), np.nan, (hi < lo).astype(float))
    if _r_bool_any(idx):
        if np.isnan(idx).any():
            raise ValueError("NAs are not allowed in subscripted assignments")
        swap = idx == 1
        lo, hi = np.where(swap, hi, lo), np.where(swap, lo, hi)
    return lo, hi


def isobands(x, y, z, levels_low, levels_high) -> list[dict[str, np.ndarray]]:
    """``isoband::isobands``: for each band between the :func:`band_levels`
    of ``levels_low`` and ``levels_high``, the polygons of the ``len(y)``
    by ``len(x)`` matrix ``z`` within it, as ``x``, ``y`` and the ring
    ``id`` of each point (``isobands_impl``, after its one contour between
    0 and 0); R names the list ``"<low>:<high>"`` by ``as.character``."""
    lo, hi = band_levels(levels_low, levels_high)
    if _isobands_rs is not None:
        xs, ys, ids, counts = _isobands_rs(
            np.ascontiguousarray(x, dtype=float).ravel(),
            np.ascontiguousarray(y, dtype=float).ravel(),
            np.asarray(z, dtype=float),
            lo,
            hi,
        )
        ends = np.cumsum(counts)
        return [
            {"x": xs[a:b], "y": ys[a:b], "id": ids[a:b]}
            for a, b in zip((ends - counts).tolist(), ends.tolist())
        ]
    ib = Isobander(x, y, z)
    ib.calculate_contour(0.0, 0.0)
    out = []
    for vlo, vhi in zip(lo.tolist(), hi.tolist()):
        ib.calculate_contour(vlo, vhi)
        out.append(ib.collect())
    return out

"""mgcv's ``uniquecombs`` (smooth.r:156-236), the unique rows of a model
frame in R's order, which bam's ``compress.df`` and the knot choice of the
tp, ds, sos and soap constructors share, and the column helpers it rests on.

A leaf module, importable from :mod:`hea.formula`.
"""

from __future__ import annotations

import numpy as np

from ._rformat import r_as_character_double


def _is_factor_arr(a: np.ndarray) -> bool:
    """Treat string / unicode / object arrays as factors."""
    return a.dtype.kind in ("U", "O", "S")


_UNIQUE_FAST_SPAN_CAP = 1 << 20


def _distinct_exceeds_1d(a: np.ndarray, threshold: int) -> bool:
    """Exact predicate: does ``a`` have **more than** ``threshold`` distinct
    values? Early-exits as soon as ``threshold + 1`` distinct are seen.
    It is the test ``compress.df`` uses to decide whether to round
    (bam.r:152), so the round/keep decision is identical to mgcv's; only
    the way the boolean is computed differs.
    """
    n = a.size
    if n <= threshold:
        return False
    # a first chunk of threshold + 1 values settles a continuous column;
    # larger chunks after it keep the unions few for a column of repeats
    step = int(threshold) + 1
    seen: np.ndarray | None = None
    s = 0
    while s < n:
        u = np.unique(a[s : s + step])
        seen = u if seen is None else np.union1d(seen, u)
        if seen.size > threshold:
            return True
        s += step
        step = max(step, 1 << 16)
    return False


def _unique_inverse(col: np.ndarray, max_unique: int | None = None):
    """``np.unique(col, return_inverse=True)`` with an O(n) fast path for
    low-cardinality integer-valued columns — **byte-identical** output.
    """
    a = np.asarray(col)
    head = a[:64]
    if a.size and a.dtype.kind in "fiu" and np.array_equal(head, np.rint(head)):
        mn = a.min()
        mx = a.max()
        if np.isfinite(mn) and np.isfinite(mx):
            span = round(float(mx - mn)) + 1
            if 1 <= span <= _UNIQUE_FAST_SPAN_CAP:
                codes = np.rint(a - mn).astype(np.intp)
                seen = np.zeros(span, dtype=bool)
                seen[codes] = True
                present = np.nonzero(seen)[0]  # sorted distinct
                u = (present + mn).astype(a.dtype)  # sorted unique
                remap = np.empty(span, dtype=np.int64)
                remap[present] = np.arange(present.size, dtype=np.int64)
                inv = remap[codes]
                if np.array_equal(u[inv], a):
                    return u, inv
    if max_unique is not None and _distinct_exceeds_1d(a, max_unique):
        return None, None
    u, inv = np.unique(a, return_inverse=True)
    return u, np.asarray(inv).reshape(-1).astype(np.int64)


def _factor_codes(col: np.ndarray, levels) -> tuple[np.ndarray, list]:
    """R's ``as.numeric(factor)`` less one: each value's index among the
    levels present, in ``levels``' order (sorted when ``None``), as bam's
    ``model.frame(drop.unused.levels = TRUE)`` leaves them."""
    u, inv = np.unique(np.asarray(col), return_inverse=True)
    present = set(u.tolist())
    lv = list(u) if levels is None else [v for v in levels if v in present]
    where = {v: i for i, v in enumerate(lv)}
    return np.array([where[v] for v in u], dtype=np.int64)[inv.reshape(-1)], lv


def _r_text_classes(u: np.ndarray) -> np.ndarray:
    """Classes of the sorted distinct doubles ``u`` under R's
    ``as.character`` (15 significant digits): neighbours share a class when
    they print alike. Only neighbours closer than the 15-digit spacing one
    decade up can, so only those are printed."""
    if u.size < 2:
        return np.zeros(u.size, dtype=np.int64)
    a, b = u[:-1], u[1:]
    mag = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        spacing = 10.0 ** (np.floor(np.log10(np.where(mag > 0, mag, 1.0))) - 13)
    same = np.zeros(a.size, dtype=bool)
    for q in np.flatnonzero((b - a) < spacing):
        same[q] = r_as_character_double(a[q]) == r_as_character_double(b[q])
    return np.concatenate([[0], np.cumsum(~same)]).astype(np.int64)


def _uniquecombs(
    work: dict[str, np.ndarray],
    names: list[str],
    max_unique: int | None = None,
    levels: dict | None = None,
):
    """mgcv ``uniquecombs(x, ordered = TRUE)`` (smooth.r:156-236), returning
    the unique rows and each row's 0-based index into them; ``(None,
    None)`` once there are more than ``max_unique``. A factor enters as its
    level code (``levels`` gives a column's level order). One column: the
    distinct values, sorted. Several: rows are told apart by their text
    ``paste0(x[,1], "*", x[,2], ...)``, R's ``as.character`` of each value
    (15 significant digits), the first row of each text kept, and the texts
    sorted in the C locale; ``"*"`` sorts below every character that can
    follow a number's prefix, so that order is the per-column texts'
    order, column by column."""
    levels = levels or {}
    if len(names) == 1:
        nm = names[0]
        col = work[nm]
        if _is_factor_arr(col):
            codes, lv = _factor_codes(col, levels.get(nm))
            present = np.unique(codes)
            if max_unique is not None and present.size > max_unique:
                return None, None
            remap = np.empty(len(lv), dtype=np.int64)
            remap[present] = np.arange(present.size, dtype=np.int64)
            return {nm: np.asarray(lv, dtype=object)[present]}, remap[codes]
        u, inv = _unique_inverse(col, max_unique=max_unique)
        if u is None:
            return None, None  # EXCEEDED — caller rounds, see compress_df
        return {nm: u}, inv
    codes: list[np.ndarray] = []
    texts: list = []
    for nm in names:
        col = work[nm]
        if _is_factor_arr(col):
            c, _lv = _factor_codes(col, levels.get(nm))
            codes.append(c)
            texts.append(lambda q, c=c: str(int(q) + 1))
        else:
            u, inv = np.unique(np.asarray(col, dtype=float), return_inverse=True)
            cls = _r_text_classes(u)
            first = np.zeros(int(cls[-1]) + 1 if cls.size else 0, dtype=np.int64)
            first[cls[::-1]] = np.arange(cls.size - 1, -1, -1)
            codes.append(cls[inv.reshape(-1)])
            texts.append(lambda q, u=u, first=first: r_as_character_double(u[first[q]]))
    key = codes[0].astype(np.int64)
    for c in codes[1:]:
        span = int(c.max()) + 1 if c.size else 1
        if key.size and int(key.max()) + 1 > (1 << 62) // span:
            key = np.unique(key, return_inverse=True)[1].reshape(-1).astype(np.int64)
        key = key * span + c
    _, first_row, inv = np.unique(key, return_index=True, return_inverse=True)
    nu = first_row.size
    if max_unique is not None and nu > max_unique:
        return None, None
    ranks = []
    for c, text in zip(codes, texts):
        present = np.unique(c[first_row])
        strs = [text(q) for q in present]
        order_c = sorted(range(present.size), key=strs.__getitem__)
        rank = np.empty(int(present.max()) + 1, dtype=np.int64)
        rank[present[order_c]] = np.arange(present.size, dtype=np.int64)
        ranks.append(rank[c[first_row]])
    order = np.lexsort(ranks[::-1])
    rows = first_row[order]
    pos = np.empty(nu, dtype=np.int64)
    pos[order] = np.arange(nu, dtype=np.int64)
    xu = {nm: np.asarray(work[nm])[rows] for nm in names}
    return xu, pos[inv.reshape(-1)]

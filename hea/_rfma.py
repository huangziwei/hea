"""The per-arch R-parity fused multiply-add.

R's C sources are compiled with clang on arm64, which contracts a
single-expression ``a*b + c`` into one fused ``fmadd`` (one rounding); on
x86-64 the default build has no FMA and rounds twice. ``_rfma`` reproduces
that per architecture for scalars, ``_rfma_vec`` elementwise for arrays,
``_rfma_acc`` for the in-place accumulation ``c[i] += a[i]*b[i]``,
``_rfma_dot`` for the in-order dot product of a plain C loop
``s = 0; for (i) s += x[i]*y[i];`` and ``_mgcv_strict8_dot`` for the same
loop where clang vectorized it eight products at a time. ``_rfma_csr_dense``
and ``_rfma_csr_spgemm`` are sparse products accumulated in the order of
CHOLMOD's ``cholmod_sdmult`` / ``cholmod_ssmult`` and of Eigen's row-major
sparse × dense product, each step contracted the same way.

A leaf module, so :mod:`hea.formula` and :mod:`hea.models.bam` can use it
without importing :mod:`hea.R` (which imports both of them).
:mod:`hea.R._shared` re-exports the names for the ``hea.R`` modules.
"""

from __future__ import annotations

import math
import platform

import numpy as np

from ._dispatch import rs_fn

_R_FMA = platform.machine().lower() in ("arm64", "aarch64") and hasattr(math, "fma")
_rfma_vec_rs = rs_fn("rfma_vec")
_rfma_dot_rs = rs_fn("rfma_dot")
_rfma_acc_rs = rs_fn("rfma_acc")
_rfma_csr_dense_rs = rs_fn("rfma_csr_dense")

if _R_FMA:

    def _rfma(a, b, c):
        try:
            return math.fma(a, b, c)
        except (OverflowError, ValueError):
            return a * b + c

    _rfma_ufunc = np.frompyfunc(_rfma, 3, 1)

    def _rfma_vec(a, b, c):
        if _rfma_vec_rs is not None:
            a, b, c = np.broadcast_arrays(
                np.asarray(a, dtype=np.float64),
                np.asarray(b, dtype=np.float64),
                np.asarray(c, dtype=np.float64),
            )
            shape = a.shape
            out = _rfma_vec_rs(
                np.ascontiguousarray(a).ravel(),
                np.ascontiguousarray(b).ravel(),
                np.ascontiguousarray(c).ravel(),
            )
            return np.asarray(out).reshape(shape)
        # a C loop's arithmetic: Inf and NaN results are silent
        with np.errstate(over="ignore", invalid="ignore"):
            return _rfma_ufunc(a, b, c).astype(np.float64)

else:

    def _rfma(a, b, c):
        return a * b + c

    def _rfma_vec(a, b, c):
        with np.errstate(over="ignore", invalid="ignore"):
            return a * b + c


def _rfma_acc(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    """``c[i] = _rfma(a[i], b[i], c[i])`` in place, for 1-D float64 arrays
    of one length: a C loop ``*p2 += *p0 * *p1`` as R's build compiles it.
    The extension updates contiguous arrays without a temporary."""
    if _rfma_acc_rs is not None and all(
        v.dtype == np.float64 and v.ndim == 1 and v.flags.c_contiguous
        for v in (c, a, b)
    ):
        _rfma_acc_rs(c, a, b)
    else:
        c[...] = _rfma_vec(a, b, c)


def _rfma_dot(x, y) -> float:
    x = np.ascontiguousarray(x, dtype=np.float64).ravel()
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if _rfma_dot_rs is not None:
        return float(_rfma_dot_rs(x, y))
    s = 0.0
    for xi, yi in zip(x.tolist(), y.tolist()):
        s = _rfma(xi, yi, s)
    return s


def _mgcv_strict8_dot(x: np.ndarray, y: np.ndarray) -> float:
    """``s = 0; for (k < L) s += x[k]*y[k];`` as mgcv's shipped arm64 build
    compiles it in matrix.c's ``QT`` and ``HQmult`` and mvn.c's ``rip``
    loop: for L >= 8 clang vectorizes the products eight at a time and adds
    them to ``s`` one by one in index order, unfused (an in-order
    reduction); the last ``L % 8`` terms, and every term when L < 8, are
    fused ``fmadd``s. Without FMA (x86-64) both paths round each product and
    sum in order."""
    L = x.shape[0]
    nv = L - L % 8 if L >= 8 else 0
    s = 0.0
    for xi, yi in zip(x[:nv].tolist(), y[:nv].tolist()):
        s = s + xi * yi
    for xi, yi in zip(x[nv:].tolist(), y[nv:].tolist()):
        s = _rfma(xi, yi, s)
    return s


def _rfma_csr_dense(a, x) -> np.ndarray:
    """``a @ x`` for a sparse ``a`` and a dense ``x`` (a vector or a matrix),
    each output entry a plain C loop over its row of ``a`` in ascending column
    order from zero: ``acc = a[i, k]*x[k, :] + acc``, contracted like R's
    build (:func:`_rfma_vec`).

    That is the order of CHOLMOD's ``cholmod_sdmult`` (Matrix's sparse
    ``%*%`` dense), of ``cholmod_ssmult`` when ``x`` is one column, and of
    Eigen's row-major sparse × dense product (lme4's
    ``Lambdat.adjoint() * u``). The rows are folded together, one stored
    position at a time.
    """
    import scipy.sparse as sp

    a = sp.csr_array(a)
    if not a.has_sorted_indices:
        a = a.copy()
        a.sort_indices()
    x = np.asarray(x, dtype=np.float64)
    vec = x.ndim == 1
    x2 = x[:, None] if vec else x
    if _rfma_csr_dense_rs is not None:
        out = _rfma_csr_dense_rs(
            a.indptr.astype(np.int64),
            a.indices.astype(np.int64),
            np.asarray(a.data, dtype=np.float64),
            np.ascontiguousarray(x2),
        )
        return out[:, 0] if vec else out
    out = np.zeros((a.shape[0], x2.shape[1]))
    counts = np.diff(a.indptr)
    for t in range(int(counts.max(initial=0))):
        rows = np.flatnonzero(counts > t)
        pos = a.indptr[rows] + t
        out[rows] = _rfma_vec(a.data[pos][:, None], x2[a.indices[pos]], out[rows])
    return out[:, 0] if vec else out


def _rfma_csr_spgemm(a, b):
    """``a @ b`` for sparse ``a`` and ``b`` as a CSR array, each row of the
    product the scatter of ``a[i, k]*b[k, :]`` over the stored ``k`` of row
    ``i`` of ``a`` in ascending order, from zero, contracted like R's build.

    CHOLMOD's ``cholmod_ssmult(A, B)`` builds column ``j`` of ``AB`` that way
    from column ``j`` of ``B``, so ``(AB)ᵀ`` is ``_rfma_csr_spgemm(Bᵀ, Aᵀ)``.
    The stored pattern is the symbolic product, numerical zeros included.
    """
    import scipy.sparse as sp

    a = sp.csr_array(a)
    b = sp.csr_array(b)
    if not a.has_sorted_indices:
        a = a.copy()
        a.sort_indices()
    if not b.has_sorted_indices:
        b = b.copy()
        b.sort_indices()
    pa = sp.csr_array((np.ones(a.nnz), a.indices, a.indptr), shape=a.shape)
    pb = sp.csr_array((np.ones(b.nnz), b.indices, b.indptr), shape=b.shape)
    pc = sp.csr_array(pa @ pb)
    pc.sort_indices()
    ncol = b.shape[1]
    keys = np.repeat(np.arange(pc.shape[0], dtype=np.int64), np.diff(pc.indptr))
    keys = keys * ncol + pc.indices
    data = np.zeros(pc.nnz)
    counts = np.diff(a.indptr)
    bcounts = np.diff(b.indptr)
    for t in range(int(counts.max(initial=0))):
        rows = np.flatnonzero(counts > t)
        pos = a.indptr[rows] + t
        k = a.indices[pos]
        nb = bcounts[k]
        total = int(nb.sum())
        if total == 0:
            continue
        seg_start = np.repeat(b.indptr[k] - (np.cumsum(nb) - nb), nb)
        bpos = seg_start + np.arange(total)
        r = np.repeat(rows.astype(np.int64), nb)
        dest = np.searchsorted(keys, r * ncol + b.indices[bpos])
        data[dest] = _rfma_vec(np.repeat(a.data[pos], nb), b.data[bpos], data[dest])
    return sp.csr_array(
        (data, pc.indices.copy(), pc.indptr.copy()), shape=(a.shape[0], ncol)
    )

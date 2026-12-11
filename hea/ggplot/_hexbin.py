"""Hexagonal binning as ggplot2 does it through the hexbin package.

hexbin 1.28.6: ``hexbin()`` (hexbin.s4.R) with its Fortran ``hbin``
(hbin.f), ``hcell2xy`` and ``hexcoords`` (grid.hexagons.R). ggplot2 4.0.3
(hexbin.R): ``hex_binwidth``, ``hex_bounds`` and ``hexBinSummarise``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from .._rfma import _rfma_vec
from ._util import user_stacklevel

# hbin.f's ``sqrt(3.)`` and ``1.0/3.0`` are default-kind REAL literals:
# single precision, widened to double where the loop uses them
_SQRT3_REAL = float(np.sqrt(np.float32(3.0)))
_THIRD_REAL = float(np.float32(1.0) / np.float32(3.0))


def hbin(x, y, size, shape, rx, ry, bnd) -> np.ndarray:
    """hexbin's ``hbin`` (hbin.f): the 1-based cell of each point in a
    lattice of ``bnd = (rows, columns)`` hexagons, cells numbered left to
    right and bottom to top. ``x`` is scaled to ``size`` hexagon widths
    across ``rx`` and ``y`` to ``size * shape`` across ``ry`` (in units of
    a hexagon's height); each point goes to the nearer of the centres of
    the two lattices that interleave (the first when its squared distance
    is under 1/4 or the distances tie, the second when it is over 1/3).
    Each squared distance ``a*a + 3*(b*b)`` is contracted as the compiled
    loop does (:func:`hea._rfma._rfma_vec`)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xmin, ymin = float(rx[0]), float(ry[0])
    c1 = size / (rx[1] - xmin)
    c2 = size * shape / ((ry[1] - ymin) * _SQRT3_REAL)
    jinc = int(bnd[1])
    lat = jinc + 1
    iinc = 2 * jinc
    sx = c1 * (x - xmin)
    sy = c2 * (y - ymin)
    j1 = np.trunc(sx + 0.5)
    i1 = np.trunc(sy + 0.5)
    a = sx - j1
    b = sy - i1
    dist1 = _rfma_vec(a, a, b * b * 3.0)
    j2 = np.trunc(sx)
    i2 = np.trunc(sy)
    c = sx - j2 - 0.5
    d = sy - i2 - 0.5
    dist2 = _rfma_vec(c, c, d * d * 3.0)
    first = i1.astype(np.int64) * iinc + j1.astype(np.int64) + 1
    second = i2.astype(np.int64) * iinc + j2.astype(np.int64) + lat
    near_first = (dist1 < 0.25) | ((dist1 <= _THIRD_REAL) & (dist1 <= dist2))
    return np.where(near_first, first, second)


@dataclass(frozen=True)
class Hexbin:
    """The slots of hexbin's ``hexbin`` object that ggplot2 reads."""

    cell: np.ndarray
    count: np.ndarray
    xbins: float
    shape: float
    xbnds: tuple[float, float]
    ybnds: tuple[float, float]
    dimen: tuple[int, int]
    cID: np.ndarray


def _check_bounds(bnds, v: np.ndarray, name: str, axis: str) -> None:
    if bnds[1] - bnds[0] <= 0:
        raise ValueError(f"{name}[1] < {name}[2] is not fulfilled")
    if v.size and (bnds[0] > v.min() or bnds[1] < v.max()):
        raise ValueError(f"'{name}' must encompass range({axis})")


def hexbin(x, y, xbins, shape, xbnds, ybnds) -> Hexbin:
    """hexbin's ``hexbin(x, y, xbins, shape, xbnds, ybnds, IDs = TRUE)``:
    the lattice ``floor(xbins + 1.5001)`` hexagons wide and tall enough for
    ``ybnds``, the points binned by :func:`hbin` (a point missing x or y
    in no cell, its ``cID`` -1), the occupied cells in increasing order
    with their counts; "Lost counts in binning" when a point falls outside
    the lattice."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    xo, yo = x[ok], y[ok]
    _check_bounds(xbnds, xo, "xbnds", "x")
    _check_bounds(ybnds, yo, "ybnds", "y")
    jmax = math.floor(xbins + 1.5001)
    c1 = 2 * math.floor((xbins * shape) / math.sqrt(3) + 1.5001)
    imax = math.trunc((jmax * c1 - 1) / jmax + 1)
    ids = hbin(xo, yo, xbins, shape, xbnds, ybnds, (imax, jmax))
    tally = np.bincount(ids)
    cell = np.flatnonzero(tally[: jmax * imax + 1])
    count = tally[cell]
    if int(count.sum()) != xo.size:
        warnings.warn("Lost counts in binning", stacklevel=user_stacklevel())
    cid = np.full(x.size, -1, dtype=np.int64)
    cid[ok] = ids
    return Hexbin(
        cell=cell,
        count=count,
        xbins=float(xbins),
        shape=float(shape),
        xbnds=(float(xbnds[0]), float(xbnds[1])),
        ybnds=(float(ybnds[0]), float(ybnds[1])),
        dimen=(imax, jmax),
        cID=cid,
    )


def hcell2xy(hb: Hexbin) -> tuple[np.ndarray, np.ndarray]:
    """hexbin's ``hcell2xy``: the centres of the occupied cells, every
    other row of the lattice shifted half a hexagon to the right."""
    c3 = (hb.xbnds[1] - hb.xbnds[0]) / hb.xbins
    c4 = ((hb.ybnds[1] - hb.ybnds[0]) * math.sqrt(3)) / (2 * hb.shape * hb.xbins)
    jmax = hb.dimen[1]
    cell = hb.cell - 1
    i = cell // jmax
    j = cell % jmax
    y = c4 * i + hb.ybnds[0]
    x = c3 * np.where(i % 2 == 0, j, j + 0.5) + hb.xbnds[0]
    return x, y


def hexcoords(dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """hexbin's ``hexcoords(dx, dy, n = 1)``: a hexagon's six vertices
    relative to its centre, pointed at top and bottom."""
    return (
        np.array([dx, dx, 0.0, -dx, -dx, 0.0]),
        np.array([dy, -dy, -2 * dy, -dy, dy, 2 * dy]),
    )


def hex_binwidth(bins, scales: dict) -> tuple[float, float]:
    """ggplot2's ``hex_binwidth``: the widths of the x and y scales'
    ``dimension()`` over the number of bins, one for both axes or one each
    (a pair or ``{"x": ..., "y": ...}``)."""
    from .stats.bin2d import dual_param

    bins = dual_param(bins)
    out = []
    for axis in ("x", "y"):
        lo, hi = scales[axis].dimension()
        out.append((hi - lo) / bins[axis])
    return out[0], out[1]


def hex_bounds(x: np.ndarray, binwidth: float) -> tuple[float, float]:
    """ggplot2's ``hex_bounds``: the range of ``x`` rounded out to whole
    multiples of ``binwidth``, then widened by 1e-6 each way."""
    lo = float(np.floor(np.min(x) / binwidth)) * binwidth
    hi = float(np.ceil(np.max(x) / binwidth)) * binwidth
    return lo - 1e-6, hi + 1e-6


_INT_MAX = 2147483647
# R's LDOUBLE accumulator is a double where numpy's long double is one
_LDOUBLE_IS_DOUBLE = np.finfo(np.longdouble).nmant == np.finfo(np.float64).nmant


def _tapply_sum(z: np.ndarray, cid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``tapply(z, cID, sum)``: one sum per distinct cell id in increasing
    order (a point in no cell left out), and where each is NA. An integer
    ``z`` is summed exactly (NA past R's integer range, with R's warning),
    a double one in order of the rows in R's ``LDOUBLE`` (``rsum``), a
    missing value making its cell's sum NA."""
    if (cid < 0).any():
        ok = cid >= 0
        cid, z = cid[ok], z[ok]
    tally = np.bincount(cid)
    present = np.flatnonzero(tally)
    if np.issubdtype(z.dtype, np.integer) or z.dtype == np.bool_:
        if z.size and z.min() == 1 and z.max() == 1:
            sums = tally[present].astype(np.int64)
        else:
            weighted = np.bincount(cid, weights=z.astype(np.float64))
            sums = weighted[present].astype(np.int64)
        missing = np.abs(sums) > _INT_MAX
        if missing.any():
            warnings.warn(
                "integer overflow - use sum(as.numeric(.))",
                stacklevel=user_stacklevel(),
            )
        return sums, missing
    if _LDOUBLE_IS_DOUBLE:
        # bincount adds each row's weight to its bin in order of the rows
        sums = np.bincount(cid, weights=z.astype(np.float64))[present]
    else:
        acc = np.zeros(tally.size, dtype=np.longdouble)
        np.add.at(acc, cid, z.astype(np.longdouble))
        sums = acc[present].astype(np.float64)
    return sums, np.isnan(sums)


def hex_bin_summarise(
    x, y, z, binwidth, fun=None, fun_args=None, drop: bool = True
) -> dict[str, np.ndarray]:
    """ggplot2's ``hexBinSummarise(x, y, z, binwidth, fun, fun.args,
    drop)``: bounds and bin counts from the binwidths (one for both axes
    or one each), the points binned by :func:`hexbin` with ``shape`` the
    ratio of the y and x bin counts, ``tapply`` of ``z`` over the occupied
    hexagons (``fun(z, **fun_args)``; ``None`` is R's ``sum``, exact for
    integer ``z``) at their centres, and with ``drop`` the rows with a
    missing value left out (``na.omit``)."""
    bw = np.atleast_1d(np.asarray(binwidth, dtype=float))
    if bw.size == 1:
        bw = np.repeat(bw, 2)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xbnds = hex_bounds(x, bw[0])
    xbins = (xbnds[1] - xbnds[0]) / bw[0]
    ybnds = hex_bounds(y, bw[1])
    ybins = (ybnds[1] - ybnds[0]) / bw[1]
    hb = hexbin(x, y, xbins, ybins / xbins, xbnds, ybnds)
    if fun is None:
        value, missing = _tapply_sum(np.asarray(z), hb.cID)
    else:
        value = _tapply(np.asarray(z), hb.cID, fun, fun_args or {})
        missing = (
            np.isnan(value) if value.dtype.kind == "f" else np.zeros(value.size, bool)
        )
    cx, cy = hcell2xy(hb)
    n = cx.size
    if value.size != n:
        raise ValueError(f"replacement has {value.size} rows, data has {n}")
    out = {
        "x": cx,
        "y": cy,
        "value": value,
        "width": np.full(n, float(bw[0])),
        "height": np.full(n, float(bw[1])),
    }
    if drop and missing.any():
        out = {k: v[~missing] for k, v in out.items()}
    return out


def _tapply(z: np.ndarray, cid: np.ndarray, fun, fun_args: dict) -> np.ndarray:
    """``tapply(z, cID, fun, !!!fun.args)``, simplified to a vector: one
    value per distinct cell id in increasing order (a point in no cell
    left out), ``fun`` of the cell's ``z`` in the rows' order."""
    ok = cid >= 0
    cid, z = cid[ok], z[ok]
    order = np.argsort(cid, kind="stable")
    cells, starts = np.unique(cid[order], return_index=True)
    values = (
        [fun(part, **fun_args) for part in np.split(z[order], starts[1:])]
        if cells.size
        else []
    )
    if any(np.ndim(v) != 0 and np.size(v) != 1 for v in values):
        # R's tapply keeps such results as a list, a list column hea lacks
        raise NotImplementedError(
            "a `fun` of other than one value per hexagon is not supported"
        )
    out = np.asarray([np.asarray(v).reshape(()) for v in values])
    return out if out.dtype.kind in "iu" else out.astype(float)

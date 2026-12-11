"""Wilkinson-style extended axis labelling — port of R's ``labeling::extended``
(labeling 0.4.3, R/labeling.R:188-363).

Reference: Talbot, Lin & Hanrahan, *An Extended Algorithm for Axis Labeling*,
IEEE Vis 2010. ggplot2's ``scale_x/y_continuous`` defaults route through
this algorithm (scales' ``extended_breaks``).

The score combines four components:

* **simplicity** — preference for round step sizes (1, 5, 2, 2.5, 4, 3) and
  inclusion of zero;
* **coverage** — how well the break range covers the data range;
* **density** — how close the number of breaks is to the target ``m``;
* **legibility** — the constant 1 labeling's R code uses.
"""

from __future__ import annotations

import math

import numpy as np

from ..._rpow import _r_div, _r_mod_scalar, _r_pow_scalar
from ...R.vector import _seq_by, seq

_EPS = float(np.finfo(float).eps) * 100


def extended_breaks(
    dmin: float,
    dmax: float,
    m: int = 5,
    Q: tuple = (1, 5, 2, 2.5, 4, 3),
    only_loose: bool = False,
    weights: tuple = (0.25, 0.2, 0.5, 0.05),
) -> np.ndarray:
    """Compute "nice" tick positions covering ``[dmin, dmax]``.

    ``m`` is the target tick count; ``Q`` is the preferred step granularities
    (most-preferred first). ``only_loose=True`` requires breaks to bracket
    the data; otherwise tight breaks (inside the data range) are allowed. A
    range under ``100 eps``, or over ``sqrt(.Machine$double.xmax)``, gives
    ``m`` equally spaced values, as R's does.
    """
    dmin, dmax = float(dmin), float(dmax)
    if dmin > dmax:
        dmin, dmax = dmax, dmin
    if dmax - dmin < _EPS or dmax - dmin > math.sqrt(np.finfo(float).max):
        return seq(dmin, dmax, length_out=m)

    n_Q = len(Q)
    w = weights

    best_lmin = None
    best_lmax = None
    best_lstep = None
    best_score = -2.0

    j = 1
    while True:
        stop_j = False
        for qi, q in enumerate(Q):
            sm = _simplicity_max(qi, n_Q, j)
            if (w[0] * sm + w[1] + w[2] + w[3]) < best_score:
                stop_j = True
                break

            k = 2
            while True:
                dm = _density_max(k, m)
                if (w[0] * sm + w[1] + w[2] * dm + w[3]) < best_score:
                    break

                delta = (dmax - dmin) / (k + 1) / j / q
                z = float(math.ceil(math.log10(delta)))

                while True:
                    step = j * q * _r_pow_scalar(10.0, z)
                    cm = _coverage_max(dmin, dmax, step * (k - 1))
                    if (w[0] * sm + w[1] * cm + w[2] * dm + w[3]) < best_score:
                        break

                    min_start = float(np.floor(dmax / step)) * j - (k - 1) * j
                    max_start = float(np.ceil(dmin / step)) * j

                    if min_start > max_start:
                        z += 1
                        continue

                    for start in _colon(min_start, max_start):
                        lmin = start * (step / j)
                        lmax = lmin + step * (k - 1)
                        lstep = step

                        s = _simplicity(qi, n_Q, j, lmin, lmax, lstep)
                        c = _coverage(dmin, dmax, lmin, lmax)
                        g = _density(k, m, dmin, dmax, lmin, lmax)
                        leg = 1.0

                        score = w[0] * s + w[1] * c + w[2] * g + w[3] * leg

                        if score > best_score and (
                            not only_loose or (lmin <= dmin and lmax >= dmax)
                        ):
                            best_lmin = lmin
                            best_lmax = lmax
                            best_lstep = lstep
                            best_score = score
                    z += 1
                k += 1
        if stop_j:
            break
        j += 1

    if best_lmin is None:
        raise ValueError("'from' must be of length 1")
    return _seq_by(best_lmin, best_lmax, best_lstep)


def _colon(n1: float, n2: float):
    """R's ``n1:n2`` for whole-number doubles, ``n1 <= n2`` (seq.c's
    ``seq_colon``, a compact sequence): ``n2 - n1 + 1`` values ``n1 + i``,
    each rounded to a double, so past 2^53 neighbours can coincide."""
    for i in range(int(n2) - int(n1) + 1):
        yield n1 + float(i)


def _simplicity(
    qi: int, n_Q: int, j: int, lmin: float, lmax: float, lstep: float
) -> float:
    """``.simplicity``: 1 when the labels include zero, ``lmin %% lstep``
    within ``100 eps`` of 0 or of ``lstep``; ``%%`` evaluated again for
    the second test, as R's ``||`` does."""
    near = (
        _r_mod_scalar(lmin, lstep) < _EPS or lstep - _r_mod_scalar(lmin, lstep) < _EPS
    )
    v = 1.0 if (near and lmin <= 0 and lmax >= 0) else 0.0
    return 1.0 - qi / (n_Q - 1) - j + v


def _simplicity_max(qi: int, n_Q: int, j: int) -> float:
    return 1.0 - qi / (n_Q - 1) - j + 1.0


def _coverage(dmin: float, dmax: float, lmin: float, lmax: float) -> float:
    range_ = dmax - dmin
    hi, lo, r = dmax - lmax, dmin - lmin, 0.1 * range_
    return 1.0 - 0.5 * (hi * hi + lo * lo) / (r * r)


def _coverage_max(dmin: float, dmax: float, span: float) -> float:
    range_ = dmax - dmin
    if span > range_:
        half = (span - range_) / 2.0
        r = 0.1 * range_
        return 1.0 - 0.5 * (half * half + half * half) / (r * r)
    return 1.0


def _density(
    k: int, m: int, dmin: float, dmax: float, lmin: float, lmax: float
) -> float:
    """``.density``; labels that collapse to one value (``lmax == lmin``)
    score ``-Inf``, and a NaN ratio wins ``max`` as in R."""
    r = _r_div(k - 1.0, lmax - lmin)
    rt = _r_div(m - 1.0, max(lmax, dmax) - min(dmin, lmin))
    a, b = _r_div(r, rt), _r_div(rt, r)
    if math.isnan(a) or math.isnan(b):
        return math.nan
    return 2.0 - max(a, b)


def _density_max(k: int, m: int) -> float:
    if k >= m:
        return 2.0 - _r_div(k - 1.0, m - 1.0)
    return 1.0

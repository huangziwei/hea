"""grid's curve, X-spline and arrow-head primitives.

The numbers are R's: grid's curve.R (``calcCurveGrob``,
``calcControlPoints``, ``calcSquareControlPoints``, ``calcOrigin``,
``interleave``) in inches of the panel, the graphics engine's xspline.c
(``compute_open_spline``, ``compute_closed_spline`` and the X-spline
blending functions of Blanc and Schlick) in the 1200-per-inch units it
works in, and grid.c's ``calcArrow`` and ``arrows``. The engine's own
conversions between inches and device units (engine.c ``toDeviceX`` ...)
are kept, for a :class:`Device` of the graphics engine's extent and inches
per unit; clang contracts ``a*b + c`` within one C expression on arm64,
and :func:`~hea._rfma._rfma` does so where it does.

:class:`GridArrows` and :class:`GridCurves` are the matplotlib artists:
the geometry depends on the panel's size in inches, so they compute it
when drawn, with the figure as the device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.transforms import IdentityTransform

from ..._dispatch import rs_fn
from ..._rfma import _rfma, _rfma_vec

_grid_xsplines_rs = rs_fn("grid_xsplines")


@dataclass(frozen=True)
class Device:
    """A graphics device's extent in its own units (``left``, ``right``,
    ``bottom``, ``top``) and its inches per unit (``ipr``)."""

    left: float
    right: float
    bottom: float
    top: float
    ipr_x: float
    ipr_y: float

    def to_x(self, inches: float) -> float:
        """engine.c ``toDeviceX(value, GE_INCHES)``."""
        w = self.right - self.left
        return _rfma((inches / self.ipr_x) / abs(w), w, self.left)

    def to_y(self, inches: float) -> float:
        """engine.c ``toDeviceY(value, GE_INCHES)``."""
        h = self.top - self.bottom
        return _rfma((inches / self.ipr_y) / abs(h), h, self.bottom)

    def to_x_vec(self, inches: np.ndarray) -> np.ndarray:
        """``to_x`` of each element."""
        w = self.right - self.left
        return _rfma_vec((np.asarray(inches) / self.ipr_x) / abs(w), w, self.left)

    def to_y_vec(self, inches: np.ndarray) -> np.ndarray:
        """``to_y`` of each element."""
        h = self.top - self.bottom
        return _rfma_vec((np.asarray(inches) / self.ipr_y) / abs(h), h, self.bottom)

    def from_x(self, value: float) -> float:
        """engine.c ``fromDeviceX(value, GE_INCHES)``."""
        w = self.right - self.left
        return (value - self.left) / w * abs(w) * self.ipr_x

    def from_y(self, value: float) -> float:
        """engine.c ``fromDeviceY(value, GE_INCHES)``."""
        h = self.top - self.bottom
        return (value - self.bottom) / h * abs(h) * self.ipr_y


def figure_device(fig) -> Device:
    """A matplotlib figure as a device: display pixels from its lower left
    corner, ``1/dpi`` inches each."""
    w, h = fig.canvas.get_width_height(physical=True)
    if fig.bbox.width > 0 and fig.bbox.height > 0:
        w, h = fig.bbox.width, fig.bbox.height
    ipr = 1.0 / fig.dpi
    return Device(0.0, float(w), 0.0, float(h), ipr, ipr)


# xspline.c

_MAXNUMPTS = 25000
_LOW_PRECISION = 1.0
_MAX_SPLINE_STEP = 0.2


def _f_blend(numerator: float, denominator: float) -> float:
    p = 2 * denominator * denominator
    u = numerator / denominator
    u2 = u * u
    return u * u2 * _rfma(6 - p, u2, _rfma(2 * p - 15, u, 10 - p))


def _g_blend(u: float, q: float) -> float:
    a = _rfma(-5.0, q, 4.0)
    b = _rfma(u, a, _rfma(14.0, q, -11.0))
    c = _rfma(u, b, _rfma(-12.0, q, 8.0))
    d = _rfma(2.0, q, u * c)
    return u * _rfma(u, d, q)


def _h_blend(u: float, q: float) -> float:
    u2 = u * u
    a = _rfma(-2.0, q, -(u * q))
    b = _rfma(2.0, q, u2 * a)
    return u * _rfma(u, b, q)


def _negative_s1(t, s1):
    return _h_blend(-t, -s1), _g_blend(t, -s1)


def _negative_s2(t, s2):
    return _g_blend(1 - t, -s2), _h_blend(t - 1, -s2)


def _positive_s1(k, t, s1):
    tk = k + 1 + s1
    a0 = _f_blend(t + k + 1 - tk, k - tk) if t + k + 1 < tk else 0.0
    tk = k + 1 - s1
    a2 = _f_blend(t + k + 1 - tk, k + 2 - tk)
    return a0, a2


def _positive_s2(k, t, s2):
    tk = k + 2 + s2
    a1 = _f_blend(t + k + 1 - tk, k + 1 - tk)
    tk = k + 2 - s2
    a3 = _f_blend(t + k + 1 - tk, k + 3 - tk) if t + k + 1 > tk else 0.0
    return a1, a3


def _blend(k, t, s1, s2):
    """The four weights at ``t`` of segment ``k``, by the signs of the
    shapes at its ends (``spline_segment_computing``'s branches)."""
    if s1 < 0:
        a0, a2 = _negative_s1(t, s1)
    else:
        a0, a2 = _positive_s1(k, t, s1)
    if s2 < 0:
        a1, a3 = _negative_s2(t, s2)
    else:
        a1, a3 = _positive_s2(k, t, s2)
    return a0, a1, a2, a3


def _point(a, p):
    """``point_computing``: the weighted mean of the four control points
    (``EQN_NUMERATOR`` contracted left to right)."""
    a0, a1, a2, a3 = a
    weights_sum = a0 + a1 + a2 + a3
    num = _rfma(a3, p[3], _rfma(a2, p[2], _rfma(a0, p[0], a1 * p[1])))
    return num / weights_sum


class _Spline:
    """xspline.c's point buffer and its ``add_point``."""

    def __init__(self, dev: Device):
        self.dev = dev
        self.x: list[float] = []
        self.y: list[float] = []

    def add(self, x: float, y: float) -> None:
        n = len(self.x)
        # the buffer grows by 200 points up to MAXNUMPTS
        if n >= _MAXNUMPTS:
            raise RuntimeError(f"add_point - reached MAXNUMPTS ({n + 200})")
        # R compares the new point, in 1200ths of an inch, with the last
        # point kept, in device units
        if n > 0 and self.x[-1] == x and self.y[-1] == y:
            return
        self.x.append(self.dev.to_x(x / 1200))
        self.y.append(self.dev.to_y(y / 1200))

    def add_blend(self, a, px, py) -> None:
        self.add(_point(a, px), _point(a, py))


def _step(k, px, py, s1, s2, precision, dev: Device) -> float:
    """xspline.c ``step_computing``: the step in ``t`` along segment
    ``k``, finer for a long or sharply bent segment."""
    if s1 == 0 and s2 == 0:
        return 1.0
    if s1 > 0:
        a0, a2 = _positive_s1(k, 0.0, s1)
        a1, a3 = _negative_s2(0.0, s2) if s2 < 0 else _positive_s2(k, 0.0, s2)
        a = (a0, a1, a2, a3)
        xstart, ystart = _point(a, px), _point(a, py)
    else:
        xstart, ystart = px[1], py[1]
    if s2 > 0:
        a0, a2 = _negative_s1(1.0, s1) if s1 < 0 else _positive_s1(k, 1.0, s1)
        a1, a3 = _positive_s2(k, 1.0, s2)
        a = (a0, a1, a2, a3)
        xend, yend = _point(a, px), _point(a, py)
    else:
        xend, yend = px[2], py[2]
    if s2 > 0:
        a0, a2 = _negative_s1(0.5, s1) if s1 < 0 else _positive_s1(k, 0.5, s1)
        a1, a3 = _positive_s2(k, 0.5, s2)
    elif s1 < 0:
        a0, a2 = _negative_s1(0.5, s1)
        a1, a3 = _negative_s2(0.5, s2)
    else:
        a0, a2 = _positive_s1(k, 0.5, s1)
        a1, a3 = _negative_s2(0.5, s2)
    a = (a0, a1, a2, a3)
    xmid, ymid = _point(a, px), _point(a, py)
    xv1 = xstart - xmid
    yv1 = ystart - ymid
    xv2 = xend - xmid
    yv2 = yend - ymid
    scal_prod = _rfma(xv1, xv2, yv1 * yv2)
    sides_length_prod = math.sqrt(
        _rfma(xv1, xv1, yv1 * yv1) * _rfma(xv2, xv2, yv2 * yv2)
    )
    angle_cos = 0.0 if sides_length_prod == 0.0 else scal_prod / sides_length_prod
    xlength = xend - xstart
    ylength = yend - ystart
    start_to_end_dist = math.sqrt(_rfma(xlength, xlength, ylength * ylength))
    dev_width = (dev.right - dev.left) * dev.ipr_x * 1200
    dev_height = (dev.top - dev.bottom) * dev.ipr_y * 1200
    dev_diag = math.sqrt(_rfma(dev_width, dev_width, dev_height * dev_height))
    start_to_end_dist = min(start_to_end_dist, dev_diag)
    number_of_steps = math.sqrt(start_to_end_dist) / 2
    number_of_steps += float(int((1 + angle_cos) * 10))
    step = 1.0 if number_of_steps == 0 else precision / number_of_steps
    if step > _MAX_SPLINE_STEP or step == 0:
        step = _MAX_SPLINE_STEP
    return step


def _segment(sp: _Spline, step, k, px, py, s1, s2) -> None:
    """xspline.c ``spline_segment_computing``: the points at ``t = 0,
    step, 2 step, ...`` below 1."""
    t = 0.0
    while t < 1:
        sp.add_blend(_blend(k, t, s1, s2), px, py)
        t += step


def xspline(x, y, shape, *, open_: bool = True, rep_ends: bool = True, dev: Device):
    """engine.c ``GEXspline``: the points of the X-spline through the
    control points ``x``, ``y`` (device units) of ``shape`` (each in
    [-1, 1]; 0 passes through the point), open or closed, the ends
    repeated (``repEnds``) so that an open spline reaches them."""
    n = len(x)
    asp = dev.ipr_x / dev.ipr_y
    ys = [v * asp for v in y]
    sp = _Spline(dev)
    px = [0.0] * 4
    py = [0.0] * 4
    ps = [0.0] * 4

    def copy(pi, i):
        px[pi] = dev.from_x(x[i % n]) * 1200
        py[pi] = dev.from_y(ys[i % n]) * 1200
        ps[pi] = shape[i % n]

    def segment_loop(k):
        step = _step(k, px, py, ps[1], ps[2], _LOW_PRECISION, dev)
        _segment(sp, step, k, px, py, ps[1], ps[2])

    if open_:
        if rep_ends and n < 2:
            raise ValueError("there must be at least two control points")
        if not rep_ends and n < 4:
            raise ValueError("there must be at least four control points")
        if rep_ends:
            copy(0, 0)
            copy(1, 0)
            copy(2, 1)
            copy(3, 1 if n == 2 else 2)
            k = 0
            while True:
                segment_loop(k)
                if k + 3 >= n:
                    break
                for j in range(4):
                    copy(j, k + j)
                k += 1
            copy(0, n - 2 if n == 2 else n - 3)
            copy(1, n - 2)
            copy(2, n - 1)
            copy(3, n - 1)
            segment_loop(k)
            sp.add(px[3], py[3])
        else:
            k = 0
            while k + 3 < n:
                for j in range(4):
                    copy(j, k + j)
                segment_loop(k)
                k += 1
            sp.add_blend(_blend(n - 4, 1.0, ps[1], ps[2]), px, py)
    else:
        if n < 3:
            raise ValueError("There must be at least three control points")
        copy(0, n - 1)
        copy(1, 0)
        copy(2, 1)
        copy(3, 2)
        for k in range(n):
            segment_loop(k)
            for j in range(4):
                copy(j, k + j)
    xs = np.asarray(sp.x, dtype=float)
    ys_out = np.asarray(sp.y, dtype=float) / asp
    return xs, ys_out


def grid_xsplines(x, y, shape, *, open_: bool = True, rep_ends: bool = True, dev):
    """grid's xsplineGrob drawn (``validDetails.xspline``, then grid.c
    ``gridXspline``), one spline per row of the control points ``x``,
    ``y`` (device units): the shapes, each in [-1, 1], recycled over a
    row's points, an open spline's first and last 0; ``GEXspline``'s
    points with identical ones trimmed from either end. The splines'
    points, concatenated, and their counts. The extension's
    ``grid_xsplines`` computes it; the loop below is its twin."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))
    shape = np.asarray(shape, dtype=float)
    if np.any((shape < -1) | (shape > 1)):
        raise ValueError("'shape' must be between -1 and 1")
    npts = x.shape[1]
    if shape.ndim < 2:
        shape = np.resize(shape, npts)
    shape = np.array(np.broadcast_to(shape, x.shape))
    if open_:
        shape[:, [0, npts - 1]] = 0.0
    if _grid_xsplines_rs is not None:
        return _grid_xsplines_rs(
            np.ascontiguousarray(x).ravel(),
            np.ascontiguousarray(y).ravel(),
            np.ascontiguousarray(shape).ravel(),
            npts,
            bool(open_),
            bool(rep_ends),
            dev.left,
            dev.right,
            dev.bottom,
            dev.top,
            dev.ipr_x,
            dev.ipr_y,
        )
    px, py, counts = [], [], []
    for k in range(x.shape[0]):
        a, b = trim_ends(
            *xspline(x[k], y[k], shape[k], open_=open_, rep_ends=rep_ends, dev=dev)
        )
        px.append(a)
        py.append(b)
        counts.append(len(a))
    return (
        np.concatenate(px) if px else np.empty(0),
        np.concatenate(py) if py else np.empty(0),
        np.asarray(counts, dtype=np.int64),
    )


def grid_xspline(x, y, shape, *, open_: bool = True, rep_ends: bool = True, dev):
    """``grid_xsplines`` of one spline: its points."""
    px, py, _ = grid_xsplines([x], [y], shape, open_=open_, rep_ends=rep_ends, dev=dev)
    return px, py


def trim_ends(x, y):
    """grid.c ``gridXspline``: identical points dropped from either end,
    so that an arrow head takes the curve's direction."""
    start, end, n = 0, len(x) - 1, len(x)
    while n > 1 and x[start] == x[start + 1] and y[start] == y[start + 1]:
        start += 1
        n -= 1
    while n > 1 and x[end] == x[end - 1] and y[end] == y[end - 1]:
        end -= 1
        n -= 1
    return x[start : end + 1], y[start : end + 1]


# curve.R


def _seq_by(frm: float, to: float, by: float) -> np.ndarray:
    """base's ``seq(from, to, by)`` of doubles (seq.default): ``from +
    (0:n) * by`` for ``n = as.integer((to - from)/by + 1e-10)``, held
    within ``to``."""
    delta = to - frm
    if delta == 0 and to == 0:
        return np.array([to])
    n = delta / by
    if abs(delta) / max(abs(to), abs(frm)) < 100 * np.finfo(float).eps:
        return np.array([frm])
    n = int(n + 1e-10)
    x = frm + np.arange(n + 1, dtype=float) * by
    return np.minimum(x, to) if by > 0 else np.maximum(x, to)


def calc_origin(x1, y1, x2, y2, origin):
    """curve.R ``calcOrigin``: the centre of rotation, ``origin`` (signed)
    half-widths along the perpendicular bisector of the ends."""
    xm = (x1 + x2) / 2
    ym = (y1 + y2) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (y2 - y1) / (x2 - x1)
        oslope = -1 / slope
    finite = np.isfinite(slope)
    tmpox = np.where(~finite, xm, xm + origin * (x2 - x1) / 2)
    tmpoy = np.where(
        ~finite,
        ym + origin * (y2 - y1) / 2,
        np.where(~np.isfinite(oslope), ym, ym + origin * (y2 - y1) / 2),
    )
    sintheta = -1
    ox = xm - (tmpoy - ym) * sintheta
    oy = ym + (tmpox - xm) * sintheta
    return ox, oy


def _sin(v):
    return np.array([math.sin(t) for t in np.ravel(v)]).reshape(np.shape(v))


def _cos(v):
    return np.array([math.cos(t) for t in np.ravel(v)]).reshape(np.shape(v))


def _atan(v):
    return np.array([math.atan(t) for t in np.ravel(v)]).reshape(np.shape(v))


def calc_control_points(x1, y1, x2, y2, curvature, angle, ncp):
    """curve.R ``calcControlPoints``: ``ncp`` control points per curve,
    the start point rotated about an origin on the perpendicular bisector
    within a region made square, ``curvature`` setting the origin and the
    side, ``angle`` (degrees; None from the slope) the region's corner.
    Each curve's points in turn."""
    x1, y1, x2, y2 = (
        np.atleast_1d(np.asarray(v, dtype=float)) for v in (x1, y1, x2, y2)
    )
    xm = (x1 + x2) / 2
    ym = (y1 + y2) / 2
    dx = x2 - x1
    dy = y2 - y1
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = dy / dx
        if angle is None:
            angle = np.where(slope < 0, 2 * _atan(np.abs(slope)), 2 * _atan(1 / slope))
        else:
            angle = angle / 180 * math.pi
    sina = _sin(angle)
    cosa = _cos(angle)
    cornerx = xm + (x1 - xm) * cosa - (y1 - ym) * sina
    cornery = ym + (y1 - ym) * cosa + (x1 - xm) * sina
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = -_atan((cornery - y1) / (cornerx - x1))
    sinb = _sin(beta)
    cosb = _cos(beta)
    newx2 = x1 + dx * cosb - dy * sinb
    newy2 = y1 + dy * cosb + dx * sinb
    with np.errstate(divide="ignore", invalid="ignore"):
        scalex = (newy2 - y1) / (newx2 - x1)
    newx1 = x1 * scalex
    newx2 = newx2 * scalex
    s = math.sin(math.atan(curvature))
    ratio = 2 * (s * s)
    origin = curvature - curvature / ratio
    hand = "right" if curvature > 0 else "left"
    ox, oy = calc_origin(newx1, y1, newx2, newy2, origin)
    direction = 1 if hand == "right" else -1
    maxtheta = (
        math.pi + math.copysign(1.0, origin * direction) * 2 * math.atan(abs(origin))
        if origin * direction != 0
        else math.pi
    )
    theta = _seq_by(0.0, direction * maxtheta, direction * maxtheta / (ncp + 1))
    keep = np.ones(len(theta), dtype=bool)
    keep[0] = False
    if len(theta) >= ncp + 2:
        keep[ncp + 1] = False
    theta = theta[keep]
    costheta = _cos(theta)
    sintheta = _sin(theta)
    cpx = ox[:, None] + np.outer(newx1 - ox, costheta) - np.outer(y1 - oy, sintheta)
    cpy = oy[:, None] + np.outer(y1 - oy, costheta) + np.outer(newx1 - ox, sintheta)
    cpx = cpx / scalex[:, None]
    sinnb = _sin(-beta)[:, None]
    cosnb = _cos(-beta)[:, None]
    finalcpx = x1[:, None] + (cpx - x1[:, None]) * cosnb - (cpy - y1[:, None]) * sinnb
    finalcpy = y1[:, None] + (cpy - y1[:, None]) * cosnb + (cpx - x1[:, None]) * sinnb
    return finalcpx.ravel(), finalcpy.ravel()


def _interleave(ncp, ncurve, val, sval, eval_, e):
    """curve.R ``interleave``: each curve's ``ncp`` values with its start
    value before them, or its end value after them where ``e``."""
    sval = np.resize(np.asarray(sval, dtype=float), ncurve)
    eval_ = np.resize(np.asarray(eval_, dtype=float), ncurve)
    m = np.asarray(val, dtype=float).reshape(ncurve, ncp)
    out = []
    for i in range(ncurve):
        out.append(np.r_[m[i], eval_[i]] if e[i] else np.r_[sval[i], m[i]])
    return np.concatenate(out)


def calc_square_control_points(x1, y1, x2, y2, curvature, angle, ncp):
    """curve.R ``calcSquareControlPoints``: the control points from a
    "square" pair of ends, and that extra end among them."""
    dx = x2 - x1
    dy = y2 - y1
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = dy / dx
    end = (slope > 1) | ((slope < 0) & (slope > -1))
    if curvature < 0:
        end = ~end
    sgn = np.sign(slope)
    steep = np.abs(slope) > 1
    startx = np.where(end, x1, np.where(steep, x2 - dx, x2 - sgn * dy))
    starty = np.where(end, y1, np.where(steep, y2 - sgn * dx, y2 - dy))
    endx = np.where(end, np.where(steep, x1 + dx, x1 + sgn * dy), x2)
    endy = np.where(end, np.where(steep, y1 + sgn * dx, y1 + dy), y2)
    cpx, cpy = calc_control_points(startx, starty, endx, endy, curvature, angle, ncp)
    ncurve = len(x1)
    return (
        _interleave(ncp, ncurve, cpx, startx, endx, end),
        _interleave(ncp, ncurve, cpy, starty, endy, end),
        end,
    )


@dataclass
class CurvePieces:
    """``calcCurveGrob``'s children: the indices of the curves drawn as
    straight segments, and of those drawn as X-splines with each one's
    control points and shapes, a row per curve."""

    straight: np.ndarray
    index: np.ndarray
    x: np.ndarray
    y: np.ndarray
    shape: np.ndarray


def calc_curve(
    x1,
    y1,
    x2,
    y2,
    *,
    curvature=1.0,
    angle=90.0,
    ncp=1,
    shape=0.5,
    square=True,
    square_shape=1.0,
    inflect=False,
) -> CurvePieces:
    """curve.R ``calcCurveGrob`` (with ``validDetails.curve``'s angle
    modulo 180), in inches: a straight segment where ``curvature`` is 0 or
    ``angle`` is outside [1, 179] (and, when ``square``, for a vertical or
    horizontal curve); else the control points of each curve, its ends
    with shape 0 and its ``ncp`` points ``shape``."""
    x1, y1, x2, y2 = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, dtype=float)) for v in (x1, y1, x2, y2))
    )
    if np.any((x1 == x2) & (y1 == y2)):
        raise ValueError("end points must not be identical")
    idx = np.arange(len(x1))
    if angle is not None:
        angle = float(angle) % 180.0
    none = np.empty((0, 0))
    if curvature == 0 or (angle is not None and (angle < 1 or angle > 179)):
        return CurvePieces(idx, idx[:0], none, none, none)
    straight = idx[:0]
    if square and np.any((x1 == x2) | (y1 == y2)):
        subset = (x1 == x2) | (y1 == y2)
        straight = idx[subset]
        x1, y1, x2, y2, idx = (v[~subset] for v in (x1, y1, x2, y2, idx))
    ncurve = len(x1)
    if ncurve == 0:
        return CurvePieces(straight, idx, none, none, none)
    zero = np.zeros(ncurve)
    shapes = np.tile(np.resize(np.asarray(shape, dtype=float), ncp), ncurve)
    if inflect:
        xm = (x1 + x2) / 2
        ym = (y1 + y2) / 2
        shape1 = shapes
        shape2 = shapes[::-1]
        k = ncp
        if square:
            c1x, c1y, e1 = calc_square_control_points(
                x1, y1, xm, ym, curvature, angle, ncp
            )
            c2x, c2y, e2 = calc_square_control_points(
                xm, ym, x2, y2, -curvature, angle, ncp
            )
            shape1 = _interleave(ncp, ncurve, shape1, square_shape, square_shape, e1)
            shape2 = _interleave(ncp, ncurve, shape2, square_shape, square_shape, e2)
            k = ncp + 1
        else:
            c1x, c1y = calc_control_points(x1, y1, xm, ym, curvature, angle, ncp)
            c2x, c2y = calc_control_points(xm, ym, x2, y2, -curvature, angle, ncp)

        def rows(v):
            return np.reshape(v, (ncurve, k))

        return CurvePieces(
            straight,
            idx,
            np.column_stack([x1, rows(c1x), xm, rows(c2x), x2]),
            np.column_stack([y1, rows(c1y), ym, rows(c2y), y2]),
            np.column_stack([zero, rows(shape1), zero, rows(shape2), zero]),
        )
    k = ncp
    if square:
        cx, cy, e = calc_square_control_points(x1, y1, x2, y2, curvature, angle, ncp)
        shapes = _interleave(ncp, ncurve, shapes, square_shape, square_shape, e)
        k = ncp + 1
    else:
        cx, cy = calc_control_points(x1, y1, x2, y2, curvature, angle, ncp)
    return CurvePieces(
        straight,
        idx,
        np.column_stack([x1, np.reshape(cx, (ncurve, k)), x2]),
        np.column_stack([y1, np.reshape(cy, (ncurve, k)), y2]),
        np.column_stack([zero, np.reshape(shapes, (ncurve, k)), zero]),
    )


# grid.c arrows


def calc_arrow(x1, y1, x2, y2, angle, length):
    """grid.c ``calcArrow`` in inches: the head at ``(x1, y1)`` pointing
    away from ``(x2, y2)``, its barbs ``length`` long at ``angle`` degrees
    either side; the three vertices, barb, tip, barb."""
    a = _DEG2RAD * angle
    rot = math.atan2(y2 - y1, x2 - x1)
    return (
        (_rfma(length, math.cos(rot + a), x1), _rfma(length, math.sin(rot + a), y1)),
        (x1, y1),
        (_rfma(length, math.cos(rot - a), x1), _rfma(length, math.sin(rot - a), y1)),
    )


_DEG2RAD = 0.01745329251994329576


def _fmin2(x: float, y: float) -> float:
    """nmath's ``fmin2``: NaN when either is."""
    if math.isnan(x) or math.isnan(y):
        return x + y
    return min(y, x)


@dataclass
class LineGp:
    """grid's gpar of lines, element ``i`` (recycled) for line ``i``: edge
    colours and fills (RGBA rows), widths in points, matplotlib dash
    styles; the line end and join."""

    colours: np.ndarray
    fills: np.ndarray
    widths: list
    styles: list
    lineend: str = "butt"
    linejoin: str = "round"

    def at(self, i: int):
        return (
            tuple(self.colours[i % len(self.colours)]),
            tuple(self.fills[i % len(self.fills)]),
            self.widths[i % len(self.widths)],
            self.styles[i % len(self.styles)],
        )


def arrow_heads(x, y, arrow, i, start, end, dev: Device, vp_cm):
    """grid.c ``arrows``: the heads on line ``i`` through device points
    ``x``, ``y``: at its first point unless ``arrow``'s ``ends`` (recycled
    by ``i``) is "last", at its last unless "first", each only where the
    line may have one (``start``, ``end``); ``calcArrow``'s vertices in
    device units with the head's type (1 open, 2 closed)."""
    if len(x) < 2:
        raise ValueError("require at least two points to draw arrow")
    ends = arrow.ends[i % len(arrow.ends)]
    angle = arrow.angle[i % len(arrow.angle)]
    kind = arrow.type[i % len(arrow.type)]
    w_cm, h_cm = vp_cm
    length = _fmin2(
        arrow.length.inches(i, w_cm, h_cm), arrow.length.inches(i, h_cm, w_cm)
    )
    heads = []
    for at, (a, b) in (("first", (0, 1)), ("last", (len(x) - 1, len(x) - 2))):
        if (at == "first" and (ends == 2 or not start)) or (
            at == "last" and (ends == 1 or not end)
        ):
            continue
        verts = calc_arrow(
            dev.from_x(x[a]),
            dev.from_y(y[a]),
            dev.from_x(x[b]),
            dev.from_y(y[b]),
            angle,
            length,
        )
        heads.append(([(dev.to_x(vx), dev.to_y(vy)) for vx, vy in verts], kind))
    return heads


def _styled(artist, coll):
    """``coll`` (in display units) drawn as ``artist`` is clipped."""
    coll.set_figure(artist.get_figure(root=False))
    coll.set_clip_on(artist.get_clip_on())
    coll.set_clip_box(artist.get_clip_box())
    coll.set_clip_path(artist.get_clip_path())
    return coll


def _draw_lines(artist, renderer, lines, gp: LineGp) -> None:
    """Polylines in display units, line ``k`` of ``lines`` (index, points)
    in gpar element ``index``."""
    if not lines:
        return
    from ...plot._util import CAPSTYLE, JOINSTYLE

    styles = [gp.at(i) for i, _ in lines]
    coll = LineCollection(
        [pts for _, pts in lines],
        colors=[s[0] for s in styles],
        linewidths=[s[2] for s in styles],
        linestyles=[s[3] for s in styles],
        capstyle=CAPSTYLE[gp.lineend],
        joinstyle=JOINSTYLE[gp.linejoin],
        transform=IdentityTransform(),
    )
    _styled(artist, coll).draw(renderer)


def _draw_heads(artist, renderer, heads, gp: LineGp) -> None:
    """Arrow heads (index, vertices, type) in display units: an open head
    a polyline, a closed one a polygon in its line's fill (grid.c
    ``drawArrow``)."""
    from ...plot._util import CAPSTYLE, JOINSTYLE

    open_ = [(i, v) for i, v, kind in heads if kind == 1]
    _draw_lines(artist, renderer, open_, gp)
    closed = [(i, v) for i, v, kind in heads if kind == 2]
    if closed:
        styles = [gp.at(i) for i, _ in closed]
        coll = PolyCollection(
            [v for _, v in closed],
            closed=True,
            edgecolors=[s[0] for s in styles],
            facecolors=[s[1] for s in styles],
            linewidths=[s[2] for s in styles],
            linestyles=[s[3] for s in styles],
            capstyle=CAPSTYLE[gp.lineend],
            joinstyle=JOINSTYLE[gp.linejoin],
            transform=IdentityTransform(),
        )
        _styled(artist, coll).draw(renderer)


def _display(ax, xy) -> np.ndarray:
    """Data points as display points; on polar axes the line between them
    in a hundred steps, as matplotlib draws it."""
    xy = np.asarray(xy, dtype=float)
    if getattr(ax, "name", None) == "polar":
        from matplotlib.path import Path

        xy = Path(xy).interpolated(100).vertices
    return ax.transData.transform(xy)


def _viewport_cm(ax, dev: Device):
    return (ax.bbox.width * dev.ipr_x * 2.54, ax.bbox.height * dev.ipr_y * 2.54)


class GridArrows(Artist):
    """grid's arrow heads on lines given in data coordinates, computed
    when drawn: each line's ``(index, points, start, end)``, ``start`` and
    ``end`` whether a head may sit there (grid breaks a polyline at a
    missing value and draws no head at the break). ``heads`` holds the
    last drawn heads' ``(index, vertices, type)`` in display units."""

    def __init__(self, lines, arrow, gp: LineGp):
        super().__init__()
        self._lines = lines
        self._arrow = arrow
        self._gp = gp
        self.heads: list = []

    def draw(self, renderer):
        if not self.get_visible() or not self._lines:
            return
        ax = self.axes
        dev = figure_device(self.get_figure(root=True))
        vp = _viewport_cm(ax, dev)
        heads = []
        for i, xy, start, end in self._lines:
            pts = _display(ax, xy)
            for verts, kind in arrow_heads(
                pts[:, 0], pts[:, 1], self._arrow, i, start, end, dev, vp
            ):
                heads.append((i, verts, kind))
        self.heads = heads
        _draw_heads(self, renderer, heads, self._gp)
        self.stale = False


class GridCurves(Artist):
    """grid's ``curveGrob`` from data ``(x1, y1)`` to ``(x2, y2)``, computed
    when drawn in inches of the panel (``calcCurveGrob``): straight
    segments, or X-splines through the control points
    (``GEXspline``) with ``arrow``'s heads on their trimmed ends.
    ``lines`` and ``heads`` hold the last drawn curves' ``(index,
    points)`` and heads' ``(index, vertices, type)`` in display units."""

    def __init__(self, x1, y1, x2, y2, gp: LineGp, *, arrow=None, **curve):
        super().__init__()
        self._ends = [np.asarray(v, dtype=float) for v in (x1, y1, x2, y2)]
        self._gp = gp
        self._arrow = arrow
        self._curve = curve
        self.lines: list = []
        self.heads: list = []

    def draw(self, renderer):
        if not self.get_visible() or len(self._ends[0]) == 0:
            return
        ax = self.axes
        dev = figure_device(self.get_figure(root=True))
        vp = _viewport_cm(ax, dev)
        x0, y0 = ax.bbox.x0, ax.bbox.y0
        p1 = ax.transData.transform(np.column_stack(self._ends[:2]))
        p2 = ax.transData.transform(np.column_stack(self._ends[2:]))
        x0_in, y0_in = x0 * dev.ipr_x, y0 * dev.ipr_y
        ix1 = (p1[:, 0] - x0) * dev.ipr_x
        iy1 = (p1[:, 1] - y0) * dev.ipr_y
        ix2 = (p2[:, 0] - x0) * dev.ipr_x
        iy2 = (p2[:, 1] - y0) * dev.ipr_y
        pieces = calc_curve(ix1, iy1, ix2, iy2, **self._curve)
        lines, heads = [], []
        if len(pieces.straight):
            i = pieces.straight
            sx = dev.to_x_vec(np.column_stack([ix1[i], ix2[i]]) + x0_in)
            sy = dev.to_y_vec(np.column_stack([iy1[i], iy2[i]]) + y0_in)
            lines += [(j, np.column_stack([sx[j], sy[j]])) for j in range(len(i))]
        if len(pieces.index):
            px, py, counts = grid_xsplines(
                dev.to_x_vec(pieces.x + x0_in),
                dev.to_y_vec(pieces.y + y0_in),
                pieces.shape,
                open_=True,
                rep_ends=True,
                dev=dev,
            )
            pts = np.split(np.column_stack([px, py]), np.cumsum(counts)[:-1])
            lines += [(j, v) for j, v in enumerate(pts) if len(v) >= 2]
        if self._arrow is not None:
            for j, v in lines:
                for verts, kind in arrow_heads(
                    v[:, 0], v[:, 1], self._arrow, j, True, True, dev, vp
                ):
                    heads.append((j, verts, kind))
        self.lines, self.heads = lines, heads
        _draw_lines(self, renderer, lines, self._gp)
        _draw_heads(self, renderer, heads, self._gp)
        self.stale = False

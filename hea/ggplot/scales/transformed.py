"""Axis transformations — ``Trans`` objects + ``scale_x/y_*`` factories.

A ``Trans`` describes the data ↔ display mapping for a non-linear axis,
as scales' ``new_transform`` does (scales 1.4.0, R/transform.R and
R/transform-numeric.R). ggplot2's pipeline applies the transform to *data*
before any stat runs — so binning, smoothing, etc. operate on transformed
values and produce visibly different output than running them on raw data.
We mirror that: :meth:`Trans.transform` is invoked in the build pipeline
(build.py) right after aesthetics resolve and before ``stat.compute_layer``.

The axis itself stays linear at the matplotlib level (data is already
transformed). Breaks are found in data space by the transform's
:meth:`~Trans.breaks` (``extended_breaks()``, or ``breaks_log()`` for the
log transforms), placed at their transformed positions and labelled by
:meth:`~Trans.format` (``format_format()``), as ggplot2's
``ScaleContinuous$get_breaks`` and ``get_labels`` do.

:meth:`~Trans.matplotlib_scale` names the matplotlib scale
``coord_trans`` puts on an axis; a scale's own transform leaves the axis
linear, since the data is already transformed.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass

import numpy as np

from ..._libm import libm_tanh
from ..._rmath1 import r_asin, r_asinh, r_exp, r_expm1, r_log1p, r_sin, r_sinh
from ..._rpow import _r_pow_scalar
from ...R.vector import _seq_by, _seq_colon, _seq_default_length_out
from ._breaks import extended_breaks
from .scale import format_breaks


@dataclass
class Trans:
    """Base — identity by default. Subclasses override :meth:`transform`,
    :meth:`inverse`, ``domain`` (the data-space interval the transform is
    defined on) and, for the log transforms, :meth:`breaks`."""

    name: str = "identity"
    domain: tuple = (-math.inf, math.inf)

    def transform(self, x):
        """Map raw values to transformed (display) space. Identity by default."""
        return np.asarray(x, dtype=float)

    def inverse(self, x):
        """Map transformed values back to raw space."""
        return np.asarray(x, dtype=float)

    def breaks(self, x, n=5) -> np.ndarray:
        """Default breaks of the data-space values ``x``: scales'
        ``extended_breaks()``, about ``n`` of them."""
        return _extended_breaks(x, n)

    def format(self, x) -> list:
        """Default labels of the data-space breaks ``x``: scales'
        ``format_format()``, their names when they have them."""
        from .breaks import names_of

        names = names_of(x)
        if names is not None:
            return list(names)
        return format_breaks(x)

    def coerce(self, x) -> np.ndarray:
        """Data-space values a user gave (breaks, limits, the results of
        their functions) as the transform's input numbers."""
        return np.asarray(x, dtype=float)

    def data(self, x):
        """Data-space values as a user's function receives them (R's
        objects of the scale's class): the numbers themselves."""
        return np.asarray(x, dtype=float)

    def minor_breaks(self, b, limits, n: int):
        """``new_transform``'s default minor breaks: scales'
        ``regular_minor_breaks()``, in transformed space."""
        return _regular_minor_breaks(b, limits, n)

    def matplotlib_scale(self):
        """No matplotlib scale name: the data is pre-transformed, so the
        axis stays linear. Present for callers that inspect it."""
        return


class IdentityTrans(Trans):
    def __init__(self):
        super().__init__(name="identity")


class _LogTrans(Trans):
    """scales' ``transform_log(base)``: ``log(x, base)`` (libm ``log10`` or
    ``log2``), the inverse ``base^x``, ``breaks_log(base = base)`` and the
    domain ``[1e-100, Inf)``."""

    base: float = 10.0

    def transform(self, x):
        """``log(x, base)``: R's ``logbase`` (arithmetic.c), libm ``log10``
        or ``log2`` for those bases and ``R_log(x) / R_log(base)`` for any
        other, ``-Inf`` at 0 and ``NaN`` below it, with R's "NaNs produced"
        warning; a NaN or NA passes through."""
        arr = np.asarray(x, dtype=float)
        if self.base == 10.0:
            log = np.log10
        elif self.base == 2.0:
            log = np.log2
        else:

            def log(v):
                return np.log(v) / math.log(self.base)

        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(arr > 0, log(arr), np.where(arr == 0, -np.inf, np.nan))
        _nans_produced(arr, out)
        return np.where(np.isnan(arr), arr, out)

    def inverse(self, x):
        """``base^x``: R's ``R_POW`` of each exponent."""
        from ..._rpow import _rpow_ew

        with np.errstate(over="ignore"):
            return _rpow_ew(self.base, np.asarray(x, dtype=float))

    def breaks(self, x, n=5) -> np.ndarray:
        """scales' ``breaks_log(base = base)``, about ``n`` breaks."""
        return _breaks_log(x, n=n, base=self.base)


class Log10Trans(_LogTrans):
    base = 10.0

    def __init__(self):
        super().__init__(name="log-10", domain=(1e-100, math.inf))

    def matplotlib_scale(self):
        return ("log", {"base": 10})


class Log2Trans(_LogTrans):
    base = 2.0

    def __init__(self):
        super().__init__(name="log-2", domain=(1e-100, math.inf))

    def matplotlib_scale(self):
        return ("log", {"base": 2})


class SqrtTrans(Trans):
    """scales' ``transform_sqrt``: the inverse ``ifelse(x < 0, NA, x^2)``,
    the domain ``[0, Inf)``."""

    def __init__(self):
        super().__init__(name="sqrt", domain=(0.0, math.inf))

    def transform(self, x):
        """R's ``sqrt`` (``math1``): libm ``sqrt``, ``NaN`` below 0 with
        "NaNs produced"; a NaN or NA passes through."""
        arr = np.asarray(x, dtype=float)
        with np.errstate(invalid="ignore"):
            out = np.sqrt(arr)
        _nans_produced(arr, out)
        return np.where(np.isnan(arr), arr, out)

    def inverse(self, x):
        arr = np.asarray(x, dtype=float)
        return np.where(arr < 0, np.nan, arr * arr)

    def matplotlib_scale(self):
        forward = lambda x: np.sqrt(np.maximum(x, 0))
        inverse = lambda x: x**2
        return ("function", {"functions": (forward, inverse)})


class ReverseTrans(Trans):
    """scales' ``transform_reverse``: ``-x`` both ways, so the data, its
    stats and the axis are in negated space and the labels those of the
    breaks found in data space."""

    def __init__(self):
        super().__init__(name="reverse")

    def transform(self, x):
        return -np.asarray(x, dtype=float)

    def inverse(self, x):
        return -np.asarray(x, dtype=float)

    def minor_breaks(self, b, limits, n: int):
        """``transform_reverse``'s ``regular_minor_breaks(reverse = TRUE)``."""
        return _regular_minor_breaks(b, limits, n, reverse=True)


class _FunTrans(Trans):
    """A scales transform given by its functions (``new_transform``):
    each a vectorised map of doubles, R's "NaNs produced" warned when a
    number becomes NaN."""

    def __init__(self, name, transform, inverse, domain=(-math.inf, math.inf)):
        super().__init__(name=name, domain=domain)
        self._transform = transform
        self._inverse = inverse

    def transform(self, x):
        arr = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            out = np.asarray(self._transform(arr), dtype=float)
        _nans_produced(arr, out)
        return out

    def inverse(self, x):
        arr = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            out = np.asarray(self._inverse(arr), dtype=float)
        _nans_produced(arr, out)
        return out


def _format_num(x: float) -> str:
    """R's ``format(x)`` of one double."""
    from ..._rformat import r_format_num

    return r_format_num(np.array([float(x)]), trim=True)[0]


def transform_asn() -> Trans:
    """scales' ``transform_asn``: the arc-sine square root, on [0, 1]."""
    return _FunTrans(
        "asn",
        lambda x: 2 * r_asin(np.sqrt(x)),
        lambda x: r_sin(x / 2) ** 2,
        domain=(0.0, 1.0),
    )


def transform_atanh() -> Trans:
    """scales' ``transform_atanh``: Fisher's z, on [-1, 1]."""
    return _FunTrans("atanh", np.arctanh, libm_tanh, domain=(-1.0, 1.0))


def transform_asinh() -> Trans:
    """scales' ``transform_asinh``: the inverse hyperbolic sine."""
    return _FunTrans("asinh", np.arcsinh, np.sinh)


def transform_boxcox(p: float, offset: float = 0) -> Trans:
    """scales' ``transform_boxcox(p, offset)``: ``log(x + offset)`` at
    ``p`` near 0, otherwise ``((x + offset)^p - 1) / p``, for values above
    ``-offset``."""
    from ..._rpow import _rpow

    if abs(p) < 1e-07:

        def fwd(x):
            return np.log(x + offset)

        def inv(x):
            return r_exp(x) - offset

    else:

        def fwd(x):
            return (_rpow(x + offset, p) - 1) / p

        def inv(x):
            return _rpow(x * p + 1, 1 / p) - offset

    def checked(x):
        if np.any((x + offset) < 0):
            raise ValueError(
                "`transform_boxcox()` must be given only positive values\n"
                "ℹ Consider using `transform_modulus()` instead?"
            )
        return fwd(x)

    return _FunTrans(f"pow-{_format_num(p)}", checked, inv, domain=(0.0, math.inf))


def transform_modulus(p: float, offset: float = 1) -> Trans:
    """scales' ``transform_modulus(p, offset)``: John and Draper's
    modulus transformation, Box-Cox of ``|x| + offset`` signed."""
    from ..._rpow import _rpow

    if abs(p) < 1e-07:

        def fwd(x):
            return np.sign(x) * np.log(np.abs(x) + offset)

        def inv(x):
            return np.sign(x) * (r_exp(np.abs(x)) - offset)

    else:

        def fwd(x):
            return np.sign(x) * (_rpow(np.abs(x) + offset, p) - 1) / p

        def inv(x):
            return np.sign(x) * (_rpow(np.abs(x) * p + 1, 1 / p) - offset)

    return _FunTrans(f"mt-pow-{_format_num(p)}", fwd, inv)


def _two_sided(x, pos, neg, f_at_0=0.0):
    """scales' ``trans_two_sided``."""
    out = np.full(x.shape, np.nan)
    present = ~np.isnan(x)
    gt = present & (x > 0)
    lt = present & (x < 0)
    out[gt] = pos(x[gt])
    out[lt] = neg(x[lt])
    out[present & (x == 0)] = f_at_0
    return out


def transform_yj(p: float) -> Trans:
    """scales' ``transform_yj(p)``: the Yeo-Johnson transformation."""
    from ..._rpow import _rpow

    eps = 1e-7
    if abs(p) < eps:
        trans_pos, inv_pos = r_log1p, r_expm1
    else:

        def trans_pos(x):
            return (_rpow(x + 1, p) - 1) / p

        def inv_pos(x):
            return _rpow(p * x + 1, 1 / p) - 1

    if abs(2 - p) < eps:

        def trans_neg(x):
            return -r_log1p(-x)

        def inv_neg(x):
            return 1 - r_exp(-x)

    else:

        def trans_neg(x):
            return -(_rpow(-x + 1, 2 - p) - 1) / (2 - p)

        def inv_neg(x):
            return 1 - _rpow(-(2 - p) * x + 1, 1 / (2 - p))

    return _FunTrans(
        f"yeo-johnson-{_format_num(p)}",
        lambda x: _two_sided(x, trans_pos, trans_neg),
        lambda x: _two_sided(x, inv_pos, inv_neg),
    )


def transform_exp(base: float = math.e) -> Trans:
    """scales' ``transform_exp(base)``: ``base^x``, the inverse
    ``log(x, base)``."""
    from ..._rpow import _rpow_ew

    return _FunTrans(
        f"power-{_format_num(base)}",
        lambda x: _rpow_ew(base, x),
        lambda x: np.log(x) / np.log(base),
    )


def transform_log(base: float = math.e) -> Trans:
    """scales' ``transform_log(base)``."""
    if base == 10:
        return Log10Trans()
    if base == 2:
        return Log2Trans()
    out = _LogTrans(name=f"log-{_format_num(base)}", domain=(1e-100, math.inf))
    out.base = float(base)
    return out


def transform_log1p() -> Trans:
    """scales' ``transform_log1p``: ``log(1 + x)``."""
    return _FunTrans(
        "log1p", np.log1p, np.expm1, domain=(-1 + np.finfo(float).eps, math.inf)
    )


def transform_pseudo_log(sigma: float = 1, base: float = math.e) -> Trans:
    """scales' ``transform_pseudo_log(sigma, base)``: a signed log,
    linear near 0."""
    return _FunTrans(
        "pseudo_log",
        lambda x: r_asinh(x / (2 * sigma)) / np.log(base),
        lambda x: 2 * sigma * r_sinh(x * np.log(base)),
    )


def transform_probability(distribution: str, *args) -> Trans:
    """scales' ``transform_probability(distribution)``: the quantile
    function ``q<distribution>``, the inverse ``p<distribution>``, on
    [0, 1]."""
    from ...R import distributions as dist

    qfun = getattr(dist, f"q{distribution}")
    pfun = getattr(dist, f"p{distribution}")
    return _FunTrans(
        f"prob-{distribution}",
        lambda x: np.asarray(qfun(x, *args), dtype=float),
        lambda x: np.asarray(pfun(x, *args), dtype=float),
        domain=(0.0, 1.0),
    )


def transform_logit() -> Trans:
    """scales' ``transform_logit``: ``transform_probability("logis")``."""
    return transform_probability("logis")


def transform_probit() -> Trans:
    """scales' ``transform_probit``: ``transform_probability("norm")``."""
    return transform_probability("norm")


def transform_reciprocal() -> Trans:
    """scales' ``transform_reciprocal``: ``1 / x`` both ways."""
    return _FunTrans("reciprocal", lambda x: 1 / x, lambda x: 1 / x)


def transform_identity() -> Trans:
    return IdentityTrans()


def transform_log10() -> Trans:
    return Log10Trans()


def transform_log2() -> Trans:
    return Log2Trans()


def transform_sqrt() -> Trans:
    return SqrtTrans()


def transform_reverse() -> Trans:
    return ReverseTrans()


_TRANSFORMS = {
    "asn": transform_asn,
    "atanh": transform_atanh,
    "asinh": transform_asinh,
    "exp": transform_exp,
    "identity": transform_identity,
    "log": transform_log,
    "log10": transform_log10,
    "log2": transform_log2,
    "log1p": transform_log1p,
    "pseudo_log": transform_pseudo_log,
    "logit": transform_logit,
    "probit": transform_probit,
    "reciprocal": transform_reciprocal,
    "reverse": transform_reverse,
    "sqrt": transform_sqrt,
}


def as_transform(x, arg: str = "transform") -> Trans:
    """scales' ``as.transform``: a transform as it is, a name the
    ``transform_<name>()`` transform."""
    if isinstance(x, Trans):
        return x
    if isinstance(x, (list, tuple)) and all(isinstance(v, str) for v in x) and x:
        if len(x) == 1:
            x = x[0]
        else:
            raise NotImplementedError("scales' transform_compose() is not ported")
    if not isinstance(x, str):
        raise TypeError(
            f"`{arg}` must be a character vector or transform object, not "
            f"{type(x).__name__}."
        )
    if x in ("date", "time", "hms"):
        from . import temporal

        return getattr(temporal, f"transform_{x}")()
    fun = _TRANSFORMS.get(x)
    if fun is None:
        raise ValueError(
            f"Could not find any function named `transform_{x}()` or `{x}_trans()`"
        )
    return fun()


def _regular_minor_breaks(b, limits, n: int, reverse: bool = False):
    """The function scales' ``regular_minor_breaks(reverse)`` returns:
    ``n - 1`` evenly spaced breaks (``seq(a, b, length.out = n + 1)``)
    between each pair of major breaks ``b`` (missing ones dropped), the
    majors extended by one step towards ``limits`` beyond them; none with
    fewer than two majors."""
    b = np.asarray(b, dtype=float)
    b = b[~np.isnan(b)]
    if b.size < 2:
        return None
    bd = float(b[1] - b[0])
    lo, hi = float(np.min(limits)), float(np.max(limits))
    b = list(b)
    if not reverse:
        if lo < min(b):
            b = [b[0] - bd, *b]
        if hi > max(b):
            b = [*b, b[-1] + bd]
    else:
        if hi > max(b):
            b = [b[0] - bd, *b]
        if lo < min(b):
            b = [*b, b[-1] + bd]
    out: list[float] = []
    for a, c in itertools.pairwise(b):
        out.extend(_seq_default_length_out(float(a), float(c), n + 1)[:-1].tolist())
    out.append(float(b[-1]))
    return np.array(out, dtype=float)


def _nans_produced(x: np.ndarray, out: np.ndarray) -> None:
    """R's math1/math2 warning: a NaN result from an input that was not."""
    if np.any(np.isnan(out) & ~np.isnan(x)):
        warnings.warn("NaNs produced", stacklevel=3)


def transform_column(trans: Trans, x) -> np.ndarray:
    """ggplot2's ``default_transform`` of one aesthetic's values: the
    transform, then ``check_transformation``'s warning when any value's
    finiteness changed (scale-.R:1002-1008, 1767-1778)."""
    arr = np.asarray(x, dtype=float)
    new = np.asarray(trans.transform(arr), dtype=float)
    if np.any(np.isfinite(arr) != np.isfinite(new)):
        warnings.warn(
            f"{trans.name} transformation introduced infinite values.", stacklevel=2
        )
    return new


def _extended_breaks(x, n: int = 5) -> np.ndarray:
    """scales' ``extended_breaks(n)(x)``: ``labeling::extended`` over the
    range of the finite values of ``x``; no breaks when there are none."""
    xs = np.asarray(x, dtype=float)
    xs = xs[np.isfinite(xs)]
    if xs.size == 0:
        return np.array([], dtype=float)
    return np.asarray(
        extended_breaks(float(xs.min()), float(xs.max()), m=n), dtype=float
    )


def _relevant(breaks: np.ndarray, lo: float, hi: float) -> int:
    return int(np.count_nonzero((lo <= breaks) & (breaks <= hi)))


def _breaks_log(x, n: int = 5, base: float = 10.0) -> np.ndarray:
    """scales' ``breaks_log(n, base)(x)`` (R/breaks-log.R): integer powers
    of ``base`` at the widest step leaving at least ``n - 2`` inside the
    range, else :func:`_log_sub_breaks`."""
    xs = np.asarray(x, dtype=float)
    xs = xs[~np.isnan(xs)]
    if xs.size == 0 or not np.isfinite(xs).all():
        return np.array([], dtype=float)
    rng = (_log_base(float(xs.min()), base), _log_base(float(xs.max()), base))
    lo, hi = math.floor(rng[0]), math.ceil(rng[1])
    if hi == lo:
        return np.array([_r_pow_scalar(base, float(lo))])
    b_lo, b_hi = _r_pow_scalar(base, rng[0]), _r_pow_scalar(base, rng[1])
    by = math.floor((hi - lo) / n) + 1.0
    while True:
        breaks = np.array(
            [_r_pow_scalar(base, float(k)) for k in _seq_by(float(lo), float(hi), by)]
        )
        if _relevant(breaks, b_lo, b_hi) >= n - 2:
            return breaks
        if by <= 1:
            break
        by -= 1
    return _log_sub_breaks(rng, n=n, base=base)


def _r_log1(x: float) -> float:
    """arithmetic.c's ``R_log``: libm ``log``, ``-Inf`` at 0, NaN below."""
    if x > 0:
        return math.log(x)
    return -math.inf if x == 0 else math.nan


def _log_base(x: float, base: float) -> float:
    """R's ``log(x, base)`` (arithmetic.h ``logbase``): libm ``log10`` or
    ``log2`` for those bases, ``R_log(x) / R_log(base)`` for any other."""
    from ..._libm import c_div

    if base == 10.0 or base == 2.0:
        if x > 0:
            return math.log10(x) if base == 10.0 else math.log2(x)
        return math.nan if (x < 0 or math.isnan(x)) else -math.inf
    return c_div(_r_log1(x), _r_log1(base))


def _log_sub_breaks(rng, n: int = 5, base: float = 10.0) -> np.ndarray:
    """scales' ``log_sub_breaks``: multiples ``steps * base^k`` of the
    powers, adding to ``steps`` the integer in ``(1, base)`` farthest in log
    distance from those already chosen until ``n - 2`` breaks fall inside
    the range, keeping one break beyond each end; ``extended_breaks`` of
    the range when no choice of steps gets there."""
    lo, hi = float(math.floor(rng[0])), float(math.ceil(rng[1]))
    powers = [_r_pow_scalar(base, float(k)) for k in _seq_colon(lo, hi)]
    if base <= 2:
        return np.array(powers)
    b_lo, b_hi = _r_pow_scalar(base, rng[0]), _r_pow_scalar(base, rng[1])
    steps = [1.0]

    def delta(c: float) -> float:
        v = np.sort(np.array([c, *steps, base]))
        return float(np.min(np.diff([_log_base(float(t), base) for t in v])))

    candidate = [float(c) for c in range(1, int(base) + 1) if 1 < c < base]
    breaks = np.array([], dtype=float)
    while candidate:
        scores = [delta(c) for c in candidate]
        best = int(np.argmax(scores))
        steps.append(candidate.pop(best))
        breaks = np.array([p * s for s in steps for p in powers])
        if _relevant(breaks, b_lo, b_hi) >= n - 2:
            break
    if _relevant(breaks, b_lo, b_hi) >= n - 2:
        breaks = np.sort(breaks)
        inside_lo = np.flatnonzero(b_lo <= breaks)
        inside_hi = np.flatnonzero(breaks <= b_hi)
        lower = max(int(inside_lo.min()) - 1, 0)
        upper = min(int(inside_hi.max()) + 1, breaks.size - 1)
        return breaks[lower : upper + 1]
    return _extended_breaks([b_lo, b_hi], n=n)


def scale_x_log10(*args, **kwargs):
    """ggplot2's ``scale_x_log10``: ``scale_x_continuous(..., transform =
    transform_log10())``."""
    from .continuous import scale_x_continuous

    return scale_x_continuous(*args, **kwargs, transform=transform_log10())


def scale_y_log10(*args, **kwargs):
    """ggplot2's ``scale_y_log10``: ``scale_y_continuous(..., transform =
    transform_log10())``."""
    from .continuous import scale_y_continuous

    return scale_y_continuous(*args, **kwargs, transform=transform_log10())


def scale_x_log2(*args, **kwargs):
    """``scale_x_continuous(..., transform = transform_log2())``."""
    from .continuous import scale_x_continuous

    return scale_x_continuous(*args, **kwargs, transform=transform_log2())


def scale_y_log2(*args, **kwargs):
    """``scale_y_continuous(..., transform = transform_log2())``."""
    from .continuous import scale_y_continuous

    return scale_y_continuous(*args, **kwargs, transform=transform_log2())


def scale_x_sqrt(*args, **kwargs):
    """ggplot2's ``scale_x_sqrt``: ``scale_x_continuous(..., transform =
    transform_sqrt())``."""
    from .continuous import scale_x_continuous

    return scale_x_continuous(*args, **kwargs, transform=transform_sqrt())


def scale_y_sqrt(*args, **kwargs):
    """ggplot2's ``scale_y_sqrt``: ``scale_y_continuous(..., transform =
    transform_sqrt())``."""
    from .continuous import scale_y_continuous

    return scale_y_continuous(*args, **kwargs, transform=transform_sqrt())


def scale_x_reverse(*args, **kwargs):
    """ggplot2's ``scale_x_reverse``: ``scale_x_continuous(..., transform =
    transform_reverse())``."""
    from .continuous import scale_x_continuous

    return scale_x_continuous(*args, **kwargs, transform=transform_reverse())


def scale_y_reverse(*args, **kwargs):
    """ggplot2's ``scale_y_reverse``: ``scale_y_continuous(..., transform =
    transform_reverse())``."""
    from .continuous import scale_y_continuous

    return scale_y_continuous(*args, **kwargs, transform=transform_reverse())

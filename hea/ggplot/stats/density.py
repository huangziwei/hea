"""``stat_density()`` — ggplot2's ``StatDensity`` and ``compute_density``
(stat-density.R): stats' ``density`` of each group's x (or y, flipped)
over the scale's ``dimension()``, or the group's range with ``trim``.

The weights are normalised to sum to 1 and the bandwidth chosen before the
estimate (``precompute_bw``), so the rule never sees them. With finite
``bounds``, points outside are dropped (with a warning), the estimate runs
on a range widened by its width on each bounded side with ``n`` times one
more point per bound, and the tails beyond each bound are reflected back
inside it (``reflect_density``). The columns are ggplot2's ``density``,
``scaled`` and ``ndensity`` (over the largest), ``count`` (times the
points) and ``wdensity`` (times the weights' sum), and ``n``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl

from ..._rsum import r_sum
from ...R.kernel_density import bw_bcv, bw_nrd, bw_nrd0, bw_SJ, bw_ucv, density
from ...R.vector import _seq_default_length_out, approxfun
from .._util import (
    arg_match0,
    flip_data,
    has_flipped_aes,
    obj_type_friendly,
    to_lower_ascii,
    to_numeric_aes,
)
from .stat import Stat

_BW_RULES = ("nrd0", "nrd", "ucv", "bcv", "sj", "sj-ste", "sj-dpi")


@dataclass
class StatDensity(Stat):
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)  # stat-density.R
    required_aes: ClassVar[tuple[str, ...]] = ("x|y",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {
        "x": "density",
        "y": "density",
    }  # stat-density.R:9
    default_aes_constant: ClassVar[tuple[str, ...]] = ("fill", "weight")
    bw: object = "nrd0"
    adjust: float = 1.0
    kernel: str = "gaussian"
    n: int = 512
    trim: bool = False
    bounds: tuple[float, float] = (-math.inf, math.inf)
    orientation: str | None = None

    def setup_params(self, data, params, panel_vars=()):
        """``StatDensity$setup_params``: the orientation (x the main axis
        unless only y is given or ``orientation = "y"``), and x or y
        required."""
        params = dict(params)
        params["flipped_aes"] = bool(
            has_flipped_aes(
                data,
                {**params, "orientation": self.orientation},
                main_is_orthogonal=False,
                main_is_continuous=True,
            )
        )
        has_x = "x" in data.columns or params.get("x") is not None
        has_y = "y" in data.columns or params.get("y") is not None
        if not has_x and not has_y:
            raise ValueError("`stat_density()` requires an x or y aesthetic.")
        return params

    def compute_group(self, data, params):
        if "flipped_aes" not in params:
            params = self.setup_params(data, params)
        flipped = params["flipped_aes"]
        data = flip_data(data, flipped)
        x = to_numeric_aes(data["x"])
        if self.trim:
            fin = x[~np.isnan(x)]
            rng = (float(fin.min()), float(fin.max()))
        else:
            scale = (params.get("scales") or {}).get("y" if flipped else "x")
            rng = tuple(float(v) for v in scale.dimension())
        w = to_numeric_aes(data["weight"]) if "weight" in data.columns else None
        out = compute_density(
            x,
            w,
            rng[0],
            rng[1],
            bw=self.bw,
            adjust=self.adjust,
            kernel=self.kernel,
            n=self.n,
            bounds=self.bounds,
        )
        out = out.with_columns(flipped_aes=pl.lit(flipped))
        return flip_data(out, flipped)


def compute_density(
    x,
    w,
    from_: float,
    to: float,
    bw="nrd0",
    adjust=1.0,
    kernel="gaussian",
    n=512,
    bounds=(-math.inf, math.inf),
) -> pl.DataFrame:
    """ggplot2's ``compute_density``: ``density(x, weights, bw, adjust,
    kernel, n, from, to)`` with the weights summing to 1 (``1/n`` each by
    default) and the bandwidth precomputed; with finite ``bounds``, over
    the widened range and reflected. Fewer than two points give one row of
    NA, with a warning."""
    x = np.asarray(x, dtype=float)
    nx = w_sum = x.size
    if w is None:
        w = np.full(nx, 1 / nx) if nx else np.zeros(0)
    else:
        w = np.asarray(w, dtype=float)
        w_sum = r_sum(w)
        w = w / w_sum
    x, w, inside_sum = _fit_data_to_bounds(bounds, x, w)
    w_sum = inside_sum * w_sum
    nx = x.size
    if nx < 2:
        warnings.warn(
            "Groups with fewer than two data points have been dropped.",
            UserWarning,
            stacklevel=2,
        )
        na = [float("nan")]
        return pl.DataFrame(
            {
                "x": na,
                "density": na,
                "scaled": na,
                "ndensity": na,
                "count": na,
                "wdensity": na,
                "n": pl.Series([None], dtype=pl.Int32),
            }
        )
    bw = _precompute_bw(x, bw)
    if any(math.isfinite(b) for b in bounds):
        bounds = sorted(bounds)
        lo, hi = min(from_, to), max(from_, to)
        width = hi - lo
        lo = lo - width * float(math.isfinite(bounds[0]))
        hi = hi + width * float(math.isfinite(bounds[1]))
        n = n * (sum(math.isfinite(b) for b in bounds) + 1)
        d = density(
            x, weights=w, bw=bw, adjust=adjust, kernel=kernel, n=n, from_=lo, to=hi
        )
        xs, ys = _reflect_density(d.x, d.y, bounds, lo, hi)
    else:
        d = density(
            x, weights=w, bw=bw, adjust=adjust, kernel=kernel, n=n, from_=from_, to=to
        )
        xs, ys = d.x, d.y
    top = float(np.nanmax(ys)) if np.any(~np.isnan(ys)) else -math.inf
    return pl.DataFrame(
        {
            "x": xs,
            "density": ys,
            "scaled": ys / top,
            "ndensity": ys / top,
            "count": ys * nx,
            "wdensity": ys * w_sum,
            "n": pl.Series([nx] * len(xs), dtype=pl.Int32),
        }
    )


def _fit_data_to_bounds(bounds, x: np.ndarray, w: np.ndarray):
    """``fit_data_to_bounds``: the points within ``bounds`` (inclusive);
    when any fall outside, a warning, and the rest's weights rescaled to
    sum to 1 (unless they sum to 0), their sum returned with them."""
    inside = (bounds[0] <= x) & (x <= bounds[1])
    w_sum = 1.0
    if not inside.all():
        warnings.warn(
            "Some data points are outside of `bounds`. Removing them.",
            UserWarning,
            stacklevel=3,
        )
        x = x[inside]
        w = w[inside]
        w_sum = r_sum(w)
        if w_sum > 0:
            w = w / w_sum
    return x, w, w_sum


def _reflect_density(dx, dy, bounds, from_: float, to: float):
    """``reflect_density``: the estimate as a linear function, zero beyond
    its ends, on as many equally spaced points (``seq``) between the bounds
    clipped to ``[from, to]``, plus its values at their reflections in each
    bound."""
    if not any(math.isfinite(b) for b in bounds):
        return dx, dy
    f = approxfun(dx, dy, method="linear", yleft=0, yright=0)
    left = max(from_, bounds[0])
    right = min(to, bounds[1])
    out_x = _seq_default_length_out(left, right, len(dx))
    left_reflection = f(bounds[0] + (bounds[0] - out_x))
    right_reflection = f(bounds[1] + (bounds[1] - out_x))
    return out_x, f(out_x) + left_reflection + right_reflection


def _precompute_bw(x: np.ndarray, bw="nrd0") -> float:
    """``precompute_bw``: a rule's bandwidth of ``x`` (the name matched
    exactly, case ignored), or the number given; either must be finite
    and positive."""
    if isinstance(bw, (list, tuple, np.ndarray)):
        bw = bw[0]
    if isinstance(bw, str):
        rule = arg_match0(to_lower_ascii(bw), _BW_RULES, "bw")
        if rule == "nrd0":
            bw = bw_nrd0(x)
        elif rule == "nrd":
            bw = bw_nrd(x)
        elif rule == "ucv":
            bw = bw_ucv(x)
        elif rule == "bcv":
            bw = bw_bcv(x)
        elif rule in ("sj", "sj-ste"):
            bw = bw_SJ(x, method="ste")
        else:
            bw = bw_SJ(x, method="dpi")
    numeric = isinstance(bw, (int, float, np.integer, np.floating)) and not isinstance(
        bw, (bool, np.bool_)
    )
    if not numeric or math.isnan(bw) or bw <= 0 or not math.isfinite(bw):
        raise ValueError(
            f"`bw` must be a finite, positive number, not {obj_type_friendly(bw)}."
        )
    return float(bw)


def stat_density(
    mapping=None,
    data=None,
    *,
    geom="area",
    position="stack",
    orientation=None,
    bw="nrd0",
    adjust=1,
    kernel="gaussian",
    n=512,
    trim=False,
    bounds=(-math.inf, math.inf),
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``stat_density``: the layer of :class:`StatDensity`,
    drawn as stacked areas by default."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=geom,
        stat="density",
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "orientation": orientation,
            "bw": bw,
            "adjust": adjust,
            "kernel": kernel,
            "n": n,
            "trim": trim,
            "bounds": bounds,
            **kwargs,
        },
    )

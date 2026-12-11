"""Continuous colour scales — viridis_c, gradient/2/n, distiller (brewer-cont).

A continuous-colour scale takes numeric data, normalises it to ``[0, 1]``
across the trained range, and runs the values through a palette function
to produce hex codes. The auto-default for a numeric ``colour``/``fill``
mapping is :func:`scale_color_gradient` (matching ggplot2's
``scale_color_continuous``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from .._util import _WAIVER, arg_match0, is_waiver
from ._palettes import (
    mid_rescaler,
    pal_binned,
    pal_brewer,
    pal_div_gradient,
    pal_gradient_n,
    pal_seq_gradient,
    pal_viridis,
)
from .scale import Scale


@dataclass
class ScaleContinuousColor(Scale):
    """ggplot2's ``ScaleContinuous`` for a non-position aesthetic: train
    the range of the finite values, then map each value through
    ``palette(rescaler(oob(x, limits), from = limits))``, ``na_value``
    where that is missing. ``limits`` are in transformed space."""

    palette: Any = None  # callable: array of values in [0, 1] -> list
    # ``rescaler(x, to, from_)``, scales' ``rescale`` when None
    rescaler: Any = None
    # R's ``na.value``: ``"grey50"`` for colour, NA (None) otherwise
    na_value: Any = None
    # the scale's transformation (``transform_identity()`` when None): its
    # values are the transformed data, its breaks and labels the
    # transform's
    transform: Any = None
    # ``oob(x, range)``, scales' ``censor`` when None
    oob: Any = None
    n_breaks: int | None = None
    minor_breaks: Any = _WAIVER
    # the palette ``ScalesList$set_palettes`` falls back on when ``palette``
    # is None and the theme gives none
    fallback_palette: Any = None
    position: str = "left"
    range_: list | None = field(default=None, init=False, repr=False)

    def get_transformation(self):
        from .transformed import IdentityTrans

        return self.transform if self.transform is not None else IdentityTrans()

    def train(self, data) -> None:
        """``ScaleContinuous$train``: scales' ``train_continuous`` of the
        values into the trained range."""
        from .continuous import train_continuous

        if data is None or len(data) == 0:
            return
        self.range_ = train_continuous(data, self.range_)

    def is_empty(self) -> bool:
        """``ScaleContinuous$is_empty``: untrained, and limits neither a
        function nor all finite."""
        if self.range_ is not None or callable(self.limits):
            return False
        if self.limits is None:
            return True
        return not all(v is not None and np.isfinite(float(v)) for v in self.limits)

    def get_limits(self) -> tuple[float, float]:
        """``ScaleContinuous$get_limits``: ``c(0, 1)`` for an empty scale,
        else the trained range, ``limits(range)`` (in data space) for a
        function, or the given limits with a missing end taken from the
        range."""
        if self.is_empty():
            return (0.0, 1.0)
        rng = self.range_
        if self.limits is None:
            return (float(rng[0]), float(rng[1]))
        if callable(self.limits):
            from .continuous import _as_data

            tr = self.get_transformation()
            data = _as_data(
                self.limits,
                tr,
                tr.inverse(np.asarray([] if rng is None else rng, dtype=float)),
            )
            lo, hi = tr.transform(tr.coerce(self.limits(tuple(data))))
            return (float(lo), float(hi))
        out = []
        for i, v in enumerate(self.limits):
            missing = v is None or (isinstance(v, float) and np.isnan(v))
            if missing:
                out.append(np.nan if rng is None else float(rng[i]))
            else:
                out.append(float(v))
        return (out[0], out[1])

    def get_breaks(self, limits=None):
        """``ScaleContinuous$get_breaks``: none for an empty scale; the
        limits squished into the transform's domain, the lower one alone
        at a zero range; else the transform's breaks of the limits in data
        space (a waiver), ``breaks(limits)`` for a function (``n.breaks``
        of them when it takes ``n``), or the given breaks, transformed
        (their names kept)."""
        import warnings

        from .breaks import names_of, with_names
        from .continuous import _as_data, _support_nbreaks, _zero_range

        if self.is_empty():
            return np.array([], dtype=float)
        tr = self.get_transformation()
        breaks = tr.breaks if is_waiver(self.breaks) else self.breaks
        if breaks is None:
            return None
        if limits is None:
            limits = self.get_limits()
        lo, hi = float(limits[0]), float(limits[1])
        with np.errstate(all="ignore"):
            dom = np.sort(np.asarray(tr.transform(np.array(tr.domain, dtype=float))))
        dom = dom[~np.isnan(dom)]
        if dom.size == 2 and not _zero_range(float(dom[0]), float(dom[1])):
            lo, hi = (
                min(max(v, float(dom[0])), float(dom[1])) if np.isfinite(v) else v
                for v in (lo, hi)
            )
        if _zero_range(lo, hi):
            return np.array([lo])
        if callable(breaks):
            data_limits = tuple(_as_data(breaks, tr, tr.inverse(np.array([lo, hi]))))
            if self.n_breaks is not None and _support_nbreaks(breaks):
                breaks = breaks(data_limits, n=self.n_breaks)
            else:
                breaks = breaks(data_limits)
                if self.n_breaks is not None:
                    from .._util import user_stacklevel

                    warnings.warn(
                        "Ignoring `n.breaks`. Use a <transform> object or "
                        "`breaks` function that supports setting number of "
                        "breaks",
                        UserWarning,
                        stacklevel=user_stacklevel(),
                    )
        else:
            breaks = [np.nan if b is None else b for b in breaks]
        names = names_of(breaks)
        with np.errstate(all="ignore"):
            out = np.asarray(tr.transform(tr.coerce(breaks)), dtype=float)
        return with_names(out, names)

    def get_labels(self, breaks):
        """``ScaleContinuous$get_labels``: the breaks back in data space,
        then the transform's ``format`` of them (R's ``format``, their
        names when they have them) by default, ``labels(breaks)`` of them
        as data for a function, else the given labels."""
        from .breaks import names_of, with_names
        from .continuous import _is_na_scalar

        if breaks is None or self.labels is None:
            return None
        if _is_na_scalar(self.labels):
            raise ValueError("Invalid `labels` specification. Use `NULL`, not `NA`.")
        tr = self.get_transformation()
        values = with_names(
            np.asarray(tr.inverse(np.asarray(breaks, dtype=float)), dtype=float),
            names_of(breaks),
        )
        if is_waiver(self.labels):
            labels = tr.format(values)
        elif callable(self.labels):
            labels = list(self.labels(tr.data(values)))
        else:
            labels = list(self.labels)
        if len(labels) != len(breaks):
            raise ValueError("`breaks` and `labels` have different lengths.")
        return labels

    def _rescale(self, x: np.ndarray, limits) -> np.ndarray:
        """``self$rescale(self$oob(x, range = limits), limits)``:
        ``rescaler(x, from = limits)``, scales' ``censor`` and ``rescale``
        by default."""
        from .oob import oob_censor, rescale

        oob = self.oob if self.oob is not None else oob_censor
        x = np.asarray(oob(np.asarray(x, dtype=float), tuple(limits)), dtype=float)
        rescaler = self.rescaler if self.rescaler is not None else rescale
        return np.asarray(rescaler(x, from_=tuple(limits)), dtype=float)

    def map(self, data):
        """``ScaleContinuous$map``: the palette of the rescaled values,
        ``na_value`` where that is missing."""
        if self.palette is None:
            return data
        if isinstance(data, pl.Series):
            arr = data.cast(pl.Float64).fill_null(np.nan).to_numpy()
        else:
            arr = np.asarray(data, dtype=float)
        normalised = self._rescale(arr, self.get_limits())
        ok = ~np.isnan(normalised)
        out: list = [self.na_value] * len(normalised)
        if ok.any():
            mapped = self.palette(normalised[ok])
            for i, v in zip(np.flatnonzero(ok), mapped):
                missing = v is None or (isinstance(v, float) and np.isnan(v))
                out[i] = self.na_value if missing else v
        if isinstance(data, pl.Series):
            return pl.Series(name=data.name, values=out)
        return out


def _continuous_scale(aesthetics, **kwargs):
    from .continuous import continuous_scale

    return continuous_scale(aesthetics, **kwargs)


def scale_colour_gradient(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_gradient``: ``pal_seq_gradient(low, high)``;
    the other arguments are ``continuous_scale``'s."""
    return _continuous_scale(
        aesthetics,
        name=name,
        palette=pal_seq_gradient(low, high, space),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_fill_gradient(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="fill",
    **kwargs,
):
    """ggplot2's ``scale_fill_gradient``."""
    return scale_colour_gradient(
        name,
        low=low,
        high=high,
        space=space,
        na_value=na_value,
        guide=guide,
        aesthetics=aesthetics,
        **kwargs,
    )


def scale_colour_gradient2(
    name=_WAIVER,
    *,
    low="#832424",
    mid="white",
    high="#3A3A98",
    midpoint=0,
    space="Lab",
    na_value="grey50",
    transform="identity",
    guide="colourbar",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_gradient2``: ``pal_div_gradient(low, mid,
    high)`` with ``mid`` at ``midpoint`` (``mid_rescaler`` under
    ``transform``); ``low`` and ``high`` are ``muted("red")`` and
    ``muted("blue")``."""
    return _continuous_scale(
        aesthetics,
        name=name,
        palette=pal_div_gradient(low, mid, high, space),
        na_value=na_value,
        transform=transform,
        guide=guide,
        rescaler=mid_rescaler(midpoint, transform),
        **kwargs,
    )


def scale_fill_gradient2(
    name=_WAIVER,
    *,
    low="#832424",
    mid="white",
    high="#3A3A98",
    midpoint=0,
    space="Lab",
    na_value="grey50",
    transform="identity",
    guide="colourbar",
    aesthetics="fill",
    **kwargs,
):
    """ggplot2's ``scale_fill_gradient2``."""
    return scale_colour_gradient2(
        name,
        low=low,
        mid=mid,
        high=high,
        midpoint=midpoint,
        space=space,
        na_value=na_value,
        transform=transform,
        guide=guide,
        aesthetics=aesthetics,
        **kwargs,
    )


def scale_colour_gradientn(
    name=_WAIVER,
    *,
    colours=None,
    values=None,
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="colour",
    colors=None,
    **kwargs,
):
    """ggplot2's ``scale_colour_gradientn``: ``pal_gradient_n(colours,
    values)`` (``colors`` when ``colours`` is missing)."""
    colours = colors if colours is None else colours
    if colours is None:
        raise TypeError('argument "colors" is missing, with no default')
    return _continuous_scale(
        aesthetics,
        name=name,
        palette=pal_gradient_n(colours, values, space),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_fill_gradientn(
    name=_WAIVER,
    *,
    colours=None,
    values=None,
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="fill",
    colors=None,
    **kwargs,
):
    """ggplot2's ``scale_fill_gradientn``."""
    return scale_colour_gradientn(
        name,
        colours=colours,
        values=values,
        space=space,
        na_value=na_value,
        guide=guide,
        aesthetics=aesthetics,
        colors=colors,
        **kwargs,
    )


def scale_colour_continuous(
    *,
    palette=None,
    aesthetics="colour",
    guide="colourbar",
    na_value="grey50",
    type=None,
    **kwargs,
):
    """ggplot2's ``scale_colour_continuous``: ``palette`` (as
    ``as_continuous_pal``), else the theme's ``palette.colour.continuous``
    or ``pal_seq_gradient("#132B43", "#56B1F7")`` when the plot is built.
    ``low``/``high``, or a ``type`` (ggplot2's
    ``ggplot2.continuous.colour`` option: a scale's name or function), go
    to that scale (``scale_backward_compatibility``)."""
    from ._palettes import as_continuous_pal

    if "low" in kwargs or "high" in kwargs or (type is not None and palette is None):
        return _backward_compatible(
            kwargs, guide=guide, na_value=na_value, scale=type, aesthetic=aesthetics
        )
    return _continuous_scale(
        aesthetics,
        palette=None if palette is None else as_continuous_pal(palette),
        guide=guide,
        na_value=na_value,
        fallback_palette=pal_seq_gradient("#132B43", "#56B1F7"),
        **kwargs,
    )


def scale_fill_continuous(
    *,
    palette=None,
    aesthetics="fill",
    guide="colourbar",
    na_value="grey50",
    type=None,
    **kwargs,
):
    """ggplot2's ``scale_fill_continuous``."""
    return scale_colour_continuous(
        palette=palette,
        aesthetics=aesthetics,
        guide=guide,
        na_value=na_value,
        type=type,
        **kwargs,
    )


def _backward_compatible(args, *, guide, na_value, scale, aesthetic, kind="continuous"):
    """ggplot2's ``scale_backward_compatibility`` for a continuous or
    binned colour scale: ``scale`` a function, or a name (``"gradient"``
    when None, ``"viridis"`` the ``viridis_c`` or ``viridis_b`` one) of
    ``scale_<aesthetic>_<name>``, called with the arguments it takes; else
    ggplot2's error."""
    import inspect

    from ... import ggplot as _gg
    from ..aes import _canon

    aesthetic = _canon(aesthetic if isinstance(aesthetic, str) else aesthetic[0])
    args = {**args, "guide": guide, "na_value": na_value}
    if scale is None or isinstance(scale, str):
        viridis = "viridis_b" if kind == "binned" else "viridis_c"
        name = {"viridis": viridis, "continuous": "gradient"}.get(
            scale or "continuous", scale
        )
        found = getattr(_gg, f"scale_{aesthetic}_{name}", None)
        if found is None:
            raise ValueError(f'Unknown scale type: "{scale}"')
        scale = found
    elif not callable(scale):
        raise TypeError(f"Unknown scale type: {scale}")
    params = inspect.signature(scale).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        args = {k: v for k, v in args.items() if k in params}
    out = scale(**args)
    if not isinstance(out, Scale) or out.is_discrete():
        raise ValueError(
            f"The `type` argument must be a continuous scale for the {aesthetic} "
            "aesthetic."
        )
    return out


scale_color_gradient = scale_colour_gradient
scale_color_gradient2 = scale_colour_gradient2
scale_color_gradientn = scale_colour_gradientn
scale_color_continuous = scale_colour_continuous


@dataclass
class ScaleContinuousIdentity(ScaleContinuousColor):
    """ggplot2's ``ScaleContinuousIdentity``: the values are the drawn
    ones (a factor's as text); trained only when the scale has a guide, for
    its breaks."""

    def train(self, data) -> None:
        if isinstance(self.guide, str) and self.guide == "none":
            return
        super().train(data)

    def map(self, data):
        from .ordinal import _FACTOR_DTYPES

        if isinstance(data, pl.Series) and data.dtype in _FACTOR_DTYPES:
            return data.cast(pl.Utf8)
        return data


class ScaleBinned:
    """ggplot2's ``ScaleBinned``, the methods its colour and position
    scales share: an empty scale is one without a range or limits
    (``Scale$is_empty``), its limits and labels are ``ScaleContinuous``'s,
    and it has no minor breaks."""

    get_transformation = ScaleContinuousColor.get_transformation
    get_limits = ScaleContinuousColor.get_limits
    get_labels = ScaleContinuousColor.get_labels

    def is_empty(self) -> bool:
        return self.range_ is None and self.limits is None

    def get_breaks(self, limits=None):
        """``ScaleBinned$get_breaks``, in data space: the transform's breaks
        of the limits (``n_breaks`` of them when it takes ``n``, else
        ggplot2's warning) or, without ``nice_breaks``, ``n_breaks`` (5)
        evenly spaced inside them, those outside dropped; then, unless the
        limits are the user's, the limits widened so the outer bins are as
        wide as the inner ones. A breaks function taking ``n`` is given
        ``n_breaks`` (5). The breaks replace ``self.breaks``; they are
        returned transformed."""
        import inspect
        import warnings

        from ...R.vector import seq
        from .continuous import _support_nbreaks, _zero_range

        if self.is_empty():
            return np.array([])
        tr = self.get_transformation()
        if limits is None:
            limits = self.get_limits()
        with np.errstate(all="ignore"):
            lim = np.asarray(tr.inverse(np.asarray(limits, dtype=float)), dtype=float)
        is_rev = lim[1] < lim[0]
        lo, hi = float(min(lim)), float(max(lim))
        spec = self.breaks
        if spec is None:
            return None
        if is_waiver(spec):
            if self.nice_breaks:
                if self.n_breaks is not None and _support_nbreaks(tr.breaks):
                    breaks = tr.breaks((lo, hi), n=self.n_breaks)
                else:
                    if self.n_breaks is not None:
                        warnings.warn(
                            "Ignoring `n.breaks`. Use a <trans> object that "
                            "supports setting number of breaks.",
                            UserWarning,
                            stacklevel=2,
                        )
                    breaks = tr.breaks((lo, hi))
            else:
                n = 5 if self.n_breaks is None else self.n_breaks
                breaks = np.asarray(seq(lo, hi, length_out=n + 2), dtype=float)[1:-1]
            breaks = np.asarray(breaks, dtype=float)
            keep = ~((breaks < lo) | (breaks > hi))
            breaks = breaks[keep]
            if self.limits is None:
                breaks = breaks[~np.isin(breaks, [lo, hi])]
                nb = len(breaks)
                if nb >= 2:
                    new = [
                        breaks[0] + (breaks[0] - breaks[1]),
                        breaks[-1] + (breaks[-1] - breaks[-2]),
                    ]
                    if breaks[-1] > hi:
                        new[1] = breaks[-1]
                        breaks = breaks[:-1]
                    if breaks[0] < lo:
                        new[0] = breaks[0]
                        breaks = breaks[1:]
                elif nb == 1:
                    size = max(breaks[0] - lo, hi - breaks[0])
                    new = [breaks[0] - size, breaks[0] + size]
                else:
                    new = [lo, hi]
                    if _zero_range(lo, hi):
                        new = [lo - 0.05, hi + 0.05]
                    breaks = np.array(new)
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    new_t = np.asarray(tr.transform(np.asarray(new, dtype=float)))
                lims = [
                    float(v) if np.isfinite(t) else old
                    for v, t, old in zip(new, new_t, (lo, hi))
                ]
                with np.errstate(all="ignore"):
                    out = [
                        float(v) for v in tr.transform(np.asarray(lims, dtype=float))
                    ]
                self.limits = (out[1], out[0]) if is_rev else (out[0], out[1])
        elif callable(spec):
            try:
                params = inspect.signature(spec).parameters
            except (TypeError, ValueError):
                params = {}
            if "n" in params or "n_breaks" in params:
                n = 5 if self.n_breaks is None else self.n_breaks
                if "n_breaks" in params:
                    breaks = spec((lo, hi), n_breaks=n)
                else:
                    breaks = spec((lo, hi), n=n)
            else:
                if self.n_breaks is not None:
                    warnings.warn(
                        "Ignoring `n.breaks`. Use a breaks function that "
                        "supports setting number of breaks.",
                        UserWarning,
                        stacklevel=2,
                    )
                breaks = spec((lo, hi))
            breaks = np.asarray(breaks, dtype=float)
        else:
            breaks = np.asarray([np.nan if b is None else b for b in spec], dtype=float)
        self.breaks = breaks
        with np.errstate(all="ignore"):
            return np.asarray(tr.transform(breaks), dtype=float)

    def get_breaks_minor(self, *args, **kwargs):
        return None

    def break_info(self, range_=None) -> dict:
        """``ScaleBinned$break_info`` over ``range_`` (``dimension()`` by
        default): the breaks of the range, the palette cache (else the
        palette of one more than their number) as ``major``, the limits
        added to the breaks with ``show_limits``, and their labels."""
        if range_ is None:
            range_ = self.dimension()
        major = self.get_breaks(range_)
        if self.palette_cache is not None:
            pal = self.palette_cache
        else:
            pal = self.palette(len(major) + 1)
        if self.show_limits:
            limits = self.get_limits()
            major = np.unique(np.concatenate([np.asarray(limits, float), major]))
        labels = self.get_labels(major)
        return {
            "range": range_,
            "labels": labels,
            "major": pal,
            "minor": None,
            "major_source": major,
            "minor_source": None,
        }


@dataclass
class ScaleBinnedColor(ScaleBinned, ScaleContinuousColor):
    """ggplot2's ``binned_scale`` (``ScaleBinned``) for a colour aesthetic:
    the values cut at the scale's breaks, each bin coloured by ``palette``
    at its rescaled midpoint (``palette.cache`` after the first map).
    Without user ``limits`` the first ``get_breaks`` widens the limits to
    whole bins and keeps the breaks, as R's scale does."""

    n_breaks: int | None = None
    nice_breaks: bool = True
    right: bool = True
    show_limits: bool = False
    after_stat: bool = False
    # ``oob(x, limits)``, scales' ``oob_squish`` when None
    oob: Any = None
    guide: Any = "bins"
    palette_cache: list | None = field(default=None, init=False, repr=False)

    def train(self, data) -> None:
        """``ScaleBinned$train``: numeric data only, then the continuous
        range."""
        if len(data) == 0:
            return
        dtype = data.dtype if isinstance(data, pl.Series) else np.asarray(data).dtype
        numeric = (
            dtype.is_numeric() or dtype == pl.Null
            if isinstance(data, pl.Series)
            else np.issubdtype(dtype, np.number)
        )
        if not numeric:
            raise ValueError("Binned scales only support continuous data.")
        super().train(data)

    def rescale(self, x: np.ndarray, limits) -> np.ndarray:
        """``self$rescaler(x, from = limits)``, scales' ``rescale`` when
        ``rescaler`` is None."""
        from .continuous import _zero_range

        if self.rescaler is not None:
            return np.asarray(self.rescaler(x, from_=tuple(limits)), dtype=float)
        lo, hi = limits
        if _zero_range(lo, hi):
            return np.where(np.isnan(x), np.nan, 0.5)
        return (x - lo) / (hi - lo) * 1.0 + 0.0

    def map(self, data):  # type: ignore[override]
        """``ScaleBinned$map``: ``oob`` (squish), rescale, ``cut`` at the
        rescaled breaks with the limits added, and each bin's colour
        ``palette(midpoints)[bin]``; one bin colours every value. The
        limits are those after the first ``get_breaks``, with or without a
        guide; ggplot2 maps a scale whose guide is ``"none"`` before its
        limits are widened, so its outer bins differ."""
        from ..stats.bin import _bincode

        if self.after_stat or self.palette is None:
            return data
        if isinstance(data, pl.Series):
            arr = data.cast(pl.Float64).fill_null(np.nan).to_numpy()
        else:
            arr = np.asarray(data, dtype=float)
        self.get_breaks()
        limits = self.get_limits()
        breaks = self.get_breaks(limits)
        lo, hi = float(limits[0]), float(limits[1])
        edges = [lo, *(() if breaks is None else np.asarray(breaks, float)), hi]
        edges = np.array(
            sorted({0.0 if v == 0 else v for v in edges if not np.isnan(v)})
        )
        if self.oob is not None:
            x = np.asarray(self.oob(arr, (lo, hi)), dtype=float)
        else:
            x = arr.copy()
            fin = np.isfinite(x)
            x[fin & (x < lo)] = lo
            x[fin & (x > hi)] = hi
        x = self.rescale(x, (lo, hi))
        b = self.rescale(edges, (lo, hi))
        if len(b) > 1:
            b = np.sort(b[~np.isnan(b)])
            if np.any(b[1:] == b[:-1]):
                raise ValueError("'breaks' are not unique")
            code = _bincode(x, b, self.right)
            mid = b[1:] - np.diff(b) / 2
        else:
            code = np.zeros(len(arr), dtype=np.int64)
            mid = np.array([0.5])
        if self.palette_cache is None:
            self.palette_cache = list(self.palette(mid))
        pal = self.palette_cache
        out = []
        for k in code.tolist():
            v = pal[k] if 0 <= k < len(pal) else None
            missing = v is None or (isinstance(v, float) and np.isnan(v))
            out.append(self.na_value if missing else v)
        if isinstance(data, pl.Series):
            return pl.Series(name=data.name, values=out)
        return out


def binned_scale(
    aesthetics,
    scale_name=None,
    palette=None,
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    rescaler=None,
    oob=None,
    expand=_WAIVER,
    na_value=None,
    n_breaks=None,
    nice_breaks=True,
    right=True,
    transform="identity",
    trans=None,
    show_limits=False,
    guide="bins",
    position="left",
    fallback_palette=None,
    super=None,
):
    """ggplot2's ``binned_scale``: the deprecated ``scale_name`` and
    ``trans`` (3.5.0), checked ``breaks`` and ``labels``, the palette or a
    fallback (``validate_fallback_palette``), no guide without breaks for
    an aesthetic other than a position, the transform, and the limits
    transformed and sorted. ``rescaler`` defaults to scales' ``rescale``,
    ``oob`` to ``squish``."""
    import math

    from .._util import X_AES, Y_AES, allow_lambda, deprecate_warn
    from ..aes import _canon
    from ._palettes import validate_fallback_palette
    from .discrete import check_breaks_labels
    from .transformed import as_transform

    if scale_name is not None:
        deprecate_warn(
            "The `scale_name` argument of `binned_scale()` is deprecated as of "
            "ggplot2 3.5.0.",
            stacklevel=3,
        )
    if trans is not None:
        deprecate_warn(
            "The `trans` argument of `binned_scale()` is deprecated as of "
            "ggplot2 3.5.0.\nℹ Please use the `transform` argument instead.",
            stacklevel=3,
        )
        transform = trans
    aesthetics = (aesthetics,) if isinstance(aesthetics, str) else tuple(aesthetics)
    aesthetics = tuple(_canon(a) for a in aesthetics)
    check_breaks_labels(breaks, labels)
    fallback_palette = validate_fallback_palette(palette, fallback_palette, aesthetics)
    position = arg_match0(position, ("left", "right", "top", "bottom"), "position")
    positional = any(a in X_AES or a in Y_AES for a in aesthetics)
    if (
        breaks is None
        and not positional
        and not (isinstance(guide, str) and guide == "none")
    ):
        guide = "none"
    transform = as_transform(transform)
    limits = allow_lambda(limits)
    breaks = allow_lambda(breaks)
    labels = allow_lambda(labels)
    rescaler = allow_lambda(rescaler)
    oob = allow_lambda(oob)
    if limits is not None and not callable(limits):
        vals = [math.nan if v is None else float(v) for v in limits]
        with np.errstate(all="ignore"):
            lim = np.asarray(transform.transform(np.asarray(vals)), dtype=float)
        if not np.isnan(lim).any():
            lim = np.sort(lim)
        limits = tuple(None if math.isnan(v) else float(v) for v in lim)
    missing_na = isinstance(na_value, float) and math.isnan(na_value)
    return (ScaleBinnedColor if super is None else super)(
        aesthetics=aesthetics,
        palette=palette,
        fallback_palette=fallback_palette,
        limits=limits,
        transform=transform,
        na_value=None if missing_na else na_value,
        expand=expand,
        rescaler=rescaler,
        oob=oob,
        n_breaks=n_breaks,
        nice_breaks=nice_breaks,
        right=right,
        show_limits=show_limits,
        name=name,
        breaks=breaks,
        labels=labels,
        guide=guide,
        position=position,
    )


def scale_colour_viridis_b(
    name=_WAIVER,
    *,
    alpha=1.0,
    begin=0.0,
    end=1.0,
    direction=1,
    option="D",
    values=None,
    space="Lab",
    na_value="grey50",
    guide="coloursteps",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_viridis_b``: viridisLite colours, one per
    bin (``pal_binned(pal_viridis(...))``); ``values`` and ``space`` are
    taken and not used, as in ggplot2."""
    pal = pal_binned(pal_viridis(alpha, begin, end, direction, option))
    return binned_scale(
        aesthetics, name=name, palette=pal, na_value=na_value, guide=guide, **kwargs
    )


def scale_fill_viridis_b(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_viridis_b``."""
    return scale_colour_viridis_b(name, aesthetics=aesthetics, **kwargs)


def scale_colour_steps(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    space="Lab",
    na_value="grey50",
    guide="coloursteps",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_steps``: ``pal_seq_gradient(low, high)`` at
    each bin's midpoint."""
    return binned_scale(
        aesthetics,
        name=name,
        palette=pal_seq_gradient(low, high, space),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_fill_steps(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_steps``."""
    return scale_colour_steps(name, aesthetics=aesthetics, **kwargs)


def scale_colour_steps2(
    name=_WAIVER,
    *,
    low="#832424",
    mid="white",
    high="#3A3A98",
    midpoint=0,
    space="Lab",
    na_value="grey50",
    transform="identity",
    guide="coloursteps",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_steps2``: ``pal_div_gradient(low, mid,
    high)`` with ``mid`` at ``midpoint`` (``mid_rescaler`` under
    ``transform``)."""
    return binned_scale(
        aesthetics,
        name=name,
        palette=pal_div_gradient(low, mid, high, space),
        na_value=na_value,
        transform=transform,
        guide=guide,
        rescaler=mid_rescaler(midpoint, transform),
        **kwargs,
    )


def scale_fill_steps2(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_steps2``."""
    return scale_colour_steps2(name, aesthetics=aesthetics, **kwargs)


def scale_colour_stepsn(
    name=_WAIVER,
    *,
    colours=None,
    values=None,
    space="Lab",
    na_value="grey50",
    guide="coloursteps",
    aesthetics="colour",
    colors=None,
    **kwargs,
):
    """ggplot2's ``scale_colour_stepsn``: ``pal_gradient_n(colours,
    values)`` at each bin's midpoint (``colors`` when ``colours`` is
    missing)."""
    colours = colors if colours is None else colours
    if colours is None:
        raise TypeError('argument "colors" is missing, with no default')
    return binned_scale(
        aesthetics,
        name=name,
        palette=pal_gradient_n(colours, values, space),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_fill_stepsn(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_stepsn``."""
    return scale_colour_stepsn(name, aesthetics=aesthetics, **kwargs)


def scale_colour_fermenter(
    name=_WAIVER,
    *,
    type="seq",
    palette=1,
    direction=-1,
    na_value="grey50",
    guide="coloursteps",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_fermenter``: ColorBrewer colours, one per
    bin (``pal_binned(pal_brewer(type, palette, direction))``); a
    qualitative ``type`` warns."""
    import warnings

    type = arg_match0(type, ("seq", "div", "qual"), "type")
    if type == "qual":
        warnings.warn(
            "Using a discrete colour palette in a binned scale\n"
            'ℹ Consider using `type = "seq"` or `type = "div"` instead',
            UserWarning,
            stacklevel=2,
        )
    pal = pal_binned(pal_brewer(type=type, palette=palette, direction=direction))
    return binned_scale(
        aesthetics, name=name, palette=pal, na_value=na_value, guide=guide, **kwargs
    )


def scale_fill_fermenter(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_fermenter``."""
    return scale_colour_fermenter(name, aesthetics=aesthetics, **kwargs)


def scale_colour_binned(
    *,
    palette=None,
    aesthetics="colour",
    guide="coloursteps",
    na_value="grey50",
    type=None,
    **kwargs,
):
    """ggplot2's ``scale_colour_binned``: ``palette`` one colour per bin
    (``pal_binned(as_discrete_pal(palette))``), else the theme's
    ``palette.colour.continuous`` or ``pal_seq_gradient("#132B43",
    "#56B1F7")`` at the midpoints when the plot is built. ``low``/``high``
    or a ``type`` go to that scale (``scale_backward_compatibility``,
    ``"gradient"`` without a type, as ggplot2 does)."""
    from ._palettes import as_discrete_pal

    if "low" in kwargs or "high" in kwargs or (type is not None and palette is None):
        return _backward_compatible(
            kwargs,
            guide=guide,
            na_value=na_value,
            scale=type if type is not None else "gradient",
            aesthetic=aesthetics,
            kind="binned",
        )
    return binned_scale(
        aesthetics,
        palette=None if palette is None else pal_binned(as_discrete_pal(palette)),
        guide=guide,
        na_value=na_value,
        fallback_palette=pal_seq_gradient("#132B43", "#56B1F7"),
        **kwargs,
    )


def scale_fill_binned(
    *,
    palette=None,
    aesthetics="fill",
    guide="coloursteps",
    na_value="grey50",
    type=None,
    **kwargs,
):
    """ggplot2's ``scale_fill_binned``."""
    return scale_colour_binned(
        palette=palette,
        aesthetics=aesthetics,
        guide=guide,
        na_value=na_value,
        type=type,
        **kwargs,
    )


scale_color_viridis_b = scale_colour_viridis_b
scale_color_steps = scale_colour_steps
scale_color_steps2 = scale_colour_steps2
scale_color_stepsn = scale_colour_stepsn
scale_color_fermenter = scale_colour_fermenter
scale_color_binned = scale_colour_binned


def scale_colour_viridis_c(
    name=_WAIVER,
    *,
    alpha=1.0,
    begin=0.0,
    end=1.0,
    direction=1,
    option="D",
    values=None,
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_viridis_c``: a Lab gradient through six
    viridisLite colours, ``pal_gradient_n(pal_viridis(...)(6), values)``."""
    return _continuous_scale(
        aesthetics,
        name=name,
        palette=pal_gradient_n(
            pal_viridis(alpha, begin, end, direction, option)(6), values, space
        ),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_fill_viridis_c(
    name=_WAIVER,
    *,
    alpha=1.0,
    begin=0.0,
    end=1.0,
    direction=1,
    option="D",
    values=None,
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="fill",
    **kwargs,
):
    """ggplot2's ``scale_fill_viridis_c``."""
    return scale_colour_viridis_c(
        name,
        alpha=alpha,
        begin=begin,
        end=end,
        direction=direction,
        option=option,
        values=values,
        space=space,
        na_value=na_value,
        guide=guide,
        aesthetics=aesthetics,
        **kwargs,
    )


scale_color_viridis_c = scale_colour_viridis_c


def scale_colour_distiller(
    name=_WAIVER,
    *,
    type="seq",
    palette=1,
    direction=-1,
    values=None,
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_distiller``: a Lab gradient through the
    7-colour ColorBrewer scheme (``pal_brewer(type, palette,
    direction)(7)``), dark to light by default; a qualitative ``type``
    warns."""
    import warnings

    type = arg_match0(type, ("seq", "div", "qual"), "type")
    if type == "qual":
        warnings.warn(
            "Using a discrete colour palette in a continuous scale\n"
            'ℹ Consider using `type = "seq"` or `type = "div"` instead',
            UserWarning,
            stacklevel=2,
        )
    colours = pal_brewer(type=type, palette=palette, direction=direction)(7)
    return _continuous_scale(
        aesthetics,
        name=name,
        palette=pal_gradient_n(colours, values, space),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_fill_distiller(
    name=_WAIVER,
    *,
    type="seq",
    palette=1,
    direction=-1,
    values=None,
    space="Lab",
    na_value="grey50",
    guide="colourbar",
    aesthetics="fill",
    **kwargs,
):
    """ggplot2's ``scale_fill_distiller``."""
    import warnings

    type = arg_match0(type, ("seq", "div", "qual"), "type")
    if type == "qual":
        warnings.warn(
            "Using a discrete colour palette in a continuous scale\n"
            'ℹ Consider using `type = "seq"` or `type = "div"` instead',
            UserWarning,
            stacklevel=2,
        )
    colours = pal_brewer(type=type, palette=palette, direction=direction)(7)
    return _continuous_scale(
        aesthetics,
        name=name,
        palette=pal_gradient_n(colours, values, space),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


scale_color_distiller = scale_colour_distiller

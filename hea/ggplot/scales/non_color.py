"""ggplot2's scales of the non-colour aesthetics: size, linewidth,
alpha, shape and linetype, continuous, binned, ordinal, discrete, identity
and manual. The continuous and binned ones are
:class:`~.color_continuous.ScaleContinuousColor` and
:class:`~.color_continuous.ScaleBinnedColor`, the discrete ones
:class:`~.discrete.ScaleDiscreteColor`: the classes map through whatever
values their palette gives (sizes, alphas, shapes, linetypes)."""

from __future__ import annotations

import warnings

from .._util import _WAIVER
from ._palettes import (
    _seq_pal,
    abs_area,
    area_pal,
    linetype_pal,
    pal_binned,
    pal_identity,
    rescale_max,
    rescale_pal,
    shape_pal,
)
from .color_continuous import ScaleContinuousIdentity, binned_scale
from .continuous import _DEPRECATED, continuous_scale
from .discrete import discrete_scale, manual_scale


def scale_size_continuous(
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    range=None,
    transform="identity",
    trans=_DEPRECATED,
    guide="legend",
    aesthetics="size",
):
    """ggplot2's ``scale_size_continuous``: ``pal_area(range)``, so a
    point's area tracks the value; ``pal_area()`` (1 to 6 mm) or the
    theme's ``palette.size.continuous`` without ``range``."""
    return continuous_scale(
        aesthetics,
        palette=None if range is None else area_pal(tuple(range)),
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        transform=transform,
        trans=trans,
        guide=guide,
        fallback_palette=area_pal(),
    )


def scale_size_binned(
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    range=None,
    n_breaks=None,
    nice_breaks=True,
    transform="identity",
    trans=_DEPRECATED,
    guide="bins",
    aesthetics="size",
):
    """ggplot2's ``scale_size_binned``: each bin's size from
    ``pal_area(range)``; ``pal_area()`` or the theme's
    ``palette.size.continuous`` without ``range``."""
    return binned_scale(
        aesthetics,
        palette=None if range is None else area_pal(tuple(range)),
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        transform=transform,
        trans=None if trans is _DEPRECATED else trans,
        n_breaks=n_breaks,
        nice_breaks=nice_breaks,
        guide=guide,
        fallback_palette=area_pal(),
    )


def scale_size_discrete(*args, **kwargs):
    """ggplot2's ``scale_size_discrete``: :func:`scale_size_ordinal`, with
    ggplot2's warning."""
    warnings.warn(
        "Using size for a discrete variable is not advised.",
        UserWarning,
        stacklevel=2,
    )
    return scale_size_ordinal(*args, **kwargs)


def scale_size_ordinal(name=_WAIVER, *, range=None, aesthetics="size", **kwargs):
    """ggplot2's ``scale_size_ordinal``: ``sqrt(seq(range[1]^2,
    range[2]^2, length.out = n))``; ``sqrt(seq(4, 36, length.out = n))`` or
    the theme's ``palette.size.discrete`` without ``range``."""
    palette = None
    if range is not None:
        lo, hi = float(range[0]), float(range[1])
        palette = _seq_pal(lo * lo, hi * hi, sqrt=True)
    return discrete_scale(
        aesthetics,
        name=name,
        palette=palette,
        fallback_palette=_seq_pal(4.0, 36.0, sqrt=True),
        **kwargs,
    )


def scale_size_area(name=_WAIVER, *, max_size=6.0, aesthetics="size", **kwargs):
    """ggplot2's ``scale_size_area``: 0 maps to size 0 (``rescale_max``)
    and the area tracks the value (``abs_area(max_size)``)."""
    return continuous_scale(
        aesthetics,
        name=name,
        palette=abs_area(max_size),
        rescaler=rescale_max,
        **kwargs,
    )


def scale_size_binned_area(name=_WAIVER, *, max_size=6.0, aesthetics="size", **kwargs):
    """ggplot2's ``scale_size_binned_area``: :func:`scale_size_area`'s
    palette and rescaler on a binned scale."""
    return binned_scale(
        aesthetics,
        name=name,
        palette=abs_area(max_size),
        rescaler=rescale_max,
        **kwargs,
    )


scale_size = scale_size_continuous


def scale_linewidth_continuous(
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    range=None,
    transform="identity",
    trans=_DEPRECATED,
    guide="legend",
    aesthetics="linewidth",
):
    """ggplot2's ``scale_linewidth_continuous``: the widths
    ``pal_rescale(range)``; ``pal_rescale(c(1, 6))`` or the theme's
    ``palette.linewidth.continuous`` without ``range``."""
    return continuous_scale(
        aesthetics,
        palette=None if range is None else rescale_pal(tuple(range)),
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        transform=transform,
        trans=trans,
        guide=guide,
        fallback_palette=rescale_pal((1.0, 6.0)),
    )


scale_linewidth = scale_linewidth_continuous


def scale_linewidth_binned(
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    range=None,
    n_breaks=None,
    nice_breaks=True,
    transform="identity",
    trans=_DEPRECATED,
    guide="bins",
    aesthetics="linewidth",
):
    """ggplot2's ``scale_linewidth_binned``: each bin's width from
    ``pal_rescale(range)``; ``pal_rescale(c(1, 6))`` or the theme's
    ``palette.linewidth.continuous`` without ``range``."""
    return binned_scale(
        aesthetics,
        palette=None if range is None else rescale_pal(tuple(range)),
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        transform=transform,
        trans=None if trans is _DEPRECATED else trans,
        n_breaks=n_breaks,
        nice_breaks=nice_breaks,
        guide=guide,
        fallback_palette=rescale_pal((1.0, 6.0)),
    )


def scale_linewidth_discrete(*args, **kwargs):
    """ggplot2's ``scale_linewidth_discrete``:
    :func:`scale_linewidth_ordinal`, with ggplot2's warning."""
    warnings.warn(
        "Using linewidth for a discrete variable is not advised.",
        UserWarning,
        stacklevel=2,
    )
    return scale_linewidth_ordinal(*args, **kwargs)


def scale_linewidth_ordinal(
    name=_WAIVER, *, range=None, aesthetics="linewidth", **kwargs
):
    """ggplot2's ``scale_linewidth_ordinal``: ``seq(range[1], range[2],
    length.out = n)``; ``seq(2, 6, length.out = n)`` or the theme's
    ``palette.linewidth.discrete`` without ``range``."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=None if range is None else _seq_pal(float(range[0]), float(range[1])),
        fallback_palette=_seq_pal(2.0, 6.0),
        **kwargs,
    )


def scale_radius(
    name=_WAIVER,
    breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    range=(1.0, 6.0),
    transform="identity",
    trans=_DEPRECATED,
    guide="legend",
    aesthetics="size",
):
    """ggplot2's ``scale_radius``: the radius, not the area, tracks the
    value (``pal_rescale(range)``)."""
    return continuous_scale(
        aesthetics,
        palette=rescale_pal(tuple(range)),
        name=name,
        breaks=breaks,
        labels=labels,
        limits=limits,
        transform=transform,
        trans=trans,
        guide=guide,
    )


def scale_alpha_continuous(name=_WAIVER, *, range=None, aesthetics="alpha", **kwargs):
    """ggplot2's ``scale_alpha`` (``scale_alpha_continuous``): alpha
    ``pal_rescale(range)``; ``pal_rescale(c(0.1, 1))`` or the theme's
    ``palette.alpha.continuous`` without ``range``."""
    return continuous_scale(
        aesthetics,
        name=name,
        palette=None if range is None else rescale_pal(tuple(range)),
        fallback_palette=rescale_pal((0.1, 1.0)),
        **kwargs,
    )


scale_alpha = scale_alpha_continuous


def scale_alpha_binned(name=_WAIVER, *, range=None, aesthetics="alpha", **kwargs):
    """ggplot2's ``scale_alpha_binned``: each bin's alpha from
    ``pal_rescale(range)``; ``pal_rescale(c(0.1, 1))`` or the theme's
    ``palette.alpha.continuous`` without ``range``."""
    return binned_scale(
        aesthetics,
        name=name,
        palette=None if range is None else rescale_pal(tuple(range)),
        fallback_palette=rescale_pal((0.1, 1.0)),
        **kwargs,
    )


def scale_alpha_discrete(*args, **kwargs):
    """ggplot2's ``scale_alpha_discrete``: :func:`scale_alpha_ordinal`,
    with ggplot2's warning."""
    warnings.warn(
        "Using alpha for a discrete variable is not advised.",
        UserWarning,
        stacklevel=2,
    )
    return scale_alpha_ordinal(*args, **kwargs)


def scale_alpha_ordinal(name=_WAIVER, *, range=None, aesthetics="alpha", **kwargs):
    """ggplot2's ``scale_alpha_ordinal``: ``seq(range[1], range[2],
    length.out = n)``; ``seq(0.1, 1, length.out = n)`` or the theme's
    ``palette.alpha.discrete`` without ``range``."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=None if range is None else _seq_pal(float(range[0]), float(range[1])),
        fallback_palette=_seq_pal(0.1, 1.0),
        **kwargs,
    )


def scale_shape_continuous(*args, **kwargs):
    """ggplot2's ``scale_shape_continuous``: always an error, a continuous
    variable has no shapes."""
    raise ValueError(
        "A continuous variable cannot be mapped to the shape aesthetic.\n"
        "ℹ Choose a different aesthetic or use `scale_shape_binned()`."
    )


def scale_linetype_continuous(*args, **kwargs):
    """ggplot2's ``scale_linetype_continuous``: always an error, a
    continuous variable has no linetypes."""
    raise ValueError(
        "A continuous variable cannot be mapped to the linetype aesthetic.\n"
        "ℹ Choose a different aesthetic or use `scale_linetype_binned()`."
    )


def scale_shape(name=_WAIVER, *, solid=None, aesthetics="shape", **kwargs):
    """ggplot2's ``scale_shape``: the shapes of ``pal_shape(solid)``;
    ``pal_shape()`` or the theme's ``palette.shape.discrete`` without
    ``solid``."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=None if solid is None else shape_pal(solid),
        fallback_palette=shape_pal(),
        **kwargs,
    )


scale_shape_discrete = scale_shape


def scale_shape_binned(name=_WAIVER, *, solid=True, aesthetics="shape", **kwargs):
    """ggplot2's ``scale_shape_binned``: a shape per bin,
    ``pal_binned(pal_shape(solid))``."""
    return binned_scale(
        aesthetics,
        name=name,
        palette=None if solid is None else pal_binned(shape_pal(solid)),
        fallback_palette=pal_binned(shape_pal(True if solid is None else solid)),
        **kwargs,
    )


def scale_shape_ordinal(*args, **kwargs):
    """ggplot2's ``scale_shape_ordinal``: :func:`scale_shape`, with
    ggplot2's warning."""
    warnings.warn(
        "Using shapes for an ordinal variable is not advised",
        UserWarning,
        stacklevel=2,
    )
    return scale_shape(*args, **kwargs)


def scale_linetype(name=_WAIVER, *, aesthetics="linetype", **kwargs):
    """ggplot2's ``scale_linetype``: ``pal_linetype()``'s linetypes, or the
    theme's ``palette.linetype.discrete``."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=None,
        fallback_palette=linetype_pal(),
        **kwargs,
    )


scale_linetype_discrete = scale_linetype


def scale_linetype_binned(name=_WAIVER, *, aesthetics="linetype", **kwargs):
    """ggplot2's ``scale_linetype_binned``: a linetype per bin,
    ``pal_binned(pal_linetype())``, or the theme's
    ``palette.linetype.continuous``."""
    return binned_scale(
        aesthetics,
        name=name,
        palette=None,
        fallback_palette=pal_binned(linetype_pal()),
        **kwargs,
    )


def _manual(aesthetics, name, values, breaks, na_value, kwargs):
    return manual_scale(aesthetics, values, breaks, name, na_value=na_value, **kwargs)


def scale_size_manual(
    name=_WAIVER,
    *,
    values=None,
    breaks=_WAIVER,
    na_value=None,
    aesthetics="size",
    **kwargs,
):
    """ggplot2's ``scale_size_manual``: ``values`` a sequence, or a dict
    ``{level: value}``."""
    return _manual(aesthetics, name, values, breaks, na_value, kwargs)


def scale_shape_manual(
    name=_WAIVER,
    *,
    values=None,
    breaks=_WAIVER,
    na_value=None,
    aesthetics="shape",
    **kwargs,
):
    """ggplot2's ``scale_shape_manual``."""
    return _manual(aesthetics, name, values, breaks, na_value, kwargs)


def scale_linetype_manual(
    name=_WAIVER,
    *,
    values=None,
    breaks=_WAIVER,
    na_value=None,
    aesthetics="linetype",
    **kwargs,
):
    """ggplot2's ``scale_linetype_manual``."""
    return _manual(aesthetics, name, values, breaks, na_value, kwargs)


def scale_linewidth_manual(
    name=_WAIVER,
    *,
    values=None,
    breaks=_WAIVER,
    na_value=None,
    aesthetics="linewidth",
    **kwargs,
):
    """ggplot2's ``scale_linewidth_manual``."""
    return _manual(aesthetics, name, values, breaks, na_value, kwargs)


def scale_alpha_manual(
    name=_WAIVER,
    *,
    values=None,
    breaks=_WAIVER,
    na_value=None,
    aesthetics="alpha",
    **kwargs,
):
    """ggplot2's ``scale_alpha_manual``."""
    return _manual(aesthetics, name, values, breaks, na_value, kwargs)


def scale_discrete_manual(
    aesthetics, name=_WAIVER, *, values=None, breaks=_WAIVER, **kwargs
):
    """ggplot2's ``scale_discrete_manual``: a manual scale for any
    ``aesthetics``."""
    return manual_scale(aesthetics, values, breaks, name, **kwargs)


def scale_continuous_identity(aesthetics, name=_WAIVER, *, guide="none", **kwargs):
    """ggplot2's ``scale_continuous_identity``: the data are the drawn
    values, for any ``aesthetics``."""
    return continuous_scale(
        aesthetics,
        name=name,
        palette=pal_identity(),
        guide=guide,
        super=ScaleContinuousIdentity,
        **kwargs,
    )


def scale_shape_identity(name=_WAIVER, *, guide="none", aesthetics="shape", **kwargs):
    """ggplot2's ``scale_shape_identity``."""
    return scale_continuous_identity(aesthetics, name, guide=guide, **kwargs)


def scale_linewidth_identity(
    name=_WAIVER, *, guide="none", aesthetics="linewidth", **kwargs
):
    """ggplot2's ``scale_linewidth_identity``."""
    return scale_continuous_identity(aesthetics, name, guide=guide, **kwargs)


def scale_alpha_identity(name=_WAIVER, *, guide="none", aesthetics="alpha", **kwargs):
    """ggplot2's ``scale_alpha_identity``."""
    return scale_continuous_identity(aesthetics, name, guide=guide, **kwargs)


def scale_size_identity(name=_WAIVER, *, guide="none", aesthetics="size", **kwargs):
    """ggplot2's ``scale_size_identity``."""
    return scale_continuous_identity(aesthetics, name, guide=guide, **kwargs)

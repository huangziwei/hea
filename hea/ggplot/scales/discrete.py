"""ggplot2's ``ScaleDiscrete`` for the non-position aesthetics, and the
discrete colour scales built on it.

A discrete scale trains on the levels of its data as scales'
``DiscreteRange`` does and maps each level to a value from its palette:
a colour for colour and fill, a shape code, a size, a linetype.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from .._util import _WAIVER, is_waiver
from ._palettes import (
    colorblind_pal,
    hue_pal,
    pal_brewer,
    pal_viridis,
)
from .continuous import _DEPRECATED
from .ordinal import _FACTOR_DTYPES, _as_chr, _discrete_range, is_discrete_dtype
from .scale import Scale


def _polars_dtype_for(values) -> pl.DataType:
    """Best-fit polars dtype for ``values``: Int64 when every number is an
    integer (shape ``pch``), Float64 when one is not (size/alpha palettes),
    else Utf8 (colour/linetype palettes and shape names)."""
    numbers = [
        v
        for v in values
        if isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, bool)
    ]
    if numbers:
        if all(isinstance(v, (int, np.integer)) for v in numbers):
            return pl.Int64
        return pl.Float64
    return pl.Utf8


def _is_vector(x) -> bool:
    """A break, label or limit vector: not R's ``waiver()``, ``NULL`` or a
    function."""
    return x is not None and not callable(x) and not is_waiver(x)


@dataclass
class Named:
    """A named palette, R's named vector: ``names[i]`` names
    ``values[i]``, an NA name ``None``."""

    names: list
    values: list

    def __len__(self) -> int:
        return len(self.values)


@dataclass
class ScaleDiscreteColor(Scale):
    """ggplot2's ``ScaleDiscrete`` for a non-position aesthetic.

    ``palette(n)`` gives the values for ``n`` limits, in order, or a
    :class:`Named` palette matched to the limits by name. Values outside
    the limits and NA map to ``na_value`` (NA when ``na_translate`` is
    false). The levels are trained as ``DiscreteRange$train(x, drop,
    na.rm = !na.translate)``."""

    palette: Any = None
    fallback_palette: Any = None
    na_value: Any = None
    na_translate: bool = True
    drop: bool = True
    minor_breaks: Any = _WAIVER
    position: str = "left"
    levels: list | None = field(default=None, init=False, repr=False)
    factor: bool | None = field(default=None, init=False, repr=False)
    # R's ``palette.cache`` and ``n.breaks.cache``: the palette of the
    # first ``map`` and its number of limits
    palette_cache: Any = field(default=None, init=False, repr=False)
    n_breaks_cache: int | None = field(default=None, init=False, repr=False)

    def is_discrete(self) -> bool:
        return True

    def train(self, data) -> None:
        """``ScaleDiscrete$train``: scales' ``train_discrete``, which
        rejects a continuous vector."""
        if data is None:
            return
        s = data if isinstance(data, pl.Series) else pl.Series(list(data))
        if len(s) == 0:
            return
        if not is_discrete_dtype(s.dtype):
            example = s.unique(maintain_order=True).head(5).to_list()
            raise ValueError(
                "Continuous value supplied to a discrete scale.\n"
                f"ℹ Example values: {_cli_and([_cli_val(v) for v in example])}."
            )
        if self.factor is None:
            self.factor = s.dtype in _FACTOR_DTYPES
        self.levels = _discrete_range(
            self.levels, s, self.drop, not self.na_translate, self.factor
        )

    def is_empty(self) -> bool:
        """``Scale$is_empty``: untrained and without limits."""
        return self.levels is None and self.limits is None

    def get_limits(self) -> list:
        """``Scale$get_limits``: ``c(0, 1)`` for an empty scale, else the
        trained levels, a callable's limits of them, or the given limits."""
        if self.is_empty():
            return [0.0, 1.0]
        if self.limits is None:
            return list(self.levels)
        if callable(self.limits):
            levels = self.levels if self.levels is not None else []
            return [_as_chr(v) for v in self.limits(levels)]
        return [_as_chr(v) for v in self.limits]

    def map(self, data):
        """``ScaleDiscrete$map``: the palette of the number of limits,
        made once per scale (``palette.cache``; a different number later
        warns and makes it again), matched to the values; ``na_value`` for
        every value when there are no limits."""
        s = data if isinstance(data, pl.Series) else pl.Series(list(data))
        x = [_as_chr(v) for v in s.to_list()]
        na_value = self.na_value if self.na_translate else None
        limits = [v for v in self.get_limits() if v is not None]
        if not limits:
            out = [self.na_value] * len(x)
        else:
            n = len(limits)
            if self.n_breaks_cache is not None and self.n_breaks_cache == n:
                pal = self.palette_cache
            else:
                if self.n_breaks_cache is not None:
                    warnings.warn(
                        "Cached palette does not match requested.",
                        UserWarning,
                        stacklevel=2,
                    )
                pal = self.palette(n)
                self.palette_cache = pal
                self.n_breaks_cache = n
            if isinstance(pal, Named):
                values = [
                    v if nm in limits else na_value
                    for nm, v in zip(pal.names, pal.values)
                ]
                limits = list(pal.names)
            else:
                values = list(pal)
            values.append(na_value)
            index: dict = {}
            for i, lim in enumerate(limits):
                index.setdefault(lim, i)
            nomatch = len(values) - 1
            out = [values[index.get(v, nomatch)] for v in x]
            if na_value is not None:
                out = [na_value if v is None else o for v, o in zip(x, out)]
        dtype = _polars_dtype_for([v for v in out if v is not None])
        return pl.Series(s.name, out, dtype=dtype, strict=False)

    def get_breaks(self, limits=None):
        """``ScaleDiscrete$get_breaks``: the breaks within the limits, with
        their 1-based positions among the given breaks; ``None`` for no
        breaks."""
        if self.is_empty():
            return [], []
        if limits is None:
            limits = self.get_limits()
        if self.breaks is None:
            return None, None
        if is_waiver(self.breaks):
            breaks = list(limits)
        elif callable(self.breaks):
            breaks = list(self.breaks(limits))
        else:
            breaks = list(self.breaks)
        breaks = [_as_chr(b) for b in breaks]
        domain = {_as_chr(v) for v in limits}
        in_domain: list = []
        for b in breaks:
            if b in domain and b not in in_domain:
                in_domain.append(b)
        return in_domain, [breaks.index(b) + 1 for b in in_domain]

    def get_labels(self, breaks, pos=None):
        """``ScaleDiscrete$get_labels`` (``None`` for an NA label)."""
        if self.is_empty():
            return []
        if breaks is None:
            return None
        labels = self.labels
        if labels is None:
            return None
        if is_waiver(labels):
            return list(breaks)
        if callable(labels):
            return [_as_chr(v) for v in labels(list(breaks))]
        if isinstance(labels, dict):
            out = list(breaks)
            for name, lab in labels.items():
                key = _as_chr(name)
                if key in out:
                    out[out.index(key)] = lab
            return [_as_chr(v) for v in out]
        labels = list(labels)
        if pos is not None:
            labels = [labels[p - 1] if p - 1 < len(labels) else None for p in pos]
        return [_as_chr(v) for v in labels]


def check_breaks_labels(breaks, labels) -> None:
    """ggplot2's ``check_breaks_labels``."""
    if breaks is None or labels is None:
        return
    if (
        _is_vector(breaks)
        and _is_vector(labels)
        and not isinstance(labels, dict)
        and len(list(breaks)) != len(list(labels))
    ):
        raise ValueError("`breaks` and `labels` must have the same length.")


def _cli_val(v) -> str:
    """cli's ``{.val}`` of one value: a string quoted, a number as R
    prints it."""
    if isinstance(v, str):
        return v if type(v).__name__ == "_Bare" else f'"{v}"'
    if v is None:
        return "NA"
    return _as_chr(v)


def _cli_and(items: list) -> str:
    """cli's ``{.and}``: ``a``, ``a and b``, ``a, b, and c``."""
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _is_discrete_vector(x) -> bool:
    """ggplot2's ``is_discrete``: a factor, character or logical vector (a
    sequence of text, booleans or missing values)."""
    if isinstance(x, pl.Series):
        return x.dtype in _FACTOR_DTYPES or x.dtype in (pl.Utf8, pl.Boolean, pl.Null)
    vals = [v for v in x if v is not None]
    return all(isinstance(v, (str, bool, np.bool_)) for v in vals)


def discrete_scale(
    aesthetics,
    scale_name=_DEPRECATED,
    palette=None,
    name=_WAIVER,
    breaks=_WAIVER,
    minor_breaks=_WAIVER,
    labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    na_translate: bool = True,
    na_value=None,
    drop: bool = True,
    guide="legend",
    position="left",
    fallback_palette=None,
    call=None,
    super=None,
):
    """ggplot2's ``discrete_scale``: the deprecated ``scale_name`` (3.5.0),
    checked ``breaks`` and ``labels``, the palette or a fallback
    (``validate_fallback_palette``), ggplot2's warning for numeric
    ``limits``, no guide without breaks for an aesthetic other than a
    position. ``na_value`` None (or NaN) is NA."""
    import math

    from .._util import X_AES, Y_AES, allow_lambda, arg_match0, deprecate_warn
    from ..aes import _canon
    from ._palettes import validate_fallback_palette

    if scale_name is not _DEPRECATED:
        deprecate_warn(
            "The `scale_name` argument of `discrete_scale()` is deprecated as of "
            "ggplot2 3.5.0.",
            stacklevel=3,
        )
    aesthetics = (aesthetics,) if isinstance(aesthetics, str) else tuple(aesthetics)
    aesthetics = tuple(_canon(a) for a in aesthetics)
    check_breaks_labels(breaks, labels)
    fallback_palette = validate_fallback_palette(
        palette, fallback_palette, aesthetics, discrete=True
    )
    limits = allow_lambda(limits)
    breaks = allow_lambda(breaks)
    labels = allow_lambda(labels)
    minor_breaks = allow_lambda(minor_breaks)
    if _is_vector(limits) and len(limits) > 0 and not _is_discrete_vector(limits):
        warnings.warn(
            "Continuous limits supplied to discrete scale.\n"
            "ℹ Did you mean `limits = factor(...)` or `scale_*_continuous()`?",
            UserWarning,
            stacklevel=3,
        )
    position = arg_match0(position, ("left", "right", "top", "bottom"), "position")
    positional = any(a in X_AES or a in Y_AES for a in aesthetics)
    if breaks is None and not positional:
        guide = "none"
    if isinstance(na_value, float) and math.isnan(na_value):
        na_value = None
    return (ScaleDiscreteColor if super is None else super)(
        aesthetics=aesthetics,
        palette=palette,
        fallback_palette=fallback_palette,
        limits=limits,
        na_value=na_value,
        na_translate=na_translate,
        expand=expand,
        name=name,
        breaks=breaks,
        minor_breaks=minor_breaks,
        labels=labels,
        drop=drop,
        guide=guide,
        position=position,
    )


def manual_scale(
    aesthetic, values=None, breaks=_WAIVER, name=_WAIVER, *, limits=None, **kwargs
):
    """ggplot2's ``manual_scale``: ``values`` a sequence, or a dict (or
    :class:`Named`) naming the level each value is for; None is R's missing
    ``values``, none at all. Named values without ``limits`` limit the
    scale to the data's levels among their names; unnamed values with
    ``breaks`` are named by the breaks. Fewer values than levels is an
    error when the scale maps."""
    aes = [aesthetic] if isinstance(aesthetic, str) else list(aesthetic)
    if values is None:
        vals: Any = []
    elif isinstance(values, Named):
        vals = values
    elif isinstance(values, dict):
        vals = Named([_as_chr(k) for k in values], list(values.values()))
    else:
        vals = list(values)
    if limits is None and isinstance(vals, Named):
        names = set(vals.names) | {None}

        def limits(x):
            out: list = []
            for v in x or []:
                if v in names and v not in out:
                    out.append(v)
            if not out:
                warnings.warn(
                    "No shared levels found between `names(values)` of the "
                    f"manual scale and the data's {_cli_and(aes)} values.",
                    UserWarning,
                    stacklevel=2,
                )
            return out

    if not isinstance(vals, Named) and _is_vector(breaks):
        brk = [_as_chr(b) for b in breaks]
        nm = brk[: len(vals)] + [None] * (len(vals) - len(brk))
        vals = Named(nm, vals)

    def pal(n: int):
        if n > len(vals):
            raise ValueError(
                f"Insufficient values in manual scale. {n} needed but only "
                f"{len(vals)} provided."
            )
        return vals

    return discrete_scale(
        aesthetic, name=name, palette=pal, breaks=breaks, limits=limits, **kwargs
    )


def scale_colour_manual(
    *, values=None, aesthetics="colour", breaks=_WAIVER, na_value="grey50", **kwargs
):
    """ggplot2's ``scale_colour_manual``: ``values`` a sequence of colours,
    or a dict ``{level: colour}``."""
    return manual_scale(aesthetics, values, breaks, na_value=na_value, **kwargs)


def scale_fill_manual(
    *, values=None, aesthetics="fill", breaks=_WAIVER, na_value="grey50", **kwargs
):
    """ggplot2's ``scale_fill_manual``."""
    return manual_scale(aesthetics, values, breaks, na_value=na_value, **kwargs)


scale_color_manual = scale_colour_manual


@dataclass
class ScaleDiscreteIdentity(ScaleDiscreteColor):
    """ggplot2's ``ScaleDiscreteIdentity``: the values are the drawn ones
    (a factor's as text); trained only when the scale has a guide, for its
    breaks."""

    def train(self, data) -> None:
        if isinstance(self.guide, str) and self.guide == "none":
            return
        super().train(data)

    def map(self, data):
        if isinstance(data, pl.Series) and data.dtype in _FACTOR_DTYPES:
            return data.cast(pl.Utf8)
        return data


def scale_colour_identity(name=_WAIVER, *, guide="none", aesthetics="colour", **kwargs):
    """ggplot2's ``scale_colour_identity``: the data are colours."""
    from ._palettes import pal_identity

    return discrete_scale(
        aesthetics,
        name=name,
        palette=pal_identity(),
        guide=guide,
        super=ScaleDiscreteIdentity,
        **kwargs,
    )


def scale_fill_identity(name=_WAIVER, *, guide="none", aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_identity``."""
    return scale_colour_identity(name, guide=guide, aesthetics=aesthetics, **kwargs)


def scale_linetype_identity(
    name=_WAIVER, *, guide="none", aesthetics="linetype", **kwargs
):
    """ggplot2's ``scale_linetype_identity``."""
    return scale_colour_identity(name, guide=guide, aesthetics=aesthetics, **kwargs)


def scale_discrete_identity(aesthetics, name=_WAIVER, *, guide="none", **kwargs):
    """ggplot2's ``scale_discrete_identity``: an identity scale for any
    ``aesthetics``."""
    return scale_colour_identity(name, guide=guide, aesthetics=aesthetics, **kwargs)


scale_color_identity = scale_colour_identity


def scale_colour_viridis_d(
    name=_WAIVER,
    *,
    alpha=1.0,
    begin=0.0,
    end=1.0,
    direction=1,
    option="D",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_viridis_d``: viridisLite's colours through
    scales' ``pal_viridis``."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=pal_viridis(alpha, begin, end, direction, option),
        **kwargs,
    )


def scale_fill_viridis_d(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_viridis_d``."""
    return scale_colour_viridis_d(name, aesthetics=aesthetics, **kwargs)


scale_color_viridis_d = scale_colour_viridis_d


def scale_colour_brewer(
    name=_WAIVER, *, type="seq", palette=1, direction=1, aesthetics="colour", **kwargs
):
    """ggplot2's ``scale_colour_brewer``: scales' ``pal_brewer(type,
    palette, direction)``, by default the first sequential palette
    (Blues); ``palette`` a name (``"Set1"``, ``"RdBu"``, ...) or an index
    into ``type``'s palettes."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=pal_brewer(type=type, palette=palette, direction=direction),
        **kwargs,
    )


def scale_fill_brewer(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_brewer``."""
    return scale_colour_brewer(name, aesthetics=aesthetics, **kwargs)


scale_color_brewer = scale_colour_brewer


def scale_colour_hue(
    name=_WAIVER,
    *,
    h=(15, 375),
    c=100,
    lightness=65,
    h_start=0,
    direction=1,
    na_value="grey50",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_hue``: equally spaced hues
    (``pal_hue(h, c, l, h.start, direction)``)."""
    return discrete_scale(
        aesthetics,
        name=name,
        palette=hue_pal(
            h=h, c=c, lightness=lightness, h_start=h_start, direction=direction
        ),
        na_value=na_value,
        **kwargs,
    )


def scale_fill_hue(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_hue``."""
    return scale_colour_hue(name, aesthetics=aesthetics, **kwargs)


scale_color_hue = scale_colour_hue


def _scale_colour_qualitative(
    name=_WAIVER,
    *,
    type=None,
    h=(15, 375),
    c=100,
    lightness=65,
    h_start=0,
    direction=1,
    na_value="grey50",
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_qualitative``: the shortest of the colour
    sets ``type`` with enough colours, else ``pal_hue``'s."""
    from ._palettes import pal_qualitative

    return discrete_scale(
        aesthetics,
        name=name,
        palette=pal_qualitative(type, h, c, lightness, h_start, direction),
        na_value=na_value,
        **kwargs,
    )


_HUE_ARGS = ("h", "c", "lightness", "h_start", "direction")


def _discrete_backward_compatible(args, *, na_value, scale, aesthetic):
    """ggplot2's ``scale_backward_compatibility`` for a discrete colour
    scale: ``scale`` a function, or a name (``"hue"`` when None,
    ``"viridis"`` the ``viridis_d`` one) of ``scale_<aesthetic>_<name>``,
    called with the arguments it takes; another value is the colours of a
    qualitative scale."""
    import inspect

    from .. import __dict__ as ggplot_names

    if scale is None or isinstance(scale, str):
        key = {"viridis": "viridis_d"}.get(scale or "hue", scale or "hue")
        found = ggplot_names.get(f"scale_{aesthetic}_{key}")
        if found is not None:
            scale = found
    args = {**args, "na_value": na_value}
    if not callable(scale):
        args["type"] = scale
        args["aesthetics"] = aesthetic
        scale = _scale_colour_qualitative
    params = inspect.signature(scale).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        args = {k: v for k, v in args.items() if k in params}
    made = scale(**args)
    _check_scale_type(made, aesthetic, scale_is_discrete=True)
    return made


def _check_scale_type(scale, aesthetic, scale_is_discrete=False) -> None:
    """ggplot2's ``check_scale_type``."""
    from .scale import Scale

    if not isinstance(scale, Scale):
        raise TypeError(
            "The `type` argument must return a continuous scale for the "
            f"{aesthetic} aesthetic.\n✖ The provided object is not a scale function."
        )
    if aesthetic not in scale.aesthetics:
        raise ValueError(
            "The `type` argument must return a continuous scale for the "
            f"{aesthetic} aesthetic.\n✖ The provided scale works with the "
            f"following aesthetics: {', '.join(scale.aesthetics)}."
        )
    if bool(scale.is_discrete()) != scale_is_discrete:
        kinds = (
            ("discrete", "continuous")
            if scale_is_discrete
            else ("continuous", "discrete")
        )
        raise ValueError(
            f"The `type` argument must return a {kinds[0]} scale for the "
            f"{aesthetic} aesthetic.\n✖ The provided scale is {kinds[1]}."
        )


def scale_colour_discrete(
    *, palette=None, aesthetics="colour", na_value="grey50", type=None, **kwargs
):
    """ggplot2's ``scale_colour_discrete``: ``palette`` as a discrete
    palette (``as_discrete_pal``), else the theme's
    ``palette.colour.discrete`` or ``pal_hue()`` when the plot is built.
    ``pal_hue``'s arguments or a ``type`` go to that scale
    (``scale_backward_compatibility``)."""
    from ._palettes import as_discrete_pal

    if any(k in kwargs for k in _HUE_ARGS) or (type is not None and palette is None):
        return _discrete_backward_compatible(
            kwargs, na_value=na_value, scale=type, aesthetic=aesthetics
        )
    return discrete_scale(
        aesthetics,
        palette=None if palette is None else as_discrete_pal(palette),
        na_value=na_value,
        fallback_palette=hue_pal(),
        **kwargs,
    )


def scale_fill_discrete(
    *, palette=None, aesthetics="fill", na_value="grey50", type=None, **kwargs
):
    """ggplot2's ``scale_fill_discrete``."""
    return scale_colour_discrete(
        palette=palette, aesthetics=aesthetics, na_value=na_value, type=type, **kwargs
    )


scale_color_discrete = scale_colour_discrete


def scale_colour_grey(
    name=_WAIVER, *, start=0.2, end=0.8, na_value="red", aesthetics="colour", **kwargs
):
    """ggplot2's ``scale_colour_grey``: ``pal_grey(start, end)``."""
    from ._palettes import pal_grey

    return discrete_scale(
        aesthetics,
        name=name,
        palette=pal_grey(start, end),
        na_value=na_value,
        **kwargs,
    )


def scale_fill_grey(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggplot2's ``scale_fill_grey``."""
    return scale_colour_grey(name, aesthetics=aesthetics, **kwargs)


scale_color_grey = scale_colour_grey


def scale_colour_ordinal(*, type=None, aesthetics="colour", **kwargs):
    """ggplot2's ``scale_colour_ordinal``: ``type`` a scale function
    (``scale_colour_viridis_d`` when None), or colours, evenly along their
    ramp (``pal_ordinal``)."""
    from ._palettes import pal_ordinal

    if type is None:
        type = (
            scale_colour_viridis_d if aesthetics == "colour" else scale_fill_viridis_d
        )
    if callable(type):
        return type(**kwargs)
    return discrete_scale(aesthetics, palette=pal_ordinal(type), **kwargs)


def scale_fill_ordinal(*, type=None, **kwargs):
    """ggplot2's ``scale_fill_ordinal``."""
    return scale_colour_ordinal(type=type, aesthetics="fill", **kwargs)


scale_color_ordinal = scale_colour_ordinal


def scale_colour_colorblind(name=_WAIVER, *, aesthetics="colour", **kwargs):
    """ggthemes' ``scale_colour_colorblind``: the Okabe-Ito 8-colour
    qualitative palette (``colorblind_pal``), distinguishable under common
    colour-vision deficiencies."""
    return discrete_scale(aesthetics, name=name, palette=colorblind_pal(), **kwargs)


def scale_fill_colorblind(name=_WAIVER, *, aesthetics="fill", **kwargs):
    """ggthemes' ``scale_fill_colorblind``."""
    return scale_colour_colorblind(name, aesthetics=aesthetics, **kwargs)


scale_color_colorblind = scale_colour_colorblind

"""scales' palettes and the ones ggplot2 builds on them.

A discrete palette is a callable ``palette(n)`` giving ``n`` values; a
continuous one maps values in [0, 1] to colours or numbers.
"""

from __future__ import annotations

import math

import numpy as np


class Palette:
    """scales' classed palette (``new_continuous_palette``,
    ``new_discrete_palette``): ``fun`` with its class (``kind``,
    ``"continuous"`` or ``"discrete"``), its ``type`` (``"colour"``,
    ``"numeric"``, ``"shape"``, ...), and the number of levels a discrete
    one supports (``nlevels``) or whether a continuous one gives NA for NA
    (``na_safe``); NaN where unknown."""

    __slots__ = ("fun", "kind", "na_safe", "nlevels", "type")

    def __init__(self, fun, kind, type, nlevels=math.nan, na_safe=math.nan):
        if not callable(fun):
            raise TypeError(f"`fun` must be a function, not {fun!r}.")
        self.fun = fun
        self.kind = kind
        self.type = type
        self.nlevels = nlevels
        self.na_safe = na_safe

    def __call__(self, *args, **kwargs):
        return self.fun(*args, **kwargs)


def new_continuous_palette(fun, type, na_safe=math.nan) -> Palette:
    """scales' ``new_continuous_palette``."""
    return Palette(fun, "continuous", type, na_safe=na_safe)


def new_discrete_palette(fun, type, nlevels=math.nan) -> Palette:
    """scales' ``new_discrete_palette``."""
    return Palette(fun, "discrete", type, nlevels=nlevels)


def is_pal(x) -> bool:
    """scales' ``is_pal``."""
    return isinstance(x, Palette)


def is_continuous_pal(x) -> bool:
    """scales' ``is_continuous_pal``."""
    return isinstance(x, Palette) and x.kind == "continuous"


def is_discrete_pal(x) -> bool:
    """scales' ``is_discrete_pal``."""
    return isinstance(x, Palette) and x.kind == "discrete"


def is_colour_pal(x) -> bool:
    """scales' ``is_colour_pal``."""
    return is_pal(x) and palette_type(x) in ("color", "colour")


def is_numeric_pal(x) -> bool:
    """scales' ``is_numeric_pal``."""
    return is_pal(x) and palette_type(x) in ("numeric", "double", "integer")


def palette_nlevels(pal) -> int | None:
    """scales' ``palette_nlevels``: None for NA."""
    v = getattr(pal, "nlevels", math.nan)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return int(v)


def palette_na_safe(pal) -> bool | None:
    """scales' ``palette_na_safe``: False when the palette does not say,
    None for NA."""
    v = getattr(pal, "na_safe", False)
    if isinstance(v, float) and math.isnan(v):
        return None
    return bool(v)


def palette_type(pal) -> str | None:
    """scales' ``palette_type``: None for NA."""
    return getattr(pal, "type", None)


def hcl_to_hex(h: float, c: float, lightness: float) -> str:
    """farver's ``encode_colour(cbind(h, c, l), from = "hcl")`` of one
    colour: ``#RRGGBB``, ``None`` when a coordinate is not finite."""
    from ..._farver import encode_hcl

    return encode_hcl([[h, c, lightness]])[0]


def pal_hue(
    *,
    h: tuple = (15, 375),
    c: float = 100,
    lightness: float = 65,
    h_start: float = 0,
    direction: int = 1,
):
    """scales' ``pal_hue``: ``n`` hues from ``h[1]`` to ``h[2]`` (the last
    dropped when the range is a full turn), turned by ``h_start`` modulo
    360, at chroma ``c`` and luminance ``lightness``, as farver encodes
    HCL; reversed when ``direction`` is -1."""
    from ..._farver import encode_hcl
    from ..._rpow import _r_mod
    from ...R.vector import seq

    h = tuple(float(v) for v in np.atleast_1d(h))
    if len(h) != 2:
        raise ValueError("`h` must have length 2.")
    if np.size(lightness) != 1:
        raise ValueError("`l` must have length 1.")
    if np.size(c) != 1:
        raise ValueError("`c` must have length 1.")

    def palette(n: int) -> list[str]:
        if n == 0:
            raise ValueError("Must request at least one colour from a hue palette.")
        lo, hi = h
        if float(_r_mod(hi - lo, 360.0)) < 1:
            hi = hi - 360 / n
        hues = np.atleast_1d(np.asarray(seq(lo, hi, length_out=n), dtype=float))
        hues = _r_mod(hues + h_start, 360.0)
        rows = np.column_stack(
            [hues, np.full(len(hues), float(c)), np.full(len(hues), float(lightness))]
        )
        pal = encode_hcl(rows)
        return pal[::-1] if direction == -1 else pal

    return new_discrete_palette(palette, "colour", 255)


_OKABE_ITO = (
    "#000000",
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
)


def colorblind_pal():
    """ggthemes' ``colorblind_pal`` — the Okabe-Ito 8-colour qualitative
    palette, designed to be distinguishable under the most common forms
    of colour-vision deficiency. 8 levels max; raises beyond that.
    """
    max_n = len(_OKABE_ITO)

    def palette(n: int) -> list[str]:
        if n > max_n:
            raise ValueError(
                f"Colourblind palette has only {max_n} colours; "
                f"{n} levels were requested."
            )
        return list(_OKABE_ITO[:n])

    return palette


def _seq01(n: int) -> list[float]:
    """``seq(0, 1, length.out = n)``: ``c(0, seq_len(n - 2) * (1/(n - 1)),
    1)``."""
    if n <= 2:
        return [0.0, 1.0][:n]
    by = 1.0 / (n - 1)
    return [0.0] + [k * by for k in range(1, n - 1)] + [1.0]


def colour_ramp(colors, na_color=None, alpha: bool = True):
    """scales' ``colour_ramp``: the colours in CIELAB (farver), each
    channel interpolated linearly (``approxfun``) at equally spaced
    points of [0, 1], back to ``#RRGGBB[AA]``; NA (``None``) outside
    [0, 1] and for NA, or ``na_color``."""
    import numpy as np

    from ..._dispatch import rs_fn
    from ..._farver import decode_lab, encode_lab
    from ...R.vector import approxfun

    colors = list(colors)
    if not colors:
        raise ValueError("Must provide at least one colour to create a colour ramp")
    if len(colors) == 1:
        only = colors[0]

        def one(x):
            v = np.asarray(x, dtype=float)
            return [na_color if np.isnan(e) else only for e in v.ravel()]

        return one
    colors = [c.lower() if isinstance(c, str) else c for c in colors]
    lab_in = decode_lab(colors, na_value="transparent")
    x_in = np.asarray(_seq01(len(colors)))
    opaque = not alpha or bool(np.all(lab_in[:, 3] == 1))
    ramp_rs = rs_fn("colour_ramp_hex")
    if ramp_rs is not None:
        knots = [np.ascontiguousarray(lab_in[:, k]) for k in range(4)]

        def fun(x):
            x = np.ascontiguousarray(np.asarray(x, dtype=float).ravel())
            out = ramp_rs(x_in, *knots[:3], None if opaque else knots[3], x)
            if na_color is not None:
                out = [na_color if o is None else o for o in out]
            return out

        return new_continuous_palette(fun, "colour", na_safe=na_color is not None)

    interp = [approxfun(x_in, lab_in[:, k]) for k in range(3)]
    alpha_interp = None if opaque else approxfun(x_in, lab_in[:, 3])

    def fun(x):
        x = np.asarray(x, dtype=float).ravel()
        lab_out = np.column_stack([f(x) for f in interp])
        a = alpha_interp(x) if alpha_interp is not None else None
        out = encode_lab(lab_out, a)
        if na_color is not None:
            out = [na_color if o is None else o for o in out]
        return out

    return new_continuous_palette(fun, "colour", na_safe=na_color is not None)


def _check_space(space) -> None:
    """scales' ``pal_gradient_n``: a ``space`` other than ``"Lab"`` is
    defunct (lifecycle's ``deprecate_stop``)."""
    if space != "Lab":
        raise ValueError(
            'The `space` argument of `pal_gradient_n()` only supports be "Lab" '
            "as of scales 0.3.0."
        )


def pal_gradient_n(colours, values=None, space="Lab"):
    """scales' ``pal_gradient_n``: :func:`colour_ramp` of ``colours``, the
    values first placed by ``values`` (where each colour sits in [0, 1])
    when given."""
    import numpy as np

    from ...R.vector import approxfun

    _check_space(space)
    ramp = colour_ramp(colours)
    f = None
    if values is not None:
        vals = np.asarray(values, dtype=float)
        f = approxfun(vals, np.asarray(_seq01(len(vals))))

    def fun(x):
        x = np.asarray(x, dtype=float).ravel()
        if x.size == 0:
            return []
        if f is not None:
            x = f(x)
        return ramp(x)

    return new_continuous_palette(fun, "colour", na_safe=False)


def pal_seq_gradient(low: str = "#2B6788", high: str = "#90503F", space="Lab"):
    """scales' ``pal_seq_gradient``: ``pal_gradient_n(c(low, high))``."""
    return pal_gradient_n([low, high], space=space)


def pal_div_gradient(
    low: str = "#2B6788", mid: str = "#CBCBCB", high: str = "#90503F", space="Lab"
):
    """scales' ``pal_div_gradient``: ``pal_gradient_n(c(low, mid,
    high))``."""
    return pal_gradient_n([low, mid, high], space=space)


def rescale_mid(x, to=(0.0, 1.0), from_=None, mid: float = 0.0):
    """scales' ``rescale_mid``: ``mid`` to the middle of ``to``, the
    farther end of ``from_`` to its end."""
    import numpy as np

    from .continuous import _zero_range

    x = np.asarray(x, dtype=float)
    if from_ is None:
        fin = x[~np.isnan(x)]
        from_ = (float(fin.min()), float(fin.max()))
    mean_to = (to[0] + to[1]) / 2
    if _zero_range(*from_) or _zero_range(*to):
        return np.where(np.isnan(x), np.nan, mean_to)
    extent = 2 * max(abs(from_[0] - mid), abs(from_[1] - mid))
    return (x - mid) / extent * (to[1] - to[0]) + mean_to


def mid_rescaler(mid: float, transform="identity"):
    """ggplot2's ``mid_rescaler``: ``rescale_mid`` about ``mid`` under
    ``transform`` (``check_transformation``'s warning when that makes it
    infinite), a rescaler ``f(x, to, from_)``."""
    import numpy as np

    from .transformed import as_transform, transform_column

    tr = as_transform(transform)
    trans_mid = float(transform_column(tr, np.array([float(mid)]))[0])

    def rescaler(x, to=(0.0, 1.0), from_=None):
        return rescale_mid(x, to, from_, trans_mid)

    return rescaler


def col_mix(a, b, amount=0.5) -> list:
    """scales' ``col_mix`` in RGB: farver's decoded channels and alphas
    mixed as ``a * (1 - amount) + b * amount``, encoded by farver (a single
    colour keeps its ``AA``)."""
    import numpy as np

    from ..._farver import decode_rgb, encode_rgb

    a = [a] if isinstance(a, str) else list(a)
    b = [b] if isinstance(b, str) else list(b)
    amt = np.atleast_1d(np.asarray(amount, dtype=float))
    n = max(len(a), len(b), len(amt))
    if np.any((amt < 0) | (amt > 1)):
        raise ValueError("`amount` must be between (0, 1).")
    ca = np.resize(decode_rgb(a), (n, 4)) if len(a) != n else decode_rgb(a)
    cb = np.resize(decode_rgb(b), (n, 4)) if len(b) != n else decode_rgb(b)
    amt = np.resize(amt, n)[:, None]
    new = ca * (1 - amt) + cb * amt
    return encode_rgb(new[:, :3], alpha=new[:, 3])


def pal_binned(palette):
    """ggplot2's ``pal_binned``: ``palette(length(x))``, one colour per
    bin of a binned scale."""

    def pal(x) -> list:
        return palette(len(x))

    return pal


def pal_viridis(alpha=1.0, begin=0.0, end=1.0, direction=1, option="D"):
    """scales ``pal_viridis``: ``n`` colours of viridisLite's
    ``viridis(n, alpha, begin, end, direction, option)``."""
    from ..._viridis import viridis

    def palette(n: int) -> list[str]:
        return viridis(n, alpha, begin, end, direction, option)

    return new_discrete_palette(palette, "colour", 255)


def pal_grey(start: float = 0.2, end: float = 0.8) -> Palette:
    """scales' ``pal_grey``: grDevices' ``grey.colors(n, start, end)``."""
    from ..._rpalettes import grey_colors

    def palette(n: int) -> list[str]:
        return grey_colors(n, start=start, end=end)

    return new_discrete_palette(palette, "colour", 255)


def _brewer_pal(n: int, name: str) -> list[str]:
    """RColorBrewer's ``brewer.pal``: the palette's ``n``-colour scheme,
    its 3-colour one for fewer, its largest for more, each with
    RColorBrewer's warning."""
    import warnings

    from ._brewer import PALETTES

    if name not in PALETTES:
        raise ValueError(f"{name} is not a valid palette name for brewer.pal\n")
    max_n = len(PALETTES[name]) + 2
    if n < 3:
        warnings.warn(
            "minimal value for n is 3, returning requested palette with 3 "
            "different levels\n",
            UserWarning,
            stacklevel=2,
        )
        return list(PALETTES[name][0])
    if n > max_n:
        warnings.warn(
            f"n too large, allowed maximum for palette {name} is {max_n}\n"
            "Returning the palette you asked for with that many colors\n",
            UserWarning,
            stacklevel=2,
        )
        return list(PALETTES[name][-1])
    return list(PALETTES[name][n - 3])


def _pal_name(palette, type_: str):
    """scales' ``pal_name``: a palette's name, or the ``palette``-th of
    ``type_``'s (``match.arg`` against ``div``, ``qual``, ``seq``)."""
    import warnings

    from ._brewer import DIV, QUAL, SEQ

    if isinstance(palette, str):
        if palette not in DIV + QUAL + SEQ:
            warnings.warn(f'Unknown palette: "{palette}"', UserWarning, stacklevel=3)
            palette = "Greens"
        return palette
    choices = {"div": DIV, "qual": QUAL, "seq": SEQ}
    matches = [k for k in choices if k.startswith(type_)] if type_ else []
    if type_ in choices:
        matches = [type_]
    if len(matches) != 1:
        raise ValueError("'arg' should be one of “div”, “qual”, “seq”")
    names = choices[matches[0]]
    k = int(palette)
    return names[k - 1] if 1 <= k <= len(names) else "NA"


def pal_brewer(type: str = "seq", palette=1, direction: int = 1):
    """scales' ``pal_brewer``: ``brewer.pal(n, name)`` cut or padded with
    NA to ``n`` colours, reversed when ``direction`` is -1."""
    import warnings

    name = _pal_name(palette, type)

    def pal(n: int) -> list:
        if n < 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cols = _brewer_pal(n, name)
        else:
            cols = _brewer_pal(n, name)
        cols = [cols[i] if i < len(cols) else None for i in range(max(n, 0))]
        if direction == -1:
            cols = cols[::-1]
        return cols

    from ._brewer import PALETTES

    nlevels = len(PALETTES[name]) + 2 if name in PALETTES else math.nan
    return new_discrete_palette(pal, "colour", nlevels)


def pal_rescale(range: tuple = (0.1, 1.0)):
    """scales' ``pal_rescale``: ``rescale(x, range, c(0, 1))``, [0, 1]
    linearly onto ``range``."""
    lo, hi = float(range[0]), float(range[1])

    def palette(values) -> list[float]:
        v = np.asarray(values, dtype=float)
        return (lo + v * (hi - lo)).tolist()

    return new_continuous_palette(palette, "numeric", na_safe=False)


def pal_area(range: tuple = (1.0, 6.0)):
    """scales' ``pal_area``: ``rescale(sqrt(x), range, c(0, 1))``, so a
    point's area tracks the value."""
    lo, hi = float(range[0]), float(range[1])

    def palette(values) -> list[float]:
        with np.errstate(invalid="ignore"):
            v = np.sqrt(np.asarray(values, dtype=float))
        return (v * (hi - lo) + lo).tolist()

    return new_continuous_palette(palette, "numeric")


def abs_area(max_: float):
    """scales' ``abs_area``: ``rescale(sqrt(abs(x)), c(0, max), c(0,
    1))``."""
    import numpy as np

    def palette(values) -> list[float]:
        return (np.sqrt(np.abs(np.asarray(values, dtype=float))) * float(max_)).tolist()

    return palette


def rescale_max(x, to=(0.0, 1.0), from_=None):
    """scales' ``rescale_max``: ``x / from[2] * to[2]``, ``from`` the range
    of ``x`` by default."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    if from_ is None:
        from_ = (np.nanmin(x), np.nanmax(x))
    return x / float(from_[1]) * float(to[1])


def _is_character(x) -> bool:
    """An R character vector: a string, or a sequence of strings and NAs
    with at least one string."""
    if isinstance(x, str):
        return True
    if isinstance(x, (list, tuple)):
        vals = [v for v in x if v is not None]
        return bool(vals) and all(isinstance(v, str) for v in vals)
    return False


def as_continuous_pal(x):
    """scales' ``as_continuous_pal``: a discrete colour palette as the
    :func:`colour_ramp` of its ``nlevels`` colours, a discrete numeric one
    interpolated between them; another function as it is; several colours
    as their ramp, one name as that palette (:func:`get_palette`)."""
    if is_discrete_pal(x):
        nlevels = palette_nlevels(x)
        if nlevels is None:
            raise ValueError(
                "Cannot convert `x` to continuous palette.\n"
                "ℹ Unknown number of supported levels."
            )
        kind = palette_type(x)
        if kind in ("color", "colour"):
            return colour_ramp(x(nlevels))
        if kind == "numeric":
            from ...R.vector import approxfun, seq

            fun = approxfun(seq(0.0, 1.0, length_out=nlevels), x(nlevels))
            return new_continuous_palette(fun, "numeric", na_safe=False)
        raise ValueError(
            f"Don't know how to convert a discrete {kind} palette to a "
            "continuous palette."
        )
    if callable(x):
        return x
    if _is_character(x):
        values = [x] if isinstance(x, str) else list(x)
        if len(values) > 1:
            return colour_ramp(values)
        return as_continuous_pal(get_palette(values[0]))
    raise ValueError("Cannot convert `x` to a continuous palette.")


def _guess_pal_type(values) -> str:
    """scales' ``guess_pal_type``: numbers are ``"numeric"``, colours
    (``#`` and 3, 4, 6 or 8 hex digits, or a name of ``colors()``)
    ``"colour"``, anything else its type."""
    import re

    from ..._rcolor import _COLOR_NAMES

    vals = [v for v in values if v is not None]
    if vals and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        for v in vals
    ):
        return "numeric"
    pattern = re.compile(r"^#(([0-9A-Fa-f]{2}){3,4}|([0-9A-Fa-f]){3,4})$")
    if all(
        isinstance(v, str) and (pattern.match(v) or v in _COLOR_NAMES) for v in values
    ):
        return "colour"
    if all(isinstance(v, bool) for v in vals):
        return "logical"
    return "character"


def pal_manual(values, type=None) -> Palette:
    """scales' ``pal_manual``: the first ``n`` of ``values``, missing past
    them, with scales' warning when ``n`` is more than there are; its type
    guessed from the values unless given."""
    values = list(values)

    def fun(n: int) -> list:
        if n > len(values):
            import warnings

            warnings.warn(
                f"This manual palette can handle a maximum of {len(values)} "
                f"values. You have supplied {n}",
                UserWarning,
                stacklevel=2,
            )
        return values[:n] + [None] * max(n - len(values), 0)

    return new_discrete_palette(
        fun, _guess_pal_type(values) if type is None else type, len(values)
    )


def as_discrete_pal(x):
    """scales' ``as_discrete_pal``: a continuous palette as ``n`` values at
    ``seq(0, 1, length.out = n)``; another function as it is; several
    colours as :func:`pal_manual`, one name as that palette
    (:func:`get_palette`)."""
    if is_continuous_pal(x):
        from ...R.vector import seq

        def fun(n: int):
            return x(seq(0.0, 1.0, length_out=n))

        return new_discrete_palette(fun, palette_type(x), 255)
    if callable(x):
        return x
    if _is_character(x):
        values = [x] if isinstance(x, str) else list(x)
        if len(values) > 1:
            return pal_manual(values)
        return as_discrete_pal(get_palette(values[0]))
    raise ValueError("Cannot convert `x` to a discrete palette.")


class _Lazy:
    """A registered palette made on its first lookup."""

    __slots__ = ("make",)

    def __init__(self, make):
        self.make = make


_KNOWN_PALETTES: dict = {}


def _init_palettes() -> None:
    """scales' ``init_palettes``: grDevices' HCL palettes (each the colour
    ramp of its 31 colours), its base palettes, viridisLite's, ColorBrewer's,
    then ``grey`` and ``hue`` as palette factories; a later name replaces
    an earlier one."""
    from ..._rpalettes import hcl_colors, hcl_pals, palette_colors, palette_pals
    from ._brewer import DIV, QUAL, SEQ

    known = _KNOWN_PALETTES
    for name in hcl_pals():
        known[name.lower()] = _Lazy(
            lambda name=name: colour_ramp(hcl_colors(31, palette=name))
        )
    for name in palette_pals():
        known[name.lower()] = pal_manual(palette_colors(palette=name), type="colour")
    for name in (
        "magma",
        "inferno",
        "plasma",
        "viridis",
        "cividis",
        "rocket",
        "mako",
        "turbo",
    ):
        known[name] = pal_viridis(option=name)
    for name in DIV + QUAL + SEQ:
        known[name.lower()] = pal_brewer(palette=name)
    known["grey"] = pal_grey
    known["hue"] = hue_pal


def _registry() -> dict:
    if not _KNOWN_PALETTES:
        _init_palettes()
    return _KNOWN_PALETTES


def get_palette(name: str, **kwargs):
    """scales' ``get_palette``: the palette registered as ``name`` (case
    ignored); a function that is not a palette is a factory, called with
    ``kwargs``; colours become :func:`pal_manual`."""
    key = name.lower()
    known = _registry()
    if key not in known:
        raise ValueError(f"Unknown palette: {key}")
    pal = known[key]
    if isinstance(pal, _Lazy):
        pal = known[key] = pal.make()
    if callable(pal) and not is_pal(pal):
        try:
            pal = pal(**kwargs)
        except Exception as cnd:
            raise ValueError(f"Failed to interpret {key} as palette.") from cnd
    if _is_character(pal):
        pal = pal_manual([pal] if isinstance(pal, str) else pal, type="colour")
    if is_pal(pal):
        return pal
    raise ValueError(f"Failed to interpret {key} as palette.")


def set_palette(name: str, palette, warn_conflict: bool = True) -> None:
    """scales' ``set_palette``: register ``palette`` (a function or
    colours) as ``name``, warning when that replaces one."""
    import warnings

    key = name.lower()
    if not callable(palette) and not _is_character(palette):
        raise TypeError(
            "The `palette` argument must be a <function> or <character> vector."
        )
    known = _registry()
    if warn_conflict and key in known:
        warnings.warn(
            f'Overwriting pre-existing "{key}" palette.', UserWarning, stacklevel=2
        )
    known[key] = palette


def palette_names() -> list[str]:
    """scales' ``palette_names``."""
    return list(_registry())


def reset_palettes() -> None:
    """scales' ``reset_palettes``."""
    _KNOWN_PALETTES.clear()
    _init_palettes()


def _seq_pal(lo: float, hi: float, sqrt: bool = False):
    """The palette ``function(n) seq(lo, hi, length.out = n)``, or its
    square roots."""
    from ...R.vector import seq

    def palette(n: int) -> list[float]:
        v = np.atleast_1d(np.asarray(seq(lo, hi, length_out=n), dtype=float))
        return (np.sqrt(v) if sqrt else v).tolist()

    return palette


def fallback_palette_discrete(aesthetic: str):
    """ggplot2's ``fallback_palette_discrete``: the default palette of a
    discrete scale for ``aesthetic``, None for one without."""
    if aesthetic in ("colour", "fill"):
        return pal_hue()
    if aesthetic == "alpha":
        return _seq_pal(0.1, 1.0)
    if aesthetic == "linewidth":
        return _seq_pal(2.0, 6.0)
    if aesthetic == "linetype":
        return pal_linetype()
    if aesthetic == "shape":
        return pal_shape()
    if aesthetic == "size":
        return _seq_pal(4.0, 36.0, sqrt=True)
    return None


def fallback_palette_continuous(aesthetic: str):
    """ggplot2's ``fallback_palette_continuous``: the default palette of a
    continuous or binned scale for ``aesthetic``, None for one without."""
    if aesthetic in ("colour", "fill"):
        return pal_seq_gradient("#132B43", "#56B1F7")
    if aesthetic == "alpha":
        return pal_rescale((0.1, 1.0))
    if aesthetic == "linewidth":
        return pal_rescale((1.0, 6.0))
    if aesthetic == "linetype":
        return pal_binned(pal_linetype())
    if aesthetic == "shape":
        return pal_binned(pal_shape())
    if aesthetic == "size":
        return pal_area()
    return None


def validate_fallback_palette(pal, fallback, aesthetics, discrete: bool = False):
    """ggplot2's ``validate_fallback_palette``: the palette when there is
    one, else the given fallback function, else the aesthetic's default
    (:func:`fallback_palette_discrete` or :func:`fallback_palette_continuous`);
    an error when there is none."""
    if pal is not None or callable(fallback):
        return pal if pal is not None else fallback
    from ..aes import _canon

    aes = _canon(aesthetics if isinstance(aesthetics, str) else aesthetics[0])
    found = (
        fallback_palette_discrete(aes) if discrete else fallback_palette_continuous(aes)
    )
    if found is not None:
        return found
    raise ValueError("When `palette = NULL`, the `fallback.palette` must be defined.")


def pal_identity():
    """scales' ``pal_identity``: the values as they are."""

    def palette(x):
        return x

    return palette


def pal_ordinal(colours, na_color="grey50", alpha: bool = True):
    """ggplot2's ``pal_ordinal``: ``n`` colours evenly along
    ``colour_ramp(colours)``."""
    from ...R.vector import seq

    ramp = colour_ramp(colours, na_color=na_color, alpha=alpha)

    def palette(n: int) -> list:
        return ramp(np.atleast_1d(np.asarray(seq(0.0, 1.0, length_out=n), dtype=float)))

    return palette


def pal_qualitative(type, h=(15, 375), c=100, lightness=65, h_start=0, direction=1):
    """ggplot2's ``pal_qualitative``: of the colour sets ``type`` (one, or a
    list of them), the shortest with ``n`` colours, else ``pal_hue``'s."""
    sets = (
        [type]
        if isinstance(type, str)
        or (isinstance(type, (list, tuple)) and all(isinstance(v, str) for v in type))
        else list(type)
    )
    sets = [[v] if isinstance(v, str) else list(v) for v in sets]
    if not all(all(isinstance(c_, str) for c_ in v) for v in sets):
        raise TypeError(
            "`type` must be a character vector or list of character vectors"
        )
    lengths = [len(v) for v in sets]

    def palette(n: int) -> list:
        if max(lengths) < n:
            return pal_hue(
                h=h, c=c, lightness=lightness, h_start=h_start, direction=direction
            )(n)
        fits = [k for k, m in enumerate(lengths) if m >= n]
        return list(sets[min(fits, key=lambda k: lengths[k])])

    return palette


def alpha_pal(range_: tuple = (0.1, 1.0)):
    """Linear rescale into alpha-friendly range. ggplot2 default is (0.1, 1)."""
    return pal_rescale(range_)


def pal_shape(solid: bool = True):
    """scales' ``pal_shape`` (pal-shape.r): the ``pch`` 16, 17, 15, 3, 7, 8
    (``solid``) or 1, 2, 0, 3, 7, 8, missing past the sixth, with its
    warning when more than six are asked for."""
    values = (16, 17, 15, 3, 7, 8) if solid else (1, 2, 0, 3, 7, 8)

    def palette(n: int) -> list:
        if n > 6:
            import warnings

            warnings.warn(
                "The shape palette can deal with a maximum of 6 discrete values "
                "because more than 6 becomes difficult to discriminate\n"
                f"ℹ you have requested {n} values. Consider specifying shapes "
                "manually if you need that many of them.",
                UserWarning,
                stacklevel=2,
            )
        return [values[i] if i < 6 else None for i in range(max(n, 0))]

    return new_discrete_palette(palette, "shape", 6)


_DEFAULT_LINETYPES = [
    "solid",
    "22",
    "42",
    "44",
    "13",
    "1343",
    "73",
    "2262",
    "12223242",
    "F282",
    "F4448444",
    "224282F2",
    "F1",
]


def pal_linetype() -> Palette:
    """scales' ``pal_linetype``: ``pal_manual`` of its 13 dash patterns,
    typed ``"linetype"``."""
    return pal_manual(_DEFAULT_LINETYPES, "linetype")


area_pal = pal_area
brewer_pal = pal_brewer
div_gradient_pal = pal_div_gradient
gradient_n_pal = pal_gradient_n
grey_pal = pal_grey
hue_pal = pal_hue
identity_pal = pal_identity
linetype_pal = pal_linetype
manual_pal = pal_manual
rescale_pal = pal_rescale
seq_gradient_pal = pal_seq_gradient
shape_pal = pal_shape
viridis_pal = pal_viridis

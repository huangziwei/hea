"""ggplot2's guides (guides-.R, guide-.R, guide-legend.R,
guide-colorbar.R, guide-colorsteps.R, guide-none.R): each non-position
aesthetic's guide (``Guides$setup``), its key and title, the guides with
the same ``{order}_{hash}`` merged (``Guides$merge``), the layers each
legend draws (``process_layers``), and the colourbars' drawing. The
legends are drawn by :mod:`._guide_legend` and each position's guides
packed into a box by :func:`._block._guide_boxes`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from .._rmath1 import r_cos, r_sin
from ._util import (
    _WAIVER,
    DEPRECATED,
    aes_size,
    deprecate_warn,
    is_waiver,
    r_color,
)
from .scales.color_continuous import ScaleContinuousColor, ScaleContinuousIdentity
from .scales.discrete import ScaleDiscreteIdentity
from .theme import element_rect, element_text

_PT_PER_MM = 72.27 / 25.4


_LEGEND_AES = ("colour", "fill", "shape", "linetype", "size", "linewidth", "alpha")


@dataclass
class LegendGroup:
    """One legend block: title plus N entries, where each entry has values
    for each aesthetic in ``aes_values``."""

    title: str
    levels: list = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    aes_values: dict = field(default_factory=dict)
    aes_names: list[str] = field(default_factory=list)
    # ``guide_legend(override.aes)``, over the key data
    override_aes: dict = field(default_factory=dict)
    # the legend's guide, its first aesthetic's as ``Guides$merge`` keeps it
    guide: Any = None
    # ``params$hash`` (rlang's ``hash`` of ``title``, ``key$.label`` and
    # ``name``), its first aesthetic's
    hash: str = ""
    order: int = 0
    # whether the key's ``.value`` is discrete (its first scale's)
    discrete: bool = True
    # ``get_layer_key``'s ``decor``: a :class:`LayerKey` per layer drawn
    decor: list = field(default_factory=list)
    # ``Guide$draw``'s position and direction, ``setup_params``' rows and
    # columns, and the elements (:func:`._guide_legend.legend_elements`)
    position: str = "right"
    direction: str = "vertical"
    dims: tuple = (1, 1)
    elements: Any = None
    # ``"bins"`` for a :class:`GuideBins`: its keys are the bins and then
    # NA, its labels and ``values`` (``.value``) are at the bins' edges, and
    # ``show_limits`` says whether to label the first and last edge
    kind: str = "legend"
    values: list = field(default_factory=list)
    show_limits: tuple = (False, False)


@dataclass
class LayerKey:
    """One layer's part of a legend's keys, ``get_layer_key``'s ``decor``
    entry: its geom's ``draw_key`` (``key_glyph``: the name of a
    ``draw_key_*`` function, or a function of the key's data, ``params``
    and size in mm returning a :class:`._guide_legend.KeyGlyph`), the key
    data (each column's values over the breaks), whether each key draws it
    (``.draw``, None for all) and ``params``, ``c(computed_geom_params,
    computed_stat_params)``."""

    draw_key: Any
    data: dict
    draw: list | None
    params: dict


def guide_title(guide, scale, build_output, aes_name):
    """A guide's title as ``Guide$extract_params`` makes it:
    ``make_title`` of the guide's ``title`` (none set is a waiver), the
    scale's name and the plot's label for the aesthetic; None for no
    title."""
    from .labels import make_title, scale_title

    labels = getattr(build_output, "labels", None) or {}
    return make_title(
        getattr(guide, "title", _WAIVER), scale_title(scale), labels.get(aes_name)
    )


def legend_titles(plot, build_output) -> dict:
    """Each legend's title by aesthetic, a merged legend's for each of its
    aesthetics, as ``get_labs`` lists them."""
    out: dict = {}
    for group in build_legend_groups(plot, build_output):
        for aes_name in group.aes_names:
            out[aes_name] = group.title
    for spec in build_colorbar_specs(plot, build_output):
        out.setdefault(spec.aesthetic, spec.title)
    return out


def _legend_key(scale):
    """``Guide$extract_key``: ``(breaks, labels, mapped)``, a discrete
    scale's breaks labelled by ``get_labels``, a continuous scale's those
    of :func:`_extract_key`, each mapped by ``scale$map``; the labels None
    for none, None an ``NA`` label. None without breaks."""
    if scale.is_discrete():
        breaks, pos = scale.get_breaks()
        if not breaks:
            return None
        labels = scale.get_labels(breaks, pos)
        mapped = scale.map(pl.Series(breaks)).to_list()
    else:
        key = _extract_key(scale)
        if key is None:
            return None
        values, labels = key
        breaks = values.tolist()
        mapped = list(scale.map(np.asarray(values, dtype=float)))
    return breaks, None if labels is None else list(labels), mapped


def build_legend_groups(plot, build_output) -> list[LegendGroup]:
    """One :class:`LegendGroup` per legend, as ggplot2's ``Guides$build``
    makes them: each non-position aesthetic whose guide
    (:func:`setup_guides`) is a :class:`GuideLegend` keyed by
    :func:`_legend_key`, reversed with ``reverse`` (``extract_params``);
    legends with the same :func:`guide_sort_key` (``order`` and the hash
    of ``title``, ``key$.label`` and ``name``) merged, their keys side by
    side and their ``override.aes`` joined, a duplicated one ignored with
    ggplot2's warning; one that no layer shows dropped
    (``process_layers``); in the keys' sorted order.
    """
    import warnings

    from .._rhash import r_character, r_list, rlang_hash

    if build_output.legend_groups is not None:
        return build_output.legend_groups
    guides_ = setup_guides(plot, build_output)
    groups: dict[tuple, LegendGroup] = {}
    for aes_name, scale in build_output.scales.items():
        if aes_name in ("x", "y"):
            continue
        guide = guides_.get(aes_name)
        if not isinstance(guide, GuideLegend):
            continue
        bins = None
        if isinstance(guide, GuideBins):
            bins = _bins_key(scale, guide)
            if bins is None:
                continue
            mapped, labels, values, show_limits = bins
            breaks = values
        else:
            key = _legend_key(scale)
            if key is None:
                continue
            breaks, labels, mapped = key
            if guide.reverse:
                breaks, mapped = breaks[::-1], mapped[::-1]
                labels = None if labels is None else labels[::-1]
        override = dict(guide.override_aes or {})
        title = guide_title(guide, scale, build_output, aes_name)
        hash_ = rlang_hash(
            r_list([_r_title(title), _r_labels(labels), r_character([guide.name])])
        )
        sort_key = guide_sort_key(guide.order, hash_)
        group = groups.get(sort_key)
        if group is None:
            shown = [
                "NA" if v is None else str(v)
                for v in (labels if labels is not None else [""] * len(breaks))
            ]
            group = groups[sort_key] = LegendGroup(
                title=title,
                levels=list(breaks),
                labels=shown,
                guide=guide,
                override_aes=override,
                hash=hash_,
                order=guide.order,
                discrete=scale.is_discrete() and bins is None,
            )
            if bins is not None:
                group.kind = "bins"
                group.values = list(values)
                group.show_limits = show_limits
        else:
            if any(k in group.override_aes for k in override):
                warnings.warn(
                    "Duplicated `override.aes` is ignored.", UserWarning, stacklevel=3
                )
            group.override_aes = {**override, **group.override_aes}
        group.aes_values[aes_name] = mapped
        group.aes_names.append(aes_name)

    from ._guide_legend import legend_dims, legend_elements

    theme_ = _plot_theme(plot)
    default_pos = _default_position(theme_)
    out: list[LegendGroup] = []
    for _, group in sorted(groups.items()):
        keys = _layer_keys(plot, build_output, group)
        if not keys:
            continue
        group.decor = [k for _, k in keys]
        guide = group.guide
        group.position, group.direction = guide_position_direction(
            guide, theme_, default_pos
        )
        if group.kind == "bins":
            group.dims = (1, 1)
        else:
            group.dims = legend_dims(
                len(group.levels), guide.nrow, guide.ncol, group.direction
            )
        group.elements = legend_elements(guide, theme_, group.direction)
        out.append(group)
    build_output.legend_groups = out
    return out


def _plot_theme(plot):
    """The plot's complete theme (``plot_theme``)."""
    from .theme import plot_theme

    return plot_theme(plot._theme) if hasattr(plot, "_theme") else plot.theme


def _default_position(theme_) -> str:
    """``Guides$assemble``'s default position: ``legend.position``, right
    without one, ``"inside"`` for coordinates."""
    pos = theme_.elements.get("legend.position") or "right"
    return pos if isinstance(pos, str) else "inside"


def guide_position_direction(guide, theme_, default_pos) -> tuple[str, str]:
    """A guide's position (its own, else ``default_pos``) and direction
    (its own, its theme's ``legend.direction`` as ``new_guide`` takes it,
    the plot's ``legend.direction``, else horizontal at the top or bottom
    and vertical elsewhere), as ``Guides$draw`` gives them to
    ``Guide$draw``."""
    from ._util import arg_match0

    position = guide.position or default_pos
    direction = guide.direction
    if direction is None and guide.theme is not None:
        direction = guide.theme.elements.get("legend.direction")
    if direction is None:
        direction = theme_.elements.get("legend.direction")
    if direction is None:
        direction = "horizontal" if position in ("top", "bottom") else "vertical"
    return position, arg_match0(direction, ["horizontal", "vertical"], "direction")


def _layer_list(values, i: int) -> dict:
    """``values[i]`` of a per-layer list, empty when there is none."""
    if values is None or i >= len(values):
        return {}
    return values[i] or {}


def _layer_params(plot, build_output, i: int) -> dict:
    """``c(layer$computed_geom_params, layer$computed_stat_params)`` of the
    ``i``-th layer as ``draw_key`` looks a name up in it: a geom parameter
    before the stat's."""
    return {
        **_layer_list(getattr(build_output, "stat_params", None), i),
        **_layer_list(getattr(build_output, "geom_params", None), i),
    }


def _draw_key_name(layer):
    """The layer's key glyph: ``key_glyph`` given to the layer, else its
    geom's; one of the ``draw_key_*`` functions by its name, any other
    function as it is."""
    from ._guide_legend import DRAW_KEYS

    glyph = (getattr(layer, "geom_params", None) or {}).get("key_glyph")
    if glyph is None:
        return getattr(layer.geom, "key_glyph", "point")
    if callable(glyph):
        name = next((k for k, fn in DRAW_KEYS.items() if fn is glyph), None)
        return glyph if name is None else name
    return str(glyph)


def _include_layer_in_guide(layer, matched) -> bool:
    """ggplot2's ``include_layer_in_guide``: a layer matching some of the
    guide's aesthetics is included unless ``show_legend`` is False (a dict
    of them by aesthetic: unless every matched one it names is False); one
    matching none only with ``show_legend=True``. A ``show_legend`` that
    is not logical warns and is set False."""
    import warnings

    from .aes import _canon

    show = layer.show_legend
    if isinstance(show, dict):
        values = list(show.values())
    else:
        values = [show]
    if not all(v is None or isinstance(v, (bool, np.bool_)) for v in values):
        warnings.warn(
            "`show.legend` must be a logical vector.", UserWarning, stacklevel=4
        )
        layer.show_legend = False
        return False
    if matched:
        if isinstance(show, dict):
            named = {_canon(k): v for k, v in show.items()}
            picked = [named[a] for a in matched if named.get(a) is not None]
            return len(picked) == 0 or any(picked)
        return show is None or bool(show)
    return show is not None and not isinstance(show, dict) and bool(show)


def _guide_layers(plot, build_output, aes_names) -> list[tuple[int, Any, list]]:
    """``GuideLegend$process_layers``' layers: each layer with the guide's
    aesthetics it matches (:func:`_matched_aes`), when
    :func:`_include_layer_in_guide` includes it, in the plot's order."""
    out = []
    for i, layer in enumerate(plot.layers):
        mapping = _layer_list(build_output.layer_mappings, i)
        aes_params = _layer_list(build_output.layer_aes_params, i)
        matched = [a for a in aes_names if _matched_aes(layer, mapping, aes_params, a)]
        if _include_layer_in_guide(layer, matched):
            out.append((i, layer, matched))
    return out


def _layer_keys(plot, build_output, group) -> list[tuple[int, LayerKey]]:
    """``GuideLegend$get_layer_key`` for each of :func:`_guide_layers`: the
    key's columns the layer matches, through ``compute_geom_2`` (the
    geom's defaults, the layer's ``after_scale()`` modifiers and its
    aesthetics set to one value), ``keep_key_data``'s ``.draw`` (when it
    matches any) and ``override.aes``."""
    from .build import _use_defaults

    n = len(group.levels)
    out = []
    for i, layer, matched in _guide_layers(plot, build_output, group.aes_names):
        columns = [pl.Series(".id", list(range(1, n + 1)))]
        columns += [pl.Series(a, group.aes_values[a], strict=False) for a in matched]
        key = pl.DataFrame(columns)
        single = {
            k: v
            for k, v in _layer_list(build_output.layer_aes_params, i).items()
            if aes_size(v) == 1
        }
        modifiers = _layer_list(getattr(build_output, "modifiers", None), i)
        key = _use_defaults(
            key, layer.geom, single, modifiers, plot.plot_env, _plot_theme(plot)
        )
        draw = None
        if matched:
            unmapped = getattr(build_output, "unmapped", None)
            data = unmapped[i] if unmapped is not None else build_output.data[i]
            draw = _keep_key_data(group, data, matched, layer.show_legend)
        data = {c: key[c].to_list() for c in key.columns if c != ".id"}
        _modify_list(data, group.override_aes, n)
        out.append(
            (
                i,
                LayerKey(
                    draw_key=_draw_key_name(layer),
                    data=data,
                    draw=draw,
                    params=_layer_params(plot, build_output, i),
                ),
            )
        )
    return out


def _modify_list(data: dict, override: dict, n: int) -> None:
    """``modify_list(key, override.aes)``: each override replaces its
    column, recycled to the ``n`` keys as ``[[<-.data.frame`` recycles
    (a length dividing ``n``), else R's error."""
    for name, value in override.items():
        values = (
            list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
        )
        m = len(values)
        if m != n and (m == 0 or m > n or n % m):
            raise ValueError(f"replacement has {m} rows, data has {n}")
        data[name] = [values[j % m] for j in range(n)]


def _keep_key_data(group, data, aes, show) -> list | bool:
    """ggplot2's ``keep_key_data``: with ``show_legend`` None (``NA``) for
    the matched aesthetics, a discrete key draws a layer's glyph only for
    the values in the layer's data (an ``NA`` key when some data lies
    outside the keys); every key without one, or with one True, and none
    when False."""
    n = len(group.levels)
    if not group.discrete:
        return True
    if isinstance(show, dict):
        from .aes import _canon

        named = {_canon(k): v for k, v in show.items()}
        aes = [a for a in aes if a in named]
        shows = [named[a] for a in aes]
    else:
        shows = [show] * len(aes)
    if not shows or any(v is True for v in shows):
        return True
    if all(v is False for v in shows):
        return False
    aes = [a for a, v in zip(aes, shows) if v is None]
    match = [c for c in data.columns if c in aes]
    if not match:
        return True
    keep = [False] * n
    for column in match:
        found = _r_in(group.levels, data[column].to_list())
        keep = [k or f for k, f in zip(keep, found)]
    is_na = [j for j, v in enumerate(group.levels) if _is_na(v) and not keep[j]]
    if is_na:
        na_keep = False
        for column in match:
            na_keep = na_keep or not all(_r_in(data[column].to_list(), group.levels))
        for j in is_na:
            keep[j] = na_keep
    return keep


def _r_in(x, table) -> list[bool]:
    """R's ``x %in% table``: compared as character when either holds
    strings, else as numbers; ``NA`` matches ``NA``."""
    strings = any(isinstance(v, str) for v in (*x, *table))

    def norm(v):
        if strings:
            if isinstance(v, (bool, np.bool_)):
                return "TRUE" if v else "FALSE"
            if isinstance(v, (int, np.integer)):
                return str(int(v))
            if isinstance(v, (float, np.floating)):
                return format(float(v), ".15g")
            return str(v)
        return float(v)

    has_na = any(_is_na(v) for v in table)
    pool = {norm(v) for v in table if not _is_na(v)}
    return [has_na if _is_na(v) else norm(v) in pool for v in x]


def _matched_aes(layer, mapping, aes_params, aes_name: str) -> bool:
    """ggplot2's ``matched_aes`` for one aesthetic: the layer's computed
    mapping or its stat's ``default_aes`` names it, its geom draws it (its
    required aesthetics and ``default_aes``, with ``size`` for a geom that
    renames it when the layer has no ``linewidth``), and the layer does
    not set it as a parameter."""
    stat = getattr(layer, "stat", None)
    geom = getattr(layer, "geom", None)
    if stat is None or geom is None:
        return False
    names = {
        *mapping,
        *getattr(stat, "default_aes_constant", ()),
        *getattr(stat, "default_aes_after_stat", {}),
        *getattr(stat, "default_aes_after_scale", {}),
    }
    if aes_name not in names:
        return False
    drawn = {a for r in getattr(geom, "required_aes", ()) for a in r.split("|")} | set(
        getattr(geom, "default_aes", {}) or {}
    )
    if (
        getattr(geom, "rename_size", False)
        and "size" in names
        and "linewidth" not in names
    ):
        drawn.add("size")
    given = {**(getattr(layer, "geom_params", None) or {}), **aes_params}
    return aes_name in drawn and aes_name not in given


@dataclass
class _ColourbarElements:
    """A colourbar's elements as ``setup_elements`` and
    ``override_elements`` resolve them, lengths in inches: the bar's cell,
    the ticks (None when blank) and their two sides' lengths, the frame
    (None when blank), the labels' and title's text and positions, the
    padding (``legend.margin``: top, right, bottom, left) and the
    background (None when blank)."""

    bar_width: float
    bar_height: float
    ticks: Any
    ticks_length: tuple
    frame: Any
    text: Any
    title: Any
    text_position: str
    title_position: str
    padding: tuple
    background: Any


@dataclass
class ColorbarSpec:
    """A colour or fill scale's ``guide_colourbar`` or ``guide_coloursteps``
    as ``Guide$draw`` resolves it: the bar's cells (``decor``: their
    colours, a gradient's stops, the steps' extents on [0, 1]), the key
    (each label's position along the bar on [0, 1], and the ticks'
    positions after ``draw_lim``), the guide's position and direction, and
    its elements."""

    title: Any
    aesthetic: str
    colours: list
    ticks: list
    labels: list
    tick_pos: list = field(default_factory=list)
    # "raster", "rectangles" or "gradient" for a colourbar, "steps" for
    # coloursteps
    display: str = "raster"
    # a gradient's stop for each colour
    stops: list = field(default_factory=list)
    # each step's (min, max)
    bins: list = field(default_factory=list)
    position: str = "right"
    direction: str = "vertical"
    elements: _ColourbarElements | None = None
    # ``params$hash`` (rlang's ``hash`` of ``title``, ``key$.label``,
    # ``decor`` and ``name``)
    hash: str = ""
    order: int = 0


def _r_title(title):
    """A guide's title as R holds it for ``hash``: ``NULL``, or a string,
    with ``fallback = TRUE`` for a fallback label."""
    from .._rhash import NULL, r_character, r_logical
    from .labels import _Fallback

    if title is None:
        return NULL
    if isinstance(title, _Fallback):
        return r_character([str(title)], ("fallback", r_logical([True])))
    return r_character([str(title)])


def _r_labels(labels):
    """``key$.label`` as R holds it for ``hash``: ``NULL`` for none, else a
    character vector, None an ``NA``."""
    from .._rhash import NULL, r_character

    if labels is None:
        return NULL
    return r_character([None if v is None else str(v) for v in labels])


def guide_sort_key(order: int, hash_: str) -> str:
    """``Guides$merge``'s ``{order}_{hash}``: a guide's ``order``, 99 for
    0, in two digits, then its hash; guides with the same key merge, and
    the merged guides come in the keys' sorted order (``split``)."""
    return f"{99 if order == 0 else order:02d}_{hash_}"


def _default_guide(scale, aes_name):
    """The guide a scale's constructor gives when none is named: ``"none"``
    for an identity scale, ``"colourbar"`` for a continuous colour or fill
    scale, ``"legend"`` for the rest (a binned colour scale names its
    own)."""
    if isinstance(scale, (ScaleDiscreteIdentity, ScaleContinuousIdentity)):
        return "none"
    if isinstance(scale, ScaleContinuousColor) and aes_name in ("colour", "fill"):
        return "colourbar"
    return "legend"


def _available_aes(guide) -> tuple:
    if isinstance(guide, GuideColourbar):
        return tuple(guide.available_aes)
    if isinstance(guide, GuideAxis):
        return ("x", "y", "r")
    return ("any",)


def _snake_class(guide) -> str:
    """ggplot2's ``snake_class``: ``GuideColourbar`` is
    ``guide_colourbar``."""
    import re

    return re.sub(r"(?<!^)(?=[A-Z])", "_", type(guide).__name__).lower()


def setup_guides(plot, build_output) -> dict:
    """``Guides$setup``: the guide of each non-position aesthetic of each
    scale, the ``guides()`` entry for the aesthetic, else the scale's
    ``guide``, else its kind's default, made by ``validate_guide``; a guide
    that cannot show the scale's aesthetics is ``guide_none()`` with
    ggplot2's warning. Computed once per build."""
    import warnings

    from ._util import cli_collapse

    if build_output.guides is not None:
        return build_output.guides
    out: dict = {}
    scales = build_output.scales
    for aes_name, scale in scales.items():
        if aes_name in ("x", "y"):
            continue
        guide = resolve_guide(plot, aes_name, scale)
        if guide is None:
            guide = _default_guide(scale, aes_name)
        guide = validate_guide(guide)
        scale_aes = list(getattr(scale, "aesthetics", None) or (aes_name,))
        if not isinstance(guide, GuideNone):
            have = [*scale_aes] if {"x", "y"} & set(scale_aes) else [*scale_aes, "any"]
            available = _available_aes(guide)
            if not any(a in available for a in have):
                warn_aes = [
                    "any non position aesthetic" if a == "any" else a for a in available
                ]
                one_of = "one of " if len(warn_aes) > 1 else ""
                warnings.warn(
                    f"`{_snake_class(guide)}()` cannot be used for "
                    f"{cli_collapse(scale_aes[:4], last='or')}.\n"
                    f"ℹ Use {one_of}{cli_collapse(warn_aes, last='or')} instead.",
                    UserWarning,
                    stacklevel=4,
                )
                guide = GuideNone()
        out[aes_name] = guide
    build_output.guides = out
    return out


def _rescale(x, to, from_):
    """scales' ``rescale``: ``x`` from ``from_`` to ``to``; the mean of
    ``to`` when either range is zero-width."""
    from .._rsum import r_mean
    from .scales.continuous import _zero_range

    x = np.asarray(x, dtype=float)
    if _zero_range(*from_) or _zero_range(*to):
        mid = float(r_mean(np.asarray(to, dtype=float)))
        return np.where(np.isnan(x), np.nan, mid)
    return (x - from_[0]) / (from_[1] - from_[0]) * (to[1] - to[0]) + to[0]


def _extract_key(scale):
    """``Guide$extract_key`` of a continuous scale: its breaks, labelled by
    ``get_labels`` over all of them, kept where finite inside the limits
    (``oob_censor_any``); None without breaks."""
    breaks = scale.get_breaks()
    if breaks is None or len(breaks) == 0:
        return None
    br = np.asarray(breaks, dtype=float)
    labels = scale.get_labels(breaks)
    labels = list(labels) if labels is not None else [None] * len(br)
    lo, hi = (float(v) for v in scale.get_limits())
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(br) & (br >= lo) & (br <= hi)
    return br[keep], [lab for lab, k in zip(labels, keep) if k]


def _colourbar(scale, guide=None):
    """``GuideColourbar``'s ``extract_key``, ``extract_decor`` and
    ``extract_params``: the scale's key (:func:`_extract_key`); the bar
    ``alpha(scale$map(seq(lo, hi, length.out = nbin)), alpha)``, reversed
    with ``reverse``; the key's positions rescaled from the bar's first
    and last values to the centres of its end cells (to [0, 1] for a
    gradient). Returns ``(colours, positions, labels, values)``; None for a
    discrete scale (with ggplot2's warning) or one without a key."""
    import warnings

    from ..R.vector import seq
    from ._util import alpha

    guide = guide if guide is not None else GuideColourbar()
    if scale.is_discrete():
        warnings.warn(
            "`guide_colourbar()` needs continuous scales.", UserWarning, stacklevel=4
        )
        return None
    key = _extract_key(scale)
    if key is None or len(key[0]) == 0:
        return None
    values, labels = key
    lo, hi = (float(v) for v in scale.get_limits())
    nbin = guide.nbin
    bar = np.asarray(seq(lo, hi, length_out=nbin), dtype=float)
    if len(bar) == 0:
        bar = np.array(list(dict.fromkeys((lo, hi))))
    colours = alpha([r_color(c) for c in scale.map(bar)], guide.alpha)
    if guide.reverse:
        bar, colours = bar[::-1], colours[::-1]
    limits = (float(bar[0]), float(bar[-1]))
    to = (
        (0.0, 1.0) if guide.display == "gradient" else (0.5 / nbin, (nbin - 0.5) / nbin)
    )
    pos = _rescale(values, to, limits).tolist()
    return list(colours), pos, labels, bar.tolist()


def _parse_binned_breaks(scale, breaks):
    """ggplot2's ``parse_binned_breaks``: the breaks (a default or function
    ``labels`` drops NA ones; computed breaks at the limits NA; outside
    the limits NA), the limits, and each bin's midpoint; bins named
    ``(lo, hi]`` for non-numeric breaks. None without breaks."""
    import re

    if breaks is None:
        return None
    numeric = np.asarray(breaks).dtype.kind in "fiub"
    if numeric:
        br = np.asarray(breaks, dtype=float)
        if is_waiver(scale.labels) or callable(scale.labels):
            br = br[~np.isnan(br)]
        if len(br) == 0:
            return None
        lo, hi = (float(v) for v in scale.get_limits())
        if not isinstance(scale.breaks, (list, tuple, np.ndarray)):
            br = np.where(np.isin(br, [lo, hi]), np.nan, br)
        with np.errstate(invalid="ignore"):
            br = np.where((br < min(lo, hi)) | (br > max(lo, hi)), np.nan, br)
        seen: list = []
        for v in (lo, *br, hi):
            if not np.isnan(v) and not any(v == s for s in seen):
                seen.append(v)
        all_breaks = np.array(sorted(seen))
        bin_at = all_breaks[1:] - np.diff(all_breaks) / 2
        return br, (lo, hi), bin_at
    brs = [b for b in breaks if b is not None]
    if not brs:
        return None
    nums = []
    for b in brs:
        nums.extend(re.split(r",\s?", re.sub(r"[()\[\]]", "", str(b))))
    try:
        vals = [float(v) for v in nums]
    except ValueError:
        vals = [math.nan]
    if any(math.isnan(v) for v in vals):
        raise ValueError(
            "Breaks are not formatted correctly for a bin legend.\n"
            "ℹ Use `(<lower>, <upper>]` format to indicate bins."
        )
    all_breaks = [vals[0], *(vals[i * 2 - 1] for i in range(1, len(brs) + 1))]
    return np.array(all_breaks[1:-1]), (all_breaks[0], all_breaks[-1]), list(brs)


def _coloursteps(scale, guide=None):
    """``GuideColoursteps``' ``extract_key``, ``extract_decor`` and
    ``extract_params``: with ``even.steps`` (or non-numeric breaks) the
    key of :func:`_parse_binned_breaks`, the bins side by side in equal
    widths and each break's label at its edge; otherwise
    ``Guide$extract_key``'s key and the bins as wide as their breaks;
    ``show.limits`` (the guide's, else the scale's) adds the limits'
    labels at the ends; positions rescaled to [0, 1] from the first and
    last edges, reversed with ``reverse``, the key kept inside [0, 1].
    Returns ``(colours, positions, labels, bins)``; None without a key."""
    import warnings

    from ._util import alpha

    guide = guide if guide is not None else GuideColoursteps()
    breaks = scale.get_breaks()
    if isinstance(breaks, tuple):
        breaks = breaks[0]
    even = bool(guide.even_steps)
    numeric = breaks is not None and np.asarray(breaks).dtype.kind in "fiub"
    parsed = None
    if not even and numeric:
        key = _extract_key(scale)
        if key is None:
            return None
        values = np.asarray(key[0], dtype=float)
        labels = list(key[1])
    else:
        parsed = _parse_binned_breaks(scale, breaks)
        if parsed is None:
            return None
        br, limits, _ = parsed
        br = np.asarray(br, dtype=float)
        keep = ~np.isnan(br)
        if even:
            values = np.arange(1, int(keep.sum()) + 1, dtype=float)
        else:
            values = br[keep]
        raw = scale.get_labels(br) if numeric else list(br)
        raw = list(raw) if raw is not None else [None] * len(br)
        labels = [lab for lab, k in zip(raw, keep) if k]
        if len(br) and not np.isnan(br[0]) and br[0] in limits:
            values = values - 1
    if parsed is not None:
        br, limits, bin_at = parsed
        br = np.asarray(br, dtype=float)
    else:
        b = scale.get_breaks()
        br = np.asarray(b[0] if isinstance(b, tuple) else b, dtype=float)
        limits = tuple(float(v) for v in scale.get_limits())
        bin_at = None
    seen: list = []
    for v in (*limits, *br):
        if not np.isnan(v) and not any(v == s for s in seen):
            seen.append(v)
    edges = np.array(sorted(seen))
    n = len(edges)
    if bin_at is None:
        bin_at = (edges[1:] + edges[:-1]) / 2
    if not numeric and parsed is not None:
        bin_at = list(bin_at)
    if even:
        edges = np.arange(n, dtype=float)
    colours = list(alpha([r_color(c) for c in scale.map(bin_at)], guide.alpha))
    lo_edges, hi_edges = edges[:-1], edges[1:]

    show = guide.show_limits
    if show is None:
        show = getattr(scale, "show_limits", None)
    show = bool(show) if show is not None else False
    if show and isinstance(scale.labels, (list, tuple, np.ndarray)):
        warnings.warn(
            "`show.limits` is ignored when `labels` are given as a character "
            "vector.\nℹ Either add the limits to `breaks` or provide a "
            "function for `labels`.",
            UserWarning,
            stacklevel=4,
        )
        show = False
    values = np.asarray(values, dtype=float)
    if show:
        lim = (
            limits
            if parsed is not None
            else tuple(float(v) for v in scale.get_limits())
        )
        lim_labels = scale.get_labels(np.array(lim, dtype=float))
        ends = (
            float(min(lo_edges.min(), hi_edges.min())),
            float(max(lo_edges.max(), hi_edges.max())),
        )
        values = np.concatenate([[ends[0]], values, [ends[1]]])
        labels = [lim_labels[0], *labels, lim_labels[1]]
        if values[0] == values[1]:
            values, labels = values[1:], labels[1:]
        if values[-2] == values[-1]:
            values, labels = values[:-1], labels[:-1]
    first, last = float(lo_edges[0]), float(hi_edges[-1])
    frm = (last, first) if guide.reverse else (first, last)
    pos = _rescale(values, (0.0, 1.0), frm)
    lo_r = _rescale(lo_edges, (0.0, 1.0), frm)
    hi_r = _rescale(hi_edges, (0.0, 1.0), frm)
    inside = (pos >= 0) & (pos <= 1)
    pos_kept = pos[inside].tolist()
    labels = [lab for lab, k in zip(labels, inside) if k]
    bins = [(float(a), float(b)) for a, b in zip(lo_r, hi_r)]
    return colours, pos_kept, labels, bins


def _times5(x):
    """``(x %||% rel(1)) * 5``."""
    from ._unit import is_unit
    from .theme import rel

    if x is None:
        return rel(5.0)
    if isinstance(x, rel):
        return rel(float(x) * 5)
    if is_unit(x):
        return type(x)(tuple(v * 5 for v in x.values), x.units)
    return x * 5


def _position_margin(position, margin_, gap):
    """ggplot2's ``position_margin``: ``margin`` with ``gap`` added to the
    side facing the key (a title on top gets it below)."""
    from .theme import Margin, margin

    margin_ = margin_ if margin_ is not None else margin()
    i = {"top": 2, "bottom": 0, "left": 1, "right": 3}[position]
    values, units = list(margin_.values), list(margin_.units)
    if units[i] == gap.units[0]:
        values[i] = values[i] + gap.values[0]
    else:
        values = [margin_.inches(j) for j in range(4)]
        values[i] = values[i] + gap.inches(0)
        units = ["inches"] * 4
    return Margin(tuple(values), tuple(units))


def _label_angle_heuristic(element, position, angle):
    """ggplot2's ``label_angle_heuristic``: an ``angle`` rotates the labels
    and justifies them by the sign of its (co)sine, by side."""
    from ._util import arg_match0, check_number_decimal
    from .theme import element_text

    if not isinstance(element, element_text) or position is None or angle is None:
        return element
    if is_waiver(angle):
        return element
    arg_match0(position, list(_TRBL), "position")
    check_number_decimal(angle, "angle")
    radian = math.radians(float(angle))

    def snap(v):
        r = round(v, 3)
        return (0.0 if r == 0 else math.copysign(1.0, r)) / 2 + 0.5

    cosine, sine = snap(r_cos(radian)), snap(r_sin(radian))
    hjust = {"left": cosine, "right": 1 - cosine, "top": 1 - sine}.get(position, sine)
    vjust = {"left": 1 - sine, "right": sine, "top": 1 - cosine}.get(position, cosine)
    return element.replace(angle=angle, hjust=hjust, vjust=vjust)


def _colourbar_elements(guide, theme_, direction):
    """``GuideColourbar$setup_elements`` (the bar five keys long along
    ``direction``, its default text position and the guide's default
    ticks and frame where the plot's theme sets none), then
    ``GuideLegend$setup_elements`` (the guide's theme added; the text and
    title positions, their justification and ``position_margin``s) and
    ``override_elements`` (the sizes in inches, ``label_angle_heuristic``);
    the text position not along the bar is ggplot2's error."""
    from ._util import arg_match0
    from .theme import (
        Theme,
        add_theme,
        calc_element,
        element_text,
        is_theme_element,
    )
    from .theme import theme as theme_fn

    el = dict(theme_.elements)
    if direction == "horizontal":
        el["legend.key.width"] = _times5(el.get("legend.key.width"))
        valid = ("bottom", "top")
    else:
        el["legend.key.height"] = _times5(el.get("legend.key.height"))
        valid = ("right", "left")
    for name, value in (
        ("legend.text.position", valid[0]),
        ("legend.ticks", guide.default_ticks),
        ("legend.frame", guide.default_frame),
    ):
        if el.get(name) is None:
            el[name] = value
    th = add_theme(Theme(el, complete=theme_.complete, validate=False), guide.theme)

    text_position = th.elements.get("legend.text.position") or "right"
    title_position = th.elements.get("legend.title.position") or (
        "top" if direction == "vertical" else "left"
    )
    text_position = arg_match0(text_position, list(_TRBL), "legend.text.position")
    title_position = arg_match0(title_position, list(_TRBL), "legend.title.position")
    gap = calc_element("legend.key.spacing", th)
    text_margin = calc_element("text", th).margin
    title = calc_element(
        "legend.title",
        add_theme(
            th,
            theme_fn(
                text=element_text(
                    hjust=0,
                    vjust=0.5,
                    margin=_position_margin(title_position, text_margin, gap),
                )
            ),
        ),
    )
    hjust, vjust = {
        "top": (0.5, 0.0),
        "bottom": (0.5, 1.0),
        "left": (1.0, 0.5),
        "right": (0.0, 0.5),
    }[text_position]
    text = calc_element(
        "legend.text",
        add_theme(
            th,
            theme_fn(
                text=element_text(
                    hjust=hjust,
                    vjust=vjust,
                    margin=_position_margin(text_position, text_margin, gap),
                )
            ),
        ),
    )
    if text_position not in valid:
        raise ValueError(
            f'When `direction` is "{direction}", `legend.text.position` must be '
            f'one of "{valid[0]}" or "{valid[1]}", not "{text_position}".'
        )

    def drawn(element, kind):
        return element if is_theme_element(element, kind) else None

    ticks_length = calc_element("legend.ticks.length", th)
    padding = calc_element("legend.margin", th)
    return _ColourbarElements(
        bar_width=calc_element("legend.key.width", th).inches(0),
        bar_height=calc_element("legend.key.height", th).inches(0),
        ticks=drawn(calc_element("legend.ticks", th), "line"),
        ticks_length=tuple(ticks_length.inches(i) for i in range(2)),
        frame=drawn(calc_element("legend.frame", th), "rect"),
        text=_label_angle_heuristic(text, text_position, guide.angle),
        title=drawn(title, "text"),
        text_position=text_position,
        title_position=title_position,
        padding=tuple(padding.inches(i) for i in range(4)),
        background=drawn(calc_element("legend.background", th), "rect"),
    )


def build_colorbar_specs(plot, build_output) -> list[ColorbarSpec]:
    """The plot's colourbar and coloursteps guides as ``Guides$build`` and
    ``Guide$draw`` make them: each aesthetic's guide (:func:`setup_guides`),
    its key, decoration and title; guides with the same
    :func:`guide_sort_key` (``order`` and the hash of the title, labels,
    decoration and kind) merged; one no layer shows dropped
    (``process_layers``); in the keys' sorted order; then each guide's
    position (its own, else ``legend.position``), direction (its own, its
    theme's, the plot's ``legend.direction``, else by position) and
    elements. Made once per build."""
    from .._rhash import r_character, r_list, rlang_hash

    if build_output.colourbar_specs is not None:
        return build_output.colourbar_specs
    guides_ = setup_guides(plot, build_output)
    theme_ = _plot_theme(plot)
    default_pos = _default_position(theme_)

    found: dict = {}
    seen: set[int] = set()
    for aes_name, scale in build_output.scales.items():
        if aes_name in ("x", "y") or id(scale) in seen:
            continue
        guide = guides_.get(aes_name)
        if not isinstance(guide, GuideColourbar):
            continue
        seen.add(id(scale))
        if isinstance(guide, GuideColoursteps):
            parsed = _coloursteps(scale, guide)
        else:
            if scale.is_discrete():
                _colourbar(scale, guide)
                continue
            if scale.palette is None or (scale.range_ is None and scale.limits is None):
                continue
            parsed = _colourbar(scale, guide)
        if parsed is None:
            continue
        title = guide_title(guide, scale, build_output, aes_name)
        colours, pos, labels, decor = parsed
        hash_ = rlang_hash(
            r_list(
                [
                    _r_title(title),
                    _r_labels(labels),
                    _r_decor(guide, colours, decor),
                    r_character([guide.name]),
                ]
            )
        )
        labels = ["" if lab is None else str(lab) for lab in labels]
        sort_key = guide_sort_key(guide.order, hash_)
        if sort_key in found:
            found[sort_key][1].append(aes_name)
            continue
        found[sort_key] = (
            (guide, scale, title, colours, pos, labels, decor, hash_),
            [aes_name],
        )

    specs: list[ColorbarSpec] = []
    for _, (
        (guide, _scale, title, colours, pos, labels, decor, hash_),
        aes_list,
    ) in sorted(found.items()):
        if not _guide_layers(plot, build_output, aes_list):
            continue
        position, direction = guide_position_direction(guide, theme_, default_pos)
        tick_pos = list(pos)
        if not guide.draw_lim[0]:
            tick_pos = tick_pos[1:]
        if not guide.draw_lim[1]:
            tick_pos = tick_pos[:-1]
        steps = isinstance(guide, GuideColoursteps)
        stops: list = []
        if not steps and guide.display == "gradient":
            to = (1.0, 0.0) if guide.reverse else (0.0, 1.0)
            vals = np.asarray(decor, dtype=float)
            stops = _rescale(
                vals, to, (float(np.min(vals)), float(np.max(vals)))
            ).tolist()
        specs.append(
            ColorbarSpec(
                title=title,
                aesthetic=aes_list[0],
                colours=colours,
                ticks=pos,
                labels=labels,
                tick_pos=tick_pos,
                display="steps" if steps else guide.display,
                stops=stops,
                bins=list(decor) if steps else [],
                position=position,
                direction=direction,
                elements=_colourbar_elements(guide, theme_, direction),
                hash=hash_,
                order=guide.order,
            )
        )
    build_output.colourbar_specs = specs
    return specs


def _r_decor(guide, colours, decor):
    """A colourbar's ``decor`` as R holds it for ``hash``: vctrs' data
    frame of ``colour`` and ``value`` (``bar[nrow(bar):1, , drop =
    FALSE]`` with ``reverse``); coloursteps' of ``colour``, ``min`` and
    ``max``, the last two rescaled by ``$<-``."""
    from .._rhash import r_character, r_data_frame, r_double

    if isinstance(guide, GuideColoursteps):
        return r_data_frame(
            {
                "colour": r_character(colours),
                "min": r_double([b[0] for b in decor]),
                "max": r_double([b[1] for b in decor]),
            },
            class_last=True,
        )
    columns = {"colour": r_character(colours), "value": r_double(decor)}
    if guide.reverse:
        return r_data_frame(
            columns, rows=list(range(len(decor), 0, -1)), class_last=True
        )
    return r_data_frame(columns)


def apply_legends(
    fig,
    axes_list,
    plot,
    build_output,
    *,
    colorbar_caxes: list | None = None,
    legend_host_axes: list | None = None,
) -> None:
    """The plot's guides drawn: each colourbar (:func:`_render_colorbar`)
    into its bar's axes and each legend
    (:func:`._guide_legend.draw_legend`) into its table's axes. Without
    the block layout's axes, ``axes_list`` give each side's guide box and
    ``legend.box.spacing`` room from their extent (:func:`_make_room`) and
    :func:`._block.place_guides` places the boxes about it, beyond what
    the axes draw outside it."""
    from ._guide_legend import draw_legend

    groups = build_legend_groups(plot, build_output)
    specs = build_colorbar_specs(plot, build_output)
    if not groups and not specs:
        return
    if colorbar_caxes is None and legend_host_axes is None:
        from ._block import _guide_boxes, place_guides

        boxes = _guide_boxes(plot, build_output)
        _make_room(fig, axes_list, boxes)
        colorbar_caxes, legend_host_axes = place_guides(
            fig, *_panels_extent(fig, axes_list), plot, build_output, boxes=boxes
        )
    for i, spec in enumerate(specs):
        cax = colorbar_caxes[i] if colorbar_caxes and i < len(colorbar_caxes) else None
        if cax is not None:
            _render_colorbar(fig, spec, cax=cax)
    for i, group in enumerate(groups):
        host = (
            legend_host_axes[i]
            if legend_host_axes and i < len(legend_host_axes)
            else None
        )
        if host is not None:
            draw_legend(host, group, getattr(host, "_hea_legend_table", None))


def _make_room(fig, axes_list, boxes) -> None:
    """Shrink ``axes_list``'s extent on each side by its guide box and
    ``legend.box.spacing``, each axes keeping its place in the extent."""
    if not boxes:
        return
    fig_w, fig_h = fig.get_size_inches()
    pos = [ax.get_position() for ax in axes_list]
    x0 = min(b.x0 for b in pos)
    y0 = min(b.y0 for b in pos)
    x1 = max(b.x1 for b in pos)
    y1 = max(b.y1 for b in pos)
    room = {
        side: box["spacing"]
        + (box["width"] if side in ("left", "right") else box["height"])
        for side, box in boxes.items()
        if side != "inside"
    }
    nx0 = x0 + room.get("left", 0.0) / fig_w
    nx1 = x1 - room.get("right", 0.0) / fig_w
    ny0 = y0 + room.get("bottom", 0.0) / fig_h
    ny1 = y1 - room.get("top", 0.0) / fig_h
    if nx1 <= nx0 or ny1 <= ny0:
        return
    sx = (nx1 - nx0) / (x1 - x0)
    sy = (ny1 - ny0) / (y1 - y0)
    for ax, b in zip(axes_list, pos):
        ax.set_position(
            (
                nx0 + (b.x0 - x0) * sx,
                ny0 + (b.y0 - y0) * sy,
                b.width * sx,
                b.height * sy,
            )
        )


def _panels_extent(fig, axes_list):
    """The panels' extent (``x0, y0, x1, y1``, figure inches) and by side
    how far the axes draw beyond it (their tight bounding box)."""
    fig_w, fig_h = fig.get_size_inches()
    pos = [ax.get_position() for ax in axes_list]
    extent = (
        min(b.x0 for b in pos) * fig_w,
        min(b.y0 for b in pos) * fig_h,
        max(b.x1 for b in pos) * fig_w,
        max(b.y1 for b in pos) * fig_h,
    )
    renderer = fig.canvas.get_renderer()
    tight = [ax.get_tightbbox(renderer) for ax in axes_list]
    tight = [b for b in tight if b is not None]
    inner = {}
    if tight:
        dpi = fig.dpi
        inner = {
            "left": max(extent[0] - min(b.x0 for b in tight) / dpi, 0.0),
            "bottom": max(extent[1] - min(b.y0 for b in tight) / dpi, 0.0),
            "right": max(max(b.x1 for b in tight) / dpi - extent[2], 0.0),
            "top": max(max(b.y1 for b in tight) / dpi - extent[3], 0.0),
        }
    return extent, inner


def _text_extent_in(element, text) -> tuple[float, float]:
    """``text``'s width and height in inches in ``element``'s font."""
    from . import _measure as M

    if element is None or not text:
        return (0.0, 0.0)
    face = element.face or ""
    return M.text_size_in(
        str(text),
        fontsize=element.size,
        family=element.family or None,
        weight="bold" if "bold" in face else None,
        rotation=float(element.angle or 0.0),
    )


@dataclass
class ColourbarTable:
    """A colourbar guide's gtable in inches (``widths`` left to right,
    ``heights`` top to bottom, the padding included), the bar's cell
    (``bar_col``, ``bar_row``), the labels' (``label_col``,
    ``label_row``) and the title's cell, columns ``title_cols`` and rows
    ``title_rows`` (half-open), None without a title."""

    widths: list
    heights: list
    bar_col: int
    bar_row: int
    title_cols: tuple | None = None
    title_rows: tuple | None = None
    label_col: int = 0
    label_row: int = 0
    # the labels' grob's name in ``assemble_drawing``, counted in the table
    # before the title and the padding
    label_name: str = ""

    @property
    def width(self) -> float:
        return float(sum(self.widths))

    @property
    def height(self) -> float:
        return float(sum(self.heights))

    def cell(self, cols, rows) -> tuple[float, float, float, float]:
        """Columns ``cols`` and rows ``rows`` (half-open) as ``(x0, y0, x1,
        y1)`` in inches from the bar cell's lower left corner, y up."""
        left = sum(self.widths[: self.bar_col])
        bottom = sum(self.heights[self.bar_row + 1 :])
        x0 = sum(self.widths[: cols[0]]) - left
        x1 = sum(self.widths[: cols[1]]) - left
        y1 = sum(self.heights[rows[0] :]) - bottom
        y0 = sum(self.heights[rows[1] :]) - bottom
        return (x0, y0, x1, y1)


def colourbar_table(spec: ColorbarSpec) -> ColourbarTable:
    """``GuideColourbar$measure_grobs``, which is ``GuideLegend``'s with the
    bar's cell for the key (one break, one row and column): the labels'
    ``titleGrob`` (with margins across the bar, its extent along it a null
    unit) beside or below the bar; then ``arrange_layout``, ``add_title``
    (:func:`._guide_legend.add_title`) and ``gtable_add_padding``
    (``legend.margin``)."""
    from ._guide_legend import add_title, title_extent

    el = spec.elements
    tp = el.text_position
    vertical = spec.direction == "vertical"
    label_w, label_h = title_extent(
        el.text, spec.labels, margin_x=vertical, margin_y=not vertical
    )
    bar_w, bar_h = el.bar_width, el.bar_height
    if tp == "left":
        widths, bar_col = [label_w, bar_w], 1
    elif tp == "right":
        widths, bar_col = [bar_w, label_w], 0
    else:
        widths, bar_col = [max(label_w, bar_w)], 0
    if tp == "top":
        heights, bar_row = [label_h, bar_h], 1
    elif tp == "bottom":
        heights, bar_row = [bar_h, label_h], 0
    else:
        heights, bar_row = [max(label_h, bar_h)], 0
    widths, heights, title_cols, title_rows, top, left = add_title(
        widths, heights, el.title, spec.title, el.title_position
    )
    pt, pr, pb, pl = el.padding
    widths = [pl, *widths, pr]
    heights = [pt, *heights, pb]
    if title_cols is not None:
        title_cols = (title_cols[0] + 1, title_cols[1] + 1)
        title_rows = (title_rows[0] + 1, title_rows[1] + 1)
    label_col = bar_col + {"left": -1, "right": 1}.get(tp, 0)
    label_row = bar_row + {"top": -1, "bottom": 1}.get(tp, 0)
    return ColourbarTable(
        widths=widths,
        heights=heights,
        bar_col=bar_col + left + 1,
        bar_row=bar_row + top + 1,
        title_cols=title_cols,
        title_rows=title_rows,
        label_col=label_col + left + 1,
        label_row=label_row + top + 1,
        label_name=f"label-{label_row + 1}-{label_col + 1}",
    )


def _margin_in(element, i: int) -> float:
    """Side ``i`` (top, right, bottom, left) of ``element``'s margin in
    inches."""
    margin_ = getattr(element, "margin", None)
    if margin_ is None:
        return 0.0
    value = margin_.inches(i)
    return 0.0 if math.isnan(value) else value


def _render_colorbar(fig, spec: ColorbarSpec, *, cax) -> None:
    """Draw ``spec`` into ``cax``, the bar's cell: ``build_decor`` (the colours as an
    interpolated raster, rectangles or a linear gradient; coloursteps'
    rectangles), the frame over them, ``build_ticks`` (each tick inward
    from both long sides of the bar), ``build_labels`` (at the key's
    positions, ``legend.text`` with its margin facing the bar) and
    ``build_title`` (``legend.title`` in its cell of
    :func:`colourbar_table`), over ``legend.background`` when the guide's
    box is known."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import NullLocator
    from matplotlib.transforms import ScaledTranslation

    from ._util import element_rect_gp

    el = spec.elements
    vertical = spec.direction == "vertical"
    cax.set_label("<colorbar>")
    cax._hea_spec = spec
    cax.set_xlim(0, 1)
    cax.set_ylim(0, 1)
    cax.set_navigate(False)
    cax.patch.set_visible(False)
    for spine in cax.spines.values():
        spine.set_visible(False)
    for axis in (cax.xaxis, cax.yaxis):
        axis.set_major_locator(NullLocator())
        axis.set_minor_locator(NullLocator())

    rgba = np.array([to_rgba(c) for c in spec.colours], dtype=float).reshape(-1, 4)
    if spec.display in ("raster", "gradient"):
        if spec.display == "gradient":
            n = 1024
            t = (np.arange(n) + 0.5) / n
            stops = np.asarray(spec.stops, dtype=float)
            rgba = np.stack([np.interp(t, stops, rgba[:, k]) for k in range(4)], axis=1)
        image = rgba[:, None, :] if vertical else rgba[None, :, :]
        cax.imshow(
            image,
            extent=(0, 1, 0, 1),
            origin="lower",
            aspect="auto",
            interpolation="bilinear",
            zorder=1,
        )
    else:
        n = len(rgba)
        if spec.display == "steps":
            spans = [(min(a, b), max(a, b)) for a, b in spec.bins]
        else:
            spans = [(i * (1 / n), i * (1 / n) + 1 / n) for i in range(n)]
        if vertical:
            verts = [[(0, a), (1, a), (1, b), (0, b)] for a, b in spans]
        else:
            verts = [[(a, 0), (b, 0), (b, 1), (a, 1)] for a, b in spans]
        cax.add_collection(
            PolyCollection(
                verts, facecolors=rgba, edgecolors="none", linewidths=0, zorder=1
            )
        )

    # ``element_grob(elements$frame, fill = NA)`` over the bar
    if el.frame is not None:
        cax.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=cax.transAxes,
                **element_rect_gp(el.frame, fill=float("nan")),
                clip_on=False,
                zorder=2,
            )
        )

    table = colourbar_table(spec)
    _colourbar_ticks(cax, spec, table)

    # ``build_labels`` and ``build_title``: titleGrobs in their cells of
    # the guide's table, whose inches from the bar cell's lower left corner
    # ``inches`` places
    from ._guide_legend import element_text_grob

    inches = fig.dpi_scale_trans + ScaledTranslation(0, 0, cax.transAxes)
    x0, y0, x1, y1 = table.cell(
        (table.label_col, table.label_col + 1), (table.label_row, table.label_row + 1)
    )
    along = [float(v) for v in spec.ticks]
    if vertical:
        places = {"y": [y0 + v * (y1 - y0) for v in along]}
    else:
        places = {"x": [x0 + v * (x1 - x0) for v in along]}
    labels = element_text_grob(
        cax,
        el.text,
        list(spec.labels),
        x0,
        y0,
        x1,
        y1,
        3,
        margin_x=vertical,
        margin_y=not vertical,
        transform=inches,
        **places,
    )
    if labels is not None:
        labels.set_gid(table.label_name)
    if table.title_cols is not None:
        x0, y0, x1, y1 = table.cell(table.title_cols, table.title_rows)
        title = element_text_grob(
            cax, el.title, spec.title, x0, y0, x1, y1, 3, transform=inches
        )
        if title is not None:
            title.set_gid("title")

    box = getattr(cax, "_hea_guide_box", None)
    if box is not None and el.background is not None:
        gp = element_rect_gp(el.background)
        if gp["facecolor"][3] != 0 or gp["edgecolor"][3] != 0:
            fig.add_artist(
                Rectangle(
                    (box[0], box[1]),
                    box[2],
                    box[3],
                    transform=fig.transFigure,
                    **gp,
                    clip_on=False,
                    zorder=-1,
                    label="<colorbar-background>",
                )
            )


def _colourbar_ticks(cax, spec: ColorbarSpec, table) -> None:
    """``GuideColourbar$build_ticks``: ``Guide$build_ticks`` along both
    long sides of the bar, the right (vertical) or bottom one with the
    first ``legend.ticks.length`` and the left or top one with the
    second, each tick ``element_grob(legend.ticks)``'s polyline at a key
    position, from its tip inside the bar to the side, with the element's
    ``arrow``. Drawn in the bar's axes fraction, the lengths by the bar's
    size in inches."""
    from matplotlib.collections import LineCollection

    from ._glyph import _rgba
    from ._util import element_line_gp
    from .geoms._curvegrob import LineGp
    from .geoms.segment import add_arrows

    ticks = spec.elements.ticks
    if ticks is None or not spec.tick_pos:
        return
    x0, y0, x1, y1 = table.cell(
        (table.bar_col, table.bar_col + 1), (table.bar_row, table.bar_row + 1)
    )
    vertical = spec.direction == "vertical"
    # (the side, the direction inward, the bar's extent across in inches)
    sides = (
        ((1.0, -1.0, x1 - x0), (0.0, 1.0, x1 - x0))
        if vertical
        else ((0.0, 1.0, y1 - y0), (1.0, -1.0, y1 - y0))
    )
    # each tick from its tip to the side (``vec_interleave(dir, 0)``)
    lines = []
    for (side, inward, across), length in zip(sides, spec.elements.ticks_length):
        tip = side + inward * (length / across if across > 0 else 0.0)
        for mark in spec.tick_pos:
            lines.append(
                [(tip, mark), (side, mark)] if vertical else [(mark, tip), (mark, side)]
            )
    gp = element_line_gp(ticks)
    cax.add_collection(
        LineCollection(
            lines,
            colors=[gp["color"]],
            linewidths=[gp["linewidth"]],
            linestyles=[gp["linestyle"]],
            capstyle=gp["capstyle"],
            joinstyle=gp["joinstyle"],
            clip_on=False,
            zorder=3,
            label="<colorbar-ticks>",
        )
    )
    arrow = getattr(ticks, "arrow", None)
    if arrow is None or arrow is False:
        return
    fill = getattr(ticks, "arrow_fill", None)
    gp_arrow = LineGp(
        np.array([gp["color"]]),
        _rgba([ticks.colour if fill is None else fill], [None]),
        [gp["linewidth"]],
        [gp["linestyle"]],
        ticks.lineend or "round",
        ticks.linejoin or "round",
    )
    add_arrows(
        cax,
        [(0, np.asarray(xy, dtype=float), True, True) for xy in lines],
        arrow,
        gp_arrow,
    )
    for artist in cax.artists:
        artist.set_clip_on(False)


def _drawn_colour(colour) -> bool:
    """A colour other than NA (None or NaN)."""
    if colour is None:
        return False
    return not (isinstance(colour, float) and math.isnan(colour))


def _is_na(v):
    if v is None:
        return True
    if isinstance(v, float):
        try:
            return math.isnan(v)
        except TypeError:
            return False
    return False


@dataclass
class GuideLegend:
    """ggplot2's ``guide_legend()``: its parameters."""

    title: Any = _WAIVER
    theme: Any = None
    position: str | None = None
    direction: str | None = None
    override_aes: dict = field(default_factory=dict)
    nrow: int | None = None
    ncol: int | None = None
    reverse: bool = False
    order: int = 0
    name: str = "legend"


def guide_legend(
    title=_WAIVER,
    theme=None,
    position=None,
    direction=None,
    override_aes=None,
    nrow=None,
    ncol=None,
    reverse=False,
    order=0,
    **kwargs,
):
    """ggplot2's ``guide_legend``: ``position`` one of the sides or
    ``"inside"``, ``override.aes`` by ggplot2's aesthetic names
    (``rename_aes``), ``order`` one whole number; the deprecated guide
    arguments set ``theme``."""
    from ._util import arg_match0
    from .aes import _canon

    theme = deprecated_guide_args(theme, **kwargs)
    if position is not None:
        position = arg_match0(position, [*_TRBL, "inside"], "position")
    order = _new_guide_checks(theme, order)
    return GuideLegend(
        title=title,
        theme=theme,
        position=position,
        direction=direction,
        override_aes={_canon(k): v for k, v in (override_aes or {}).items()},
        nrow=nrow,
        ncol=ncol,
        reverse=reverse,
        order=order,
    )


def _default_bins_axis():
    from ._util import PT
    from .theme import element_line

    return element_line(colour="black", linewidth=0.5 / PT)


def _default_bins_ticks():
    from .theme import element_line

    return element_line(inherit_blank=True)


@dataclass
class GuideBins(GuideLegend):
    """ggplot2's ``GuideBins`` (:func:`guide_bins`): a legend of the bins
    of a binned scale, one key per bin in a single row or column with an
    axis along it and the breaks labelled between the keys; ``show_limits``
    labels the limits too (None takes the scale's). ``default_axis`` and
    ``default_ticks`` are the axis and ticks where the theme sets no
    ``legend.axis.line``/``legend.ticks``."""

    angle: Any = None
    show_limits: Any = None
    default_axis: Any = field(default_factory=_default_bins_axis)
    default_ticks: Any = field(default_factory=_default_bins_ticks)
    name: str = "bins"


def guide_bins(
    title=_WAIVER,
    theme=None,
    angle=None,
    position=None,
    direction=None,
    override_aes=None,
    reverse=False,
    order=0,
    show_limits=None,
    **kwargs,
):
    """ggplot2's ``guide_bins``: ``position`` one of the sides or
    ``"inside"``, ``override.aes`` by ggplot2's aesthetic names, ``order``
    one whole number; the deprecated guide arguments set ``theme``."""
    from ._util import arg_match0
    from .aes import _canon

    theme = deprecated_guide_args(theme, **kwargs)
    if position is not None:
        position = arg_match0(position, [*_TRBL, "inside"], "position")
    order = _new_guide_checks(theme, order)
    return GuideBins(
        title=title,
        theme=theme,
        angle=angle,
        position=position,
        direction=direction,
        override_aes={_canon(k): v for k, v in (override_aes or {}).items()},
        reverse=reverse,
        order=order,
        show_limits=show_limits,
    )


def _r_is_numeric(x) -> bool:
    """R's ``is.numeric`` of a scale's ``breaks`` or ``labels``: a vector
    of numbers (not a waiver, function or text)."""
    if x is None or callable(x) or is_waiver(x) or isinstance(x, str):
        return False
    try:
        values = list(x)
    except TypeError:
        return isinstance(x, (int, float, np.number)) and not isinstance(x, bool)
    return all(
        isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))
        for v in values
    )


def _r_is_character(x) -> bool:
    """R's ``is.character`` of a scale's ``labels``: a vector of text."""
    if x is None or callable(x) or is_waiver(x):
        return False
    if isinstance(x, str):
        return True
    try:
        values = list(x)
    except TypeError:
        return False
    return all(isinstance(v, str) or v is None for v in values) and any(
        isinstance(v, str) for v in values
    )


def parse_binned_breaks(scale, breaks):
    """ggplot2's ``parse_binned_breaks``: ``(breaks, limits, bin_at)``,
    the breaks (NA, ``nan``, outside the limits, and at the limits when the
    scale's breaks were not given as numbers; NA dropped first with
    default or function labels), the limits and the middle of each bin;
    None without breaks. Text breaks are bins written ``(<lower>,
    <upper>]``, their bounds the breaks and limits."""
    import itertools
    import re

    labels = scale.labels
    if breaks is None:
        return None
    breaks = list(breaks)
    if is_waiver(labels) or callable(labels):
        breaks = [b for b in breaks if not _is_na(b)]
    if len(breaks) == 0:
        return None
    if all(isinstance(b, str) or b is None for b in breaks):
        nums = []
        for b in breaks:
            text = re.sub(r"\(|\)|\[|\]", "", "NA" if b is None else b)
            for part in re.split(r",\s?", text):
                try:
                    nums.append(float(part))
                except ValueError:
                    nums.append(math.nan)
        if any(math.isnan(v) for v in nums):
            raise ValueError(
                "Breaks are not formatted correctly for a bin legend.\n"
                "ℹ Use `(<lower>, <upper>]` format to indicate bins."
            )
        all_breaks = [nums[0], *(nums[2 * k + 1] for k in range(len(breaks)))]
        return all_breaks[1:-1], [all_breaks[0], all_breaks[-1]], list(breaks)
    breaks = [math.nan if _is_na(b) else float(b) for b in breaks]
    limits = [float(v) for v in scale.get_limits()]
    if not _r_is_numeric(scale.breaks):
        breaks = [math.nan if b in limits else b for b in breaks]
    lo, hi = min(limits), max(limits)
    breaks = [
        math.nan if math.isfinite(b) and (b < lo or b > hi) else b for b in breaks
    ]
    seen: list = []
    for v in [limits[0], *breaks, limits[1]]:
        key = "NA" if math.isnan(v) else v
        if key not in seen:
            seen.append(key)
    all_breaks = sorted(v for v in seen if v != "NA")
    bin_at = [b - (b - a) / 2 for a, b in itertools.pairwise(all_breaks)]
    return breaks, limits, bin_at


def _bins_key(scale, guide):
    """``GuideBins$extract_key`` and ``extract_params``: each bin's mapped
    value and then NA (``key[[aesthetic]]``), the labels at the bins'
    edges (``.label``: the breaks' and, where no break is at a limit, the
    limit's, NA for labels given as a vector), the edges' places from 0 to
    1 (``.value``) and whether to label each limit (``show.limits``: a
    break at the limit always, else the guide's, else the scale's), the
    keys reversed with ``reverse`` (the NA kept last). None without
    breaks."""
    import warnings

    parsed = parse_binned_breaks(scale, scale.get_breaks())
    if parsed is None:
        return None
    breaks, limits, bin_at = parsed
    if scale.is_discrete():
        mapped = list(scale.map(pl.Series(bin_at)).to_list())
    else:
        mapped = list(scale.map(np.asarray(bin_at, dtype=float)))
    mapped.append(None)
    n = len(mapped)
    values = [k / (n - 1) for k in range(n)]
    show: list = [None] * n
    labels = scale.get_labels(breaks)
    labels = [] if labels is None else list(labels)
    keep = [not _is_na(b) for b in breaks]
    labels = [lab for lab, k in zip(labels, keep) if k]
    breaks = [b for b, k in zip(breaks, keep) if k]
    given = scale.labels
    if _r_is_character(given) or _r_is_numeric(given):
        limit_lab = [None, None]
    else:
        limit_lab = scale.get_labels(limits)
        limit_lab = [None, None] if limit_lab is None else list(limit_lab)
    first = breaks[0] if breaks else math.nan
    last = breaks[-1] if breaks else math.nan
    if first in limits:
        show[0] = True
    else:
        labels = [limit_lab[0], *labels]
    if last in limits:
        show[n - 1] = True
    else:
        labels = [*labels, limit_lab[1]]

    show_limits = guide.show_limits
    if show_limits is None:
        show_limits = getattr(scale, "show_limits", None)
    show_limits = bool(show_limits) if show_limits is not None else False
    if show_limits and (_r_is_character(given) or _r_is_numeric(given)):
        warnings.warn(
            "`show.limits` is ignored when `labels` are given as a character "
            "vector.\nℹ Either add the limits to `breaks` or provide a "
            "function for `labels`.",
            UserWarning,
            stacklevel=4,
        )
        show_limits = False
    shown = tuple(show_limits if v is None else v for v in (show[0], show[-1]))
    if guide.reverse:
        labels = labels[::-1]
        values = [1 - v for v in values[::-1]]
        mapped = [*mapped[:-1][::-1], None]
    return mapped, labels, values, shown


_TRBL = ("top", "right", "bottom", "left")

# ``deprecated_guide_args``' parameters, by their Python names
_OLD_GUIDE_ARGS = (
    "title_position",
    "title_theme",
    "title_hjust",
    "title_vjust",
    "label",
    "label_position",
    "label_theme",
    "label_hjust",
    "label_vjust",
    "keywidth",
    "keyheight",
    "barwidth",
    "barheight",
    "byrow",
    "frame_colour",
    "frame_linewidth",
    "frame_linetype",
    "ticks",
    "ticks_colour",
    "ticks_linewidth",
    "axis",
    "axis_colour",
    "axis_linewidth",
    "axis_arrow",
)


def _warn_dots_used(dots: dict) -> None:
    """rlang's ``check_dots_used`` as a warning: the arguments in ``...``
    that no parameter took."""
    import warnings

    from .._rformat import r_deparse_scalar

    if not dots:
        return
    s = "s" if len(dots) > 1 else ""
    lines = "\n".join(f"• {k} = {r_deparse_scalar(v)}" for k, v in dots.items())
    warnings.warn(
        f"Arguments in `...` must be used.\n✖ Problematic argument{s}:\n{lines}\n"
        "ℹ Did you misspell an argument name?",
        UserWarning,
        stacklevel=4,
    )


def deprecated_guide_args(theme=None, default_unit="line", **kwargs):
    """ggplot2's ``deprecated_guide_args``: a guide's arguments from before
    ggplot2 3.5.0 (``barwidth``, ``ticks.colour``, ``label = FALSE`` ...)
    as the theme elements they set where ``theme`` sets none, the rest
    warned of as unused. ``ticks = FALSE`` and ``axis = FALSE`` set
    nothing, as in R. Their soft deprecation is silent from a user's call:
    lifecycle checks the environment of ``deprecated_guide_args``' caller,
    the guide's own."""
    from ._unit import is_unit, unit
    from .theme import element_blank, element_line, element_text
    from .theme import theme as theme_fn

    vals = {k: kwargs.pop(k) for k in _OLD_GUIDE_ARGS if k in kwargs}
    _warn_dots_used(kwargs)
    vals = {k: v for k, v in vals.items() if v is not None}
    if not vals:
        return theme

    def def_unit(x):
        return x if x is None or is_unit(x) else unit(x, default_unit)

    def first(*names):
        return next((vals[n] for n in names if vals.get(n) is not None), None)

    elements = {} if theme is None else dict(theme.elements)

    def replace_null(name, value):
        if elements.get(name) is None and value is not None:
            elements[name] = value

    replace_null("legend.title.position", vals.get("title_position"))
    replace_null("legend.text.position", vals.get("label_position"))
    replace_null("legend.byrow", vals.get("byrow"))
    replace_null("legend.key.width", def_unit(first("keywidth", "barwidth")))
    replace_null("legend.key.height", def_unit(first("keyheight", "barheight")))

    label_theme = vals.get("label_theme")
    if vals.get("label") is False:
        label_theme = element_blank()
    elif first("label_theme", "label_hjust", "label_vjust") is not None:
        label_theme = label_theme or element_text()
        label_theme = label_theme.replace(
            hjust=label_theme.hjust
            if label_theme.hjust is not None
            else vals.get("label_hjust"),
            vjust=label_theme.vjust
            if label_theme.vjust is not None
            else vals.get("label_vjust"),
        )
    replace_null("legend.text", label_theme)

    title_theme = vals.get("title_theme")
    if first("title_hjust", "title_vjust") is not None:
        title_theme = title_theme or element_text()
        title_theme = title_theme.replace(
            hjust=title_theme.hjust
            if title_theme.hjust is not None
            else vals.get("title_hjust"),
            vjust=title_theme.vjust
            if title_theme.vjust is not None
            else vals.get("title_vjust"),
        )
    replace_null("legend.title", title_theme)

    if first("frame_colour", "frame_linewidth", "frame_linetype") is not None:
        replace_null(
            "legend.frame",
            element_rect(
                colour=vals.get("frame_colour"),
                linewidth=vals.get("frame_linewidth"),
                linetype=vals.get("frame_linetype"),
            ),
        )
    if vals.get("ticks") is not False and (
        first("ticks_colour", "ticks_linewidth") is not None
    ):
        replace_null(
            "legend.ticks",
            element_line(
                colour=vals.get("ticks_colour"), linewidth=vals.get("ticks_linewidth")
            ),
        )
    if vals.get("axis") is not False and (
        first("axis_colour", "axis_linewidth", "axis_arrow") is not None
    ):
        replace_null(
            "legend.axis.line",
            element_line(
                colour=vals.get("axis_colour"),
                linewidth=vals.get("axis_linewidth"),
                arrow=vals.get("axis_arrow"),
            ),
        )
    return theme_fn({k: v for k, v in elements.items() if v is not None})


def _new_guide_checks(theme, order) -> int:
    """``new_guide``'s checks: ``theme`` a theme whose elements check,
    ``order`` one whole number (vctrs' ``vec_cast`` to integer)."""
    from ._util import stop_input_type
    from .theme import Theme, check_theme

    if theme is not None:
        if not isinstance(theme, Theme):
            stop_input_type(theme, "a <theme> object", "params$theme")
        check_theme(theme)
    return _vec_cast_order(order)


def _check_alpha(alpha) -> None:
    from ._util import check_number_decimal

    check_number_decimal(alpha, "alpha", min=0, max=1, allow_na=True)


def _default_ticks():
    from ._util import PT
    from .theme import element_line

    return element_line(colour="white", linewidth=0.5 / PT)


def _blank():
    from .theme import element_blank

    return element_blank()


@dataclass
class GuideColourbar:
    """ggplot2's ``GuideColourbar`` (:func:`guide_colourbar`): a bar of
    ``nbin`` colours of the scale's limits, ``display``ed as a raster,
    rectangles or a gradient, with ``alpha``, ticks at the breaks (the
    first's and last's per ``draw_lim``) and the labels, ``reverse``d on
    request. ``default_ticks`` and ``default_frame`` are the ticks and
    frame where the theme sets no ``legend.ticks``/``legend.frame``."""

    title: Any = _WAIVER
    theme: Any = None
    nbin: float = 300
    display: str = "raster"
    alpha: Any = math.nan
    draw_lim: tuple = (True, True)
    angle: Any = None
    position: Any = None
    direction: Any = None
    reverse: bool = False
    order: int = 0
    available_aes: tuple = ("colour", "color", "fill")
    default_ticks: Any = field(default_factory=_default_ticks)
    default_frame: Any = field(default_factory=_blank)
    name: str = "colourbar"


@dataclass
class GuideColoursteps(GuideColourbar):
    """ggplot2's ``GuideColoursteps`` (:func:`guide_coloursteps`): the
    scale's bins side by side, of equal size with ``even_steps``, else as
    wide as their breaks; ``show_limits`` labels the limits too (None
    takes the scale's). Its ticks are blank unless the theme draws
    them. Its ``name`` is the colourbar's, which ``guide_coloursteps``
    does not set."""

    even_steps: bool = True
    show_limits: Any = None
    default_ticks: Any = field(default_factory=_blank)


@dataclass
class GuideNone:
    """ggplot2's ``GuideNone`` (:func:`guide_none`): no guide."""

    title: Any = _WAIVER
    position: Any = _WAIVER


def guide_colourbar(
    title=_WAIVER,
    theme=None,
    nbin=None,
    display="raster",
    raster=DEPRECATED,
    alpha=math.nan,
    draw_ulim=True,
    draw_llim=True,
    angle=None,
    position=None,
    direction=None,
    reverse=False,
    order=0,
    available_aes=("colour", "color", "fill"),
    **kwargs,
):
    """ggplot2's ``guide_colourbar``: ``display`` one of ``"raster"``,
    ``"rectangles"``, ``"gradient"`` (the deprecated ``raster`` its first
    two), ``nbin`` 300 (15 for a gradient) by default, ``position`` one of
    the sides or ``"inside"``, ``alpha`` a number in [0, 1] or NA (NaN);
    the deprecated guide arguments set ``theme``."""
    from ._util import arg_match0, check_bool

    if raster is not DEPRECATED:
        deprecate_warn(
            "The `raster` argument of `guide_colourbar()` is deprecated as of "
            "ggplot2 3.5.0.\nℹ Please use the `display` argument instead.",
            stacklevel=3,
        )
        check_bool(raster, "raster")
        display = "raster" if raster else "rectangles"
    display = arg_match0(display, ["raster", "rectangles", "gradient"], "display")
    if nbin is None:
        nbin = 15 if display == "gradient" else 300
    theme = deprecated_guide_args(theme, **kwargs)
    if position is not None:
        position = arg_match0(position, [*_TRBL, "inside"], "position")
    _check_alpha(alpha)
    order = _new_guide_checks(theme, order)
    return GuideColourbar(
        title=title,
        theme=theme,
        nbin=nbin,
        display=display,
        alpha=alpha,
        draw_lim=(draw_llim is True, draw_ulim is True),
        angle=angle,
        position=position,
        direction=direction,
        reverse=reverse,
        order=order,
        available_aes=tuple(available_aes),
    )


guide_colorbar = guide_colourbar


def guide_coloursteps(
    title=_WAIVER,
    theme=None,
    alpha=math.nan,
    angle=None,
    even_steps=True,
    show_limits=None,
    direction=None,
    position=None,
    reverse=False,
    order=0,
    available_aes=("colour", "color", "fill"),
    **kwargs,
):
    """ggplot2's ``guide_coloursteps``: ``alpha`` a number in [0, 1] or NA
    (NaN); the deprecated guide arguments set ``theme``."""
    theme = deprecated_guide_args(theme, **kwargs)
    _check_alpha(alpha)
    order = _new_guide_checks(theme, order)
    return GuideColoursteps(
        title=title,
        theme=theme,
        alpha=alpha,
        angle=angle,
        even_steps=even_steps,
        show_limits=show_limits,
        direction=direction,
        position=position,
        reverse=reverse,
        order=order,
        available_aes=tuple(available_aes),
    )


guide_colorsteps = guide_coloursteps


def guide_none(title=_WAIVER, position=_WAIVER):
    """ggplot2's ``guide_none``: no guide (an axis's title is kept)."""
    return GuideNone(title=title, position=position)


def validate_guide(guide):
    """ggplot2's ``validate_guide``: a guide named by a string made by its
    ``guide_<name>()``; an unknown one an error."""
    makers = {
        "colourbar": guide_colourbar,
        "colorbar": guide_colourbar,
        "coloursteps": guide_coloursteps,
        "colorsteps": guide_coloursteps,
        "legend": guide_legend,
        "bins": guide_bins,
        "axis": guide_axis,
        "none": guide_none,
    }
    if isinstance(guide, str) and guide in makers:
        return makers[guide]()
    if isinstance(guide, (GuideColourbar, GuideLegend, GuideAxis, GuideNone)):
        return guide
    raise ValueError(f"Unknown guide: {guide}")


@dataclass
class GuideAxis:
    """ggplot2's ``guide_axis()``: how a position axis is drawn.

    * ``title`` — the axis title, over the scale's name and the plot's
      label (a waiver, the default, keeps theirs).
    * ``theme`` — a theme added to the plot's for this axis's line, ticks
      and tick labels.
    * ``check_overlap`` — drop labels that would overlap a previously
      kept one in spatial order along the axis: greedy first-fit, no
      reflow, after ``angle`` and ``n_dodge``.
    * ``angle`` — rotate tick labels (degrees, counter-clockwise).
    * ``n_dodge`` — split labels across this many rows to avoid overlap.
      Position ``i`` lands in row ``i % n_dodge`` (0-indexed).
    * ``minor_ticks`` — ticks at the minor breaks too
      (``axis.minor.ticks.*``, ``axis.minor.ticks.length.*``).
    * ``cap`` — the axis line cut back to the last tick (``"upper"``),
      the first (``"lower"``), both, or ``"none"``.
    * ``order`` — the guide's place among guides.
    * ``position`` — the side the axis is drawn on (``"bottom"``/``"top"``
      for x, ``"left"``/``"right"`` for y) instead of the scale's.
    """

    title: Any = _WAIVER
    theme: Any = None
    check_overlap: bool = False
    angle: float | None = None
    n_dodge: int = 1
    minor_ticks: bool = False
    cap: str = "none"
    order: int = 0
    position: str | None = None


def _vec_cast_order(order) -> int:
    """``new_guide``'s ``vec_cast(order, 0L)`` and ``vec_assert(size =
    1L)``: one whole number (or logical) as an integer."""
    from ._util import _r_vector

    kind, items, _ = _r_vector(order)
    if kind == "double":
        bad = [i for i, v in enumerate(items, 1) if v is not None and v != int(v)]
        if bad:
            raise ValueError(
                "Can't convert from `order` <double> to <integer> due to loss of "
                f"precision.\n• Locations: {', '.join(map(str, bad))}"
            )
    elif kind not in ("integer", "logical"):
        raise ValueError(f"Can't convert `order` <{kind}> to <integer>.")
    if len(items) != 1:
        raise ValueError(f"`order` must have size 1, not size {len(items)}.")
    return int(items[0]) if items[0] is not None else 0


def guide_axis(
    title=_WAIVER,
    theme=None,
    check_overlap=False,
    angle=None,
    n_dodge=1,
    minor_ticks=False,
    cap="none",
    order=0,
    position=None,
):
    """ggplot2's ``guide_axis(title, theme, check.overlap, angle, n.dodge,
    minor.ticks, cap, order, position)``: ``minor.ticks`` one logical, a
    logical ``cap`` ``"both"`` or ``"none"``, ``cap`` one of ``"none"``,
    ``"both"``, ``"upper"``, ``"lower"``; ``new_guide``'s checks of
    ``theme`` (a theme, its elements checked) and ``order`` (one whole
    number)."""
    from ._util import arg_match0, check_bool, stop_input_type
    from .theme import Theme, check_theme

    check_bool(minor_ticks, "minor.ticks")
    if isinstance(cap, (bool, np.bool_)):
        cap = "both" if cap else "none"
    cap = arg_match0(cap, ["none", "both", "upper", "lower"], "cap")
    if theme is not None:
        if not isinstance(theme, Theme):
            stop_input_type(theme, "a <theme> object", "params$theme")
        check_theme(theme)
    return GuideAxis(
        title=title,
        theme=theme,
        check_overlap=check_overlap,
        angle=angle,
        n_dodge=n_dodge,
        minor_ticks=bool(minor_ticks),
        cap=cap,
        order=_vec_cast_order(order),
        position=position,
    )


@dataclass
class Guides:
    """Per-aesthetic guide overrides — added to a ggplot via ``+``."""

    overrides: dict = field(default_factory=dict)


def guides(**kwargs):
    """Override the default guide for one or more aesthetics. Pass
    ``guide_legend()``, ``guide_axis()``, ``"none"``, etc. keyed by aes
    name (e.g. ``guides(x=guide_axis(angle=45))``); ``False`` is
    ``"none"`` with ggplot2's deprecation warning."""
    if any(v is False for v in kwargs.values()):
        deprecate_warn(
            'The `<scale>` argument of `guides()` cannot be `FALSE`. Use "none" '
            "instead as of ggplot2 3.3.4.",
            stacklevel=3,
        )
        kwargs = {k: "none" if v is False else v for k, v in kwargs.items()}
    return Guides(overrides=dict(kwargs))


def resolve_guide(plot, aes_name: str, scale):
    """``Guides$setup``'s guide for one scale and aesthetic: the
    ``guides()`` entry for the aesthetic, else the scale's ``guide``; None
    is the default for the scale's kind. A waiver is the setup's
    ``default``: the axis for a position aesthetic, ``guide_none()`` for
    any other. A scale's ``guide = FALSE`` is ``"none"`` with ggplot2's
    deprecation warning."""
    overrides = getattr(plot, "guide_overrides", {}) or {}
    guide = overrides.get(aes_name)
    if guide is None:
        guide = getattr(scale, "guide", None)
    if is_waiver(guide):
        guide = None if aes_name in ("x", "y") else "none"
    if guide is False:
        deprecate_warn(
            "The `guide` argument in `scale_*()` cannot be `FALSE`. This was "
            'deprecated in ggplot2 3.3.4.\nℹ Please use "none" instead.',
            stacklevel=3,
        )
        guide = "none"
    return guide


def _is_guide_none(guide) -> bool:
    return isinstance(guide, GuideNone) or (isinstance(guide, str) and guide == "none")


def apply_axis_guides(axes_list, plot) -> None:
    """Every panel's axes as ggplot2's axis guides draw them
    (:class:`~._guide_axis.AxisGrob`, by side in ``_hea_axis_grobs``):
    each drawn primary axis on its side with its guide (``guides()``'s,
    else its scale's), each drawn secondary axis on its own with its
    breaks; the axis line styled by the guide's ``theme`` and cut back by
    its ``cap``. A polar panel keeps matplotlib's ticks, its labels turned
    by the guide's ``angle``, else the theme's."""
    from ._guide_axis import axis_spec

    theme = plot.theme
    flipped = type(plot.coordinates).__name__ == "CoordFlip"
    scales = getattr(plot, "scales", None)

    for ax in axes_list:
        sides = getattr(ax, "_hea_axis_guides", None) or {
            "x": ("bottom", True),
            "y": ("left", True),
        }
        polar = getattr(ax, "name", None) == "polar"
        grobs = {}
        for axis_name in ("x", "y"):
            side, drawn = sides[axis_name]
            if not drawn:
                continue
            aes = ("y" if axis_name == "x" else "x") if flipped else axis_name
            scale = scales.get(aes) if scales is not None else None
            g = resolve_guide(plot, axis_name, scale)
            if polar:
                angle = _resolve_axis_angle(axis_name, g, theme, side)
                if angle is not None:
                    ax.tick_params(axis=axis_name, rotation=float(angle))
                continue
            spec = axis_spec(theme, axis_name, side, g)
            grobs[side] = _add_axis(ax, theme, spec, g, censor=_continuous(ax, aes))
        if polar:
            continue
        for axis_name, view in getattr(ax, "_hea_secondary_views", {}).items():
            if not view.drawn:
                continue
            aes = ("y" if axis_name == "x" else "x") if flipped else axis_name
            spec = axis_spec(theme, axis_name, view.side, view.guide)
            grobs[view.side] = _add_axis(
                ax,
                theme,
                spec,
                view.guide,
                breaks=(view.positions, view.labels),
                censor=_continuous(ax, aes),
            )
        ax._hea_axis_grobs = grobs


def _continuous(ax, aes: str) -> bool:
    """Whether the panel's ``aes`` scale is not discrete: its breaks are
    numbers, which ``Guide$extract_key`` censors to the panel's range."""
    from .scales.ordinal import ScaleOrdinal

    scale = getattr(ax, "_hea_panel_scales", {}).get(aes)
    return not isinstance(scale, ScaleOrdinal)


def _add_axis(ax, theme, spec, guide, breaks=None, censor=True):
    """One axis's grob added to panel ``ax``, unclipped, and its line (the
    spine on its side) styled by the guide's ``theme`` and cut back by its
    ``cap`` (``GuideAxis$extract_decor``)."""
    from ._guide_axis import AxisGrob
    from .render import _style_axis_line, cap_axis_line

    grob = AxisGrob(spec, breaks=breaks, censor=censor)
    ax.add_artist(grob)
    grob.set_clip_on(False)
    if isinstance(guide, GuideAxis):
        if guide.theme is not None:
            _style_axis_line(
                theme + guide.theme, ax.spines[spec.position], spec.aes, spec.position
            )
        if guide.cap != "none":
            major, _, minor = grob.key()
            cap_axis_line(ax, spec, guide.cap, major + minor)
    return grob


def _resolve_axis_angle(axis_name: str, guide, theme, side: str) -> float | None:
    """guide_axis(angle=) wins over the ``axis.text.<axis>.<side>``
    element's angle."""
    if isinstance(guide, GuideAxis) and guide.angle is not None:
        return guide.angle
    elem = theme.get(f"axis.text.{axis_name}.{side}")
    if isinstance(elem, element_text) and elem.angle is not None:
        return elem.angle
    return None

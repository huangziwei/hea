"""Build pipeline — turns a ``ggplot`` object into per-layer drawable data.

Evaluates each layer's aes mapping against its data, runs the stat and
position adjustment, trains and maps scales, applies coord transforms and
faceting, stitches in default-aes constants, and returns the per-layer
DataFrame ready for :func:`render.render`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ._util import by_layer, check_required_aesthetics, dapply, to_series
from .aes import Aes, defaults_aes
from .scales.list import ScalesList
from .scales.transformed import transform_column
from .theme import check_theme


@dataclass
class BuildOutput:
    data: list[pl.DataFrame]  # one per layer; columns = canonical aes names
    scales: ScalesList = None
    layout: pl.DataFrame | None = None  # one row per panel from facet.compute_layout
    layer_mappings: list[dict] | None = None
    layer_aes_params: list[dict] | None = None
    panel_scales: dict = field(default_factory=dict)
    coord: object = None
    # each layer's ``setup_params`` result, ggplot2's ``computed_geom_params``
    geom_params: list[dict] | None = None
    # ``setup_plot_labels``' labels, the plot's ``labs()`` first
    labels: dict = field(default_factory=dict)
    # ``Guides$setup``'s guide for each non-position aesthetic, made once
    guides: dict | None = None
    # the colourbar guides' specs, the legends' groups and each position's
    # guide box, each made once
    colourbar_specs: list | None = None
    legend_groups: list | None = None
    guide_boxes: dict | None = None
    # each layer's ``computed_stat_params``
    stat_params: list[dict] | None = None
    # each layer's ``after_scale()`` modifiers, by aesthetic
    modifiers: list[dict] | None = None
    # each layer's data before the non-position scales map it, which the
    # legends' ``keep_key_data`` reads
    unmapped: list[pl.DataFrame] | None = None


_NON_POSITIONAL_AES = (
    "colour",
    "fill",
    "size",
    "linewidth",
    "alpha",
    "shape",
    "linetype",
)


def _positional_aes_for(axis: str) -> tuple[str, ...]:
    """ggplot2's ``x_aes`` or ``y_aes``: the aesthetics an axis's scale
    trains on and maps."""
    from ._util import X_AES, Y_AES

    return X_AES if axis == "x" else Y_AES


def _share_key(panel_row: dict, axis: str):
    """The panel's position scale for ``axis``: the layout's ``SCALE_X`` or
    ``SCALE_Y``; panels with the same one share a scale."""
    return panel_row.get("SCALE_X" if axis == "x" else "SCALE_Y", 1)


def _train_panel_scales(plot, scales, layers_data, layout, stat_scales=None) -> dict:
    """ggplot2's ``Layout$reset_scales`` and ``train_position`` after the
    position: the panel scales trained before the stat, reset when the
    facet shrinks (a discrete one keeps its levels), and for an axis that
    had none then, clones of the plot's scale per share group; each trained
    on its panels' data."""
    import copy

    panel_scales: dict = {}
    if layout is None or len(layout) == 0:
        return panel_scales

    facet = getattr(plot, "facet", None)
    if facet is None:
        return panel_scales
    stat_scales = stat_scales or {}
    shrink = bool(getattr(facet, "shrink", True))

    global_x = scales.get("x") if scales is not None else None
    global_y = scales.get("y") if scales is not None else None

    reset: set = set()

    def _panel_scale(pid, axis, key, by_key, global_sc):
        if global_sc is None:
            return None
        if key in by_key:
            return by_key[key]
        sc = stat_scales.get(pid, {}).get(axis)
        if sc is None or type(sc) is not type(global_sc):
            sc = copy.deepcopy(global_sc)
            _clear_scale(sc)
        elif shrink and id(sc) not in reset:
            _reset_scale(sc)
            reset.add(id(sc))
        by_key[key] = sc
        return sc

    key_to_scale_x: dict = {}
    key_to_scale_y: dict = {}
    for panel_row in layout.iter_rows(named=True):
        pid = panel_row["PANEL"]
        kx = _share_key(panel_row, "x")
        ky = _share_key(panel_row, "y")
        panel_scales[pid] = {
            "x": _panel_scale(pid, "x", kx, key_to_scale_x, global_x),
            "y": _panel_scale(pid, "y", ky, key_to_scale_y, global_y),
        }

    panel_to_keys: dict = {
        r["PANEL"]: (_share_key(r, "x"), _share_key(r, "y"))
        for r in layout.iter_rows(named=True)
    }
    for df in layers_data:
        if "PANEL" not in df.columns:
            continue
        for pid, (kx, ky) in panel_to_keys.items():
            sub = df.filter(pl.col("PANEL") == pid)
            if len(sub) == 0:
                continue
            scale_x = key_to_scale_x.get(kx)
            scale_y = key_to_scale_y.get(ky)
            if scale_x is not None:
                for col in _positional_aes_for("x"):
                    if col in sub.columns:
                        _train_series(scale_x, sub[col])
            if scale_y is not None:
                for col in _positional_aes_for("y"):
                    if col in sub.columns:
                        _train_series(scale_y, sub[col])
    return panel_scales


def _reset_scale(sc) -> None:
    """A position scale's ``reset``: a continuous scale forgets its range,
    a discrete one only its continuous range, a binned one is retrained on
    its limits and breaks."""
    from .scales.binned import ScaleBinnedPosition
    from .scales.ordinal import ScaleOrdinal

    if isinstance(sc, (ScaleOrdinal, ScaleBinnedPosition)):
        sc.reset()
    elif hasattr(sc, "range_"):
        sc.range_ = None


def _clear_scale(sc) -> None:
    """A position scale's ``clone``: untrained, with fresh ranges."""
    from .scales.ordinal import ScaleOrdinal

    if isinstance(sc, ScaleOrdinal):
        sc.levels = None
        sc.factor = None
        sc.range_c = None
    elif hasattr(sc, "range_"):
        sc.range_ = None


def _train_series(scale, series) -> None:
    """Train ``scale`` on ``series``, flattening list-typed columns first."""
    import polars as pl

    if isinstance(series.dtype, pl.List):
        series = series.explode().drop_nulls()
    scale.train(series)


def build(plot) -> BuildOutput:
    """Run the build pipeline. Returns per-layer drawable frames.

    Order:

    1. Per layer: ``compute_aesthetics`` → ``add_group`` → ``stat`` → ``position``.
    2. Auto-register default scales (``ScaleContinuous`` for x/y;
       ``ScaleDiscreteColor`` for string-typed colour/fill).
    3. Train all scales across all layer data.
    4. Map non-positional scales — replaces the column with the scale's
       output (e.g. species names → hex codes for colour).
    5. Per layer: ``aes_params`` (layer constants override mapped values)
       → ``default_aes`` (geom defaults fill anything still missing).

    Stat runs before aes_params/default_aes because stats like ``stat_bin``
    change the row count; broadcasting a length-N constant onto a length-K
    stat output would mismatch.

    Mapping happens after stat/position because counts per fill *value*
    (not per fill *colour*) is what stats like ``stat_count`` need.
    """
    facet = plot.facet
    facet_vars = facet.facet_vars()

    layer_data: list = []
    for i, layer in enumerate(plot.layers):
        with by_layer(i, "computing layer data"):
            layer_data.append(_layer_data(layer, plot))
    layout, layer_data = _setup_layout(plot, layer_data)

    resolved: list[tuple] = []  # (layer, ld, mapping, effective_aes_params)
    for i, layer in enumerate(plot.layers):
        ld = layer_data[i]
        with by_layer(i, "setting up layer"):
            mapping = _resolve_mapping(layer, plot)
            layer_eff_params = layer.aes_params
            if layer.map_string_params:
                mapping, layer_eff_params = _promote_string_aes_params(
                    mapping, layer.aes_params, ld
                )
        resolved.append((layer, ld, mapping, layer_eff_params))

    scales = plot.scales.copy()
    deferred_after_stat: list[dict] = []  # one per layer
    deferred_after_scale: list[dict] = []
    effective_aes_params: list[dict] = []  # per-layer; reduced after promotion.
    stage: list[pl.DataFrame] = []
    ordered_aes: list[frozenset[str]] = []
    for i, (layer, ld, mapping, layer_eff_params) in enumerate(resolved):
        effective_aes_params.append(layer_eff_params)
        immediate, after_stat_map, after_scale_map = _split_deferred(mapping)
        with by_layer(i, "computing aesthetics"):
            df, ordered = _compute_aesthetics(
                immediate,
                ld,
                plot.plot_env,
                getattr(layer.geom, "check_constant_aes", True),
            )
            # scales_add_defaults on the evaluated aesthetics
            for aes in _NON_POSITIONAL_AES:
                if aes in df.columns:
                    scales.get_or_default_for_data(aes, df[aes], aes in ordered)
            for axis in ("x", "y"):
                if axis in df.columns and df[axis].dtype.is_temporal():
                    scales.get_or_default(axis, data=df[axis])
        ordered_aes.append(ordered)
        aesthetics = [c for c in df.columns if c != "PANEL"]
        with by_layer(i, "computing aesthetics"):
            df = _add_group(df, aesthetics)
        df = _apply_scale_transforms_pre_stat(df, scales)
        stage.append(df)
        deferred_after_stat.append(after_stat_map)
        deferred_after_scale.append(after_scale_map)

    from .labels import setup_plot_labels

    labels = setup_plot_labels(
        plot,
        [r[0] for r in resolved],
        [r[2] for r in resolved],
        effective_aes_params,
        [r[1] for r in resolved],
    )

    # Layout$train_position and map_position before the stats
    # (plot-build.R:72-79), so a stat sees its panel's scales
    stat_scales = _train_position(plot, scales, stage, layout)
    stage = [_map_position(df, stat_scales) for df in stage]

    pre_position: list[pl.DataFrame] = []
    computed_stat_params: list[dict] = []
    for i, ((layer, _, mapping, _), df, after_stat_map) in enumerate(
        zip(resolved, stage, deferred_after_stat)
    ):
        with by_layer(i, "computing stat"):
            df, stat_params = _stat_per_panel(df, layer, facet_vars, stat_scales)
        computed_stat_params.append(stat_params)
        with by_layer(i, "mapping stat to aesthetics"):
            df, stat_ordered = _map_statistic(
                df, layer, mapping, after_stat_map, plot.scales, plot.plot_env
            )
        pre_position.append(df)
        ordered_aes[i] = ordered_aes[i] | stat_ordered

    for i, (df, ordered) in enumerate(zip(pre_position, ordered_aes)):
        # scales_add_defaults on the stat's new aesthetics (map_statistic)
        with by_layer(i, "mapping stat to aesthetics"):
            for axis in ("x", "y"):
                sibling_for_dtype = next(
                    (
                        df[c]
                        for c in _positional_aes_for(axis)
                        if c in df.columns and not isinstance(df[c].dtype, pl.List)
                    ),
                    None,
                )
                if sibling_for_dtype is not None:
                    scales.get_or_default(axis, data=sibling_for_dtype)
            for aes in _NON_POSITIONAL_AES:
                if aes in df.columns:
                    scales.get_or_default_for_data(aes, df[aes], aes in ordered)
    # ScalesList$add_missing(c("x", "y")): a continuous scale for a position
    # no layer has
    for axis in ("x", "y"):
        scales.get_or_default(axis)

    first_scales = next(iter(stat_scales.values()), {})
    for axis in ("x", "y"):
        if axis not in first_scales and scales.get(axis) is not None:
            first_scales = {**first_scales, axis: scales.get(axis)}
    panel_ids = layout["PANEL"].to_list() if layout is not None else None
    layers_data: list[pl.DataFrame] = []
    computed_geom_params: list[dict] = []
    for i, (layer, df, layer_aes) in enumerate(
        zip(plot.layers, pre_position, effective_aes_params)
    ):
        # Layer$compute_geom_1, then Layer$compute_position
        geom_params: dict = {}
        if len(df):
            with by_layer(i, "setting up geom"):
                check_required_aesthetics(
                    layer.geom.required_aes,
                    [*df.columns, *(layer_aes or {})],
                    layer.geom.snake_class(),
                    call="compute_geom_1",
                )
                geom_params = layer.geom.setup_params(
                    df,
                    {
                        **dict(layer.geom_params),
                        **dict(layer_aes or {}),
                        "na_rm": layer.na_rm,
                        "scales": first_scales,
                        "panel_ids": panel_ids,
                    },
                )
                df = layer.geom.setup_data(df, geom_params)
        computed_geom_params.append(geom_params)
        with by_layer(i, "computing position"):
            df = _position_per_panel(df, layer, facet_vars, stat_scales)
        layers_data.append(df)

    # a binned position scale's reset marks it as after the stat, which
    # only the panels' clones are; the plot's stays as given
    from .scales.binned import ScaleBinnedPosition

    for axis in ("x", "y"):
        sc = scales.get(axis)
        if sc is not None and not isinstance(sc, ScaleBinnedPosition):
            _reset_scale(sc)
    for df in layers_data:
        for aes_name, scale in list(scales.items()):
            if aes_name in ("x", "y"):
                if isinstance(scale, ScaleBinnedPosition):
                    continue
                for col in _positional_aes_for(aes_name):
                    if col in df.columns:
                        _train_series(scale, df[col])
            elif aes_name in df.columns:
                scale.train(df[aes_name])

    panel_scales = _train_panel_scales(plot, scales, layers_data, layout, stat_scales)
    layers_data = [_map_position(df, panel_scales) for df in layers_data]

    # plot_theme(plot): the theme's elements checked against the tree
    check_theme(plot.theme)
    from .guides import _plot_theme

    theme = _plot_theme(plot)
    scales.set_palettes(theme)

    unmapped = list(layers_data)
    for i, df in enumerate(layers_data):
        for aes_name, scale in list(scales.items()):
            if aes_name in ("x", "y"):
                continue
            if aes_name in df.columns:
                mapped = scale.map(df[aes_name])
                if isinstance(mapped, pl.Series):
                    df = df.with_columns(mapped.alias(aes_name))
                elif mapped is not df[aes_name]:
                    df = df.with_columns(pl.Series(aes_name, mapped))
        layers_data[i] = df

    for i, layer in enumerate(plot.layers):
        df = layers_data[i]
        with by_layer(i, "setting up geom aesthetics"):
            df = _use_defaults(
                df,
                layer.geom,
                effective_aes_params[i],
                deferred_after_scale[i],
                plot.plot_env,
                theme,
            )
        with by_layer(i, "finishing layer stat"):
            df = layer.stat.finish_layer(df, computed_stat_params[i])
        layers_data[i] = df

    layer_mappings = [dict(m) if m is not None else {} for _, _, m, _ in resolved]
    layer_aes_params_out = [dict(p) if p is not None else {} for _, _, _, p in resolved]
    return BuildOutput(
        data=layers_data,
        scales=scales,
        layout=layout,
        layer_mappings=layer_mappings,
        layer_aes_params=layer_aes_params_out,
        panel_scales=panel_scales,
        coord=plot.coordinates,
        geom_params=computed_geom_params,
        labels=labels,
        stat_params=computed_stat_params,
        modifiers=deferred_after_scale,
        unmapped=unmapped,
    )


def drawable_data(plot, build_output) -> list[pl.DataFrame]:
    """Each layer's built data through its geom's ``handle_na``, once per
    layer before any panel is drawn, as ggplot2's ``Layer$draw_geom``
    (layer.R:838-846)."""
    out = []
    for i, (layer, df) in enumerate(zip(plot.layers, build_output.data)):
        with by_layer(i, "converting geom to grob"):
            out.append(layer.geom.handle_na(df, layer.na_rm))
    return out


def _split_deferred(mapping):
    """Return ``(immediate, after_stat_map, after_scale_map)`` from a mapping:
    the ``after_scale()`` expressions and the ``from_theme()`` values
    (kept as such) are the modifiers ``Layer$compute_geom_2`` takes."""
    from .aes import AfterScale, AfterStat, FromTheme

    immediate = type(mapping)()
    after_stat_map: dict = {}
    after_scale_map: dict = {}
    for name, value in mapping.items():
        if isinstance(value, AfterStat):
            after_stat_map[name] = value.expr
        elif isinstance(value, AfterScale):
            after_scale_map[name] = value.expr
        elif isinstance(value, FromTheme):
            after_scale_map[name] = value
        else:
            immediate[name] = value
    return immediate, after_stat_map, after_scale_map


def _setup_layout(plot, layer_data: list) -> tuple:
    """ggplot2's ``Layout$setup`` (layout.R): the facet's parameters from
    the plot's and the layers' data, the panel layout
    (``Facet$compute_layout``, then the coord's ``setup_layout``) and each
    layer's data placed in its panels (``Facet$map_data``)."""
    from .facets.facet import check_layout

    facet = plot.facet
    data = [plot.data, *layer_data]
    params = facet.setup_params(data)
    params["plot_env"] = getattr(plot, "plot_env", None) or {}
    layout = facet.compute_layout(data, params)
    layout = coord_setup_layout(plot.coordinates, layout)
    check_layout(layout)
    return layout, [facet.map_data(d, layout, params) for d in layer_data]


def coord_setup_layout(coord, layout: pl.DataFrame) -> pl.DataFrame:
    """``Coord$setup_layout``: ``COORD``, each panel's distinct pair of
    ``SCALE_X`` and ``SCALE_Y``; ``CoordFlip`` swaps the two first."""
    from .coords.flip import CoordFlip

    keys = list(zip(layout["SCALE_X"].to_list(), layout["SCALE_Y"].to_list()))
    first: dict = {}
    for k in keys:
        first.setdefault(k, len(first) + 1)
    layout = layout.with_columns(
        COORD=pl.Series("COORD", [first[k] for k in keys], dtype=pl.Int64)
    )
    if isinstance(coord, CoordFlip):
        layout = layout.with_columns(
            SCALE_X=layout["SCALE_Y"], SCALE_Y=layout["SCALE_X"]
        )
    return layout


def _train_position(plot, scales, data, layout) -> dict:
    """ggplot2's ``Layout$train_position`` before the stats: the plot's x
    and y scales, the default one for the data added where the plot has
    none (``scales_add_defaults``), cloned per share group of panels and
    trained on the positional aesthetics of every layer in those panels, a
    layer without ``PANEL`` training them all. A discrete plot scale is
    trained on all the data too, for the levels the axis and the guides
    read."""
    import copy

    from .scales.binned import ScaleBinnedPosition
    from .scales.continuous import ScaleContinuous
    from .scales.ordinal import ScaleOrdinal, is_discrete_dtype

    if layout is None or len(layout) == 0:
        return {}
    base = {}
    for axis in ("x", "y"):
        sc = scales.get(axis)
        if sc is None:
            series = next(
                (
                    df[c]
                    for df in data
                    for c in _positional_aes_for(axis)
                    if c in df.columns and not isinstance(df[c].dtype, pl.List)
                ),
                None,
            )
            if series is not None:
                sc = scales.get_or_default(axis, data=series)
        if isinstance(sc, (ScaleContinuous, ScaleOrdinal)):
            base[axis] = sc
    by_key: dict = {}
    panel_scales: dict = {}
    for row in layout.iter_rows(named=True):
        pid = row["PANEL"]
        panel_scales[pid] = {}
        for axis in ("x", "y"):
            if axis not in base:
                continue
            key = (axis, _share_key(row, axis))
            if key not in by_key:
                clone = copy.deepcopy(base[axis])
                _clear_scale(clone)
                by_key[key] = clone
            panel_scales[pid][axis] = by_key[key]

    def _trains(scale, dtype) -> bool:
        if isinstance(dtype, pl.List):
            return False
        if isinstance(scale, ScaleBinnedPosition):
            return True
        if isinstance(scale, ScaleOrdinal):
            return is_discrete_dtype(dtype) or dtype.is_numeric()
        return dtype.is_numeric()

    for df in data:
        for axis, scale in base.items():
            if isinstance(scale, ScaleOrdinal):
                for col in _positional_aes_for(axis):
                    if col in df.columns and is_discrete_dtype(df[col].dtype):
                        scale.train(df[col])
        for pid, sc in panel_scales.items():
            sub = df if "PANEL" not in df.columns else df.filter(pl.col("PANEL") == pid)
            if len(sub) == 0:
                continue
            for axis, scale in sc.items():
                for col in _positional_aes_for(axis):
                    if col in sub.columns and _trains(scale, sub[col].dtype):
                        scale.train(sub[col])
    return panel_scales


def _map_position(df: pl.DataFrame, panel_scales: dict) -> pl.DataFrame:
    """ggplot2's ``Layout$map_position``: on a discrete scale a discrete
    value becomes its position among the panel's limits (NA outside them)
    and a continuous one a double; a continuous scale's ``map`` (its
    ``oob`` against its limits, then ``na.value``), a binned one's before
    the stat giving integers (``cut``'s codes). A layer without ``PANEL``
    takes the first panel's scales. A logical on a continuous scale is
    mapped as the numbers 0 and 1 (``as.numeric``)."""
    from .scales.binned import ScaleBinnedPosition
    from .scales.continuous import ScaleContinuous
    from .scales.ordinal import ScaleOrdinal, is_discrete_dtype

    if not panel_scales or len(df) == 0 or len(df.columns) == 0:
        return df
    if "PANEL" in df.columns:
        panel = df["PANEL"].to_numpy()
    else:
        panel = np.full(len(df), next(iter(panel_scales)))
    for axis in ("x", "y"):
        for col in _positional_aes_for(axis):
            if col not in df.columns or isinstance(df[col].dtype, pl.List):
                continue
            dtype = df[col].dtype
            discrete = is_discrete_dtype(dtype)
            if not discrete and not dtype.is_numeric():
                continue
            v = None
            codes = False
            for pid, sc in panel_scales.items():
                scale = sc.get(axis)
                rows = panel == pid
                if scale is None or not rows.any():
                    continue
                if isinstance(scale, ScaleOrdinal):
                    if v is None:
                        v = (
                            np.full(len(df), np.nan)
                            if discrete
                            else df[col].cast(pl.Float64).to_numpy().copy()
                        )
                    if discrete:
                        v[rows] = scale.map(df[col].filter(pl.Series(rows))).to_numpy()
                    continue
                if not isinstance(scale, ScaleContinuous) or (
                    discrete and dtype not in (pl.Boolean, pl.Null)
                ):
                    continue
                if v is None:
                    v = df[col].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
                codes = isinstance(scale, ScaleBinnedPosition) and not scale.after_stat
                v[rows] = scale.map(v[rows])
            if v is not None:
                out = pl.Series(col, v, nan_to_null=codes)
                df = df.with_columns(out.cast(pl.Int32) if codes else out)
    return df


def _apply_scale_transforms_pre_stat(df: pl.DataFrame, scales) -> pl.DataFrame:
    """ggplot2's ``scales_transform_df`` before the stat, with the build's
    scales (the plot's own, and the defaults ``scales_add_defaults`` made
    for date, date-time and time ``x`` and ``y`` and for the other
    aesthetics): the position columns through their scale's transform; a
    date, date-time or time column through its temporal scale's
    ``transform`` (into its numbers, the scale taking the data's time
    zone), numbers given to one warned about; the other aesthetics'
    columns through their scale's transform."""
    from .scales.temporal import ScaleDate, ScaleDatetime, ScaleTime

    if df is None or len(df) == 0 or len(df.columns) == 0:
        return df
    for axis in ("x", "y"):
        sc = scales.get(axis)
        if sc is None:
            continue
        trans = getattr(sc, "transform", None)
        if trans is None or trans.name == "identity":
            continue
        for sibling in _positional_aes_for(axis):
            if sibling not in df.columns:
                continue
            s = df[sibling]
            if isinstance(sc, (ScaleDate, ScaleDatetime, ScaleTime)) and (
                s.dtype.is_temporal() or s.dtype.is_numeric()
            ):
                df = df.with_columns(pl.Series(sibling, sc.scale_transform(s)))
                continue
            if not s.dtype.is_numeric():
                continue
            df = df.with_columns(
                pl.Series(sibling, transform_column(trans, s.to_numpy()))
            )
    for aes, sc in scales.items():
        trans = getattr(sc, "transform", None)
        if aes in ("x", "y") or aes not in df.columns or trans is None:
            continue
        if trans.name == "identity" or aes in _positional_aes_for(
            "x"
        ) + _positional_aes_for("y"):
            continue
        s = df[aes]
        if s.dtype.is_temporal():
            df = df.with_columns(pl.Series(aes, trans.transform(s)))
        elif s.dtype.is_numeric():
            df = df.with_columns(pl.Series(aes, transform_column(trans, s.to_numpy())))
    return df


def _map_statistic(
    df, layer, mapping, after_stat_map, scales, env
) -> tuple[pl.DataFrame, frozenset[str]]:
    """ggplot2's ``Layer$map_statistic`` (layer.R:646-689): the layer's
    ``after_stat()`` mappings, then the stat's ``after_stat()`` defaults
    the layer does not map, evaluated on the stat output with its
    positional columns back-transformed, and transformed again unless the
    stat says not to. Also the aesthetics whose value is one of the stat's
    ordered factors (``ordered_vars``), which ``scale_type`` makes
    ordinal."""
    if df is None or len(df) == 0 or len(df.columns) == 0:
        return df, frozenset()
    new = dict(after_stat_map)
    for a, e in layer.stat.default_aes_after_stat.items():
        if a not in mapping:
            new[a] = e
    if not new:
        return df, frozenset()
    data_orig = _scales_df(df, scales, inverse=True)
    ordered_vars = getattr(layer.stat, "ordered_vars", ())
    ordered: set[str] = set()
    columns = []
    for a, e in new.items():
        value = _eval_aes_value(e, data_orig, env)
        if (
            isinstance(value, pl.Series)
            and isinstance(value.dtype, pl.Enum)
            and value.name in ordered_vars
        ):
            ordered.add(a)
        columns.append(to_series(value, len(df), name=a))
    stat_data = pl.DataFrame(columns)
    if layer.stat.retransform:
        stat_data = _scales_df(stat_data, scales, inverse=False)
    return df.with_columns(stat_data.get_columns()), frozenset(ordered)


def _scales_df(df: pl.DataFrame, scales, *, inverse: bool) -> pl.DataFrame:
    """ggplot2's ``ScalesList$transform_df`` (with ``check_transformation``'s
    warning per column) or ``backtransform_df``: each positional scale with
    a transform, applied to its aesthetics in ``df``."""
    for axis in ("x", "y"):
        sc = scales.get(axis)
        trans = getattr(sc, "transform", None) if sc is not None else None
        if trans is None or trans.name == "identity":
            continue
        for aes in _positional_aes_for(axis):
            if aes not in df.columns or not df[aes].dtype.is_numeric():
                continue
            arr = df[aes].to_numpy()
            if inverse:
                with np.errstate(all="ignore"):
                    out = np.asarray(
                        trans.inverse(np.asarray(arr, dtype=float)), dtype=float
                    )
            else:
                out = transform_column(trans, arr)
            df = df.with_columns(pl.Series(aes, out))
    return df


def _stat_per_panel(
    df: pl.DataFrame, layer, facet_vars: list[str], panel_scales: dict
) -> tuple[pl.DataFrame, dict]:
    """ggplot2's ``Layer$compute_statistic``: the stat's ``setup_params``
    and ``setup_data`` over the layer's data, then ``Stat$compute_layer``:
    the missing values dropped once and the stat run on each panel in order
    (``dapply`` by ``PANEL``) with that panel's scales in
    ``params["scales"]``; StatIdentity returns the data as it is. Returns
    the data and the computed parameters (``computed_stat_params``)."""
    from .stats.identity import StatIdentity

    if isinstance(layer.stat, StatIdentity) or len(df) == 0:
        return df, {}
    keys = [v for v in ("PANEL", *facet_vars) if v in df.columns]
    first = next(iter(panel_scales.values()), {})
    given = {**dict(layer.geom_params), **dict(layer.aes_params)}
    params = layer.stat.setup_params(
        df,
        {
            **{k: v for k, v in given.items() if k in layer.stat.layer_parameters()},
            **dict(layer.stat_params),
            "na_rm": layer.na_rm,
            "scales": first,
        },
        keys,
    )
    df = layer.stat.setup_data(df, params)
    check_required_aesthetics(
        layer.stat.required_aes,
        [*df.columns, *params],
        layer.stat.snake_class(),
        call="compute_layer",
    )
    df = layer.stat.remove_missing(df, layer.na_rm)

    def per_panel(data: pl.DataFrame, params: dict, fn) -> pl.DataFrame:
        """``dapply(data, "PANEL", ...)``: ``fn`` on each panel's rows,
        with that panel's scales in ``params["scales"]`` and its id in
        ``params["PANEL"]``."""

        def run(panel: pl.DataFrame) -> pl.DataFrame:
            pid = panel["PANEL"][0] if "PANEL" in panel.columns and len(panel) else None
            return fn(
                panel, {**params, "scales": panel_scales.get(pid, first), "PANEL": pid}
            )

        if "PANEL" not in data.columns:
            return run(data)
        return dapply(data, "PANEL", run)

    return layer.stat.compute_layer(df, params, per_panel), params


def _position_per_panel(
    df: pl.DataFrame, layer, facet_vars: list[str], panel_scales: dict | None = None
) -> pl.DataFrame:
    """ggplot2's ``Layer$compute_position``: the position's ``use_defaults``,
    ``setup_params`` and ``setup_data`` on the layer's data, then
    ``compute_panel`` on each panel in order with that panel's scales;
    PositionIdentity returns the data as it is."""
    from .positions.identity import PositionIdentity

    position = layer.position
    if isinstance(position, PositionIdentity) or len(df) == 0:
        return df
    panel_scales = panel_scales or {}
    first = next(iter(panel_scales.values()), {})
    df = position.use_defaults(df, layer.aes_params)
    params = position.setup_params(df, first)
    df = position.setup_data(df, params)
    if "PANEL" not in df.columns or position.layer_wide:
        return position.compute_panel(df, params, first)

    def run(panel: pl.DataFrame) -> pl.DataFrame:
        if len(panel) == 0:
            return pl.DataFrame()
        return position.compute_panel(
            panel, params, panel_scales.get(panel["PANEL"][0], first)
        )

    return dapply(df, "PANEL", run)


def _add_group(df: pl.DataFrame, aesthetics=None) -> pl.DataFrame:
    """ggplot2's ``add_group`` (grouping.R): a given ``group`` renumbered by
    ``id(drop = TRUE)``; otherwise the ``id()`` of the discrete aesthetics
    (factor, character or logical) other than ``label`` and ``PANEL``, or
    ``-1`` when there are none."""
    from .scales.ordinal import is_discrete_dtype

    if len(df) == 0:
        return df
    if "group" in df.columns:
        cols = ["group"]
    else:
        names = df.columns if aesthetics is None else aesthetics
        cols = [
            c
            for c in names
            if c in df.columns
            and c not in ("label", "PANEL")
            and is_discrete_dtype(df[c].dtype)
        ]
        if not cols:
            return df.with_columns(group=pl.lit(-1, dtype=pl.Int64))
    ids = np.stack([_id_var(df[c]) for c in cols], axis=1)
    _, inv = np.unique(ids, axis=0, return_inverse=True)
    return df.with_columns(pl.Series("group", inv.reshape(-1) + 1, dtype=pl.Int64))


def _id_var(s: pl.Series) -> np.ndarray:
    """ggplot2's ``id_var(x, drop = TRUE)``: each value's 1-based rank among
    the sorted unique values, NA last (a factor sorts by its levels, text
    under R's collation)."""
    from .scales.ordinal import _sort_chr, chr_series

    isna = s.is_null().to_numpy()
    if s.dtype in (pl.Categorical, pl.Enum):
        key = s.to_physical().fill_null(0).cast(pl.Float64).to_numpy()
    elif s.dtype in (pl.Utf8, pl.Boolean, pl.Null):
        chr_s = chr_series(s)
        order = _sort_chr(chr_s.unique().to_list(), na_rm=True)
        rank = {v: float(i) for i, v in enumerate(order)}
        key = (
            chr_s.replace_strict(rank, default=0.0, return_dtype=pl.Float64)
            .fill_null(0.0)
            .to_numpy()
        )
    else:
        v = s.cast(pl.Float64).to_numpy()
        isna = isna | np.isnan(v)
        key = np.where(isna, 0.0, v)
    pairs = np.stack([isna.astype(float), key], axis=1)
    _, inv = np.unique(pairs, axis=0, return_inverse=True)
    return inv.reshape(-1) + 1


def _layer_data(layer, plot) -> pl.DataFrame:
    """``Layer$layer_data``: the plot's data, the layer's own, or what the
    layer's function makes of the plot's (which must be a data frame)."""
    from ._util import fortify

    if layer.data is None:
        return plot.data
    if callable(layer.data):
        data = fortify(layer.data(plot.data))
        if not isinstance(data, pl.DataFrame):
            raise TypeError("`layer_data()` must return a <data.frame>.")
        return data
    return layer.data


def _resolve_mapping(layer, plot) -> Aes:
    """``Layer$setup_layer``'s ``computed_mapping``: when the layer
    inherits, ``defaults(layer mapping, plot mapping)``, the layer's
    aesthetics and then the plot's others, with the deprecation for a plot
    ``size`` that a line geom takes as its linewidth."""
    if layer.inherit_aes:
        merged = defaults_aes(layer.mapping, plot.mapping)
        geom = layer.geom
        if (
            geom.rename_size
            and "size" in (plot.mapping or {})
            and "linewidth" not in merged
            and "linewidth" in geom.aesthetics()
        ):
            from .layer import deprecate_size_for_lines

            deprecate_size_for_lines()
        return merged
    return layer.mapping if layer.mapping is not None else Aes()


def _compute_aesthetics(
    mapping: Aes, data: pl.DataFrame, env: dict, check_constant: bool = True
) -> tuple[pl.DataFrame, frozenset[str]]:
    """``Layer$compute_aesthetics`` (layer.R): the evaluated aesthetics, as
    many rows as the data, with its ``PANEL``, or with no data as the
    longest aesthetic (none if one is empty), on panel 1; and the names of those whose value is an
    ordered factor (``scale_type`` ``"ordinal"``). Every aesthetic must be of
    length 1 or that; all of length 1 over several rows draws ggplot2's
    warning, unless the geom has ``check_constant_aes`` off."""
    import warnings

    from ..R.formula_helpers import _series_is_ordered
    from ._util import aes_size, check_aesthetics

    evaled = {k: _eval_aes_value(expr, data, env) for k, expr in mapping.items()}
    sizes = {k: aes_size(v) for k, v in evaled.items()}
    n = len(data) if len(data.columns) else 0
    if n == 0 and sizes:
        n = 0 if min(sizes.values()) == 0 else max(sizes.values())
    if check_constant and sizes and all(v == 1 for v in sizes.values()) and n > 1:
        warnings.warn(
            f"All aesthetics have length 1, but the data has {n} rows.\n"
            "ℹ Please consider using `annotate()` or provide this layer with "
            "data containing a single row.",
            UserWarning,
            stacklevel=4,
        )
    check_aesthetics(sizes, n)
    out_cols: dict[str, pl.Series] = {}
    ordered: set[str] = set()
    for aes_name, value in evaled.items():
        if isinstance(value, pl.Series) and _series_is_ordered(value):
            ordered.add(aes_name)
        out_cols[aes_name] = to_series(value, n, name=aes_name)
    df = pl.DataFrame(out_cols) if out_cols else pl.DataFrame({"_dummy": [None] * n})
    if (len(data) == 0 or not len(data.columns)) and n > 0:
        df = df.with_columns(PANEL=pl.lit(1, dtype=pl.Int64))
    elif "PANEL" in data.columns and len(df) == len(data):
        df = df.with_columns(PANEL=data["PANEL"])
    return df, frozenset(ordered)


def _eval_aes_value(expr, data: pl.DataFrame, env: dict):
    """Resolve one aes value."""
    if isinstance(expr, pl.Expr):
        return data.select(expr).to_series()

    if callable(expr) and not isinstance(expr, str):
        return expr(data)

    if isinstance(expr, str):
        if expr in data.columns:
            return data[expr]

        from ..formula import parse
        from ..plot.formula_eval import DEFAULT_ENV, eval_node

        ast = parse(f"~ {expr}").rhs
        full_env = {**DEFAULT_ENV, **_ggplot_exports(), **env}
        return eval_node(ast, data, full_env)

    return expr


def _ggplot_exports() -> dict:
    """hea.ggplot's exports, which an expression finds after the plot's
    environment as R finds ggplot2's once ``library(ggplot2)`` attaches
    it."""
    from .. import ggplot as ggplot2

    return {name: getattr(ggplot2, name) for name in ggplot2.__all__}


def _use_defaults(
    df: pl.DataFrame, geom, aes_params, modifiers: dict, env: dict, theme=None
) -> pl.DataFrame:
    """ggplot2's ``Layer$compute_geom_2`` and ``Geom$use_defaults``
    (geom-.R): on a layer with data, a line geom's ``size`` as its
    ``linewidth`` when it has none; the geom's defaults for the
    aesthetics the data lacks, in ``default_aes`` order, the
    ``from_theme()`` ones evaluated on ``theme``'s geom element; the
    ``from_theme()`` mappings, evaluated likewise; the ``after_scale()``
    modifiers, each evaluated on that data (an error is the warning
    "Unable to apply staged modifications." and no modification; a value
    of neither length 1 nor the data's is dropped with "Failed to apply
    `after_scale()` ..."); then the aesthetics set as parameters, each of
    length 1 or the data's, in the order of the geom's ``aesthetics()``."""
    import warnings

    from ._util import aes_size, check_aesthetics, cli_collapse, with_parent
    from .aes import FromTheme, _canon
    from .geoms.geom import eval_from_theme

    n = len(df)
    if n == 0 or len(df.columns) == 0:
        return df
    params = {_canon(k): v for k, v in (aes_params or {}).items()}
    if geom.rename_size and "linewidth" not in df.columns and "linewidth" not in params:
        if "size" in df.columns:
            df = df.with_columns(pl.col("size").alias("linewidth"))
        if "size" in params:
            params["linewidth"] = params["size"]
    missing = {a: v for a, v in geom.default_aes.items() if a not in df.columns}
    missing.update(eval_from_theme(missing, theme, geom))
    if missing:
        df = df.with_columns(
            to_series(v, n, name=a).alias(a) for a, v in missing.items()
        )
    themed = {a: v for a, v in (modifiers or {}).items() if isinstance(v, FromTheme)}
    if themed:
        values = eval_from_theme(themed, theme)
        modifiers = {a: v for a, v in modifiers.items() if a not in values}
        df = df.with_columns(
            to_series(v, n, name=a).alias(a) for a, v in values.items()
        )
    if modifiers:
        try:
            modified = {a: _eval_aes_value(e, df, env) for a, e in modifiers.items()}
        except Exception as e:  # noqa: BLE001 (R's try_fetch catches every error)
            warnings.warn(
                with_parent("Unable to apply staged modifications.", e),
                UserWarning,
                stacklevel=2,
            )
            modified = {}
        sizes = {a: aes_size(v) for a, v in modified.items()}
        failed = [a for a, k in sizes.items() if k not in (0, 1, n)]
        if failed:
            warnings.warn(
                "Failed to apply `after_scale()` for the following aesthetic: "
                f"{cli_collapse(failed)}.",
                UserWarning,
                stacklevel=2,
            )
        df = df.with_columns(
            to_series(v, n, name=a).alias(a)
            for a, v in modified.items()
            if a not in failed
        )
    names = [a for a in dict.fromkeys(geom.aesthetics()) if a in params]
    check_aesthetics({a: aes_size(params[a]) for a in names}, n)
    if names:
        df = df.with_columns(to_series(params[a], n, name=a).alias(a) for a in names)
    return df


def _promote_string_aes_params(mapping, aes_params, data):
    """Move ``aes_params`` whose value is a column-reference-shaped
    thing INTO the mapping (= map), leaving plain constants in
    ``aes_params`` (= set).
    """
    if not aes_params:
        return mapping, aes_params
    from .aes import Aes, AfterScale, AfterStat, _canon

    promoted = Aes()
    keep = {}
    for k, v in aes_params.items():
        canon = _canon(k)
        if (
            isinstance(v, str)
            and v in data.columns
            or isinstance(v, (pl.Expr, AfterStat, AfterScale))
            or callable(v)
            and not isinstance(v, type)
        ):
            promoted[canon] = v
        else:
            keep[k] = v
    if not promoted:
        return mapping, aes_params
    new_mapping = promoted + (mapping if mapping is not None else Aes())
    return new_mapping, keep

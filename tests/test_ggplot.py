"""hea.ggplot: plots, layers, scales, guides, coords, facets, themes,
the layout and patchwork."""

from __future__ import annotations

import math
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from conftest import axis_labels, drawn_axis_texts, load_dataset, xlabel, ylabel

import hea
import hea.ggplot as hg
from hea.ggplot import (
    PlotGrid,
    aes,
    after_stat,
    annotate,
    annotation_custom,
    coord_cartesian,
    coord_fixed,
    coord_flip,
    coord_polar,
    coord_trans,
    coord_transform,
    element_blank,
    element_rect,
    element_text,
    expansion,
    facet_grid,
    facet_wrap,
    geom_abline,
    geom_area,
    geom_bar,
    geom_bin2d,
    geom_blank,
    geom_boxplot,
    geom_col,
    geom_contour,
    geom_contour_filled,
    geom_count,
    geom_crossbar,
    geom_curve,
    geom_density,
    geom_dotplot,
    geom_errorbar,
    geom_errorbarh,
    geom_function,
    geom_hex,
    geom_histogram,
    geom_hline,
    geom_jitter,
    geom_label,
    geom_line,
    geom_linerange,
    geom_path,
    geom_point,
    geom_pointrange,
    geom_polygon,
    geom_qq,
    geom_raster,
    geom_rect,
    geom_ribbon,
    geom_segment,
    geom_smooth,
    geom_step,
    geom_text,
    geom_tile,
    geom_violin,
    geom_vline,
    ggplot,
    ggtitle,
    guide_area,
    guide_axis,
    guide_legend,
    guides,
    labs,
    lims,
    plot_annotation,
    plot_layout,
    position_dodge,
    position_fill,
    position_jitter,
    position_nudge,
    position_stack,
    scale_color_brewer,
    scale_color_gradient,
    scale_color_gradient2,
    scale_color_gradientn,
    scale_color_hue,
    scale_color_identity,
    scale_color_manual,
    scale_color_viridis_c,
    scale_colour_discrete,
    scale_colour_distiller,
    scale_colour_gradient,
    scale_colour_manual,
    scale_colour_viridis_d,
    scale_fill_identity,
    scale_fill_viridis_c,
    scale_radius,
    scale_shape,
    scale_shape_manual,
    scale_size_area,
    scale_size_continuous,
    scale_x_continuous,
    scale_x_date,
    scale_x_datetime,
    scale_x_discrete,
    scale_x_log10,
    scale_x_ordinal,
    scale_x_reverse,
    scale_x_sqrt,
    scale_y_continuous,
    scale_y_discrete,
    scale_y_log10,
    scale_y_percent,
    scale_y_sqrt,
    stat_ecdf,
    stat_function,
    stat_qq,
    stat_qq_line,
    stat_summary,
    stat_unique,
    theme,
    theme_bw,
    theme_classic,
    theme_gray,
    theme_minimal,
    theme_void,
    wrap_plots,
    xlab,
    xlim,
    ylab,
    ylim,
)
from hea.ggplot import _measure as m
from hea.ggplot._block import default_figsize_for, measure_block, render_block
from hea.ggplot.build import build
from hea.ggplot.coords import CoordPolar
from hea.ggplot.core import _should_install_fluent
from hea.ggplot.core import ggplot as ggplot_class
from hea.ggplot.stats.smooth import loess
from hea.tidy import fct_infreq, fct_relevel, fct_reorder, fct_reorder2, fct_rev

# ---------------------------------------------------------------------------
# hea.ggplot tests.
#
# These assert the build pipeline runs and produces a matplotlib Figure with the
# expected primitives; they do not compare rendered pixels.


def test_gg_c1_minimal_scatter_renders():
    """GG-C1: ``ggplot(mtcars, aes(wt, mpg)) + geom_point()`` renders identifiably."""
    mtcars = load_dataset("datasets", "mtcars")

    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point()
    fig = p.draw()

    try:
        assert isinstance(fig, plt.Figure)
        axes = fig.axes
        assert len(axes) == 1, f"expected one axes, got {len(axes)}"
        ax = axes[0]

        scatters = [
            c for c in ax.collections if c.__class__.__name__ == "PathCollection"
        ]
        assert len(scatters) == 1, f"expected one scatter, got {len(scatters)}"

        offsets = scatters[0].get_offsets()
        assert offsets.shape == (len(mtcars), 2), (
            f"expected {len(mtcars)} points, got {offsets.shape[0]}"
        )

        x_vals = mtcars["wt"].to_numpy()
        y_vals = mtcars["mpg"].to_numpy()
        assert offsets[:, 0].min() == pytest.approx(x_vals.min())
        assert offsets[:, 0].max() == pytest.approx(x_vals.max())
        assert offsets[:, 1].min() == pytest.approx(y_vals.min())
        assert offsets[:, 1].max() == pytest.approx(y_vals.max())

        assert xlabel(ax) == "wt"
        assert ylabel(ax) == "mpg"
    finally:
        plt.close(fig)


def test_geom_blank_layer_adds_no_artists():
    """`geom_blank()` extends scales but draws nothing (no scales yet,
    so this just asserts the layer doesn't put anything on the axes)."""
    mtcars = load_dataset("datasets", "mtcars")

    p = ggplot(mtcars, aes("wt", "mpg")) + geom_blank()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 0, "geom_blank should not produce artists"
    finally:
        plt.close(fig)


def test_aes_canonicalises_color_to_colour():
    """``aes(color=...)`` should canonicalise to ``colour`` (matches ggplot2)."""
    a = aes(color="red")
    assert "colour" in a
    assert "color" not in a
    assert a["colour"] == "red"


def test_aes_positional_args_bind_x_then_y():
    a = aes("wt", "mpg")
    assert a["x"] == "wt"
    assert a["y"] == "mpg"


def test_plus_returns_new_plot_not_mutated():
    """``+`` is non-mutating: original plot keeps its layer count."""
    mtcars = load_dataset("datasets", "mtcars")
    base = ggplot(mtcars, aes("wt", "mpg"))
    extended = base + geom_point()
    assert len(base.layers) == 0
    assert len(extended.layers) == 1


def test_plus_unknown_type_errors():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars)
    with pytest.raises(TypeError, match="can't add"):
        p + 42


def test_plus_list_adds_each_in_order():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + [geom_blank(), geom_point()]
    assert len(p.layers) == 2


def test_aes_expression_evaluated_via_formula_parser():
    """aes value `"log(wt)"` parses as a Call node and is
    evaluated, not treated as a (missing) column literally named `log(wt)`."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("log(wt)", "mpg")) + geom_point()
    fig = p.draw()
    try:
        offsets = fig.axes[0].collections[0].get_offsets()
        np.testing.assert_allclose(offsets[:, 0], np.log(mtcars["wt"].to_numpy()))
    finally:
        plt.close(fig)


def test_aes_callable_value():
    """Callable aes values get the layer's data and produce the column."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x=lambda d: d["wt"] * 2, y="mpg")) + geom_point()
    fig = p.draw()
    try:
        offsets = fig.axes[0].collections[0].get_offsets()
        np.testing.assert_allclose(offsets[:, 0], mtcars["wt"].to_numpy() * 2)
    finally:
        plt.close(fig)


def test_scale_x_continuous_limits_override_autoscale():
    """``scale_x_continuous(limits=(0, 10))`` sets the axis to the limits,
    widened 5% each side by the default expansion (ggplot2's continuous
    range -0.5..10.5), regardless of the data."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + scale_x_continuous(limits=(0, 10))
    )
    fig = p.draw()
    try:
        assert fig.axes[0].get_xlim() == pytest.approx((-0.5, 10.5))
    finally:
        plt.close(fig)


def test_scale_x_continuous_explicit_breaks_and_labels():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + scale_x_continuous(breaks=[2, 3, 4], labels=["light", "mid", "heavy"])
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        ticks = ax.get_xticks()
        assert list(ticks) == [2.0, 3.0, 4.0]
        labels = axis_labels(ax, "x")
        assert labels == ["light", "mid", "heavy"]
    finally:
        plt.close(fig)


def test_scale_y_continuous_breaks_none_hides_ticks():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + scale_y_continuous(breaks=None)
    )
    fig = p.draw()
    try:
        assert len(fig.axes[0].get_yticks()) == 0
    finally:
        plt.close(fig)


def test_scale_default_auto_registered_when_user_omits():
    """Without `+ scale_x_continuous()`, a default ScaleContinuous is created
    inside build() so render() always has something to apply."""
    from hea.ggplot.scales import ScaleContinuous

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point()

    from hea.ggplot.build import build

    bo = build(p)
    assert isinstance(bo.scales.get("x"), ScaleContinuous)
    assert isinstance(bo.scales.get("y"), ScaleContinuous)


def test_repeated_draw_produces_identical_ticks():
    """build() copies the ScalesList so repeated draws are deterministic — no
    accumulating range_ state, no break drift."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + scale_x_continuous()

    fig1 = p.draw()
    ticks1 = list(fig1.axes[0].get_xticks())
    plt.close(fig1)

    fig2 = p.draw()
    ticks2 = list(fig2.axes[0].get_xticks())
    plt.close(fig2)

    assert ticks1 == ticks2


def test_scale_plus_is_non_mutating():
    mtcars = load_dataset("datasets", "mtcars")
    base = ggplot(mtcars, aes("wt", "mpg")) + geom_point()
    extended = base + scale_x_continuous(limits=(0, 10))
    assert base.scales.get("x") is None
    assert extended.scales.get("x") is not None


def test_gg_c6_scale_x_log10():
    """GG-C6: ``+ scale_x_log10()`` log-transforms the x data BEFORE the
    stat (matches ggplot2 — bins, smoothers, etc. operate on log values).
    The matplotlib axis is linear; the plotted x coords are log10(disp).
    """
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("disp", "mpg")) + geom_point() + scale_x_log10()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xscale() == "linear"
        assert ax.get_yscale() == "linear"
        offsets = ax.collections[0].get_offsets()
        assert offsets.shape == (len(mtcars), 2)
        np.testing.assert_allclose(
            offsets[:, 0],
            np.log10(mtcars["disp"].to_numpy()),
            rtol=1e-12,
        )
    finally:
        plt.close(fig)


def test_scale_y_log10():
    """``scale_y_log10`` pre-transforms the data (matches ggplot2 — stat
    sees log values), so the matplotlib axis stays linear and the y
    coordinates the geom plotted live in log10 space."""

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + scale_y_log10()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_yscale() == "linear"
        assert ax.get_xscale() == "linear"
        offsets = ax.collections[0].get_offsets()
        assert offsets[:, 1].max() < 2.0
        assert offsets[:, 1].min() > 1.0
        labels = axis_labels(ax, "y")
        assert any("10" in lab for lab in labels)
    finally:
        plt.close(fig)


def test_scale_x_sqrt():
    """``scale_x_sqrt`` pre-transforms the data, so the matplotlib axis
    is linear (data is sqrt'd before reaching the geom). ``coord_trans``
    is the API that touches the matplotlib axis scale instead."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("disp", "mpg")) + geom_point() + scale_x_sqrt()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xscale() == "linear"
        offsets = ax.collections[0].get_offsets()
        assert offsets[:, 0].max() < 25
        assert offsets[:, 0].min() > 8
    finally:
        plt.close(fig)


def test_scale_y_sqrt_transforms_stat_generated_y():
    """``scale_y_sqrt() + geom_bar()`` must transform the stat-generated
    ``y = count`` so bars are drawn at sqrt-positions. Pre-fix, only the
    pre-stat transform pass ran — y didn't exist then, so the transform
    was skipped and the bars rendered at raw counts while ticks were
    placed at sqrt-positions (visually misaligned)."""
    df = pl.DataFrame({"x": list("AAABBBBCCCCCCCCCCCCCCCCDDDDDDDDDDDDDDDDD")})
    p = ggplot(df, aes("x")) + geom_bar() + scale_y_sqrt()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        heights = sorted(round(p.get_height(), 4) for p in ax.patches)
        import math

        assert heights[0] == pytest.approx(math.sqrt(3), abs=1e-4)
        assert heights[-1] == pytest.approx(math.sqrt(17), abs=1e-4)
        labels = axis_labels(ax, "y")
        assert any(lbl in ("0", "5", "10", "15", "20") for lbl in labels), labels
    finally:
        plt.close(fig)


def test_scale_y_sqrt_tick_labels_in_raw_units_for_geom_col():
    """Pre-fix bug: ``scale_y_sqrt()`` with ``geom_col`` placed labels
    showing the *sqrt-space* values (``"10", "20", ...``) instead of the
    *raw* values (``"100", "400", ...``). ``SqrtTrans.tick_positions_and_labels``
    now inverse-maps to raw units before formatting."""
    df = pl.DataFrame({"x": ["A", "B", "C", "D"], "y": [100.0, 400.0, 900.0, 1600.0]})
    p = ggplot(df, aes("x", "y")) + geom_col() + scale_y_sqrt()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        labels = [t for t in axis_labels(ax, "y") if t]
        large_labels = [
            lbl
            for lbl in labels
            if lbl.replace(".", "").replace("-", "").isdigit() and float(lbl) >= 100
        ]
        assert large_labels, f"Expected raw-unit labels (>=100), got {labels}"
    finally:
        plt.close(fig)


def test_scale_x_reverse():
    """scales' ``transform_reverse`` negates the data, so the axis runs over
    ``-wt`` and its labels, those of the data-space breaks, decrease from
    left to right: R's panel x range is (-5.61955, -1.31745), its breaks
    -2, -3, -4, -5 labelled 2, 3, 4, 5."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + scale_x_reverse()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.get_xlim(), (-5.61955, -1.31745), rtol=1e-12)
        assert list(ax.get_xticks()) == [-2.0, -3.0, -4.0, -5.0]
        assert axis_labels(ax, "x") == ["2", "3", "4", "5"]
    finally:
        plt.close(fig)


def test_log10_with_explicit_breaks():
    """When the user gives explicit breaks (raw units), they're honored
    on a log10 axis. ``scale_x_log10()`` transforms the data BEFORE the
    stat runs (matches ggplot2 — see `scale_x_log10` doc), so the
    matplotlib axis lives in log10-space and the tick positions are
    ``log10(breaks)``. The DISPLAYED labels remain the raw-unit values.
    """
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("disp", "mpg"))
        + geom_point()
        + scale_x_log10(breaks=[100, 200, 400], labels=["100", "200", "400"])
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        ticks = list(ax.get_xticks())
        np.testing.assert_allclose(ticks, np.log10([100, 200, 400]))
        labels = axis_labels(ax, "x")
        assert labels == ["100", "200", "400"]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Wilkinson extended_breaks algorithm
#
# labeling::extended's breaks (labeling 0.4.3) on the ranges of canonical R
# datasets used throughout Faraway's textbook; tests/test_breaks_r_parity.py
# compares many more ranges with live R.
# ---------------------------------------------------------------------------


def test_extended_breaks_unit_interval():
    from hea.ggplot.scales._breaks import extended_breaks

    bk = extended_breaks(0.0, 1.0, m=5)
    assert list(bk) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_extended_breaks_zero_centered():
    """Algorithm prefers grids that pass through zero (simplicity bonus)."""
    from hea.ggplot.scales._breaks import extended_breaks

    bk = extended_breaks(-50.0, 50.0, m=5)
    assert list(bk) == [-50.0, -25.0, 0.0, 25.0, 50.0]


def test_extended_breaks_mtcars_disp():
    """mtcars$disp range (71–472) → [100, 200, 300, 400, 500]."""
    from hea.ggplot.scales._breaks import extended_breaks

    bk = extended_breaks(71.0, 472.0, m=5)
    assert list(bk) == [100.0, 200.0, 300.0, 400.0, 500.0]


def test_extended_breaks_mtcars_wt():
    """mtcars$wt range (1.42–5.43) → [1, 2, 3, 4, 5]."""
    from hea.ggplot.scales._breaks import extended_breaks

    bk = extended_breaks(1.42, 5.43, m=5)
    assert list(bk) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_extended_breaks_degenerate_range_repeats_the_value():
    """A range under 100 eps is ``seq(dmin, dmax, length.out = m)``."""
    from hea.ggplot.scales._breaks import extended_breaks

    bk = extended_breaks(3.14, 3.14, m=5)
    assert list(bk) == [3.14] * 5


def test_geom_line_sorts_by_x():
    """`geom_line` connects points sorted by x — what most line plots want."""

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_line()
    fig = p.draw()
    try:
        line = fig.axes[0].lines[0]
        xs = line.get_xdata()
        assert list(xs) == sorted(xs), "geom_line must sort by x"
        assert len(xs) == len(mtcars)
    finally:
        plt.close(fig)


def test_geom_path_preserves_data_order():
    """`geom_path` connects points in data order, not sorted."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_path()
    fig = p.draw()
    try:
        xs = list(fig.axes[0].lines[0].get_xdata())
        assert xs == list(mtcars["wt"].to_numpy())
    finally:
        plt.close(fig)


def test_geom_step_default_hv_produces_stairstep():
    """`geom_step(direction="hv")` (default) emits 2n-1 vertices for n points."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_step()
    fig = p.draw()
    try:
        xs = fig.axes[0].lines[0].get_xdata()
        assert len(xs) == 2 * len(mtcars) - 1
    finally:
        plt.close(fig)


def test_geom_step_vh_direction():
    """`direction="vh"` flips the corner."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p_hv = ggplot(mtcars, aes("wt", "mpg")) + geom_step(direction="hv")
    p_vh = ggplot(mtcars, aes("wt", "mpg")) + geom_step(direction="vh")

    fig_hv = p_hv.draw()
    fig_vh = p_vh.draw()
    try:
        y_hv = fig_hv.axes[0].lines[0].get_ydata()
        y_vh = fig_vh.axes[0].lines[0].get_ydata()
        assert not np.array_equal(y_hv, y_vh)
    finally:
        plt.close(fig_hv)
        plt.close(fig_vh)


def test_geom_line_constant_aes_overrides():
    """`geom_line(colour="red", linewidth=2)` applies as a layer constant,
    drawn as R's pdf device draws `linewidth = 2` (`4.27 w`: `lwd = 2 *
    .pt` at 1/96 inch)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_line(colour="red", linewidth=2)
    fig = p.draw()
    try:
        from matplotlib.colors import to_rgba

        line = fig.axes[0].lines[0]
        assert to_rgba(line.get_color()) == to_rgba("red")
        assert round(line.get_linewidth(), 2) == 4.27
    finally:
        plt.close(fig)


def test_geom_line_size_is_deprecated_linewidth():
    """ggplot2 ≥ 3.4: `size` on a line geom is its `linewidth`, with
    lifecycle's deprecation shown once per session."""
    import warnings

    from hea.ggplot import _util

    _util._DEPRECATIONS_SHOWN.clear()
    mtcars = load_dataset("datasets", "mtcars")
    with pytest.warns(
        UserWarning,
        match=r"^Using `size` aesthetic for lines was deprecated in ggplot2 "
        r"3\.4\.0\.\nℹ Please use `linewidth` instead\.$",
    ):
        p = ggplot(mtcars, aes("wt", "mpg")) + geom_line(size=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        geom_line(size=2)
    fig = p.draw()
    try:
        assert round(fig.axes[0].lines[0].get_linewidth(), 2) == 4.27
    finally:
        plt.close(fig)


def test_position_jitter_spreads_points():
    """`position_jitter` makes a discrete-x scatter actually spread along x."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("cyl", "mpg")) + geom_point(
        position=position_jitter(seed=42)
    )
    fig = p.draw()
    try:
        offsets = fig.axes[0].collections[0].get_offsets()
        assert len(np.unique(offsets[:, 0])) > 3, (
            "jitter should produce more unique x positions than raw cyl"
        )
    finally:
        plt.close(fig)


def test_missing_required_aesthetics_raise_ggplot2s_error():
    """``check_required_aesthetics`` in the geom, position and stat steps,
    with ggplot2's messages."""
    import re

    import polars as pl

    from hea.ggplot import stat_sum
    from hea.ggplot.build import build

    df = pl.DataFrame({"x": [1.0, 2, 3]})
    for plot, name in [
        (ggplot(df, aes("x")) + geom_point(), "geom_point"),
        (ggplot(df, aes("x")) + geom_blank(position="jitter"), "position_jitter"),
        (ggplot(df, aes("x")) + stat_sum(), "stat_sum"),
    ]:
        msg = f"`{name}()` requires the following missing aesthetics: y."
        with pytest.raises(ValueError, match=re.escape(msg)):
            build(plot)
    with pytest.raises(ValueError, match="Both `position` and `width`/`height`"):
        geom_jitter(position="jitter", width=0.1)


def test_position_jitter_seed_is_deterministic():
    """Same seed → identical jittered points across draws."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    fig1 = (
        ggplot(mtcars, aes("cyl", "mpg")) + geom_point(position=position_jitter(seed=7))
    ).draw()
    fig2 = (
        ggplot(mtcars, aes("cyl", "mpg")) + geom_point(position=position_jitter(seed=7))
    ).draw()
    try:
        np.testing.assert_array_equal(
            fig1.axes[0].collections[0].get_offsets(),
            fig2.axes[0].collections[0].get_offsets(),
        )
    finally:
        plt.close(fig1)
        plt.close(fig2)


def test_position_nudge_shifts_by_constants():
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point(
        position=position_nudge(x=1.0, y=2.0)
    )
    fig = p.draw()
    try:
        offsets = np.asarray(fig.axes[0].collections[0].get_offsets())
        raw = np.column_stack([mtcars["wt"].to_numpy(), mtcars["mpg"].to_numpy()])
        diff = offsets - raw
        np.testing.assert_allclose(diff[:, 0], 1.0)
        np.testing.assert_allclose(diff[:, 1], 2.0)
    finally:
        plt.close(fig)


def test_position_dodge_splits_bars_per_group():
    """With aes(group=am), 3 cyl values × 2 groups → 6 bars at distinct x's.
    ``cyl`` is a double, so the bars' width is 0.9 of its resolution 2 (with
    0) and the two groups sit at x ∓ 0.45, as ggplot2's ``layer_data``."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x="cyl", group="am")) + geom_bar(position=position_dodge())
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.patches) == 6
        centers = sorted(b.get_x() + b.get_width() / 2 for b in ax.patches)
        assert abs(centers[0] - (4 - 0.45)) < 1e-12
        assert abs(centers[1] - (4 + 0.45)) < 1e-12
        assert abs(centers[2] - (6 - 0.45)) < 1e-12
        assert abs(centers[3] - (6 + 0.45)) < 1e-12
    finally:
        plt.close(fig)


def test_position_stack_stacks_bars_vertically():
    """With group, second-group bars sit on top of first-group bars."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x="cyl", group="am")) + geom_bar(position=position_stack())
    fig = p.draw()
    try:
        ax = fig.axes[0]
        bottoms = [b.get_y() for b in ax.patches]
        assert max(bottoms) > 0, "stack should produce bars sitting on others"
    finally:
        plt.close(fig)


def test_geom_bar_facet_wrap_bars_start_at_zero():
    """Regression: position_stack must reset per facet panel."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("gear")) + geom_bar() + facet_wrap("~cyl")
    fig = p.draw()
    try:
        for ax in fig.axes:
            for b in ax.patches:
                assert b.get_y() == 0.0, (
                    f"bar at x={b.get_x()} should start at y=0, got {b.get_y()}"
                )
    finally:
        plt.close(fig)


def test_position_fill_normalises_stacks_to_one():
    """`position_fill` makes every column reach exactly y=1."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x="cyl", group="am")) + geom_bar(position=position_fill())
    fig = p.draw()
    try:
        ax = fig.axes[0]
        from collections import defaultdict

        tops = defaultdict(float)
        for b in ax.patches:
            x = round(b.get_x() + b.get_width() / 2, 6)
            tops[x] = max(tops[x], b.get_y() + b.get_height())
        for x, top in tops.items():
            assert abs(top - 1.0) < 1e-9, f"stack at x={x} reaches {top}, not 1"
    finally:
        plt.close(fig)


def test_position_string_resolves_to_class():
    """`position="jitter"` should work just like `position=position_jitter()`."""
    mtcars = load_dataset("datasets", "mtcars")
    import numpy as np

    p = ggplot(mtcars, aes("cyl", "mpg")) + geom_point(position="jitter")
    fig = p.draw()
    try:
        offsets = fig.axes[0].collections[0].get_offsets()
        assert len(np.unique(offsets[:, 0])) > 3
    finally:
        plt.close(fig)


def test_position_unknown_string_raises():
    mtcars = load_dataset("datasets", "mtcars")
    with pytest.raises(ValueError) as e:
        ggplot(mtcars, aes("wt", "mpg")) + geom_point(position="zigzag")
    assert str(e.value) == 'Can\'t find position called "zigzag".'


def test_geom_ribbon_draws_filled_band():
    """``GeomRibbon$draw_group``: one polygon, the upper edge forwards and
    the lower edge back; with the default NA colour no outline."""
    import polars as pl
    from matplotlib.collections import LineCollection, PathCollection

    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "lo": [0.0, 0.5, 1.0, 1.5],
            "hi": [1.0, 1.5, 2.0, 2.5],
        }
    )
    p = ggplot(df, aes(x="x", ymin="lo", ymax="hi")) + geom_ribbon()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        polys = [c for c in ax.collections if isinstance(c, PathCollection)]
        assert len(polys) == 1
        (path,) = polys[0].get_paths()
        np.testing.assert_array_equal(
            path.vertices[:-1],
            [[1, 1], [2, 1.5], [3, 2], [4, 2.5], [4, 1.5], [3, 1], [2, 0.5], [1, 0]],
        )
        assert not [c for c in ax.collections if isinstance(c, LineCollection)]
    finally:
        plt.close(fig)


def test_geom_area_treats_y_as_ymax_with_zero_floor():
    import polars as pl
    from matplotlib.collections import PathCollection

    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 1.5]})
    p = ggplot(df, aes(x="x", y="y")) + geom_area()
    fig = p.draw()
    try:
        polys = [c for c in fig.axes[0].collections if isinstance(c, PathCollection)]
        assert len(polys) == 1
        bbox = polys[0].get_paths()[0].get_extents()
        assert bbox.y0 == pytest.approx(0.0)
    finally:
        plt.close(fig)


def test_gg_c2_geom_smooth_lm_with_ci_ribbon():
    """GG-C2: ``geom_smooth(method="lm")`` produces a fit line + CI band."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + geom_smooth(method="lm")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 2
        assert len(ax.lines) == 1
    finally:
        plt.close(fig)


def test_geom_smooth_se_false_omits_ribbon():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_smooth(method="lm", se=False)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 0
        assert len(ax.lines) == 1
    finally:
        plt.close(fig)


def test_geom_smooth_loess_default_method_works():
    """Default method is loess; should produce a curve + ribbon for non-trivial n."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 50)
    y = np.sin(x) + 0.2 * rng.standard_normal(50)
    df = pl.DataFrame({"x": x, "y": y})

    p = ggplot(df, aes("x", "y")) + geom_smooth(span=0.5)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        line_y = ax.lines[0].get_ydata()
        assert line_y.max() > 0.3
        assert line_y.min() < -0.3
    finally:
        plt.close(fig)


def test_geom_smooth_lm_fit_matches_hea_lm():
    """The fit line from geom_smooth(method="lm") must match a hea.lm fit
    on the same data — no surprise drift."""
    import polars as pl

    from hea.models import lm

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_smooth(method="lm")
    fig = p.draw()
    try:
        line_x = fig.axes[0].lines[0].get_xdata()
        line_y = fig.axes[0].lines[0].get_ydata()

        m = lm("mpg ~ wt", mtcars)
        new = pl.DataFrame({"wt": line_x})
        expected = m.predict(newdata=new)["fit"].to_numpy()
        import numpy as np

        np.testing.assert_allclose(line_y, expected, atol=1e-9)
    finally:
        plt.close(fig)


def test_stat_smooth_gam_method():
    """`geom_smooth(method="gam")` runs hea.gam under the hood — produces
    a non-linear curve (different shape from method="lm")."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p_lm = ggplot(mtcars, aes("wt", "mpg")) + geom_smooth(method="lm")
    p_gam = ggplot(mtcars, aes("wt", "mpg")) + geom_smooth(method="gam")

    fig_lm = p_lm.draw()
    fig_gam = p_gam.draw()
    try:
        y_lm = fig_lm.axes[0].lines[0].get_ydata()
        y_gam = fig_gam.axes[0].lines[0].get_ydata()
        assert not np.allclose(y_lm, y_gam, atol=0.1)
        d2 = np.diff(y_gam, n=2)
        assert abs(d2).max() > 0.001
    finally:
        plt.close(fig_lm)
        plt.close(fig_gam)


def test_stat_smooth_gam_with_per_panel_facets():
    """gam stat fits independently per facet — like lm. Use k=4 in the
    smooth so the fit doesn't choke on small per-panel sample sizes
    (mtcars cyl=6 has only 7 obs)."""
    import warnings as _w

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_smooth(method="gam", formula="y ~ s(x, k=4)")
        + facet_wrap("cyl")
    )
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        for a in visible:
            assert len(a.lines) == 1
            assert len(a.collections) == 1  # ribbon only
    finally:
        plt.close(fig)


def test_stat_smooth_glm_gaussian_matches_lm():
    """``method="glm"`` with default Gaussian family must match the ``"lm"``
    fit exactly — Gaussian-identity GLM reduces to OLS."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p_lm = ggplot(mtcars, aes("wt", "mpg")) + geom_smooth(method="lm", se=False)
    p_glm = ggplot(mtcars, aes("wt", "mpg")) + geom_smooth(method="glm", se=False)
    fig_lm = p_lm.draw()
    fig_glm = p_glm.draw()
    try:
        y_lm = fig_lm.axes[0].lines[0].get_ydata()
        y_glm = fig_glm.axes[0].lines[0].get_ydata()
        np.testing.assert_allclose(y_lm, y_glm, atol=1e-9)
    finally:
        plt.close(fig_lm)
        plt.close(fig_glm)


def test_stat_smooth_glm_binomial_logistic_regression():
    """``method="glm", family=binomial()`` fits a logistic curve."""
    import numpy as np
    import polars as pl

    from hea.family import binomial

    rng = np.random.default_rng(0)
    x = np.linspace(-3, 3, 80)
    prob = 1 / (1 + np.exp(-x))
    y = (rng.random(80) < prob).astype(float)
    df = pl.DataFrame({"x": x, "y": y})

    p = ggplot(df, aes("x", "y")) + geom_smooth(
        method="glm", method_args={"family": binomial()}
    )
    fig = p.draw()
    try:
        yhat = fig.axes[0].lines[0].get_ydata()
        assert yhat[0] < 0.2 and yhat[-1] > 0.8
        assert (np.diff(yhat) >= -1e-9).all(), "logistic curve must be monotone"
    finally:
        plt.close(fig)


def test_stat_smooth_glm_family_string_form():
    """``method_args = list(family = "binomial")``: the string resolves to
    ``hea.family.binomial()``."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(1)
    x = np.linspace(-3, 3, 60)
    y = (rng.random(60) < 1 / (1 + np.exp(-x))).astype(float)
    df = pl.DataFrame({"x": x, "y": y})

    p = ggplot(df, aes("x", "y")) + geom_smooth(
        method="glm", method_args={"family": "binomial"}
    )
    fig = p.draw()
    try:
        yhat = fig.axes[0].lines[0].get_ydata()
        assert all(0 <= v <= 1 for v in yhat)
    finally:
        plt.close(fig)


def test_stat_smooth_glm_unknown_family_warns():
    """A fit that fails drops the group with ggplot2's warning, the cause
    appended."""
    import polars as pl

    df = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 2, 3]})
    p = ggplot(df, aes("x", "y")) + geom_smooth(
        method="glm", method_args={"family": "weibull"}
    )
    with pytest.warns(
        UserWarning, match=r"(?s)^Failed to fit group -1\..*unknown family"
    ):
        fig = p.draw()
    plt.close(fig)


def test_geom_boxplot_one_box_per_group():
    """3 unique cyl values → 3 boxes."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x="cyl", y="mpg", group="cyl")) + geom_boxplot()
    fig = p.draw()
    try:
        boxes = _polygon_colls(fig.axes[0])
        assert sum(len(c.get_paths()) for c in boxes) == 3
    finally:
        plt.close(fig)


def test_geom_boxplot_stat_matches_numpy_quantiles():
    """The five-number summary stat should match numpy.quantile."""
    import numpy as np
    import polars as pl

    from hea.ggplot.stats.boxplot import StatBoxplot

    rng = np.random.default_rng(0)
    y = rng.standard_normal(100)
    df = pl.DataFrame({"x": [0] * len(y), "y": y})

    out = StatBoxplot().compute_panel(df, {})
    expected = np.quantile(y, [0.25, 0.5, 0.75])
    assert float(out["lower"][0]) == pytest.approx(expected[0])
    assert float(out["middle"][0]) == pytest.approx(expected[1])
    assert float(out["upper"][0]) == pytest.approx(expected[2])


def test_geom_boxplot_per_box_colour():
    """``aes(colour=drv)`` produces one row per group with its own scale-
    mapped colour. Each box must render in its own colour — not all boxes
    sharing the first row's colour (regression for a `_first(data, ...)`
    bug that applied a single edge/fill to every box in the call)."""
    import matplotlib.colors as mcolors

    df = pl.DataFrame(
        {
            "g": ["a"] * 6 + ["b"] * 6 + ["c"] * 6,
            "y": [1.0, 2, 3, 4, 5, 6] * 3,
        }
    )
    p = ggplot(df, aes(x="g", y="y", colour="g")) + geom_boxplot()
    fig = p.draw()
    try:
        boxes = _polygon_colls(fig.axes[0])
        assert len(boxes) == 3
        edges = [
            tuple(round(c, 4) for c in mcolors.to_rgba(b.get_edgecolor()[0]))
            for b in boxes
        ]
        assert len(set(edges)) == 3, (
            f"all box edges came back identical ({edges[0]}), so "
            f"per-box colour is broken"
        )
    finally:
        plt.close(fig)


def test_geom_boxplot_extracts_outliers():
    """Outliers beyond 1.5·IQR end up in the outliers column."""
    import polars as pl

    from hea.ggplot.stats.boxplot import StatBoxplot

    y = list(range(20)) + [100]
    df = pl.DataFrame({"x": [0] * len(y), "y": [float(v) for v in y]})

    out = StatBoxplot().compute_panel(df, {})
    outliers = out["outliers"][0].to_list()
    assert 100.0 in outliers


def test_geom_violin_one_polygon_per_group():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x="cyl", y="mpg", group="cyl")) + geom_violin()
    fig = p.draw()
    try:
        boxes = _polygon_colls(fig.axes[0])
        assert sum(len(c.get_paths()) for c in boxes) == 3
    finally:
        plt.close(fig)


def test_geom_violin_quantile_lines_cross_the_violin():
    """``GeomViolin$draw_group``: with a quantile linetype, each quantile's
    two rows (left edge, right edge) one path across the violin at its y;
    none with the default linetype 0."""
    mtcars = load_dataset("datasets", "mtcars")
    base = ggplot(mtcars, aes(x="factor(cyl)", y="mpg"))
    fig = (base + geom_violin()).draw()
    try:
        assert len(fig.axes[0].lines) == 0
    finally:
        plt.close(fig)
    fig = (base + geom_violin(quantile_linetype=1)).draw()
    try:
        lines = fig.axes[0].lines
        # three quantiles for each of three violins
        assert len(lines) == 9
        for line in lines:
            (left, right) = line.get_xydata()
            assert left[0] < right[0] and left[1] == right[1]
    finally:
        plt.close(fig)


def test_violin_scale_is_arg_matched():
    """``scale`` is checked as ``stat_ydensity`` checks it (``arg_match0``);
    R's message, ``stat_ydensity(scale = "are")``."""
    from hea.ggplot import stat_ydensity

    msg = (
        '`scale` must be one of "area", "count", or "width", not "are".\n'
        'ℹ Did you mean "area"?'
    )
    for make in (geom_violin, stat_ydensity):
        with pytest.raises(ValueError) as e:
            make(scale="are")
        assert str(e.value) == msg


def test_stat_ydensity_violinwidth_area_scales_by_the_panel_peak():
    """``scale = "area"``: every density over the panel's largest, so the
    violin with the highest peak reaches 1 and the others keep their
    relative sizes; ``"width"`` brings each to 1."""
    import numpy as np
    import polars as pl

    from hea.ggplot.build import build

    rng = np.random.default_rng(1)
    df = pl.DataFrame(
        {
            "g": ["a"] * 100 + ["b"] * 100,
            "y": np.concatenate(
                [rng.standard_normal(100), 3 * rng.standard_normal(100) + 5]
            ),
        }
    )
    out = build(ggplot(df, aes("g", "y")) + geom_violin()).data[0]
    peaks = out.group_by("group").agg(pl.col("violinwidth").max()).sort("group")
    dens = out.group_by("group").agg(pl.col("density").max()).sort("group")
    top = float(dens["density"].max())
    assert float(peaks["violinwidth"].max()) == 1.0
    assert peaks["violinwidth"].to_list() == [d / top for d in dens["density"]]
    out = build(ggplot(df, aes("g", "y")) + geom_violin(scale="width")).data[0]
    peaks = out.group_by("group").agg(pl.col("violinwidth").max())
    assert peaks["violinwidth"].to_list() == [1.0, 1.0]


def test_gg_c3_aes_color_factor_cyl_assigns_distinct_colors():
    """GG-C3: ``aes(color = factor(cyl))`` paints points by group."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", colour="factor(cyl)")) + geom_point()
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert len({tuple(c) for c in fc}) == 3
    finally:
        plt.close(fig)


def test_hue_pal_matches_ggplot2_byte_for_byte():
    """``hue_pal()(n)`` returns the same hex codes as
    ``scales::hue_pal()(n)`` from R, for the canonical small ``n`` values."""
    from hea.ggplot.scales._palettes import hue_pal

    pal = hue_pal()
    assert pal(2) == ["#F8766D", "#00BFC4"]
    assert pal(3) == ["#F8766D", "#00BA38", "#619CFF"]
    assert pal(4) == ["#F8766D", "#7CAE00", "#00BFC4", "#C77CFF"]
    assert pal(5) == ["#F8766D", "#A3A500", "#00BF7D", "#00B0F6", "#E76BF3"]


def test_hcl_to_hex_matches_grdevices():
    """Spot-check :func:`hcl_to_hex` against ``grDevices::hcl(...)`` output."""
    from hea.ggplot.scales._palettes import hcl_to_hex

    assert hcl_to_hex(15, 100, 65) == "#F8766D"
    assert hcl_to_hex(135, 100, 65) == "#00BA38"
    assert hcl_to_hex(255, 100, 65) == "#619CFF"


def test_discrete_color_levels_sorted_alphabetically():
    """ggplot2 silently runs character columns through ``factor()`` before
    mapping, so the level → colour assignment is alphabetical regardless
    of CSV row order. The penguins dataset lists Adelie/Gentoo/Chinstrap
    in that order; ggplot2 still gives Chinstrap green and Gentoo blue."""
    from matplotlib.colors import to_rgb

    from hea import data as _hea_data

    penguins = _hea_data("penguins", package="palmerpenguins")
    p = (
        ggplot(penguins, aes("flipper_length_mm", "body_mass_g", colour="species"))
        + geom_point()
    )
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("ignore", UserWarning)  # NA-removal warning
        fig = p.draw()
    try:
        clean = penguins.drop_nulls(["flipper_length_mm", "body_mass_g"])
        species = clean["species"].to_list()
        fc = fig.axes[0].collections[0].get_facecolors()
        observed = {}
        for sp, c in zip(species, fc):
            observed.setdefault(sp, tuple(round(float(x), 3) for x in c[:3]))

        expected = {
            "Adelie": tuple(round(float(x), 3) for x in to_rgb("#F8766D")),
            "Chinstrap": tuple(round(float(x), 3) for x in to_rgb("#00BA38")),
            "Gentoo": tuple(round(float(x), 3) for x in to_rgb("#619CFF")),
        }
        assert observed == expected
    finally:
        plt.close(fig)


def test_user_penguins_string_color_works_end_to_end():
    """The bug report: ``aes(color="species")`` on string column → 3 colours,
    no matplotlib RGBA error. Penguins has 2 NA rows so a warning is expected."""
    from hea import data as _hea_data

    penguins = _hea_data("penguins", package="palmerpenguins")
    p = (
        ggplot(penguins, aes(x="flipper_length_mm", y="body_mass_g", color="species"))
        + geom_point()
    )
    with pytest.warns(UserWarning, match=r"Removed 2 rows .*`geom_point\(\)`"):
        fig = p.draw()
    try:
        ax = fig.axes[0]
        fc = ax.collections[0].get_facecolors()
        assert len({tuple(c) for c in fc}) == 3
    finally:
        plt.close(fig)


def test_scale_color_manual_applies_user_palette():
    """``scale_color_manual(values=[...])`` — colours come from the user list,
    in level order."""
    from matplotlib.colors import to_rgba

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg", colour="factor(cyl)"))
        + geom_point()
        + scale_color_manual(values=["#FF0000", "#00FF00", "#0000FF"])
    )
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        observed = {tuple(c) for c in fc}
        expected = {to_rgba(c) for c in ("#FF0000", "#00FF00", "#0000FF")}
        assert observed == expected
    finally:
        plt.close(fig)


def test_scale_color_manual_dict_form():
    """Dict form lets the user pin specific colours per level explicitly."""
    import polars as pl
    from matplotlib.colors import to_rgba

    df = pl.DataFrame(
        {"x": [1.0, 2, 3, 4], "y": [1.0, 2, 3, 4], "g": ["a", "b", "a", "b"]}
    )
    palette = {"a": "#AA0000", "b": "#00AA00"}
    p = (
        ggplot(df, aes("x", "y", colour="g"))
        + geom_point()
        + scale_color_manual(values=palette)
    )
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert {tuple(c) for c in fc} == {to_rgba("#AA0000"), to_rgba("#00AA00")}
    finally:
        plt.close(fig)


def test_scale_color_identity_passes_hex_through():
    """When the column already has hex codes, identity scale skips palette."""
    import polars as pl
    from matplotlib.colors import to_rgba

    df = pl.DataFrame(
        {
            "x": [1.0, 2, 3],
            "y": [1.0, 2, 3],
            "c": ["#FF0000", "#00FF00", "#0000FF"],
        }
    )
    p = ggplot(df, aes("x", "y", colour="c")) + geom_point() + scale_color_identity()
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        observed = {tuple(c) for c in fc}
        assert observed == {to_rgba("#FF0000"), to_rgba("#00FF00"), to_rgba("#0000FF")}
    finally:
        plt.close(fig)


def test_add_group_auto_creates_group_from_discrete_aesthetic():
    """Per ggplot2's `add_group` rule: a discrete non-positional aes implies
    a `group` column when the user didn't set one."""
    import polars as pl

    from hea.ggplot.build import _add_group

    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [1, 2, 3, 4, 5, 6],
            "colour": ["a", "a", "b", "b", "c", "c"],
        }
    )
    out = _add_group(df)
    assert "group" in out.columns
    assert out["group"].n_unique() == 3


def test_auto_numeric_colour_uses_gradient_default():
    """``aes(colour=numeric_col)`` without an explicit scale → ``gradient_pal``
    (matching ggplot2's ``scale_color_continuous`` default)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", colour="hp")) + geom_point()
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert len({tuple(c) for c in fc}) >= 10
    finally:
        plt.close(fig)


def test_scale_color_gradient_endpoints_match_data_extrema():
    """`gradient(low="red", high="blue")`: min value gets red, max gets blue."""
    import numpy as np
    from matplotlib.colors import to_rgba

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg", colour="hp"))
        + geom_point()
        + scale_color_gradient(low="red", high="blue")
    )
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        hp = mtcars["hp"].to_numpy()
        i_min, i_max = int(np.argmin(hp)), int(np.argmax(hp))
        assert tuple(fc[i_min]) == to_rgba("red")
        assert tuple(fc[i_max]) == to_rgba("blue")
    finally:
        plt.close(fig)


def test_r_color_is_rs_colour_table():
    """``r_color`` resolves names as grDevices does (R's X11-derived table,
    case and blanks ignored), not as matplotlib's CSS names; R 4.6.0's
    ``col2rgb(alpha = TRUE)``."""
    from hea.ggplot._util import r_color

    cases = {
        "green": "#00FF00FF",
        "gray": "#BEBEBEFF",
        "grey": "#BEBEBEFF",
        "purple": "#A020F0FF",
        "maroon": "#B03060FF",
        "grey50": "#7F7F7FFF",
        "Light Blue": "#ADD8E6FF",
        "#abc": "#AABBCCFF",
        "#12345678": "#12345678",
        "2": "#DF536BFF",
        "NA": "#FFFFFF00",
        "transparent": "#FFFFFF00",
    }
    assert {k: r_color(k) for k in cases} == cases
    assert r_color(2) == "#DF536BFF" and r_color(float("nan")) == "#FFFFFF00"
    for bad, msg in [
        ("teal", "invalid color name 'teal'"),
        ("#12", "invalid RGB specification"),
        ("#GG0000", "invalid hex digit in 'color' or 'lty'"),
        ("1x", 'invalid color specification "1x"'),
    ]:
        with pytest.raises(ValueError, match=msg):
            r_color(bad)


def test_gradient_palettes_are_scales_colour_ramp():
    """scales' ``pal_seq_gradient``, ``pal_div_gradient`` and
    ``pal_gradient_n`` (CIELAB, alpha interpolated) and distiller's
    7-colour Blues base, at x = 0, .137, .25, .5, .731, 1 (R 4.6.0)."""
    from hea.ggplot.scales._palettes import (
        pal_brewer,
        pal_div_gradient,
        pal_gradient_n,
        pal_seq_gradient,
    )

    x = [0.0, 0.137, 0.25, 0.5, 0.731, 1.0]
    assert pal_seq_gradient("#132B43", "#56B1F7")(x) == [
        "#132B43",
        "#1B3B59",
        "#22496C",
        "#336A98",
        "#438AC3",
        "#56B1F7",
    ]
    assert pal_div_gradient("#832424", "white", "#3A3A98")(x) == [
        "#832424",
        "#AA6059",
        "#C89089",
        "#FFFFFF",
        "#A89ED0",
        "#3A3A98",
    ]
    ramp = pal_gradient_n(
        ["red", "#00FF0080", "navy", "grey50"], values=[0, 0.2, 0.7, 1]
    )
    assert ramp(x) == [
        "#FF0000",
        "#A7CC00A8",
        "#3CE5348D",
        "#55696ECC",
        "#241080",
        "#7F7F7F",
    ]
    blues = pal_brewer(type="seq", palette=1, direction=-1)(7)
    assert pal_gradient_n(blues)(x) == [
        "#084594",
        "#1E69AF",
        "#3381BE",
        "#6BAED6",
        "#AED1E6",
        "#EFF3FF",
    ]
    with pytest.warns(
        UserWarning, match="^Using a discrete colour palette in a continuous scale"
    ):
        scale_colour_distiller(type="qual")
    with pytest.raises(
        ValueError, match='^`type` must be one of "seq", "div", or "qual", not "xx"'
    ):
        scale_colour_distiller(type="xx")


def test_scale_color_gradient2_midpoint_is_mid_colour():
    """gradient2 rescales the data around ``midpoint``
    (``mid_rescaler``) and ramps in CIELAB: ``midpoint = 0`` puts 0 on
    the mid colour, R's ``"green"`` (``#00FF00``); ``midpoint = 0.5``
    gives R 4.6.0's ``#FF0000 #ABC900 #78B785``."""
    import polars as pl
    from matplotlib.colors import to_rgba

    from hea.ggplot.build import build

    df = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 2, 3], "z": [-1.0, 0.0, 1.0]})
    base = ggplot(df, aes("x", "y", colour="z")) + geom_point()
    p = base + scale_color_gradient2(low="red", mid="green", high="blue")
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert [tuple(c) for c in fc] == [
            to_rgba("#FF0000"),
            to_rgba("#00FF00"),
            to_rgba("#0000FF"),
        ]
    finally:
        plt.close(fig)
    p = base + scale_color_gradient2(low="red", mid="green", high="blue", midpoint=0.5)
    assert build(p).data[0]["colour"].to_list() == ["#FF0000", "#ABC900", "#78B785"]


def test_scale_color_gradientn_n_stop_palette():
    """``gradientn(colours=[...])`` interpolates linearly across the n stops."""
    import polars as pl
    from matplotlib.colors import to_rgba

    df = pl.DataFrame(
        {
            "x": [1.0, 2, 3, 4, 5],
            "y": [1.0, 2, 3, 4, 5],
            "z": [0.0, 0.25, 0.5, 0.75, 1.0],
        }
    )
    p = (
        ggplot(df, aes("x", "y", colour="z"))
        + geom_point()
        + scale_color_gradientn(colours=["red", "yellow", "blue"])
    )
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert tuple(fc[0]) == to_rgba("red")
        assert tuple(fc[-1]) == to_rgba("blue")
    finally:
        plt.close(fig)


def test_viridis_scales_are_ggplot2s():
    """viridis_d, the ordinal default, viridis_c with ``values`` and a
    reversed ``option``, ``alpha``/``begin``/``limits``: R's layer colours
    (ggplot2 4.0.3, viridisLite 0.4.3)."""
    import warnings

    from hea.ggplot.build import build
    from hea.R import ordered

    d = pl.DataFrame(
        {
            "x": [1.0, 2, 3, 4, 5, 6],
            "z": [-2.0, 0.5, 3, None, 7.25, 10],
            "g": ["a", "b", "c", "a", None, "d"],
        }
    )
    d = d.with_columns(ordered(d["g"].alias("o"), levels=["d", "c", "b", "a"]))
    cases = [
        (
            ggplot(d, aes("x", "z", colour="g"))
            + geom_point()
            + scale_colour_viridis_d(),
            "colour",
            ["#440154FF", "#31688EFF", "#35B779FF", "#440154FF", None, "#FDE725FF"],
        ),
        (
            ggplot(d, aes("x", "z", colour="o")) + geom_point(),
            "colour",
            ["#FDE725FF", "#35B779FF", "#31688EFF", "#FDE725FF", None, "#440154FF"],
        ),
        (
            ggplot(d, aes("x", "z", colour="g"))
            + geom_point()
            + scale_colour_viridis_d(
                option="magma", begin=0.2, end=0.9, direction=-1, alpha=0.6
            ),
            "colour",
            ["#FECE9199", "#F1605D99", "#9A2D7F99", "#FECE9199", None, "#3B0F7099"],
        ),
        (
            ggplot(d, aes("x", "z", colour="z"))
            + geom_point()
            + scale_color_viridis_c(),
            "colour",
            ["#440154", "#414687", "#2B7C8D", "grey50", "#71CB5A", "#FDE725"],
        ),
        (
            ggplot(d, aes("x", "z", fill="z"))
            + geom_point(shape=21)
            + scale_fill_viridis_c(
                option="H", direction=-1, values=[0, 0.1, 0.3, 0.6, 0.9, 1]
            ),
            "fill",
            ["#7A0403", "#EDA624", "#B7E958", "grey50", "#5FC3CD", "#30123B"],
        ),
        (
            ggplot(d, aes("x", "z", colour="z"))
            + geom_point()
            + scale_color_viridis_c(alpha=0.5, begin=0.3, limits=(0, 8)),
            "colour",
            ["grey50", "#336B8D80", "#229F8780", "grey50", "#D3E12F80", "grey50"],
        ),
    ]
    for plot, col, want in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert build(plot).data[0][col].to_list() == want


def test_scale_color_brewer_set1():
    """``scale_colour_brewer(palette = "Set1")`` on three levels is
    ``brewer.pal(3, "Set1")``."""
    from matplotlib.colors import to_rgba

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg", colour="factor(cyl)"))
        + geom_point()
        + scale_color_brewer(palette="Set1")
    )
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        expected = {to_rgba(c) for c in ("#E41A1C", "#377EB8", "#4DAF4A")}
        assert {tuple(c) for c in fc} == expected
    finally:
        plt.close(fig)


def test_brewer_palettes_are_rcolorbrewers():
    """scales' ``pal_brewer`` over RColorBrewer's ``brewer.pal``: the first
    sequential palette by default, the 3-colour scheme cut for fewer
    levels, the largest padded with NA (and RColorBrewer's warning) for
    more, ``direction = -1`` reversed (R 4.6.0, RColorBrewer 1.1-3)."""
    from hea.ggplot.scales._palettes import pal_brewer

    assert pal_brewer()(3) == ["#DEEBF7", "#9ECAE1", "#3182BD"]
    assert pal_brewer()(4) == ["#EFF3FF", "#BDD7E7", "#6BAED6", "#2171B5"]
    assert pal_brewer(type="s", palette=2, direction=-1)(2) == [
        "#99D8C9",
        "#E5F5F9",
    ]
    with pytest.warns(
        UserWarning,
        match=r"^n too large, allowed maximum for palette Set1 is 9\n"
        r"Returning the palette you asked for with that many colors\n$",
    ):
        cols = pal_brewer(palette="Set1")(11)
    assert cols[8] == "#999999" and cols[9:] == [None, None]
    with pytest.raises(ValueError, match="should be one of “div”, “qual”, “seq”"):
        pal_brewer(type="xx")
    with pytest.raises(ValueError, match="^NA is not a valid palette name"):
        pal_brewer(palette=40)(3)


def _point_radii(fig):
    """The drawn radius (points) of each circle glyph of the first
    collection: matplotlib draws the normalised glyph at ``sqrt(s)``."""
    import numpy as np

    return np.sqrt(fig.axes[0].collections[0].get_sizes()) / 2


def test_gg_c4_aes_size_continuous_qsec():
    """GG-C4: ``aes(size=qsec)`` maps to the default range 1–6 mm; the
    circles are R's radii on its pdf device (1.43 and 6.76 bp)."""
    import numpy as np

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", size="qsec")) + geom_point()
    fig = p.draw()
    try:
        r = _point_radii(fig)
        assert len(np.unique(np.round(r, 4))) >= 10
        assert r.min() == pytest.approx(1.43, abs=0.01)
        assert r.max() == pytest.approx(6.76, abs=0.01)
    finally:
        plt.close(fig)


def test_scale_size_continuous_custom_range():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg", size="qsec"))
        + geom_point()
        + scale_size_continuous(range=(2, 4))
    )
    fig = p.draw()
    try:
        r = _point_radii(fig)
        assert r.min() == pytest.approx(2.49, abs=0.01)  # R's pdf radii
        assert r.max() == pytest.approx(4.62, abs=0.01)
    finally:
        plt.close(fig)


def test_aes_alpha_continuous():
    """``aes(alpha=qsec)`` → alpha varies linearly in [0.1, 1] by default."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", alpha="qsec")) + geom_point()
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        alphas = sorted({round(c[3], 4) for c in fc})
        assert alphas[0] == pytest.approx(0.1, abs=0.01)
        assert alphas[-1] == pytest.approx(1.0, abs=0.01)
    finally:
        plt.close(fig)


def test_aes_shape_discrete_factor_cyl():
    """``aes(shape=factor(cyl))`` draws pal_shape's 16, 17, 15 glyphs, all
    points in one collection in row order."""
    from hea.ggplot._glyph import pch_glyph

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", shape="factor(cyl)")) + geom_point()
    fig = p.draw()
    try:
        (coll,) = fig.axes[0].collections
        paths = coll.get_paths()
        assert len(paths) == 32
        n_vertices = {len(path.vertices) for path in paths}
        assert n_vertices == {len(pch_glyph(p)[0].vertices) for p in (16, 17, 15)}
    finally:
        plt.close(fig)


def test_aes_shape_continuous_raises():
    """``scale_shape_continuous``'s error, raised by ``scales_add_defaults``
    while computing the aesthetics, as ggplot2 words it (R 4.6.0)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", shape="qsec")) + geom_point()
    with pytest.raises(
        ValueError,
        match=r"^Problem while computing aesthetics\.\n"
        r"ℹ Error occurred in the 1st layer\.\n"
        r"Caused by error in `scale_f\(\)`:\n"
        r"! A continuous variable cannot be mapped to the shape aesthetic\.\n"
        r"ℹ Choose a different aesthetic or use `scale_shape_binned\(\)`\.$",
    ):
        p.draw()


def test_scale_shape_manual_explicit_markers():
    """User-supplied ``pch`` are honoured per level; one-character shapes
    are drawn as that character, as grid draws them."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg", shape="factor(cyl)"))
        + geom_point()
        + scale_shape_manual(values=[1, 4, 23])
    )
    fig = p.draw()
    try:
        (coll,) = fig.axes[0].collections
        assert len({id(path) for path in coll.get_paths()}) == 3
    finally:
        plt.close(fig)
    p = (
        ggplot(mtcars, aes("wt", "mpg", shape="factor(cyl)"))
        + geom_point()
        + scale_shape_manual(values=["a", "b", "c"])
    )
    fig = p.draw()
    try:
        drawn = {t.get_text() for t in fig.axes[0].texts}
        assert drawn == {"a", "b", "c"}
    finally:
        plt.close(fig)


def _dashes(line):
    """A line's dash list in points, as matplotlib strokes it."""
    _, dashes = line._dash_pattern
    return None if dashes is None else [round(float(d), 2) for d in dashes]


def test_aes_linetype_discrete_on_geom_line():
    """``aes(linetype = factor(cyl))``: ``pal_linetype``'s "solid", "22",
    "42", dashed as R's pdf device dashes them (``[] 0 d``, ``[ 2.13 2.13]
    0 d``, ``[ 4.27 2.13] 0 d`` at ``1.07 w``, R 4.6.0)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", linetype="factor(cyl)")) + geom_line()
    fig = p.draw()
    try:
        lines = fig.axes[0].lines
        assert [_dashes(ln) for ln in lines] == [None, [2.13, 2.13], [4.27, 2.13]]
    finally:
        plt.close(fig)


def test_linetype_names_and_line_ends_dash_as_r():
    """``GE_LTYpar``'s names and numbers, and ``PDFSetLineTexture``'s
    lengths: "dotdash" at ``linewidth = 2`` is ``[ 4.27 12.80 17.07
    12.80]``; ``linetype = 3`` with round ends is ``[ 0.00 4.27]`` (the
    caps take one width off each dash and add it to each gap), R 4.6.0."""
    from hea.plot._util import lty_pattern

    mtcars = load_dataset("datasets", "mtcars")
    fig = (
        ggplot(mtcars, aes("wt", "mpg")) + geom_line(linetype="dotdash", linewidth=2)
    ).draw()
    try:
        assert _dashes(fig.axes[0].lines[0]) == [4.27, 12.8, 17.07, 12.8]
    finally:
        plt.close(fig)
    fig = (
        ggplot(mtcars, aes("wt", "mpg")) + geom_line(linetype=3, lineend="round")
    ).draw()
    try:
        line = fig.axes[0].lines[0]
        assert _dashes(line) == [0.0, 4.27]
        assert line.get_dash_capstyle() == "round"
    finally:
        plt.close(fig)
    assert lty_pattern("1343") == lty_pattern("dotdash") == lty_pattern(4)
    assert lty_pattern(7) == lty_pattern(1) == 0
    for bad, msg in [
        ("123", "must be length 2, 4, 6 or 8"),
        ("10", "zeroes are not allowed"),
        ("1G", "invalid hex digit"),
        (-1, "invalid line type"),
    ]:
        with pytest.raises(ValueError, match=msg):
            lty_pattern(bad)


def test_aes_linetype_continuous_raises():
    """``scale_linetype_continuous``'s error, raised by
    ``scales_add_defaults`` while computing the aesthetics, as ggplot2
    words it; called directly, the error is the constructor's own."""
    from hea.ggplot import scale_linetype_continuous

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg", linetype="qsec")) + geom_line()
    with pytest.raises(
        ValueError,
        match=r"^Problem while computing aesthetics\.\n"
        r"ℹ Error occurred in the 1st layer\.\n"
        r"Caused by error in `scale_f\(\)`:\n"
        r"! A continuous variable cannot be mapped to the linetype "
        r"aesthetic\.\nℹ Choose a different aesthetic or use "
        r"`scale_linetype_binned\(\)`\.$",
    ):
        p.draw()
    with pytest.raises(
        ValueError, match=r"^A continuous variable cannot be mapped to the linetype"
    ):
        scale_linetype_continuous()


def test_stairstep_is_ggplot2s():
    """``stairstep`` (geom-path.R): rows in order of ``x``; ``mid`` steps at
    ``x[i] + (x[i+1] - x[i]) / 2`` and ends at the last ``x`` (R 4.6.0:
    ``x = 1, 1.5, 1.5, 2.5, 2.5, 3``, ``y = 10, 10, 20, 20, 30, 30``)."""
    from hea.ggplot.geoms.path import stairstep

    d = pl.DataFrame({"x": [3.0, 1, 2], "y": [30.0, 10, 20], "group": [1, 1, 1]})
    out = stairstep(d, "mid")
    assert out["x"].to_list() == [1.0, 1.5, 1.5, 2.5, 2.5, 3.0]
    assert out["y"].to_list() == [10.0, 10.0, 20.0, 20.0, 30.0, 30.0]
    out = stairstep(d, "hv")
    assert out["x"].to_list() == [1.0, 2.0, 2.0, 3.0, 3.0]
    assert out["y"].to_list() == [10.0, 10.0, 20.0, 20.0, 30.0]
    out = stairstep(d, "vh")
    assert out["x"].to_list() == [1.0, 1.0, 2.0, 2.0, 3.0]
    assert out["y"].to_list() == [10.0, 20.0, 20.0, 30.0, 30.0]
    assert len(stairstep(d[:1], "hv")) == 0


def test_geom_path_draw_conditions_are_ggplot2s():
    """``GeomPath$draw_panel``'s message for groups of one row, its error
    for varying aesthetics along a dashed line, and GeomFunction's warning
    for several groups, in ggplot2's words (R 4.6.0)."""
    from hea._rmessage import handling_messages

    d = pl.DataFrame(
        {
            "x": [1.0, 2, 3],
            "y": [1.0, 3, 2],
            "g": ["a", "b", "c"],
            "lt": ["a", "a", "b"],
        }
    )
    msgs = []
    with handling_messages(msgs.append):
        fig = (ggplot(d, aes("x", "y", group="g")) + geom_line()).draw()
    plt.close(fig)
    assert msgs == [
        (
            "`geom_line()`: Each group consists of only one observation.\n"
            "ℹ Do you need to adjust the group aesthetic?\n"
        )
    ]
    p = ggplot(d, aes("x", "y", colour="x", group=1)) + geom_path(linetype=2)
    with pytest.raises(
        ValueError,
        match=r"^Problem while converting geom to grob\.\n"
        r"ℹ Error occurred in the 1st layer\.\n"
        r"Caused by error in `draw_panel\(\)`:\n"
        r"! `geom_path\(\)` can't have varying colour, linewidth, and/or "
        r"alpha along the line when linetype isn't solid\.$",
    ):
        p.draw()
    from hea.ggplot.geoms.path import GeomFunction

    fig, ax = plt.subplots()
    two = pl.DataFrame(
        {"x": [1.0, 2, 1, 2], "y": [1.0, 2, 2, 1], "group": [1, 1, 2, 2]}
    )
    with pytest.warns(
        UserWarning,
        match=r"^Multiple drawing groups in `geom_function\(\)`\n"
        r"ℹ Did you use the correct group, colour, or fill aesthetics\?$",
    ):
        GeomFunction().draw_panel(two, ax)
    plt.close(fig)


def test_layers_draw_in_order():
    """grid draws the layers' grobs in order: a later layer's bars cover an
    earlier layer's line, whatever matplotlib's default z-orders."""
    d = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 3, 2]})
    fig = (ggplot(d, aes("x", "y")) + geom_line() + geom_col()).draw()
    try:
        ax = fig.axes[0]
        (line,) = ax.lines
        bars = [p for p in ax.patches if p.get_height() > 0]
        assert bars and all(b.get_zorder() > line.get_zorder() for b in bars)
    finally:
        plt.close(fig)


def test_continuous_scale_map_censors_to_na_value():
    """``continuous_scale``'s ``map``: ``rescale(censor(x, limits),
    limits)`` through the palette, ``na.value`` (``"grey50"`` for colour,
    NA otherwise) for a censored or missing value; a missing limit is the
    range's. Values from R 4.6.0."""
    from hea.ggplot import scale_alpha, scale_size
    from hea.ggplot.build import build

    d = pl.DataFrame({"x": [1.0, 2, 3, 4], "y": [1.0, 3, 2, 4], "z": [1.0, 2, 3, None]})

    def mapped(aes_name, scale):
        p = ggplot(d, aes("x", "y", **{aes_name: "z"})) + geom_point() + scale
        return build(p).data[0][aes_name].to_list()

    assert mapped("size", scale_size(limits=(0, 10))) == [
        2.58113883008419,
        3.23606797749979,
        3.73861278752583,
        None,
    ]
    assert mapped("size", scale_size(limits=(2, 10))) == [
        None,
        1.0,
        2.767766952966369,
        None,
    ]
    assert mapped("alpha", scale_alpha(limits=(None, 2))) == [0.1, 1.0, None, None]
    colours = mapped("colour", scale_color_gradient(limits=(1.5, 2.5)))
    assert [colours[i] for i in (0, 2, 3)] == ["grey50"] * 3


def test_discrete_size_alpha_linewidth_warn_and_ordered_do_not():
    """``scale_{size,alpha,linewidth}_discrete`` warn as ggplot2 does and
    give the ordinal palette, as ``scale_*_ordinal`` gives it without the
    warning (``seq(lo, hi, length.out = n)``; ``lo`` for one level)."""
    import warnings

    from hea.ggplot.build import build

    d = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 3, 2], "g": ["a", "b", "c"]})
    for aes_name, geom, want in [
        ("size", geom_point, [2.0, 4.47213595499958, 6.0]),
        ("alpha", geom_point, [0.1, 0.55, 1.0]),
        ("linewidth", geom_line, [2.0, 4.0, 6.0]),
    ]:
        msg = f"Using {aes_name} for a discrete variable is not advised."
        with pytest.warns(UserWarning, match=f"^{msg}$"):
            out = build(
                ggplot(d, aes("x", "y", group=1, **{aes_name: "g"})) + geom()
            ).data[0]
        assert out[aes_name].to_list() == want
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = build(
                ggplot(
                    d,
                    aes("x", "y", group=1, **{aes_name: "factor(g, ordered = TRUE)"}),
                )
                + geom()
            ).data[0]
        assert out[aes_name].to_list() == want
    with pytest.warns(UserWarning, match="^Using alpha for a discrete"):
        out = build(ggplot(d, aes("x", "y", alpha="'k'")) + geom_point()).data[0]
    assert out["alpha"].to_list() == [0.1] * 3


def test_gg_c5_facet_wrap_by_cyl():
    """GG-C5: ``facet_wrap("cyl")`` produces 3 panels, one per unique cyl."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_wrap("cyl")
    fig = p.draw()
    try:
        visible_axes = [a for a in fig.axes if a.get_visible()]
        assert len(visible_axes) == 3
        assert [_strip(a) for a in visible_axes] == ["4", "6", "8"]
    finally:
        plt.close(fig)


def test_facet_wrap_tilde_string_syntax():
    """`facet_wrap("~ cyl")` works — tilde stripped on input."""
    mtcars = load_dataset("datasets", "mtcars")
    p1 = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_wrap("~ cyl")
    p2 = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_wrap("cyl")
    fig1 = p1.draw()
    fig2 = p2.draw()
    try:
        v1 = [a for a in fig1.axes if a.get_visible()]
        v2 = [a for a in fig2.axes if a.get_visible()]
        assert len(v1) == len(v2) == 3
    finally:
        plt.close(fig1)
        plt.close(fig2)


def test_facet_wrap_multi_variable():
    """`facet_wrap(["cyl", "am"])`: a panel per combination present."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_wrap(["cyl", "am"])
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 6
        # label_value's multi_line: a strip per facet, cyl over am
        titles = [_strip(a) for a in visible]
        assert titles == ["4\n0", "4\n1", "6\n0", "6\n1", "8\n0", "8\n1"]
    finally:
        plt.close(fig)


def test_facet_wrap_scales_fixed_shares_axes():
    """``scales="fixed"`` (default): all panels share the same xlim/ylim."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + facet_wrap("cyl", scales="fixed")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        xlims = {tuple(a.get_xlim()) for a in visible}
        ylims = {tuple(a.get_ylim()) for a in visible}
        assert len(xlims) == 1, f"fixed → all panels share xlim, got {xlims}"
        assert len(ylims) == 1
    finally:
        plt.close(fig)


def test_facet_wrap_scales_free_independent_axes():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + facet_wrap("cyl", scales="free")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        xlims = {tuple(a.get_xlim()) for a in visible}
        assert len(xlims) >= 2
    finally:
        plt.close(fig)


def test_facet_wrap_ncol_explicit():
    """User-specified `ncol=3` puts all panels on one row."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_wrap("cyl", ncol=3)
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 3
        positions = sorted(a.get_subplotspec().rowspan.start for a in visible)
        assert positions == [0, 0, 0]
    finally:
        plt.close(fig)


def test_facet_wrap_unknown_scales_value_errors():
    """``arg_match0(scales %||% "fixed", ...)``: R's message."""
    with pytest.raises(ValueError) as e:
        facet_wrap("cyl", scales="weird")
    assert str(e.value) == (
        '`scales %||% "fixed"` must be one of "fixed", "free_x", "free_y", or '
        '"free", not "weird".'
    )


def test_facet_wrap_with_geom_smooth_per_panel_fits():
    """`facet_wrap` runs the stat per panel, so each panel gets its own fit."""

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + geom_smooth(method="lm")
        + facet_wrap("cyl")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        for a in visible:
            assert len(a.lines) == 1
            assert len(a.collections) == 2  # scatter + ribbon
        slopes = []
        for a in visible:
            xy = a.lines[0].get_xydata()
            if len(xy) >= 2:
                slopes.append((xy[-1, 1] - xy[0, 1]) / (xy[-1, 0] - xy[0, 0]))
        assert len({round(s, 3) for s in slopes}) >= 2
    finally:
        plt.close(fig)


def test_facet_wrap_preserves_colour_mapping_per_panel():
    """Per-panel discrete colour mapping survives the facet split."""
    from hea import data as _hea_data

    penguins = _hea_data("penguins", package="palmerpenguins")
    p = (
        ggplot(penguins, aes("flipper_length_mm", "body_mass_g", colour="species"))
        + geom_point()
        + facet_wrap("island")
    )
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("ignore", UserWarning)  # NA-removal warning
        fig = p.draw()
    try:
        visible = [
            a
            for a in fig.axes
            if a.get_visible() and a.get_label() not in ("<legend>", "<colorbar>")
        ]
        assert len(visible) == 3
        for a in visible:
            if a.collections:
                fc = a.collections[0].get_facecolors()
                if len(fc) > 0:
                    pass
    finally:
        plt.close(fig)


def test_facet_grid_formula_basic():
    """`facet_grid("am ~ cyl")` produces a 2×3 grid of panels."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid("am ~ cyl")
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 6
        assert {_panel_cell(a)[0] for a in visible} == {0, 1}
        assert {_panel_cell(a)[1] for a in visible} == {0, 1, 2}
    finally:
        plt.close(fig)


def test_facet_grid_kwargs_form():
    """`facet_grid(rows="am", cols="cyl")` matches the formula form."""
    mtcars = load_dataset("datasets", "mtcars")
    p1 = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid("am ~ cyl")
    p2 = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + facet_grid(rows="am", cols="cyl")
    )
    fig1 = p1.draw()
    fig2 = p2.draw()
    try:
        v1 = [a for a in fig1.axes if a.get_visible()]
        v2 = [a for a in fig2.axes if a.get_visible()]
        assert len(v1) == len(v2) == 6
    finally:
        plt.close(fig1)
        plt.close(fig2)


def test_facet_grid_row_only():
    """`facet_grid("am ~ .")` → single column, 2 rows."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid("am ~ .")
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 2
        cols = {a.get_subplotspec().colspan.start for a in visible}
        assert cols == {0}
    finally:
        plt.close(fig)


def test_facet_grid_col_only():
    """`facet_grid(". ~ cyl")` → single row, 3 columns."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid(". ~ cyl")
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 3
        rows = {a.get_subplotspec().rowspan.start for a in visible}
        assert rows == {0}
    finally:
        plt.close(fig)


def test_facet_grid_strip_labels_top_and_right():
    """Top strip on row 0 (col values); right strip on last col (row values)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid("am ~ cyl")
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        for a in visible:
            row = _panel_cell(a)[0]
            title = _strip(a)
            if row == 0:
                assert title in {"4", "6", "8"}
            else:
                assert title == ""

        for a in visible:
            col = _panel_cell(a)[1]
            right_texts = _strip_texts(a, "right")
            if col == 2:  # last column
                assert len(right_texts) == 1
                assert right_texts[0][0] in {"0", "1"}
            else:
                assert len(right_texts) == 0
    finally:
        plt.close(fig)


def test_facet_grid_scales_fixed_shares_all():
    """``scales="fixed"`` (default): every panel shares xlim and ylim."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid("am ~ cyl")
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        xlims = {tuple(a.get_xlim()) for a in visible}
        ylims = {tuple(a.get_ylim()) for a in visible}
        assert len(xlims) == 1
        assert len(ylims) == 1
    finally:
        plt.close(fig)


def test_facet_grid_scales_free_x_shares_within_column():
    """``scales="free_x"``: x varies between columns, shared within."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + facet_grid("am ~ cyl", scales="free_x")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        by_col: dict[int, set] = {}
        for a in visible:
            col = a.get_subplotspec().colspan.start
            by_col.setdefault(col, set()).add(tuple(round(v, 6) for v in a.get_xlim()))
        for col_xlims in by_col.values():
            assert len(col_xlims) == 1
        all_xlims = {next(iter(s)) for s in by_col.values()}
        assert len(all_xlims) >= 2

        ylims = {tuple(round(v, 6) for v in a.get_ylim()) for a in visible}
        assert len(ylims) == 1
    finally:
        plt.close(fig)


def test_facet_grid_scales_free_y_shares_within_row():
    """``scales="free_y"``: y varies between rows, shared within."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + facet_grid("am ~ cyl", scales="free_y")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        by_row: dict[int, set] = {}
        for a in visible:
            row = a.get_subplotspec().rowspan.start
            by_row.setdefault(row, set()).add(tuple(round(v, 6) for v in a.get_ylim()))
        for row_ylims in by_row.values():
            assert len(row_ylims) == 1

        xlims = {tuple(round(v, 6) for v in a.get_xlim()) for a in visible}
        assert len(xlims) == 1
    finally:
        plt.close(fig)


def test_facet_grid_per_panel_stat_fit():
    """Stat (e.g. lm smooth) fits per facet cell, not pooled."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + geom_smooth(method="lm")
        + facet_grid("vs ~ am")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 4
        for a in visible:
            assert len(a.lines) == 1
            assert len(a.collections) == 2  # scatter + ribbon
        slopes = []
        for a in visible:
            xy = a.lines[0].get_xydata()
            if len(xy) >= 2:
                slopes.append((xy[-1, 1] - xy[0, 1]) / (xy[-1, 0] - xy[0, 0]))
        assert len({round(s, 3) for s in slopes}) >= 2
    finally:
        plt.close(fig)


def test_facet_grid_multi_var_rows():
    """`facet_grid(rows=["am", "vs"], cols="cyl")` — two-var row grouping."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + facet_grid(rows=["am", "vs"], cols="cyl")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        combos = mtcars.select(["am", "vs"]).unique()
        n_row = len(combos)
        assert len(visible) == n_row * 3
    finally:
        plt.close(fig)


def test_facet_grid_formula_and_kwargs_conflict_errors():
    """The formula is R's positional ``rows``: given twice, as R's "formal
    argument matched by multiple actual arguments"."""
    with pytest.raises(TypeError, match="multiple values for argument 'rows'"):
        facet_grid("am ~ cyl", rows="am")


def test_facet_grid_bad_formula_errors():
    """A specification that does not parse is a parse error, as R's
    ``parse_expr``."""
    from hea.formula import ParseError

    with pytest.raises(ParseError):
        facet_grid("am cyl")


def test_facet_grid_without_facets_is_one_panel():
    """``facet_grid(. ~ .)``, as ``facet_grid()``: one panel, no strips."""
    from hea.ggplot.build import build

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + facet_grid(". ~ .")
    lay = build(p).layout
    assert lay.select("PANEL", "ROW", "COL").rows() == [(1, 1, 1)]


def test_facet_grid_unknown_scales_value_errors():
    """``arg_match0(scales %||% "fixed", ...)``: R's message."""
    with pytest.raises(ValueError) as e:
        facet_grid("am ~ cyl", scales="weird")
    assert str(e.value) == (
        '`scales %||% "fixed"` must be one of "fixed", "free_x", "free_y", or '
        '"free", not "weird".'
    )


def test_facet_grid_with_enum_facet_var():
    """Regression: factor()/Enum-typed facet variables don't break the join."""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "g": pl.Series(["a", "a", "a", "b", "b", "b"], dtype=pl.Enum(["a", "b"])),
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + facet_grid("~ g")
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 2
        assert {_strip(a) for a in visible} == {"a", "b"}
    finally:
        plt.close(fig)


def test_geom_rect_two_rectangles():
    """`geom_rect` with two non-overlapping rectangles."""
    df = pl.DataFrame(
        {
            "xmin": [0.0, 2.0],
            "xmax": [1.0, 3.0],
            "ymin": [0.0, 2.0],
            "ymax": [1.0, 3.0],
        }
    )
    p = ggplot(df) + geom_rect(
        aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
        fill="red",
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 1
        coll = ax.collections[0]
        assert len(coll.get_paths()) == 2
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        assert xlim[0] <= 0.0 and xlim[1] >= 3.0
        assert ylim[0] <= 0.0 and ylim[1] >= 3.0
    finally:
        plt.close(fig)


def test_geom_rect_per_row_fills():
    """Distinct fill column → per-row colours."""
    df = pl.DataFrame(
        {
            "xmin": [0.0, 2.0],
            "xmax": [1.0, 3.0],
            "ymin": [0.0, 0.0],
            "ymax": [1.0, 1.0],
            "fill": ["#ff0000", "#00ff00"],
        }
    )
    p = (
        ggplot(df)
        + geom_rect(
            aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax", fill="fill"),
        )
        + scale_fill_identity()
    )
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        facecolors = coll.get_facecolors()
        assert len(facecolors) == 2
        assert facecolors[0][0] > 0.9 and facecolors[0][1] < 0.1
        assert facecolors[1][1] > 0.9 and facecolors[1][0] < 0.1
    finally:
        plt.close(fig)


def test_geom_tile_centres_with_default_unit_size():
    """Tiles centred on (x,y) with default 1×1 size span [x-0.5, x+0.5]."""
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 0.0]})
    p = ggplot(df) + geom_tile(aes(x="x", y="y"), fill="red")
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        assert len(coll.get_paths()) == 2
        verts = coll.get_paths()[0].vertices
        import numpy as np

        assert np.isclose(verts[:, 0].min(), -0.5)
        assert np.isclose(verts[:, 0].max(), 0.5)
    finally:
        plt.close(fig)


def test_geom_tile_with_explicit_width_height():
    """`width`/`height` aesthetics override the unit default."""
    df = pl.DataFrame({"x": [0.0], "y": [0.0], "width": [4.0], "height": [2.0]})
    p = ggplot(df) + geom_tile(
        aes(x="x", y="y", width="width", height="height"), fill="red"
    )
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        verts = coll.get_paths()[0].vertices
        import numpy as np

        assert np.isclose(verts[:, 0].min(), -2.0)
        assert np.isclose(verts[:, 0].max(), 2.0)
        assert np.isclose(verts[:, 1].min(), -1.0)
        assert np.isclose(verts[:, 1].max(), 1.0)
    finally:
        plt.close(fig)


def test_geom_raster_uses_imshow_on_regular_grid():
    """A regular x/y grid renders via ax.imshow rather than per-cell patches."""
    import numpy as np

    xs, ys = np.meshgrid(range(4), range(3))
    df = pl.DataFrame(
        {
            "x": xs.ravel(),
            "y": ys.ravel(),
            "fill": ["#" + format(i * 100, "06x") for i in range(12)],
        }
    )
    p = ggplot(df) + geom_raster(aes(x="x", y="y", fill="fill")) + scale_fill_identity()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.images) == 1
        ext = ax.images[0].get_extent()
        assert np.isclose(ext[0], -0.5) and np.isclose(ext[1], 3.5)
        assert np.isclose(ext[2], -0.5) and np.isclose(ext[3], 2.5)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("coord", "name"),
    [("coord_polar", "coord_polar"), ("coord_transform", "coord_transform")],
)
def test_geom_raster_on_a_non_linear_coord_draws_rects(coord, name):
    """``GeomRaster$draw_panel`` on a non-linear coord: ggplot2's message
    (R 4.6.0, ggplot2 4.0.3), then each cell a four-corner polygon
    (GeomRect's non-linear branch) filled and edged in its fill, 0.3
    wide."""
    import numpy as np

    import hea.ggplot as g
    from hea._rmessage import handling_messages
    from hea.ggplot._util import border_gp
    from hea.ggplot.build import build

    xs, ys = np.meshgrid([1.0, 2.0, 3.0], [1.0, 2.0])
    df = pl.DataFrame(
        {"x": xs.ravel(), "y": ys.ravel(), "z": [1.0, 4.0, 2.0, 8.0, 5.0, 7.0]}
    )
    extra = g.coord_polar() if coord == "coord_polar" else g.coord_transform(y="sqrt")
    p = ggplot(df, aes("x", "y", fill="z")) + geom_raster() + extra
    said = []
    with handling_messages(said.append):
        fig = p.draw()
    try:
        assert said == [
            (
                f"`geom_raster()` only works with linear coordinate systems, not "
                f"`{name}()`.\nℹ Falling back to drawing as `geom_rect()`.\n"
            )
        ]
        ax = fig.axes[0]
        assert not ax.images
        (coll,) = ax.collections
        assert len(coll.get_paths()) == 6
        fills = build(p).data[0]["fill"].to_list()
        want = [matplotlib.colors.to_rgba(f) for f in fills]
        assert [tuple(c) for c in coll.get_facecolors()] == want
        assert [tuple(c) for c in coll.get_edgecolors()] == want
        _, widths, _ = border_gp(fills, [0.3] * 6, [1] * 6, "butt")
        assert list(coll.get_linewidths()) == list(widths)
    finally:
        plt.close(fig)


def test_geom_raster_irregular_grid_warns_and_draws_image():
    """An uneven grid draws the raster at the smallest gap, with ggplot2's
    warning (``GeomRaster$setup_data``); the image spans the cells."""
    df = pl.DataFrame(
        {
            "x": [0.0, 1.0, 3.0],  # gap at x=2 → not uniform
            "y": [0.0, 0.0, 0.0],
            "fill": ["#ff0000", "#00ff00", "#0000ff"],
        }
    )
    p = ggplot(df) + geom_raster(aes(x="x", y="y", fill="fill")) + scale_fill_identity()
    with pytest.warns(
        UserWarning,
        match=r"^Raster pixels are placed at uneven horizontal intervals and will "
        r"be shifted\nℹ Consider using `geom_tile\(\)` instead\.$",
    ):
        fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.images) == 1
        assert ax.images[0].get_extent() == [-0.5, 3.5, -0.5, 0.5]
        assert ax.images[0].get_array().shape[:2] == (1, 4)
    finally:
        plt.close(fig)


def test_geom_polygon_basic_triangle():
    """Three-vertex polygon renders as one closed shape."""
    df = pl.DataFrame({"x": [0.0, 1.0, 0.5], "y": [0.0, 0.0, 1.0]})
    p = ggplot(df) + geom_polygon(aes(x="x", y="y"), fill="blue")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 1
        coll = ax.collections[0]
        assert len(coll.get_paths()) == 1
        verts = coll.get_paths()[0].vertices
        import numpy as np

        assert verts.shape[0] == 4
        assert np.allclose(verts[0], verts[-1])
    finally:
        plt.close(fig)


def test_geom_polygon_multi_group():
    """Two groups → two distinct polygons in one collection."""
    df = pl.DataFrame(
        {
            "x": [0.0, 1.0, 0.5, 3.0, 4.0, 3.5],
            "y": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            "group": [1, 1, 1, 2, 2, 2],
        }
    )
    p = ggplot(df) + geom_polygon(aes(x="x", y="y", group="group"), fill="green")
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        assert len(coll.get_paths()) == 2
    finally:
        plt.close(fig)


def test_geom_polygon_draws_runs_of_two_vertices():
    """grid's ``L_polygon`` draws every finite run of two or more vertices,
    so a 2-vertex group is a degenerate polygon (its border a line)."""
    df = pl.DataFrame(
        {
            "x": [0.0, 1.0, 3.0, 4.0, 3.5],  # group 1: 2 vertices, group 2: 3 vertices
            "y": [0.0, 0.0, 0.0, 0.0, 1.0],
            "group": [1, 1, 2, 2, 2],
        }
    )
    p = ggplot(df) + geom_polygon(aes(x="x", y="y", group="group"), fill="red")
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        assert [len(path.vertices) for path in coll.get_paths()] == [3, 4]
    finally:
        plt.close(fig)


def _polygon_colls(ax):
    """The polygon collections (GeomPolygon's draw) of ``ax``: points are
    PathCollections too, drawn about data offsets in an identity
    transform."""
    from matplotlib.collections import PathCollection
    from matplotlib.transforms import IdentityTransform

    return [
        c
        for c in ax.collections
        if isinstance(c, PathCollection)
        and not isinstance(c.get_transform(), IdentityTransform)
    ]


def _df_xy_range():
    return pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [5.0, 6.0, 7.0],
            "ymin": [4.5, 5.5, 6.5],
            "ymax": [5.5, 6.5, 7.5],
        }
    )


def test_geom_linerange_three_lines_no_caps():
    """`geom_linerange` produces a single vertical-lines collection, no caps."""
    df = _df_xy_range()
    p = ggplot(df) + geom_linerange(aes(x="x", ymin="ymin", ymax="ymax"))
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 1
        segs = ax.collections[0].get_segments()
        assert len(segs) == 3
    finally:
        plt.close(fig)


def test_geom_errorbar_main_line_plus_two_caps():
    """``GeomErrorbar$draw_panel``: each bar one path of eight points broken
    twice by NA, the top cap, the bar from ymax to ymin, the bottom cap."""
    df = _df_xy_range()
    p = ggplot(df) + geom_errorbar(aes(x="x", ymin="ymin", ymax="ymax"))
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 3
        np.testing.assert_allclose(
            ax.lines[0].get_xydata(),
            [
                [0.55, 5.5],
                [1.45, 5.5],
                [np.nan, np.nan],
                [1, 5.5],
                [1, 4.5],
                [np.nan, np.nan],
                [0.55, 4.5],
                [1.45, 4.5],
            ],
        )
    finally:
        plt.close(fig)


def test_geom_errorbar_width_controls_cap_span():
    """`width=` controls the horizontal span of the caps (the top caps are
    drawn first, as ggplot2's path runs: top cap, bar, bottom cap)."""
    df = _df_xy_range()
    p = ggplot(df) + geom_errorbar(aes(x="x", ymin="ymin", ymax="ymax"), width=0.2)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        xy = ax.lines[0].get_xydata()
        assert np.isclose(xy[1, 0] - xy[0, 0], 0.2)
    finally:
        plt.close(fig)


def test_geom_errorbarh_horizontal_form():
    """``geom_errorbarh()``, deprecated in ggplot2 4.0.0 (R's warning), is
    ``geom_errorbar(orientation = "y")``: the bar horizontal, the caps
    vertical."""
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "xmin": [1.0, 2.0, 3.0],
            "xmax": [2.0, 3.0, 4.0],
        }
    )
    from hea.ggplot import _util

    msg = (
        "`geom_errorbarh()` was deprecated in ggplot2 4.0.0.\n"
        "ℹ Please use the `orientation` argument of `geom_errorbar()` instead."
    )
    _util._DEPRECATIONS_SHOWN.discard(msg)
    with pytest.warns(UserWarning) as rec:
        layer = geom_errorbarh(aes(y="y", xmin="xmin", xmax="xmax"))
    assert [str(w.message) for w in rec] == [msg]
    assert type(layer.geom).__name__ == "GeomErrorbar"
    p = ggplot(df) + layer
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 3
        xy = ax.lines[0].get_xydata()
        # the caps vertical at xmax and xmin, the bar horizontal at y
        assert xy[0, 0] == xy[1, 0] == 2.0 and xy[6, 0] == xy[7, 0] == 1.0
        assert xy[3, 1] == xy[4, 1] == 1.0
    finally:
        plt.close(fig)


def test_geom_pointrange_line_plus_point():
    """`geom_pointrange` = linerange + scatter point at (x, y)."""
    df = _df_xy_range()
    p = ggplot(df) + geom_pointrange(aes(x="x", y="y", ymin="ymin", ymax="ymax"))
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 2
        scat = ax.collections[1]
        assert len(scat.get_offsets()) == 3
    finally:
        plt.close(fig)


def test_geom_crossbar_box_plus_median():
    """``GeomCrossbar$draw_panel``: the boxes as GeomPolygon draws them,
    then the middle lines 2.5 times as wide (``fatten``)."""
    from matplotlib.collections import LineCollection

    df = _df_xy_range()
    p = ggplot(df) + geom_crossbar(aes(x="x", y="y", ymin="ymin", ymax="ymax"))
    fig = p.draw()
    try:
        ax = fig.axes[0]
        (boxes,) = _polygon_colls(ax)
        (middles,) = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert len(boxes.get_paths()) == len(middles.get_segments()) == 3
        assert np.isclose(middles.get_linewidth()[0], boxes.get_linewidth()[0] * 2.5)
    finally:
        plt.close(fig)


def test_errorbar_family_draws_each_row_in_its_own_colour():
    """The bars, ranges, crossbars and boxes keep each row's mapped colour,
    as R's grobs do (``#F8766D``, ``#00BFC4`` for two groups)."""
    import matplotlib.colors as mcolors

    df = pl.DataFrame(
        {"x": [1.0, 2.0], "y": [2.0, 3.0], "lo": [1.0, 2.0], "hi": [3.0, 4.0]}
    ).with_columns(g=pl.Series(["a", "b"]))
    want = ["#f8766d", "#00bfc4"]
    for geom in (geom_errorbar, geom_linerange, geom_crossbar, geom_pointrange):
        p = ggplot(df, aes("x", "y", ymin="lo", ymax="hi", colour="g")) + geom()
        fig = p.draw()
        try:
            ax = fig.axes[0]
            if geom is geom_errorbar:
                got = [mcolors.to_hex(line.get_color()) for line in ax.lines]
            elif geom is geom_crossbar:
                (boxes,) = _polygon_colls(ax)
                got = [mcolors.to_hex(c) for c in boxes.get_edgecolor()]
            else:
                got = [mcolors.to_hex(c) for c in ax.collections[0].get_color()]
            assert got == want, geom.__name__
        finally:
            plt.close(fig)


def test_geom_pointrange_point_is_size_times_fatten():
    """``GeomPointrange$draw_panel`` draws GeomPoint at ``size * fatten``
    (4): ``size = 0.5`` is a ``geom_point`` of size 2 with the pointrange's
    default stroke, 1."""
    df = _df_xy_range()
    fig = (
        ggplot(df, aes("x", "y", ymin="ymin", ymax="ymax"))
        + geom_pointrange(size=0.5)
        + geom_point(size=2, stroke=1)
    ).draw()
    try:
        ax = fig.axes[0]
        sizes = [c.get_sizes() for c in ax.collections if len(c.get_offsets()) == 3]
        np.testing.assert_allclose(sizes[-2], sizes[-1])
    finally:
        plt.close(fig)


def test_geom_crossbar_middle_and_box_gp():
    """``box.colour`` and ``middle.linewidth``: R's grobs, a red box of
    lwd 0.5 · .pt and a black middle of 2 · .pt."""
    import matplotlib.colors as mcolors
    from matplotlib.collections import LineCollection

    from hea.ggplot._util import linewidth_points

    df = pl.DataFrame({"x": [1.0], "y": [2.0], "lo": [1.0], "hi": [3.0]})
    p = ggplot(df, aes("x", "y", ymin="lo", ymax="hi")) + geom_crossbar(
        box_colour="red", middle_linewidth=2
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        (box,) = _polygon_colls(ax)
        (middle,) = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert mcolors.to_hex(box.get_edgecolor()[0]) == "#ff0000"
        assert np.isclose(box.get_linewidth()[0], linewidth_points(0.5))
        assert mcolors.to_hex(middle.get_color()[0]) == "#000000"
        assert np.isclose(middle.get_linewidth()[0], linewidth_points(2))
    finally:
        plt.close(fig)


def test_fatten_is_deprecated():
    """ggplot2 4.0.0 deprecates ``fatten``; R's messages."""
    from hea.ggplot import _util

    df = _df_xy_range()
    cases = [
        (
            geom_pointrange(aes("x", "y", ymin="ymin", ymax="ymax"), fatten=2),
            (
                "The `fatten` argument of `geom_pointrange()` is deprecated as of "
                "ggplot2 4.0.0.\nℹ Please use the `size` aesthetic instead."
            ),
        ),
        (
            geom_crossbar(aes("x", "y", ymin="ymin", ymax="ymax"), fatten=2),
            (
                "The `fatten` argument of `geom_crossbar()` is deprecated as of "
                "ggplot2 4.0.0.\nℹ Please use the `middle.linewidth` argument instead."
            ),
        ),
        (
            geom_boxplot(aes("factor(x)", "y"), fatten=3),
            (
                "The `fatten` argument of `geom_boxplot()` is deprecated as of "
                "ggplot2 4.0.0.\nℹ Please use the `median.linewidth` argument instead."
            ),
        ),
    ]
    for layer, msg in cases:
        _util._DEPRECATIONS_SHOWN.discard(msg)
        with pytest.warns(UserWarning) as rec:
            fig = (ggplot(df) + layer).draw()
        plt.close(fig)
        assert [str(w.message) for w in rec] == [msg]


def test_geom_boxplot_staples_notch_and_no_outliers():
    """``staplewidth`` adds the staples, ``notch`` the 11-point notched box,
    ``outliers = FALSE`` leaves the outliers out."""
    from matplotlib.collections import LineCollection

    df = pl.DataFrame({"x": ["a"] * 21, "y": [float(v) for v in range(20)] + [100.0]})
    base = ggplot(df, aes("x", "y"))
    fig = (base + geom_boxplot()).draw()
    try:
        ax = fig.axes[0]
        segs = [c for c in ax.collections if isinstance(c, LineCollection)]
        # the whiskers, then the median
        assert [len(c.get_segments()) for c in segs] == [2, 1]
        assert len(ax.collections) == 4
    finally:
        plt.close(fig)
    fig = (base + geom_boxplot(staplewidth=0.5, notch=True, outliers=False)).draw()
    try:
        ax = fig.axes[0]
        segs = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert [len(c.get_segments()) for c in segs] == [2, 2, 1]
        (staples, _, _) = segs
        lengths = [abs(s[1, 0] - s[0, 0]) for s in staples.get_segments()]
        # StatBoxplot's boxes 0.75 wide, the staples half that
        np.testing.assert_allclose(lengths, [0.375, 0.375])
        (box,) = _polygon_colls(ax)
        assert len(box.get_paths()[0].vertices) == 12
        assert len(ax.collections) == 4
    finally:
        plt.close(fig)


def test_geom_segment_three_segments():
    """`geom_segment` packs all rows into a single LineCollection."""
    df = pl.DataFrame(
        {
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
            "xend": [1.0, 2.0, 3.0],
            "yend": [1.0, 1.0, 1.0],
        }
    )
    p = ggplot(df) + geom_segment(aes(x="x", y="y", xend="xend", yend="yend"))
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 1
        segs = ax.collections[0].get_segments()
        assert len(segs) == 3
        import numpy as np

        assert np.allclose(segs[0], [[0.0, 0.0], [1.0, 1.0]])
    finally:
        plt.close(fig)


def test_geom_segment_per_row_colours():
    """Mapping ``colour=`` to a discrete column produces per-row colours."""
    df = pl.DataFrame(
        {
            "x": [0.0, 1.0],
            "y": [0.0, 0.0],
            "xend": [1.0, 2.0],
            "yend": [1.0, 1.0],
            "g": ["a", "b"],
        }
    )
    p = (
        ggplot(df)
        + geom_segment(aes(x="x", y="y", xend="xend", yend="yend", colour="g"))
        + scale_color_manual(values=["#ff0000", "#00ff00"])
    )
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        colours = coll.get_colors()
        assert len(colours) == 2
        import numpy as np

        assert not np.allclose(colours[0], colours[1])
    finally:
        plt.close(fig)


def _drawn_curves(p):
    """The curves of the plot's GridCurves artist as drawn, in data
    coordinates."""
    from hea.ggplot.geoms._curvegrob import GridCurves

    fig = p.draw()
    try:
        fig.canvas.draw()
        ax = fig.axes[0]
        (artist,) = [a for a in ax.get_children() if isinstance(a, GridCurves)]
        inv = ax.transData.inverted()
        return [inv.transform(pts) for _, pts in artist.lines]
    finally:
        plt.close(fig)


def test_geom_curve_is_grids_curve_grob():
    """GeomCurve draws grid's ``curveGrob``: an X-spline per row from
    ``(x, y)`` to ``(xend, yend)``, bending right for a positive
    ``curvature``, which is a parameter (no ``curvature`` column), as
    ggplot2 4.0.3 has it."""
    import numpy as np

    from hea.ggplot.build import build

    df = pl.DataFrame(
        {"x": [0.0, 1.0], "y": [0.0, 0.0], "xend": [1.0, 2.0], "yend": [1.0, 1.0]}
    )
    p = ggplot(df) + geom_curve(aes(x="x", y="y", xend="xend", yend="yend"))
    assert "curvature" not in build(p).data[0].columns
    curves = _drawn_curves(p)
    assert len(curves) == 2
    for pts, (x0, x1) in zip(curves, [(0.0, 1.0), (1.0, 2.0)]):
        assert len(pts) > 20
        assert pts[0] == pytest.approx([x0, 0.0], abs=1e-9)
        assert pts[-1] == pytest.approx([x1, 1.0], abs=1e-9)
        # right of the way from start to end: below the chord
        inner = pts[1:-1]
        assert np.all(inner[:, 1] < inner[:, 0] - x0 + 1e-12)


def _drawn_heads(p):
    """The arrow heads of the plot's GridArrows artist as drawn, their
    vertices in data coordinates."""
    from hea.ggplot.geoms._curvegrob import GridArrows

    fig = p.draw()
    try:
        fig.canvas.draw()
        ax = fig.axes[0]
        (artist,) = [a for a in ax.get_children() if isinstance(a, GridArrows)]
        inv = ax.transData.inverted()
        return [(i, inv.transform(v), kind) for i, v, kind in artist.heads]
    finally:
        plt.close(fig)


def test_arrow_heads_sit_on_the_line_ends():
    """grid's ``calcArrow``: a head's tip is the line's end, a "first"
    head at the start; ``type = "closed"`` heads are polygons; a path
    broken by a missing value has a head only where the line starts and
    ends (grid.c ``gridLines``)."""
    from hea.ggplot import arrow, geom_path

    d = pl.DataFrame(
        {"x": [1.0, 2.0], "y": [1.0, 3.0], "xend": [2.0, 3.0], "yend": [2.0, 1.0]}
    )
    heads = _drawn_heads(
        ggplot(d, aes("x", "y", xend="xend", yend="yend"))
        + geom_segment(arrow=arrow(ends=["last", "first"], type="closed"))
    )
    assert [(i, kind) for i, _, kind in heads] == [(0, 2), (1, 2)]
    assert heads[0][1][1] == pytest.approx([2.0, 2.0])
    assert heads[1][1][1] == pytest.approx([2.0, 3.0])
    broken = pl.DataFrame({"x": [1.0, 2, 3, 4, 5], "y": [1.0, 2, None, 4, 5]})
    heads = _drawn_heads(
        ggplot(broken, aes("x", "y")) + geom_path(arrow=arrow(ends="both"))
    )
    assert [kind for *_, kind in heads] == [1, 1]
    assert heads[0][1][1] == pytest.approx([1.0, 1.0])
    assert heads[1][1][1] == pytest.approx([5.0, 5.0])
    # a geom given by name takes the layer's arrow (stat_ecdf's step)
    from hea.ggplot import stat_ecdf

    heads = _drawn_heads(ggplot(broken, aes("x")) + stat_ecdf(arrow=arrow()))
    assert [kind for *_, kind in heads] == [1]


def test_arrow_and_unit_errors_are_grids():
    """grid's ``arrow()`` and ``unit()`` checks."""
    from hea.ggplot import arrow, unit

    with pytest.raises(ValueError, match=r"^invalid 'ends' or 'type' argument$"):
        arrow(ends="up")
    with pytest.raises(ValueError, match=r"^invalid 'ends' or 'type' argument$"):
        arrow(type="dashed")
    with pytest.raises(TypeError, match=r"^'length' must be a 'unit' object$"):
        arrow(length=0.1)
    with pytest.raises(ValueError, match=r"^Invalid unit$"):
        unit(1, "furlong")
    with pytest.raises(ValueError, match=r"^'x' and 'units' must have length > 0$"):
        unit([], "cm")
    assert unit([1, 2], "pt").units == ("points", "points")
    nan, inf = float("nan"), float("inf")
    v = unit([0.1 + 0.2, 123456.7, 1e-20, None, nan, inf, -0.0], "cm")
    assert repr(v) == "0.3cm, 123456.7cm, 1e-20cm, NAcm, NaNcm, Infcm, 0cm"
    assert repr(unit([1, 2], ["in", "npc"])) == "1inches, 2npc"
    with pytest.warns(RuntimeWarning, match=r"^NAs introduced by coercion$"):
        assert repr(unit("a", "cm")) == "NAcm"
    assert unit(2.54, "cm").inches(0) == pytest.approx(1.0)


def test_geom_curve_curvature_angle_and_ncp_are_parameters():
    """``curvature``, ``angle`` and ``ncp`` go to the grob: more curvature
    bends further, a negative one bends left, 0 is a straight line."""
    import numpy as np

    df = pl.DataFrame({"x": [0.0], "y": [0.0], "xend": [1.0], "yend": [1.0]})

    def bend(**kw):
        (pts,) = _drawn_curves(
            ggplot(df) + geom_curve(aes(x="x", y="y", xend="xend", yend="yend"), **kw)
        )
        return pts, np.max(np.abs(pts[:, 1] - pts[:, 0]))

    _, half = bend()
    _, more = bend(curvature=0.8)
    assert more > half > 0
    left, _ = bend(curvature=-0.5)
    assert np.all(left[1:-1, 1] > left[1:-1, 0])
    straight, flat = bend(curvature=0)
    assert len(straight) == 2 and flat == pytest.approx(0, abs=1e-9)
    _, sharp = bend(angle=30, ncp=10)
    assert sharp != pytest.approx(half)


def _summary_test_df():
    return pl.DataFrame(
        {
            "x": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "y": [10.0, 12.0, 11.0, 15.0, 16.0, 14.0, 20.0, 22.0, 21.0],
        }
    )


def test_stat_summary_default_is_mean_se_pointrange():
    """Default ``stat_summary()`` = mean ± 1 SE rendered as pointrange."""
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == 2
        offsets = ax.collections[1].get_offsets()
        import numpy as np

        np.testing.assert_array_almost_equal(
            sorted(offsets.tolist()), [[1.0, 11.0], [2.0, 15.0], [3.0, 21.0]]
        )
    finally:
        plt.close(fig)


def test_stat_summary_mean_cl_normal_errorbar():
    """``fun_data='mean_cl_normal'`` produces normal-CI bounds; geom='errorbar'
    renders the line + caps."""
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(
        fun_data="mean_cl_normal", geom="errorbar"
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 3
        assert all(len(line.get_xydata()) == 8 for line in ax.lines)
    finally:
        plt.close(fig)


def test_stat_summary_componentwise_min_max_median():
    """Componentwise ``fun=median, fun_min=min, fun_max=max`` works."""
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(
        fun="median", fun_min="min", fun_max="max"
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        offsets = ax.collections[1].get_offsets()
        import numpy as np

        np.testing.assert_array_almost_equal(
            sorted(offsets.tolist()), [[1.0, 11.0], [2.0, 15.0], [3.0, 21.0]]
        )
        segs = ax.collections[0].get_segments()
        segs_sorted = sorted(segs, key=lambda s: s[0][0])
        import numpy as np

        np.testing.assert_array_almost_equal(segs_sorted[0], [[1.0, 10.0], [1.0, 12.0]])
        import numpy as np

        np.testing.assert_array_almost_equal(segs_sorted[1], [[2.0, 14.0], [2.0, 16.0]])
        import numpy as np

        np.testing.assert_array_almost_equal(segs_sorted[2], [[3.0, 20.0], [3.0, 22.0]])
    finally:
        plt.close(fig)


def test_stat_summary_median_hilow():
    """``fun_data='median_hilow'`` matches numpy quantiles at conf=0.95."""
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(fun_data="median_hilow")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        offsets = ax.collections[1].get_offsets()
        for x_val, expected_med in [(1, 11.0), (2, 15.0), (3, 21.0)]:
            row = next(o for o in offsets if abs(o[0] - x_val) < 1e-9)
            assert abs(row[1] - expected_med) < 1e-9
    finally:
        plt.close(fig)


def test_stat_summary_bootstrap_with_seed_is_deterministic():
    """Bootstrap CI with explicit seed is reproducible across runs."""
    import numpy as np

    df = _summary_test_df()
    p1 = ggplot(df, aes("x", "y")) + stat_summary(
        fun_data="mean_cl_boot", fun_args={"seed": 7}
    )
    p2 = ggplot(df, aes("x", "y")) + stat_summary(
        fun_data="mean_cl_boot", fun_args={"seed": 7}
    )
    fig1 = p1.draw()
    fig2 = p2.draw()
    try:
        seg1 = fig1.axes[0].collections[0].get_segments()
        seg2 = fig2.axes[0].collections[0].get_segments()
        for s1, s2 in zip(seg1, seg2):
            import numpy as np
        np.testing.assert_array_almost_equal(s1, s2)
    finally:
        plt.close(fig1)
        plt.close(fig2)


def test_stat_summary_unknown_fun_data_errors():
    """``make_summary_fun`` resolves ``fun.data`` in ``setup_params`` by
    ``match.fun``, so an unknown name is ``get()``'s error, not caught as
    a failed computation."""
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(fun_data="bogus_summary")
    with pytest.raises(
        ValueError, match="object 'bogus_summary' of mode 'function' was not found"
    ):
        p.draw()


def test_stat_summary_unknown_geom_errors():
    with pytest.raises(ValueError) as e:
        stat_summary(geom="weirdo")
    assert str(e.value) == 'Can\'t find geom called "weirdo".'


@pytest.mark.parametrize(
    "geom_name",
    [
        "line",
        "path",
        "step",  # path-family (need y only)
        "area",
        "ribbon",  # ribbon-family (need ymin/ymax)
        "smooth",  # ribbon + path combo
    ],
)
def test_stat_summary_geom_registry_covers_path_and_ribbon_family(geom_name):
    """ggplot2 parity: stat_summary should accept the path-family and
    ribbon-family geoms in addition to the interval geoms it shipped with.
    """
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(geom=geom_name, fun="mean", group=1)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = p.draw()
    try:
        ax = fig.axes[0]
        drawn = len(ax.lines) + len(ax.collections) + len(ax.patches)
        assert (drawn == 0) == (geom_name == "ribbon")
    finally:
        plt.close(fig)
    # ``fun`` alone leaves ymin and ymax NA: GeomRibbon's draw drops those
    # rows and draws nothing, and GeomSmooth's ribbon, drawn directly,
    # finds no complete run (R's warnings, from ggplot_gtable).
    assert [str(w.message) for w in rec] == {
        "ribbon": [
            (
                "Removed 3 rows containing missing values or values outside "
                "the scale range (`geom_ribbon()`)."
            )
        ],
        "smooth": ["no non-missing arguments to max; returning -Inf"],
    }.get(geom_name, [])


def test_stat_summary_line_replaces_two_layer_means_recipe():
    """``stat_summary(geom="line", fun="mean")`` — the one-call form
    that matches dplyr/ggplot2 for an over-points-mean line."""
    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(geom="line", fun="mean", group=1)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        lines = ax.lines
        assert len(lines) == 1
        xs, ys = lines[0].get_data()
        import numpy as np

        np.testing.assert_array_almost_equal(xs, [1, 2, 3])
        import numpy as np

        np.testing.assert_array_almost_equal(ys, [11.0, 15.0, 21.0])
    finally:
        plt.close(fig)


def test_stat_summary_auto_orientation_picks_y_for_discrete_y():
    """When y is discrete (enum/categorical/utf8) and x isn't, the stat
    transposes — groups by y, summarizes x, and emits ``(y, x, xmin,
    xmax)``. Matches ggplot2's ``orientation="auto"``."""
    df = pl.DataFrame(
        {
            "x": [10.0, 12.0, 11.0, 20.0, 22.0, 21.0],
            "y": pl.Series(["a", "a", "a", "b", "b", "b"], dtype=pl.Enum(["a", "b"])),
        }
    )
    p = ggplot(df, aes("x", "y")) + stat_summary(geom="line", fun="mean", group=1)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        xs, _ys = ax.lines[0].get_data()
        import numpy as np

        np.testing.assert_array_almost_equal(xs, [11.0, 21.0])
    finally:
        plt.close(fig)


def test_stat_summary_explicit_orientation_overrides_auto():
    """``orientation="x"`` summarises the discrete y's positions by x; the
    discrete y still forms the groups (``group=1`` is set after the stat).
    ggplot2 4.0.3's ``layer_data()``: x 1, 2, 1, 2; y 1, 1, 2, 2."""
    from hea.ggplot.build import build

    df = pl.DataFrame(
        {
            "x": [1, 1, 2, 2],
            "y": pl.Series(["a", "b", "a", "b"], dtype=pl.Enum(["a", "b"])),
        }
    )
    p = ggplot(df, aes("x", "y")) + stat_summary(
        geom="line", fun="mean", orientation="x", group=1
    )
    out = build(p).data[0]
    assert out["x"].to_list() == [1.0, 2.0, 1.0, 2.0]
    assert out["y"].to_list() == [1.0, 1.0, 2.0, 2.0]


def test_stat_summary_takes_any_orientation():
    """StatSummary never checks ``orientation``: ``has_flipped_aes`` reads
    any value but "y" as unflipped, so "bogus" summarises along x, as
    R's ``stat_summary(orientation = "bogus")`` does (mean_se of each x,
    with its message)."""
    import numpy as np

    from hea._rmessage import handling_messages
    from hea.ggplot.build import build

    df = pl.DataFrame(
        {
            "x": [1.0, 1, 1, 2, 2, 2, 3, 3, 3],
            "y": [10.0, 12, 11, 15, 16, 14, 20, 22, 21],
        }
    )
    msgs = []
    with handling_messages(msgs.append):
        out = build(ggplot(df, aes("x", "y")) + stat_summary(orientation="bogus"))
    assert msgs == ["No summary function supplied, defaulting to `mean_se()`\n"]
    d = out.data[0]
    assert d["flipped_aes"].to_list() == [False] * 3
    np.testing.assert_allclose(d["y"].to_numpy(), [11.0, 15.0, 21.0])
    np.testing.assert_allclose(
        d["ymin"].to_numpy(), [10.42265, 14.42265, 20.42265], atol=5e-6
    )


def test_stat_summary_accepts_a_geom_instance_directly():
    """ggplot2 also accepts a built Geom — ``geom=`` doesn't have to be
    a string. Existing behavior, just protected by a parity test."""
    from hea.ggplot.geoms.path import GeomLine

    df = _summary_test_df()
    p = ggplot(df, aes("x", "y")) + stat_summary(geom=GeomLine(), fun="mean", group=1)
    fig = p.draw()
    try:
        assert len(fig.axes[0].lines) == 1
    finally:
        plt.close(fig)


def test_stat_qq_against_normal_quantiles():
    """`stat_qq()` produces sorted (theoretical, sample) pairs against the
    standard normal."""
    import numpy as np

    rng = np.random.default_rng(0)
    df = pl.DataFrame({"v": rng.normal(size=200)})
    p = ggplot(df, aes(sample="v")) + stat_qq()
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        offsets = coll.get_offsets()
        xs = offsets[:, 0]
        assert np.all(np.diff(xs) >= -1e-9)
        assert xs.min() < -2.0 and xs.max() > 2.0
    finally:
        plt.close(fig)


def test_stat_qq_line_two_endpoints():
    """`stat_qq_line()` returns a single line drawn over the theoretical x range."""
    import numpy as np

    rng = np.random.default_rng(1)
    df = pl.DataFrame({"v": rng.normal(size=100)})
    p = ggplot(df, aes(sample="v")) + stat_qq() + stat_qq_line()
    fig = p.draw()
    try:
        segs = _segments(fig.axes[0])
        assert len(segs) == 1
        ((x0, _), (x1, _)) = segs[0]
        assert x1 > x0
    finally:
        plt.close(fig)


def test_geom_qq_alias_matches_stat_qq():
    """`geom_qq()` is just `stat_qq()` — same output."""
    import numpy as np

    rng = np.random.default_rng(2)
    df = pl.DataFrame({"v": rng.normal(size=50)})
    p1 = ggplot(df, aes(sample="v")) + stat_qq()
    p2 = ggplot(df, aes(sample="v")) + geom_qq()
    fig1 = p1.draw()
    fig2 = p2.draw()
    try:
        o1 = fig1.axes[0].collections[0].get_offsets()
        o2 = fig2.axes[0].collections[0].get_offsets()
        assert np.allclose(o1, o2)
    finally:
        plt.close(fig1)
        plt.close(fig2)


def test_stat_ecdf_basic_step_to_one():
    """`stat_ecdf()` evaluates the ECDF at the distinct values in order of
    appearance, padded with -Inf and Inf (ggplot2's layer data)."""
    import numpy as np

    from hea.ggplot.build import build

    df = pl.DataFrame({"x": [3.0, 1.0, 2.0, 1.0, 5.0]})
    b = build(ggplot(df, aes("x")) + stat_ecdf())
    np.testing.assert_array_equal(
        b.data[0]["x"].to_numpy(), [-np.inf, 3, 1, 2, 5, np.inf]
    )
    np.testing.assert_array_equal(b.data[0]["y"].to_numpy(), [0, 0.8, 0.4, 0.6, 1, 1])
    fig = (ggplot(df, aes("x")) + stat_ecdf(pad=False)).draw()
    plt.close(fig)


def test_stat_unique_drops_duplicates():
    """`stat_unique()` collapses repeated rows before geom_point."""
    df = pl.DataFrame(
        {
            "x": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
            "y": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + stat_unique()
    fig = p.draw()
    try:
        offsets = fig.axes[0].collections[0].get_offsets()
        assert len(offsets) == 3
    finally:
        plt.close(fig)


def test_geom_count_size_scales_with_multiplicity():
    """`geom_count()` sizes points by `(x, y)` multiplicity."""
    df = pl.DataFrame(
        {
            "x": [1, 1, 1, 2, 2, 3],
            "y": [1, 1, 1, 2, 2, 3],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_count()
    fig = p.draw()
    try:
        coll = fig.axes[0].collections[0]
        assert len(coll.get_offsets()) == 3
        sizes = coll.get_sizes()
        assert len(set(sizes.tolist())) >= 2
    finally:
        plt.close(fig)


def test_geom_contour_on_regular_grid():
    """`geom_contour` draws each line of the layer data, one path per
    group, through the group's points."""
    import numpy as np

    from hea.ggplot.build import build

    xs, ys = np.meshgrid(np.linspace(-3, 3, 20), np.linspace(-3, 3, 20))
    zs = np.exp(-(xs**2 + ys**2) / 2)
    df = pl.DataFrame({"x": xs.ravel(), "y": ys.ravel(), "z": zs.ravel()})
    p = ggplot(df) + geom_contour(aes(x="x", y="y", z="z"), bins=8)
    ld = build(p).data[0]
    fig = p.draw()
    try:
        lines = fig.axes[0].lines
        groups = ld["group"].unique(maintain_order=True).to_list()
        assert len(lines) == len(groups) > 0
        for line, g in zip(lines, groups):
            rows = ld.filter(pl.col("group") == g)
            assert np.array_equal(line.get_xdata(), rows["x"].to_numpy())
            assert np.array_equal(line.get_ydata(), rows["y"].to_numpy())
    finally:
        plt.close(fig)


def test_geom_contour_filled_on_regular_grid():
    """`geom_contour_filled` draws each band of the layer data as one path
    whose rings are the band's subgroups, filled with the band's colour."""
    import numpy as np
    from matplotlib.colors import to_rgba

    from hea.ggplot.build import build

    xs, ys = np.meshgrid(np.linspace(-3, 3, 20), np.linspace(-3, 3, 20))
    zs = np.exp(-(xs**2 + ys**2) / 2)
    df = pl.DataFrame({"x": xs.ravel(), "y": ys.ravel(), "z": zs.ravel()})
    p = ggplot(df) + geom_contour_filled(aes(x="x", y="y", z="z"), bins=6)
    ld = build(p).data[0].sort("group", maintain_order=True)
    fig = p.draw()
    try:
        (coll,) = fig.axes[0].collections
        bands = ld.partition_by("group", maintain_order=True)
        paths = coll.get_paths()
        assert len(paths) == len(bands) > 1
        for path, band, face in zip(paths, bands, coll.get_facecolors()):
            rings = band.partition_by("subgroup", maintain_order=True)
            assert len(path.vertices) == sum(len(r) + 1 for r in rings)
            assert np.allclose(face, to_rgba(band["fill"][0]))
    finally:
        plt.close(fig)


def test_geom_contour_grid_with_a_missing_point_skips_its_cells():
    """A grid point with no row is NA in ggplot2's ``isoband_z_matrix``;
    the cells it touches draw no line."""
    from hea.ggplot.build import build

    df = pl.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 0.0, 1.0],
            "y": [0.0, 0.0, 0.0, 1.0, 1.0],
            "z": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    ld = build(ggplot(df) + geom_contour(aes(x="x", y="y", z="z"))).data[0]
    assert len(ld) > 0
    assert ld["x"].max() <= 1.0


def test_geom_hex_renders_polycollection():
    """`geom_hex()` adds a hexbin polycollection to the axes."""
    import numpy as np

    rng = np.random.default_rng(0)
    df = pl.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)})
    p = ggplot(df, aes("x", "y")) + geom_hex(bins=15)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        from matplotlib.collections import PolyCollection

        assert any(isinstance(c, PolyCollection) for c in ax.collections)
    finally:
        plt.close(fig)


def test_geom_dotplot_stacks_within_bin():
    """`geom_dotplot()` draws one dot per observation, each stack's dots one
    diameter (a bin width, ``range / 30``, along x) apart from half a
    diameter above the stack's origin, as ggplot2's ``dotstackGrob``."""
    import numpy as np

    df = pl.DataFrame({"x": [1.0] * 5 + [2.0] * 3 + [3.0] * 1})
    p = ggplot(df, aes("x")) + geom_dotplot()
    fig = p.draw()
    try:
        fig.canvas.draw()
        ax = fig.axes[0]
        offs = ax.collections[0].get_offsets()
        assert len(offs) == 9
        origin = ax.transData.transform([[0.0, 0.0]])[0]
        dia_px = (2 / 30) * (ax.transData.transform([[1.0, 0.0]])[0][0] - origin[0])
        x = ax.transData.inverted().transform(offs)[:, 0]
        stack = (offs[:, 1] - origin[1]) / dia_px
        np.testing.assert_allclose(x, [1.0] * 5 + [2.0] * 3 + [3.0], atol=1e-9)
        np.testing.assert_allclose(stack[:5], [0.5, 1.5, 2.5, 3.5, 4.5], atol=1e-9)
        np.testing.assert_allclose(stack[5:8], [0.5, 1.5, 2.5], atol=1e-9)
    finally:
        plt.close(fig)


def _all_legends(fig):
    """The figure's legends' axes, in their guide box's order."""
    return [ax for ax in fig.axes if ax.get_label() == "<legend>"]


def _legend_grobs(ax) -> dict:
    """A legend's artists by the name of the grob R draws them as:
    ``title``, ``label-<row>-<col>`` and in each key, ``key-<row>-<col>-bg``,
    its ``legend.key`` (``.../key``) and each layer's glyph (``.../1``,
    ``.../2``...), in drawing order."""
    out: dict = {}
    for a in ax.get_children():
        if a.get_gid() is not None:
            out.setdefault(a.get_gid(), []).append(a)
    return out


def _legend_title(ax) -> str:
    (title,) = _legend_grobs(ax)["title"]
    return title.labels[0]


def _legend_labels(ax) -> list:
    grobs = _legend_grobs(ax)
    return [
        a.labels[0] for name in grobs if name.startswith("label-") for a in grobs[name]
    ]


def _key_glyphs(ax, layer: str = "1") -> list:
    """Each key's artists of the ``layer``-th layer's glyph (``"key"``: the
    key's ``legend.key``), in key order."""
    grobs = _legend_grobs(ax)
    return [
        arts
        for name, arts in grobs.items()
        if name.startswith("key-") and name.split("/")[1] == layer
    ]


def _df_two_groups():
    return pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
            "y": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
            "g": ["a", "a", "a", "b", "b", "b"],
            "h": ["x", "x", "x", "y", "y", "y"],
        }
    )


def test_key_glyph_is_set_as_set_draw_key_sets_it():
    """``set_draw_key``: a ``key_glyph`` names a ``draw_key_*`` function,
    which ``match.fun`` must find when the layer is made, or is a function
    itself, which draws each key."""
    from hea.ggplot import draw_key_point
    from hea.ggplot.build import build
    from hea.ggplot.guides import build_legend_groups

    with pytest.raises(
        ValueError, match="object 'draw_key_foo' of mode 'function' was not found"
    ):
        geom_point(key_glyph="foo")
    calls = []

    def key(data, params, size):
        calls.append(data["colour"])
        return draw_key_point(data, params, size)

    df = _df_two_groups()
    p = ggplot(df, aes("x", "y", colour="g")) + geom_line(key_glyph=key)
    (group,) = build_legend_groups(p, build(p))
    assert group.decor[0].draw_key is key
    fig = p.draw()
    try:
        assert calls == ["#F8766D", "#00BFC4"]
        (leg,) = _all_legends(fig)
        assert all(len(arts) == 1 for arts in _key_glyphs(leg))
    finally:
        plt.close(fig)


def test_legend_auto_built_for_discrete_shape():
    """`aes(shape=col)` → one auto-legend with title from the aes value."""
    df = _df_two_groups()
    p = ggplot(df, aes("x", "y", shape="g")) + geom_point()
    fig = p.draw()
    try:
        (leg,) = _all_legends(fig)
        assert _legend_title(leg) == "g"
        assert _legend_labels(leg) == ["a", "b"]
    finally:
        plt.close(fig)


def test_legend_auto_built_for_discrete_colour():
    """`aes(colour=col)` produces a discrete colour legend."""
    df = _df_two_groups()
    p = ggplot(df, aes("x", "y", colour="g")) + geom_point()
    fig = p.draw()
    try:
        (leg,) = _all_legends(fig)
        (p0,), (p1,) = _key_glyphs(leg)
        assert p0.get_markeredgecolor() != p1.get_markeredgecolor()
    finally:
        plt.close(fig)


def test_draw_key_polygon_fill_alpha_linetype_and_inset():
    """``draw_key_polygon``: ``fill_alpha(fill, alpha)`` with the colour
    left opaque, the key's linetype, mitre joins and butt ends, and the
    rectangle the key less the linewidth in mm each way; the same with the
    theme's key blank, which draws no key background."""
    from hea.ggplot import element_blank, theme

    df = pl.DataFrame({"x": ["a", "b"], "y": [1.0, 2.0]})
    base = ggplot(df, aes("x", "y", fill="x")) + geom_col(
        alpha=0.5, colour="black", linetype="dashed", linewidth=2
    )
    for p in (base, base + theme(legend_key=element_blank())):
        fig = p.draw()
        try:
            (leg,) = _all_legends(fig)
            glyphs = [h for (h,) in _key_glyphs(leg)]
            for h in glyphs:
                assert h.get_facecolor()[3] == 0.5
                assert h.get_edgecolor() == (0.0, 0.0, 0.0, 1.0)
                assert h._unscaled_dash_pattern == (0.0, (4.0, 4.0))
                assert (h.get_joinstyle(), h.get_capstyle()) == ("miter", "butt")
            backgrounds = _key_glyphs(leg, "key")
            if p is base:
                for (bg,), h in zip(backgrounds, glyphs, strict=True):
                    assert np.isclose(bg.get_width() - h.get_width(), 2 / 25.4)
            else:
                assert backgrounds == []
        finally:
            plt.close(fig)


def test_override_aes_is_applied_to_the_key_data():
    """``GuideLegend$get_layer_key``: ``override.aes`` modifies the key
    data before ``draw_key``, after ``reverse`` (a vector one value per
    key in the reversed order); an ``alpha`` fills the polygon key and
    leaves its outline opaque."""
    import matplotlib.colors as mcolors

    from hea.ggplot import guides

    df = pl.DataFrame({"x": ["a", "b"], "y": [1.0, 2.0]})
    p = (
        ggplot(df, aes("x", "y", fill="x"))
        + geom_col(colour="black")
        + guides(
            fill=guide_legend(
                reverse=True, override_aes={"alpha": 0.3, "colour": ["red", "blue"]}
            )
        )
    )
    fig = p.draw()
    try:
        (leg,) = _all_legends(fig)
        assert _legend_labels(leg) == ["b", "a"]
        rects = [h for (h,) in _key_glyphs(leg)]
        edges = [mcolors.to_hex(h.get_edgecolor()) for h in rects]
        assert edges == ["#ff0000", "#0000ff"]
        # b's fill first, faded; the outlines opaque
        assert mcolors.to_hex(rects[0].get_facecolor()) == "#00bfc4"
        assert [h.get_facecolor()[3] for h in rects] == [0.3, 0.3]
        assert [h.get_edgecolor()[3] for h in rects] == [1.0, 1.0]
    finally:
        plt.close(fig)


def test_ridgeline_key_is_ggridges_draw_key():
    """ggridges' ``GeomRidgeline$draw_key``: the rectangle inset by
    ``min(linewidth, min(key size) / 4)`` mm, alpha on its fill, mitre
    joined; with ``quantile_lines`` a vertical line from 0.1 to 0.9 of the
    key, with ``jittered_points`` a point at its centre."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    from hea.ggplot import geom_density_ridges

    rng = np.random.default_rng(1)
    df = pl.DataFrame({"x": rng.normal(size=60), "g": ["a"] * 30 + ["b"] * 30})
    base = ggplot(df, aes("x", "g", fill="g"))
    for kw, n_lines in (
        ({}, 0),
        ({"quantile_lines": True, "jittered_points": True}, 2),
    ):
        fig = (base + geom_density_ridges(alpha=0.5, **kw)).draw()
        try:
            (leg,) = _all_legends(fig)
            backgrounds = _key_glyphs(leg, "key")
            glyphs = _key_glyphs(leg)
            assert len(glyphs) == 2
            for (bg,), (rect, *lines) in zip(backgrounds, glyphs, strict=True):
                assert isinstance(rect, Rectangle) and len(lines) == n_lines
                assert np.isclose(bg.get_width() - rect.get_width(), 0.5 / 25.4)
                assert rect.get_facecolor()[3] == 0.5
                assert rect.get_edgecolor() == (0.0, 0.0, 0.0, 1.0)
                assert rect.get_joinstyle() == "miter"
                if lines:
                    vline, point = lines
                    assert isinstance(vline, Line2D) and isinstance(point, Line2D)
                    (x0, y0), (x1, y1) = vline.get_xydata()
                    assert x0 == x1 and np.isclose(y1 - y0, 0.8 * bg.get_height())
                    assert point.get_xydata()[0, 0] == x0
        finally:
            plt.close(fig)


def test_legend_auto_merge_same_source_column():
    """`aes(colour=g, shape=g)` produces a single merged legend."""
    df = _df_two_groups()
    p = ggplot(df, aes("x", "y", colour="g", shape="g")) + geom_point()
    fig = p.draw()
    try:
        (leg,) = _all_legends(fig)
        assert _legend_title(leg) == "g"
        points = [h for (h,) in _key_glyphs(leg)]
        assert len({h.get_marker() for h in points}) == 2
        assert len({h.get_markerfacecolor() for h in points}) == 2
    finally:
        plt.close(fig)


def test_legend_two_groups_when_sources_differ():
    """`aes(colour=g, shape=h)` with two different source columns →
    two legends, one above the other."""
    df = _df_two_groups()
    p = ggplot(df, aes("x", "y", colour="g", shape="h")) + geom_point()
    fig = p.draw()
    try:
        legs = _all_legends(fig)
        assert sorted(_legend_title(leg) for leg in legs) == ["g", "h"]
        upper, lower = sorted(legs, key=lambda a: -a.get_position().y0)
        assert upper.get_position().y0 > lower.get_position().y1
    finally:
        plt.close(fig)


def test_legend_position_none_hides_legends():
    """`theme(legend_position='none')` skips legend rendering entirely."""
    df = _df_two_groups()
    p = (
        ggplot(df, aes("x", "y", shape="g"))
        + geom_point()
        + theme(legend_position="none")
    )
    fig = p.draw()
    try:
        assert _all_legends(fig) == []
    finally:
        plt.close(fig)


def test_legend_position_top_horizontal():
    """`theme(legend_position='top', legend_direction='horizontal')` lays
    the keys out in a single row above the panel."""
    df = _df_two_groups()
    p = (
        ggplot(df, aes("x", "y", shape="g"))
        + geom_point()
        + theme(legend_position="top", legend_direction="horizontal")
    )
    fig = p.draw()
    try:
        (leg,) = _all_legends(fig)
        panel = next(
            a for a in fig.axes if a.get_label() not in ("<legend>", "<colorbar>")
        )
        assert leg.get_position().y0 > panel.get_position().y1
        keys = {name.split("/")[0] for name in _legend_grobs(leg)}
        assert keys >= {"key-1-1-bg", "key-1-4-bg"}
        assert {k for k in keys if k.startswith("key-")} == {"key-1-1-bg", "key-1-4-bg"}
    finally:
        plt.close(fig)


def test_legend_title_from_labs_overrides_aes():
    """`labs(colour='Group')` sets the legend title."""
    df = _df_two_groups()
    p = ggplot(df, aes("x", "y", colour="g")) + geom_point() + labs(colour="Group")
    fig = p.draw()
    try:
        (leg,) = _all_legends(fig)
        assert _legend_title(leg) == "Group"
    finally:
        plt.close(fig)


def test_legend_constant_aes_param_does_not_create_legend():
    """`geom_point(colour='red')` is a fixed colour, not a mapping →
    no legend."""
    df = _df_two_groups()
    p = ggplot(df, aes("x", "y")) + geom_point(colour="red")
    fig = p.draw()
    try:
        assert _all_legends(fig) == []
    finally:
        plt.close(fig)


def test_legend_scale_identity_skips_legend():
    """`scale_color_identity()` says the data already holds drawable values
    → no legend."""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [1.0, 2.0, 3.0],
            "c": ["#ff0000", "#00ff00", "#0000ff"],
        }
    )
    p = ggplot(df, aes("x", "y", colour="c")) + geom_point() + scale_color_identity()
    fig = p.draw()
    try:
        assert _all_legends(fig) == []
    finally:
        plt.close(fig)


def test_guide_legend_factory_returns_struct():
    """`guide_legend()` is a metadata holder; not yet renderer-consumed."""
    g = guide_legend(title="X", reverse=True)
    assert g.title == "X"
    assert g.reverse is True


def test_guides_addition_to_plot_stores_overrides():
    """`+ guides(colour=guide_legend(...))` stores into ``guide_overrides``."""
    df = _df_two_groups()
    p = (
        ggplot(df, aes("x", "y", colour="g"))
        + geom_point()
        + guides(colour=guide_legend(title="Group"))
    )
    assert getattr(p, "guide_overrides", {}).get("colour") is not None


def _df_continuous_colour():
    return pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "z": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )


def _colourbar_grob(cax, name: str):
    """The colourbar's grob named ``name`` (``title``, or ``labels`` for
    its labels' grob, ``label-<row>-<col>``)."""
    grobs = [a for a in cax.get_children() if a.get_gid() is not None]
    if name == "labels":
        (grob,) = [a for a in grobs if a.get_gid().startswith("label-")]
    else:
        (grob,) = [a for a in grobs if a.get_gid() == name]
    return grob


def test_continuous_colour_renders_colorbar():
    """`aes(colour=numeric_col)` produces a colourbar (an extra axes
    labelled ``<colorbar>``) titled by the aesthetic's source."""
    import warnings

    df = _df_continuous_colour()
    p = ggplot(df, aes("x", "y", colour="z")) + geom_point()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = p.draw()
    try:
        assert len(fig.axes) == 2
        cb_ax = fig.axes[1]
        assert cb_ax.get_label() == "<colorbar>"
        assert _colourbar_grob(cb_ax, "title").labels == ["z"]
    finally:
        plt.close(fig)


def test_colorbar_range_matches_data():
    """The colourbar spans the data range: the scale's breaks of [10, 50]
    labelled, the limits at the centres of the bar's end cells."""
    import warnings

    df = _df_continuous_colour()
    p = ggplot(df, aes("x", "y", colour="z")) + geom_point()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = p.draw()
    try:
        cb_ax = fig.axes[1]
        labels = _colourbar_grob(cb_ax, "labels")
        assert labels.labels == ["10", "20", "30", "40", "50"]
        bar_h = cb_ax.get_position().height * fig.get_figheight()
        assert labels.y[0] / bar_h == pytest.approx(0.5 / 300)
        assert labels.y[-1] / bar_h == pytest.approx(299.5 / 300)
    finally:
        plt.close(fig)


def test_colorbar_position_top_horizontal():
    """`theme(legend_position='top')` makes the colorbar horizontal."""
    import warnings

    df = _df_continuous_colour()
    p = (
        ggplot(df, aes("x", "y", colour="z"))
        + geom_point()
        + theme(legend_position="top")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = p.draw()
    try:
        cb_ax = fig.axes[1]
        pos = cb_ax.get_position()
        assert pos.width > pos.height
        assert pos.y0 > 0.5
    finally:
        plt.close(fig)


def test_colorbar_title_from_labs_overrides_aes():
    """`labs(colour='Z value')` overrides the colorbar title."""
    import warnings

    df = _df_continuous_colour()
    p = ggplot(df, aes("x", "y", colour="z")) + geom_point() + labs(colour="Z value")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = p.draw()
    try:
        cb_ax = fig.axes[1]
        assert _colourbar_grob(cb_ax, "title").labels == ["Z value"]
    finally:
        plt.close(fig)


def test_colorbar_and_legend_can_coexist():
    """Continuous colour + discrete shape → one colorbar + one legend."""
    import warnings

    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0],
            "z": [10.0, 20.0, 30.0, 40.0],
            "g": ["a", "a", "b", "b"],
        }
    )
    p = ggplot(df, aes("x", "y", colour="z", shape="g")) + geom_point()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = p.draw()
    try:
        assert len(fig.axes) == 3
        (leg,) = _all_legends(fig)
        assert _legend_title(leg) == "g"
    finally:
        plt.close(fig)


def test_colorbar_position_none_hides():
    """`theme(legend_position='none')` hides the colorbar too."""
    import warnings

    df = _df_continuous_colour()
    p = (
        ggplot(df, aes("x", "y", colour="z"))
        + geom_point()
        + theme(legend_position="none")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = p.draw()
    try:
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)


def test_guide_axis_rotation_via_guides():
    """`guides(x=guide_axis(angle=45))` rotates x tick labels."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + guides(x=guide_axis(angle=45))
    fig = p.draw()
    try:
        rotations = {
            float(r) for t in drawn_axis_texts(fig, fig.axes[0], "x") for r in t.rot
        }
        assert rotations == {45.0}
    finally:
        plt.close(fig)


def test_guide_axis_rotation_y_axis():
    """`guides(y=guide_axis(angle=...))` rotates the y axis."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + guides(y=guide_axis(angle=15))
    fig = p.draw()
    try:
        rotations = {
            float(r) for t in drawn_axis_texts(fig, fig.axes[0], "y") for r in t.rot
        }
        assert rotations == {15.0}
    finally:
        plt.close(fig)


def test_axis_rotation_via_theme_element_text_angle():
    """`theme(axis_text_x=element_text(angle=30))` also rotates x labels."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + theme(axis_text_x=element_text(angle=30))
    )
    fig = p.draw()
    try:
        rotations = {
            float(r) for t in drawn_axis_texts(fig, fig.axes[0], "x") for r in t.rot
        }
        assert rotations == {30.0}
    finally:
        plt.close(fig)


def test_default_fill_palette_dispatches_on_dtype_ordered_vs_not():
    """ggplot2's ``scale_type``: an ordered factor takes
    ``scale_fill_ordinal`` (viridis); an unordered factor (hea's
    ``factor()``, a ``pl.Enum``) or a string takes ``scale_fill_discrete``
    (hue)."""
    from hea.formula import with_ordered_cols
    from hea.ggplot.build import build

    df_enum = pl.DataFrame({"x": ["a", "b", "c", "a", "b"]}).with_columns(
        pl.col("x").cast(pl.Enum(["a", "b", "c"]))
    )
    df_str = pl.DataFrame({"x": ["a", "b", "c", "a", "b"]})

    def fills(df):
        out = build(ggplot(df, aes(x="x", fill="x")) + geom_bar()).data[0]
        return out["fill"].to_list()

    hue = ["#F8766D", "#00BA38", "#619CFF"]
    assert fills(df_str) == hue
    assert fills(df_enum) == hue
    with with_ordered_cols(["x"]):
        assert fills(df_enum)[0].upper().startswith("#440154")
    out = build(
        ggplot(df_str, aes(x="x", fill="factor(x, ordered = TRUE)")) + geom_bar()
    ).data[0]
    assert out["fill"][0].upper().startswith("#440154")


def test_theme_panel_grid_blank_overrides_earlier_set_children():
    """``theme_minimal()`` sets ``panel.grid.major`` (child) to an
    ``element_line``. A later ``theme(panel_grid=element_blank())``
    (parent) should clear the child via parent-cascade in
    ``Theme.__add__``. Pre-fix, both lived in the merged theme dict
    and ``_apply_grid`` reads the child first — gridlines kept drawing
    despite the user's blank override."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + theme_minimal()
        + theme(panel_grid=element_blank())
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        grid_visible = [ln.get_visible() for ln in ax.xaxis.get_gridlines()]
        assert not any(grid_visible), f"gridlines still visible: {grid_visible}"
    finally:
        plt.close(fig)


def test_theme_panel_border_blank_hides_polar_outer_ring():
    """``panel.border=element_blank()`` should hide the polar outer
    ring (``ax.spines["polar"]``). Pre-fix, ``_apply_spines`` early-
    returned on polar without touching spines, so themes like
    ``theme_minimal()`` (which sets ``panel.border=element_blank()``)
    left the matplotlib default ring visible."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + theme_minimal() + coord_polar()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.name == "polar"
        assert ax.spines["polar"].get_visible() is False
    finally:
        plt.close(fig)


def test_axis_text_y_element_blank_hides_only_y_labels():
    """`theme(axis_text_y=element_blank())` should suppress radial/y tick
    labels without touching x. Pre-fix, `_apply_ticks_and_text` read
    only `axis.text` (axis-agnostic) so the axis-specific theme element
    was silently ignored."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + theme(axis_text_y=element_blank())
    fig = p.draw()
    try:
        ax = fig.axes[0]
        x_visible = [t.get_visible() for t in ax.get_xticklabels()]
        y_visible = [t.get_visible() for t in ax.get_yticklabels()]
        assert any(x_visible) or not x_visible  # x untouched
        assert not any(y_visible) or not y_visible  # y suppressed
    finally:
        plt.close(fig)


def test_axis_text_x_element_blank_hides_only_x_labels():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + theme(axis_text_x=element_blank())
    fig = p.draw()
    try:
        ax = fig.axes[0]
        x_visible = [t.get_visible() for t in ax.get_xticklabels()]
        y_visible = [t.get_visible() for t in ax.get_yticklabels()]
        assert not any(x_visible) or not x_visible  # x suppressed
        assert any(y_visible) or not y_visible  # y untouched
    finally:
        plt.close(fig)


def test_guide_axis_overrides_theme():
    """When both are set, ``guides(x=guide_axis(angle=...))`` wins."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + theme(axis_text_x=element_text(angle=10))
        + guides(x=guide_axis(angle=60))
    )
    fig = p.draw()
    try:
        rotations = {
            float(r) for t in drawn_axis_texts(fig, fig.axes[0], "x") for r in t.rot
        }
        assert rotations == {60.0}
    finally:
        plt.close(fig)


def test_guide_axis_factory_holds_metadata():
    g = guide_axis(angle=30, n_dodge=2, position="top")
    assert g.angle == 30
    assert g.n_dodge == 2
    assert g.position == "top"


def test_scale_x_date_labels_are_prettys():
    """``scale_x_date()``'s default breaks are ``pretty()``'s
    (``prettyDate``), labelled in the format of the time step they were
    chosen at: three-month steps over more than a year label as
    ``"%b %Y"`` (ggplot2 gives the same)."""
    import datetime

    df = pl.DataFrame(
        {
            "x": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 6, 1),
                datetime.date(2020, 12, 1),
            ],
            "y": [1.0, 2.0, 3.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + scale_x_date()
    fig = p.draw()
    try:
        assert axis_labels(fig.axes[0], "x") == [
            "Jan 2020",
            "Apr 2020",
            "Jul 2020",
            "Oct 2020",
        ]
    finally:
        plt.close(fig)


def test_scale_x_date_custom_format():
    """``date_labels`` formats each break with ``label_date``."""
    import datetime

    df = pl.DataFrame(
        {
            "x": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 6, 1),
                datetime.date(2020, 12, 1),
            ],
            "y": [1.0, 2.0, 3.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + scale_x_date(date_labels="%d %b")
    fig = p.draw()
    try:
        assert axis_labels(fig.axes[0], "x") == [
            "01 Jan",
            "01 Apr",
            "01 Jul",
            "01 Oct",
        ]
    finally:
        plt.close(fig)


def test_scale_x_datetime_includes_time():
    """`scale_x_datetime()` formatter shows the time portion by default."""
    import datetime

    df = pl.DataFrame(
        {
            "x": [
                datetime.datetime(2020, 1, 1, 12, 30),
                datetime.datetime(2020, 1, 1, 13, 30),
                datetime.datetime(2020, 1, 1, 14, 30),
            ],
            "y": [1.0, 2.0, 3.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + scale_x_datetime()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        nonempty = [lbl for lbl in labels if lbl]
        assert any(":" in lbl for lbl in nonempty)
    finally:
        plt.close(fig)


def test_scale_y_percent_formats_as_percent():
    """`scale_y_percent()` formats numeric ticks as ``50%`` etc."""
    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "y": [0.1, 0.5, 0.75, 0.95],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + scale_y_percent()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "y")
        nonempty = [lbl for lbl in labels if lbl]
        assert all(lbl.endswith("%") for lbl in nonempty)
    finally:
        plt.close(fig)


def test_scale_y_percent_xmax_100():
    """`xmax=100` lets the data already be in 0-100 range."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [10.0, 50.0, 90.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + scale_y_percent(xmax=100)
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "y")
        nonempty = [lbl for lbl in labels if lbl]
        assert all(lbl.endswith("%") for lbl in nonempty)
        assert any("50%" in lbl for lbl in nonempty)
    finally:
        plt.close(fig)


def test_scale_x_ordinal_sorts_plain_strings_alphabetically():
    """Plain string columns get alphabetical ordering — matches R's
    ``factor()`` default (``levels = sort(unique(x))``). Semantic order
    (``low < medium < high``) requires either a ``pl.Enum`` /
    ``factor()`` cast on the data or
    ``scale_x_discrete(limits=["low","medium","high"])``.
    """
    df = pl.DataFrame(
        {
            "x": ["low", "medium", "high"],
            "y": [1.0, 2.0, 3.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + scale_x_ordinal()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["high", "low", "medium"]
    finally:
        plt.close(fig)


def test_scale_x_discrete_limits_overrides_order():
    """``limits=`` on a discrete scale dictates the axis category order
    and the bar/point positions, regardless of data row order."""
    df = pl.DataFrame(
        {
            "x": ["banana", "apple", "cherry", "apple", "banana", "cherry", "cherry"],
        }
    )
    p = (
        ggplot(df, aes(x="x"))
        + geom_bar()
        + scale_x_discrete(
            limits=["cherry", "banana", "apple"],
        )
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert axis_labels(ax, "x") == [
            "cherry",
            "banana",
            "apple",
        ]
        bars = sorted(
            (
                (b.get_x() + b.get_width() / 2, b.get_height())
                for b in ax.patches
                if b.get_height() > 0
            ),
            key=lambda t: t[0],
        )
        assert [round(x, 1) for x, _ in bars] == [1.0, 2.0, 3.0]
        assert [int(h) for _, h in bars] == [3, 2, 2]
    finally:
        plt.close(fig)


def test_scale_x_discrete_limits_subset_drops_rows():
    """Values not in ``limits`` are filtered out (matches R's 'Removed
    N rows containing non-finite values outside the scale range')."""
    df = pl.DataFrame({"x": ["a", "b", "c", "a", "b", "c", "c"]})
    p = ggplot(df, aes(x="x")) + geom_bar() + scale_x_discrete(limits=["c", "b"])
    with pytest.warns(
        UserWarning,
        match=r"^Removed 2 rows containing non-finite outside the scale range "
        r"\(`stat_count\(\)`\)\.$",
    ):
        fig = p.draw()
    try:
        ax = fig.axes[0]
        assert axis_labels(ax, "x") == ["c", "b"]
        heights = sorted(int(b.get_height()) for b in ax.patches if b.get_height() > 0)
        assert heights == [2, 3]
    finally:
        plt.close(fig)


def test_scale_x_discrete_limits_callable():
    """``limits=callable`` is applied to the trained levels — matches
    ggplot2's ``scale_x_discrete(limits=rev)`` pattern."""
    df = pl.DataFrame({"x": ["a", "b", "c", "a", "b", "c"]})
    p = (
        ggplot(df, aes(x="x"))
        + geom_bar()
        + scale_x_discrete(
            limits=lambda x: list(reversed(x)),
        )
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert axis_labels(ax, "x") == ["c", "b", "a"]
    finally:
        plt.close(fig)


def test_fct_reorder_orders_levels_by_aggregate():
    """``aes(x=fct_reorder("g", "v", "median"))`` orders the boxplot
    groups by per-group median of v, ascending — the canonical R idiom
    for ``ggplot(...) + geom_boxplot()``."""
    df = pl.DataFrame(
        {
            "g": ["B", "B", "A", "A", "C", "C"],
            "v": [1.0, 2.0, 10.0, 11.0, 5.0, 6.0],
        }
    )
    p = ggplot(df, aes(x=fct_reorder("g", "v", "median"), y="v")) + geom_boxplot()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["B", "C", "A"]
        assert xlabel(fig.axes[0]) == "g"
    finally:
        plt.close(fig)


def test_geom_tile_discrete_axes_render():
    """``geom_tile`` on Enum / Categorical x and y: the positions are mapped
    to doubles before the cells' extents are computed."""
    df = pl.DataFrame(
        {
            "x": pl.Series(["a", "b", "c"], dtype=pl.Enum(["a", "b", "c"])),
            "y": pl.Series(["A", "B", "C"], dtype=pl.Enum(["A", "B", "C"])),
            "n": [1, 2, 3],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_tile(fill="n")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert axis_labels(ax, "x") == ["a", "b", "c"]
        assert axis_labels(ax, "y") == ["A", "B", "C"]
        n_rects = sum(len(c.get_paths()) for c in ax.collections)
        assert n_rects >= 3
    finally:
        plt.close(fig)


def test_geom_tile_polars_expr_kwarg_evaluates_against_data():
    """A polars ``Expr`` passed as a kwarg (``fill=pl.col("n")``) gets
    promoted into the mapping and evaluated against the layer data —
    same machinery as a bare column name. Previously it slipped through
    to ``to_series`` unevaluated and crashed on ``np.asarray(<Expr>)``."""
    df = pl.DataFrame(
        {
            "x": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
            "y": pl.Series(["A", "B"], dtype=pl.Enum(["A", "B"])),
            "n": [10, 20],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_tile(fill=pl.col("n"))
    fig = p.draw()
    try:
        colors = set()
        for coll in fig.axes[0].collections:
            for fc in coll.get_facecolors():
                colors.add(tuple(fc))
        assert len(colors) >= 2
    finally:
        plt.close(fig)


def test_aggregating_polars_expr_broadcasts_to_data_length():
    """Length-1 results from aggregation Exprs (``pl.len()``,
    ``pl.col("n").mean()``) broadcast to the data length — they're
    "constants computed from data", same as ``pl.lit(...)``. Without
    broadcast we'd get ``length mismatch: 1 vs N``."""
    df = pl.DataFrame(
        {
            "x": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
            "y": pl.Series(["A", "B"], dtype=pl.Enum(["A", "B"])),
            "n": [10, 20],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_tile(fill=pl.len())
    fig = p.draw()
    try:
        colors = set()
        for coll in fig.axes[0].collections:
            for fc in coll.get_facecolors():
                colors.add(tuple(fc))
        assert len(colors) == 1
    finally:
        plt.close(fig)


def test_guide_axis_check_overlap_drops_overlapping_labels():
    """``guide_axis(check_overlap=True)`` greedily drops labels whose
    bbox would intersect a previously kept one — first-fit walk in
    spatial axis order. Mirrors ggplot2's ``check.overlap``."""
    df = pl.DataFrame(
        {
            "g": [f"longcategoryname_{i:02d}" for i in range(20)],
            "v": list(range(20)),
        }
    )
    p_off = ggplot(df, aes("g", "v")) + geom_point()
    p_on = p_off + guides(x=guide_axis(check_overlap=True))
    fig_off = p_off.draw()
    fig_on = p_on.draw()
    try:
        (off,) = drawn_axis_texts(fig_off, fig_off.axes[0], "x")
        (on,) = drawn_axis_texts(fig_on, fig_on.axes[0], "x")
        n_off, n_on = len(off.drawn), len(on.drawn)
        assert n_off == 20
        assert n_on < n_off, f"check_overlap kept all {n_on} of {n_off} labels"
        # ``axis_label_priority``: the first and the last are drawn first
        assert on.labels[:2] == ["longcategoryname_00", "longcategoryname_19"]
        assert on.drawn[:2] == [0, 1]
    finally:
        plt.close(fig_off)
        plt.close(fig_on)


def test_guide_axis_n_dodge_alternates_rows():
    """``guide_axis(n_dodge=2)``: the labels in two rows (``build_labels``),
    the odd ones nearest the panel and the even ones below them."""
    df = pl.DataFrame({"g": ["a", "b", "c", "d"], "v": [1, 2, 3, 4]})
    p = ggplot(df, aes("g", "v")) + geom_point() + guides(x=guide_axis(n_dodge=2))
    fig = p.draw()
    try:
        near, far = drawn_axis_texts(fig, fig.axes[0], "x")
        assert near.labels == ["a", "c"]
        assert far.labels == ["b", "d"]
        assert len(set(near.y)) == 1 and len(set(far.y)) == 1
        assert far.y[0] < near.y[0]
    finally:
        plt.close(fig)


def test_fct_reorder_horizontal_boxplot():
    """``aes(x=continuous, y=fct_reorder(discrete, continuous))`` flips
    boxplot orientation — boxes are horizontal, the y axis carries the
    factor levels in reorder order. Mirrors ggplot2's ``has_flipped_aes``
    auto-orient logic for ``geom_boxplot``."""
    df = pl.DataFrame(
        {
            "g": ["A", "A", "B", "B", "C", "C"],
            "v": [10.0, 11.0, 1.0, 2.0, 5.0, 6.0],
        }
    )
    p = ggplot(df, aes(x="v", y=fct_reorder("g", "v", "median"))) + geom_boxplot()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        labels = axis_labels(ax, "y")
        assert labels == ["B", "C", "A"]
        assert xlabel(ax) == "v"
        assert ylabel(ax) == "g"
    finally:
        plt.close(fig)


def test_fct_reorder_desc_reverses_order():
    df = pl.DataFrame(
        {
            "g": ["A", "A", "B", "B", "C", "C"],
            "v": [1.0, 2.0, 10.0, 11.0, 5.0, 6.0],
        }
    )
    p = (
        ggplot(df, aes(x=fct_reorder("g", "v", "median", desc=True), y="v"))
        + geom_boxplot()
    )
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["B", "C", "A"]
    finally:
        plt.close(fig)


def test_fct_reorder_accepts_callable_aggregator():
    """``fn=`` may be any ``Series -> scalar`` callable; here a 90th-pct
    reducer puts B (peak=11) above C (peak=6) above A (peak=2)."""
    df = pl.DataFrame(
        {
            "g": ["A", "A", "B", "B", "C", "C"],
            "v": [1.0, 2.0, 10.0, 11.0, 5.0, 6.0],
        }
    )
    p = (
        ggplot(df, aes(x=fct_reorder("g", "v", lambda s: s.max()), y="v"))
        + geom_boxplot()
    )
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["C", "A", "B"][::-1] or labels == ["A", "C", "B"]
    finally:
        plt.close(fig)


def test_fct_rev_reverses_enum_order():
    """``fct_rev`` on an Enum preserves the existing levels but reversed."""
    df = pl.DataFrame(
        {
            "g": pl.Series(
                ["low", "med", "hi"] * 2,
                dtype=pl.Enum(["low", "med", "hi"]),
            ),
            "v": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
        }
    )
    p = ggplot(df, aes(x=fct_rev("g"), y="v")) + geom_point()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["hi", "med", "low"]
    finally:
        plt.close(fig)


def test_fct_relevel_promotes_named_levels():
    """Named levels move to the front; the rest keep their relative order."""
    df = pl.DataFrame({"g": ["a", "b", "c", "d", "a", "b"]})
    p = ggplot(df, aes(x=fct_relevel("g", "d", "b"))) + geom_bar()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["d", "b", "a", "c"]
    finally:
        plt.close(fig)


def test_fct_infreq_orders_by_descending_count():
    """Most-common level first. Distinct counts (4/2/1) so the test
    isn't sensitive to tie-break order — ties resolve via polars'
    stable sort (encounter order) vs. R forcats's alphabetical, and
    matching either exactly isn't worth a divergence."""
    df = pl.DataFrame({"g": ["a", "b", "b", "b", "b", "c", "a"]})
    p = ggplot(df, aes(x=fct_infreq("g"))) + geom_bar()
    fig = p.draw()
    try:
        labels = axis_labels(fig.axes[0], "x")
        assert labels == ["b", "a", "c"]  # 4, 2, 1
    finally:
        plt.close(fig)


def test_fct_reorder_works_inside_mutate():
    """``fct_reorder`` returns a callable tagged for the ggplot aes
    pipeline, but the same shape resolves inside ``mutate`` / ``select``
    so r4ds-style ``df.mutate(g=fct_reorder("g", "v"))`` works without
    forcing the user to call the inner reorder by hand. The mutate path
    invokes the callable against the receiver and aliases the resulting
    Series to the kwarg name.
    """
    import hea

    df = hea.tidy.DataFrame({"g": ["a", "b", "c"], "v": [3.0, 1.0, 2.0]})
    out = df.mutate(g=fct_reorder("g", "v"))
    assert isinstance(out.schema["g"], pl.Enum)
    assert out["g"].dtype.categories.to_list() == ["b", "c", "a"]


def test_fct_reorder_preserves_unseen_enum_levels():
    """R's ``fct_reorder`` keeps factor levels with no data — empty
    groups produce NA from the aggregator, which sorts to the end.
    hea matches: unseen Enum levels are appended after the data-driven
    ordering, preserving their original Enum order among themselves.
    """
    s = pl.Series("g", ["a", "b", "c"]).cast(pl.Enum(["a", "b", "c", "d", "e"]))
    df = pl.DataFrame({"g": s, "v": [3.0, 1.0, 2.0]})
    callable_ = fct_reorder("g", "v")
    out = callable_(df)
    assert out.dtype.categories.to_list() == ["b", "c", "a", "d", "e"]


def test_fct_reorder2_orders_by_y_at_max_x():
    """``fct_reorder2`` ranks levels by the y-value at each level's
    largest x — the legend-ordering primitive for line plots.
    ``desc=True`` is the forcats default. Worked example: at x=3,
    a=30, c=28, b=25 → expected level order ``["a", "c", "b"]``.
    """
    df = pl.DataFrame(
        {
            "f": ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
            "x": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "y": [10, 20, 30, 5, 15, 25, 8, 18, 28],
        }
    )
    out = fct_reorder2("f", "x", "y")(df)
    assert out.dtype.categories.to_list() == ["a", "c", "b"]

    out_asc = fct_reorder2("f", "x", "y", desc=False)(df)
    assert out_asc.dtype.categories.to_list() == ["b", "c", "a"]


def test_fct_reorder2_preserves_unseen_enum_levels():
    """Unseen Enum levels go to the tail in original Enum order,
    matching R's behavior (NA aggregates sort last)."""
    s = pl.Series("f", ["a", "b", "c"]).cast(pl.Enum(["a", "b", "c", "d"]))
    df = pl.DataFrame({"f": s, "x": [1, 2, 3], "y": [10, 20, 5]})
    out = fct_reorder2("f", "x", "y")(df)
    assert out.dtype.categories.to_list() == ["b", "a", "c", "d"]


def test_groupby_ggplot_passthrough():
    """``GroupBy.ggplot()`` delegates to the underlying frame so r4ds-style
    ``df.group_by(g).mutate(...).ggplot(...)`` works without a manual
    ``.ungroup()`` — grouping has no plot-side meaning.
    """
    import hea

    df = hea.tidy.DataFrame(
        {"g": ["a", "a", "b", "b"], "x": [1, 2, 1, 2], "y": [1, 2, 3, 4]}
    )
    gb = df.group_by("g").mutate(yy=hea.tidy.col("y") * 2)
    assert type(gb).__name__ == "GroupBy"
    p = gb.ggplot(x="x", y="yy", color="g") + geom_line()
    fig = p.draw()
    try:
        assert len(fig.axes[0].get_lines()) == 2
    finally:
        plt.close(fig)


def doubled(v):
    return v * 2


def test_groupby_ggplot_resolves_the_callers_names():
    """A grouped frame's plot evaluates its aesthetics in the caller's
    frame, as an ungrouped frame's does, and carries ggplot2's ``.group``
    column (``fortify.grouped_df``)."""
    import hea
    from hea.ggplot.build import build

    df = hea.tidy.DataFrame({"g": ["a", "b", "a"], "x": [1.0, 2, 3], "y": [1.0, 2, 3]})
    p = df.group_by("g").ggplot(x="x", y="doubled(y)", colour=".group")
    b = build(p + geom_point())
    assert b.data[0]["y"].to_list() == [2.0, 4.0, 6.0]
    assert p.data[".group"].to_list() == [1, 2, 1]


def test_fct_infreq_preserves_unseen_enum_levels():
    """Same level-completeness contract as fct_reorder."""
    s = pl.Series("g", ["a", "b", "b", "c"]).cast(pl.Enum(["a", "b", "c", "d"]))
    df = pl.DataFrame({"g": s})
    out = fct_infreq("g")(df)
    assert out.dtype.categories.to_list()[0] == "b"
    assert out.dtype.categories.to_list()[-1] == "d"
    assert set(out.dtype.categories.to_list()) == {"a", "b", "c", "d"}


def test_fct_recode_renames_levels_preserving_order():
    """``fct_recode(col, new=old)`` renames levels; unmentioned levels
    keep their original name and position. ``**{}`` lets keys with
    spaces / punctuation work (the r4ds partyid case)."""
    import hea

    df = hea.tidy.DataFrame({"g": ["a", "b", "c", "d"]})
    out = df.mutate(g=hea.tidy.fct_recode("g", A="a", B="b"))
    assert out["g"].dtype.categories.to_list() == ["A", "B", "c", "d"]
    assert out["g"].to_list() == ["A", "B", "c", "d"]

    df2 = hea.tidy.DataFrame({"g": ["short", "long", "x"]})
    out2 = df2.mutate(g=hea.tidy.fct_recode("g", **{"renamed long": "long"}))
    assert "renamed long" in out2["g"].dtype.categories.to_list()

    df3 = hea.tidy.DataFrame({"g": ["a", "b", "c", "d"]})
    out3 = df3.mutate(g=hea.tidy.fct_recode("g", X=["a", "b"], Y="c"))
    assert out3["g"].dtype.categories.to_list() == ["X", "Y", "d"]
    assert out3["g"].to_list() == ["X", "X", "Y", "d"]

    with pytest.raises(TypeError, match="expected str or list/tuple"):
        hea.tidy.fct_recode("g", X=42)


def test_fct_collapse_merges_levels_with_optional_other():
    """``fct_collapse`` merges many old → one new. Without ``other_level``
    unmentioned levels stay; with it they're swept into the bucket."""
    import hea

    df = hea.tidy.DataFrame({"g": ["a", "b", "c", "d"]})

    out = df.mutate(g=hea.tidy.fct_collapse("g", X=["a", "b"]))
    assert out["g"].dtype.categories.to_list() == ["X", "c", "d"]

    out2 = df.mutate(g=hea.tidy.fct_collapse("g", X=["a", "b"], other_level="Z"))
    assert out2["g"].dtype.categories.to_list() == ["X", "Z"]

    with pytest.raises(TypeError, match="list/tuple"):
        hea.tidy.fct_collapse("g", X="a")


def test_fct_lump_n_keeps_top_n_by_count():
    """Top-n by count; ties at the cutoff are all kept; lumped levels
    merge into ``other_level`` (creating one if absent, or absorbing if
    that level already exists in the data)."""
    import hea

    df = hea.tidy.DataFrame(
        {"g": ["a"] * 10 + ["b"] * 6 + ["c"] * 4 + ["d"] * 3 + ["e"] * 2 + ["f"] * 1}
    )
    out = df.mutate(g=hea.tidy.fct_lump_n("g", n=2))
    cats = out["g"].dtype.categories.to_list()
    assert cats == ["a", "b", "Other"]
    other_n = (out["g"] == "Other").sum()
    assert other_n == 10

    s = pl.Series("g", ["a"] * 10 + ["Other"] * 5 + ["b"] * 3 + ["c"] * 1).cast(
        pl.Enum(["a", "b", "c", "Other"])
    )
    df2 = hea.tidy.DataFrame({"g": s})
    out2 = df2.mutate(g=hea.tidy.fct_lump_n("g", n=2))
    assert out2["g"].dtype.categories.to_list() == ["a", "Other"]
    assert (out2["g"] == "Other").sum() == 9


def test_fct_lump_lowfreq_matches_forcats_in_smallest_rule():
    """forcats's rule: a level is kept while its count exceeds the sum
    of all smaller-count levels. Worked example: a=10, b=6, c=4, d=3,
    e=2, f=1 — only f gets lumped (when we reach e=2, left=1, 2>1)."""
    import hea

    df = hea.tidy.DataFrame(
        {"g": ["a"] * 10 + ["b"] * 6 + ["c"] * 4 + ["d"] * 3 + ["e"] * 2 + ["f"] * 1}
    )
    out = df.mutate(g=hea.tidy.fct_lump_lowfreq("g"))
    assert out["g"].dtype.categories.to_list() == ["a", "b", "c", "d", "e", "Other"]
    assert (out["g"] == "Other").sum() == 1

    df2 = hea.tidy.DataFrame({"g": ["a"] * 100 + ["b"] * 5 + ["c"] * 3 + ["d"] * 2})
    out2 = df2.mutate(g=hea.tidy.fct_lump_lowfreq("g"))
    assert out2["g"].dtype.categories.to_list() == ["a", "Other"]


def test_scale_radius_is_continuous_size_alias():
    """`scale_radius()` produces the same continuous size mapping as
    `scale_size_continuous()` (both use linear rescale_pal)."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3], "z": [1.0, 5.0, 10.0]})
    p = (
        ggplot(df, aes("x", "y", size="z"))
        + geom_point()
        + scale_radius(range=(2.0, 8.0))
    )
    fig = p.draw()
    try:
        assert len(fig.axes[0].collections) >= 1
    finally:
        plt.close(fig)


def _drawn_labels(fig, ax=None):
    """The labels of the text and label geoms on ``ax`` (the first axes by
    default), in the order they are drawn, after rendering ``fig``."""
    from hea.ggplot.geoms._textgrob import LabelGrob, TextGrob

    fig.canvas.draw()
    ax = fig.axes[0] if ax is None else ax
    return [
        label
        for a in ax.get_children()
        if isinstance(a, (TextGrob, LabelGrob))
        for label in a.labels
    ]


def _label_grobs(ax):
    from hea.ggplot.geoms._textgrob import LabelGrob

    return [a for a in ax.get_children() if isinstance(a, LabelGrob)]


def test_annotate_text_at_data_position():
    """`annotate('text', x=, y=, label=)` draws the label."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotate("text", x=2, y=5, label="midpoint")
    )
    fig = p.draw()
    try:
        assert "midpoint" in _drawn_labels(fig)
    finally:
        plt.close(fig)


def test_annotate_rect_with_fill_alpha():
    """`annotate('rect', xmin=, xmax=, ymin=, ymax=, fill=, alpha=)`."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotate("rect", xmin=1.5, xmax=2.5, ymin=2, ymax=6, fill="red", alpha=0.3)
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        from matplotlib.collections import PatchCollection

        assert any(isinstance(c, PatchCollection) for c in ax.collections)
    finally:
        plt.close(fig)


def test_annotate_segment_constants():
    """`annotate('segment', x, y, xend, yend)` draws one line segment."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotate("segment", x=1, y=1, xend=3, yend=9, colour="blue")
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        from matplotlib.collections import LineCollection

        assert any(isinstance(c, LineCollection) for c in ax.collections)
    finally:
        plt.close(fig)


def test_annotate_broadcast_iterables_with_scalars():
    """Three annotation rows from a 3-element x list and scalar y."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotate("text", x=[1, 2, 3], y=2, label=["a", "b", "c"])
    )
    fig = p.draw()
    try:
        assert sorted(_drawn_labels(fig)) == ["a", "b", "c"]
    finally:
        plt.close(fig)


def test_annotate_renders_on_every_facet_panel():
    """Annotation broadcasts to every panel (matches ggplot2 behaviour)."""
    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8],
            "y": [1, 2, 3, 4, 5, 6, 7, 8],
            "g": ["a", "a", "a", "a", "b", "b", "b", "b"],
        }
    )
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + facet_wrap("g")
        + annotate("text", x=3, y=7, label="ANN")
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 2
        for a in visible:
            assert "ANN" in _drawn_labels(fig, a)
    finally:
        plt.close(fig)


def test_annotate_unknown_geom_errors():
    with pytest.raises(ValueError, match='Can\'t find geom called "nonexistent"'):
        annotate("nonexistent", x=1, y=1)


def test_annotate_checks_as_ggplot2():
    """``annotate``'s length check, its warning for the reference-line
    geoms and its refusal of ``position``/``stat``, in ggplot2's words."""
    import warnings

    with pytest.raises(
        ValueError,
        match=r"Unequal parameter lengths: x \(3\), y \(2\), and label \(2\)",
    ):
        annotate("text", x=[1, 2, 3], y=[1, 2], label=["a", "b"])
    with pytest.raises(
        ValueError, match=r"Unequal parameter lengths: x \(3\) and label"
    ):
        annotate("text", x=[1, 2, 3], label=["a", "b"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        annotate("text", x=1, y=1, label="a", position="jitter", stat="identity")
    assert [str(w.message) for w in rec] == [
        "`annotate()` can't accept `position` or `stat` arguments."
    ]


def test_annotate_no_aesthetics_errors():
    with pytest.raises(ValueError, match="`.size` must be a single number"):
        annotate("text")


def test_coord_flip_swaps_axis_labels():
    """`coord_flip()` swaps which aes ends up on which axis."""
    df = pl.DataFrame({"cat": ["A", "B", "C"], "val": [10.0, 5.0, 15.0]})
    p = ggplot(df, aes("cat", "val")) + geom_col() + coord_flip()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "val"
        assert ylabel(ax) == "cat"
    finally:
        plt.close(fig)


def test_coord_flip_renders_horizontal_bars():
    """`geom_col() + coord_flip()` produces bars extending along the x-axis."""
    df = pl.DataFrame({"cat": ["A", "B", "C"], "val": [10.0, 5.0, 15.0]})
    p = ggplot(df, aes("cat", "val")) + geom_col() + coord_flip()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        xlim = ax.get_xlim()
        assert xlim[0] <= 0.0 and xlim[1] >= 15.0
    finally:
        plt.close(fig)


def test_coord_flip_swaps_scale_application():
    """A scale set on the x aesthetic applies to the visible y-axis after
    flip: limits (0, 5) expanded to ggplot2's -0.25..5.25."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + scale_x_continuous(limits=(0, 5))
        + coord_flip()
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        ylim = ax.get_ylim()
        assert ylim == pytest.approx((-0.25, 5.25), abs=1e-9)
    finally:
        plt.close(fig)


def test_coord_transform_y_log10_sets_matplotlib_scale():
    """`coord_transform(y='log10')` sets the y axis to a log scale at render."""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [10.0, 100.0, 1000.0, 10000.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_transform(y="log10")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_yscale() == "log"
    finally:
        plt.close(fig)


def test_coord_transform_x_sqrt_uses_function_scale():
    """`coord_transform(x='sqrt')` registers a function scale on the x axis."""
    df = pl.DataFrame(
        {
            "x": [1.0, 4.0, 9.0, 16.0],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_transform(x="sqrt")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xscale() in ("function", "functionlog")
    finally:
        plt.close(fig)


def test_coord_transform_unknown_name_errors():
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_transform(x="bogus")
    with pytest.raises(ValueError, match="unknown transform"):
        p.draw()


def test_coord_trans_is_deprecated_coord_transform():
    """ggplot2 4.0.0's soft deprecation (shown once a session), then the
    coord ``coord_transform`` makes."""
    import hea.ggplot._util as gutil
    from hea.ggplot.coords import CoordTransform

    msg = (
        "`coord_trans()` was deprecated in ggplot2 4.0.0.\n"
        "ℹ Please use `coord_transform()` instead."
    )
    gutil._DEPRECATIONS_SHOWN.discard(msg)
    with pytest.warns(UserWarning) as rec:
        coord = coord_trans(y="log10")
    assert [str(w.message) for w in rec] == [msg]
    assert isinstance(coord, CoordTransform)
    assert coord.y == "log10"


def test_coord_equal_is_coord_fixed():
    """coord-fixed.R: ``coord_equal <- coord_fixed``."""
    import hea.ggplot as g

    assert g.coord_equal is g.coord_fixed


def test_facet_null_is_exported_with_shrink():
    """``facet_null(shrink = TRUE)``: the default facet, shrinking; a bare
    Facet does not shrink, as facet-.R's ``Facet``."""
    import hea.ggplot as g
    from hea.ggplot.facets import Facet, FacetNull

    assert isinstance(g.facet_null(), FacetNull)
    assert g.facet_null().shrink is True
    assert g.facet_null(shrink=False).shrink is False
    assert Facet().shrink is False
    assert g.facet_wrap("~g").shrink is True
    assert g.facet_grid("g ~ .", shrink=False).shrink is False


@pytest.mark.parametrize(
    ("fun", "what"), [(1, "the number 1"), (None, "`NULL`")], ids=["number", "null"]
)
def test_stat_manual_fun_must_be_a_function(fun, what):
    """``StatManual$setup_params``'s ``check_function``, inside ``by_layer``:
    R's message."""
    import hea.ggplot as g
    from hea.ggplot.build import build

    df = pl.DataFrame({"x": [1.0, 2.0], "c": [3.0, 0.0]})
    with pytest.raises(Exception) as err:
        build(g.ggplot(df, g.aes("x", "c")) + g.stat_manual(fun=fun))
    assert str(err.value) == (
        "Problem while computing stat.\nℹ Error occurred in the 1st layer.\n"
        f"Caused by error in `setup_params()`:\n! `fun` must be a function, not {what}."
    )


@pytest.mark.parametrize(
    ("connection", "message"),
    [
        (
            "bogus",
            '`connection` must be one of "hv", "vh", "mid", or "linear", not "bogus".',
        ),
        (["hv", "vh"], "`connection` must be a single string, not a character vector."),
        (
            np.array([[1, 2, 3]]),
            (
                "`connection` must be a numeric <matrix> with 2 columns, not an integer "
                "matrix with 3 column(s)."
            ),
        ),
        (1, "`connection` must be a numeric <matrix> with 2 columns, not a number."),
        (True, "`connection` must be a numeric <matrix> with 2 columns, not `TRUE`."),
        (
            np.array([[0.0, np.nan], [1.0, 1.0]]),
            "`connection` cannot contain missing or other non-finite values.",
        ),
        (
            np.array([["a", "b"]]),
            "`connection` must be a single string, not a character matrix.",
        ),
    ],
    ids=["name", "strings", "columns", "number", "logical", "nan", "char-matrix"],
)
def test_stat_connect_connection_errors(connection, message):
    """``StatConnect$setup_params``'s checks inside ``by_layer``, R's
    messages (cli's ``{.obj_type_friendly}`` for the matrix check)."""
    import hea.ggplot as g
    from hea.ggplot.build import build

    df = pl.DataFrame({"x": [1.0, 2.0], "c": [3.0, 0.0]})
    with pytest.raises(Exception) as err:
        build(g.ggplot(df, g.aes("x", "c")) + g.stat_connect(connection=connection))
    assert str(err.value) == (
        "Problem while computing stat.\nℹ Error occurred in the 1st layer.\n"
        f"Caused by error in `setup_params()`:\n! {message}"
    )


def test_stat_connect_empty_connection_keeps_the_data():
    """A connection of no rows is NULL: the group's data as it is."""
    import hea.ggplot as g
    from hea.ggplot.build import build

    df = pl.DataFrame({"x": [2.0, 1.0, 3.0], "c": [3.0, 0.0, 7.0]})
    ld = build(
        g.ggplot(df, g.aes("x", "c")) + g.stat_connect(connection=np.zeros((0, 2)))
    ).data[0]
    assert ld["x"].to_list() == [2.0, 1.0, 3.0]
    assert ld["y"].to_list() == [3.0, 0.0, 7.0]


def test_stat_spoke_is_defunct():
    """lifecycle's ``deprecate_stop("2.0.0", "stat_spoke()",
    "geom_spoke()")``, R's message."""
    import hea.ggplot as g

    with pytest.raises(RuntimeError) as err:
        g.stat_spoke()
    assert str(err.value) == (
        "`stat_spoke()` was deprecated in ggplot2 2.0.0 and is now defunct.\n"
        "ℹ Please use `geom_spoke()` instead."
    )


def test_annotation_custom_places_artist_at_bounds():
    """`annotation_custom(rect, xmin, xmax, ymin, ymax)` adds the artist
    sized to the given bounding box."""
    from matplotlib.patches import Rectangle

    df = pl.DataFrame({"x": [0.0, 10.0], "y": [0.0, 10.0]})
    rect = Rectangle((0, 0), 1, 1, color="red", alpha=0.3)
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotation_custom(rect, xmin=2, xmax=4, ymin=2, ymax=4)
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        rects = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert len(rects) >= 1
        match = next(
            (
                p
                for p in rects
                if abs(p.get_x() - 2) < 1e-6
                and abs(p.get_y() - 2) < 1e-6
                and abs(p.get_width() - 2) < 1e-6
                and abs(p.get_height() - 2) < 1e-6
            ),
            None,
        )
        assert match is not None
    finally:
        plt.close(fig)


def test_annotation_custom_defaults_to_the_whole_panel():
    """``annotation_custom``'s bounds default to ``-Inf``/``Inf``, the
    panel's edges: (-0.5, 10.5) on both axes here; a log-10 scale
    transforms a given bound (``ranges_annotation``)."""
    from matplotlib.patches import Rectangle

    df = pl.DataFrame({"x": [0.0, 10.0], "y": [1.0, 100.0]})
    p = (
        ggplot(df, aes("x", "x"))
        + geom_point()
        + annotation_custom(Rectangle((0, 0), 1, 1))
    )
    fig = p.draw()
    try:
        (r,) = [a for a in fig.axes[0].patches if isinstance(a, Rectangle)]
        assert (r.get_x(), r.get_y(), r.get_width(), r.get_height()) == pytest.approx(
            (-0.5, -0.5, 11.0, 11.0), rel=1e-14
        )
    finally:
        plt.close(fig)
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + scale_y_log10()
        + annotation_custom(Rectangle((0, 0), 1, 1), ymin=10)
    )
    fig = p.draw()
    try:
        (r,) = [a for a in fig.axes[0].patches if isinstance(a, Rectangle)]
        assert r.get_y() == 1.0
        assert r.get_y() + r.get_height() == pytest.approx(2.1, rel=1e-14)
    finally:
        plt.close(fig)


def test_annotation_custom_needs_a_cartesian_coord():
    from matplotlib.patches import Rectangle

    df = pl.DataFrame({"x": [0.0, 10.0], "y": [0.0, 10.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotation_custom(Rectangle((0, 0), 1, 1))
        + coord_polar()
    )
    with pytest.raises(
        ValueError,
        match=r"^Problem while converting geom to grob\.\n"
        r"ℹ Error occurred in the 2nd layer\.\n"
        r"Caused by error in `ranges_annotation\(\)`:\n"
        r"! `annotation_custom\(\)` only works with `coord_cartesian\(\)`\.$",
    ):
        p.draw()
    plt.close("all")


def test_annotation_custom_renders_on_each_facet_panel():
    """Like `annotate`, the custom artist broadcasts to every panel."""
    from matplotlib.patches import Rectangle

    df = pl.DataFrame(
        {
            "x": [0.0, 5.0, 0.0, 5.0],
            "y": [0.0, 5.0, 0.0, 5.0],
            "g": ["a", "a", "b", "b"],
        }
    )
    rect = Rectangle((0, 0), 1, 1, color="green", alpha=0.2)
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + facet_wrap("g")
        + annotation_custom(rect, xmin=1, xmax=3, ymin=1, ymax=3)
    )
    fig = p.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 2
        for a in visible:
            rects = [p for p in a.patches if isinstance(p, Rectangle)]
            assert len(rects) >= 1
    finally:
        plt.close(fig)


def test_expansion_scalar_split_returns_four_components():
    e = expansion(mult=0.1, add=0.5)
    m_lo, m_hi, a_lo, a_hi = e.split()
    assert m_lo == 0.1 and m_hi == 0.1
    assert a_lo == 0.5 and a_hi == 0.5


def test_expansion_tuple_split_asymmetric():
    e = expansion(mult=(0.0, 0.2))
    m_lo, m_hi, _a_lo, _a_hi = e.split()
    assert m_lo == 0.0 and m_hi == 0.2


def test_expansion_invalid_form_errors():
    with pytest.raises(ValueError, match="expected scalar or"):
        expansion(mult="not a number").split()


def test_expansion_mult_widens_axis_via_margins():
    """`scale_x_continuous(expand=expansion(mult=0.5))` widens xlim by 50%."""
    df = pl.DataFrame({"x": [0.0, 10.0], "y": [0.0, 10.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + scale_x_continuous(expand=expansion(mult=0.5))
    )
    fig = p.draw()
    try:
        xlim = fig.axes[0].get_xlim()
        assert xlim[0] == pytest.approx(-5.0, abs=0.5)
        assert xlim[1] == pytest.approx(15.0, abs=0.5)
    finally:
        plt.close(fig)


def test_draw_width_height_inches():
    """`p.draw(width=8, height=3)` resizes the figure."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    fig = ggplot(df, aes("x", "y")).geom_point().draw(width=8, height=3)
    try:
        size = fig.get_size_inches()
        assert size[0] == pytest.approx(8.0)
        assert size[1] == pytest.approx(3.0)
    finally:
        plt.close(fig)


def test_draw_figsize_shorthand():
    """`p.draw(figsize=(W, H))` is the matplotlib-style equivalent."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    fig = ggplot(df, aes("x", "y")).geom_point().draw(figsize=(6, 2))
    try:
        size = fig.get_size_inches()
        assert size[0] == pytest.approx(6.0)
        assert size[1] == pytest.approx(2.0)
    finally:
        plt.close(fig)


def test_draw_units_cm():
    """`units='cm'` converts to inches before sizing."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    fig = ggplot(df, aes("x", "y")).geom_point().draw(width=20, height=8, units="cm")
    try:
        size = fig.get_size_inches()
        assert size[0] == pytest.approx(20 / 2.54, abs=1e-6)
        assert size[1] == pytest.approx(8 / 2.54, abs=1e-6)
    finally:
        plt.close(fig)


def test_draw_figsize_and_width_height_conflict_errors():
    """Passing both forms raises TypeError."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    p = ggplot(df, aes("x", "y")).geom_point()
    with pytest.raises(TypeError, match="figsize"):
        p.draw(figsize=(6, 2), width=8)


def test_draw_size_applies_to_facets():
    """Faceted plots resize too — the auto-formula isn't sticky."""
    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [1, 2, 3, 4, 5, 6],
            "g": ["a", "a", "a", "b", "b", "b"],
        }
    )
    fig = (ggplot(df, aes("x", "y")) + geom_point() + facet_grid("~ g")).draw(
        width=10,
        height=3,
    )
    try:
        size = fig.get_size_inches()
        assert size[0] == pytest.approx(10.0)
        assert size[1] == pytest.approx(3.0)
    finally:
        plt.close(fig)


def test_draw_with_ax_skips_resize():
    """When the user passes ``ax=``, sizing is the parent figure's job."""
    import matplotlib.pyplot as plt

    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    parent_fig, ax = plt.subplots(figsize=(4, 4))
    try:
        ggplot(df, aes("x", "y")).geom_point().draw(ax=ax, width=20, height=2)
        size = parent_fig.get_size_inches()
        assert size[0] == pytest.approx(4.0)
        assert size[1] == pytest.approx(4.0)
    finally:
        plt.close(parent_fig)


def _two_simple_plots():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    p1 = ggplot(df, aes("x", "y")) + geom_point()
    p2 = ggplot(df, aes("x", "y")) + geom_col()
    return p1, p2


def test_patchwork_or_creates_horizontal_grid():
    """`p1 | p2` is ``p1 + p2 + plot_layout(nrow = 1)``: one row of 2."""
    p1, p2 = _two_simple_plots()
    g = p1 | p2
    assert isinstance(g, PlotGrid)
    assert (g.nrow, g.ncol) == (1, None)
    assert len(g.children) == 2
    assert g._dims() == (1, 2)


def test_patchwork_truediv_creates_vertical_grid():
    """`p1 / p2` is ``p1 + p2 + plot_layout(ncol = 1)``: one column."""
    p1, p2 = _two_simple_plots()
    g = p1 / p2
    assert isinstance(g, PlotGrid)
    assert (g.nrow, g.ncol) == (None, 1)
    assert g._dims() == (2, 1)


def test_patchwork_same_direction_flattens():
    """`p1 | p2 | p3` flattens into a single 1×3 grid (no nesting)."""
    p1, p2 = _two_simple_plots()
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p3 = ggplot(df, aes("x", "y")) + geom_point()
    g = p1 | p2 | p3
    assert g.nrow == 1
    assert len(g.children) == 3
    assert all(not isinstance(c, PlotGrid) for c in g.children)


def test_patchwork_direction_switch_nests():
    """`(p1 | p2) / p3` produces a 2-row grid whose first row is a 1×2 sub-grid."""
    p1, p2 = _two_simple_plots()
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p3 = ggplot(df, aes("x", "y")) + geom_point()
    g = (p1 | p2) / p3
    assert g.ncol == 1
    assert len(g.children) == 2
    assert isinstance(g.children[0], PlotGrid)
    assert g.children[0].nrow == 1


def test_patchwork_flat_horizontal_renders_two_axes():
    """`p1 | p2`.draw() produces a figure with two visible axes."""
    p1, p2 = _two_simple_plots()
    g = p1 | p2
    fig = g.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) >= 2
    finally:
        plt.close(fig)


def test_patchwork_flat_vertical_renders_two_axes():
    p1, p2 = _two_simple_plots()
    g = p1 / p2
    fig = g.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) >= 2
    finally:
        plt.close(fig)


def test_patchwork_nested_2_deep():
    """Nested composition: `(p1 | p2) / p3` produces 3 visible axes."""
    p1, p2 = _two_simple_plots()
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p3 = ggplot(df, aes("x", "y")) + geom_point()
    g = (p1 | p2) / p3
    fig = g.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) >= 3
    finally:
        plt.close(fig)


def test_patchwork_with_faceted_child():
    """A faceted plot inside a composition keeps its facet sub-grid intact."""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0],
            "g": ["a", "a", "b", "b"],
        }
    )
    p_single = ggplot(df, aes("x", "y")) + geom_point()
    p_faceted = ggplot(df, aes("x", "y")) + geom_point() + facet_grid("~ g")
    g = p_single | p_faceted
    fig = g.draw()
    try:
        visible = [a for a in fig.axes if a.get_visible()]
        assert len(visible) == 3
    finally:
        plt.close(fig)


def test_wrap_plots_byrow_default():
    """`wrap_plots([p1, p2, p3, p4])` defaults to row-major filling."""
    p1, p2 = _two_simple_plots()
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p3 = ggplot(df, aes("x", "y")) + geom_point()
    p4 = ggplot(df, aes("x", "y")) + geom_col()
    g = wrap_plots([p1, p2, p3, p4])
    nrow, ncol = g._dims()
    assert (nrow, ncol) == (2, 2)
    assert g._cell_for(0) == (0, 0)
    assert g._cell_for(1) == (0, 1)
    assert g._cell_for(2) == (1, 0)


def test_wrap_plots_bycol():
    """`byrow=False` fills column-major."""
    p1, p2 = _two_simple_plots()
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p3 = ggplot(df, aes("x", "y")) + geom_point()
    p4 = ggplot(df, aes("x", "y")) + geom_col()
    g = wrap_plots([p1, p2, p3, p4], byrow=False)
    assert g._cell_for(0) == (0, 0)
    assert g._cell_for(1) == (1, 0)
    assert g._cell_for(2) == (0, 1)


def test_wrap_plots_explicit_ncol():
    """`ncol=3` packs into 3 columns."""
    plots = [_two_simple_plots()[0] for _ in range(5)]
    g = wrap_plots(plots, ncol=3)
    nrow, ncol = g._dims()
    assert ncol == 3
    assert nrow == 2  # ceil(5 / 3)


def test_patchwork_plus_composes_two_plots():
    """`p1 + p2` composes via auto-layout (R patchwork convention)."""
    p1, p2 = _two_simple_plots()
    g = p1 + p2
    assert isinstance(g, PlotGrid)
    assert (g.nrow, g.ncol) == (None, None)
    assert len(g.children) == 2
    assert g._dims() == (1, 2)


def test_patchwork_plus_chain_flattens_into_one_grid():
    """`p1 + p2 + p3` flattens into a single 3-cell grid (not nested)."""
    p1, p2 = _two_simple_plots()
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})
    p3 = ggplot(df, aes("x", "y")) + geom_point()
    g = p1 + p2 + p3
    assert (g.nrow, g.ncol) == (None, None)
    assert len(g.children) == 3
    assert g._dims() == (1, 3)


def test_patchwork_plus_layer_still_adds_layer():
    """`p + geom_point()` continues to add a layer to a single ggplot —
    `+`-composition only triggers when the rhs is a ggplot/PlotGrid."""
    p1, _ = _two_simple_plots()
    extended = p1 + geom_point(colour="red")
    from hea.ggplot import ggplot as ggplot_cls

    assert isinstance(extended, ggplot_cls)


def test_patchwork_grid_plus_theme_propagates_to_last():
    """patchwork's `+` rule: ``grid + theme(...)`` applies the theme to the
    rightmost leaf plot, as R's does; ``&`` applies it to every child."""
    p1, p2 = _two_simple_plots()
    g = (p1 + p2) + theme(legend_position="top")
    assert g.children[0].theme.get("legend.position") == "right"
    assert g.children[1].theme.get("legend.position") == "top"


def test_patchwork_grid_plus_unknown_type_raises():
    """An rhs that's neither a plot nor a ggplot-addable raises with a hint."""
    p1, p2 = _two_simple_plots()
    g = p1 + p2
    with pytest.raises(TypeError, match=r"PlotGrid only accepts"):
        g + "not a plot or layer"


def test_plot_layout_widths_set_column_ratios():
    """`(p1 + p2) + plot_layout(widths=[1, 2])` makes col 1 twice as wide."""
    p1, p2 = _two_simple_plots()
    g = (p1 + p2) + plot_layout(widths=[1, 2])
    assert g.widths == [1, 2]
    fig = g.draw(figsize=(9, 3))
    try:
        fig.canvas.draw()
        widths = sorted(ax.get_position().width for ax in fig.axes)
        assert widths[1] / widths[0] == pytest.approx(2.0, abs=0.05)
    finally:
        plt.close(fig)


def test_plot_layout_heights_set_row_ratios():
    """`(p1 / p2) + plot_layout(heights=[2, 1])` makes row 0 twice as tall."""
    p1, p2 = _two_simple_plots()
    g = (p1 / p2) + plot_layout(heights=[2, 1])
    assert g.heights == [2, 1]
    fig = g.draw(figsize=(4, 9))
    try:
        fig.canvas.draw()
        heights = sorted(ax.get_position().height for ax in fig.axes)
        assert heights[1] / heights[0] == pytest.approx(2.0, abs=0.05)
    finally:
        plt.close(fig)


def test_plot_layout_widths_set_the_columns():
    """``build_patchwork``: ``widths`` of more than one give the grid its
    columns when ``ncol`` is unset, so two plots under three widths fill
    the first two of three columns (null widths 1, 2 and 3)."""
    p1, p2 = _two_simple_plots()
    g = (p1 + p2) + plot_layout(widths=[1, 2, 3])
    assert g._dims() == (1, 3)
    fig = g.draw(figsize=(7, 5))
    try:
        a, b = (ax.get_position() for ax in fig.axes)
        assert b.width / a.width == pytest.approx(2.0, rel=1e-9)
    finally:
        plt.close(fig)


def test_wrap_plots_widths_kwarg():
    """`wrap_plots(..., widths=[...])` is the alternate path to ratios."""
    p1, p2 = _two_simple_plots()
    g = wrap_plots([p1, p2], ncol=2, widths=[1, 3])
    assert g.widths == [1, 3]


def test_patchwork_faceted_child_axis_label_scoped_to_panel_column():
    """Regression: a faceted plot inside a composition keeps its xlabel
    inside its panel column (not across the whole composed figure).
    """
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "g": ["a", "a", "a", "a", "b", "b", "b", "b"],
        }
    )
    p_single = ggplot(df, aes("x", "y")) + geom_point()
    p_faceted = ggplot(df, aes("x", "y")) + geom_point() + facet_grid("~ g")

    fig = (p_single + p_faceted).draw(figsize=(8, 3))
    try:
        top_supx = getattr(fig, "_supxlabel", None)
        assert top_supx is None or not top_supx.get_text()

        single_ax = fig.axes[0]
        assert xlabel(single_ax) == "x"

        # the faceted plot's title spans its own panels only
        faceted = [a for a in fig.axes[1:] if hasattr(a, "_hea_panel_scales")]
        assert all(xlabel(a) == "x" for a in faceted)
        title = next(
            a for ax in faceted for a in ax.get_children() if a.get_gid() == "xlab-b"
        )
        assert set(title.panel_axes) == set(faceted)
    finally:
        plt.close(fig)


def _patchwork_doc_plots():
    """The four ggplots set up at the top of the patchwork tutorial."""
    from hea import data

    mtcars = data("mtcars")
    p1 = mtcars.ggplot().geom_point(aes("mpg", "disp")).ggtitle("Plot 1")
    p2 = (
        mtcars.ggplot()
        .geom_boxplot(aes("gear", "disp", group="gear"))
        .ggtitle("Plot 2")
    )
    p3 = mtcars.ggplot().geom_point(aes("hp", "wt", colour="mpg")).ggtitle("Plot 3")
    p4 = mtcars.ggplot().geom_bar(aes("gear")).facet_wrap("~cyl").ggtitle("Plot 4")
    return p1, p2, p3, p4


def test_patchwork_doc_ex3_two_plots_compose():
    """Ex 3: ``p1 + p2`` returns an auto-layout grid (1×2 for n=2)."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 + p2
    assert isinstance(g, PlotGrid)
    assert (g.nrow, g.ncol) == (None, None)
    assert g._dims() == (1, 2)
    fig = g.draw()
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)


def test_patchwork_doc_ex4_labs_propagates_to_last_plot():
    """Ex 4: ``p1 + p2 + labs(subtitle = '...')`` adds the labs to the
    last plot in the grid (patchwork's `+`-to-last semantics)."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 + p2 + labs(subtitle="This will appear in the last plot")
    assert isinstance(g, PlotGrid)
    assert "subtitle" not in g.children[0].labels
    assert g.children[1].labels["subtitle"] == "This will appear in the last plot"


def test_patchwork_doc_ex5_four_plots_auto_grid():
    """Ex 5: ``p1 + p2 + p3 + p4`` auto-lays out as a 2×2 grid."""
    p1, p2, p3, p4 = _patchwork_doc_plots()
    g = p1 + p2 + p3 + p4
    assert g._dims() == (2, 2)


def test_patchwork_doc_ex6_layout_nrow_byrow_false():
    """Ex 6: ``+ plot_layout(nrow=3, byrow=FALSE)`` overrides the auto-grid
    and fills column-major."""
    p1, p2, p3, p4 = _patchwork_doc_plots()
    g = p1 + p2 + p3 + p4 + plot_layout(nrow=3, byrow=False)
    assert g.nrow == 3
    assert g.byrow is False
    nrow, ncol = g._dims()
    assert nrow == 3
    assert ncol == 2  # ceil(4 / 3)
    assert g._cell_for(0) == (0, 0)
    assert g._cell_for(1) == (1, 0)
    assert g._cell_for(2) == (2, 0)
    assert g._cell_for(3) == (0, 1)


def test_patchwork_doc_ex7_vertical_compose():
    """Ex 7: ``p1 / p2`` stacks vertically."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 / p2
    assert g.ncol == 1
    assert g._dims() == (2, 1)


def test_patchwork_doc_ex8_nested_h_inside_v():
    """Ex 8: ``p1 | (p2 / p3)`` is a 1×2 horizontal grid whose right cell
    is itself a 2×1 vertical sub-grid."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    g = p1 | (p2 / p3)
    assert g.nrow == 1
    assert len(g.children) == 2
    assert isinstance(g.children[0], type(p1))
    assert isinstance(g.children[1], PlotGrid)
    assert g.children[1].ncol == 1


def test_patchwork_doc_ex9_plot_annotation_title():
    """Ex 9: ``+ plot_annotation(title=...)`` adds a figure-level title
    (gid ``title``)."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    g = (p1 | (p2 / p3)) + plot_annotation(title="The surprising story about mtcars")
    assert g.annotation is not None
    fig = g.draw()
    try:
        titles = [a.labels for a in fig.artists if a.get_gid() == "title"]
        assert titles == [["The surprising story about mtcars"]]
    finally:
        plt.close(fig)


def _collect_tags_from_panel_axes(fig, expected: set[str]) -> list[str]:
    """Block engine: tags ride as figure-level Text artists positioned at
    the upper-left of each leaf's top-margin cell (so they sit ABOVE
    the title rather than colliding with it). Walk ``fig.texts``."""
    return [t.get_text() for t in fig.texts if t.get_text() in expected]


def test_patchwork_doc_ex10_tag_levels_roman():
    """Ex 10: ``+ plot_annotation(tag_levels='I')`` tags each leaf I, II, III."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    g = p1 + p2 + p3 + plot_annotation(tag_levels="I")
    fig = g.draw()
    try:
        tags = _collect_tags_from_panel_axes(fig, {"I", "II", "III"})
        assert tags == ["I", "II", "III"]
    finally:
        plt.close(fig)


def test_patchwork_tag_levels_a_uppercase():
    """``tag_levels='A'`` produces A, B, C, ..."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    g = p1 + p2 + p3 + plot_annotation(tag_levels="A")
    fig = g.draw()
    try:
        tags = sorted(_collect_tags_from_panel_axes(fig, {"A", "B", "C"}))
        assert tags == ["A", "B", "C"]
    finally:
        plt.close(fig)


def test_patchwork_tag_levels_with_prefix_suffix():
    """``tag_prefix='('`` / ``tag_suffix=')'`` wrap each tag."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 + p2 + plot_annotation(tag_levels="A", tag_prefix="(", tag_suffix=")")
    fig = g.draw()
    try:
        tags = sorted(_collect_tags_from_panel_axes(fig, {"(A)", "(B)"}))
        assert tags == ["(A)", "(B)"]
    finally:
        plt.close(fig)


def test_patchwork_tag_levels_explicit_list():
    """A list ``tag_levels=[...]`` is taken literally."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 + p2 + plot_annotation(tag_levels=["foo", "bar"])
    fig = g.draw()
    try:
        tags = sorted(_collect_tags_from_panel_axes(fig, {"foo", "bar"}))
        assert tags == ["bar", "foo"]
    finally:
        plt.close(fig)


def test_patchwork_tag_levels_bad_spec_errors():
    """An unknown spec raises with the list of valid options."""
    p1, p2, _, _ = _patchwork_doc_plots()
    with pytest.raises(ValueError, match="unknown tag_levels"):
        (p1 + p2 + plot_annotation(tag_levels="bogus")).draw()


def test_patchwork_plus_to_last_plot_with_theme():
    """`grid + theme(...)` propagates to the last plot (patchwork ``+`` rule)."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 + p2 + theme(legend_position="top")
    assert isinstance(g, PlotGrid)
    last = g.children[-1]
    assert last.theme.get("legend.position") == "top"
    assert g.children[0].theme.get("legend.position") == "right"


def test_patchwork_plus_to_last_plot_with_layer():
    """`grid + geom_line()` adds a layer to the last plot."""
    p1, p2, _, _ = _patchwork_doc_plots()
    g = p1 + p2 + geom_point(colour="red")
    n_first = len(g.children[0].layers)
    n_last = len(g.children[-1].layers)
    assert n_last == n_first + 1


def test_patchwork_plus_to_last_plot_recurses_into_nested_grid():
    """A nested grid forwards the rhs to the last leaf at the deepest right."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    g = (p1 | (p2 / p3)) + labs(caption="bottom-right caption")
    inner = g.children[1]
    assert inner.children[-1].labels.get("caption") == "bottom-right caption"
    assert "caption" not in g.children[0].labels


def test_plot_layout_overrides_partial():
    """Only non-None fields on PlotLayout take effect; others inherit."""
    p1, p2 = _two_simple_plots()
    base = wrap_plots([p1, p2], ncol=2, widths=[1, 2], heights=[1])
    g = base + plot_layout(widths=[3, 4])
    assert g.widths == [3, 4]
    assert g.heights == [1]
    assert g.ncol == 2


def test_patchwork_figsize_kwarg():
    """`grid.draw(figsize=(W, H))` resizes the composed figure."""
    p1, p2 = _two_simple_plots()
    g = p1 | p2
    fig = g.draw(figsize=(10, 4))
    try:
        size = fig.get_size_inches()
        assert size[0] == pytest.approx(10.0)
        assert size[1] == pytest.approx(4.0)
    finally:
        plt.close(fig)


def test_gg_c11_geom_text_after_stat_count():
    """GG-C11: ``geom_text(aes(label = after_stat(count)), stat = "count")``
    paints the bar count above each bar."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes(x="cyl"))
        + geom_bar()
        + geom_text(aes(label=after_stat("count")), stat="count", vjust=-0.5)
    )
    fig = p.draw()
    try:
        labels = _drawn_labels(fig)
        counts_df = mtcars["cyl"].value_counts().sort("cyl")
        expected = [str(c) for c in counts_df["count"].to_list()]
        assert labels == expected
    finally:
        plt.close(fig)


def test_after_stat_density_with_geom_text():
    """``after_stat("density")`` on a stat that produces a `density` column."""
    import polars as pl

    df = pl.DataFrame({"x": list(range(20))})
    p = ggplot(df, aes(x="x")) + geom_text(
        aes(y=after_stat("density"), label=after_stat("density")),
        stat="density",
    )
    fig = p.draw()
    try:
        assert len(_drawn_labels(fig)) == 512
    finally:
        plt.close(fig)


def test_after_stat_callable_form():
    """``after_stat(callable)`` evaluates the callable against the stat output."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes(x="cyl"))
        + geom_bar()
        + geom_text(
            aes(label=after_stat(lambda d: ["n=" + str(int(c)) for c in d["count"]])),
            stat="count",
            vjust=-0.5,
        )
    )
    fig = p.draw()
    try:
        labels = _drawn_labels(fig)
        assert labels and all(lbl.startswith("n=") for lbl in labels)
    finally:
        plt.close(fig)


def test_after_stat_does_not_evaluate_at_compute_aesthetics():
    """If we evaluated `after_stat("count")` immediately, we'd hit a NameError
    (no `count` column in the raw data). The marker should defer past stat."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes(x="cyl")) + geom_text(
        aes(y=after_stat("count"), label=after_stat("count")),
        stat="count",
    )
    fig = p.draw()
    plt.close(fig)


def test_geom_text_basic_label_aes():
    """geom_text without stat: just place text labels at (x, y)."""
    import polars as pl

    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [1.0, 4.0, 9.0],
            "label": ["a", "b", "c"],
        }
    )
    p = ggplot(df, aes("x", "y", label="label")) + geom_text()
    fig = p.draw()
    try:
        assert _drawn_labels(fig) == ["a", "b", "c"]
    finally:
        plt.close(fig)


def test_default_theme_is_gray_panel():
    """ggplot2's default ``theme_gray`` puts a gray panel + white grid +
    no spines on the plot."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        bg = ax.get_facecolor()
        assert bg[0] == pytest.approx(0.922, abs=0.01)
        assert not any(
            ax.spines[s].get_visible() for s in ("top", "right", "bottom", "left")
        )
    finally:
        plt.close(fig)


def test_gg_c7_theme_bw_overrides_default():
    """GG-C7: ``+ theme_bw()`` switches to white panel + dark-gray border,
    a rectangle along the panel's edges (``panel.border``), the axis lines
    blank."""
    from matplotlib.colors import to_rgba

    from hea.ggplot._util import r_color

    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + theme_bw()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        bg = ax.get_facecolor()
        assert bg[0] == pytest.approx(1.0, abs=0.01)
        border = ax._hea_panel_border
        # ``element_render(theme, "panel.border", fill = NA)``, clipped to
        # the panel as the panel's viewport clips it
        assert border.get_visible() and border.get_facecolor()[3] == 0
        assert border.get_clip_on()
        assert border.get_clip_box().bounds == pytest.approx(ax.bbox.bounds)
        assert border.get_edgecolor() == pytest.approx(to_rgba(r_color("grey20")))
        assert border.get_xy() == (0.0, 0.0)
        assert not any(
            ax.spines[s].get_visible() for s in ("top", "right", "bottom", "left")
        )
    finally:
        plt.close(fig)


def test_panel_border_stays_on_the_panel_past_strips():
    """With strips below the panels (``switch = "x"``) the axis moves out
    past them, but ``panel.border`` stays along the panel's edges."""
    d = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0], "f": list("abab")}
    )
    p = (
        ggplot(d, aes("x", "y"))
        + geom_point()
        + facet_grid(cols="f", switch="x")
        + theme_bw()
    )
    fig = p.draw()
    try:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        panels = [a for a in fig.axes if getattr(a, "_hea_panel_border", None)]
        assert len(panels) == 2
        for ax in panels:
            assert ax.spines["bottom"].get_position()[0] == "outward"
            got = ax._hea_panel_border.get_window_extent(r)
            want = ax.get_window_extent(r)
            assert (got.x0, got.y0, got.x1, got.y1) == pytest.approx(
                (want.x0, want.y0, want.x1, want.y1)
            )
    finally:
        plt.close(fig)


def test_theme_minimal_no_spines_no_panel_bg():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + theme_minimal()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        bg = ax.get_facecolor()
        assert bg[3] == pytest.approx(0.0, abs=0.01)
        assert not any(
            ax.spines[s].get_visible() for s in ("top", "right", "bottom", "left")
        )
    finally:
        plt.close(fig)


def test_theme_classic_bottom_left_spines_only():
    """``theme_classic`` shows bottom + left spines but hides top + right."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + theme_classic()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.spines["bottom"].get_visible()
        assert ax.spines["left"].get_visible()
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
    finally:
        plt.close(fig)


def test_theme_void_blanks_axis_text_and_titles():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + theme_void()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == ""
        assert ylabel(ax) == ""
    finally:
        plt.close(fig)


def test_theme_partial_override_panel_background():
    """``theme(panel_background=element_rect(fill="lightblue"))`` overrides
    only that element; the rest of theme_gray's defaults survive."""
    from matplotlib.colors import to_rgba

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + theme(panel_background=element_rect(fill="lightblue"))
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_facecolor()[:3] == pytest.approx(
            to_rgba("lightblue")[:3], abs=0.01
        )
        assert not any(
            ax.spines[s].get_visible() for s in ("top", "right", "bottom", "left")
        )
    finally:
        plt.close(fig)


def test_theme_blank_clears_element():
    """Adding ``theme(panel_grid_major=element_blank())`` removes major grid."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + theme(panel_grid_major=element_blank())
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        major_grid = ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines()
        visible = [g for g in major_grid if g.get_visible()]
        assert len(visible) == 0
    finally:
        plt.close(fig)


def test_theme_addition_complete_replaces_partial_merges():
    """Complete preset replaces wholesale; ``theme(...)`` merges field-by-field."""
    base = theme_gray()
    overlay = theme(plot_title=element_text(colour="red"))

    merged = base + overlay
    assert merged.get("plot.title").colour == "red"
    assert merged.get("panel.background") is not None  # theme_gray's panel still there

    bw = theme_bw()
    final = merged + bw
    assert final.get("plot.title").colour != "red"


def test_theme_gridlines_below_data_artists():
    """Regression: matplotlib's default puts gridlines above data unless we
    call ``ax.set_axisbelow(True)``. ggplot2 always draws grid behind data."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_axisbelow() is True
        grid_z = [
            g.get_zorder()
            for g in ax.get_xgridlines() + ax.get_ygridlines()
            if g.get_visible()
        ]
        scatter_z = [c.get_zorder() for c in ax.collections]
        assert min(grid_z) < min(scatter_z), (
            f"grid {grid_z} should sit below scatter {scatter_z}"
        )
    finally:
        plt.close(fig)


def test_theme_dot_separated_dict_form():
    """``theme({"panel.background": ...})`` — direct dotted-name form."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + theme({"panel.background": element_rect(fill="#FFE0E0")})
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_facecolor()[0] == pytest.approx(1.0, abs=0.01)  # FF
        assert ax.get_facecolor()[1] == pytest.approx(0.878, abs=0.01)  # E0
    finally:
        plt.close(fig)


def test_scale_size_area_uses_sqrt_scaling():
    """scale_size_area: visual *area* is proportional to the value, so
    radius scales as sqrt — distinct from the linear range mapping."""
    import polars as pl

    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [1.0, 1.0, 1.0, 1.0],
            "v": [0.0, 0.25, 0.5, 1.0],
        }
    )
    p = ggplot(df, aes("x", "y", size="v")) + geom_point() + scale_size_area(max_size=4)
    fig = p.draw()
    try:
        # R's pdf radii: a size-0 point still has its stroke
        r = _point_radii(fig)
        assert r == pytest.approx([0.36, 2.49, 3.37, 4.62], abs=0.01)
    finally:
        plt.close(fig)


def _discrete_df():
    return pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [1, 2, 3, 4, 5, 6],
            "g": ["a", "b", None, "a", "b", "c"],
            "h": ["u", "v", "u", "v", "u", "v"],
        }
    )


def _legend_keys(p):
    """Each legend as ``(title, aesthetics, [(values..., label)])``."""
    from hea.ggplot.build import build
    from hea.ggplot.guides import build_legend_groups

    out = []
    for grp in build_legend_groups(p, build(p)):
        rows = [
            (*(grp.aes_values[a][j] for a in grp.aes_names), lab)
            for j, lab in enumerate(grp.labels)
        ]
        out.append((grp.title, tuple(grp.aes_names), rows))
    return out


def _mapped(p, aes_name):
    from hea.ggplot.build import build

    return build(p).data[0][aes_name].to_list()


def test_discrete_scale_trains_levels_as_discrete_range():
    """scales' ``DiscreteRange``: a Categorical's used levels only (not
    the process-wide pool), an Enum's unused levels dropped unless
    ``drop = FALSE``, NA last; ``map`` sends NA and values outside the
    limits to ``na.value`` (R 4.6.0, ggplot2 4.0.3)."""
    pl.Series(["zebra", "yak"], dtype=pl.Categorical)
    d = _discrete_df()
    cat = d.with_columns(pl.col("h").cast(pl.Categorical))
    assert _legend_keys(ggplot(cat, aes("x", "y", colour="h")) + geom_point()) == [
        ("h", ("colour",), [("#F8766D", "u"), ("#00BFC4", "v")])
    ]
    f = d.with_columns(pl.col("h").cast(pl.Enum(["w", "v", "u"])).alias("f"))
    p = ggplot(f, aes("x", "y", shape="f")) + geom_point()
    assert _mapped(p, "shape") == [17, 16, 17, 16, 17, 16]
    assert _mapped(p + scale_shape(drop=False), "shape") == [15, 17, 15, 17, 15, 17]
    p = ggplot(d, aes("x", "y", colour="h")) + geom_point()
    assert (
        _mapped(p + scale_colour_discrete(limits=["v", "w"]), "colour")
        == [
            "grey50",
            "#F8766D",
        ]
        * 3
    )
    p = ggplot(d, aes("x", "y", colour="g")) + geom_point()
    assert _mapped(p + scale_colour_discrete(na_translate=False), "colour") == [
        "#F8766D",
        "#00BA38",
        None,
        "#F8766D",
        "#00BA38",
        "#619CFF",
    ]


def test_discrete_legend_keys_are_ggplot2s():
    """``Guide$extract_key`` and the legend merge, as ggplot2 4.0.3 makes
    them: the scale's name over ``labs()``, an NA key last with
    ``na.value``, legends merged on title and labels (not on the mapped
    column), breaks within the limits with their labels."""
    d = _discrete_df().with_columns(pl.col("h").alias("h2"))
    base = ggplot(d, aes("x", "y", colour="h")) + geom_point()
    assert _legend_keys(base + labs(colour="A") + scale_colour_discrete(name="B")) == [
        ("B", ("colour",), [("#F8766D", "u"), ("#00BFC4", "v")])
    ]
    assert _legend_keys(ggplot(d, aes("x", "y", colour="g")) + geom_point()) == [
        (
            "g",
            ("colour",),
            [("#F8766D", "a"), ("#00BA38", "b"), ("#619CFF", "c"), ("grey50", "NA")],
        )
    ]
    both = ggplot(d, aes("x", "y", colour="h", shape="h")) + geom_point()
    assert _legend_keys(both) == [
        ("h", ("colour", "shape"), [("#F8766D", 16, "u"), ("#00BFC4", 17, "v")])
    ]
    assert _legend_keys(both + labs(colour="X")) == [
        ("X", ("colour",), [("#F8766D", "u"), ("#00BFC4", "v")]),
        ("h", ("shape",), [(16, "u"), (17, "v")]),
    ]
    two = ggplot(d, aes("x", "y", colour="h", shape="h2")) + geom_point()
    assert _legend_keys(two + labs(colour="T", shape="T")) == [
        ("T", ("colour", "shape"), [("#F8766D", 16, "u"), ("#00BFC4", 17, "v")])
    ]
    assert _legend_keys(base + scale_colour_discrete(breaks=["v"], labels=["VV"])) == [
        ("h", ("colour",), [("#00BFC4", "VV")])
    ]
    assert _legend_keys(base + scale_colour_discrete(limits=["v", "w"])) == [
        ("h", ("colour",), [("#F8766D", "v"), ("#00BFC4", "w")])
    ]
    shape_na = ggplot(d, aes("x", "y", shape="g")) + geom_point()
    assert _legend_keys(shape_na)[0][2][-1] == (None, "NA")


def test_manual_scale_is_ggplot2s():
    """``manual_scale``: named values limit the scale to the data's levels
    among the names; unnamed values with breaks are named by them; too few
    values is an error, and so on, in ggplot2's words."""
    d = _discrete_df()
    p = ggplot(d, aes("x", "y", colour="g")) + geom_point()
    named = p + scale_colour_manual(values={"b": "red", "a": "blue"})
    assert _mapped(named, "colour") == [
        "blue",
        "red",
        "grey50",
        "blue",
        "red",
        "grey50",
    ]
    assert _legend_keys(named) == [
        ("g", ("colour",), [("blue", "a"), ("red", "b"), ("grey50", "NA")])
    ]
    h = ggplot(d, aes("x", "y", colour="h")) + geom_point()
    assert _legend_keys(
        h + scale_colour_manual(values=["red", "blue"], breaks=["v", "u"])
    ) == [("h", ("colour",), [("red", "v"), ("blue", "u")])]
    with pytest.raises(
        ValueError,
        match=r"^Insufficient values in manual scale\. 3 needed but only 2 "
        r"provided\.$",
    ):
        _mapped(p + scale_colour_manual(values=["red", "blue"]), "colour")
    numeric = ggplot(d, aes("x", "y", colour="x")) + geom_point()
    with pytest.raises(
        ValueError,
        match=r"^Continuous value supplied to a discrete scale\.\n"
        r"ℹ Example values: 1, 2, 3, 4, and 5\.$",
    ):
        _mapped(numeric + scale_colour_manual(values=["red", "blue"]), "colour")
    with pytest.warns(
        UserWarning,
        match=r"^No shared levels found between `names\(values\)` of the "
        r"manual scale and the data's colour values\.$",
    ):
        out = _mapped(h + scale_colour_manual(values={"p": "red"}), "colour")
    assert out == ["grey50"] * 6
    with pytest.raises(
        ValueError, match=r"^`breaks` and `labels` must have the same length\.$"
    ):
        scale_colour_discrete(breaks=["a", "b"], labels=["A"])
    with pytest.warns(
        UserWarning,
        match=r"^Continuous limits supplied to discrete scale\.\n"
        r"ℹ Did you mean `limits = factor\(\.\.\.\)` or "
        r"`scale_\*_continuous\(\)`\?$",
    ):
        scale_colour_discrete(limits=[1, 2])


def test_scale_color_brewer_unknown_palette_is_greens():
    """scales' ``pal_name``: an unknown palette warns and is Greens."""
    with pytest.warns(UserWarning, match='^Unknown palette: "NotARealPalette"$'):
        sc = scale_color_brewer(palette="NotARealPalette")
    assert sc.palette(3) == ["#E5F5E0", "#A1D99B", "#31A354"]


def test_geom_smooth_fits_per_group_when_colour_mapped():
    """`aes(colour=species)` + `geom_smooth(method="lm")` → one fitted line
    per species, each in its own colour — not a single fit in the default
    smooth colour."""
    from hea import data as _hea_data

    penguins = _hea_data("penguins", package="palmerpenguins")
    p = ggplot(
        penguins, aes(x="flipper_length_mm", y="body_mass_g", colour="species")
    ) + geom_smooth(method="lm")
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("ignore", UserWarning)  # the NA-removal warning
        fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 3
        line_colors = {ln.get_color() for ln in ax.lines}
        assert len(line_colors) == 3
    finally:
        plt.close(fig)


def test_geom_point_warns_on_missing_values():
    """ggplot2-faithful warning: ``Removed N rows containing missing values
    (`geom_point()`)``."""
    import polars as pl

    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, float("nan"), 4.0],
            "y": [1.0, 2.0, 3.0, float("nan")],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point()
    with pytest.warns(UserWarning, match=r"Removed 2 rows .*`geom_point\(\)`"):
        fig = p.draw()
    plt.close(fig)


def test_geom_point_na_rm_silences_warning():
    """``geom_point(na_rm=True)`` drops NAs without warning, matching ggplot2."""
    import warnings as _w

    import polars as pl

    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, float("nan"), 4.0],
            "y": [1.0, 2.0, 3.0, float("nan")],
        }
    )
    p = ggplot(df, aes("x", "y")) + geom_point(na_rm=True)
    with _w.catch_warnings():
        _w.simplefilter("error")  # any warning fails the test
        fig = p.draw()
    plt.close(fig)


def test_geom_point_scatter_size_uses_pt_per_mm_conversion():
    """The default point (shape 19, size 1.5, stroke 0.5) as R's pdf
    device draws it: radius 1.95 bp, border ``0.71 w``."""
    import polars as pl

    df = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 2, 3]})
    p = ggplot(df, aes("x", "y")) + geom_point()
    fig = p.draw()
    try:
        assert _point_radii(fig)[0] == pytest.approx(1.95, abs=0.01)
        width = fig.axes[0].collections[0].get_linewidths()[0]
        assert round(float(width), 2) == 0.71
    finally:
        plt.close(fig)


def test_aes_color_constant_kwarg_overrides_mapping():
    """`geom_point(colour="red")` (constant) wins over `aes(colour=…)` mapping."""
    import polars as pl
    from matplotlib.colors import to_rgba

    df = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 2, 3], "g": ["a", "b", "c"]})
    p = ggplot(df, aes("x", "y", colour="g")) + geom_point(colour="red")
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert {tuple(c) for c in fc} == {to_rgba("red")}
    finally:
        plt.close(fig)


def test_gg_c9_boxplot_with_jitter():
    """GG-C9: box-and-whisker with jittered points overlaid."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes(x="cyl", y="mpg", group="cyl"))
        + geom_boxplot()
        + geom_jitter(position=position_jitter(width=0.2, seed=42))
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert sum(len(c.get_paths()) for c in _polygon_colls(ax)) == 3
        (offsets,) = [
            c.get_offsets()
            for c in ax.collections
            if c.get_offsets().shape == (len(mtcars), 2)
        ]

        raw_cyl = mtcars["cyl"].to_numpy()
        assert not np.array_equal(offsets[:, 0], raw_cyl)
    finally:
        plt.close(fig)


def test_gg_c8_histogram_pima_diastolic():
    """`ggplot(pima, aes(x=diastolic)) + geom_histogram()` (Faraway p.5)."""
    from hea import data as _hea_data

    pima = _hea_data("pima", package="faraway")
    p = ggplot(pima, aes(x="diastolic")) + geom_histogram()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.patches) == 30
        total = sum(bar.get_height() for bar in ax.patches)
        assert total == len(pima), f"expected {len(pima)} obs, got {total}"
        assert xlabel(ax) == "diastolic"
        assert ylabel(ax) == "count"
    finally:
        plt.close(fig)


def test_stat_density_trim_false_uses_panel_x_range():
    """``trim = False`` (R default) evaluates each group's KDE over the x
    scale's ``dimension()``, so per-group curves share the same grid even
    when their data spans differ; ``trim = True`` over each group's own
    range."""
    import numpy as np
    import polars as pl

    from hea.ggplot.build import build

    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "x": np.concatenate(
                [rng.standard_normal(200) - 5, rng.standard_normal(200) + 5]
            ),
            "grp": [1] * 200 + [2] * 200,
        }
    )
    panel_min = float(df["x"].min())
    panel_max = float(df["x"].max())

    out_default = build(ggplot(df, aes("x", group="grp")) + geom_density()).data[0]
    for g in (1, 2):
        sub = out_default.filter(pl.col("group") == g)
        assert float(sub["x"].min()) == panel_min
        assert float(sub["x"].max()) == panel_max
        assert len(sub) == 512

    out_trim = build(ggplot(df, aes("x", group="grp")) + geom_density(trim=True)).data[
        0
    ]
    for g in (1, 2):
        sub_in = df.filter(pl.col("grp") == g)
        sub_out = out_trim.filter(pl.col("group") == g)
        assert float(sub_out["x"].min()) == float(sub_in["x"].min())
        assert float(sub_out["x"].max()) == float(sub_in["x"].max())


def test_gg_c10_density_pima_diastolic():
    """`ggplot(pima, aes(x=diastolic)) + geom_density()` (Faraway p.5)."""
    from hea import data as _hea_data

    pima = _hea_data("pima", package="faraway")
    p = ggplot(pima, aes(x="diastolic")) + geom_density()
    fig = p.draw()
    try:
        from matplotlib.collections import LineCollection

        ax = fig.axes[0]
        (curves,) = [c for c in ax.collections if isinstance(c, LineCollection)]
        (xy,) = curves.get_segments()
        assert xy.shape == (512, 2)
        assert (xy[:-1, 0] <= xy[1:, 0]).all(), "x grid must be sorted ascending"
        assert (xy[:, 1] >= 0).all(), "density must be non-negative"
        from numpy import trapezoid

        area = trapezoid(xy[:, 1], xy[:, 0])
        assert 0.95 < area < 1.05, f"density should integrate to ≈1, got {area:.4f}"
        assert xlabel(ax) == "diastolic"
        assert ylabel(ax) == "density"
    finally:
        plt.close(fig)


def test_draw_into_existing_axes_via_subplot_mosaic():
    """`draw(ax=ax)` paints into a caller-supplied axes (e.g. ``plt.subplot_mosaic``)."""
    from hea import data as _hea_data

    pima = _hea_data("pima", package="faraway")
    fig, axes = plt.subplot_mosaic([["hist", "scatter"]], figsize=(8, 3))
    try:
        p1 = ggplot(pima, aes(x="diastolic")) + geom_histogram()
        p2 = ggplot(pima, aes(x="diastolic", y="diabetes")) + geom_point()

        returned = p1.draw(ax=axes["hist"])
        assert returned is fig, "draw(ax=) should return the parent Figure"

        p2.draw(ax=axes["scatter"])

        assert len(axes["hist"].patches) == 30
        assert len(axes["scatter"].collections) == 1
        assert xlabel(axes["scatter"]) == "diastolic"
        assert ylabel(axes["scatter"]) == "diabetes"
    finally:
        plt.close(fig)


def test_faraway_p5_scatter_pima_diastolic_diabetes():
    """`ggplot(pima, aes(x=diastolic, y=diabetes)) + geom_point()` (Faraway p.5)."""
    from hea import data as _hea_data

    pima = _hea_data("pima", package="faraway")
    p = ggplot(pima, aes(x="diastolic", y="diabetes")) + geom_point()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        offsets = ax.collections[0].get_offsets()
        assert offsets.shape == (len(pima), 2)
        assert xlabel(ax) == "diastolic"
        assert ylabel(ax) == "diabetes"
    finally:
        plt.close(fig)


def test_labs_overrides_axis_labels():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + labs(x="Weight", y="MPG")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "Weight"
        assert ylabel(ax) == "MPG"
    finally:
        plt.close(fig)


def test_xlab_ylab_shortcuts():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + xlab("X") + ylab("Y")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "X"
        assert ylabel(ax) == "Y"
    finally:
        plt.close(fig)


def test_after_stat_kwarg_form_promotes_into_mapping():
    """``geom_bar(y=after_stat("sqrt(count)"))`` (fluent kwarg form) must
    be equivalent to ``geom_bar(aes(y=after_stat("sqrt(count)")))``.
    Pre-fix, ``_promote_string_aes_params`` didn't recognize ``AfterStat``
    markers as promotable, so the kwarg form silently fell through to
    raw-count rendering. Fluent users shouldn't have to wrap in
    ``aes(...)`` to get the deferred-stat pipeline."""
    df = pl.DataFrame({"x": list("AAABBC")})
    p_kwarg = ggplot(df) + geom_bar(x="x", y=after_stat("sqrt(count)"))
    p_aes = ggplot(df) + geom_bar(aes(x="x", y=after_stat("sqrt(count)")))
    fig_kwarg = p_kwarg.draw()
    fig_aes = p_aes.draw()
    try:
        h_kwarg = sorted(round(p.get_height(), 4) for p in fig_kwarg.axes[0].patches)
        h_aes = sorted(round(p.get_height(), 4) for p in fig_aes.axes[0].patches)
        assert h_kwarg == h_aes
        assert h_aes == [1.0, round(2**0.5, 4), round(3**0.5, 4)]
    finally:
        plt.close(fig_kwarg)
        plt.close(fig_aes)


def test_layer_kwarg_aes_contributes_to_default_axis_labels():
    """Kwarg-style aes on a geom (``geom_bar(x="clarity")``) gets promoted
    into the mapping during build. The label resolver must see that
    promoted view, not the pre-build empty ``layer.mapping`` — otherwise
    plots that route aes through kwargs lose their xlabel."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars) + geom_point(x="wt", y="mpg")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "wt"
        assert ylabel(ax) == "mpg"
    finally:
        plt.close(fig)


def test_labs_none_suppresses_axis_label():
    """``labs(x=None)`` is ggplot2's explicit-suppress form (mirrors
    ``labs(x = NULL)``). Pre-fix, ``labs`` filtered None out as a missing
    kwarg, so suppression was silently ignored — and the consumer would
    have rendered the literal ``"None"`` string had the filter let it
    through. Both ends need to handle None as "render empty"."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + labs(x=None, y=None)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == ""
        assert ylabel(ax) == ""
    finally:
        plt.close(fig)


def test_labs_none_suppress_one_axis_keeps_the_other():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + labs(y=None)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "wt"
        assert ylabel(ax) == ""
    finally:
        plt.close(fig)


def test_ggtitle_sets_axes_title_left_aligned():
    """``ggtitle("Cars")`` is the title row's ``titleGrob`` at the top of
    the table, at the panel's left edge (``plot.title``'s ``hjust = 0``
    across the panel columns), not the figure's."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + ggtitle("Cars")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        (title,) = [a for a in ax.get_children() if a.get_gid() == "title"]
        assert title.labels == ["Cars"]
        assert title.hjust == [0.0]
        left_in = ax.get_position().x0 * fig.get_figwidth()
        assert float(title.x[0]) == pytest.approx(left_in)
    finally:
        plt.close(fig)


def test_ggtitle_with_subtitle_renders_both():
    """Title and subtitle are separate ``titleGrob``s, each in its own
    row and with its own size (title 13.2pt, subtitle 11pt)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + ggtitle("Cars", subtitle="MTcars data")
    )
    fig = p.draw()
    try:
        assert _plot_text(fig, "title") == "Cars"
        assert _plot_text(fig, "subtitle") == "MTcars data"
    finally:
        plt.close(fig)


def test_labs_caption_renders_as_figure_text():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + labs(caption="Source: 1974 Motor Trend")
    )
    fig = p.draw()
    try:
        assert _plot_text(fig, "caption") == "Source: 1974 Motor Trend"
    finally:
        plt.close(fig)


def test_labs_color_aliases_to_colour():
    """``labs(color=...)`` and ``labs(colour=...)`` collapse to the canonical
    key; both at once warn (``rename_aes``) and are invalid labels, as in
    R."""
    assert labs(color="C").labels == {"colour": "C"}
    assert labs(colour="C").labels == {"colour": "C"}
    with (
        pytest.warns(
            UserWarning,
            match="^Duplicated aesthetics after name standardisation: colour$",
        ),
        pytest.raises(
            ValueError,
            match=r"^<ggplot2::labels> object is invalid:\n- labels cannot "
            r"contain duplicate names \(colour\)\.$",
        ),
    ):
        labs(colour="A", color="B")


def test_labs_explicit_overrides_mapping_deparse():
    """``labs(x=...)`` beats the auto-derived label from the aes mapping."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + labs(x="Custom X")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "Custom X"
        assert ylabel(ax) == "mpg"
    finally:
        plt.close(fig)


def test_xlim_two_arg_form_sets_axis_limits():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + xlim(0, 10)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        lo, hi = ax.get_xlim()
        assert lo == pytest.approx(-0.5)
        assert hi == pytest.approx(10.5)
    finally:
        plt.close(fig)


def test_xlim_tuple_form():
    """``xlim((lo, hi))`` works the same as ``xlim(lo, hi)``."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + xlim((0, 10))
    fig = p.draw()
    try:
        lo, hi = fig.axes[0].get_xlim()
        assert (lo, hi) == pytest.approx((-0.5, 10.5))
    finally:
        plt.close(fig)


def test_ylim_sets_y_axis_limits():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + ylim(0, 50)
    fig = p.draw()
    try:
        lo, hi = fig.axes[0].get_ylim()
        assert (lo, hi) == pytest.approx((-2.5, 52.5))
    finally:
        plt.close(fig)


def test_lims_returns_list_and_sets_both_axes():
    """``lims(x=, y=)`` returns a list; ``+ list`` is sugar for adding each item."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + lims(x=(0, 10), y=(0, 50))
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xlim() == pytest.approx((-0.5, 10.5))
        assert ax.get_ylim() == pytest.approx((-2.5, 52.5))
    finally:
        plt.close(fig)


def test_lims_makes_any_aesthetics_scale():
    """ggplot2's ``lims``: ``limits()`` of each argument, so ``colour`` gets
    ``scale_colour_continuous(limits = c(0, 1))``; an aesthetic without a
    scale constructor fails as ``match.fun`` does."""
    (sc,) = lims(colour=(0, 1))
    assert sc.aesthetics == ("colour",)
    assert tuple(sc.limits) == (0, 1)
    with pytest.raises(
        LookupError, match="object 'scale_foo_continuous' of mode 'function'"
    ):
        lims(foo=(0, 1))


def test_xlim_rejects_too_many_args():
    with pytest.raises(ValueError, match="must be a vector of length 2, not length 3"):
        xlim(0, 1, 2)


def test_xlim_reversed_and_discrete():
    """``limits.numeric`` reverses the scale when the first limit is the
    larger; strings give a discrete scale."""
    sc = xlim(10, 0)
    assert sc.transform.name == "reverse"
    assert sc._scale_limits() == (-10.0, 0.0)
    assert ylim(None, 3).transform.name == "identity"
    assert list(xlim("b", "a").limits) == ["b", "a"]


def test_xlim_rejects_wrong_tuple_length():
    with pytest.raises(ValueError, match="length 2"):
        xlim((0, 1, 2))


def test_labs_fluent_method_form():
    """Phase B's auto-install picks up ``labs`` via the exact-name allowlist."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")).geom_point().labs(x="W", y="M").ggtitle("T")
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert xlabel(ax) == "W"
        assert ylabel(ax) == "M"
        assert _plot_text(fig, "title") == "T"
    finally:
        plt.close(fig)


def test_xlim_fluent_method_form():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")).geom_point().xlim(0, 10).ylim(0, 50)
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xlim() == pytest.approx((-0.5, 10.5))
        assert ax.get_ylim() == pytest.approx((-2.5, 52.5))
    finally:
        plt.close(fig)


def _segments(ax) -> list:
    """Every segment drawn on ``ax`` as a LineCollection, as
    ``((x0, y0), (x1, y1))``: GeomSegment's draws, the reference lines'
    included."""
    from matplotlib.collections import LineCollection

    return [
        tuple(tuple(float(v) for v in pt) for pt in seg)
        for c in ax.collections
        if isinstance(c, LineCollection)
        for seg in c.get_segments()
    ]


def test_geom_hline_single_intercept():
    """GeomHline's segment spans the panel's x range: mtcars' wt range
    expanded by 5%, (1.31745, 5.61955)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + geom_hline(yintercept=20)
    fig = p.draw()
    try:
        ((x0, y0), (x1, y1)) = _segments(fig.axes[0])[0]
        assert len(_segments(fig.axes[0])) == 1
        assert (x0, x1) == pytest.approx((1.31745, 5.61955), rel=1e-14)
        assert y0 == y1 == 20.0
    finally:
        plt.close(fig)


def test_geom_hline_multiple_intercepts():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + geom_hline(yintercept=[10, 20, 30])
    )
    fig = p.draw()
    try:
        segs = _segments(fig.axes[0])
        assert [seg[0][1] for seg in segs] == [10.0, 20.0, 30.0]
        assert all(seg[0][1] == seg[1][1] for seg in segs)
    finally:
        plt.close(fig)


def test_geom_vline_single_intercept():
    """GeomVline's segment spans the panel's y range: mpg's range expanded
    by 5%, (9.225, 35.075)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + geom_vline(xintercept=3.5)
    fig = p.draw()
    try:
        segs = _segments(fig.axes[0])
        assert len(segs) == 1
        ((x0, y0), (x1, y1)) = segs[0]
        assert x0 == x1 == 3.5
        assert (y0, y1) == pytest.approx((9.225, 35.075), rel=1e-14)
    finally:
        plt.close(fig)


def test_geom_abline_default_slope_intercept():
    """``geom_abline()`` defaults to y = x, drawn between where it crosses
    the panel's y range widened by its own width: (-2.3, 4.3) for the
    range (-0.1, 2.1)."""
    df = pl.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + geom_abline()
    fig = p.draw()
    try:
        segs = _segments(fig.axes[0])
        assert len(segs) == 1
        ((x0, y0), (x1, y1)) = segs[0]
        assert (x0, x1) == pytest.approx((-2.3, 4.3), rel=1e-14)
        assert (y0, y1) == (x0, x1)
    finally:
        plt.close(fig)


def test_geom_abline_custom_slope_intercept():
    df = pl.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + geom_abline(slope=2, intercept=1)
    fig = p.draw()
    try:
        ((x0, y0), (x1, y1)) = _segments(fig.axes[0])[0]
        assert (y0, y1) == (x0 * 2 + 1, x1 * 2 + 1)
        assert x0 < x1
    finally:
        plt.close(fig)


def test_geom_hline_aes_params_apply_colour_and_linetype():
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + geom_hline(
            yintercept=[1.5, 2.5],
            colour="red",
            linetype="dashed",
        )
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(_segments(ax)) == 2
        (coll,) = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert [tuple(c) for c in coll.get_colors()] == [to_rgba("red")] * 2
        assert all(dashes is not None for _, dashes in coll.get_linestyles())
    finally:
        plt.close(fig)


def test_geom_abline_broadcasts_scalar_against_iterable():
    """Common case: many intercepts, one slope. Scalar broadcasts."""
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + geom_abline(slope=1, intercept=[0, 1, 2])
    )
    fig = p.draw()
    try:
        assert len(_segments(fig.axes[0])) == 3
    finally:
        plt.close(fig)


def test_infinite_positions_are_drawn_at_the_panel_edges():
    """The coord's ``squish_infinite``: ``-Inf`` and ``Inf`` positions are
    drawn at the ends of the panel's range, (0.9, 3.1) on both axes here,
    as ggplot2 draws ``annotate("rect", xmin = -Inf, ...)`` and a label at
    ``x = Inf, y = Inf``."""
    import math

    from matplotlib.collections import PatchCollection

    from hea.ggplot import annotate
    from hea.ggplot.geoms._textgrob import TextGrob

    df = pl.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 3, 2]})
    p = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + annotate(
            "rect", xmin=-math.inf, xmax=2, ymin=-math.inf, ymax=math.inf, alpha=0.2
        )
        + annotate("text", x=math.inf, y=math.inf, label="hi", hjust=1, vjust=1)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = p.draw()
    try:
        ax = fig.axes[0]
        (rect,) = [c for c in ax.collections if isinstance(c, PatchCollection)]
        assert rect.get_paths()[0].vertices.tolist() == [
            [0.9, 0.9],
            [2.0, 0.9],
            [2.0, 3.1],
            [0.9, 3.1],
            [0.9, 0.9],
        ]
        (text,) = [c for c in ax.get_children() if isinstance(c, TextGrob)]
        assert (text.x.tolist(), text.y.tolist()) == ([3.1], [3.1])
    finally:
        plt.close(fig)


def test_geom_abline_mismatched_lengths_errors():
    with pytest.raises(ValueError, match=r"Can't recycle `slope` \(size 2\) to size 3"):
        geom_abline(slope=[1, 2], intercept=[0, 1, 2])


def test_geom_hline_does_not_inherit_main_data():
    """The line layer must not pull rows from the plot's main data — its
    own length is exactly the number of intercepts."""
    mtcars = load_dataset("datasets", "mtcars")  # 32 rows
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + geom_hline(yintercept=20)
    fig = p.draw()
    try:
        assert len(_segments(fig.axes[0])) == 1
    finally:
        plt.close(fig)


def test_geom_hline_fluent_form():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")).geom_point().geom_hline(yintercept=20)
    fig = p.draw()
    try:
        assert len(_segments(fig.axes[0])) == 1
    finally:
        plt.close(fig)


def test_coord_cartesian_default_is_no_op():
    mtcars = load_dataset("datasets", "mtcars")
    p_no_coord = ggplot(mtcars, aes("wt", "mpg")) + geom_point()
    p_default_coord = (
        ggplot(mtcars, aes("wt", "mpg")) + geom_point() + coord_cartesian()
    )
    f1 = p_no_coord.draw()
    f2 = p_default_coord.draw()
    try:
        assert f1.axes[0].get_xlim() == pytest.approx(f2.axes[0].get_xlim())
        assert f1.axes[0].get_ylim() == pytest.approx(f2.axes[0].get_ylim())
    finally:
        plt.close(f1)
        plt.close(f2)


def test_coord_cartesian_xlim_zooms_axis():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + coord_cartesian(xlim=(0, 10))
    fig = p.draw()
    try:
        assert fig.axes[0].get_xlim() == pytest.approx((-0.5, 10.5))
    finally:
        plt.close(fig)


def test_coord_cartesian_overrides_scale_limits():
    """Coord-level limits beat scale-level (ggplot2 semantics — coord wins)."""
    from hea.ggplot import xlim as gg_xlim

    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + gg_xlim(0, 5)
        + coord_cartesian(xlim=(0, 10))
    )
    with pytest.warns(UserWarning, match="Removed 3 rows containing missing values"):
        fig = p.draw()
    try:
        assert fig.axes[0].get_xlim() == pytest.approx((-0.5, 10.5))
    finally:
        plt.close(fig)


def _panel_shape(fig):
    """The panel's height over width in inches, and its data ranges."""
    ax = fig.axes[0]
    b = ax.get_position()
    shape = b.height * fig.get_figheight() / (b.width * fig.get_figwidth())
    return shape, ax.get_xlim(), ax.get_ylim()


def test_coord_fixed_sets_aspect_ratio():
    """``coord_fixed(ratio = 2)``: the panel as tall relative to its width
    as twice its y range over its x range (``CoordCartesian$aspect``)."""
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + coord_fixed(ratio=2)
    fig = p.draw()
    try:
        shape, (x0, x1), (y0, y1) = _panel_shape(fig)
        assert shape == pytest.approx((y1 - y0) / (x1 - x0) * 2, rel=1e-12)
    finally:
        plt.close(fig)


def test_coord_fixed_default_ratio_is_one():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")) + geom_point() + coord_fixed()
    fig = p.draw()
    try:
        shape, (x0, x1), (y0, y1) = _panel_shape(fig)
        assert shape == pytest.approx((y1 - y0) / (x1 - x0), rel=1e-12)
    finally:
        plt.close(fig)


def test_coord_fixed_with_xlim():
    mtcars = load_dataset("datasets", "mtcars")
    p = (
        ggplot(mtcars, aes("wt", "mpg"))
        + geom_point()
        + coord_fixed(ratio=1, xlim=(0, 10))
    )
    fig = p.draw()
    try:
        shape, (x0, x1), (y0, y1) = _panel_shape(fig)
        assert (x0, x1) == pytest.approx((-0.5, 10.5))
        assert shape == pytest.approx((y1 - y0) / (x1 - x0), rel=1e-12)
    finally:
        plt.close(fig)


def test_coord_cartesian_fluent_form():
    mtcars = load_dataset("datasets", "mtcars")
    p = ggplot(mtcars, aes("wt", "mpg")).geom_point().coord_cartesian(xlim=(0, 10))
    fig = p.draw()
    try:
        assert fig.axes[0].get_xlim() == pytest.approx((-0.5, 10.5))
    finally:
        plt.close(fig)


def test_scale_color_hue_assigns_distinct_colors_per_level():
    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "y": [1, 2, 3, 4],
            "g": ["a", "b", "c", "d"],
        }
    )
    p = ggplot(df, aes("x", "y", color="g")) + geom_point() + scale_color_hue()
    fig = p.draw()
    try:
        sc = fig.axes[0].collections[0]
        from matplotlib.colors import to_hex

        rgba = sc.get_facecolors()
        hexes = {to_hex(c) for c in rgba}
        assert len(hexes) == 4
    finally:
        plt.close(fig)


def test_scale_color_hue_direction_reverses_palette():
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3], "g": ["a", "b", "c"]})
    p_fwd = ggplot(df, aes("x", "y", color="g")) + geom_point() + scale_color_hue()
    p_rev = (
        ggplot(df, aes("x", "y", color="g"))
        + geom_point()
        + scale_color_hue(direction=-1)
    )
    f1 = p_fwd.draw()
    f2 = p_rev.draw()
    try:
        from matplotlib.colors import to_hex

        c1 = [to_hex(c) for c in f1.axes[0].collections[0].get_facecolors()]
        c2 = [to_hex(c) for c in f2.axes[0].collections[0].get_facecolors()]
        assert c1 == c2[::-1]
    finally:
        plt.close(f1)
        plt.close(f2)


def test_geom_label_renders_text_with_bbox():
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0], "lbl": ["A", "B"]})
    p = ggplot(df, aes("x", "y", label="lbl")) + geom_label()
    fig = p.draw()
    try:
        assert _drawn_labels(fig) == ["A", "B"]
        (grob,) = _label_grobs(fig.axes[0])
        assert grob.fills == [(1.0, 1.0, 1.0, 1.0)] * 2
    finally:
        plt.close(fig)


def test_geom_label_fill_kwarg_sets_bbox_facecolor():
    df = pl.DataFrame({"x": [1.0], "y": [1.0], "lbl": ["A"]})
    p = ggplot(df, aes("x", "y", label="lbl")) + geom_label(fill="yellow")
    fig = p.draw()
    try:
        from matplotlib.colors import to_rgba

        assert _drawn_labels(fig) == ["A"]
        (grob,) = _label_grobs(fig.axes[0])
        assert grob.fills == [to_rgba("yellow")]
    finally:
        plt.close(fig)


def test_geom_label_fluent_form():
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0], "lbl": ["A", "B"]})
    p = ggplot(df, aes("x", "y", label="lbl")).geom_label()
    fig = p.draw()
    try:
        assert _drawn_labels(fig) == ["A", "B"]
    finally:
        plt.close(fig)


def test_stat_function_explicit_xlim():
    """``xlim`` directly determines the sampled x range."""
    import numpy as np

    df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + stat_function(
        fun=lambda x: x**2, xlim=(-2, 2), n=51
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 1
        xs = ax.lines[0].get_xdata()
        ys = ax.lines[0].get_ydata()
        assert len(xs) == 51
        assert float(np.min(xs)) == pytest.approx(-2.0)
        assert float(np.max(xs)) == pytest.approx(2.0)
        for x, y in zip(xs, ys):
            assert y == pytest.approx(x**2)
    finally:
        plt.close(fig)


def test_stat_function_uses_main_data_xrange_when_xlim_omitted():
    import numpy as np

    df = pl.DataFrame({"x": [0.0, 5.0], "y": [0.0, 25.0]})
    p = ggplot(df, aes("x", "y")) + stat_function(fun=lambda x: 2 * x, n=11)
    fig = p.draw()
    try:
        xs = fig.axes[0].lines[0].get_xdata()
        assert float(np.min(xs)) == pytest.approx(0.0)
        assert float(np.max(xs)) == pytest.approx(5.0)
    finally:
        plt.close(fig)


def test_stat_function_passes_args_through():
    """``args=`` provides additional positional args to ``fun``."""
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + stat_function(
        fun=lambda x, a, b: a * x + b,
        xlim=(0, 1),
        n=11,
        args=(2, 3),
    )
    fig = p.draw()
    try:
        xs = fig.axes[0].lines[0].get_xdata()
        ys = fig.axes[0].lines[0].get_ydata()
        for x, y in zip(xs, ys):
            assert y == pytest.approx(2 * x + 3)
    finally:
        plt.close(fig)


def test_geom_function_alias():
    """``geom_function`` and ``stat_function(geom='line')`` produce equivalent layers."""
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    p1 = ggplot(df, aes("x", "y")) + geom_function(fun=lambda x: x, xlim=(0, 1), n=10)
    p2 = ggplot(df, aes("x", "y")) + stat_function(
        fun=lambda x: x, xlim=(0, 1), n=10, geom="line"
    )
    f1, f2 = p1.draw(), p2.draw()
    try:
        xs1 = f1.axes[0].lines[0].get_xdata()
        xs2 = f2.axes[0].lines[0].get_xdata()
        assert list(xs1) == pytest.approx(list(xs2))
    finally:
        plt.close(f1)
        plt.close(f2)


def test_stat_function_unknown_geom_errors():
    with pytest.raises(ValueError, match=r'^Can\'t find geom called "bogus"\.$'):
        stat_function(fun=lambda x: x, geom="bogus")


def test_guides_none_draws_no_guide():
    """``guides(<aes> = "none")``, its deprecated ``FALSE`` and a scale's
    ``guide = "none"`` leave the scale without a legend or colourbar, as
    ``Guides$setup`` resolves them; ``color`` is ``colour``."""
    import warnings

    from hea.ggplot.build import build
    from hea.ggplot.guides import build_colorbar_specs, build_legend_groups

    d = pl.DataFrame(
        {
            "x": [1.0, 2, 3, 4],
            "y": [1.0, 2, 3, 4],
            "g": ["a", "b", "a", "b"],
            "z": [1.0, 2, 3, 4],
        }
    )

    def n_guides(p):
        b = build(p)
        return len(build_legend_groups(p, b)) + len(build_colorbar_specs(p, b))

    base_d = ggplot(d, aes("x", "y", colour="g")) + geom_point()
    base_c = ggplot(d, aes("x", "y", colour="z")) + geom_point()
    assert n_guides(base_d) == 1 and n_guides(base_c) == 1
    assert n_guides(base_d + guides(colour="none")) == 0
    assert n_guides(base_d + guides(color="none")) == 0
    assert n_guides(base_c + guides(colour="none")) == 0
    assert n_guides(base_c + scale_colour_gradient(guide="none")) == 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert n_guides(base_d + guides(colour=False)) == 0
    assert any("cannot be `FALSE`" in str(x.message) for x in w)


_ELLIPSE_FAILED = "Computation failed in `stat_ellipse()`.\nCaused by error in "


@pytest.mark.parametrize(
    ("y", "w", "type_", "warned"),
    [
        ("c", "y", "t", ["`test.values()`:\n! missing or infinite values in 'x'"]),
        (
            "c",
            "y",
            "norm",
            [
                (
                    "`if (any(wt < 0) || (s <- sum(wt)) == 0) ...`:\n"
                    "! missing value where TRUE/FALSE needed"
                )
            ],
        ),
        ("c", "c - 2", "t", ["`MASS::cov.trob()`:\n! negative weights not allowed"]),
        (
            "c",
            "c - 2",
            "norm",
            ["`stats::cov.wt()`:\n! weights must be non-negative and not all zero"],
        ),
        (
            "x * 2",
            "w",
            "t",
            [None, "`chol.default()`:\n! the leading minor of order 2 is not positive"],
        ),
        (
            "c * 0",
            "w",
            "t",
            [
                (
                    "`if (all(abs(w - w0) < tol)) ...`:\n"
                    "! missing value where TRUE/FALSE needed"
                )
            ],
        ),
        (
            "c * 0",
            "w",
            "euclid",
            ["`chol.default()`:\n! the leading minor of order 1 is not positive"],
        ),
    ],
    ids=[
        "na-weight-t",
        "na-weight-norm",
        "neg-t",
        "neg-norm",
        "collinear",
        "flat-t",
        "flat-euclid",
    ],
)
def test_stat_ellipse_failures_warn_as_r(y, w, type_, warned):
    """ggplot2's warnings when ``calculate_ellipse`` fails (no data for
    the group), the cause's call as rlang shows it: ``cov.trob``'s and
    ``cov.wt``'s checks, an ``if`` on a NaN, ``chol`` of a singular
    shape, after ``cov.trob``'s own "Probable convergence failure"
    (``None`` here). From ggplot2 4.0.3 with MASS 7.3-65."""
    import warnings

    import hea.ggplot as g
    from hea.ggplot.build import build

    df = pl.DataFrame(
        {
            "x": [1.0, 2, 3, 4, 5, 6, 7, 8],
            "y": [0.0, 10, 100, -5, 1000, None, 30, 2],
            "w": [1.0, 2, 1, 1, 3, 1, 1, 2],
            "c": [3.0, 0, 7, 2, 9, 4, 1, 5],
        }
    )
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        ld = build(
            g.ggplot(df, g.aes("x", y, weight=w)) + g.stat_ellipse(type=type_)
        ).data[0]
    assert len(ld) == 0
    expected = [
        "Probable convergence failure" if m is None else _ELLIPSE_FAILED + m
        for m in warned
    ]
    assert [str(x.message) for x in ws] == expected


_MAP = pl.DataFrame(
    {
        "x": [0.0, 1, 1, 0, 1, 2, 2, 1, 2, 3, 2.5, 0.2, 0.8, 0.5],
        "y": [0.0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1.2, 1.2, 1.8],
        "id": list("aaaabbbbccc") + ["a"] * 3,
        "group": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4],
    }
)


def _map_grob(p):
    """The geom_map layer's polygons: their vertices in npc, each
    polygon's fill."""
    import matplotlib.colors as mcolors
    from matplotlib.collections import PathCollection

    ax = p.draw().axes[0]
    coll = next(c for c in ax.collections if isinstance(c, PathCollection))
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    v = np.concatenate([path.vertices[:-1] for path in coll.get_paths()])
    fills = [mcolors.to_hex(c).upper() for c in coll.get_facecolors()]
    plt.close("all")
    return (v[:, 0] - x0) / (x1 - x0), (v[:, 1] - y0) / (y1 - y0), fills


def test_geom_map_draws_ggplot2s_polygons():
    """ggplot2 4.0.3's ``layer_grob``: the map's polygons for the ids in
    both the data and the map, group 4 (id "a") in the first "a" row's
    fill, "z" and "c" left out; under coord_flip the map is swapped and
    its Inf squished to the panel's edge."""
    import hea.ggplot as gg

    d = pl.DataFrame({"g": ["a", "b", "z", "a"], "v": [1.0, 5, 3, 2]})
    base = gg.ggplot(d, gg.aes(map_id="g"))
    x, _, fills = _map_grob(
        base
        + gg.geom_map(gg.aes(fill="v"), map=_MAP, colour="red", linewidth=2)
        + gg.expand_limits(x=_MAP["x"], y=_MAP["y"])
    )
    np.testing.assert_allclose(
        x,
        [0.0455, 0.3485, 0.3485, 0.0455, 0.3485, 0.6515, 0.6515, 0.3485]
        + [0.1061, 0.2879, 0.1970],
        atol=5e-5,
    )
    assert fills == ["#132B43", "#56B1F7", "#132B43"]
    flat = _MAP.with_columns(y=pl.Series([0.0, np.inf] + _MAP["y"].to_list()[2:]))
    x, y, _ = _map_grob(
        base
        + gg.geom_map(gg.aes(fill="v"), map=flat)
        + gg.expand_limits(x=[0, 3], y=[0, 1.8])
        + gg.coord_flip()
    )
    np.testing.assert_allclose(
        x,
        [0.0455, 1.0, 0.5505, 0.5505, 0.0455, 0.0455, 0.5505, 0.5505]
        + [0.6515, 0.6515, 0.9545],
        atol=5e-5,
    )
    np.testing.assert_allclose(
        y,
        [0.0455, 0.3485, 0.3485, 0.0455, 0.3485, 0.6515, 0.6515, 0.3485]
        + [0.1061, 0.2879, 0.1970],
        atol=5e-5,
    )


@pytest.mark.parametrize(
    "bad, msg",
    [
        (1, "`map` must be a data frame, not the number 1."),
        ({"x": [1]}, "`map` must be a data frame, not a list."),
        (
            pl.DataFrame({"x": [1], "y": [2]}),
            "`map` must have the columns `x`, `y`, and `id`.",
        ),
    ],
    ids=["number", "list", "columns"],
)
def test_geom_map_checks_the_map_as_r(bad, msg):
    """ggplot2 4.0.3's ``geom_map(map = )`` errors."""
    import hea.ggplot as gg

    with pytest.raises(Exception) as e:
        gg.geom_map(map=bad)
    assert str(e.value) == msg


def test_geom_map_reads_long_lat_region_as_dollar_does():
    """R's ``map$lat`` (``$.data.frame``) takes the one column whose name
    starts with ``lat``, none when two do: ggplot2 4.0.3 gives the
    columns below."""
    import hea.ggplot as gg

    def cols(m):
        layer = gg.geom_map(map=m)
        return layer.geom_params["map"]

    m = cols(
        pl.DataFrame(
            {"longitude": [0.0, 1, 1], "latitude": [0.0, 0, 1], "regions": ["a"] * 3}
        )
    )
    assert m.columns == ["longitude", "latitude", "regions", "y", "x", "id"]
    m = cols(
        pl.DataFrame(
            {"lat1": [1.0], "lat2": [2.0], "x": [0.0], "y": [0.0], "id": ["a"]}
        )
    )
    assert m.columns == ["lat1", "lat2", "x", "y", "id"]
    assert m["y"].to_list() == [0.0]


def _facet_fig(facet):
    d = pl.DataFrame(
        {
            "x": [1.0, 2, 3, 10, 12, 20],
            "y": [1.0, 2, 3, 4, 5, 6],
            "g": ["a", "a", "b", "b", "c", "c"],
            "h": ["u", "v", "u", "v", "u", "v"],
        }
    )
    return (ggplot(d, aes("x", "y")) + geom_point() + facet).draw()


def _strip_texts(ax, side=None):
    """The texts and angles of the strips drawn on panel ``ax`` (those on
    ``side``, or all), in the order of their lines."""
    out = []
    for artist in ax.get_children():
        gid = artist.get_gid() or ""
        if gid.startswith("strip.text") and (side is None or gid.endswith("." + side)):
            out.append((artist.labels[0], float(artist.rot[0])))
    return out


def _strip(ax, side="top") -> str:
    """The lines of panel ``ax``'s strips on ``side``, one per strip."""
    return "\n".join(text for text, _ in _strip_texts(ax, side))


def _panel_cell(ax) -> tuple[int, int]:
    """The panel's row and column in its facet table, whose gridspec
    holds a gap between every two panels."""
    spec = ax.get_subplotspec()
    return spec.rowspan.start // 2, spec.colspan.start // 2


def _plot_text(fig, gid: str):
    """The text of the plot's title, subtitle or caption (``gid``), None
    when it is not drawn."""
    for ax in fig.axes:
        for artist in ax.get_children():
            if artist.get_gid() == gid:
                return artist.labels[0]
    return None


def test_facet_wrap_strip_position_moves_the_strip():
    """``strip.position = "bottom"``/``"left"``: the strip below or beside
    the panel (``strip.text.y.left`` turned 90°), none on top, and the axis
    on that side moved out past it."""
    for side in ("bottom", "left"):
        fig = _facet_fig(facet_wrap("~g", strip_position=side))
        try:
            for ax in [a for a in fig.axes if a.get_visible()]:
                assert _strip(ax) == ""
                ((text, rot),) = _strip_texts(ax)
                assert text in {"a", "b", "c"}
                assert rot == (90.0 if side == "left" else 0.0)
                assert ax.spines[side].get_position()[0] == "outward"
        finally:
            plt.close(fig)


def test_facet_grid_switch_both_puts_strips_bottom_and_left():
    """``switch = "both"``: column strips under the last row, row strips
    left of the first column."""
    fig = _facet_fig(facet_grid("h ~ g", switch="both"))
    try:
        for ax in [a for a in fig.axes if a.get_visible()]:
            r, c = _panel_cell(ax)
            want = []
            if c == 0:
                want.append((["u", "v"][r], 90.0))
            if r == 1:
                want.append((["a", "b", "c"][c], 0.0))
            assert _strip(ax) == ""
            assert sorted(_strip_texts(ax)) == sorted(want)
    finally:
        plt.close(fig)


def test_facet_wrap_single_panel_has_its_strip():
    """A facet_wrap of one panel still draws its strip, as R does."""
    d = pl.DataFrame({"x": [1.0, 2], "y": [1.0, 2], "g": ["a", "a"]})
    fig = (ggplot(d, aes("x", "y")) + geom_point() + facet_wrap("~g")).draw()
    try:
        (ax,) = [a for a in fig.axes if a.get_visible()]
        assert _strip(ax) == "a"
    finally:
        plt.close(fig)


def test_facet_wrap_polar_hides_only_interior_r_labels():
    """A polar panel's axis is its r axis on the left
    (``CoordPolar$render_axis_v``): an interior one is dropped like a
    Cartesian left axis (only its labels under ``axis.labels =
    "margins"``), and the theta labels stay in every panel."""
    mt = load_dataset("datasets", "mtcars")

    def labels(**kw):
        p = (
            ggplot(mt, aes("wt", "mpg"))
            + geom_point()
            + coord_polar()
            + facet_wrap("~cyl", **kw)
        )
        fig = p.draw(figsize=(7, 3))
        try:
            fig.canvas.draw()
            return [
                (
                    ax.yaxis.get_major_ticks()[0].label1.get_visible(),
                    ax.xaxis.get_major_ticks()[0].label1.get_visible(),
                )
                for ax in fig.axes
                if getattr(ax, "name", None) == "polar"
            ]
        finally:
            plt.close(fig)

    assert labels() == [(True, True), (False, True), (False, True)]
    assert labels(axes="all") == [(True, True)] * 3
    assert labels(axes="all", axis_labels="margins") == [
        (True, True),
        (False, True),
        (False, True),
    ]
    assert labels(scales="free_y") == [(True, True)] * 3


def test_facet_wrap_axes_all_draws_interior_axes():
    """``axes = "all"`` keeps every panel's ticks; with ``axis.labels =
    "margins"`` the interior ones lose only their labels."""

    def ticks(fig):
        out = []
        for ax in [a for a in fig.axes if a.get_visible()]:
            grob = ax._hea_axis_grobs["left"]
            out.append((_panel_cell(ax)[1], grob.get_visible(), grob.draw_labels))
        return sorted(out)

    fig = _facet_fig(facet_wrap("~g"))
    try:
        assert ticks(fig) == [(0, True, True), (1, False, True), (2, False, True)]
    finally:
        plt.close(fig)
    fig = _facet_fig(facet_wrap("~g", axes="all"))
    try:
        assert ticks(fig) == [(0, True, True), (1, True, True), (2, True, True)]
    finally:
        plt.close(fig)
    fig = _facet_fig(facet_wrap("~g", axes="all", axis_labels="margins"))
    try:
        assert ticks(fig) == [(0, True, True), (1, True, False), (2, True, False)]
    finally:
        plt.close(fig)


def test_facet_grid_space_free_sizes_panels_by_their_ranges():
    """``space = "free_x"``: each column as wide as its x range on screen
    (``Facet$init_gtable``)."""
    fig = _facet_fig(facet_grid(". ~ g", scales="free_x", space="free_x"))
    try:
        axes = sorted(
            (a for a in fig.axes if a.get_visible()),
            key=lambda a: a.get_subplotspec().colspan.start,
        )
        widths = [a.get_position().width for a in axes]
        ranges = [abs(a.get_xlim()[1] - a.get_xlim()[0]) for a in axes]
        assert widths[1] / widths[0] == pytest.approx(ranges[1] / ranges[0])
        assert widths[2] / widths[0] == pytest.approx(ranges[2] / ranges[0])
    finally:
        plt.close(fig)


def _panel_and_renderer(fig):
    ax = next(a for a in fig.axes if a.get_label() not in ("<legend>", "<colorbar>"))
    fig.canvas.draw()
    return ax, fig.canvas.get_renderer()


def _label_side(ax, r, axis: str) -> str:
    """The side of the panel the axis's first drawn label is on, from
    where it is drawn ("none" for no labels)."""
    pb = ax.get_window_extent(r)
    for grob in ax._hea_axis_grobs.values():
        if grob.spec.aes != axis or not grob.get_visible():
            continue
        for text in grob.texts:
            if not text.drawn:
                continue
            x, y = text.get_transform().transform((text.x[0], text.y[0]))
            if axis == "x":
                return "top" if y >= pb.y1 - 1 else "bottom"
            return "right" if x >= pb.x1 - 1 else "left"
    return "none"


_AXES_D = pl.DataFrame(
    {
        "x": [1.3, 2.7, 3.1, 4.6, 5.4, 2.2],
        "y": [12.5, 30.1, 18.4, 22.2, 33.9, 10.4],
        "f": ["p", "p", "q", "q", "r", "r"],
    }
)


@pytest.mark.parametrize(
    ("extra", "want"),
    [
        ([], ("bottom", "left")),
        ([scale_x_continuous(position="top")], ("top", "left")),
        ([scale_y_continuous(position="right")], ("bottom", "right")),
        # coord_flip's scale_flip_position: the x scale on top goes right
        ([scale_x_continuous(position="top"), coord_flip()], ("bottom", "right")),
        ([scale_y_continuous(position="right"), coord_flip()], ("top", "left")),
    ],
)
def test_scale_position_draws_the_axis_on_its_side(extra, want):
    """ggplot2 puts the axis and its title on the scale's ``position``
    side (``axis-t``/``xlab-t``, ``axis-r``/``ylab-r`` in the gtable)."""
    p = ggplot(_AXES_D, aes("x", "y")) + geom_point()
    for e in extra:
        p = p + e
    fig = p.draw()
    ax, r = _panel_and_renderer(fig)
    assert (_label_side(ax, r, "x"), _label_side(ax, r, "y")) == want
    titles = {a.get_gid() for a in ax.get_children()}
    assert {"xlab-" + want[0][0], "ylab-" + want[1][0]} <= titles
    plt.close(fig)


def test_guide_none_removes_the_axis_but_not_its_title():
    """A position guide of ``"none"`` (the scale's or ``guides()``'s) draws
    no ticks, labels or line; the title stays (``xlab-b`` is drawn while
    ``axis-b`` is a zeroGrob)."""
    p = (
        ggplot(_AXES_D, aes("x", "y"))
        + geom_point()
        + guides(x="none")
        + scale_y_continuous(guide="none")
        + theme_classic()
    )
    fig = p.draw()
    ax, r = _panel_and_renderer(fig)
    assert _label_side(ax, r, "x") == "none"
    assert _label_side(ax, r, "y") == "none"
    assert xlabel(ax) == "x" and ylabel(ax) == "y"
    assert not ax.spines["bottom"].get_visible()
    assert not ax.spines["left"].get_visible()
    plt.close(fig)


@pytest.mark.parametrize("position", ["left", "right"])
def test_facet_axis_titles_are_on_the_canvas(position):
    """A facet table's y title sits past the tick labels the layout
    reserved room for, on the axis's side, inside the figure."""
    p = (
        ggplot(_AXES_D, aes("x", "y"))
        + geom_point()
        + facet_wrap("~f")
        + scale_y_continuous(position=position)
    )
    fig = p.draw()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    titles = {
        a.label: a.get_window_extent(r)
        for ax in fig.axes
        for a in ax.get_children()
        if (a.get_gid() or "").startswith(("xlab", "ylab"))
    }
    width = fig.bbox.width
    assert 0 <= titles["y"].x0 and titles["y"].x1 <= width
    assert (titles["y"].x0 > width / 2) == (position == "right")
    plt.close(fig)


def test_discrete_scale_position_and_guide():
    """``scale_x_discrete(position = "top")`` draws the axis on top;
    ``guide = "none"`` removes it; numbers as limits warn as
    ``discrete_scale`` does."""
    d = pl.DataFrame({"g": ["a", "b", "c"], "y": [1.0, 3.0, 2.0]})
    fig = (
        ggplot(d, aes("g", "y")) + geom_col() + scale_x_discrete(position="top")
    ).draw()
    ax, r = _panel_and_renderer(fig)
    assert _label_side(ax, r, "x") == "top"
    plt.close(fig)
    fig = (
        ggplot(d, aes("g", "y")) + geom_col() + scale_x_discrete(guide="none")
    ).draw()
    ax, r = _panel_and_renderer(fig)
    assert _label_side(ax, r, "x") == "none"
    plt.close(fig)
    with pytest.warns(
        UserWarning, match="Continuous limits supplied to discrete scale"
    ):
        scale_x_discrete(limits=[1, 2])
    with pytest.raises(ValueError, match='`position` must be one of "left", "right"'):
        scale_y_discrete(position="middle")


# ---------------------------------------------------------------------------
# Fluent ggplot API — entry point + auto-install tests.


@pytest.fixture
def df():
    return hea.tidy.DataFrame({"x": [1, 2, 3, 4], "y": [4.0, 5.0, 6.0, 7.0]})


def test_df_ggplot_returns_ggplot(df):
    """``df.ggplot(aes())`` produces a ``hea.ggplot.core.ggplot``."""
    p = df.ggplot(aes("x", "y"))
    assert isinstance(p, ggplot_class)
    assert p.data is df
    assert p.mapping is not None


def test_df_ggplot_chains_with_plus(df):
    """The ``+ geom_*()`` form keeps working off a fluent entry."""
    p = df.ggplot(aes("x", "y")) + geom_point()
    assert isinstance(p, ggplot_class)
    assert len(p.layers) == 1


def test_df_ggplot_equivalent_to_function_form(df):
    """``df.ggplot(aes())`` and ``ggplot(df, aes())`` produce the same plot shape."""
    p_fluent = df.ggplot(aes("x", "y")) + geom_point()
    p_func = ggplot_class(df, aes("x", "y")) + geom_point()
    assert p_fluent.data is p_func.data
    assert len(p_fluent.layers) == len(p_func.layers)
    assert type(p_fluent.layers[0]) is type(p_func.layers[0])


def test_df_ggplot_chains_through_verbs(df):
    """``df.filter(...).ggplot(aes())`` — the natural tidyverse chain."""
    p = df.filter(hea.tidy.col("x") > 1).ggplot(aes("x", "y")) + geom_point()
    assert isinstance(p, ggplot_class)
    assert p.data.height == 3


def test_df_ggplot_captures_caller_frame_env(df):
    """``aes`` expressions reference user-defined helpers — must be captured."""

    def my_helper(s):
        return s * 2

    p = df.ggplot(aes(x="my_helper(x)", y="y"))
    assert "my_helper" in p.plot_env
    assert p.plot_env["my_helper"] is my_helper


def test_df_ggplot_renders_end_to_end(df):
    """End-to-end smoke test: build → render produces a matplotlib Figure."""
    fig = (df.ggplot(aes("x", "y")) + geom_point()).draw()
    assert fig is not None
    plt.close(fig)


def test_function_form_still_works_after_env_kwarg(df):
    """The ``_env=None`` path must keep the original frame-walk semantics."""

    def helper(s):
        return s + 1

    p = ggplot_class(df, aes(x="helper(x)", y="y"))
    assert "helper" in p.plot_env
    assert p.plot_env["helper"] is helper


def _expected_fluent_names() -> set[str]:
    """Names from ``hea.ggplot.__all__`` that should be installed as methods."""
    return {n for n in hg.__all__ if _should_install_fluent(n)}


def _expected_skipped_names() -> set[str]:
    """Names from ``hea.ggplot.__all__`` that should NOT be installed."""
    return {n for n in hg.__all__ if not _should_install_fluent(n)}


def test_fluent_methods_installed_for_every_addable_name():
    """For every name in ``hea.ggplot.__all__`` that pattern-matches an
    install rule, ``ggplot.<name>`` must exist."""
    expected = _expected_fluent_names()
    missing = {name for name in expected if not hasattr(ggplot_class, name)}
    assert not missing, (
        f"Auto-install missed: {sorted(missing)}\n"
        "Check the install loop in hea/ggplot/core.py:_install_fluent_methods."
    )
    assert len(expected) >= 30


def test_fluent_skip_list_not_installed():
    """Names matching the skip rules must NOT have methods on ``ggplot``."""
    skipped = _expected_skipped_names()
    skipped = skipped - {"theme"}
    leaked = {name for name in skipped if hasattr(ggplot_class, name)}
    assert not leaked, f"These skipped names got installed: {sorted(leaked)}"


def test_should_install_fluent_predicate():
    """Direct unit test of the install/skip predicate."""
    assert _should_install_fluent("geom_point")
    assert _should_install_fluent("stat_smooth")
    assert _should_install_fluent("scale_x_log10")
    assert _should_install_fluent("facet_wrap")
    assert _should_install_fluent("theme_minimal")

    assert not _should_install_fluent("position_dodge")
    assert not _should_install_fluent("element_text")
    assert not _should_install_fluent("after_stat")
    assert not _should_install_fluent("after_scale")
    assert not _should_install_fluent("aes")
    assert not _should_install_fluent("ggplot")
    assert not _should_install_fluent("theme")


def test_fluent_theme_method_works_via_property_handle():
    """``plot.theme(aspect_ratio=1)`` must be equivalent to
    ``plot + theme(aspect_ratio=1)``, even though ``theme`` is not in
    the fluent install loop (the dataclass field shadows class-level
    install)."""
    import polars as pl

    from hea.ggplot import aes, geom_point, theme

    df = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    p_fluent = ggplot_class(df, aes("x", "y")) + geom_point()
    p_fluent = p_fluent.theme(aspect_ratio=1)
    p_plus = ggplot_class(df, aes("x", "y")) + geom_point() + theme(aspect_ratio=1)
    assert p_fluent.theme.elements == p_plus.theme.elements


def test_plot_theme_attribute_access_still_works():
    """Read access (``plot.theme.get(...)``, ``plot.theme.elements``)
    must keep working — many internal code paths and external tests
    rely on it. The handle delegates these via ``__getattr__``."""
    import polars as pl

    from hea.ggplot import aes, geom_point, theme

    df = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    p = ggplot_class(df, aes("x", "y")) + geom_point() + theme(aspect_ratio=2)
    assert p.theme.get("aspect.ratio") == 2
    assert isinstance(p.theme.elements, dict)
    assert p.theme.elements["aspect.ratio"] == 2


@pytest.mark.parametrize(
    "name,call_args,call_kwargs",
    [
        ("geom_point", (), {}),
        ("geom_smooth", (), {"method": "lm"}),
        ("theme_minimal", (), {}),
        ("scale_x_log10", (), {}),
        ("facet_wrap", ("g",), {}),
    ],
)
def test_fluent_method_matches_plus_form(df, name, call_args, call_kwargs):
    """For each representative name, the fluent and ``+`` forms produce
    structurally equivalent plots."""
    df_with_g = df.with_columns(g=hea.tidy.lit("a"))
    fn = getattr(hg, name)

    p_fluent = getattr(df_with_g.ggplot(aes("x", "y")), name)(*call_args, **call_kwargs)
    p_plus = df_with_g.ggplot(aes("x", "y")) + fn(*call_args, **call_kwargs)

    assert isinstance(p_fluent, ggplot_class)
    assert isinstance(p_plus, ggplot_class)
    assert len(p_fluent.layers) == len(p_plus.layers)
    if p_fluent.layers:
        assert type(p_fluent.layers[0]) is type(p_plus.layers[0])


def test_fluent_chain_full(df):
    """A realistic chain: tidyverse → ggplot → fluent layers + theme."""
    p = (
        df.filter(hea.tidy.col("x") > 1)
        .ggplot(aes("x", "y"))
        .geom_point()
        .geom_smooth(method="lm")
        .theme_minimal()
    )
    assert isinstance(p, ggplot_class)
    assert len(p.layers) == 2
    assert p.data.height == 3


def test_fluent_chain_renders(df):
    """End-to-end: a fluent-only chain renders to a Figure."""
    fig = (df.ggplot(aes("x", "y")).geom_point().theme_minimal()).draw()
    assert fig is not None
    plt.close(fig)


def test_fluent_and_plus_interleaved(df):
    """Users can mix the two forms freely."""
    p = (
        df.ggplot(aes("x", "y")).geom_point()
        + geom_smooth(method="lm")
        + theme_minimal()
    )
    assert isinstance(p, ggplot_class)
    assert len(p.layers) == 2


def test_kwargs_form_equals_aes_form(df):
    """``df.ggplot(x="x", y="y")`` ≡ ``df.ggplot(aes(x="x", y="y"))``."""
    p_aes = df.ggplot(aes(x="x", y="y"))
    p_kw = df.ggplot(x="x", y="y")
    assert p_aes.mapping == p_kw.mapping


def test_kwargs_canonicalize_color_to_colour(df):
    """American ``color=`` kwarg canonicalizes to British ``colour``."""
    p = df.ggplot(x="x", y="y", color="g")
    assert p.mapping == aes(x="x", y="y", colour="g")


def test_kwargs_merge_with_aes_kwargs_win(df):
    """When both forms are given, kwargs override matching keys in aes()."""
    p = df.ggplot(aes(x="a", y="b"), x="z")
    assert p.mapping["x"] == "z"
    assert p.mapping["y"] == "b"


def test_top_level_ggplot_accepts_kwargs(df):
    """``ggplot(df, x="x")`` (function form) also accepts kwarg sugar."""
    from hea.ggplot import ggplot

    p1 = ggplot(df, aes(x="x", y="y"))
    p2 = ggplot(df, x="x", y="y")
    assert p1.mapping == p2.mapping


def test_layer_level_x_y_kwargs_work(df):
    """``geom_point(x="x", y="y")`` must not silently lose data. The layer
    factory's narrow aes filter does not list ``x``/``y``, so Layer sweeps
    aes-named keys out of geom_params into aes_params.
    """
    p = df.ggplot().geom_point(x="x", y="y")
    fig = p.draw()
    try:
        assert len(fig.axes[0].collections[0].get_offsets()) == len(df)
    finally:
        plt.close(fig)


def test_layer_level_color_constant_still_means_set(df):
    """``geom_point(color="red")`` — "red" is not a column → still SET."""
    p = df.ggplot(x="x", y="y").geom_point(color="red")
    fig = p.draw()
    try:
        fc = fig.axes[0].collections[0].get_facecolors()
        assert tuple(round(c, 3) for c in fc[0]) == (1.0, 0.0, 0.0, 1.0)
    finally:
        plt.close(fig)


def test_layer_level_color_column_means_map(df):
    """``geom_point(color="g")`` where "g" is a column → MAP via promotion."""
    df_g = df.with_columns(g=hea.tidy.lit("a"))
    p = df_g.ggplot(x="x", y="y").geom_point(color="g")
    from hea.ggplot.build import build

    bo = build(p)
    assert bo.layer_mappings[0].get("colour") == "g"
    assert bo.labels.get("colour") == "g"


def test_layer_level_callable_kwarg_promotes_to_mapping():
    """Regression: ``geom_boxplot(group=cut_width(col("carat"), 0.1))``
    (no ``aes()`` wrapper) used to broadcast the closure as a 1-row
    Object column, silently collapsing the boxplot to a single box.
    Callables now promote into the mapping just like column-name strings
    and ``pl.Expr`` do — so the bare-kwarg form matches ``aes(group=...)``.
    """
    import numpy as np

    from hea.ggplot.build import build
    from hea.tidy import col, cut_width

    rng = np.random.default_rng(0)
    df = hea.tidy.DataFrame(
        {
            "carat": rng.uniform(0.2, 2.5, 200),
            "price": rng.uniform(200, 2000, 200),
        }
    )

    p_kw = df.ggplot(x="carat", y="price").geom_boxplot(
        group=cut_width(col("carat"), 0.1),
    )
    p_aes = df.ggplot(x="carat", y="price").geom_boxplot(
        aes(group=cut_width(col("carat"), 0.1)),
    )
    # both axes continuous: ggplot2's StatBoxplot picks x, with a warning
    with pytest.warns(UserWarning, match="Orientation is not uniquely specified"):
        bo_kw = build(p_kw)
    with pytest.warns(UserWarning, match="Orientation is not uniquely specified"):
        bo_aes = build(p_aes)
    assert len(bo_kw.data[0]) == len(bo_aes.data[0])
    assert len(bo_kw.data[0]) > 1, "callable kwarg collapsed to a single row"
    assert bo_kw.data[0]["group"].dtype == bo_aes.data[0]["group"].dtype


def test_cut_width_accepts_bare_column_name():
    """``cut_width("carat", 0.1)`` should work the same as
    ``cut_width(col("carat"), 0.1)`` — symmetric with ``fct_*`` and
    documented as supported in :mod:`cuts`."""
    import numpy as np

    from hea.ggplot.build import build
    from hea.tidy import col, cut_width

    rng = np.random.default_rng(0)
    df = hea.tidy.DataFrame(
        {
            "carat": rng.uniform(0.2, 2.5, 200),
            "price": rng.uniform(200, 2000, 200),
        }
    )

    p_str = df.ggplot(x="carat", y="price").geom_boxplot(
        aes(group=cut_width("carat", 0.1)),
    )
    p_col = df.ggplot(x="carat", y="price").geom_boxplot(
        aes(group=cut_width(col("carat"), 0.1)),
    )
    # both axes continuous: ggplot2's StatBoxplot picks x, with a warning
    with pytest.warns(UserWarning, match="Orientation is not uniquely specified"):
        bo_str = build(p_str)
    with pytest.warns(UserWarning, match="Orientation is not uniquely specified"):
        bo_col = build(p_col)
    assert len(bo_str.data[0]) == len(bo_col.data[0])
    assert bo_str.data[0]["group"].to_list() == bo_col.data[0]["group"].to_list()


# ---------------------------------------------------------------------------
# Tests for ``coord_polar()`` — Stage 1 wiring + theta rescale.
#
# Covers construction, dispatch, fluent form, the three axes-creation
# paths in ``_render_single`` and the block engine's ``_render_leaf_cell``,
# the ``_apply_spines`` polar guard (theme regression), the ordinal-x →
# [0, 2π] rescale, and the continuous-x no-op case (radian data).


def test_coord_polar_defaults():
    c = coord_polar()
    assert isinstance(c, CoordPolar)
    assert c.theta == "x"
    assert c.start == 0.0
    assert c.direction == 1
    assert c.clip == "on"
    assert c.is_linear is False


def test_coord_polar_overrides():
    c = coord_polar(theta="y", start=math.pi / 2, direction=-1, clip="off")
    assert c.theta == "y"
    assert c.start == math.pi / 2
    assert c.direction == -1
    assert c.clip == "off"


def test_coord_polar_plus_dispatch_sets_coordinates():
    df = pl.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar(start=math.pi / 2)
    assert isinstance(p.coordinates, CoordPolar)
    assert p.coordinates.start == math.pi / 2


def test_coord_polar_fluent_form_works():
    """The fluent install loop matches ``coord_*`` prefix — verify it's wired."""
    df = hea.tidy.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    p = df.ggplot(aes("x", "y")).geom_point().coord_polar(start=math.pi / 2)
    assert isinstance(p.coordinates, CoordPolar)
    assert p.coordinates.start == math.pi / 2


def test_coord_polar_creates_polar_axes_standalone():
    df = pl.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar()
    fig = p.draw()
    try:
        assert fig.axes[0].name == "polar"
    finally:
        plt.close(fig)


def test_coord_polar_default_puts_zero_at_top():
    """``coord_polar()`` with defaults — theta=0 sits at 12 o'clock,
    matching ggplot2. matplotlib's polar default is east, so the
    internal offset is π/2.
    """
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar()
    fig = p.draw()
    try:
        assert fig.axes[0].get_theta_offset() == pytest.approx(math.pi / 2)
    finally:
        plt.close(fig)


def test_coord_polar_start_rotates_in_direction():
    """``start`` rotates the zero point in the user-chosen direction.
    With ``direction=1`` (CW), ``start=π/2`` sweeps zero from top to
    3 o'clock; matplotlib's internal offset drops to 0 (east).
    """
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar(start=math.pi / 2)
    fig = p.draw()
    try:
        assert fig.axes[0].get_theta_offset() == pytest.approx(0.0)
    finally:
        plt.close(fig)


def test_coord_polar_direction_negates_for_matplotlib():
    """ggplot2's ``direction=1`` (CW) is matplotlib's ``set_theta_direction(-1)``."""
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]})
    p_cw = ggplot(df, aes("x", "y")) + geom_point() + coord_polar(direction=1)
    fig_cw = p_cw.draw()
    try:
        assert fig_cw.axes[0].get_theta_direction() == -1
    finally:
        plt.close(fig_cw)

    p_ccw = ggplot(df, aes("x", "y")) + geom_point() + coord_polar(direction=-1)
    fig_ccw = p_ccw.draw()
    try:
        assert fig_ccw.axes[0].get_theta_direction() == 1
    finally:
        plt.close(fig_ccw)


def test_coord_polar_via_subplotspec():
    """``plot.draw(subplotspec=spec)`` — patchwork / mosaic integration path.
    Hits ``render._render_single``'s ``subplotspec`` branch (not the block
    engine), so the projection arg must be passed to ``fig.add_subplot``.
    """
    from matplotlib.gridspec import GridSpec

    df = pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar()

    fig = plt.figure()
    try:
        gs = GridSpec(1, 1, figure=fig)
        p.draw(subplotspec=gs[0, 0])
        assert any(ax.name == "polar" for ax in fig.axes)
    finally:
        plt.close(fig)


def test_coord_polar_raises_on_cartesian_ax():
    """Passing a Cartesian ``ax=`` with ``coord_polar()`` is a silent
    bug producer; we raise explicitly."""
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar()
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match="polar axes"):
            p.draw(ax=ax)
    finally:
        plt.close(fig)


def test_coord_polar_accepts_polar_ax():
    df = pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar()
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    try:
        out = p.draw(ax=ax)
        assert out is fig
        assert ax.name == "polar"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("theme_factory", [theme_minimal, theme_bw])
def test_coord_polar_does_not_crash_under_themes(theme_factory):
    """Without the polar guard in ``_apply_spines``, ``ax.spines['top']``
    raises ``KeyError`` on polar axes — every themed polar plot would
    crash. Verify the guard."""
    df = pl.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 1.0, 1.0]})
    p = ggplot(df, aes("x", "y")) + geom_point() + coord_polar() + theme_factory()
    fig = p.draw()
    plt.close(fig)


def test_rescale_theta_continuous_two_pi_is_noop():
    """Data already in [0, 2π] (radians) — factor should be 1.0."""
    c = coord_polar()
    df = pl.DataFrame({"x": [0.0, math.pi, 2 * math.pi], "y": [1.0, 1.0, 1.0]})
    out = c.rescale_theta(df, (0.0, 2 * math.pi))
    np.testing.assert_allclose(out["x"].to_numpy(), df["x"].to_numpy())


def test_rescale_theta_continuous_degrees_to_radians():
    """Degree-like data [0, 360] should remap to [0, 2π]."""
    c = coord_polar()
    df = pl.DataFrame({"x": [0.0, 90.0, 180.0, 360.0]})
    out = c.rescale_theta(df, (0.0, 360.0))
    expected = [0.0, math.pi / 2, math.pi, 2 * math.pi]
    np.testing.assert_allclose(out["x"].to_numpy(), expected)


def test_rescale_theta_rescales_width():
    """Bar widths must scale by the same multiplicative factor."""
    c = coord_polar()
    df = pl.DataFrame({"x": [0.0, 7.0], "width": [1.0, 1.0]})
    out = c.rescale_theta(df, (0.0, 7.0))
    np.testing.assert_allclose(out["width"].to_numpy(), [2 * math.pi / 7] * 2)


def test_rescale_theta_rescales_xmin_xmax_xend():
    c = coord_polar()
    df = pl.DataFrame(
        {
            "x": [0.0, 1.0],
            "xmin": [0.0, 0.5],
            "xmax": [1.0, 1.5],
            "xend": [0.5, 1.0],
        }
    )
    out = c.rescale_theta(df, (0.0, 1.0))
    np.testing.assert_allclose(out["xmax"].to_numpy(), [2 * math.pi, 3 * math.pi])
    np.testing.assert_allclose(out["xend"].to_numpy(), [math.pi, 2 * math.pi])


def test_rescale_theta_zero_span_returns_df():
    c = coord_polar()
    df = pl.DataFrame({"x": [1.0, 1.0]})
    assert c.rescale_theta(df, (1.0, 1.0)) is df


def test_coord_polar_bar_chart_renders_wedges_for_each_ordinal_level():
    """Eight ordinal levels → eight wedges spanning the circle evenly.
    Equivalent to ggplot2's ``ggplot(diamonds) + geom_bar(aes(clarity)) +
    coord_polar()``. With ``width=1``, each wedge's angular width should
    be the rescaled per-category slot."""
    df = pl.DataFrame({"cat": ["A", "B", "C", "D"] * 5})
    p = ggplot(df, aes(x="cat")) + geom_bar(width=1) + coord_polar()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.name == "polar"
        assert len(ax.patches) == 4
        thetas = sorted(p.get_x() + p.get_width() / 2 for p in ax.patches)
        assert thetas[-1] - thetas[0] > math.pi
    finally:
        plt.close(fig)


def test_coord_polar_continuous_x_keeps_radians_data():
    """Continuous x in [0, 2π] feeds polar directly — the radian-data
    canonical recipe. Each point's data stays at its angular position."""
    angles = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    df = pl.DataFrame({"theta": angles.tolist(), "r": [1.0] * 8})
    p = (
        ggplot(df, aes(x="theta", y="r"))
        + geom_point()
        + coord_polar(start=math.pi / 2)
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.name == "polar"
        coll = ax.collections[0]
        assert len(coll.get_offsets()) == 8
    finally:
        plt.close(fig)


def test_coord_polar_suppresses_axis_titles_by_default():
    """Polar auto-suppresses the x/y axis titles. Tick labels around the
    rim already carry the per-axis context, and matplotlib's default
    ylabel placement at 9 o'clock collides with the 180° tick label.
    Matches ggplot2's coord_polar conventions."""
    df = pl.DataFrame({"clarity": list("ABCDEFGH") * 5})
    p = ggplot(df, aes(x="clarity")) + geom_bar() + coord_polar()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xlabel() == ""
        assert ax.get_ylabel() == ""
    finally:
        plt.close(fig)


def test_coord_polar_labs_opts_axis_titles_back_in():
    """``labs(x="...", y="...")`` overrides the polar auto-suppress."""
    from hea.ggplot import labs

    df = pl.DataFrame({"clarity": list("ABCDEFGH") * 5})
    p = (
        ggplot(df, aes(x="clarity"))
        + geom_bar()
        + coord_polar()
        + labs(x="Clarity", y="Count")
    )
    fig = p.draw()
    try:
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Clarity"
        assert ax.get_ylabel() == "Count"
    finally:
        plt.close(fig)


def test_coord_polar_ordinal_bars_tile_full_circle_without_seam_gap():
    """N ordinal levels with ``width=1`` bars should tile the full
    circle — bar 0 and bar N-1 must meet at the seam. ScaleOrdinal's
    discrete expansion padding (which Cartesian needs to keep bars off
    axis edges) leaves an empty wedge at the 0/2π join when used as a
    polar rescale span; ``_polar_x_range`` drops the expansion for
    ordinal-on-polar so positions [0..n-1] map cleanly into 2π."""
    n = 8
    df = pl.DataFrame({"cat": [chr(ord("A") + i) for i in range(n)] * 5})
    p = ggplot(df, aes(x="cat")) + geom_bar(width=1) + coord_polar()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        centers = sorted(p.get_x() + p.get_width() / 2 for p in ax.patches)
        spacings = [centers[i + 1] - centers[i] for i in range(n - 1)]
        seam_spacing = (2 * math.pi - centers[-1]) + centers[0]
        expected = 2 * math.pi / n
        assert all(abs(s - expected) < 1e-9 for s in spacings)
        assert abs(seam_spacing - expected) < 1e-9
    finally:
        plt.close(fig)


def test_coord_polar_continuous_rose_pins_angular_range_to_two_pi():
    """A rose-style chart: N wedges at theta = k·2π/N (k = 0..N-1).
    Data trains the x-scale to ``[0, ~2π·(N-1)/N)``, not exactly 2π
    because the last sample is excluded. matplotlib polar's
    ``set_xticks`` auto-extends xlim past the trained max — without
    re-pinning xlim, the polar projection collapses to a near-vertical
    sliver. Verify the angular axis spans the full circle."""
    n = 18
    beta = np.linspace(0, 2 * math.pi, n, endpoint=False).tolist()
    df = pl.DataFrame({"theta": beta, "h": [1.0] * n})
    p = ggplot(df, aes("theta", "h")) + geom_col(width=2 * math.pi / n) + coord_polar()
    fig = p.draw()
    try:
        ax = fig.axes[0]
        lo, hi = ax.get_xlim()
        assert lo == pytest.approx(0.0)
        assert hi == pytest.approx(2 * math.pi, abs=1e-6)
        assert len(ax.patches) == n
    finally:
        plt.close(fig)


def test_coord_polar_composes_with_coord_flip_via_patchwork():
    """``bar.coord_flip() | bar.coord_polar()`` — Cartesian and polar in
    the same figure. Each leaf needs its own projection."""
    df = hea.tidy.DataFrame({"clarity": list("ABCDEFGH") * 10})
    bar = df.ggplot().geom_bar(x="clarity", width=1)
    composite = bar.coord_flip() | bar.coord_polar()
    fig = composite.draw()
    try:
        panel_axes = [ax for ax in fig.axes if ax.name in ("rectilinear", "polar")]
        names = sorted(ax.name for ax in panel_axes)
        assert names == ["polar", "rectilinear"]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Pin behaviour of `hea.ggplot._block` — the per-plot block engine.
#
# Two kinds of tests here:
#
# * **Measurement** — ``measure_block`` returns sensible margin sizes given
#   the plot's labels/scales. We don't pin exact inches (font-dependent);
#   we pin invariants like "title set → margin_top > 0".
#
# * **Layout** — after ``render_block``, the panel ``Axes``' figure-relative
#   bbox matches the block's margin allocation, so composition (Phase C)
#   can rely on it.


def _simple_plot(**labs_kw) -> ggplot:
    df = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    p = ggplot(df, aes("x", "y")) + geom_point()
    if labs_kw:
        p = p + labs(**labs_kw)
    return p


def test_measure_no_labels_has_minimal_top_margin():
    """A plot with no title, top axis or top legend has only
    ``plot.margin``'s top above its panel (5.5pt in theme_grey)."""
    p = _simple_plot()
    block = measure_block(p, build(p))
    assert block.margin_top_in == pytest.approx(5.5 / 72.27)


def test_measure_title_grows_top_margin():
    p_no = _simple_plot()
    p_yes = _simple_plot(title="A title")
    a = measure_block(p_no, build(p_no))
    b = measure_block(p_yes, build(p_yes))
    assert b.margin_top_in > a.margin_top_in


def test_measure_subtitle_grows_top_margin_more():
    p_t = _simple_plot(title="A title")
    p_ts = _simple_plot(title="A title", subtitle="A subtitle")
    a = measure_block(p_t, build(p_t))
    b = measure_block(p_ts, build(p_ts))
    assert b.margin_top_in > a.margin_top_in


def test_measure_caption_grows_bottom_margin():
    p_no = _simple_plot()
    p_yes = _simple_plot(caption="Source: nowhere")
    a = measure_block(p_no, build(p_no))
    b = measure_block(p_yes, build(p_yes))
    assert b.margin_bottom_in > a.margin_bottom_in


def test_measure_ylab_grows_left_margin():
    """A y title takes its ``titleGrob``'s width, an empty one too (one
    line's height turned, as in R); only no title (``NULL``) takes
    none."""
    p_none = _simple_plot(y=None)
    p_blank = _simple_plot(y="")
    p_default = _simple_plot()
    a, b, c = (measure_block(q, build(q)) for q in (p_none, p_blank, p_default))
    assert c.margin_left_in > a.margin_left_in
    assert b.margin_left_in == pytest.approx(c.margin_left_in)


def test_measure_blank_xlab_shrinks_bottom_margin():
    """No x title (``NULL``) drops the title's row of the bottom margin;
    an empty one keeps it."""
    p_default = _simple_plot()  # default xlabel = column name "x"
    p_none = _simple_plot(x=None)
    p_blank = _simple_plot(x="")
    a, b, c = (measure_block(q, build(q)) for q in (p_default, p_none, p_blank))
    assert a.margin_bottom_in > b.margin_bottom_in
    assert c.margin_bottom_in == pytest.approx(a.margin_bottom_in)


def test_measure_facet_wrap_panel_grid_dims():
    """A facet_wrap plot's block reports the facet grid dims."""
    df = pl.DataFrame(
        {"g": ["a", "b", "c"] * 4, "x": list(range(12)), "y": list(range(12))}
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + facet_wrap("g")
    block = measure_block(p, build(p))
    assert (block.panel_grid_rows, block.panel_grid_cols) == (1, 3)


def test_measure_no_facet_panel_grid_is_one_one():
    p = _simple_plot()
    block = measure_block(p, build(p))
    assert (block.panel_grid_rows, block.panel_grid_cols) == (1, 1)


def test_render_block_panel_bbox_matches_margins():
    """After render, panel's figure-relative bbox respects block margins."""
    p = _simple_plot(title="t", x="xlab", y="ylab", caption="caption")
    bo = build(p)
    block = measure_block(p, bo)
    fig_w, fig_h = default_figsize_for(block)
    fig = plt.figure(figsize=(fig_w, fig_h))
    try:
        render_block(p, bo, block, fig=fig)
        ax = block.panel_axes[0]
        fig.canvas.draw()
        bbox = ax.get_position()  # in figure-relative coords

        expected_left = block.margin_left_in / fig_w
        expected_bottom = block.margin_bottom_in / fig_h
        expected_right = 1 - block.margin_right_in / fig_w
        expected_top = 1 - block.margin_top_in / fig_h

        assert bbox.x0 == pytest.approx(expected_left, abs=1e-3)
        assert bbox.y0 == pytest.approx(expected_bottom, abs=1e-3)
        assert bbox.x1 == pytest.approx(expected_right, abs=1e-3)
        assert bbox.y1 == pytest.approx(expected_top, abs=1e-3)
    finally:
        plt.close(fig)


def test_render_block_facet_creates_n_panel_axes():
    df = pl.DataFrame(
        {"g": ["a", "b", "c"] * 4, "x": list(range(12)), "y": list(range(12))}
    )
    p = ggplot(df, aes("x", "y")) + geom_point() + facet_wrap("g")
    bo = build(p)
    block = measure_block(p, bo)
    fig_w, fig_h = default_figsize_for(block)
    fig = plt.figure(figsize=(fig_w, fig_h))
    try:
        render_block(p, bo, block, fig=fig)
        assert len(block.panel_axes) == 3
        fig.canvas.draw()
        for ax in block.panel_axes:
            bbox = ax.get_position()
            assert bbox.x0 >= block.margin_left_in / fig_w - 1e-3
            assert bbox.x1 <= 1 - block.margin_right_in / fig_w + 1e-3

    finally:
        plt.close(fig)


def test_draw_uses_block_engine_no_extra_axes():
    """Standalone draw() returns a fig with only panel + (optional) colorbar
    axes — no decoration axes from the block infrastructure."""
    p = _simple_plot(title="title", caption="caption")
    fig = p.draw()
    try:
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)


def test_draw_respects_user_figsize():
    p = _simple_plot()
    fig = p.draw(figsize=(8, 5))
    try:
        assert fig.get_figwidth() == pytest.approx(8.0)
        assert fig.get_figheight() == pytest.approx(5.0)
    finally:
        plt.close(fig)


def test_draw_respects_user_width_height_in_cm():
    p = _simple_plot()
    fig = p.draw(width=20, height=15, units="cm")
    try:
        assert fig.get_figwidth() == pytest.approx(20 / 2.54, abs=1e-3)
        assert fig.get_figheight() == pytest.approx(15 / 2.54, abs=1e-3)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Pin behaviour of `hea.ggplot._measure`.
#
# We don't pin pixel-exact widths (font rendering varies across matplotlib
# versions). We pin invariants: empty → 0, longer text → wider, bigger
# fontsize → bigger size, rotation swaps width/height.


def test_empty_text_is_zero():
    assert m.text_size_in("") == (0.0, 0.0)
    assert m.text_size_in(None) == (0.0, 0.0)


def test_longer_text_is_wider():
    short_w, _ = m.text_size_in("hi")
    long_w, _ = m.text_size_in("hello world this is longer")
    assert long_w > short_w


def test_bigger_fontsize_grows_both_dims():
    w_small, h_small = m.text_size_in("ABC", fontsize=8.0)
    w_big, h_big = m.text_size_in("ABC", fontsize=24.0)
    assert w_big > w_small
    assert h_big > h_small


def test_rotation_swaps_width_and_height():
    w0, h0 = m.text_size_in("hello", rotation=0.0)
    w90, h90 = m.text_size_in("hello", rotation=90.0)
    assert w90 == pytest.approx(h0, rel=0.10)
    assert h90 == pytest.approx(w0, rel=0.10)


def test_text_block_zero_for_empty_lines():
    assert m.text_block_size_in([]) == (0.0, 0.0)
    assert m.text_block_size_in(["", None, ""]) == (0.0, 0.0)


def test_text_block_height_scales_with_lines():
    one_w, one_h = m.text_block_size_in(["one"])
    three_w, three_h = m.text_block_size_in(["one", "two", "three"])
    assert three_h > 2.5 * one_h
    assert three_w >= one_w


def test_max_label_width_picks_widest():
    w = m.max_label_width_in(["a", "abc", "abcdefg", "ab"])
    w_widest, _ = m.text_size_in("abcdefg", fontsize=m.AXIS_TEXT_SIZE_PT)
    assert w == pytest.approx(w_widest)


def test_max_label_width_empty_is_zero():
    assert m.max_label_width_in([]) == 0.0


# ---------------------------------------------------------------------------
# Structural tests for the patchwork-gtable engine: panel alignment.
#
# The whole point of the rewrite is to align panels across siblings even
# when their decorations differ in size. These tests assert the panel
# ``Axes`` bboxes line up — failure means a colorbar/title/etc. on one
# sibling has squeezed its panel relative to the others.


def _mtcars() -> pl.DataFrame:
    from hea import data

    return (
        data("mtcars").to_polars()
        if hasattr(data("mtcars"), "to_polars")
        else data("mtcars")
    )


def _panel_bboxes(fig) -> list:
    """Return panel-axes bboxes (figure-relative)."""
    fig.canvas.draw()
    return [ax.get_position() for ax in fig.axes if ax.get_position().width > 0.05]


def test_horizontal_compose_panels_share_top_and_bottom():
    """``p1 | p2``: both panels in the same row → top and bottom edges
    align (panel y-extents identical)."""
    p1, p2, _, _ = _patchwork_doc_plots()
    fig = (p1 | p2).draw(figsize=(8, 3))
    try:
        boxes = _panel_bboxes(fig)
        assert len(boxes) == 2
        b1, b2 = boxes
        assert b1.y0 == pytest.approx(b2.y0, abs=1e-3)
        assert b1.y1 == pytest.approx(b2.y1, abs=1e-3)
    finally:
        plt.close(fig)


def test_vertical_compose_panels_share_left_and_right():
    """``p1 / p2``: both panels in the same column → left and right edges
    align."""
    p1, p2, _, _ = _patchwork_doc_plots()
    fig = (p1 / p2).draw(figsize=(4, 6))
    try:
        boxes = _panel_bboxes(fig)
        assert len(boxes) == 2
        b1, b2 = boxes
        assert b1.x0 == pytest.approx(b2.x0, abs=1e-3)
        assert b1.x1 == pytest.approx(b2.x1, abs=1e-3)
    finally:
        plt.close(fig)


def test_grid_2x2_panels_align_per_row_and_col():
    """``p1 + p2 + p3 + p4`` 2×2: panels in same row share y, same col share x."""
    p1, p2, p3, p4 = _patchwork_doc_plots()
    fig = (p1 + p2 + p3 + p4).draw(figsize=(8, 6))
    try:
        boxes = _panel_bboxes(fig)
        assert len(boxes) == 6
        p1_b, p2_b, p3_b = boxes[0], boxes[1], boxes[2]
        assert p1_b.y0 == pytest.approx(p2_b.y0, abs=1e-3)
        assert p1_b.y1 == pytest.approx(p2_b.y1, abs=1e-3)
        assert p1_b.x0 == pytest.approx(p3_b.x0, abs=1e-3)
        assert p1_b.x1 == pytest.approx(p3_b.x1, abs=1e-3)
    finally:
        plt.close(fig)


def test_subtitle_on_one_sibling_does_not_squeeze_the_other():
    """If one sibling has a subtitle and another doesn't, both panels
    should still have the same height (the super-margin reserves the
    title row even when a child has no subtitle)."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    p_no = ggplot(df, aes("x", "y")) + geom_point() + ggtitle("Plain")
    p_yes = (
        ggplot(df, aes("x", "y"))
        + geom_point()
        + labs(title="With subtitle", subtitle="A second line of metadata")
    )
    fig = (p_no | p_yes).draw(figsize=(8, 3))
    try:
        boxes = _panel_bboxes(fig)
        b_no, b_yes = boxes
        assert b_no.y0 == pytest.approx(b_yes.y0, abs=1e-3)
        assert b_no.y1 == pytest.approx(b_yes.y1, abs=1e-3)
        assert b_no.height == pytest.approx(b_yes.height, abs=1e-3)
    finally:
        plt.close(fig)


def test_nested_compose_renders_without_subfigures():
    """``p1 | (p2 / p3)`` renders three leaves through the block engine —
    no SubFigures are involved."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    fig = (p1 | (p2 / p3)).draw(figsize=(8, 5))
    try:
        assert len(fig.subfigs) == 0
        boxes = _panel_bboxes(fig)
        assert len(boxes) == 3
    finally:
        plt.close(fig)


def test_nested_compose_p2_p3_share_panel_x_extents():
    """Inside ``(p2 / p3)``, p2 and p3 share a column → panel x-extents match."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    fig = (p1 | (p2 / p3)).draw(figsize=(8, 5))
    try:
        boxes = _panel_bboxes(fig)
        _, b2, b3 = boxes
        assert b2.x0 == pytest.approx(b3.x0, abs=1e-3)
        assert b2.x1 == pytest.approx(b3.x1, abs=1e-3)
    finally:
        plt.close(fig)


def test_nested_compose_does_not_crash_with_annotation():
    """plot_annotation title on a nested composition is drawn on the
    figure (gid ``title``)."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    from hea.ggplot import plot_annotation

    g = (p1 | (p2 / p3)) + plot_annotation(title="A nested story")
    fig = g.draw()
    try:
        titles = [a.labels for a in fig.artists if a.get_gid() == "title"]
        assert titles == [["A nested story"]]
    finally:
        plt.close(fig)


def test_only_the_outermost_annotation_is_drawn():
    """``plot_table.patchwork`` builds a nested patchwork without
    ``annotate_table``: its title and caption are not drawn and take no
    room."""
    p1, p2, p3, _ = _patchwork_doc_plots()
    from hea.ggplot import plot_annotation

    inner = (p2 / p3) + plot_annotation(title="inner", caption="inner cap")
    for g in (p1 | inner, p1 | (p2 / p3)):
        fig = g.draw(figsize=(7, 5))
        try:
            gids = {a.get_gid() for a in fig.artists}
            assert not gids & {"title", "caption"}
            boxes = [a.get_position().bounds for a in fig.axes]
        finally:
            plt.close(fig)
        if g.children[1] is inner:
            with_inner = boxes
    assert with_inner == boxes


def test_inter_plot_gap_consistent_across_ytick_widths():
    """The visible whitespace between sibling plots in ``p1 | p2`` must
    not change just because one plot's y-tick labels happen to be wider
    or narrower than another's.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    df_wide = pl.DataFrame(
        {"x": rng.uniform(0, 10, 200), "y": rng.uniform(0, 15000, 200)}
    )
    df_narrow = pl.DataFrame(
        {"x": rng.uniform(0, 10, 200), "y": rng.uniform(0, 0.06, 200)}
    )

    def gap_in(combo):
        fig = combo.draw()
        try:
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            xs = []
            for ax in fig.axes:
                bb = ax.get_tightbbox(r)
                if bb is None:
                    continue
                fb = bb.transformed(fig.transFigure.inverted())
                xs.append((fb.xmin, fb.xmax))
            half = len(xs) // 2
            p1_right = max(x for _, x in xs[:half])
            p2_left = min(x for x, _ in xs[half:])
            return (p2_left - p1_right) * fig.get_figwidth()
        finally:
            plt.close(fig)

    g_wide = gap_in(
        ggplot(df_wide, aes("x", "y")) + geom_point()
        | ggplot(df_wide, aes("x", "y")) + geom_point()
    )
    g_narrow = gap_in(
        ggplot(df_narrow, aes("x", "y")) + geom_point()
        | ggplot(df_narrow, aes("x", "y")) + geom_point()
    )
    assert abs(g_wide - g_narrow) < 0.10, (
        f'inter-plot gap drifts with y-tick width: wide={g_wide:.3f}", '
        f'narrow={g_narrow:.3f}"'
    )


def test_colorbar_tick_labels_do_not_overlap_next_plot():
    """Side-by-side compose: a wide-tick colorbar (e.g. ``"10000"`` for a
    count scale) on the LEFT plot must clear the RIGHT plot's ylabel.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "x": rng.uniform(0, 3, 5000),
            "y": rng.uniform(0, 20000, 5000),
        }
    )
    p1 = ggplot(df, aes("x", "y")) + geom_bin2d()
    p2 = ggplot(df, aes("x", "y")) + geom_bin2d()
    fig = (p1 | p2).draw()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbs = []
        for ax in fig.axes:
            bb = ax.get_tightbbox(renderer)
            if bb is None:
                continue
            fb = bb.transformed(fig.transFigure.inverted())
            role = "cb" if ax.get_label() == "<colorbar>" else "main"
            bbs.append((role, fb.xmin, fb.xmax))
        p1_right = max(bbs[0][2], bbs[1][2])
        p2_left = min(bbs[2][1], bbs[3][1])
        assert p2_left > p1_right, (
            f"p1's colorbar/main right edge {p1_right:.4f} overlaps p2's "
            f"left edge {p2_left:.4f} — tick text spilled past the "
            f"reserved colorbar cell"
        )
    finally:
        plt.close(fig)


def test_colorbar_sibling_does_not_squeeze_other_panels():
    """Plot with a colorbar in same row as a plot without — panels still
    have the same width (super_right takes max so the no-colorbar plot
    gets reserved space too).
    """
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3], "z": [10.0, 20.0, 30.0]})
    p_plain = ggplot(df, aes("x", "y")) + geom_point()
    p_cbar = ggplot(df, aes("x", "y", colour="z")) + geom_point()
    fig = (p_plain | p_cbar).draw(figsize=(8, 3))
    try:
        plain = fig.axes[0]
        cbar_panel = fig.axes[1]
        fig.canvas.draw()
        bp = plain.get_position()
        bc = cbar_panel.get_position()
        assert bp.y0 == pytest.approx(bc.y0, abs=1e-3)
        assert bp.y1 == pytest.approx(bc.y1, abs=1e-3)
    finally:
        plt.close(fig)


def test_each_plot_draws_its_own_titles_and_caption():
    """A plot in a patchwork keeps its gtable's title, subtitle and
    caption: the title at the top of its cell, the caption at its foot,
    each across that plot's panel and justified by its element."""
    p1 = ggplot(_mtcars(), aes("wt", "mpg")) + geom_point()
    p1 = p1 + labs(title="Left", caption="Left caption")
    p2 = ggplot(_mtcars(), aes("hp", "mpg")) + geom_point()
    p2 = p2 + labs(title="Right", subtitle="sub")
    p2 = p2 + theme(plot_title=element_text(hjust=1))
    fig = (p1 | p2).draw(figsize=(7, 5))
    try:
        w = fig.get_figwidth()
        found = {}
        for ax in fig.axes:
            if not hasattr(ax, "_hea_panel_scales"):
                continue
            box = ax.get_position()
            for artist in ax.get_children():
                if artist.get_gid() in ("title", "subtitle", "caption"):
                    found[artist.labels[0]] = (
                        float(artist.x[0]),
                        box.x0 * w,
                        box.x1 * w,
                    )
        assert sorted(found) == ["Left", "Left caption", "Right", "sub"]
        x, left, _ = found["Left"]
        assert x == pytest.approx(left)
        x, _, right = found["Left caption"]
        assert x == pytest.approx(right)
        x, _, right = found["Right"]
        assert x == pytest.approx(right)
        x, left, _ = found["sub"]
        assert x == pytest.approx(left)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Tests for ``plot_layout(guides="collect")`` + ``guide_area()`` + ``&``.
#
# These exercise the patchwork-style cross-leaf legend collection: dedup
# across plots, ``guide_area()`` placement, ``show_legend=False`` honoured
# during the merge, and ``& theme(...)`` broadcast to every leaf.


@pytest.fixture
def mpg():
    return hea.tidy.DataFrame(
        {
            "drv": ["f"] * 5 + ["r"] * 5 + ["4"] * 5,
            "cty": [20.0, 22, 19, 21, 23, 14, 13, 15, 12, 16, 17, 18, 16, 19, 18],
            "hwy": [28.0, 30, 27, 29, 31, 22, 21, 23, 20, 24, 25, 26, 24, 27, 26],
        }
    )


def _legend_axes(fig) -> list:
    """Axes that hold a collected merged legend (labelled by the renderer)."""
    return [ax for ax in fig.axes if ax.get_label() == "<merged-legend>"]


def test_amp_operator_broadcasts_theme_to_all_leaves(mpg):
    """``(p1 + p2) & theme(...)`` should propagate to every leaf, unlike
    ``+`` which only hits the rightmost leaf."""
    p1 = mpg.ggplot(aes(x="cty", y="hwy", color="drv")).geom_point()
    p2 = mpg.ggplot(aes(x="cty", color="drv", fill="drv")).geom_density(alpha=0.5)
    composition = (p1 + p2) & theme(legend_position="bottom")
    leaves = composition.leaves()
    assert len(leaves) == 2
    for leaf in leaves:
        assert leaf.theme.get("legend.position") == "bottom"


def test_amp_operator_skips_guide_area_placeholders(mpg):
    """``&`` should pass through ``guide_area()`` without trying to add
    the operand to it (it isn't a ggplot)."""
    p1 = mpg.ggplot(aes(x="cty", color="drv", fill="drv")).geom_density(alpha=0.5)
    composition = (guide_area() / p1) & theme(legend_position="top")
    assert composition.find_guide_area() is not None
    leaves = composition.leaves()
    assert len(leaves) == 1
    assert leaves[0].theme.get("legend.position") == "top"


def test_plot_layout_guides_collect_dedups_legends(mpg):
    """Two plots mapping the same colour scale produce ONE merged legend
    when ``guides="collect"`` is in effect — not one per plot."""
    p1 = mpg.ggplot(aes(x="cty", color="drv", fill="drv")).geom_density(alpha=0.5)
    p2 = mpg.ggplot(aes(x="hwy", color="drv", fill="drv")).geom_density(alpha=0.5)
    composition = ((p1 + p2) + plot_layout(guides="collect")) & theme(
        legend_position="top"
    )
    fig = composition.draw()
    try:
        legends = _legend_axes(fig)
        assert len(legends) == 1, f"expected 1 merged legend, got {len(legends)}"
    finally:
        plt.close(fig)


def test_guide_area_receives_collected_legend(mpg):
    """An explicit ``guide_area()`` slot in the composition tree must host
    the merged legend (not auto-placed at the figure edge)."""
    p1 = mpg.ggplot(aes(x="cty", color="drv", fill="drv")).geom_density(alpha=0.5)
    p2 = mpg.ggplot(aes(x="hwy", color="drv", fill="drv")).geom_density(alpha=0.5)
    composition = (guide_area() / (p1 + p2)) + plot_layout(
        guides="collect", heights=[1, 4]
    )
    fig = composition.draw()
    try:
        legends = _legend_axes(fig)
        assert len(legends) == 1
        legend_y = legends[0].get_position().y0
        panel_axes = [
            ax
            for ax in fig.axes
            if ax.get_label() == "" and ax.get_position().width > 0.05
        ]
        panel_top = max(ax.get_position().y1 for ax in panel_axes)
        assert legend_y >= panel_top - 0.01, (
            f"legend (y0={legend_y:.3f}) should sit above panels "
            f"(top={panel_top:.3f}) when guide_area is row 0"
        )
    finally:
        plt.close(fig)


def test_show_legend_false_excludes_layer_from_merge(mpg):
    """A layer's ``show_legend=False`` must keep it from contributing to
    the merged guide — same rule ggplot2 applies per-plot."""
    p1 = mpg.ggplot(aes(x="drv", y="cty", color="drv")).geom_boxplot(show_legend=False)
    p2 = mpg.ggplot(aes(x="cty", y="hwy", color="drv")).geom_point(show_legend=False)
    p3 = mpg.ggplot(aes(x="cty", color="drv", fill="drv")).geom_density(alpha=0.5)
    composition = (guide_area() / (p1 + p2) / p3) + plot_layout(
        guides="collect", heights=[1, 3, 4]
    )
    fig = composition.draw()
    try:
        legends = _legend_axes(fig)
        assert len(legends) == 1, (
            f"all show_legend=False layers should be excluded; "
            f"expected 1 merged legend (from p3), got {len(legends)}"
        )
    finally:
        plt.close(fig)


def test_auto_placement_when_no_guide_area(mpg):
    """``guides="collect"`` without an explicit ``guide_area()`` should
    auto-place the merged legend at the position dictated by the broadcast
    ``theme(legend.position)`` — not silently drop it."""
    p1 = mpg.ggplot(aes(x="cty", color="drv", fill="drv")).geom_density(alpha=0.5)
    p2 = mpg.ggplot(aes(x="hwy", color="drv", fill="drv")).geom_density(alpha=0.5)
    composition = ((p1 + p2) + plot_layout(guides="collect")) & theme(
        legend_position="top"
    )
    fig = composition.draw()
    try:
        legends = _legend_axes(fig)
        assert len(legends) == 1
        legend_y = legends[0].get_position().y0
        panel_axes = [
            ax
            for ax in fig.axes
            if ax.get_label() == "" and ax.get_position().width > 0.05
        ]
        panel_top = max(ax.get_position().y1 for ax in panel_axes)
        assert legend_y >= panel_top - 0.01
    finally:
        plt.close(fig)


def test_plot_layout_guides_validation():
    """``plot_layout(guides=)`` rejects unknown values."""
    with pytest.raises(ValueError, match="guides must be"):
        plot_layout(guides="bogus")


def test_plot_annotation_merges_its_fields(mpg):
    """``ggplot_add.plot_annotation``: each field given replaces the
    patchwork's, one left out keeps it and ``None`` removes it; a theme is
    added to the patchwork's, as ``&`` adds one."""
    from hea.ggplot import plot_annotation

    p1 = mpg.ggplot(aes(x="cty", y="hwy", color="drv")).geom_point()
    grid = (
        (p1 + p1)
        + plot_annotation(title="A", theme=theme(legend_position="bottom"))
        + plot_annotation(tag_levels="a")
    ) & theme(legend_direction="horizontal")
    a = grid.annotation
    assert (a.title, a.tag_levels) == ("A", "a")
    assert a.theme.get("legend.position") == "bottom"
    assert a.theme.get("legend.direction") == "horizontal"
    a = (grid + plot_annotation(title=None)).annotation
    assert (a.title, a.tag_levels) == (None, "a")


# ---------------------------------------------------------------------------
# Tests for ``hea.ggplot.stats.smooth.loess`` — local polynomial regression.
#
# Hand-checked sanity tests covering the algorithmic core: fit recovery on
# linear/constant data, outlier suppression by the M-step, prediction
# consistency. They are not oracle-pinned against ``stats::loess``.


def test_loess_recovers_linear_data():
    """Pure linear data → near-perfect linear fit, low residual sd."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 80)
    y = 2 * x + 1 + 0.3 * rng.standard_normal(80)

    fit = loess(x, y, span=0.75, degree=1)
    assert 0.2 < fit.sigma < 0.6
    assert abs(float(fit.predict([5.0])[0]) - 11.0) < 0.5


def test_loess_constant_data_gives_constant_fit():
    x = np.linspace(0, 10, 30)
    y = np.full(30, 7.0)
    fit = loess(x, y, span=0.75, degree=1)
    assert np.allclose(fit.fitted, 7.0)
    assert fit.sigma == pytest.approx(0.0, abs=1e-10)


def test_loess_predict_at_training_x_matches_fitted():
    """Predicting at the training x's must reproduce ``fitted`` exactly."""
    rng = np.random.default_rng(1)
    x = np.linspace(0, 10, 40)
    y = np.sin(x) + 0.1 * rng.standard_normal(40)

    fit = loess(x, y, span=0.5, degree=2)
    pred = fit.predict(x)
    np.testing.assert_allclose(pred, fit.fitted, atol=1e-10)


def test_loess_predict_se_positive_in_data_range():
    rng = np.random.default_rng(2)
    x = np.linspace(0, 10, 50)
    y = x + rng.standard_normal(50)

    fit = loess(x, y, span=0.5, degree=1)
    grid = np.linspace(1, 9, 9)
    _pred, se = fit.predict(grid, se=True)
    assert (se > 0).all()
    assert (se < fit.sigma).any(), "interior SE should be smaller than residual sd"


def test_loess_symmetric_family_suppresses_outlier():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 50)
    y = 2 * x + 1 + 0.3 * rng.standard_normal(50)
    y_dirty = y.copy()
    y_dirty[10] = 100  # gross outlier

    fit_g = loess(x, y_dirty, span=0.4, degree=1, family="gaussian")
    fit_s = loess(x, y_dirty, span=0.4, degree=1, family="symmetric", iterations=4)

    pred_g = float(fit_g.predict([x[10]])[0])
    pred_s = float(fit_s.predict([x[10]])[0])
    truth = 2 * x[10] + 1
    assert abs(pred_s - truth) < abs(pred_g - truth)
    assert abs(pred_s - truth) < 5  # close to truth


def test_loess_degree_2_fits_curvature_better_than_degree_1():
    """On strongly curved data, quadratic local fit beats linear at the same span."""
    x = np.linspace(0, 10, 50)
    y = (x - 5) ** 2  # parabola

    fit1 = loess(x, y, span=0.3, degree=1)
    fit2 = loess(x, y, span=0.3, degree=2)
    assert fit2.sigma < fit1.sigma


def test_loess_span_out_of_range_errors():
    x = np.arange(10).astype(float)
    y = x.copy()
    with pytest.raises(ValueError, match="span"):
        loess(x, y, span=1.5)
    with pytest.raises(ValueError, match="span"):
        loess(x, y, span=0)


def test_loess_degree_out_of_range_errors():
    x = np.arange(10).astype(float)
    y = x.copy()
    with pytest.raises(ValueError, match="degree"):
        loess(x, y, degree=3)


def test_loess_length_mismatch_errors():
    with pytest.raises(ValueError, match="length"):
        loess(np.arange(10), np.arange(8))

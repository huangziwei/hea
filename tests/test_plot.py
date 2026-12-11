"""hea.plot: base graphics, par and the high-level plotting functions."""

from __future__ import annotations

import matplotlib
import matplotlib.axes
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from hea import plot as lmplot
from hea.models import lm
from hea.plot import barplot, boxplot, curve, density, hist, par, plot, qqnorm, rug
from hea.plot.density import _Density
from hea.plot.par import _PAR_STACK
from hea.R import factor, table

# ---------------------------------------------------------------------------
# ``hea.plot``: dispatch + scatter + boxplot + diagnostic.
#
# These tests use the Agg backend so they run headless. Each one checks the
# *structural* result (axes returned, labels set, dtype-driven dispatch
# choice) rather than pixel content — pixel-level checks belong in a visual
# regression tool, not unit tests.


@pytest.fixture
def numeric_df():
    rng = np.random.RandomState(0)
    return pl.DataFrame(
        {
            "x": np.linspace(0, 10, 50),
            "y": np.linspace(0, 10, 50) + rng.randn(50),
            "z": np.linspace(-5, 5, 50) + rng.randn(50),
        }
    )


@pytest.fixture
def factor_df():
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "g": [0, 0, 0, 1, 1, 1],
        }
    )
    return df.with_columns(factor(df["g"], labels={0: "A", 1: "B"}))


def test_plot_formula_num_num(numeric_df):
    """`plot('y ~ x', data=df)` returns an Axes with a scatter and labeled axes."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    assert isinstance(ax, matplotlib.axes.Axes)
    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == "y"
    assert len(ax.collections) >= 1
    plt.close("all")


def test_plot_formula_num_factor_dispatches_to_boxplot(factor_df):
    """A factor RHS triggers boxplot — verify by xtick labels matching the
    factor's level order, not numeric x-values."""
    ax = lmplot.plot("y ~ g", data=factor_df)
    xticks = [t.get_text() for t in ax.get_xticklabels()]
    assert xticks == ["A", "B"]
    assert ax.get_ylabel() == "y"
    plt.close("all")


def test_plot_xy_two_vectors():
    ax = lmplot.plot(np.arange(5), np.arange(5) * 2)
    assert isinstance(ax, matplotlib.axes.Axes)
    plt.close("all")


def test_plot_single_vector():
    ax = lmplot.plot(np.array([10.0, 20.0, 15.0, 25.0]))
    assert isinstance(ax, matplotlib.axes.Axes)
    plt.close("all")


def test_plot_lm_diagnostic(numeric_df):
    """`plot(lmod)` returns 4 axes — the standard diagnostic panel."""
    m = lm("y ~ x", numeric_df)
    axes = lmplot.plot(m)
    assert len(axes) == 4
    titles = {a.get_title() for a in axes}
    assert "" not in titles
    plt.close("all")


def test_plot_lm_which_subset(numeric_df):
    """``plot(lmod, which=...)`` honors the panel selection. Panel index
    is 0-based (Python convention; R's ``plot.lm`` is 1-based)."""
    m = lm("y ~ x", numeric_df)
    axes = lmplot.plot(m, which=(0, 1))  # resid-fitted + QQ
    assert len(axes) == 2
    ax = lmplot.plot(m, which=1)  # QQ
    assert isinstance(ax, matplotlib.axes.Axes)
    plt.close("all")


def test_formula_expression_lhs(numeric_df):
    """Expression LHS like `residuals(m) ~ x` resolves the model from the
    caller's frame and evaluates `residuals()` from the default env."""
    m = lm("y ~ x", numeric_df)  # noqa: F841 - used by the formula via frame lookup
    ax = lmplot.plot("residuals(m) ~ x", data=numeric_df)
    assert ax.get_ylabel() == "residuals(m)"
    assert ax.get_xlabel() == "x"
    plt.close("all")


def test_formula_expression_both_sides(numeric_df):
    """Expressions on both sides — `log(y) ~ x` style."""
    df = numeric_df.with_columns(pl.col("y").abs() + 0.1)
    ax = lmplot.plot("log(y) ~ x", data=df)
    assert ax.get_ylabel() == "log(y)"
    plt.close("all")


def test_formula_multi_rhs(numeric_df):
    """`y ~ x + z` produces one panel per additive term."""
    axes = lmplot.plot("y ~ x + z", data=numeric_df)
    assert len(axes) == 2
    assert [a.get_xlabel() for a in axes] == ["x", "z"]
    plt.close("all")


def test_explicit_axes_chaining(numeric_df):
    """User-supplied `ax=` is reused (no new figure created)."""
    _fig, ax = plt.subplots()
    returned = lmplot.plot("y ~ x", data=numeric_df, ax=ax)
    assert returned is ax
    plt.close("all")


def test_factor_pch_is_not_a_plotting_symbol(numeric_df):
    """R's ``FixupPch`` takes integers, doubles, strings and NA; a factor
    is none of them (``plot(x, y, pch = factor(g))`` stops with "invalid
    plotting symbol"), while ``col`` reads a factor by its level numbers."""
    g = factor(pl.Series("g", [0, 1] * 25), labels={0: "L", 1: "R"})
    with pytest.raises(ValueError, match="invalid plotting symbol"):
        lmplot.plot(numeric_df["x"], numeric_df["y"], pch=g)
    plt.close("all")


def test_formula_requires_data():
    with pytest.raises(ValueError, match="data="):
        lmplot.plot("y ~ x")


def test_formula_requires_lhs(numeric_df):
    with pytest.raises(ValueError, match="one-sided"):
        lmplot.plot("~ x", data=numeric_df)


def test_abline_from_lm_object(numeric_df):
    """`abline(lmod)` extracts (intercept, slope) and draws a single line."""
    m = lm("y ~ x", numeric_df)
    ax = lmplot.plot("y ~ x", data=numeric_df)
    n_lines_before = len(ax.lines)
    lmplot.abline(m, ax=ax)
    assert len(ax.lines) == n_lines_before + 1
    line = ax.lines[-1]
    xs = line.get_xdata()
    ys = line.get_ydata()
    slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
    np.testing.assert_allclose(slope, float(m.bhat["x"].item()), rtol=1e-10)
    plt.close("all")


def test_abline_a_b(numeric_df):
    """`abline(a, b)` draws y = a + b*x with the requested lty."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    lmplot.abline(0.0, 1.0, ax=ax, lty=2)
    assert ax.lines[-1].get_linestyle() == "--"
    plt.close("all")


def test_abline_coef_array(numeric_df):
    """`abline(coef_array)` accepts a length-2 vector [intercept, slope]."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    lmplot.abline(np.array([1.5, 2.0]), ax=ax)
    assert len(ax.lines) == 1  # the abline
    plt.close("all")


def test_abline_h_v(numeric_df):
    """`abline(h=, v=)` adds horizontal and vertical reference lines."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    lmplot.abline(h=0, v=5, ax=ax)
    assert len(ax.lines) >= 2
    plt.close("all")


def test_abline_h_vector_with_lty_vector(numeric_df):
    """`abline(h=c(0, 10), lty=1:2)` — vectorized horizontals with per-line lty."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    lmplot.abline(h=[0.0, 10.0], lty=[1, 2], ax=ax)
    styles = [ln.get_linestyle() for ln in ax.lines[-2:]]
    assert "-" in styles and "--" in styles
    plt.close("all")


def test_abline_falls_back_to_last_hea_axes(numeric_df):
    """When ``ax=`` is omitted, ``abline`` targets the most recently
    drawn hea axes — the R idiom ``plot(...); abline(lmod)`` works
    without the user threading ``ax=`` through every call.
    """
    ax = lmplot.plot("y ~ x", data=numeric_df)
    out = lmplot.abline(0, 1)
    assert out is ax
    plt.close("all")


def test_abline_with_no_prior_hea_plot_errors():
    """If nothing has been drawn yet, ``abline()`` still raises — no
    sensible default. (Resets module state by triggering the no-history
    branch via a fresh module reimport in this test's scope.)"""
    from hea.plot import _util

    saved, _util._LAST_AX = _util._LAST_AX, None
    try:
        with pytest.raises(ValueError, match="no previous hea plot"):
            lmplot.abline(0, 1)
    finally:
        _util._LAST_AX = saved


def test_abline_lm_without_intercept_draws_through_origin(numeric_df):
    """R's ``abline(lm(y ~ 0 + x))``: no intercept, so ``a = 0`` and the
    one coefficient is the slope."""
    m = lm("y ~ 0 + x", numeric_df)
    ax = lmplot.plot("y ~ x", data=numeric_df)
    lmplot.abline(m, ax=ax)
    xs, ys = ax.lines[-1].get_data()
    np.testing.assert_allclose(ys, float(m.bhat["x"].item()) * np.asarray(xs))
    plt.close("all")


def test_abline_uses_first_two_coefficients(numeric_df):
    """R warns and draws the first two coefficients of a wider fit."""
    m = lm("y ~ x + z", numeric_df)
    ax = lmplot.plot("y ~ x", data=numeric_df)
    with pytest.warns(UserWarning, match="only using the first two of 3"):
        lmplot.abline(m, ax=ax)
    xs, ys = ax.lines[-1].get_data()
    b = m.bhat.to_numpy().ravel()
    np.testing.assert_allclose(ys, b[0] + b[1] * np.asarray(xs), rtol=1e-14)
    plt.close("all")


def test_abline_coef_wrong_length_errors():
    _fig, ax = plt.subplots()
    with pytest.raises(ValueError, match=r"invalid a=, b= specification"):
        lmplot.abline(np.array([1.0, 2.0, 3.0]), ax=ax)
    plt.close("all")


def test_points_overlay(numeric_df):
    """`points(x, y, ax=ax)` adds a scatter PathCollection without changing labels."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    n_before = len(ax.collections)
    lmplot.points(np.array([5.0]), np.array([10.0]), ax=ax, cex=2)
    assert len(ax.collections) == n_before + 1
    assert ax.get_xlabel() == "x"
    plt.close("all")


def test_lines_xy(numeric_df):
    ax = lmplot.plot("y ~ x", data=numeric_df)
    n_before = len(ax.lines)
    lmplot.lines(np.array([0.0, 10.0]), np.array([0.0, 20.0]), ax=ax, lty=2)
    assert len(ax.lines) == n_before + 1
    assert ax.lines[-1].get_linestyle() == "--"
    plt.close("all")


def test_lines_formula(numeric_df):
    """`lines("y ~ x", data=df)` — formula-driven overlay, mirrors R."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    n_before = len(ax.lines)
    lmplot.lines("y ~ x", data=numeric_df, ax=ax, lty=3)
    assert len(ax.lines) == n_before + 1
    plt.close("all")


def test_legend_r_position_string(numeric_df):
    """R-style "topright" maps to matplotlib "upper right"; legend is attached."""
    ax = lmplot.plot("y ~ x", data=numeric_df)
    lmplot.legend("topright", legend=["a", "b"], pch=[0, 1], lty=[1, 2], ax=ax)
    leg = ax.get_legend()
    assert leg is not None
    assert [t.get_text() for t in leg.get_texts()] == ["a", "b"]
    plt.close("all")


def test_segments_scalar_and_vector(numeric_df):
    ax = lmplot.plot("y ~ x", data=numeric_df)
    n_before = len(ax.lines)
    lmplot.segments(0, 0, 10, 20, ax=ax)
    lmplot.segments([0, 5], [0, 5], [10, 10], [20, 10], ax=ax, lty=2)
    assert len(ax.lines) == n_before + 3  # 1 + 2 segments
    plt.close("all")


def test_qqline_through_quartiles():
    """qqline must pass through (q25, y25) and (q75, y75) for standard normal."""
    rng = np.random.RandomState(0)
    vals = rng.randn(200)
    _fig, ax = plt.subplots()
    n = len(vals)
    probs = (np.arange(1, n + 1) - 0.5) / n
    from scipy.stats import norm

    q = norm.ppf(probs)
    ax.scatter(q, np.sort(vals))
    lmplot.qqline(vals, ax=ax)
    line = ax.lines[-1]
    xs = line.get_xdata()
    ys = line.get_ydata()
    slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
    assert 0.7 < slope < 1.3
    plt.close("all")


def test_qqnorm_pairs_with_qqline():
    """qqnorm draws a Q-Q scatter; chaining qqline adds the reference line."""
    rng = np.random.RandomState(0)
    vals = rng.randn(100)
    ax = lmplot.qqnorm(vals)
    assert ax.get_xlabel() == "Theoretical Quantiles"
    assert ax.get_ylabel() == "Sample Quantiles"
    assert ax.get_title() == "Normal Q-Q Plot"
    n_lines_before = len(ax.lines)
    lmplot.qqline(vals, ax=ax)
    assert len(ax.lines) == n_lines_before + 1
    plt.close("all")


def test_qqnorm_is_qqnorm_default():
    """``qqnorm(c(3.1, -0.4, NA, 2.2, 5.9, 1.7, 2.2), plot.it = FALSE)$x``
    in R (``ppoints`` with ``a = 3/8`` for n <= 10, ranks by
    ``order(order(y))``, NA kept in place); ``datax`` swaps x and y."""
    x = lmplot.qqnorm([3.1, -0.4, np.nan, 2.2, 5.9, 1.7, 2.2], plot_it=False)["x"]
    r = [
        0.64334540539291696,
        -1.28155156554460059,
        np.nan,
        -0.20189347914185082,
        1.28155156554460059,
        -0.64334540539291696,
        0.20189347914185071,
    ]
    np.testing.assert_array_equal(x, r)
    swapped = lmplot.qqnorm([3.1, -0.4, 2.2], datax=True, plot_it=False)
    assert swapped["x"].tolist() == [3.1, -0.4, 2.2]
    assert swapped["y"].tolist() == [0.86942377328888609, -0.86942377328888609, 0.0]
    with pytest.raises(ValueError, match="y is empty or has only NAs"):
        lmplot.qqnorm([np.nan, np.nan])


def test_qqnorm_handles_nans():
    """NaNs are dropped before computing quantiles — no crash, no warning."""
    vals = np.array([1.0, np.nan, 2.0, 3.0, np.nan, -1.0])
    ax = lmplot.qqnorm(vals)
    assert len(ax.collections) == 1
    assert ax.collections[0].get_offsets().shape[0] == 4
    plt.close("all")


def test_halfnorm_labels_top_nlab():
    """halfnorm with nlab=3 labels the 3 largest |x|; smaller points scattered."""
    vals = np.array([0.1, -0.2, 0.3, 5.0, -6.0, 7.0])  # last 3 are biggest
    ax = lmplot.halfnorm(vals, 3)
    texts = [t.get_text() for t in ax.texts]
    assert len(texts) == 3
    assert set(texts) == {"3", "4", "5"}
    assert ax.collections[0].get_offsets().shape[0] == 3
    plt.close("all")


def test_halfnorm_custom_labs():
    """`labs=` overrides default integer indices."""
    vals = np.array([0.1, 5.0, 0.2, 6.0])
    ax = lmplot.halfnorm(vals, 2, labs=["a", "b", "c", "d"])
    texts = sorted(t.get_text() for t in ax.texts)
    assert texts == ["b", "d"]
    plt.close("all")


def test_halfnorm_labs_length_mismatch():
    with pytest.raises(ValueError, match="halfnorm"):
        lmplot.halfnorm(np.array([1.0, 2.0, 3.0]), labs=["a", "b"])


def test_termplot_single_term(numeric_df):
    """`termplot(lmod)` on a one-term fit returns a bare Axes with the term name."""
    m = lm("y ~ x", numeric_df)
    ax = lmplot.termplot(m)
    assert isinstance(ax, matplotlib.axes.Axes)
    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == "Partial for x"
    assert len(ax.lines) == 1
    plt.close("all")


def test_termplot_multi_term(numeric_df):
    """Multi-term fit returns a list of axes, one per term."""
    m = lm("y ~ x + z", numeric_df)
    axes = lmplot.termplot(m)
    assert len(axes) == 2
    assert [a.get_xlabel() for a in axes] == ["x", "z"]
    plt.close("all")


def test_termplot_terms_selection_by_name(numeric_df):
    """`terms='z'` picks just that term."""
    m = lm("y ~ x + z", numeric_df)
    ax = lmplot.termplot(m, terms="z")
    assert isinstance(ax, matplotlib.axes.Axes)
    assert ax.get_xlabel() == "z"
    plt.close("all")


def test_termplot_terms_selection_by_index(numeric_df):
    """0-based int (Python convention; R's ``termplot`` is 1-based)
    picks term by position."""
    m = lm("y ~ x + z", numeric_df)
    ax = lmplot.termplot(m, terms=1)
    assert ax.get_xlabel() == "z"
    plt.close("all")


def test_termplot_partial_residuals(numeric_df):
    """`partial_resid=True` overlays a scatter of residuals + b*(x - mean(x))."""
    m = lm("y ~ x", numeric_df)
    ax = lmplot.termplot(m, partial_resid=True)
    assert len(ax.lines) == 1
    assert len(ax.collections) == 1
    plt.close("all")


def test_termplot_factor_dummy_errors(factor_df):
    """v1 rejects factor dummies (binary 0/1 columns)."""
    m = lm("y ~ g", factor_df)
    with pytest.raises(ValueError, match="factor dummy|continuous"):
        lmplot.termplot(m)
    plt.close("all")


def test_termplot_unknown_term_errors(numeric_df):
    m = lm("y ~ x", numeric_df)
    with pytest.raises(ValueError, match="not in"):
        lmplot.termplot(m, terms="nope")
    plt.close("all")


def test_termplot_non_lm_input():
    with pytest.raises(TypeError, match="lm/glm"):
        lmplot.termplot("not a model")


def test_pairs_default_uses_all_numeric_columns(numeric_df):
    """pairs() defaults to every numeric column → 3×3 grid for the fixture."""
    axes = lmplot.pairs(numeric_df)
    assert axes.shape == (3, 3)
    diag_text = [t.get_text() for t in axes[0, 0].texts]
    assert diag_text == ["x"]
    assert len(axes[0, 0].collections) == 0
    assert len(axes[0, 1].collections) == 1
    plt.close("all")


def test_pairs_cols_subset_and_labels(numeric_df):
    """cols= picks a subset and labels= renames the diagonal text."""
    axes = lmplot.pairs(numeric_df, cols=["x", "y"], labels=["X", "Y"])
    assert axes.shape == (2, 2)
    assert axes[0, 0].texts[0].get_text() == "X"
    assert axes[1, 1].texts[0].get_text() == "Y"
    plt.close("all")


def test_pairs_diag_hist(numeric_df):
    """diag='hist' draws a histogram (Patch artists) on each diagonal cell."""
    axes = lmplot.pairs(numeric_df, cols=["x", "y"], diag="hist")
    assert len(axes[0, 0].patches) > 0
    assert len(axes[1, 1].patches) > 0
    plt.close("all")


def test_pairs_rejects_non_dataframe():
    with pytest.raises(TypeError, match="DataFrame"):
        lmplot.pairs(np.arange(10))


def test_pairs_rejects_single_column(numeric_df):
    with pytest.raises(ValueError, match="at least 2"):
        lmplot.pairs(numeric_df, cols=["x"])


def test_pairs_invalid_diag(numeric_df):
    with pytest.raises(ValueError, match="diag="):
        lmplot.pairs(numeric_df, diag="bogus")


def test_pairs_labels_length_mismatch(numeric_df):
    with pytest.raises(ValueError, match="labels has"):
        lmplot.pairs(numeric_df, cols=["x", "y"], labels=["only-one"])


def test_plot_dataframe_dispatches_to_pairs(numeric_df):
    """plot(df) for a DataFrame routes to pairs() (R's plot.data.frame)."""
    axes = lmplot.plot(numeric_df)
    assert axes.shape == (3, 3)
    plt.close("all")


def test_plot_leverage_constant_swaps_to_factor_levels():
    """One-way ANOVA on a balanced design (PlantGrowth: 30 obs / 3 groups)
    has h_ii = 1/n_g for every row → constant leverage. R's plot.lm swaps
    panel 5 from 'Residuals vs Leverage' to 'Constant Leverage: Residuals
    vs Factor Levels'. Match that."""
    from hea import data

    pg = data("PlantGrowth")
    m = lm("weight ~ group", data=pg)
    _fig, ax = plt.subplots()
    m.plot_leverage(ax=ax)
    assert "Constant Leverage" in ax.get_title()
    assert ax.get_xlabel() == "Factor Level Combinations"
    assert len(ax.get_xticks()) == 3
    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert set(tick_labels) == {"ctrl", "trt1", "trt2"}
    plt.close("all")


def test_plot_leverage_keeps_standard_view_for_continuous_predictor(numeric_df):
    """A model with a non-constant hat matrix (any continuous predictor)
    must still draw the standard Residuals-vs-Leverage view."""
    m = lm("y ~ x + z", data=numeric_df)
    _fig, ax = plt.subplots()
    m.plot_leverage(ax=ax)
    assert ax.get_title() == "Residuals vs. Leverage"
    assert ax.get_xlabel() == "Leverage"
    plt.close("all")


def test_pairs_perimeter_tick_labels_alternate(numeric_df):
    """R's pairs.default places tick labels on alternating perimeter sides
    so each variable's scale appears once around the matrix edge:
    top row ↔ odd-index cols, bottom row ↔ even-index cols,
    left col ↔ odd-index rows, right col ↔ even-index rows (0-indexed)."""
    axes = lmplot.pairs(numeric_df)  # 3 numeric cols → 3×3 grid
    n = axes.shape[0]

    def visible_sides(ax):
        xt = ax.xaxis.get_major_ticks()[0] if ax.xaxis.get_major_ticks() else None
        yt = ax.yaxis.get_major_ticks()[0] if ax.yaxis.get_major_ticks() else None
        return {
            "top": bool(xt and xt.label2.get_visible()),
            "bottom": bool(xt and xt.label1.get_visible()),
            "left": bool(yt and yt.label1.get_visible()),
            "right": bool(yt and yt.label2.get_visible()),
        }

    for i in range(n):
        for j in range(n):
            sides = visible_sides(axes[i, j])
            assert sides["top"] == (i == 0 and j % 2 == 1), (i, j, sides)
            assert sides["bottom"] == (i == n - 1 and j % 2 == 0), (i, j, sides)
            assert sides["left"] == (j == 0 and i % 2 == 1), (i, j, sides)
            assert sides["right"] == (j == n - 1 and i % 2 == 0), (i, j, sides)
    plt.close("all")


def test_pairs_columns_share_x_limits(numeric_df):
    """Every cell in column j is pinned to variable_j's range, so tick
    marks line up vertically (matching R's pairs)."""
    axes = lmplot.pairs(numeric_df)
    n = axes.shape[0]
    for j in range(n):
        col_xlims = [axes[i, j].get_xlim() for i in range(n)]
        assert all(xl == col_xlims[0] for xl in col_xlims), (
            f"col {j} xlims diverge: {col_xlims}"
        )
    plt.close("all")


def test_pairs_rows_share_y_limits_off_diag_under_hist(numeric_df):
    """Under diag='hist' the diagonal cell uses a count y-axis, but every
    OFF-diagonal cell in row i is still pinned to variable_i's range so
    horizontal tick marks line up across the row."""
    axes = lmplot.pairs(numeric_df, diag="hist")
    n = axes.shape[0]
    for i in range(n):
        off = [axes[i, j].get_ylim() for j in range(n) if j != i]
        assert all(yl == off[0] for yl in off), f"row {i} off-diag ylims diverge: {off}"
    plt.close("all")


def test_interaction_plot_matches_r_cell_means():
    """interaction_plot cell means match R's tapply on Pinheiro & Bates'
    Machines data — Worker on trace, Machine on x, score on y; one trace
    per Worker level in level order."""
    from hea import data

    m = data("Machines", "nlme")
    ax = lmplot.interaction_plot("Machine", "Worker", "score", data=m)
    assert ax.get_xlabel() == "Machine"
    assert ax.get_ylabel() == "mean of  score"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]
    assert len(ax.lines) == 6  # 6 workers
    expected = {
        "6": [46.8000, 43.6333, 61.3000],
        "2": [52.5667, 59.5667, 61.8333],
        "4": [51.2333, 62.7333, 64.7667],
        "1": [52.6333, 62.9000, 67.2000],
        "3": [59.5333, 68.0333, 70.8000],
        "5": [51.3667, 65.0667, 71.7333],
    }
    for line, (_, ref) in zip(ax.lines, expected.items(), strict=True):
        np.testing.assert_allclose(line.get_ydata(), ref, atol=5e-3)
    plt.close("all")


def test_interaction_plot_series_input_form():
    """Series form: pass each Series directly without data=."""
    from hea import data

    m = data("Machines", "nlme")
    ax = lmplot.interaction_plot(m["Machine"], m["Worker"], m["score"])
    assert len(ax.lines) == 6
    plt.close("all")


def test_interaction_plot_string_without_data_errors():
    df = pl.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})  # noqa: F841
    with pytest.raises(ValueError, match="data="):
        lmplot.interaction_plot("x", "y", "z")


def test_pairs_diag_hist_suppresses_y_perimeter_labels(numeric_df):
    """Diagonal cells with diag='hist' show counts on y, so the perimeter
    y-label rule must not fire there (would print misleading count ticks)."""
    axes = lmplot.pairs(numeric_df, diag="hist")
    yt = axes[2, 2].yaxis.get_major_ticks()
    if yt:
        assert not yt[0].label2.get_visible()
    plt.close("all")


# ---------------------------------------------------------------------------
# Tests for the R base-graphics ports: ``hist``, ``boxplot``, ``barplot``,
# ``density``, ``rug``, ``curve``.
#
# Structural checks only (Axes returned, labels set, basic shape of binned
# output) — pixel comparison belongs in a visual regression tool, not unit
# tests.


@pytest.fixture
def diastolic():
    rng = np.random.default_rng(0)
    return pl.Series("diastolic", rng.normal(72, 12, 200))


def test_hist_returns_axes_with_explicit_labels(diastolic):
    """The chapter form: ``hist(pima$diastolic, xlab='Diastolic', main='')``."""
    ax = hist(diastolic, xlab="Diastolic", main="")
    assert isinstance(ax, matplotlib.axes.Axes)
    assert ax.get_xlabel() == "Diastolic"
    assert ax.get_title() == ""


def test_hist_defaults_to_series_name(diastolic):
    """``xlab`` defaults to the polars Series name; ``main`` defaults to
    ``"Histogram of <name>"`` — matches R's deparsed call labels."""
    ax = hist(diastolic)
    assert ax.get_xlabel() == "diastolic"
    assert ax.get_title() == "Histogram of diastolic"


def test_hist_freq_is_counts_by_default(diastolic):
    ax = hist(diastolic)
    bars = [p for p in ax.patches]
    total_height = sum(b.get_height() for b in bars)
    assert total_height == diastolic.len()
    assert ax.get_ylabel() == "Frequency"


def test_hist_probability_switches_to_density(diastolic):
    """``probability=True`` is the negation of ``freq=True``."""
    ax = hist(diastolic, probability=True)
    bars = ax.patches
    area = sum(b.get_height() * b.get_width() for b in bars)
    assert abs(area - 1.0) < 1e-9
    assert ax.get_ylabel() == "Density"


def test_hist_breaks_int_is_pretty_of_the_range(diastolic):
    """A number of breaks is ``pretty(range(x), n, min.n = 1)``: about that
    many round-valued bins."""
    from hea.R import pretty

    ax = hist(diastolic, breaks=20)
    edges = pretty([diastolic.min(), diastolic.max()], 20, min_n=1)
    assert len(ax.patches) == len(edges) - 1


def test_hist_breaks_explicit_edges(diastolic):
    edges = [40, 50, 60, 70, 80, 90, 100, 110]
    ax = hist(diastolic, breaks=edges)
    assert len(ax.patches) == len(edges) - 1


def test_hist_freq_and_probability_must_agree(diastolic):
    """``probability`` is ``!freq``: both may be given when they agree."""
    ax = hist(diastolic, freq=True, probability=False)
    assert ax.get_ylabel() == "Frequency"
    with pytest.raises(ValueError, match="'probability' is an alias for '!freq'"):
        hist(diastolic, freq=True, probability=True)


def test_boxplot_single_vector():
    ax = boxplot(pl.Series("x", [1.0, 2.0, 3.0, 4.0]))
    assert isinstance(ax, matplotlib.axes.Axes)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["x"]


def test_boxplot_variadic_vectors():
    ax = boxplot([1, 2, 3, 4], [10, 20, 30, 40], names=("a", "b"))
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["a", "b"]


def test_boxplot_list_of_vectors():
    ax = boxplot([[1, 2, 3], [4, 5, 6]], names=["x", "y"])
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["x", "y"]


def test_boxplot_horizontal_flag():
    ax = boxplot([1.0, 2.0, 3.0], horizontal=True)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["1"]


def test_boxplot_requires_at_least_one_arg():
    with pytest.raises(TypeError, match="at least one"):
        boxplot()


def test_barplot_vector_heights():
    ax = barplot([10, 20, 30], names=["a", "b", "c"], main="t", ylab="count")
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["a", "b", "c"]
    assert ax.get_title() == "t"
    assert ax.get_ylabel() == "count"


def test_barplot_accepts_hea_table_frame():
    """``barplot(table(x))`` — the chapter form for a category-count plot."""
    s = pl.Series("type", ["a", "a", "b", "c", "c", "c"])
    ax = barplot(table(s))
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["a", "b", "c"]
    heights = [b.get_height() for b in ax.patches]
    assert heights == [2.0, 1.0, 3.0]


def test_barplot_horiz_uses_y_axis():
    ax = barplot([1, 2, 3], names=["a", "b", "c"], horiz=True)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["a", "b", "c"]


def test_barplot_rejects_length_mismatch():
    with pytest.raises(ValueError, match="names has"):
        barplot([1, 2, 3], names=["only", "two"])


def test_density_returns_density_object(diastolic):
    d = density(diastolic)
    assert isinstance(d, _Density)
    assert d.n == diastolic.len()
    assert d.x.shape == (512,)
    assert d.y.shape == (512,)
    assert d.bw > 0


def test_density_plot_draws_line(diastolic):
    """``plot.density``: the curve, then ``abline(h = 0, lwd = 0.25, col =
    "gray")``."""
    d = density(diastolic)
    ax = d.plot()
    assert len(ax.lines) == 2
    assert ax.get_ylabel() == "Density"
    zero = ax.lines[1]
    assert tuple(zero.get_ydata()) == (0, 0)
    assert zero.get_linewidth() == pytest.approx(0.25 * 72 / 96)
    assert matplotlib.colors.to_hex(zero.get_color()) == "#bebebe"


def test_density_grid_size_n(diastolic):
    d = density(diastolic, n=128)
    assert d.x.shape == (128,)


def test_density_rejects_tiny_input():
    with pytest.raises(ValueError, match="at least 2"):
        density([1.0])


def test_plot_dispatches_density_object(diastolic):
    """``plot(density(x))`` should route through ``_Density.plot``, not
    fall through to the single-vector scatter path that tries to take
    ``len()`` of the density object."""
    from hea.plot import plot

    ax = plot(density(diastolic), main="")
    assert isinstance(ax, matplotlib.axes.Axes)
    assert ax.get_title() == ""
    assert len(ax.lines) == 2


def test_rug_overlays_ticks(diastolic):
    _fig, ax = plt.subplots()
    hist(diastolic, ax=ax)
    n_lines_before = len(ax.lines)
    rug(diastolic, ax=ax)
    assert len(ax.lines) - n_lines_before == diastolic.len()


def test_rug_side_accepts_r_integer_codes(diastolic):
    """Side 2 puts the ticks on the y axis; the histogram's counts do not
    reach the data, so R warns as ``rug`` does."""
    _fig, ax = plt.subplots()
    hist(diastolic, ax=ax)
    with pytest.warns(UserWarning, match="some values will be clipped"):
        rug(diastolic, side=2, ax=ax)
    assert len(ax.lines) == diastolic.len()


def test_rug_falls_back_to_last_hea_axes(diastolic):
    """Like other overlays, ``rug`` targets the most recent hea axes
    when ``ax=`` is omitted (so ``hist(x); rug(x)`` works directly)."""
    ax = hist(diastolic)
    rug(diastolic)
    assert len(ax.lines) == diastolic.len()


def test_rug_with_no_prior_plot_errors():
    """No prior hea plot → ``rug`` still raises (no sensible default)."""
    from hea.plot import _util

    saved, _util._LAST_AX = _util._LAST_AX, None
    try:
        with pytest.raises(ValueError, match="no previous hea plot"):
            rug([1.0, 2.0])
    finally:
        _util._LAST_AX = saved


def test_rug_rejects_bad_side(diastolic):
    _fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="invalid axis number"):
        rug(diastolic, side="nowhere", ax=ax)


def test_curve_plots_function():
    ax = curve(lambda x: x**2, -1, 1, n=21)
    assert len(ax.lines) == 1
    xs, ys = ax.lines[0].get_data()
    assert len(xs) == 21
    assert np.allclose(ys, xs**2)


def test_curve_rounds_n_up_as_seq_int_does():
    """R's ``curve`` passes ``n`` to ``seq.int(length.out = n)``, which
    rounds it up and rejects one below -0.5."""
    ax = curve(lambda x: x, 0, 1, n=2.5)
    assert len(ax.lines[0].get_data()[0]) == 3
    with pytest.raises(
        ValueError, match=r"^'length.out' must be a non-negative number$"
    ):
        curve(lambda x: x, 0, 1, n=-1)


def test_curve_overlay_uses_existing_xlim():
    """With ``add=True`` and no ``from_``/``to``, R's ``curve`` spans the
    plot region less the 4% margin ``xaxs = "r"`` adds:
    ``extendrange(par("usr"), f = -1/27)``, so a plot of 1..10 gives
    back 1 and 10."""
    ax = plot(np.arange(1.0, 11.0), np.arange(1.0, 11.0))
    curve(lambda x: x, add=True, ax=ax)
    xs, _ = ax.lines[0].get_data()
    assert xs[0] == pytest.approx(1.0, abs=1e-14)
    assert xs[-1] == pytest.approx(10.0, abs=1e-14)


def test_curve_overlay_does_not_overwrite_labels():
    _fig, ax = plt.subplots()
    ax.set_xlabel("kept")
    curve(lambda x: x, 0, 1, add=True, ax=ax, xlab="ignored")
    assert ax.get_xlabel() == "kept"


# ---------------------------------------------------------------------------
# Tests for ``hea.plot.par`` — the scoped multi-panel layout context manager.
#
# ``par(mfrow=(r, c))`` ports R's ``par(mfrow=c(r, c))`` idiom, but the
# state is bounded by the ``with`` block: when the block exits the next
# plot call once again opens its own fresh figure (no leakage).


@pytest.fixture
def diastolic80():
    rng = np.random.default_rng(0)
    return pl.Series("diastolic", rng.normal(72, 12, 80))


def test_mfrow_pulls_cells_in_row_major_order(diastolic80):
    with par(mfrow=(2, 3)) as p:
        a0 = hist(diastolic80, main="a")
        a1 = hist(diastolic80, main="b")
        a2 = hist(diastolic80, main="c")
        a3 = hist(diastolic80, main="d")
    fig = p.figure
    assert len(fig.axes) == 6
    used = [a0, a1, a2, a3]
    fig_axes = list(fig.axes)
    assert [fig_axes.index(a) for a in used] == [0, 1, 2, 3]


def test_mfcol_pulls_cells_in_column_major_order(diastolic80):
    with par(mfcol=(2, 3)) as p:
        a0 = hist(diastolic80, main="a")
        a1 = hist(diastolic80, main="b")
    fig_axes = list(p.figure.axes)
    assert fig_axes.index(a0) == 0
    assert fig_axes.index(a1) == 3


def test_unused_cells_are_hidden(diastolic80):
    with par(mfrow=(2, 2)) as p:
        hist(diastolic80)
        hist(diastolic80)
    fig = p.figure
    visibles = [a.get_visible() for a in fig.axes]
    assert visibles == [True, True, False, False]


def test_too_many_plots_raises(diastolic80):
    with pytest.raises(RuntimeError, match="all 2 cells used"), par(mfrow=(1, 2)):
        hist(diastolic80)
        hist(diastolic80)
        hist(diastolic80)


def test_explicit_ax_bypasses_grid(diastolic80):
    fig_ext, ax_ext = plt.subplots()
    with par(mfrow=(1, 2)) as p:
        hist(diastolic80, ax=ax_ext)
        a0 = hist(diastolic80)
        a1 = hist(diastolic80)
    fig_par = p.figure
    assert ax_ext.figure is fig_ext
    assert a0.figure is fig_par
    assert a1.figure is fig_par
    assert list(fig_par.axes).index(a0) == 0
    assert list(fig_par.axes).index(a1) == 1


def test_stack_is_clean_before_and_after(diastolic80):
    assert _PAR_STACK == []
    with par(mfrow=(1, 2)):
        assert len(_PAR_STACK) == 1
        hist(diastolic80)
    assert _PAR_STACK == []


def test_outside_par_each_call_makes_own_figure(diastolic80):
    a0 = hist(diastolic80)
    a1 = hist(diastolic80)
    assert a0.figure is not a1.figure


def test_nested_par_innermost_wins(diastolic80):
    with par(mfrow=(1, 3)) as outer:
        outer_a0 = hist(diastolic80)
        with par(mfrow=(1, 2)) as inner:
            inner_a0 = hist(diastolic80)
            inner_a1 = hist(diastolic80)
        outer_a1 = hist(diastolic80)
    assert outer_a0.figure is outer.figure
    assert outer_a1.figure is outer.figure
    assert inner_a0.figure is inner.figure
    assert inner_a1.figure is inner.figure


def test_par_works_for_every_single_panel_plotter(diastolic80):
    """The exact scenario the user reported: hist + plot(density(.)) +
    plot(sort(.)) inside par(mfrow=(1,3))."""
    from hea.R import sort

    with par(mfrow=(2, 3)) as p:
        hist(diastolic80)
        plot(density(diastolic80))
        plot(sort(diastolic80))
        boxplot(diastolic80)
        barplot([1, 2, 3], names=["a", "b", "c"])
        qqnorm(diastolic80)
    fig_axes = [a for a in p.figure.axes if a.get_visible()]
    assert len(fig_axes) == 6


def test_curve_inside_par(diastolic80):
    """curve() with explicit from_/to should also pull from par."""
    with par(mfrow=(1, 2)) as p:
        curve(lambda x: x**2, -1, 1)
        curve(lambda x: x**3, -1, 1)
    assert len([a for a in p.figure.axes if a.get_visible()]) == 2


def test_profile_plot_single_param_inside_par():
    """``Profile.plot(which="...", ...)`` is a single-panel call —
    inside ``par(mfrow=...)`` it should pull a cell rather than open
    its own figure (Bates Fig. 1.7-style ``par`` ergonomics)."""
    from hea import data
    from hea.models import gmm

    dye = data("Dyestuff")
    fm = gmm("Yield ~ 1 + (1 | Batch)", dye, REML=False)
    pr = fm.profile()

    with par(mfrow=(1, 3)) as p:
        pr.plot(which=".sigma", transform="log")
        pr.plot(which=".sigma")
        pr.plot(which=".sigma", transform="square")

    titles = [a.get_title() for a in p.figure.axes if a.get_visible()]
    assert titles == ["log(.sigma)", ".sigma", ".sigma²"]


def test_par_rejects_both_mfrow_and_mfcol():
    with pytest.raises(ValueError, match="not both"):
        par(mfrow=(1, 2), mfcol=(2, 1))


def test_par_requires_one_of_mfrow_mfcol():
    with pytest.raises(ValueError, match="mfrow|mfcol"):
        par()


def test_par_rejects_bad_shape():
    with pytest.raises(TypeError, match="positive ints"):
        par(mfrow=(0, 3))
    with pytest.raises(TypeError, match="positive ints"):
        par(mfrow=("a", 3))


def test_exception_inside_par_unwinds_stack():
    assert _PAR_STACK == []
    with pytest.raises(RuntimeError, match="boom"), par(mfrow=(1, 2)):
        raise RuntimeError("boom")
    assert _PAR_STACK == []

"""gmm (hea.models.gmm): linear and generalized mixed models, their
optimisers, methods and printing."""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl
import pytest
from conftest import (
    PINNED_ARITHMETIC,
    assert_fp_equiv,
    load_dataset,
)
from scipy.sparse import issparse
from scipy.stats import chi2

from hea.family import Binomial, Gamma, Gaussian, Poisson
from hea.formula import materialize_bars
from hea.models.gmm import (
    NelderMead,
    _deriv12,
    _glmer_pred,
    _glmm_devfun_factory,
    _GlmResponse,
    _internal_glmer_wrk_iter,
    _nlopt_compute_rescaling,
    _nlopt_default_step,
    _nlopt_ln_bobyqa,
    _pwrss_update,
    csc_array,
    gmm,
)

# ---------------------------------------------------------------------------
# Notebook examples → regression tests for hea.gmm.
#
# Pins printed numerical outputs from Bates, "lme4: Mixed-effects Modeling
# with R" (lMMwR.pdf, in example/data/) so the formulae→formula.py
# migration can be validated against book-standard lme4 results. Models
# covered: fm01, fm02 (Ch 1, Dyestuff/Dyestuff2); fm03, fm04, fm04a (Ch 2,
# Penicillin/Pastes); fm06, fm07 (Ch 3, sleepstudy); fm10, fm16, fm17
# (Ch 4, Machines/ergoStool).
#
# The post-migration gmm is expected to expose, at minimum:
#     m.n, m.n_groups       — sample size, dict of group → #levels
#     m.sigma                — residual SD
#     m.sd_re[group]         — np.ndarray of component SDs (length 1 for
#                              scalar bars; length 2+ for vector bars)
#     m.corr_re[group]       — np.ndarray correlation matrix (only present
#                              for vector bars; missing/None for scalar)
#     m.bhat / m.se_bhat / m.t_values   — DataFrames keyed by fixed-effect
#                                         column name (R-canonical, e.g.
#                                         '(Intercept)', 'MachineB')
#     m.REML_criterion       — only set when REML=True
#     m.deviance, m.loglike, m.df_resid   — only set when REML=False (ML)
#     m.AIC, m.BIC           — set for both; REML uses the REML criterion
#                              as ``-2 log L`` (matches lme4's AIC()/BIC())


@pytest.fixture(scope="module")
def fm01ML():
    data = load_dataset("lme4", "Dyestuff")
    return gmm("Yield ~ 1 + (1|Batch)", data, REML=False)


@pytest.fixture(scope="module")
def fm01ML_profile(fm01ML):
    return fm01ML.profile()


@pytest.fixture(scope="module")
def fm03ML():
    data = load_dataset("lme4", "Penicillin")
    return gmm("diameter ~ 1 + (1|plate) + (1|sample)", data, REML=False)


@pytest.fixture(scope="module")
def fm03ML_profile(fm03ML):
    return fm03ML.profile(n_grid=41)


@pytest.fixture(scope="module")
def fm04ML():
    data = load_dataset("lme4", "Pastes")
    return gmm("strength ~ 1 + (1|sample) + (1|batch)", data, REML=False)


@pytest.fixture(scope="module")
def fm04aML():
    data = load_dataset("lme4", "Pastes")
    return gmm("strength ~ 1 + (1|sample)", data, REML=False)


@pytest.fixture(scope="module")
def fm06ML():
    data = load_dataset("lme4", "sleepstudy")
    return gmm("Reaction ~ 1 + Days + (1+Days|Subject)", data, REML=False)


@pytest.fixture(scope="module")
def fm07ML():
    data = load_dataset("lme4", "sleepstudy")
    return gmm(
        "Reaction ~ 1 + Days + (1|Subject) + (0+Days|Subject)",
        data,
        REML=False,
    )


def _assert_fixed(m, col, est, se=None, tval=None, *, atol=5e-3):
    if col not in m.bhat.columns:
        raise KeyError(f"{col!r} not in {list(m.bhat.columns)!r}")
    np.testing.assert_allclose(m.bhat[col][0], est, atol=atol)
    if se is not None:
        np.testing.assert_allclose(m.se_bhat[col][0], se, atol=atol)
    if tval is not None:
        np.testing.assert_allclose(m.t_values[col][0], tval, atol=5e-2, rtol=1e-3)


def _assert_re_scalar(m, group, sd, *, atol=5e-3):
    sds = np.asarray(m.sd_re[group]).ravel()
    assert sds.shape == (1,), f"expected scalar bar at {group!r}, got shape {sds.shape}"
    np.testing.assert_allclose(sds[0], sd, atol=atol)


def _assert_re_vector(m, group, sds, corr=None, *, atol=5e-3, corr_atol=5e-2):
    got = np.asarray(m.sd_re[group]).ravel()
    np.testing.assert_allclose(got, np.asarray(sds), atol=atol)
    if corr is not None:
        C = np.asarray(m.corr_re[group])
        i, j = np.triu_indices(C.shape[0], k=1)
        np.testing.assert_allclose(C[i, j], np.asarray(corr), atol=corr_atol)


def _assert_ml_summary(m, *, AIC, BIC, loglike, deviance, df_resid, atol=5e-2):
    np.testing.assert_allclose(m.AIC, AIC, atol=atol)
    np.testing.assert_allclose(m.BIC, BIC, atol=atol)
    np.testing.assert_allclose(m.loglike, loglike, atol=atol)
    np.testing.assert_allclose(m.deviance, deviance, atol=atol)
    assert m.df_resid == df_resid


def _lrt(m_reduced, m_full):
    chisq = m_reduced.deviance - m_full.deviance
    df = m_full.npar - m_reduced.npar
    p = chi2.sf(chisq, df)
    return chisq, df, p


def test_family_default_equals_explicit_gaussian():
    """``family=None`` (default) and ``family=Gaussian()`` produce the same fit."""
    data = load_dataset("lme4", "Dyestuff")
    m_default = gmm("Yield ~ 1 + (1|Batch)", data, REML=True)
    m_explicit = gmm("Yield ~ 1 + (1|Batch)", data, family=Gaussian(), REML=True)

    assert_fp_equiv(m_default.theta, m_explicit.theta)
    assert_fp_equiv(m_default._beta, m_explicit._beta)
    assert_fp_equiv(m_default.sigma, m_explicit.sigma)
    assert_fp_equiv(m_default.REML_criterion, m_explicit.REML_criterion)


def test_family_non_gaussian_runs_glmm_path():
    """Poisson family dispatches to the GLMM Laplace path."""
    data = load_dataset("lme4", "Dyestuff")
    m = gmm("Yield ~ 1 + (1|Batch)", data, family=Poisson())
    assert m.theta.shape == (1,)
    assert m._beta.shape == (1,)
    assert np.isfinite(m.deviance)


def test_bates_1_4_dyestuff_fm01_REML():
    """fm01 <- lmer(Yield ~ 1 + (1|Batch), Dyestuff)  -- REML (default)"""
    data = load_dataset("lme4", "Dyestuff")
    m = gmm("Yield ~ 1 + (1|Batch)", data, REML=True)

    assert m.n == 30
    assert m.n_groups == {"Batch": 6}
    np.testing.assert_allclose(m.REML_criterion, 319.7, atol=0.1)
    np.testing.assert_allclose(m.sigma, 49.5101, atol=5e-3)
    _assert_re_scalar(m, "Batch", 42.0010)
    _assert_fixed(m, "(Intercept)", 1527.5, se=19.38, tval=78.80)


def test_bates_1_4_dyestuff_fm01_ML(fm01ML):
    """fm01ML <- lmer(Yield ~ 1 + (1|Batch), Dyestuff, REML=FALSE)"""
    m = fm01ML

    _assert_ml_summary(
        m,
        AIC=333.3271,
        BIC=337.5307,
        loglike=-163.6635,
        deviance=327.3271,
        df_resid=27,
    )
    np.testing.assert_allclose(m.sigma, 49.5101, atol=5e-3)
    _assert_re_scalar(m, "Batch", 37.2602, atol=5e-3)
    _assert_fixed(m, "(Intercept)", 1527.5, se=17.6938, tval=86.33)


def test_bates_1_4_dyestuff_fm01_ML_profile_confint(fm01ML_profile):
    """confint(profile(fm01ML), level=...) — pinned to lme4 4.5/R 4.5."""
    pr = fm01ML_profile

    ci99 = pr.confint(level=0.99).to_dict(as_series=False)
    assert ci99["parameter"] == [".sig01", ".sigma", "(Intercept)"]
    np.testing.assert_allclose(ci99["0.5 %"], [0.0, 35.5632, 1465.874], atol=2e-3)
    np.testing.assert_allclose(ci99["99.5 %"], [113.6877, 75.6680, 1589.126], atol=2e-3)

    ci95 = pr.confint(level=0.95).to_dict(as_series=False)
    np.testing.assert_allclose(ci95["2.5 %"], [12.1985, 38.2300, 1486.452], atol=2e-3)
    np.testing.assert_allclose(ci95["97.5 %"], [84.0631, 67.6577, 1568.548], atol=2e-3)


def test_bates_1_4_dyestuff_fm01_ML_plot_fig17(fm01ML_profile):
    """plot(which=, transform=, ax=) building blocks for Bates Fig. 1.7."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pr = fm01ML_profile

    _fig, axes = plt.subplots(1, 3, sharey=True)
    pr.plot(which=".sigma", transform="log", ax=axes[0])
    pr.plot(which=".sigma", ax=axes[1])
    pr.plot(which=".sigma", transform="square", ax=axes[2])

    x_log = axes[0].get_lines()[0].get_xdata()
    x_id = axes[1].get_lines()[0].get_xdata()
    x_sq = axes[2].get_lines()[0].get_xdata()
    np.testing.assert_allclose(x_log, np.log(x_id))
    np.testing.assert_allclose(x_sq, x_id**2)
    assert axes[0].get_title() == "log(.sigma)"
    assert axes[1].get_title() == ".sigma"
    assert axes[2].get_title() == ".sigma²"
    assert all(ax.get_xlabel() == ".sigma" for ax in axes)

    fig2 = pr.plot(which=".sigma")
    assert [a.get_title() for a in fig2.axes] == [".sigma"]

    _fig3, ax3 = plt.subplots()
    try:
        pr.plot(ax=ax3)
    except ValueError:
        pass
    else:
        raise AssertionError("ax= with all-params should raise")


def test_bates_1_4_dyestuff_fm01_ML_plot_ranef_qqranef(fm01ML):
    """Caterpillar (Fig 1.11) and qqmath (Fig 1.12) of ranef(., condVar=TRUE)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    m = fm01ML

    [(_, _, _, b_mat)] = m._ranef()
    [se_mat] = m._ranef_se()
    b_ref = [-16.628222, 0.369516, 26.974671, -21.801446, 53.579825, -42.494344]
    sd_ref = [19.03445] * 6
    np.testing.assert_allclose(b_mat.ravel(), b_ref, atol=5e-3)
    np.testing.assert_allclose(se_mat.ravel(), sd_ref, atol=5e-3)

    m.plot_ranef(strip=False)
    ax = plt.gcf().axes[0]
    assert ax.get_title() == ""
    ec = ax.containers[0]  # ErrorbarContainer
    x_dots = ec[0].get_xdata()
    np.testing.assert_allclose(np.sort(x_dots), np.sort(b_ref), atol=5e-3)
    plt.close("all")

    m.plot_qq_ranef(strip=False)
    ax = plt.gcf().axes[0]
    assert ax.get_title() == ""
    assert ax.get_ylabel() == "Standard normal quantiles"
    ec = ax.containers[0]
    x_dots = ec[0].get_xdata()
    y_dots = ec[0].get_ydata()
    n = 6
    q_expect = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    np.testing.assert_allclose(x_dots, np.sort(b_ref), atol=5e-3)
    np.testing.assert_allclose(y_dots, q_expect, atol=1e-10)
    plt.close("all")


def test_plot_ranef_layout_vertical_stacks_panels():
    """``plot_ranef(layout="vertical")`` flips a 1×n panel row into n×1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)

    fig_h = fm.plot_ranef()
    fig_v = fm.plot_ranef(layout="vertical")
    try:
        rows_h = {ax.get_subplotspec().rowspan.start for ax in fig_h.axes}
        cols_h = {ax.get_subplotspec().colspan.start for ax in fig_h.axes}
        assert rows_h == {0} and cols_h == {0, 1}

        rows_v = {ax.get_subplotspec().rowspan.start for ax in fig_v.axes}
        cols_v = {ax.get_subplotspec().colspan.start for ax in fig_v.axes}
        assert rows_v == {0, 1} and cols_v == {0}

        w_h, h_h = fig_h.get_size_inches()
        w_v, h_v = fig_v.get_size_inches()
        assert h_v > h_h and w_v < w_h
    finally:
        plt.close(fig_h)
        plt.close(fig_v)


def test_plot_ranef_aspect_controls_subplot_width():
    """``aspect=`` sets each subplot's width:height ratio in inches."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)

    fig_wide = fm.plot_ranef(layout="vertical", aspect=2.0)
    fig_narrow = fm.plot_ranef(layout="vertical", aspect=0.5)
    try:
        w_wide, _ = fig_wide.get_size_inches()
        w_narrow, _ = fig_narrow.get_size_inches()
        assert w_wide == pytest.approx(4.0 * w_narrow, rel=1e-9)
    finally:
        plt.close(fig_wide)
        plt.close(fig_narrow)


def test_plot_ranef_explicit_layout_tuple():
    """An explicit ``(nrow, ncol)`` tuple is respected; over-allocating
    leaves the trailing cells hidden."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)

    fig = fm.plot_ranef(layout=(2, 2))
    try:
        visibles = [ax for ax in fig.axes if ax.get_visible()]
        hidden = [ax for ax in fig.axes if not ax.get_visible()]
        assert len(visibles) == 2
        assert len(hidden) == 2
    finally:
        plt.close(fig)


def test_plot_ranef_layout_rejects_too_few_cells():
    """A (nrow, ncol) tuple with fewer cells than panels raises."""
    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)

    with pytest.raises(ValueError, match="holds 1 cells"):
        fm.plot_ranef(layout=(1, 1))


def test_plot_ranef_layout_rejects_bad_value():
    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)

    with pytest.raises(ValueError, match="layout:"):
        fm.plot_ranef(layout="diagonal")


def test_plot_ranef_which_filters_to_one_term():
    """``which="<term>"`` picks every panel whose grouping factor matches."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)
    fig = fm.plot_ranef(which="plate")
    try:
        titles = [a.get_title() for a in fig.axes if a.get_visible()]
        assert titles == ["plate: (Intercept)"]
    finally:
        plt.close(fig)


def test_plot_ranef_which_filters_to_one_panel_title():
    """``which="<term>: <col>"`` picks a single column of a vector bar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    sleep = data("sleepstudy", "lme4")
    fm = gmm("Reaction ~ 1 + Days + (1 + Days | Subject)", sleep)

    fig_all = fm.plot_ranef(which="Subject")
    fig_one = fm.plot_ranef(which="Subject: Days")
    try:
        assert sorted(a.get_title() for a in fig_all.axes) == [
            "Subject: (Intercept)",
            "Subject: Days",
        ]
        assert [a.get_title() for a in fig_one.axes] == ["Subject: Days"]
    finally:
        plt.close(fig_all)
        plt.close(fig_one)


def test_plot_ranef_which_accepts_list():
    """A list of keys / titles works (mix-and-match allowed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    sleep = data("sleepstudy", "lme4")
    fm = gmm("Reaction ~ 1 + Days + (1 + Days | Subject)", sleep)
    fig = fm.plot_ranef(which=["Subject: (Intercept)"])
    try:
        titles = [a.get_title() for a in fig.axes]
        assert titles == ["Subject: (Intercept)"]
    finally:
        plt.close(fig)


def test_plot_ranef_which_unknown_raises():
    from hea import data
    from hea.models import gmm

    pen = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", pen)
    with pytest.raises(KeyError, match="no matching panel"):
        fm.plot_ranef(which="nonexistent")


def test_bates_2_plot_design_layout_matches_fig_2_3_2_4():
    """plot_design() — 4-panel mosaic A=Z' / B=Λ / C=Z'Z / D=L.
    is three q×q sparsity panels. Matches Bates lme4-book Figs 2.3+2.4
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hea import data
    from hea.models import gmm

    penicillin = data("Penicillin", "lme4")
    fm = gmm("diameter ~ 1 + (1 | plate) + (1 | sample)", penicillin)
    fig = fm.plot_design()
    try:
        axd = {ax.get_label(): ax for ax in fig.axes if ax.get_label() in "ABCD"}
        assert set(axd) == {"A", "B", "C", "D"}
        # Bottom-row labels match Bates' panel captions.
        assert axd["B"].get_xlabel() == "Λ"
        assert axd["C"].get_xlabel() == "Z'Z"
        assert axd["D"].get_xlabel() == "L"
        assert axd["A"].images[0].get_array().shape == (fm.q, fm.n)
        assert axd["B"].images[0].get_array().shape == (fm.q, fm.q)
        assert axd["C"].images[0].get_array().shape == (fm.q, fm.q)
        assert axd["D"].images[0].get_array().shape == (fm.q, fm.q)
    finally:
        plt.close(fig)


def test_bates_1_4_dyestuff_fm01_ML_plot_density(fm01ML_profile):
    """plot_density() — profile-implied density peaks pinned to lme4:::dens."""
    import matplotlib

    matplotlib.use("Agg")
    pr = fm01ML_profile
    fig = pr.plot_density()
    peaks = {}
    for ax in fig.axes:
        x, y = ax.get_lines()[0].get_xdata(), ax.get_lines()[0].get_ydata()
        peaks[ax.get_title()] = (float(y.max()), float(x[np.argmax(y)]))
    for name, (h_ref, x_ref), x_atol in [
        (".sig01", (0.0287, 33.095), 1.0),
        (".sigma", (0.0574, 47.817), 1.0),
        ("(Intercept)", (0.0225, 1527.5), 2.0),
    ]:
        h, x = peaks[name]
        np.testing.assert_allclose(h, h_ref, atol=2e-3)
        np.testing.assert_allclose(x, x_ref, atol=x_atol)


def test_bates_1_4_dyestuff2_fm02_REML():
    """fm02 <- lmer(Yield ~ 1 + (1|Batch), Dyestuff2)  -- singular fit, σ₁=0"""
    data = load_dataset("lme4", "Dyestuff2")
    m = gmm("Yield ~ 1 + (1|Batch)", data, REML=True)

    np.testing.assert_allclose(m.REML_criterion, 161.8, atol=0.1)
    np.testing.assert_allclose(m.sigma, 3.7165, atol=5e-3)
    _assert_re_scalar(m, "Batch", 0.0, atol=1e-4)
    _assert_fixed(m, "(Intercept)", 5.6656, se=0.6784, tval=8.352)


def test_bates_2_1_penicillin_fm03_REML():
    """fm03 <- lmer(diameter ~ 1 + (1|plate) + (1|sample), Penicillin)"""
    data = load_dataset("lme4", "Penicillin")
    m = gmm("diameter ~ 1 + (1|plate) + (1|sample)", data, REML=True)

    assert m.n == 144
    assert m.n_groups == {"plate": 24, "sample": 6}
    np.testing.assert_allclose(m.REML_criterion, 330.9, atol=0.1)
    np.testing.assert_allclose(m.sigma, 0.5499, atol=5e-3)
    _assert_re_scalar(m, "plate", 0.8467)
    _assert_re_scalar(m, "sample", 1.9316)
    _assert_fixed(m, "(Intercept)", 22.9722, se=0.8086, tval=28.41)


def test_bates_2_6_penicillin_fm03_ML_profile_pairs(fm03ML_profile):
    """plot_pairs (Bates Fig 2.6): each profile row holds every parameter,
    the traces agree with lme4's ``profile(fm03ML)``, and the pairs plot is
    laid out as ``splom``'s.
    """
    import matplotlib

    matplotlib.use("Agg")
    from scipy.interpolate import PchipInterpolator

    pr = fm03ML_profile

    assert list(pr.data[".sig01"].columns) == [
        ".sig01",
        ".sig02",
        ".sigma",
        "(Intercept)",
        "zeta",
    ]

    def _interps(name):
        df = pr.data[name]
        v = df[name].to_numpy()
        o = np.argsort(v)
        return {
            col: PchipInterpolator(v[o], df[col].to_numpy()[o])
            for col in df.columns
            if col not in (name, "zeta")
        }

    sp = _interps(".sig01")
    for sig01, refs in [
        (0.5501273, {".sig02": 1.766020, ".sigma": 0.5595737, "(Intercept)": 22.97222}),
        (1.3197227, {".sig02": 1.780696, ".sigma": 0.5490436, "(Intercept)": 22.97222}),
    ]:
        for col, ref in refs.items():
            np.testing.assert_allclose(float(sp[col](sig01)), ref, atol=1e-2)

    sp = _interps(".sig02")
    for sig02, refs in [
        (
            0.9584949,
            {".sig01": 0.8435989, ".sigma": 0.5503961, "(Intercept)": 22.97222},
        ),
        (
            4.6831540,
            {".sig01": 0.8463784, ".sigma": 0.5499141, "(Intercept)": 22.97222},
        ),
    ]:
        for col, ref in refs.items():
            np.testing.assert_allclose(float(sp[col](sig02)), ref, atol=1e-2)

    # The splom layout (lme4's splom.thpr): the diagonal runs from the
    # bottom-left panel (.sig01) to the top-right one ((Intercept)); the
    # panels above it are on the parameters' scales, the ones below in ζ
    # coordinates within ±1.07·√χ²₂(0.99).
    from scipy.stats import chi2 as _chi2

    fig = pr.plot_pairs()
    assert len(fig.axes) == 16
    diag_axes_in_order = [fig.axes[r * 4 + (3 - r)] for r in range(4)]
    diag_labels = [ax.texts[0].get_text() for ax in diag_axes_in_order]
    assert diag_labels == ["(Intercept)", ".sigma", ".sig02", ".sig01"]
    mlev = float(np.sqrt(_chi2.ppf(0.99, 2)))
    ax_zeta = fig.axes[3 * 4 + 1]
    np.testing.assert_allclose(ax_zeta.get_xlim(), (-1.07 * mlev, 1.07 * mlev))
    np.testing.assert_allclose(ax_zeta.get_ylim(), (-1.07 * mlev, 1.07 * mlev))


def test_bates_2_7_penicillin_fm03_ML_profile_pairs_log(fm03ML_profile):
    """plot_pairs(transform="log") (Bates Fig 2.7) is R's
    ``splom(log(profile(fm03)))``: the standard deviations become
    ``.lsig01``, ``.lsig02`` and ``.lsigma`` on the log scale.
    """
    import matplotlib

    matplotlib.use("Agg")
    from scipy.stats import chi2 as _chi2

    pr = fm03ML_profile

    fig = pr.plot_pairs(transform="log")
    n = 4
    assert len(fig.axes) == n * n

    diag_axes = [fig.axes[r * n + (n - 1 - r)] for r in range(n)]
    diag_labels = [ax.texts[0].get_text() for ax in diag_axes]
    assert diag_labels == ["(Intercept)", ".lsigma", ".lsig02", ".lsig01"]

    mlev = float(np.sqrt(_chi2.ppf(0.99, 2)))
    ax_zeta = fig.axes[3 * n + 1]
    np.testing.assert_allclose(ax_zeta.get_xlim(), (-1.07 * mlev, 1.07 * mlev))
    np.testing.assert_allclose(ax_zeta.get_ylim(), (-1.07 * mlev, 1.07 * mlev))

    # lattice's panel scales in R's splom(log(profile(fm03ML))).
    r_ref = {
        ".lsig01": (-0.669977, 0.446458),
        ".lsig02": (-0.248614, 1.931515),
        ".lsigma": (-0.813721, -0.355408),
        "(Intercept)": (19.088147, 26.856300),
    }
    col_names = [".lsig01", ".lsig02", ".lsigma"]
    for c, name in enumerate(col_names):
        ax = fig.axes[0 * n + c]
        np.testing.assert_allclose(ax.get_xlim(), r_ref[name], atol=1e-3)
        np.testing.assert_allclose(ax.get_ylim(), r_ref["(Intercept)"], atol=1e-3)


def test_bates_2_2_pastes_fm04_ML(fm04ML):
    """fm04 <- lmer(strength ~ 1 + (1|sample) + (1|batch), Pastes, REML=FALSE)"""
    m = fm04ML

    assert m.n == 60
    assert m.n_groups == {"sample": 30, "batch": 10}
    _assert_ml_summary(
        m,
        AIC=255.9945,
        BIC=264.3724,
        loglike=-123.9972,
        deviance=247.9945,
        df_resid=56,
    )
    np.testing.assert_allclose(m.sigma, 0.8234, atol=5e-3)
    _assert_re_scalar(m, "sample", 2.9041)
    _assert_re_scalar(m, "batch", 1.0951)
    _assert_fixed(m, "(Intercept)", 60.0533, se=0.6421, tval=93.52)


def test_bates_2_2_pastes_fm04a_ML_and_LRT(fm04ML, fm04aML):
    """fm04a <- lmer(strength ~ 1 + (1|sample), Pastes, REML=FALSE);
    anova(fm04a, fm04) — LRT for σ_batch = 0."""
    full = fm04ML
    red = fm04aML

    _assert_ml_summary(
        red,
        AIC=254.4020,
        BIC=260.6855,
        loglike=-124.2010,
        deviance=248.4020,
        df_resid=57,
    )
    np.testing.assert_allclose(red.sigma, 0.8234, atol=5e-3)
    _assert_re_scalar(red, "sample", 3.1037)
    _assert_fixed(red, "(Intercept)", 60.0533, se=0.5765, tval=104.2)

    chisq, df, p = _lrt(red, full)
    np.testing.assert_allclose(chisq, 0.4072, atol=5e-3)
    assert df == 1
    np.testing.assert_allclose(p, 0.5234, atol=5e-3)


def test_bates_3_2_sleepstudy_fm07_uncorrelated_ML(fm07ML):
    """fm07 <- lmer(Reaction ~ 1+Days + (1|Subject) + (0+Days|Subject),
    sleepstudy, REML=FALSE)"""
    m = fm07ML

    assert m.n == 180
    assert m.n_groups == {"Subject": 18}
    _assert_ml_summary(
        m,
        AIC=1762.0,
        BIC=1778.0,
        loglike=-876.00,
        deviance=1752.0,
        df_resid=175,
        atol=0.1,
    )
    np.testing.assert_allclose(m.sigma, 25.5556, atol=5e-3)
    _assert_re_scalar(m, "Subject", 24.1717)  # (Intercept)
    _assert_re_scalar(m, "Subject.1", 5.7986)  # Days
    _assert_fixed(m, "(Intercept)", 251.405, se=6.708, tval=37.48)
    _assert_fixed(m, "Days", 10.467, se=1.519, tval=6.89)


def test_bates_3_2_sleepstudy_fm06_correlated_ML(fm06ML):
    """fm06 <- lmer(Reaction ~ 1+Days + (1+Days|Subject),
    sleepstudy, REML=FALSE)  -- correlated REs"""
    m = fm06ML

    _assert_ml_summary(
        m,
        AIC=1763.9393,
        BIC=1783.0971,
        loglike=-875.9697,
        deviance=1751.9393,
        df_resid=174,
        atol=0.1,
    )
    np.testing.assert_allclose(m.sigma, 25.5918, atol=5e-3)
    _assert_re_vector(m, "Subject", sds=[23.7803, 5.7168], corr=[0.0813])
    _assert_fixed(m, "(Intercept)", 251.405, se=6.632, tval=37.907)
    _assert_fixed(m, "Days", 10.467, se=1.502, tval=6.968)


def test_sleepstudy_reml_theta_matches_lme4_nloptwrap():
    """hea's lmer uses NLopt ``LN_BOBYQA`` — lme4's DEFAULT ``nloptwrap`` —
    so θ̂/σ̂ land on lme4's fit to the CHOLMOD floor (~1e-9).
    """
    data = load_dataset("lme4", "sleepstudy")
    m = gmm("Reaction ~ Days + (Days|Subject)", data, REML=True)
    np.testing.assert_allclose(
        m.theta,
        [0.9667417739793641, 0.01516905889466504, 0.2309099532076919],
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(m.sigma, 25.591795721655899, rtol=0, atol=1e-6)


def test_bates_3_2_sleepstudy_LRT_fm07_vs_fm06(fm06ML, fm07ML):
    """anova(fm07, fm06): test whether the (Intercept,Days) correlation
    is non-zero. Book: χ²=0.0639 on 1 df, p=0.8004."""
    chisq, df, p = _lrt(fm07ML, fm06ML)
    np.testing.assert_allclose(chisq, 0.0639, atol=5e-3)
    assert df == 1
    np.testing.assert_allclose(p, 0.8004, atol=5e-3)


_SLEEP_F = "Reaction ~ Days + (Days|Subject)"
_MAXEVAL_MSG = (
    "convergence code 5 from nloptwrap: NLOPT_MAXEVAL_REACHED: Optimization "
    "stopped because maxeval (above) was reached."
)


def _messages(caught):
    """The first line of each caught warning's message."""
    return [str(w.message).split("\n")[0] for w in caught]


_SLEEP_THETA = (0.9667417739793641, 0.01516905889466504, 0.2309099532076919)
_SLEEP_SIGMA = 25.591795721655899


@pytest.fixture(scope="module")
def sleepstudy_data():
    return load_dataset("lme4", "sleepstudy")


def test_lmm_optimizer_nloptwrap_explicit_accepted(sleepstudy_data):
    """control(optimizer="nloptwrap") — lme4's lmer default, which the LMM
    path runs — is accepted and gives the default fit."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, control={"optimizer": "nloptwrap"})
    np.testing.assert_allclose(m.theta, _SLEEP_THETA, rtol=0, atol=1e-7)
    np.testing.assert_allclose(m.sigma, _SLEEP_SIGMA, rtol=0, atol=1e-6)


@pytest.mark.parametrize("opt", ["bobyqa", "Nelder_Mead"])
def test_lmm_optimizer_alternatives_converge_to_same_optimum(sleepstudy_data, opt):
    """#1: control(optimizer="bobyqa"/"Nelder_Mead") was silently ignored —
    NLopt BOBYQA ran regardless. Now honored: the other two ported optimizers
    minimize the SAME profiled deviance and land on the same θ̂/σ̂."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, control={"optimizer": opt})
    np.testing.assert_allclose(m.theta, _SLEEP_THETA, rtol=0, atol=1e-4)
    np.testing.assert_allclose(m.sigma, _SLEEP_SIGMA, rtol=0, atol=1e-3)


def test_lmm_optimizer_unsupported_raises(sleepstudy_data):
    """#1: an un-ported optimizer must raise, not silently fall back to NLopt
    BOBYQA."""
    with pytest.raises(NotImplementedError, match="separate port"):
        gmm(_SLEEP_F, sleepstudy_data, REML=True, control={"optimizer": "nlminbwrap"})


def test_lmm_start_theta_array_gives_valid_fit(sleepstudy_data):
    """#3: start= (θ vector) was silently ignored (θ₀=identity always). A warm
    start near the optimum now produces a correct fit."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, start=np.array(_SLEEP_THETA))
    np.testing.assert_allclose(m.theta, _SLEEP_THETA, rtol=0, atol=1e-4)


def test_lmm_start_theta_dict_form(sleepstudy_data):
    """#3: start={'theta': ...} — lme4's named-list form."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, start={"theta": list(_SLEEP_THETA)})
    np.testing.assert_allclose(m.theta, _SLEEP_THETA, rtol=0, atol=1e-4)


def test_lmm_start_is_actually_used(sleepstudy_data):
    """#2+#3: a far start + a 2-evaluation cap leaves θ̂ pinned at that start —
    proving start= is the optimizer's θ₀ (not the identity [1,0,1]) AND that
    optCtrl's maxeval bites. If start were dropped, θ̂ would sit at the
    identity start instead. R warns the same three times."""
    with pytest.warns(UserWarning) as caught:
        m = gmm(
            _SLEEP_F,
            sleepstudy_data,
            REML=True,
            start=np.array([5.0, 0.0, 5.0]),
            control={"optCtrl": {"maxeval": 2}},
        )
    assert _messages(caught) == [
        _MAXEVAL_MSG,
        "unable to evaluate scaled gradient",
        "Model failed to converge: degenerate  Hessian with 2 negative eigenvalues",
    ]
    np.testing.assert_allclose(m.theta, [5.0, 0.0, 5.0], rtol=0, atol=1e-9)


def test_lmm_start_bad_shape_raises(sleepstudy_data):
    with pytest.raises(ValueError, match="shape"):
        gmm(_SLEEP_F, sleepstudy_data, REML=True, start=np.array([1.0, 2.0]))


def test_lmm_start_fixef_rejected(sleepstudy_data):
    """#3: lmer profiles β out of the deviance, so a beta/fixef start has no
    meaning and must raise rather than be silently dropped."""
    with pytest.raises(ValueError, match="profiles"):
        gmm(
            _SLEEP_F,
            sleepstudy_data,
            REML=True,
            start={"theta": list(_SLEEP_THETA), "fixef": [0.0, 0.0]},
        )


def test_lmm_optctrl_maxeval_starves_optimizer(sleepstudy_data):
    """#2: optCtrl was silently dropped on the LMM path. A tiny maxeval now
    starves the optimizer so it stops far short of the optimum (much worse
    REML criterion) — proof the knob is threaded through. R warns the same
    three times."""
    full = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    with pytest.warns(UserWarning) as caught:
        capped = gmm(
            _SLEEP_F, sleepstudy_data, REML=True, control={"optCtrl": {"maxeval": 2}}
        )
    assert _messages(caught) == [
        _MAXEVAL_MSG,
        "unable to evaluate scaled gradient",
        "Model failed to converge: degenerate  Hessian with 1 negative eigenvalues",
    ]
    assert capped.REML_criterion > full.REML_criterion + 1.0


def test_lmm_optctrl_check_derivatives_warns(sleepstudy_data):
    """nloptr warns that its derivative checker is skipped for an algorithm
    without gradients, and fits as without it."""
    base = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    with pytest.warns(UserWarning, match="Skipping derivative checker because"):
        m = gmm(
            _SLEEP_F,
            sleepstudy_data,
            REML=True,
            control={"optCtrl": {"check_derivatives": True}},
        )
    np.testing.assert_array_equal(m.theta, base.theta)


def test_lmm_optctrl_unknown_key_is_dropped(sleepstudy_data):
    """nloptr keeps only the option names it knows: an unknown optCtrl name
    reaches nloptwrap and is dropped without a warning, as in R."""
    import warnings

    base = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = gmm(_SLEEP_F, sleepstudy_data, REML=True, control={"optCtrl": {"bogus": 1}})
    np.testing.assert_array_equal(m.theta, base.theta)


_W = np.tile([1.0, 2.0, 3.0], 60)  # == R rep(c(1,2,3), len=180)
_W_THETA = (0.5720719237602743, 0.02526250546376536, 0.1520012796905056)
_W_SIGMA = 38.62892535113247
_W_BETA = (251.804690405274, 10.43587074687652)
_W_SE = (6.446985455645814, 1.573630563126574)
_W_REMLCRIT = 1778.291462756913
_W_ML_THETA = (0.5468139587813955, 0.02800468576341488, 0.1458069717176397)
_W_ML_DEV = 1786.531026746311


def test_lmm_weights_deviance_fn_bit_exact(sleepstudy_data):
    """#4 headline: hea's weighted profiled REML deviance, evaluated at lme4's
    exact θ̂, equals lme4's REMLcrit — the function the optimizer minimizes
    carries lmerResp::Laplace's ``-log|W|`` term, as lme4's devfun does, and
    so does the ``devFunOnly`` handle."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W)
    dev_at_lme4 = m._reml_deviance(np.array(_W_THETA))
    np.testing.assert_allclose(dev_at_lme4, _W_REMLCRIT, rtol=0, atol=1e-6)
    h = gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W, devFunOnly=True)
    np.testing.assert_allclose(
        h.devfun(np.array(_W_THETA)), _W_REMLCRIT, rtol=0, atol=1e-6
    )


def test_lmm_weights_reml_matches_lme4(sleepstudy_data):
    """#4: weighted REML fit reproduces lme4 (θ̂/σ̂/β̂/se at flat-surface
    optimizer scatter; criterion ~1e-8)."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W)
    np.testing.assert_allclose(m.theta, _W_THETA, rtol=0, atol=1e-4)
    np.testing.assert_allclose(m.sigma, _W_SIGMA, rtol=0, atol=1e-3)
    np.testing.assert_allclose(m._beta, _W_BETA, rtol=0, atol=1e-3)
    np.testing.assert_allclose(m._se_beta, _W_SE, rtol=0, atol=1e-3)
    np.testing.assert_allclose(m.REML_criterion, _W_REMLCRIT, rtol=0, atol=1e-5)


def test_lmm_weights_ml_matches_lme4(sleepstudy_data):
    """#4: weighted ML fit + deviance (bit-exact at lme4's θ̂)."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=False, weights=_W)
    np.testing.assert_allclose(m.theta, _W_ML_THETA, rtol=0, atol=1e-4)
    np.testing.assert_allclose(m.sigma, 38.63274937880161, rtol=0, atol=1e-3)
    dev_at_lme4 = m._ml_deviance(np.array(_W_ML_THETA))
    np.testing.assert_allclose(dev_at_lme4, _W_ML_DEV, rtol=0, atol=1e-6)


# lme4 2.0.1 on sleepstudy with weights = rep(c(1, 2, 3), length.out = 180):
# θ̂ of the REML fit at full precision, predict(se.fit = TRUE) at rows
# c(1, 2, 50, 100, 180), refitML, profile CIs of the ML fit, and the Cook's
# distances of influence(groups = "Subject").
_W_THETA_R = (0.5720719236897892, 0.02526250547681826, 0.1520012797088915)
_W_PRED_ROWS = [0, 1, 49, 99, 179]
_W_SE_FIT = (
    12.7316095971155,
    10.9645942315517,
    14.9005349119405,
    15.0805957424089,
    13.8066846555940,
)
_W_FIT = (
    254.879909702446,
    274.234712231974,
    349.477733658042,
    461.757490563229,
    370.586044097848,
)
_W_REFITML_THETA = (0.546814149639, 0.028007020749, 0.145804807816)
_W_REFITML_DEV = 1786.5310267422
_W_CI_ML_VC = (
    (11.09188385, 34.81135087),
    (3.72590931, 8.86985260),
    (-0.44376550, 0.91437872),
    (34.56096970, 43.57222752),
)
_W_COOKS_SUBJ = (0.0837540384, 0.1363678354, 0.1008204630, 0.0587491113)


def test_lmm_weights_se_fit_matches_lme4(sleepstudy_data):
    """Weighted LMM ``se.fit``: the Henderson factors carry the prior weights,
    as lme4's vcov_full reads them off pp. Held at lme4's θ̂ (one evaluation
    from that start), fit and se agree with lme4 to the CHOLMOD floor."""
    with pytest.warns(UserWarning) as caught:
        m = gmm(
            _SLEEP_F,
            sleepstudy_data,
            REML=True,
            weights=_W,
            start={"theta": np.array(_W_THETA_R)},
            control={"optCtrl": {"maxeval": 1}, "calc.derivs": False},
        )
    assert _messages(caught) == [_MAXEVAL_MSG]
    np.testing.assert_array_equal(m.theta, _W_THETA_R)
    p = m.predict(newdata=sleepstudy_data[_W_PRED_ROWS], se_fit=True)
    np.testing.assert_allclose(p["fit"].to_numpy(), _W_FIT, rtol=0, atol=1e-7)
    np.testing.assert_allclose(p["se.fit"].to_numpy(), _W_SE_FIT, rtol=0, atol=1e-8)


def test_lmm_weights_refitML_matches_lme4(sleepstudy_data):
    """refitML keeps the prior weights and runs bobyqa from the REML θ̂, as
    lme4's refitML.merMod does."""
    from hea.R import refitML

    m = refitML(gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W))
    assert m.REML is False
    np.testing.assert_allclose(m.theta, _W_REFITML_THETA, rtol=0, atol=1e-5)
    np.testing.assert_allclose(m.deviance, _W_REFITML_DEV, rtol=0, atol=1e-8)


def test_lmm_weights_profile_confint(sleepstudy_data):
    """Weighted ML profile: every profiled deviance weights the residuals,
    X and Z as the fit's does, so ζ is zero at the optimum and the
    variance-component intervals match lme4's. lme4 2.0.1's fixed-effect
    profile of a weighted fit leaves X and Z unweighted, so its rows are
    non-monotonic (it warns so) and collapse to a sliver around β̂; hea's
    are checked against the Wald half-width instead."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=False, weights=_W)
    ci = m.confint(method="profile")
    lo, hi = ci["2.5 %"].to_numpy(), ci["97.5 %"].to_numpy()
    np.testing.assert_allclose(np.c_[lo[:4], hi[:4]], _W_CI_ML_VC, rtol=0, atol=2e-3)
    beta = np.asarray(m._beta, dtype=float).ravel()
    half_wald = 1.959963984540054 * np.sqrt(np.diag(m._vcov_beta_arr))
    np.testing.assert_allclose(beta - lo[4:], half_wald, rtol=0.1)
    np.testing.assert_allclose(hi[4:] - beta, half_wald, rtol=0.1)


def test_lmm_weights_influence_keeps_weights(sleepstudy_data):
    """influence(groups=) refits on the remaining rows with their prior
    weights, from θ̂, as lme4's update(model, subset=, start=) does."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W)
    cd = np.asarray(m.influence(groups="Subject").cooks_distance())
    np.testing.assert_allclose(cd[:4], _W_COOKS_SUBJ, rtol=0, atol=2e-5)


def test_lmm_crossed_se_fit_applies_fill_permutation():
    """se.fit with crossed random effects, whose CHOLMOD factor is permuted:
    each row's variance goes through L⁻¹P, the factor of the permuted
    Henderson matrix. lme4 2.0.1's vcov_full solves Lambdat against L with
    system = "L" alone, skipping "P", so its se.fit is off whenever the
    fill-reducing permutation is not the identity; the oracle is R's
    vcov_full with system = "P" applied first, held at lme4's θ̂."""
    rng = np.random.default_rng(20261208)
    n = 300
    g1 = rng.integers(0, 30, n)
    g2 = rng.integers(0, 12, n)
    x = rng.normal(size=n)
    y = (
        1.0
        + 0.5 * x
        + rng.normal(0, 0.9, 30)[g1]
        + rng.normal(0, 0.6, 12)[g2]
        + rng.normal(0, 1.0, n)
    )
    d = pl.DataFrame(
        {"y": y, "x": x, "a": [f"a{v:02d}" for v in g1], "b": [f"b{v:02d}" for v in g2]}
    )
    theta = np.array([0.9343158748960487, 0.7204037347760159])
    with pytest.warns(UserWarning) as caught:
        m = gmm(
            "y ~ x + (1 | a) + (1 | b)",
            d,
            start={"theta": theta},
            control={"optCtrl": {"maxeval": 1}, "calc.derivs": False},
        )
    assert _messages(caught) == [_MAXEVAL_MSG]
    np.testing.assert_array_equal(m.theta, theta)
    se = m.predict(se_fit=True)["se.fit"].to_numpy()[[0, 1, 49, 99, 299]]
    np.testing.assert_allclose(
        se,
        [
            0.3833950706969,
            0.3389739051129,
            0.3533740798057,
            0.3413272323861,
            0.3411776866559,
        ],
        rtol=0,
        atol=1e-10,
    )


def test_lmm_weights_residuals_response_and_pearson(sleepstudy_data):
    """#4: residuals = y−μ on the original scale; the 'scaled' (Pearson)
    residuals fold in √w — matches lme4 residuals(type='pearson')."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W)
    np.testing.assert_allclose(
        m.residuals[:3],
        [-5.319909703504237, -15.53001223271121, -42.78891476191828],
        rtol=0,
        atol=5e-3,
    )
    np.testing.assert_allclose(
        (m.scaled_residuals * m.sigma)[:3],
        [-5.319909703504237, -21.96275392332027, -74.1125743683764],
        rtol=0,
        atol=5e-3,
    )


def test_lmm_unit_weights_reproduce_unweighted(sleepstudy_data):
    """#4: all-ones weights must reproduce the unweighted fit (√w≡1)."""
    m_w = gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=np.ones(180))
    m_0 = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    np.testing.assert_allclose(m_w.theta, m_0.theta, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        m_w.REML_criterion, m_0.REML_criterion, rtol=0, atol=1e-9
    )


def test_lmm_weights_bad_length_raises(sleepstudy_data):
    with pytest.raises(ValueError, match="length"):
        gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=np.ones(5))


def test_fit_contract_satisfied_by_lmm_fits(sleepstudy_data):
    """Every _FIT_CONTRACT attribute is present on a fitted LMM — REML, ML, and
    weighted. (The GLMM path is exercised by the glmer suite, which now also
    runs _assert_fit_contract on every fit.)"""
    for m in (
        gmm(_SLEEP_F, sleepstudy_data, REML=True),
        gmm(_SLEEP_F, sleepstudy_data, REML=False),
        gmm(_SLEEP_F, sleepstudy_data, REML=True, weights=_W),
    ):
        missing = [a for a in gmm._FIT_CONTRACT if not hasattr(m, a)]
        assert not missing, f"fit missing contract attrs: {missing}"


def test_fit_contract_is_enforced(sleepstudy_data):
    """_assert_fit_contract raises (naming the gap) when a contract attribute is
    absent — so the _ranef/_Z_sp_solve class of bug fails loudly at fit time."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    del m._Z_sp_solve
    with pytest.raises(RuntimeError, match=r"_Z_sp_solve"):
        m._assert_fit_contract()


def test_vcov_method_matches_attr_and_se(fm06ML):
    """#14: vcov() == the vcov_beta attr, its diagonal is se², and
    correlation=True is unit-diagonal + symmetric."""
    m = fm06ML
    V = m.vcov().to_numpy()
    np.testing.assert_allclose(V, m.vcov_beta.to_numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(
        np.sqrt(np.diag(V)), m.se_bhat.to_numpy().ravel(), rtol=0, atol=1e-12
    )
    C = m.vcov(correlation=True).to_numpy()
    np.testing.assert_allclose(np.diag(C), 1.0, atol=1e-12)
    np.testing.assert_allclose(C, C.T, atol=1e-12)


def test_vcov_full_joint_matches_lme4(sleepstudy_data):
    """#14: vcov(full=True) is the joint [b̂; β̂] conditional covariance
    (lme4 vcov(full=TRUE)). The bottom-right p×p block == the default vcov; the
    RE blocks inflate the postVar by the fixed-effect uncertainty. Labels are
    '<grp>.<level>.<comp>' then the fixed-effect names."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    Vf = m.vcov(full=True)
    A = Vf.to_numpy()
    assert A.shape == (38, 38)
    assert Vf.columns[:2] == ["Subject.308.(Intercept)", "Subject.308.Days"]
    assert Vf.columns[-2:] == ["(Intercept)", "Days"]
    np.testing.assert_allclose(A[-2:, -2:], m.vcov().to_numpy(), atol=1e-9)
    np.testing.assert_allclose(
        A[:2, :2],
        [[171.616396993957, -19.7195640120661], [-19.7195640120661, 6.96558466442668]],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        A[:2, 2:4],
        [[25.9108094732363, 1.72493958602702], [1.72493958602702, 1.65330175214122]],
        atol=1e-4,
    )
    np.testing.assert_allclose(A, A.T, atol=1e-9)  # symmetric


def test_loglik_reml_toggle_matches_lme4(sleepstudy_data):
    """#19: logLik(REML=) recomputes the other criterion at the fitted θ̂ (no
    refit) — so a single REML fit reports both REML and ML log-likelihoods."""
    mR = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    np.testing.assert_allclose(mR.logLik(), -871.8141359800, atol=1e-5)
    np.testing.assert_allclose(mR.logLik(REML=True), -871.8141359800, atol=1e-5)
    np.testing.assert_allclose(mR.logLik(REML=False), -875.9929332160, atol=1e-5)
    mM = gmm(_SLEEP_F, sleepstudy_data, REML=False)
    np.testing.assert_allclose(mM.logLik(), -875.9696722445, atol=1e-5)
    np.testing.assert_allclose(mM.logLik(REML=False), -875.9696722445, atol=1e-5)
    np.testing.assert_allclose(mM.logLik(REML=True), -871.8368952841, atol=1e-5)


def test_ranef_condvar_matches_lme4_postvar(sleepstudy_data):
    """#21: ranef(condVar=True) appends per-level conditional-SD columns
    (√diag(postVar)) matching lme4's ranef(m, condVar=TRUE); the BLUP columns
    and the default ranef() are unchanged."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    plain = m.ranef()["Subject"]
    assert "(Intercept) condsd" not in plain.columns  # default: BLUPs only
    cv = m.ranef(condVar=True)["Subject"]
    np.testing.assert_allclose(
        cv["(Intercept) condsd"].to_numpy()[0], 12.0708569506, atol=1e-5
    )
    np.testing.assert_allclose(cv["Days condsd"].to_numpy()[0], 2.3048390209, atol=1e-5)
    np.testing.assert_allclose(
        cv["(Intercept)"].to_numpy(), plain["(Intercept)"].to_numpy(), atol=0
    )


def test_ranef_postvar_drop_whichel(sleepstudy_data):
    """#21: ranef(postVar=True) attaches the full (c×c×n_levels) conditional
    covariance arrays (lme4's postVar); drop= reduces scalar bars to level-named
    vectors; whichel= selects grouping factors, one frame per factor with its
    terms side by side. postVar diag == condsd²."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    rf = m.ranef(postVar=True)
    assert isinstance(rf, dict)  # back-compat dict access
    pv = rf.postVar["Subject"]
    assert pv.shape == (2, 2, 18)
    np.testing.assert_allclose(
        pv[:, :, 0],
        [[145.705587520721, -21.4445035980931], [-21.4445035980931, 5.31228291228546]],
        atol=1e-4,
    )
    cv = m.ranef(condVar=True)["Subject"]
    np.testing.assert_allclose(
        cv["(Intercept) condsd"].to_numpy()[0], np.sqrt(pv[0, 0, 0]), atol=1e-7
    )
    dy = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"), REML=True)
    dv = dy.ranef(drop=True)["Batch"]
    assert len(dv) == 6 and "A" in list(dv.names)
    m2 = gmm(
        "Reaction ~ Days + (1|Subject) + (0+Days|Subject)", sleepstudy_data, REML=True
    )
    r2 = m2.ranef(whichel="Subject")
    assert list(r2) == ["Subject"]
    assert r2["Subject"].columns == ["Subject", "(Intercept)", "Days"]


def test_predicates_match_lme4(sleepstudy_data, fm06ML):
    """#17: isREML/isLMM/isGLMM/isNLMM/isSingular on an LMM. A REML LMM is
    isREML; an ML LMM is not; neither is a GLMM. isSingular flags a boundary
    fit (Dyestuff2, variance → 0) and is False for sleepstudy."""
    from hea import R

    mR = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    assert (mR.isREML(), mR.isLMM(), mR.isGLMM(), mR.isNLMM()) == (
        True,
        True,
        False,
        False,
    )
    assert fm06ML.isREML() is False and fm06ML.isLMM() is True
    assert mR.isSingular() is False
    sing = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff2"), REML=True)
    assert sing.isSingular() is True
    assert R.isREML(mR) is True and R.isLMM(mR) is True
    assert R.isGLMM(mR) is False and R.isSingular(sing) is True
    with pytest.raises(TypeError):
        R.isREML(object())


def test_getME_matches_contract_and_lme4(sleepstudy_data):
    """#11: getME(name) extracts named pieces off the fit→accessor contract.
    θ/β match the pinned lme4 values; b = Λu equals the concatenated ranef
    BLUPs; lower = [0, −inf, 0]; dims are right; an unknown name raises."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    np.testing.assert_allclose(m.getME("theta"), _SLEEP_THETA, atol=1e-7)
    np.testing.assert_allclose(m.getME("beta"), m._beta, atol=0)
    np.testing.assert_array_equal(m.getME("fixef"), m.getME("beta"))
    assert m.getME("n") == 180 and m.getME("p") == 2 and m.getME("q") == 36
    assert m.getME("n_rtrms") == 1 and m.getME("n_rfacs") == 1
    np.testing.assert_array_equal(m.getME("lower"), [0.0, -np.inf, 0.0])
    assert m.getME("X").shape == (180, 2)
    Z, Zt, Lam, Lamt = (m.getME(k) for k in ("Z", "Zt", "Lambda", "Lambdat"))
    # sparse, as lme4's dgCMatrix
    assert all(issparse(M) and M.format == "csc" for M in (Z, Zt, Lam, Lamt))
    assert Z.shape == (180, 36) and Lam.shape == (36, 36)
    np.testing.assert_array_equal(Zt.toarray(), Z.toarray().T)
    np.testing.assert_array_equal(Lamt.toarray(), Lam.toarray().T)
    np.testing.assert_allclose(m.getME("mu"), m.fitted, atol=0)
    np.testing.assert_allclose(m.getME("y"), m.y, atol=0)
    assert m.getME("sigma") == pytest.approx(m.sigma)
    assert m.getME("is_REML") is True and m.getME("REML") == 2  # p when REML
    b = m.getME("b").reshape(18, 2)
    rf = m.ranef()["Subject"]
    np.testing.assert_allclose(b[:, 0], rf["(Intercept)"].to_numpy(), atol=1e-9)
    np.testing.assert_allclose(b[:, 1], rf["Days"].to_numpy(), atol=1e-9)
    with pytest.raises(ValueError, match="not supported"):
        m.getME("Cm")  # a real lme4 name hea doesn't expose


def test_getME_advanced_names_match_lme4(sleepstudy_data):
    """#11: the advanced getME pieces — RX/A/Tlist/ST/mmList/Tp/devcomp and the
    per-term dims — bit-exact to lme4 2.0.1. RX (fixed-effect Cholesky) and A
    (=Λᵀ Zᵀ) are basis-invariant; RZX is in hea's Cholesky basis but satisfies
    the invariant RXᵀRX + RZXᵀRZX = XᵀX."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    np.testing.assert_allclose(
        m.getME("RX"),
        [[3.7859220865198, 2.299136523593964], [0.0, 16.555807462279105]],
        atol=1e-8,
    )
    RX, RZX, X = m.getME("RX"), m.getME("RZX"), m.getME("X")
    np.testing.assert_allclose(RX.T @ RX + RZX.T @ RZX, X.T @ X, atol=1e-6)
    A = m.getME("A")
    assert issparse(A) and A.shape == (36, 180)
    np.testing.assert_allclose(
        A.toarray()[:3, :3],
        [
            [0.96674177397936, 0.98191083287403, 0.99707989176869],
            [0.0, 0.23090995320769, 0.46181990641538],
            [0.0, 0.0, 0.0],
        ],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        m.getME("Tlist")[0],
        [[0.96674177397936, 0.0], [0.01516905889467, 0.23090995320769]],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        m.getME("ST")["Subject"],
        [[0.96674177397936, 0.0], [0.01569091075089, 0.23090995320769]],
        atol=1e-8,
    )
    np.testing.assert_allclose(m.getME("mmList")[0][:3], [[1, 0], [1, 1], [1, 2]])
    np.testing.assert_array_equal(m.getME("Tp"), [0, 3])
    assert m.getME("p_i").tolist() == [2] and m.getME("l_i").tolist() == [18]
    assert m.getME("q_i").tolist() == [36] and m.getME("m_i").tolist() == [3]
    assert m.getME("k") == 1 and m.getME("m") == 3
    cmp = m.getME("devcomp")["cmp"]
    np.testing.assert_allclose(cmp["ldL2"], 75.9613332066632, atol=1e-6)
    np.testing.assert_allclose(cmp["ldRX2"], 8.27605283509015, atol=1e-6)
    np.testing.assert_allclose(cmp["wrss"], 98881.5684446342, atol=1e-3)
    np.testing.assert_allclose(cmp["ussq"], 17697.7530254616, atol=1e-3)
    np.testing.assert_allclose(cmp["sigmaREML"], 25.5917957216559, atol=1e-6)
    np.testing.assert_allclose(cmp["sigmaML"], 25.4492219341985, atol=1e-6)
    assert m.getME("devcomp")["dims"]["nmp"] == 178


def test_VarCorr_matches_lme4(sleepstudy_data):
    """#10: VarCorr() repackages sd_re/corr_re/sigma into lme4's object — a
    per-bar covariance σ²ΛΛᵀ with stddev/correlation views and residual sc.
    Std.Dev. = [24.740, 5.922], corr = 0.0655, sc = 25.592 (lme4 4.x)."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    vc = m.VarCorr()
    assert vc.sc == pytest.approx(25.5918, abs=1e-3)
    np.testing.assert_allclose(vc.stddev("Subject"), [24.7404, 5.9221], atol=1e-2)
    np.testing.assert_allclose(vc.stddev("Subject"), m.sd_re["Subject"], atol=0)
    assert vc.correlation("Subject")[0, 1] == pytest.approx(0.0655, abs=1e-3)
    sd, corr = m.sd_re["Subject"], m.corr_re["Subject"]
    np.testing.assert_allclose(vc["Subject"], np.outer(sd, sd) * corr, atol=1e-9)
    txt = repr(vc)
    assert "Std.Dev." in txt and "Residual" in txt and "Corr" in txt
    assert "Variance" not in txt
    assert set(vc.as_dict()) == {"Subject", "sc"}


def test_coef_is_fixef_plus_ranef(sleepstudy_data):
    """#12: coef() = fixef broadcast to each level + the matching ranef BLUP
    (lme4 coef.merMod). fixef() stays fixed-effects-only after the change."""
    from hea import R

    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    cf = m.coef()["Subject"]
    fx = dict(zip(m.column_names, np.asarray(m._beta).ravel()))
    rf = m.ranef()["Subject"]
    np.testing.assert_allclose(
        cf["(Intercept)"].to_numpy(),
        fx["(Intercept)"] + rf["(Intercept)"].to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cf["Days"].to_numpy(), fx["Days"] + rf["Days"].to_numpy(), atol=1e-12
    )
    row0 = cf.row(0, named=True)  # Subject 308 (first level)
    assert row0["Subject"] == "308"
    np.testing.assert_allclose(
        [row0["(Intercept)"], row0["Days"]], [253.6637, 19.6663], atol=1e-2
    )
    assert isinstance(R.coef(m), dict)
    np.testing.assert_allclose(list(R.fixef(m)), [251.4051, 10.4673], atol=1e-3)


def test_extractAIC_and_rePCA_match_lme4(sleepstudy_data, fm06ML):
    """#20: extractAIC()=(edf,AIC) on the fit's own criterion (REML AIC for a
    REML fit, ML for ML); rePCA() = the singular values and left singular
    vectors of each grouping factor's relative Cholesky factors, lme4's to
    the bit, terms on one factor in one block-diagonal."""
    mR = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    edf, aic = mR.extractAIC()
    assert edf == 6
    np.testing.assert_allclose(aic, 1755.6283, atol=1e-2)  # REML AIC
    np.testing.assert_allclose(mR.extractAIC(k=0)[1], -2 * mR.logLik(), atol=1e-9)
    assert fm06ML.extractAIC() == (6, pytest.approx(fm06ML.AIC))  # ML AIC
    pc = mR.rePCA()["Subject"]
    assert pc.sdev.tolist() == [0.96686797227903676, 0.23087981420010037]
    assert pc.rotation.ravel(order="F").tolist() == [
        -0.99986158405065051,
        -0.016637690336226533,
        -0.016637690336226533,
        0.9998615840506504,
    ]
    assert repr(mR.rePCA()) == (
        "$Subject\n"
        "Standard deviations (1, .., p=2):\n"
        "[1] 0.9668680 0.2308798\n"
        "\n"
        "Rotation (n x k) = (2 x 2):\n"
        "            [,1]        [,2]\n"
        "[1,] -0.99986158 -0.01663769\n"
        "[2,] -0.01663769  0.99986158\n"
        "\n"
        'attr(,"class")\n'
        '[1] "prcomplist"'
    )
    m2 = gmm(
        "Reaction ~ Days + (1 | Subject) + (0 + Days | Subject)",
        sleepstudy_data,
        REML=True,
    )
    pc2 = m2.rePCA()
    assert list(pc2) == ["Subject"]
    assert pc2["Subject"].sdev.tolist() == [0.97989652778516489, 0.23423122533865529]


def test_getData_and_R_generic_routing(sleepstudy_data):
    """#18 + routing: getData() returns the fit's data frame; the new hea.R
    generics delegate to the methods and thread the new method kwargs
    (vcov correlation=, logLik REML=)."""
    from hea import R

    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    assert m.getData() is m.data
    assert R.getData(m) is m.data
    assert R.VarCorr(m).sc == pytest.approx(m.sigma)
    np.testing.assert_array_equal(R.getME(m, "theta"), m.getME("theta"))
    assert R.extractAIC(m) == m.extractAIC()
    np.testing.assert_array_equal(R.rePCA(m)["Subject"].sdev, m.rePCA()["Subject"].sdev)
    np.testing.assert_allclose(
        R.vcov(m, correlation=True).to_numpy(),
        m.vcov(correlation=True).to_numpy(),
        atol=0,
    )
    assert R.logLik(m, REML=False) == pytest.approx(m.logLik(REML=False))
    with pytest.raises(TypeError):  # REML= meaningless off a mixed model
        R.logLik(object(), REML=True)


def test_residuals_type_default_and_scaled(sleepstudy_data):
    """#27: LMM residual types all collapse to y−μ; the R generic defaults to
    'response' (lme4's LMM default, not 'deviance'); scaled= divides by σ̂."""
    from hea import R

    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    r = m.residuals_of("response")
    for t in ("deviance", "working", "pearson"):
        np.testing.assert_allclose(m.residuals_of(t), r, atol=1e-12)
    np.testing.assert_allclose(
        m.residuals_of("response", scaled=True), r / m.sigma, atol=1e-12
    )
    np.testing.assert_allclose(R.residuals(m), r, atol=1e-12)  # default = response
    np.testing.assert_allclose(R.residuals(m, scaled=True), r / m.sigma, atol=1e-12)
    with pytest.raises(TypeError):  # scaled= is mixed-model only
        R.residuals(object(), scaled=True)


def test_predict_population_sentinels(sleepstudy_data):
    """#22: re_form accepts lme4's no-RE sentinels (False / 'NA' / NaN / '~0')
    for population-level (Xβ); a partial-bars formula and newparams= raise."""
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    pop = m.predict(re_form=False)["fit"].to_numpy()
    for s in ("NA", "~0", "~ 0", float("nan")):
        np.testing.assert_allclose(m.predict(re_form=s)["fit"].to_numpy(), pop, atol=0)
    assert not np.allclose(pop, m.predict()["fit"].to_numpy())  # pop != full-RE
    np.testing.assert_allclose(
        m.predict(re_form="~(1+Days|Subject)")["fit"].to_numpy(),
        m.predict()["fit"].to_numpy(),
        atol=1e-9,
    )


def test_predict_newparams_partial_bars_na_action(sleepstudy_data):
    """#22: predict newparams (β/θ substitution with the fitted modes kept),
    partial-bars re_form (a subset of RE terms), and na.omit / na.exclude — all
    bit-exact / correct vs lme4 2.0.1."""
    import polars as pl

    fm7 = gmm(
        "Reaction ~ Days + (1|Subject) + (0+Days|Subject)", sleepstudy_data, REML=True
    )
    np.testing.assert_allclose(
        fm7.predict(re_form="~(1|Subject)")["fit"].to_numpy()[:3],
        [252.917769618, 263.385055577, 273.852341537],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        fm7.predict(re_form="~(0+Days|Subject)")["fit"].to_numpy()[:3],
        [251.405104848, 271.195887848, 290.986670847],
        atol=1e-4,
    )
    fm = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    np.testing.assert_allclose(  # substitute β, keep modes
        fm.predict(newparams={"beta": [240, 11]})["fit"].to_numpy()[:3],
        [242.25855095, 262.457526715, 282.656502481],
        atol=1e-4,
    )
    np.testing.assert_allclose(  # population at new β
        fm.predict(re_form="NA", newparams={"beta": [250, 10]})["fit"].to_numpy()[:3],
        [250.0, 260.0, 270.0],
        atol=1e-9,
    )
    with pytest.raises(ValueError, match="length"):
        fm.predict(newparams={"beta": [1, 2, 3]})
    nd = sleepstudy_data.head(4).with_columns(pl.Series("Days", [0.0, None, 2.0, 3.0]))
    base = fm.predict(sleepstudy_data.head(4))["fit"].to_numpy()
    om = fm.predict(nd, na_action="na.omit")
    assert om.height == 3
    np.testing.assert_allclose(om["fit"].to_numpy(), base[[0, 2, 3]], atol=1e-9)
    ex = fm.predict(nd, na_action="na.exclude")["fit"].to_numpy()
    assert ex.shape == (4,) and np.isnan(ex[1])
    np.testing.assert_allclose(ex[[0, 2, 3]], base[[0, 2, 3]], atol=1e-9)


def test_simulate_newparams_newdata_bit_exact(sleepstudy_data):
    """#25: simulate newparams (β/θ/σ substitution, draw order preserved) and
    newdata (fresh design — newdata's grouping levels set the RE-draw dimension
    q) reproduce R's simulate(seed=42) bit-for-bit (lme4 2.0.1)."""
    fm = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    np.testing.assert_allclose(  # default preserved
        fm.simulate(nsim=1, seed=42)["sim_1"].to_numpy()[:3],
        [265.247804221, 271.209734781, 238.864548297],
        atol=1e-2,
    )
    np.testing.assert_allclose(  # newparams β=(250,10)
        fm.simulate(
            nsim=1,
            seed=42,
            newparams={"beta": [250, 10], "theta": fm.theta, "sigma": fm.sigma},
        )["sim_1"].to_numpy()[:3],
        [263.842699372, 269.337343973, 236.524871529],
        atol=1e-2,
    )
    np.testing.assert_allclose(  # newdata (subject 308 ×6)
        fm.simulate(nsim=1, seed=42, newdata=sleepstudy_data.head(6))[
            "sim_1"
        ].to_numpy()[:3],
        [294.616627039, 309.182078615, 310.994409646],
        atol=1e-2,
    )


def test_profile_vector_bar(sleepstudy_data):
    """profile() of a correlated (1 + Days | Subject) bar: the bar's standard
    deviations, then their correlation, σ and β. ``which`` keeps the
    selected parameters with their bounds; ``signames=False`` and
    ``prof_scale="varcov"`` give lme4's ``sd_``/``cor_`` and
    ``var_``/``cov_`` names; on that scale some refits fail, warned as in
    lme4."""
    fm = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    ci = fm.confint(method="profile", quiet=True)
    assert ci.columns == ["parameter", "2.5 %", "97.5 %"]
    np.testing.assert_allclose(
        ci["2.5 %"],
        [14.381386, 3.801163, -0.481501, 22.898267, 237.680695, 7.358653],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ci["97.5 %"],
        [37.716560, 8.753385, 0.684986, 28.857997, 265.129515, 13.575919],
        atol=1e-6,
    )
    pr = fm.profile(which=["Days", "cor_Days.(Intercept)|Subject"], signames=False)
    assert list(pr.backward) == ["cor_Days.(Intercept)|Subject", "Days"]
    assert (pr.lower, pr.upper) == ([-1.0], [1.0])
    with pytest.warns(UserWarning, match="NAs detected in profiling"):
        vc = fm.profile(prof_scale="varcov", which="theta_", signames=False)
    assert list(vc.backward) == [
        "var_(Intercept)|Subject",
        "var_Days|Subject",
        "cov_Days.(Intercept)|Subject",
        "sigma",
    ]
    assert vc.lower == [0.0, 0.0, -math.inf, 0.0]


def test_confint_signames_oldnames_zeta(capsys):
    """confint(method="profile") says it is computing unless ``quiet``;
    ``signames=False`` relabels the variance components; ``oldNames`` warns
    that it is deprecated and stands for ``signames``. One ``zeta`` gives the
    backward spline's value there and, as lme4 does, the upper bound of the
    variance parameter at the same position (NaN past them)."""
    dy = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"), REML=True)
    default = dy.confint()
    assert capsys.readouterr().err == "Computing profile confidence intervals ...\n"
    assert default["parameter"].to_list() == [".sig01", ".sigma", "(Intercept)"]
    with pytest.warns(UserWarning, match="'oldNames' is deprecated"):
        new = dy.confint(quiet=True, oldNames=False)
    assert capsys.readouterr().err == ""
    assert new["parameter"].to_list() == [
        "sd_(Intercept)|Batch",
        "sigma",
        "(Intercept)",
    ]
    assert new.select(new.columns[1:]).equals(default.select(default.columns[1:]))
    z = dy.confint(quiet=True, zeta=1.0)
    assert z.columns == ["parameter", "[,1]", "[,2]"]
    assert z["[,2]"][0] == z["[,2]"][1] == math.inf and math.isnan(z["[,2]"][2])
    assert np.all(z["[,1]"].to_numpy() > default["2.5 %"].to_numpy())
    assert np.all(z["[,1]"].to_numpy() < default["97.5 %"].to_numpy())


def test_na_exclude_padding_and_varcorr_alignment(sleepstudy_data):
    """#18 polish: na.action='na.exclude' pads fitted()/residuals()/predict()
    back to the full model-frame length with NA at the dropped rows (R's
    napredict/naresid);
    the VarCorr / RE-table Std.Dev. column right-aligns so decimals line up
    (lme4's print layout)."""
    import re

    import polars as pl

    from hea import R

    d_na = sleepstudy_data.with_columns(
        pl.when(pl.int_range(pl.len()) == 5)
        .then(None)
        .otherwise(pl.col("Reaction"))
        .alias("Reaction")
    )
    m = gmm(_SLEEP_F, d_na, na_action="na.exclude")
    assert m.n == 179
    fv, rs = R.fitted(m), R.resid(m)
    assert len(fv) == 180 and np.isnan(fv[5]) and np.isfinite(fv[[0, 1, 2, 6]]).all()
    assert len(rs) == 180 and np.isnan(rs[5]) and np.isfinite(rs[[0, 1, 2, 6]]).all()
    assert len(R.fitted(gmm(_SLEEP_F, d_na))) == 179  # na.omit: unpadded
    # predict without newdata pads as napredict with the fit's na.action,
    # whose class an explicit na_action replaces
    assert [m.predict(na_action=a).height for a in (None, "na.omit")] == [180, 179]
    p = m.predict(se_fit=True)
    assert p.height == 180 and np.isnan(p["se.fit"][5])
    assert gmm(_SLEEP_F, d_na).predict(na_action="na.exclude").height == 180
    fm = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    lines = repr(fm.VarCorr()).split("\n")
    dot_cols = []
    for ln in lines[1:]:
        mt = re.search(r"\d+\.\d+", ln)
        if mt:
            dot_cols.append(ln.index(mt.group()) + mt.group().index("."))
    assert len(dot_cols) == 3 and len(set(dot_cols)) == 1  # all . at one column


def test_confint_boot_scale_and_wald_parm(fm01ML):
    """confint(method="boot")'s statistic is lme4's ``bootFun``: the
    refit's standard deviations (variances with ``boot_scale="vcov"``), σ
    and β under the profile names. Wald rows follow ``parm`` in its order,
    the variance components NaN."""
    m = fm01ML
    sd = m.confint(method="boot", nsim=25, seed=1, quiet=True)
    vc = m.confint(method="boot", boot_scale="vcov", nsim=25, seed=1, quiet=True)
    assert sd["parameter"].to_list() == [".sig01", ".sigma", "(Intercept)"]
    np.testing.assert_allclose(vc["97.5 %"][:2], sd["97.5 %"][:2] ** 2, rtol=0.05)
    assert vc["97.5 %"][2] == sd["97.5 %"][2]
    w = m.confint(method="Wald", parm=[2, 0], signames=False)
    assert w["parameter"].to_list() == ["(Intercept)", "sd_(Intercept)|Batch"]
    assert math.isnan(w["2.5 %"][1]) and np.isfinite(w["2.5 %"][0])


def test_simulate_bootMer_re_form_preserve_bit_exact(fm01ML):
    """#25/#26: the re_form=NA sentinel reproduces the default (use_u=False)
    draw bit-for-bit; a no-op newdata/newparams also reproduce it; bootMer
    threads re_form through simulate without perturbing the bit-exact RNG."""
    m = fm01ML
    s0 = m.simulate(nsim=3, seed=7)
    s1 = m.simulate(nsim=3, seed=7, re_form="NA")
    np.testing.assert_array_equal(s0.to_numpy(), s1.to_numpy())
    np.testing.assert_array_equal(
        m.simulate(nsim=3, seed=7, newdata=m.data).to_numpy(), s0.to_numpy()
    )
    np.testing.assert_array_equal(
        m.simulate(nsim=3, seed=7, newparams={}).to_numpy(), s0.to_numpy()
    )
    b0 = m.bootMer(lambda x: np.asarray(x._beta), nsim=4, seed=3)
    b1 = m.bootMer(lambda x: np.asarray(x._beta), nsim=4, seed=3, re_form="NA")
    np.testing.assert_array_equal(b0.t, b1.t)


def test_anova_single_model_sequential_F(sleepstudy_data):
    """#13: anova(m) for one mixed model — the Type-I sequential fixed-effect
    F-table (lme4 anova.merMod). effects = RX·β̂; per-term SS = Σ effects²;
    F = MeanSq/σ̂²; no p-value (no exact denominator df)."""
    from hea import R

    m = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    a = R.anova(m)
    assert a.row_names == ["Days"] and a.table["npar"].to_list() == [1.0]
    np.testing.assert_allclose(a.table["Sum Sq"][0], 30030.9390201738, atol=1e-3)
    np.testing.assert_allclose(a.table["Mean Sq"][0], 30030.9390201738, atol=1e-3)
    np.testing.assert_allclose(a.table["F value"][0], 45.85296, atol=1e-4)
    mm = gmm(
        "score ~ Machine + (1|Worker)", load_dataset("nlme", "Machines"), REML=True
    )
    am = R.anova(mm)
    assert am.table["npar"].to_list() == [2.0]
    np.testing.assert_allclose(am.table["Sum Sq"][0], 1755.263333, atol=1e-3)
    np.testing.assert_allclose(am.table["F value"][0], 87.79816, atol=1e-4)


def test_influence_family_matches_lme4(sleepstudy_data):
    """#20: the merMod influence diagnostics — hatvalues / cooks.distance /
    rstudent (closed form) and influence() (case/group-deletion refits) —
    bit-exact to lme4 2.0.1."""
    from hea import R

    fm = gmm(_SLEEP_F, sleepstudy_data, REML=True)
    h = fm.hatvalues()
    np.testing.assert_allclose(
        h[:3], [0.229304037742, 0.1697299938, 0.126823715021], atol=1e-6
    )
    np.testing.assert_allclose(h.sum(), 29.0221239507, atol=1e-4)
    np.testing.assert_allclose(
        fm.rstudent()[:3], [-0.182653763073, -0.627179564317, -1.76447385118], atol=1e-6
    )
    np.testing.assert_allclose(
        fm.cooks_distance()[:3],
        [0.00496313251478, 0.0402062018559, 0.22609918476],
        atol=1e-6,
    )
    np.testing.assert_allclose(R.hatvalues(fm), h)  # generic routes
    dy = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"), REML=True)
    np.testing.assert_allclose(
        dy.cooks_distance()[:4],
        [0.117739352431, 0.466667001741, 0.466667001741, 0.00975819830532],
        atol=1e-6,
    )
    infg = dy.influence(groups="Batch")  # 6 group-deletion refits
    np.testing.assert_allclose(
        infg.dfbeta().ravel(), [4.5, -0.1, -7.3, 5.9, -14.5, 11.5], atol=1e-3
    )
    np.testing.assert_allclose(
        infg.cooks_distance(),
        [
            0.0449141639196,
            2.21798340342e-05,
            0.118196335569,
            0.0772080022736,
            0.466331010572,
            0.293328305104,
        ],
        atol=1e-5,
    )
    info = dy.influence()  # 30 obs-deletion refits
    np.testing.assert_allclose(
        info.dfbeta().ravel()[:4],
        [-1.40934940504, 2.78490516842, 2.78490516842, -0.399076317567],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        info.cooks_distance()[:4],
        [0.00511038517164, 0.0199543278625, 0.0199543278625, 0.000409758709795],
        atol=1e-6,
    )
    np.testing.assert_allclose(R.cooks_distance(infg), infg.cooks_distance())


def test_merMod_influence_paths_by_model_kind(sleepstudy_data):
    """A GLMM's hat-matrix diagnostics run with lme4's warning, rstudent
    taking ``rstudent.glmerMod``'s Pearson form; ``rstandard`` has no LMM
    method; an LMM's Pearson residuals carry ``sqrt(w)``; ``predict``
    defaults to the link scale; a fit without fixed effects is ML; the joint
    covariance keeps both terms on one factor."""
    from hea import R
    from hea import data as hea_data

    gm = gmm(
        "cbind(incidence, size - incidence) ~ period + (1 | herd)",
        hea_data("cbpp", "lme4"),
        family=Binomial(),
    )
    with pytest.warns(UserWarning, match="hat matrix may not make sense"):
        h = gm.hatvalues()
    hat_warn = pytest.warns(UserWarning, match="hat matrix may not make sense")
    nan_warn = pytest.warns(RuntimeWarning, match="NaNs produced")
    with hat_warn, nan_warn:  # cbpp's leverages pass 1
        rs = gm.rstudent()
    with np.errstate(invalid="ignore"):
        want = gm.residuals_of("pearson") / np.sqrt(1.0 - h)
    np.testing.assert_array_equal(rs, want)
    hat_warn = pytest.warns(UserWarning, match="hat matrix may not make sense")
    nan_warn = pytest.warns(RuntimeWarning, match="NaNs produced")
    with hat_warn, nan_warn:
        np.testing.assert_array_equal(R.rstandard(gm), rs)
    np.testing.assert_array_equal(gm.predict()["fit"].to_numpy(), gm.eta)
    assert gm.vcov(full=True).shape == (gm.q + gm.p, gm.q + gm.p)
    with pytest.raises(TypeError, match="no applicable method for 'rstandard'"):
        R.rstandard(gmm(_SLEEP_F, sleepstudy_data))
    w = np.resize([0.5, 1.0, 2.0], 180)
    mw = gmm(_SLEEP_F, sleepstudy_data, weights=w)
    np.testing.assert_array_equal(
        mw.residuals_of("pearson"), np.sqrt(w) * mw.residuals_of("response")
    )
    m0 = gmm("Yield ~ 0 + (1 | Batch)", load_dataset("lme4", "Dyestuff"))
    assert not m0.isREML() and m0.hatvalues().shape == (30,)
    with pytest.raises(ValueError, match="'a' is 0-diml"):
        m0.vcov(full=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the two terms' split is not identified
        m2 = gmm("Reaction ~ Days + (1 | Subject) + (1 | Subject)", sleepstudy_data)
    v2 = m2.vcov(full=True)  # R's dimnames repeat; every column is kept
    assert v2.shape == (38, 38) and v2.columns[18] == "Subject.308.(Intercept).1"


def test_chol_permutation_is_applied_before_triangular_solves(fm04ML):
    """``L`` factors the *permuted* ``M`` (``L Lᵀ = M[p][:, p]``), so every
    consumer that solves against ``L`` directly must permute its right-hand
    side first — lme4's ``solve(L, solve(L, ., system="P"), system="L")``.
    """
    from scipy.linalg import solve_triangular

    p = np.asarray(fm04ML._L_perm)
    L = fm04ML._L_dense()
    q = L.shape[0]

    assert not np.array_equal(p, np.arange(q))
    M_perm = L @ L.T  # P M Pᵀ
    M = np.empty_like(M_perm)
    M[np.ix_(p, p)] = M_perm
    assert np.abs(M_perm - M).max() > 1.0

    h = fm04ML.hatvalues()
    np.testing.assert_allclose(h[:4], [0.483008256986] * 4, atol=1e-6)
    np.testing.assert_allclose(h.sum(), 28.9804954191, atol=1e-6)
    RX, RZX = fm04ML._getme_rx_rzx()
    np.testing.assert_allclose(RZX[:3, 0], [1.38661956586] * 3, atol=1e-6)
    np.testing.assert_allclose((RZX**2).sum(), 58.3557147663, atol=1e-6)
    np.testing.assert_allclose(RX.ravel(), [1.28229685866], atol=1e-6)
    cmp = fm04ML.getME("devcomp")["cmp"]
    np.testing.assert_allclose(cmp["ldL2"], 101.038133994, atol=1e-6)
    np.testing.assert_allclose(cmp["ldRX2"], 0.497305781419, atol=1e-6)
    np.testing.assert_allclose(
        fm04ML.cooks_distance()[:4],
        [0.0838821144297, 0.00136121670933, 3.11212355395, 3.34006765633],
        atol=1e-6,
    )

    ZLtX = np.asarray((fm04ML._Z_sp_solve @ fm04ML.Lambda).T @ fm04ML._X_solve)
    RZX_bad = solve_triangular(L, ZLtX, lower=True)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(fm04ML._XtX - RZX_bad.T @ RZX_bad)


def test_L_snapshot_stays_sparse(fm04ML, fm06ML):
    """``L`` is kept sparse — ``getME("L")``'s lme4 counterpart is a sparse
    ``dCHMsimpl``, and the factor of a scalar-bar model is banded, so a dense
    q×q snapshot grows quadratically for a linear amount of data (at q=4000 it
    is 122 MB of array holding 6000 nonzeros)."""
    from scipy.sparse import issparse

    for fm in (fm04ML, fm06ML):
        assert issparse(fm.L)
        assert issparse(fm.getME("L"))
        assert fm.L.shape == (fm.q, fm.q)
        assert fm.L.nnz < fm.q * fm.q
        Ld = fm._L_dense()
        assert Ld.shape == (fm.q, fm.q)
        np.testing.assert_array_equal(np.triu(Ld, 1), 0.0)
        np.testing.assert_allclose(np.abs(Ld).sum(), np.abs(fm.L).sum())


def test_insteval_crossed_grows_the_supernodal_pattern():
    """The supernodal counterpart of the test below, and the one that reached a
    user: ``InstEval`` with three crossed grouping factors.
    """
    d = load_dataset("lme4", "InstEval")
    m = gmm("y ~ 1 + (1 | s) + (1 | d) + (1 | dept:service)", d, REML=False)
    np.testing.assert_allclose(float(m.logLik()), -118826.645896, rtol=0, atol=1e-4)
    np.testing.assert_allclose(
        np.sort(np.atleast_1d(np.asarray(m.theta, float))),
        np.sort([0.2758781, 0.4354107, 0.0935924]),
        rtol=0,
        atol=1e-4,
    )
    np.testing.assert_allclose(float(m.sigma), 1.1768400, rtol=0, atol=1e-6)


def test_machines_correlated_slopes_grow_the_cholesky_pattern():
    """``M``'s sparsity pattern is not constant across a fit, and the factor has
    to cope. ``nlme::Machines`` is the detector.
    """
    d = load_dataset("nlme", "Machines")
    for f, want in (
        ("score ~ Machine + (1|Worker)", -146.8516279),
        ("score ~ Machine + (Machine|Worker)", -108.2089147),
        ("score ~ Machine + (1|Worker) + (1|Machine:Worker)", -112.6347235),
    ):
        m = gmm(f, d, REML=False)
        # off the pinned arithmetic the optimizer stops elsewhere near the
        # optimum, as lme4's does under other arithmetic
        np.testing.assert_allclose(
            float(m.logLik()), want, rtol=0, atol=1e-5 if PINNED_ARITHMETIC else 5e-4
        )


def test_gmm_factorizes_through_hea_sparse():
    """``gmm``'s inner Cholesky is ``hea.sparse``, and shares its error class."""
    import importlib

    from scipy.sparse import csc_array

    import hea.sparse

    gmm_mod = importlib.import_module("hea.models.gmm")

    assert gmm_mod.cho_factor is hea.sparse.cho_factor
    assert gmm_mod.CholmodError is hea.sparse.CholmodError

    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 8))
    M = csc_array(A @ A.T + 8.0 * np.eye(8))

    F = gmm_mod.cho_factor(M)
    p = F.P
    Ld = F.L.toarray()
    np.testing.assert_allclose(Ld @ Ld.T, M.toarray()[np.ix_(p, p)], atol=1e-10)

    M2 = csc_array(A @ A.T + 12.0 * np.eye(8))
    F.factorize(M2)
    b = np.ones(8)
    np.testing.assert_allclose(F.solve(b), np.linalg.solve(M2.toarray(), b), atol=1e-10)
    np.testing.assert_allclose(
        F.half_log_det(), 0.5 * np.linalg.slogdet(M2.toarray())[1], rtol=1e-12
    )

    with pytest.raises(gmm_mod.CholmodError):
        gmm_mod.cho_factor(csc_array(-np.eye(4)))


def test_lmer_rejects_glmer_keys_and_wires_optinfo(sleepstudy_data):
    """lmerControl() rejects glmer-only inner-loop keys, and the LMM fit
    populates m.optinfo via calc.derivs (lme4's post-fit gradient/Hessian
    checkConv). A clean fit yields no message; a boundary (singular) fit
    surfaces lme4's message in optinfo + the summary."""
    import contextlib
    import io

    for key in ("tolPwrss", "compDev", "nAGQ0initStep", "check.response.not.const"):
        with pytest.raises(ValueError, match="glmer-only"):
            gmm(_SLEEP_F, sleepstudy_data, control={key: 1})
    m = gmm(_SLEEP_F, sleepstudy_data, REML=True, control={"restart_edge": False})
    assert m.optinfo["derivs"] is not None
    np.testing.assert_allclose(m.optinfo["derivs"]["gradient"], 0.0, atol=1e-2)
    assert m.optinfo["conv"]["lme4"] == {}  # checkConv's empty list
    sing = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff2"), REML=True)
    assert sing.optinfo["conv"]["lme4"] == {
        "messages": ["boundary (singular) fit: see help('isSingular')"]
    }
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sing.summary()
    assert "isSingular" in buf.getvalue()


def test_bates_4_1_machines_fm10_ML():
    """fm10 <- lmer(score ~ Machine + (1|Worker) + (1|Machine:Worker),
    Machines, REML=FALSE)"""
    data = load_dataset("nlme", "Machines")
    m = gmm(
        "score ~ Machine + (1|Worker) + (1|Machine:Worker)",
        data,
        REML=False,
    )

    assert m.n == 54
    assert m.n_groups == {"Worker": 6, "Machine:Worker": 18}
    _assert_ml_summary(
        m,
        AIC=237.2694,
        BIC=249.2034,
        loglike=-112.6347,
        deviance=225.2694,
        df_resid=48,
    )
    np.testing.assert_allclose(m.sigma, 0.9616, atol=5e-3)
    _assert_re_scalar(m, "Machine:Worker", 3.3970)
    _assert_re_scalar(m, "Worker", 4.3645)
    _assert_fixed(m, "(Intercept)", 52.3556, se=2.2692, tval=23.07)
    _assert_fixed(m, "MachineB", 7.9667, se=1.9873, tval=4.009)
    _assert_fixed(m, "MachineC", 13.9167, se=1.9873, tval=7.003)


def test_bates_4_2_ergostool_fm16_ML():
    """fm16 <- lmer(effort ~ 1 + (1|Subject) + (1|Type),
    ergoStool, REML=FALSE)"""
    data = load_dataset("nlme", "ergoStool")
    m = gmm("effort ~ 1 + (1|Subject) + (1|Type)", data, REML=False)

    assert m.n == 36
    assert m.n_groups == {"Subject": 9, "Type": 4}
    _assert_ml_summary(
        m,
        AIC=144.0224,
        BIC=150.3564,
        loglike=-68.0112,
        deviance=136.0224,
        df_resid=32,
    )
    np.testing.assert_allclose(m.sigma, 1.101, atol=5e-3)
    _assert_re_scalar(m, "Subject", 1.305)
    _assert_re_scalar(m, "Type", 1.505)
    _assert_fixed(m, "(Intercept)", 10.25)


def test_bates_4_2_ergostool_fm17_ML():
    """fm17 <- lmer(effort ~ 1 + Type + (1|Subject), ergoStool, REML=FALSE)"""
    data = load_dataset("nlme", "ergoStool")
    m = gmm("effort ~ 1 + Type + (1|Subject)", data, REML=False)

    _assert_ml_summary(
        m,
        AIC=134.1444,
        BIC=143.6456,
        loglike=-61.0722,
        deviance=122.1444,
        df_resid=30,
    )
    np.testing.assert_allclose(m.sigma, 1.037, atol=5e-3)
    _assert_re_scalar(m, "Subject", 1.256)
    _assert_fixed(m, "(Intercept)", 8.5556)
    _assert_fixed(m, "TypeT2", 3.8889)
    _assert_fixed(m, "TypeT3", 2.2222)
    _assert_fixed(m, "TypeT4", 0.6667)


def test_predict_no_args_equals_fitted():
    """predict() with no args returns a 1-col DataFrame matching self.fitted —
    R's ``predict(fm)`` → ``na.omit(fitted(fm))`` short-circuit."""
    import polars as pl

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)
    out = fm.predict()
    assert isinstance(out, pl.DataFrame)
    assert out.columns == ["fit"]
    np.testing.assert_array_equal(out["fit"].to_numpy(), fm.fitted)


def test_predict_newdata_eq_orig_matches_fitted():
    """predict(newdata=fit_data) matches fitted (round-trips X, Z, BLUP)."""
    import polars as pl

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)
    p = fm.predict(newdata=gpa)["fit"].to_numpy()
    np.testing.assert_allclose(p, fm.fitted, atol=1e-10)


def test_predict_pinned_to_R_lmer():
    """predict.merMod cross-check: head values pinned to R 4.5 / lme4 4.5."""
    import polars as pl

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)

    r_conditional = [2.528319363, 2.634633649, 2.740947934, 2.847262220, 2.953576506]
    np.testing.assert_allclose(
        fm.predict(newdata=gpa.head(5))["fit"].to_numpy(),
        r_conditional,
        atol=1e-5,
    )
    r_population = [2.599214286, 2.705528571, 2.811842857, 2.918157143, 3.024471429]
    np.testing.assert_allclose(
        fm.predict(newdata=gpa.head(5), re_form=False)["fit"].to_numpy(),
        r_population,
        atol=1e-9,
    )


def test_predict_allow_new_levels():
    """A new student id falls back to the population mean (Zb = 0)."""
    import polars as pl

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)
    nd = pl.DataFrame({"occasion": [0, 1, 2], "student": [99999, 99999, 99999]})

    with pytest.raises(ValueError, match="new level"):
        fm.predict(newdata=nd)

    p = fm.predict(newdata=nd, allow_new_levels=True)["fit"].to_numpy()
    r_population = [2.599214286, 2.705528571, 2.811842857]
    np.testing.assert_allclose(p, r_population, atol=1e-9)


def test_predict_random_only():
    """random_only=True returns just ZΛu — sum equals fitted minus Xβ-offset."""
    import polars as pl

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)
    pred_re = fm.predict(newdata=gpa.head(20), random_only=True)["fit"].to_numpy()
    X_head = fm._build_X_for_newdata(gpa.head(20))
    expected = fm.fitted[:20] - X_head @ fm._beta - fm._offset[:20]
    np.testing.assert_allclose(pred_re, expected, atol=1e-10)


def test_predict_se_fit_matches_R():
    """se.fit at the first 5 rows of gpa, pinned to R lme4 4.5."""
    import polars as pl

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)
    ans = fm.predict(newdata=gpa.head(5), se_fit=True)
    assert isinstance(ans, pl.DataFrame)
    assert ans.columns == ["fit", "se.fit"]
    r_se = [0.09227442221, 0.09191399288, 0.09173324716, 0.09173324716, 0.09191399288]
    np.testing.assert_allclose(ans["se.fit"].to_numpy(), r_se, atol=1e-6)


def test_predict_via_R_dispatcher():
    """hea.R.predict() routes to model.predict() — required for
    ``from hea.R import predict; predict(fm)`` ergonomics."""
    import polars as pl

    from hea.R import predict

    gpa = pl.read_csv("datasets/m-clark/gpa.csv")
    fm = gmm("gpa ~ occasion + (1 | student)", data=gpa)
    out = predict(fm)
    np.testing.assert_array_equal(out["fit"].to_numpy(), fm.fitted)


def test_gmm_offset_matches_y_minus_offset():
    import polars as pl

    rng = np.random.default_rng(0)
    n = 80
    g = np.repeat(np.arange(8), 10).astype(str)
    x = rng.standard_normal(n)
    o = rng.uniform(1.0, 3.0, n)
    u_re = rng.standard_normal(8)[np.repeat(np.arange(8), 10)]
    y = 0.5 + 0.7 * x + 1.5 * o + u_re + 0.3 * rng.standard_normal(n)
    d = pl.DataFrame({"y": y, "x": x, "o": o, "g": g})
    d_minus = d.with_columns((pl.col("y") - 1.5 * pl.col("o")).alias("y_minus"))

    m_off = gmm("y ~ x + offset(1.5*o) + (1|g)", data=d, REML=True)
    m_pre = gmm("y_minus ~ x + (1|g)", data=d_minus, REML=True)

    # lme4 starts theta from the response before the offset, so the two fits
    # take different optimizer paths and agree to the optimizer's tolerance.
    np.testing.assert_allclose(m_off._beta, m_pre._beta, atol=1e-7)
    np.testing.assert_allclose(m_off.sigma, m_pre.sigma, atol=1e-7)
    np.testing.assert_allclose(m_off.residuals, m_pre.residuals, atol=1e-7)
    np.testing.assert_allclose(
        m_off.fitted - m_pre.fitted,
        1.5 * o,
        atol=1e-7,
    )


# ---------------------------------------------------------------------------
# GLMM-specific tests for ``hea.models.gmm(family=...)``.
#
# Covers the ``_GlmResponse`` private class — verifying its mutators and
# pure-compute methods match the documented formulas, plus a single R-oracle
# cross-check — and the PIRLS inner loop (_glmer_pred,
# _internal_glmer_wrk_iter, _pwrss_update) against ``lme4::glmer``.


def test_gaussian_identity_passes_through():
    """Gaussian-identity: μ = η, V(μ) = 1, μ_η = 1 → sqrt weights = √w."""
    family = Gaussian()
    y = np.array([1.0, 2.0, 3.0, 4.0])
    r = _GlmResponse(family, y)

    r.update_mu(np.array([0.5, 1.5, 2.5, 3.5]))
    r.update_weights()

    np.testing.assert_allclose(r.eta, [0.5, 1.5, 2.5, 3.5])
    np.testing.assert_allclose(r.mu, [0.5, 1.5, 2.5, 3.5])
    np.testing.assert_allclose(r.sqrt_r_wt, [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(r.sqrt_x_wt, [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(r.wt_res, [0.5, 0.5, 0.5, 0.5])
    assert r.wrss == pytest.approx(1.0)

    np.testing.assert_allclose(r.wrk_resids(), [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(r.wrk_resp(), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(r.wt_wrk_resp(), [1.0, 2.0, 3.0, 4.0])

    np.testing.assert_allclose(r.deviance(), 4 * 0.25)


def test_poisson_log_at_saturated_eta():
    """Poisson(log) at η = log(y): μ = y, dev = 0, sqrt_x_wt = √(w·μ)."""
    family = Poisson()
    y = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    r = _GlmResponse(family, y)

    eta = np.log(y)  # saturated η
    r.update_mu(eta)
    r.update_weights()

    np.testing.assert_allclose(r.mu, y)
    np.testing.assert_allclose(r.sqrt_r_wt, np.sqrt(1.0 / y))
    np.testing.assert_allclose(r.sqrt_x_wt, np.sqrt(y))
    # exp(log(y)) gives back y only to within about (1 + log y) ulps of y, on
    # any libm, so the working residual (y - mu)/sqrt(y) vanishes to that
    bound = 4 * np.finfo(float).eps * (1.0 + np.log(y)) * np.sqrt(y)
    assert np.all(np.abs(r.wt_res) <= bound), r.wt_res
    assert r.wrss == pytest.approx(0.0, abs=1e-15)

    np.testing.assert_allclose(r.deviance_residuals(), np.zeros(5), atol=1e-12)
    assert r.deviance() == pytest.approx(0.0, abs=1e-12)

    np.testing.assert_allclose(r.wrk_resp(), eta)


def test_binomial_logit_proportion_input():
    """Binomial(logit): y is proportion ∈ [0,1], weights = m (binomial size)."""
    family = Binomial()
    y = np.array([0.2, 0.5, 0.7])
    weights = np.array([10.0, 20.0, 30.0])  # binomial sizes
    r = _GlmResponse(family, y, weights=weights)

    eta = np.log(y / (1.0 - y))
    r.update_mu(eta)
    r.update_weights()

    np.testing.assert_allclose(r.mu, y, atol=1e-12)
    expected_v = y * (1.0 - y)
    np.testing.assert_allclose(r.sqrt_r_wt, np.sqrt(weights / expected_v))
    expected_mu_eta = y * (1.0 - y)
    np.testing.assert_allclose(r.sqrt_x_wt, expected_mu_eta * r.sqrt_r_wt)

    assert r.deviance() == pytest.approx(0.0, abs=1e-12)


def test_gamma_initialization_starts_at_the_familys_mustart():
    """mkRespMod (utilities.R:236-257): the start is family$initialize's
    mustart (Gamma's is y), its link the initial η."""
    family = Gamma()
    y = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
    r = _GlmResponse(family, y)

    np.testing.assert_allclose(r.mu, y, atol=1e-12)


def test_gamma_initialization_respects_etastart():
    """An etastart is the initial η, in place of the link of mustart."""
    family = Gamma()
    y = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
    eta0 = 1.0 / (2.0 * y)
    r = _GlmResponse(family, y, etastart=eta0)

    np.testing.assert_allclose(r.mu, 2.0 * y, atol=1e-12)


def test_update_wts_changes_wrss_when_weights_shift():
    """update_weights refreshes sqrt_r_wt and therefore wt_res / wrss."""
    family = Poisson()
    y = np.array([2.0, 4.0, 6.0])
    r = _GlmResponse(family, y)

    r.update_mu(np.log(np.array([1.0, 5.0, 5.0])))  # μ ≠ y → nonzero wrss
    r.update_weights()
    wrss_before = r.wrss

    r.weights = np.full(3, 4.0)
    r.update_weights()
    wrss_after = r.wrss

    assert wrss_after == pytest.approx(4.0 * wrss_before)


def test_laplace_formula_glmm():
    """Laplace = log_det_l_sq + sqr_len_u + aic (respModule.cpp:161-163)."""
    family = Poisson()
    y = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    r = _GlmResponse(family, y)
    r.update_mu(np.log(y))  # saturated → deviance = 0
    r.update_weights()

    aic = r.aic()
    laplace = r.laplace(log_det_l_sq=3.7, log_det_rx_sq=999.0, sqr_len_u=1.25)
    assert laplace == pytest.approx(3.7 + 1.25 + aic)


def test_offset_shifts_eta_only():
    """update_mu(gamma) sets η = offset + γ; μ = linkinv(η). offset
    affects neither working residuals nor weighted residuals beyond
    what η encodes."""
    family = Poisson()
    y = np.array([1.0, 4.0, 9.0])
    offset = np.array([0.1, 0.2, 0.3])
    r = _GlmResponse(family, y, offset=offset)

    gamma = np.log(y) - offset  # so that η = log(y), μ = y
    r.update_mu(gamma)
    r.update_weights()

    np.testing.assert_allclose(r.mu, y, atol=1e-12)
    np.testing.assert_allclose(r.eta, np.log(y))

    np.testing.assert_allclose(r.wrk_resp(), np.log(y) - offset)


def test_poisson_glm_state_matches_R():
    """Build _GlmResponse at R's converged glm() state and compare."""
    y = np.array([18.0, 17.0, 15.0, 20.0, 10.0, 20.0, 25.0, 13.0, 12.0])
    eta = np.array(
        [
            3.0445224377234221,
            2.5902671654458271,
            2.7515353130419493,
            3.0445224377234230,
            2.5902671654458280,
            2.7515353130419502,
            3.0445224377234230,
            2.5902671654458280,
            2.7515353130419502,
        ]
    )
    mu_r = np.array(
        [
            20.999999999999982,
            13.333333333333341,
            15.666666666666673,
            21.000000000000000,
            13.333333333333352,
            15.666666666666687,
            21.000000000000000,
            13.333333333333352,
            15.666666666666687,
        ]
    )
    r_wts = np.array(
        [
            20.999999854963914,
            13.333333732474516,
            15.666666957539908,
            21.000000258897369,
            13.333333988940220,
            15.666667258887097,
            21.000000031015155,
            13.333333844253083,
            15.666667088879723,
        ]
    )
    wrk_resids_r = np.array(
        [
            -0.14285714285714213,
            0.27499999999999925,
            -0.04255319148936210,
            -0.04761904761904762,
            -0.25000000000000105,
            0.27659574468084935,
            0.19047619047619047,
            -0.02500000000000134,
            -0.23404255319149037,
        ]
    )
    dev_resids_r = np.array(
        [
            -0.67124922809541965,
            0.96272360489389830,
            -0.16964661841949291,
            -0.21998507499991410,
            -0.95552353065273021,
            1.04938637013018440,
            0.84715367982372969,
            -0.09167147361709924,
            -0.96656371504344019,
        ]
    )
    dev_r = 5.1291410770011439

    family = Poisson()
    r = _GlmResponse(family, y)
    r.update_mu(eta)  # offset=0, so γ = η
    r.update_weights()

    np.testing.assert_allclose(r.mu, mu_r, atol=1e-12)
    np.testing.assert_allclose(r.wrk_resids(), wrk_resids_r, atol=1e-12)

    np.testing.assert_allclose(
        np.sign(y - mu_r) * np.sqrt(r.deviance_residuals()),
        dev_resids_r,
        atol=1e-12,
    )
    np.testing.assert_allclose(r.deviance(), dev_r, atol=1e-10)

    np.testing.assert_allclose(r.sqrt_x_wt**2, r_wts, atol=1e-12)


def _build_design_pieces(formula: str, data: pl.DataFrame):
    """Helper: parse formula, build X and ReTerms manually (bypassing the
    full prepare_design pipeline so the test focuses on the PIRLS math)."""
    from hea.formula import prepare_design

    design = prepare_design(formula, data)
    re_terms = materialize_bars(design.expanded, design.data)
    X = design.X.to_numpy().astype(float)
    y = design.y.to_numpy().astype(float)
    Z_sp = csc_array(re_terms.Z)
    return X, y, Z_sp, re_terms, design.data


def test_predstate_basic_state_shape():
    """The predictor module should initialize all fields to consistent shapes."""
    rng = np.random.default_rng(42)
    n, p, q = 30, 3, 5
    X = rng.standard_normal((n, p))
    Z_dense = rng.standard_normal((n, q))
    Z_sp = csc_array(Z_dense)
    from hea.formula import ReTerms

    Lambdat = np.eye(q, dtype=int)  # template = identity; θ-position = 1 on diag
    re_terms = ReTerms(
        Z=Z_dense,
        Lambdat=Lambdat,
        theta=np.array([1.0]),
        flist_names=["g"],
        flist_levels={"g": list(range(q))},
        cnms={"g": ["(Intercept)"]},
        Gp=[0, q],
    )
    state = _glmer_pred(X, Z_sp, re_terms)
    assert state.n == n
    assert state.p == p
    assert state.q == q
    np.testing.assert_array_equal(state.beta0, np.zeros(p))
    np.testing.assert_array_equal(state.u0, np.zeros(q))
    np.testing.assert_array_equal(state.delb, np.zeros(p))
    np.testing.assert_array_equal(state.delu, np.zeros(q))


def test_pirls_one_iter_matches_lme4_RglmerWrkIter():
    """Pin one PIRLS iteration against lme4's ``RglmerWrkIter``."""
    from hea.R.rng import RGenerator

    gen = RGenerator(2026)
    n_groups, n_per = 10, 5
    n = n_groups * n_per
    g = np.repeat(np.arange(n_groups), n_per)
    x = gen.normal(0, 1, n)
    true_b = gen.normal(0, 1, n_groups) * 0.5
    eta = 0.5 + 0.3 * x + true_b[g]
    y = gen.poisson(np.exp(eta)).astype(float)
    fixed_theta = 0.7

    lp0_r = np.array(
        [
            -0.38559841412085882,
            -0.45261563898109003,
            -0.40156879775808924,
            -0.41094901996050881,
            -0.43531770083821075,
            -0.49084607909465039,
            -0.41626299458311622,
            -0.42819732284376549,
            -0.38072070972572591,
            -0.40531782044690545,
            -0.66288691403297217,
            -0.6763809256233777,
            -0.65506493816269507,
            -0.65524836259488062,
            -0.7524509432587787,
            0.31998678144544357,
            0.28939067070893187,
            0.27268771379787682,
            0.22987608830704492,
            0.29246197828173032,
            0.26728448437417651,
            0.2741521482415491,
            0.22275275648299855,
            0.34243521192197945,
            0.28306758194468062,
            0.17568734650690293,
            0.1682690284513515,
            0.098214827004023647,
            0.12280510740918449,
            0.16804642189181557,
            -0.040337595793121225,
            -0.011217047237106759,
            -0.028852712113060897,
            -0.0042488794387191831,
            -0.010545284074168146,
            0.18333872776234761,
            0.1594219123976012,
            0.097221012108133109,
            0.15874182576234713,
            0.10002159718441234,
            -0.053086615484341029,
            0.027958747905701034,
            -0.055053559106356578,
            0.0082220805235372896,
            -0.039534948054757005,
            -0.37455441934327727,
            -0.40413546753393786,
            -0.45079993775051996,
            -0.40046791695021278,
            -0.4160834572379063,
        ]
    )
    pdev_r = 46.135228359878639
    delu_r = np.array(
        [
            -0.44663565367342584,
            -0.44567088030310376,
            -0.70400770270651725,
            0.36963450032648654,
            0.36990671024423449,
            0.19375187648539827,
            0.000272881029242308,
            0.19383628180949175,
            0.00082717010020249497,
            -0.4473243967846941,
        ]
    )
    mu_per_group = np.array(
        [
            0.73150958340811034,
            0.73200376893763663,
            0.61091014556436507,
            1.2953023596170867,
            1.2955491990377275,
            1.1452538477659513,
            1.0001910349653251,
            1.1453215156304992,
            1.0005791867340421,
            0.73115699287996483,
        ]
    )
    mu_r = np.repeat(mu_per_group, n_per)

    df = pl.DataFrame(
        {
            "y": y,
            "x": x,
            "g": [f"G{gi:02d}" for gi in g],
        }
    )
    X, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ x + (1|g)", df)
    state = _glmer_pred(X, Z_sp, re_terms)
    state.set_theta(np.array([fixed_theta]))
    resp = _GlmResponse(Poisson(), y_arr, etastart=lp0_r)

    pdev = _internal_glmer_wrk_iter(state, resp, u_only=True)

    assert pdev == pytest.approx(pdev_r, rel=1e-10)
    np.testing.assert_allclose(state.delu, delu_r, atol=1e-10)
    np.testing.assert_allclose(state.delb, np.zeros(X.shape[1]), atol=1e-12)
    np.testing.assert_allclose(resp.mu, mu_r, atol=1e-10)


def test_pirls_u_only_keeps_beta_at_zero():
    """PIRLS with u_only=True must leave delb at zero (matching lme4's
    Stage 0 nAGQ=0 path where β is held fixed)."""
    rng = np.random.default_rng(99)
    n_groups, n_per = 8, 4
    n = n_groups * n_per
    g = np.repeat(np.arange(n_groups), n_per)
    x = rng.standard_normal(n)
    y = rng.poisson(
        np.exp(0.5 + 0.3 * x + 0.4 * rng.standard_normal(n_groups)[g])
    ).astype(float)

    df = pl.DataFrame(
        {
            "y": y,
            "x": x,
            "g": [f"G{gi:02d}" for gi in g],
        }
    )
    X, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ x + (1|g)", df)

    state = _glmer_pred(X, Z_sp, re_terms)
    state.set_theta(np.array([1.0]))  # identity Λ
    resp = _GlmResponse(Poisson(), y_arr)

    _pwrss_update(state, resp, u_only=True, tol=1e-7, maxit=200)
    np.testing.assert_array_equal(state.delb, np.zeros(X.shape[1]))
    assert np.any(state.delu != 0.0)


def test_pwrss_update_step_halving_recovers_from_overstep():
    """If a PIRLS step makes pdev worse, the loop step-halves rather than
    diverging. Hard to trigger naturally on benign data — instead, set θ
    very large (high RE variance) so the first iteration overshoots."""
    rng = np.random.default_rng(7)
    n_groups, n_per = 5, 6
    n = n_groups * n_per
    g = np.repeat(np.arange(n_groups), n_per)
    y = rng.poisson(5.0, size=n).astype(float)
    x = rng.standard_normal(n)

    df = pl.DataFrame(
        {
            "y": y,
            "x": x,
            "g": [f"G{gi:02d}" for gi in g],
        }
    )
    X, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ x + (1|g)", df)

    state = _glmer_pred(X, Z_sp, re_terms)
    state.set_theta(np.array([1.0]))
    resp = _GlmResponse(Poisson(), y_arr)

    pdev = _pwrss_update(state, resp, u_only=False, tol=1e-8, maxit=200)
    assert np.isfinite(pdev)
    assert pdev > 0


def _synthetic_poisson_grouped(seed: int, n_groups: int = 12, n_per: int = 6):
    """Generate a synthetic Poisson GLMM with one scalar random intercept."""
    from hea.R.rng import RGenerator

    gen = RGenerator(seed)
    n = n_groups * n_per
    g = np.repeat(np.arange(n_groups), n_per)
    x = gen.normal(0, 1, n)
    b = gen.normal(0, 1, n_groups) * 0.6
    eta = 0.4 + 0.25 * x + b[g]
    y = gen.poisson(np.exp(eta)).astype(float)
    df = pl.DataFrame(
        {
            "y": y,
            "x": x,
            "g": [f"G{gi:02d}" for gi in g],
        }
    )
    return df


_GLMER_DEVFUN_POISSON_REF = {
    "theta": np.array(
        [
            1.016115903317668323,
        ]
    ),
    "beta": np.array(
        [
            0.2903914913216376625,
            0.2509776419271669834,
        ]
    ),
    "dev_stage0": 243.34952145315117,
    "dev_stage1": 243.3102979511286037,
}


def test_devfun_stage0_matches_lme4_poisson():
    """``devfun_stage0(θ̂)`` ≡ lme4's ``mkGlmerDevfun(nAGQ=0)(θ̂)`` at ≤ 1e-9.
    modular.R:888 — without it, the cold-start lp0 would change the PIRLS
    """
    df = _synthetic_poisson_grouped(seed=2026)
    theta_hat = _GLMER_DEVFUN_POISSON_REF["theta"]

    X, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ x + (1|g)", df)
    pred = _glmer_pred(X, Z_sp, re_terms)
    resp = _GlmResponse(Poisson(), y_arr)
    _pwrss_update(pred, resp, u_only=False, tol=1e-7, maxit=100)

    devfun_stage0 = _glmm_devfun_factory(pred, resp, nagq=0)
    dev_hea = devfun_stage0(theta_hat)
    assert dev_hea == pytest.approx(
        _GLMER_DEVFUN_POISSON_REF["dev_stage0"],
        rel=1e-9,
        abs=1e-9,
    )


def test_devfun_stage1_matches_lme4_poisson():
    """``devfun_stage1([θ̂, β̂])`` ≡ lme4's ``nAGQ=1`` devfun at ≤ 1e-9."""
    df = _synthetic_poisson_grouped(seed=2026)
    theta_hat = _GLMER_DEVFUN_POISSON_REF["theta"]
    beta_hat = _GLMER_DEVFUN_POISSON_REF["beta"]

    X, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ x + (1|g)", df)
    pred = _glmer_pred(X, Z_sp, re_terms)
    resp = _GlmResponse(Poisson(), y_arr)

    _pwrss_update(pred, resp, u_only=False, tol=1e-7, maxit=100)
    devfun_stage0 = _glmm_devfun_factory(pred, resp, nagq=0)
    devfun_stage0(theta_hat)

    devfun_stage1 = _glmm_devfun_factory(pred, resp, nagq=1)
    dev_hea = devfun_stage1(np.concatenate([theta_hat, beta_hat]))
    assert dev_hea == pytest.approx(
        _GLMER_DEVFUN_POISSON_REF["dev_stage1"],
        rel=1e-9,
        abs=1e-9,
    )


def test_devfun_factory_pure_function_property():
    """Calling devfun(θ) twice with the same arg must give the same value."""
    df = _synthetic_poisson_grouped(seed=42)
    X, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ x + (1|g)", df)
    pred = _glmer_pred(X, Z_sp, re_terms)
    resp = _GlmResponse(Poisson(), y_arr)
    _pwrss_update(pred, resp, u_only=False, tol=1e-7, maxit=100)

    devfun_stage0 = _glmm_devfun_factory(pred, resp, nagq=0)
    theta_a = np.array([0.5])
    theta_b = np.array([1.3])
    d_a_1 = devfun_stage0(theta_a)
    d_b = devfun_stage0(theta_b)
    d_a_2 = devfun_stage0(theta_a)
    assert d_a_1 == pytest.approx(d_a_2, rel=1e-12, abs=1e-12)
    assert d_a_1 != pytest.approx(d_b, rel=1e-3)


def test_devfun_stage1_with_empty_fixef_slice():
    """When the model has no fixed effects (p=0), the Stage-1 closure must
    handle the empty β slice without trying to do ``X @ empty``.
    """
    df = _synthetic_poisson_grouped(seed=7, n_groups=8, n_per=5)
    theta_hat = np.array([0.7368656664375749])
    dev1_r = 136.7418329949486804

    _, y_arr, Z_sp, re_terms, _ = _build_design_pieces("y ~ 0 + (1|g)", df)
    X = np.zeros((df.height, 0), dtype=float)
    pred = _glmer_pred(X, Z_sp, re_terms)
    resp = _GlmResponse(Poisson(), y_arr)
    _pwrss_update(pred, resp, u_only=False, tol=1e-7, maxit=100)

    devfun_stage1 = _glmm_devfun_factory(pred, resp, nagq=1)
    dev_hea = devfun_stage1(theta_hat)  # par = theta only (empty β slice)
    assert dev_hea == pytest.approx(dev1_r, rel=1e-9, abs=1e-9)


_GLMER_POISSON_FULLFIT_REF = {
    "theta": np.array(
        [
            1.016115903317668323,
        ]
    ),
    "beta": np.array(
        [
            0.2903914913216376625,
            0.2509776419271669834,
        ]
    ),
    "laplace": 243.3102979511286037,
    "deviance": 68.83701292601592,
    "aic": 249.3102915250964,
    "bic": 256.14028988214454,
    "sigma": 1.0,
}


def test_glmer_poisson_full_fit_matches_lme4():
    """Full ``hea.models.gmm(..., family=poisson())`` fit ≡ ``lme4::glmer(..., family=poisson)``."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm  # local import — keep test file's top imports lean

    df = _synthetic_poisson_grouped(seed=2026)
    r = _GLMER_POISSON_FULLFIT_REF

    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    np.testing.assert_allclose(m.theta, r["theta"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m._beta, r["beta"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.deviance, r["deviance"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.deviance_laplace, r["laplace"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.AIC, r["aic"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.BIC, r["bic"], atol=1e-7, rtol=1e-7)
    assert m.sigma == pytest.approx(r["sigma"])  # = 1 for Poisson
    assert m.bhat.columns == ["(Intercept)", "x"]
    np.testing.assert_allclose(
        m.bhat.row(0),
        r["beta"],
        atol=1e-7,
        rtol=1e-7,
    )


def test_glmer_binomial_full_fit_matches_lme4_cbpp():
    """Full ``hea.gmm`` fit on cbpp matches ``lme4::glmer(family=binomial)``."""
    from hea import data as hea_data
    from hea.family import Binomial as BinomialFamily
    from hea.models.gmm import gmm

    df = hea_data("cbpp").with_columns(
        (pl.col("incidence") / pl.col("size")).alias("y_prop"),
        pl.col("herd").cast(pl.String),
        pl.col("period").cast(pl.String),
    )

    theta_r = np.array([0.6420699254034050])
    beta_r = np.array(
        [
            -1.3983428639994452957751,
            -0.9919249753929506585592,
            -1.1282162163483180350454,
            -1.5797454141259090754090,
        ]
    )
    laplace_r = 184.0531327790863542759
    dev_r = 73.47428361870440483017

    size = df["size"].to_numpy().astype(float)
    m = gmm("y_prop ~ period + (1|herd)", df, family=BinomialFamily(), weights=size)

    np.testing.assert_allclose(m.theta, theta_r, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m._beta, beta_r, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.deviance, dev_r, atol=1e-6, rtol=1e-7)
    np.testing.assert_allclose(m.deviance_laplace, laplace_r, atol=1e-6, rtol=1e-7)


def test_glmer_intercept_only_poisson():
    """No fixed effects (p=0) → Stage 1 has empty β slice, optimize θ only."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=11, n_groups=8, n_per=5)
    theta_r = np.array([0.53024471740897927])
    laplace_r = 119.792872854065422

    m = gmm("y ~ 0 + (1|g)", df, family=PoissonFamily())
    np.testing.assert_allclose(m.theta, theta_r, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.deviance_laplace, laplace_r, atol=1e-9, rtol=1e-9)
    assert m.p == 0
    assert m._beta.shape == (0,)


def test_glmer_nagq0_init_step_false_runs_stage1_directly():
    """With ``nAGQ0initStep=False``, Stage 0 is skipped and Stage 1 starts
    cold (θ=θ₀, β=0). Should still converge to the same optimum as the
    default path (Stage 0 just provides a warm start; final answer is
    determined by Stage 1 alone).
    """
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m_default = gmm("y ~ x + (1|g)", df, family=PoissonFamily())
    m_no_stage0 = gmm(
        "y ~ x + (1|g)",
        df,
        family=PoissonFamily(),
        nAGQ0initStep=False,
    )

    assert m_default._optim_stage0 is not None
    assert m_no_stage0._optim_stage0 is None
    np.testing.assert_allclose(
        m_default.theta,
        m_no_stage0.theta,
        atol=1e-3,
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        m_default._beta,
        m_no_stage0._beta,
        atol=1e-3,
        rtol=1e-3,
    )


def test_glmer_start_numeric_overrides_theta():
    """A numeric ``start=`` is interpreted as θ-only and overrides the
    formula default ``θ₀``. The optimizer still converges to the same
    answer."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m_default = gmm("y ~ x + (1|g)", df, family=PoissonFamily())
    m_alt = gmm(
        "y ~ x + (1|g)",
        df,
        family=PoissonFamily(),
        start=np.array([2.0]),
    )
    np.testing.assert_allclose(m_default.theta, m_alt.theta, atol=1e-4, rtol=1e-4)


def test_glmer_start_dict_with_theta_and_beta():
    """``start={"theta": ..., "beta": ...}`` overrides both initial values."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m_default = gmm("y ~ x + (1|g)", df, family=PoissonFamily())
    m_with_dict = gmm(
        "y ~ x + (1|g)",
        df,
        family=PoissonFamily(),
        start={"theta": np.array([1.5]), "beta": np.array([0.1, 0.2])},
    )
    np.testing.assert_allclose(
        m_default.theta,
        m_with_dict.theta,
        atol=1e-4,
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        m_default._beta,
        m_with_dict._beta,
        atol=1e-4,
        rtol=1e-4,
    )


def test_glmer_start_validation_errors():
    """``start=`` rejects malformed inputs."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)

    with pytest.raises(ValueError, match="unrecognised start keys"):
        gmm(
            "y ~ x + (1|g)",
            df,
            family=PoissonFamily(),
            start={"theta": np.array([1.0]), "blah": np.array([0.0])},
        )
    with pytest.raises(ValueError, match="not have both"):
        gmm(
            "y ~ x + (1|g)",
            df,
            family=PoissonFamily(),
            start={"theta": np.array([1.0]), "par": np.array([1.0])},
        )
    with pytest.raises(ValueError, match="start theta has shape"):
        gmm(
            "y ~ x + (1|g)",
            df,
            family=PoissonFamily(),
            start={"theta": np.array([1.0, 2.0])},
        )  # too many
    with pytest.raises(ValueError, match="start beta has shape"):
        gmm(
            "y ~ x + (1|g)", df, family=PoissonFamily(), start={"beta": np.array([1.0])}
        )  # wrong p


_GLMER_PHASE6_POISSON_REF = {
    "theta": np.array(
        [
            1.016115903317668323,
        ]
    ),
    "beta": np.array(
        [
            0.2903914913216376625,
            0.2509776419271669834,
        ]
    ),
    "eta": np.array(
        [
            1.410618575763747495,
            1.008984116283886179,
            1.314908011603527438,
            1.258692307627020224,
            1.112650719170245051,
            0.6484802656970650725,
            0.4268356621102136206,
            0.3553131917271484252,
            0.6398406977133539453,
            0.4924301284176147986,
            0.5088883079114701058,
            0.4280186499596442262,
            0.3320296517719327767,
            0.3309303885178981885,
            -0.2516050122900676533,
            0.7256725472931924159,
            0.5423099502373873726,
            0.4422090719232229516,
            -1.19285035831270303,
            -0.817772904069066886,
            -1.073373250908278065,
            -1.032215317690151846,
            -1.340252049583974925,
            -0.6229946817996792063,
            1.576265365936122986,
            2.043052916300658772,
            1.998594910635623556,
            1.578759840006084936,
            1.726129475194391638,
            1.997260828757384754,
            0.8168964107991325552,
            0.9914159586235062882,
            0.8857253582622698351,
            1.033176212246468939,
            0.9954418375734035429,
            1.241942273456929424,
            0.6565879475072170512,
            0.2838177377734819595,
            0.6525121859590568008,
            0.3006016537843976821,
            0.2171896670334557133,
            0.7028948090532111115,
            0.3365015307267892331,
            0.7157126570304641611,
            0.4295046202248447575,
            0.994656000063650847,
            0.8173766763422971593,
            0.5377163455625784128,
            -0.7792054084830456473,
            -0.8727893952269596411,
            -1.273445862655852912,
            -1.031579083177026845,
            -1.213389834148754565,
            -0.8670387118314621944,
            1.09771368937355307,
            1.201463771861822849,
            0.9492449647722798201,
            1.018367398093589449,
            1.293165724508679393,
            1.008805796267273402,
            -1.315437230669789237,
            -1.237935186649913089,
            -1.3298227475379929,
            -1.353017743667277006,
            -1.715226128109039738,
            -1.34837996387266057,
            -0.2705179773180875769,
            0.4705362917442145743,
            -0.07058667896009035436,
            0.2184214870598313318,
            0.3116061315567875689,
            0.1825884680017172412,
        ]
    ),
    "mu": np.array(
        [
            4.098489846605073872,
            2.742813219932385138,
            3.72440836713951029,
            3.520814333601276935,
            3.042412296001069105,
            1.912631926846440011,
            1.532400809514812723,
            1.426627392217481471,
            1.896178789626724592,
            1.636287781736086355,
            1.663440932550954932,
            1.534214693742889102,
            1.393794176366830451,
            1.392262871452873974,
            0.777551800827108619,
            2.066120196343083748,
            1.719975334365544395,
            1.55614105182869511,
            0.303355359113717582,
            0.441413631123788508,
            0.3418534129496869634,
            0.3562169521168302988,
            0.2617796788051917067,
            0.536335874946961666,
            4.836858143005048127,
            7.714123860948184586,
            7.37868110539672184,
            4.848938621178506381,
            5.618863814308841853,
            7.368843903923817606,
            2.263464062481340022,
            2.695047848162313908,
            2.424742560807499281,
            2.809976758307406008,
            2.705919654166755617,
            3.462331733318023463,
            1.92820197112095415,
            1.328190829672666995,
            1.920359073417487572,
            1.350671199600845584,
            1.24257975620534511,
            2.01959058272932257,
            1.400041012348513858,
            2.045644005493395312,
            1.53649618585312786,
            2.703794076292931781,
            2.264551387360178136,
            1.712092566649681125,
            0.458770401584667753,
            0.4177845561549925479,
            0.2798655799599198968,
            0.3564436617485257641,
            0.2971881514635524857,
            0.4201940242689446992,
            2.99730541297464903,
            3.324980375089983564,
            2.583758094277295303,
            2.76867093471674286,
            3.644305179962852304,
            2.742324165038875439,
            0.2683569636895323796,
            0.2899823596485366917,
            0.2645241447005106106,
            0.25845911922611714,
            0.1799230304580301809,
            0.2596605796078225725,
            0.7629841834635650022,
            1.600852487021343418,
            0.93184696449925708,
            1.244111333953813681,
            1.365616713760832379,
            1.2003203361980741,
        ]
    ),
    "res_dev": np.array(
        [
            -0.04884645390704908663,
            -1.211469441338492103,
            0.6277863829239614946,
            0.2498901661640894056,
            -0.02437229963147290873,
            0.7252971746250961305,
            -1.750657481927754278,
            -0.3776617547232786198,
            0.07472289234106493927,
            0.2746702969771119829,
            1.531708291669557687,
            -0.4608601605329862294,
            -1.669607245053057687,
            -0.3502355862415348353,
            1.912173477329732307,
            0.6081766527380599863,
            -0.5960962743184309298,
            -0.4773509817848333725,
            0.9961984916937192125,
            -0.9395888793762817714,
            -0.8268656637564374412,
            -0.8440579981456609593,
            -0.7235740166772044457,
            -1.035698677171079218,
            -0.8987757353211180966,
            1.731344908468326338,
            -0.1406255619334571272,
            -0.3976850654317526934,
            -0.7204489683674165645,
            0.2293015800356683065,
            -0.1786930440893856886,
            -1.18628149234387692,
            0.9241413011417493051,
            0.1121159004987996449,
            -1.192038436119701617,
            1.233884036645889637,
            -0.7370400580887541686,
            0.5419404307589417158,
            -1.95977502454617869,
            1.220412310862178495,
            0.6236902809220684629,
            -0.01380766039494967824,
            0.4760930833667426088,
            -0.8123193318676235064,
            -1.752995257183046718,
            -1.190913998766729431,
            2.054676687303735427,
            0.2142626269063969413,
            -0.9578835018776216126,
            -0.9140946954829051174,
            -0.7481518294569892147,
            -0.8443265502736790884,
            -0.7709580422611239658,
            0.7579350052615420053,
            -1.341336440719550493,
            0.8542260566751301853,
            -0.3783187170961173074,
            1.203348250856165924,
            0.6718126518456715157,
            -1.211212919986904835,
            -0.7326076217041866956,
            -0.7615541473178866205,
            -0.7273570577103251056,
            -0.7189702625646169354,
            -0.5998717037134360108,
            -0.7206394099795300212,
            0.2588519298040967698,
            -0.5105216847052216345,
            1.696728538914729967,
            -1.577410114050124657,
            -1.652644374183890985,
            0.6654889350162482842,
        ]
    ),
    "res_pearson": np.array(
        [
            -0.04864962861702307184,
            -1.052331882838583477,
            0.6609719279825245764,
            0.2553772799677168637,
            -0.02431547455514571424,
            0.7862503952464425794,
            -1.237901777006080728,
            -0.3571852013864462716,
            0.07539567705309770107,
            0.2843335103999931057,
            1.811644885654701609,
            -0.4312933484281847307,
            -1.180590604895206841,
            -0.3324425327178806566,
            2.520385552440207455,
            0.6497004863264164154,
            -0.5489799821611754949,
            -0.4458209510873717418,
            1.264839630724914787,
            -0.6643896681344378941,
            -0.5846823179724925934,
            -0.5968391342035391789,
            -0.5116440938828392682,
            -0.7323495578936070061,
            -0.8352066482505369205,
            1.903152888513097274,
            -0.1394068986154040346,
            -0.3855253571965830406,
            -0.682945523228154272,
            0.2325075729800148427,
            -0.1751195297676840512,
            -1.032520592667734771,
            1.011623062144364704,
            0.1133588310231557622,
            -1.037053410912243789,
            1.363799449474119241,
            -0.6684458403937537652,
            0.5829290370297512958,
            -1.385770209456635538,
            1.419163467494346298,
            0.6794770169891328759,
            -0.01378528299208498127,
            0.507050464226960651,
            -0.731086599034586504,
            -1.23955483374198816,
            -1.036168291136472686,
            2.482285190483610737,
            0.2200337280044147303,
            -0.6773259197643832774,
            -0.6463625578226144253,
            -0.5290232319661584137,
            -0.5970290292343629623,
            -0.5451496596931455496,
            0.8944534656887541679,
            -1.153663041804929845,
            0.91859770601258528,
            -0.3631675116780098134,
            1.340997449410668452,
            0.7101573192836547754,
            -1.05213038930029823,
            -0.5180318172559793544,
            -0.5385001018092165914,
            -0.5143191078508658753,
            -0.5083887481309132816,
            -0.4241733495376980856,
            -0.5095690135867982917,
            0.2713435863111542945,
            -0.4748891045385976728,
            2.142448416915235132,
            -1.11539738835708846,
            -1.168596043875227419,
            0.7299069010709221539,
        ]
    ),
    "res_working": np.array(
        [
            -0.02403076506012490066,
            -0.6354108282937867003,
            0.3424951044882850737,
            0.1361008053806081752,
            -0.01394035123274238799,
            0.568519252392915786,
            -1,
            -0.2990461241280052973,
            0.05475285924578520563,
            0.2222788817001483119,
            1.404654064791970525,
            -0.3482007413444935251,
            -1,
            -0.2817448338929948171,
            2.858263844040740409,
            0.4519968418632327456,
            -0.4185963135518598333,
            -0.3573847314002464026,
            2.296463932338621117,
            -1,
            -1,
            -1,
            -1,
            -1,
            -0.379762665907717345,
            0.6852205427775047708,
            -0.0513209745735937542,
            -0.1750772050342383479,
            -0.2881123066528660792,
            0.08565198344615491954,
            -0.116398606387642628,
            -0.6289490738793839242,
            0.6496596647637103983,
            0.06762448875451011754,
            -0.630439877082036304,
            0.7329362008446478338,
            -0.4813821295812423795,
            0.5058077162698830787,
            -1,
            1.221117915956577038,
            0.6095546302055526722,
            -0.009700274351075351131,
            0.4285295804621312432,
            -0.5111563902054371278,
            -1,
            -0.6301493487362537227,
            1.649531396589013044,
            0.1681611374049198082,
            -1,
            -1,
            -1,
            -1,
            -1,
            1.379852978013678566,
            -0.6663669989480455191,
            0.5037682740803200998,
            -0.225933726369448945,
            0.8059206449218350166,
            0.3720036476338589027,
            -0.6353458089496782923,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            0.3106431583686338205,
            -0.3753328254118722951,
            2.219412751547780172,
            -1,
            -1,
            0.6662218740164413955,
        ]
    ),
    "res_response": np.array(
        [
            -0.0984898466050738719,
            -1.742813219932385138,
            1.27559163286048971,
            0.4791856663987230647,
            -0.04241229600106910524,
            1.087368073153559989,
            -1.532400809514812723,
            -0.4266273922174814714,
            0.1038212103732754077,
            0.3637122182639136447,
            2.336559067449044846,
            -0.5342146937428891018,
            -1.393794176366830451,
            -0.3922628714528739735,
            2.222448199172891492,
            0.933879803656916252,
            -0.7199753343655443949,
            -0.5561410518286951099,
            0.696644640886282418,
            -0.441413631123788508,
            -0.3418534129496869634,
            -0.3562169521168302988,
            -0.2617796788051917067,
            -0.536335874946961666,
            -1.836858143005048127,
            5.285876139051815414,
            -0.3786811053967218399,
            -0.8489386211785063807,
            -1.618863814308841853,
            0.6311560960761823935,
            -0.2634640624813400223,
            -1.695047848162313908,
            1.575257439192500719,
            0.1900232416925939916,
            -1.705919654166755617,
            2.537668266681976537,
            -0.9282019711209541502,
            0.6718091703273330051,
            -1.920359073417487572,
            1.649328800399154416,
            0.7574202437946548905,
            -0.01959058272932256983,
            0.599958987651486142,
            -1.045644005493395312,
            -1.53649618585312786,
            -1.703794076292931781,
            3.735448612639821864,
            0.2879074333503188754,
            -0.458770401584667753,
            -0.4177845561549925479,
            -0.2798655799599198968,
            -0.3564436617485257641,
            -0.2971881514635524857,
            0.5798059757310553008,
            -1.99730541297464903,
            1.675019624910016436,
            -0.583758094277295303,
            2.23132906528325714,
            1.355694820037147696,
            -1.742324165038875439,
            -0.2683569636895323796,
            -0.2899823596485366917,
            -0.2645241447005106106,
            -0.25845911922611714,
            -0.1799230304580301809,
            -0.2596605796078225725,
            0.2370158165364349978,
            -0.6008524870213434177,
            2.06815303550074292,
            -1.244111333953813681,
            -1.365616713760832379,
            0.7996796638019258996,
        ]
    ),
    "working_wts": np.array(
        [
            4.098489846605073872,
            2.742813219932385138,
            3.72440836713951029,
            3.520814333601276935,
            3.042412296001069105,
            1.912631926846440011,
            1.532400809514812723,
            1.426627392217481471,
            1.896178789626724592,
            1.636287781736086355,
            1.663440932550954932,
            1.534214693742889102,
            1.393794176366830451,
            1.392262871452873974,
            0.777551800827108619,
            2.066120196343083748,
            1.719975334365544395,
            1.55614105182869511,
            0.303355359113717582,
            0.441413631123788508,
            0.3418534129496869634,
            0.3562169521168302988,
            0.2617796788051917067,
            0.536335874946961666,
            4.836858143005048127,
            7.714123860948184586,
            7.37868110539672184,
            4.848938621178506381,
            5.618863814308841853,
            7.368843903923817606,
            2.263464062481340022,
            2.695047848162313908,
            2.424742560807499281,
            2.809976758307406008,
            2.705919654166755617,
            3.462331733318023463,
            1.92820197112095415,
            1.328190829672666995,
            1.920359073417487572,
            1.350671199600845584,
            1.24257975620534511,
            2.01959058272932257,
            1.400041012348513858,
            2.045644005493395312,
            1.53649618585312786,
            2.703794076292931781,
            2.264551387360178136,
            1.712092566649681125,
            0.458770401584667753,
            0.4177845561549925479,
            0.2798655799599198968,
            0.3564436617485257641,
            0.2971881514635524857,
            0.4201940242689446992,
            2.99730541297464903,
            3.324980375089983564,
            2.583758094277295303,
            2.76867093471674286,
            3.644305179962852304,
            2.742324165038875439,
            0.2683569636895323796,
            0.2899823596485366917,
            0.2645241447005106106,
            0.25845911922611714,
            0.1799230304580301809,
            0.2596605796078225725,
            0.7629841834635650022,
            1.600852487021343418,
            0.93184696449925708,
            1.244111333953813681,
            1.365616713760832379,
            1.2003203361980741,
        ]
    ),
    "prior_wts": np.ones(72),
    "laplace": 243.3102979511286037,
    "deviance": 68.83701292601592,
    "aic": 249.3102915250964,
    "bic": 256.14028988214454,
    "sigma": 1.0,
    "se_beta": np.array(
        [
            0.3240398280839200673,
            0.1067890110072432786,
        ]
    ),
    "t_value": np.array(
        [
            0.8961598734289905055,
            2.350219742274265222,
        ]
    ),
    "vcov": np.array(
        [
            0.1050018101846564716,
            3.378233554156873537e-05,
            3.378233554156873537e-05,
            0.01140389287190512503,
        ]
    ).reshape(2, 2),
    "sd_re_g": np.array(
        [
            1.016115903317668323,
        ]
    ),
    "ranef_g": np.array(
        [
            0.9895708665079689936,
            0.3209495804845613476,
            0.09721379600562723988,
            -1.281275415166094778,
            1.273775043561228282,
            0.6592637890781458676,
            0.217243020009267096,
            0.3483427836059935778,
            -1.270218944503318959,
            0.9691542015173817415,
            -1.570322741609319284,
            -0.1091674116882686563,
        ]
    ),
}


def test_glmer_phase6_attrs_match_lme4_poisson():
    """Every post-fit attribute on a Poisson fit matches lme4 — well-determined
    quantities at ≤1e-7; Hessian-derived se/t/vcov at ≤1e-5 (flat-optimum drift)."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    r = _GLMER_PHASE6_POISSON_REF
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    np.testing.assert_allclose(m.eta, r["eta"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.mu, r["mu"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.fitted_values, r["mu"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.linear_predictors, r["eta"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.residuals, r["res_dev"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(
        m.residuals_of("deviance"), r["res_dev"], atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        m.residuals_of("pearson"), r["res_pearson"], atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        m.residuals_of("working"), r["res_working"], atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        m.residuals_of("response"), r["res_response"], atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        m.working_weights, r["working_wts"], atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(m.prior_weights, r["prior_wts"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(m.AIC, r["aic"], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(m.BIC, r["bic"], atol=1e-7, rtol=1e-7)
    assert m.sigma == pytest.approx(r["sigma"])
    np.testing.assert_allclose(m._se_beta, r["se_beta"], atol=1e-9, rtol=1e-5)
    np.testing.assert_allclose(m.t_values.row(0), r["t_value"], atol=1e-7, rtol=1e-5)
    np.testing.assert_allclose(m._vcov_beta_arr, r["vcov"], atol=5e-9, rtol=1e-5)
    np.testing.assert_allclose(m.sd_re["g"], r["sd_re_g"], atol=1e-9, rtol=1e-7)
    assert m.method == "glmer.ML"


def test_glmer_phase6_ranef_match_lme4_poisson():
    """BLUPs match ``ranef(m)`` — covers ``_ranef``/``ranef`` for GLMM."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())
    rf = m.ranef()
    assert "g" in rf
    blups_py = rf["g"]["(Intercept)"].to_numpy()
    np.testing.assert_allclose(
        blups_py,
        _GLMER_PHASE6_POISSON_REF["ranef_g"],
        atol=1e-9,
        rtol=1e-7,
    )


def test_glmer_phase6_attrs_match_lme4_binomial_cbpp():
    """cbpp binomial — verify per-period β̂ SE/t, sd_re, deviance breakdown."""
    from hea import data as hea_data
    from hea.family import Binomial as BinomialFamily
    from hea.models.gmm import gmm

    df = hea_data("cbpp").with_columns(
        (pl.col("incidence") / pl.col("size")).alias("y_prop"),
        pl.col("herd").cast(pl.String),
        pl.col("period").cast(pl.String),
    )
    size = df["size"].to_numpy().astype(float)

    laplace_r = 184.0531327790863542759
    dev_r = 73.47428361870440483017
    aic_r = 194.0531327790863542759
    sigma_r = 1.0
    se_beta_r = np.array(
        [
            0.2312140667690355255726,
            0.3031507189593240503278,
            0.3228302907742182648043,
            0.4220492126057727166888,
        ]
    )
    sd_herd_r = np.array([0.6420699254034050174056])

    m = gmm("y_prop ~ period + (1|herd)", df, family=BinomialFamily(), weights=size)
    assert m.deviance_laplace == pytest.approx(laplace_r, rel=1e-7, abs=1e-6)
    assert m.deviance == pytest.approx(dev_r, rel=1e-7, abs=1e-6)
    assert m.AIC == pytest.approx(aic_r, rel=1e-7, abs=1e-6)
    assert m.sigma == pytest.approx(sigma_r)  # = 1
    np.testing.assert_allclose(m._se_beta, se_beta_r, atol=1e-9, rtol=2e-6)
    np.testing.assert_allclose(m.sd_re["herd"], sd_herd_r, atol=1e-9, rtol=1e-7)


def test_glmer_phase6_sigma_for_scale_unknown_family():
    """A family with a scale (Gamma) reports lme4's sigma, mkMerMod's
    ``sqrt((resp$wrss() + pp$sqrL(1)) / n)``. R's value is from
    ``set.seed(11)`` and the same draws; the gap left is the fit's."""
    from hea.family import Gamma as GammaFamily
    from hea.models.gmm import gmm
    from hea.R.rng import RGenerator

    gen = RGenerator(11)
    n_groups, n_per = 10, 6
    n = n_groups * n_per
    g = np.repeat(np.arange(n_groups), n_per)
    x = gen.normal(0, 1, n)
    b = gen.normal(0, 1, n_groups) * 0.3
    eta = 1.0 + 0.2 * x + b[g]
    mu = np.exp(eta)
    y = gen.gamma(4.0, scale=mu / 4.0, size=n)
    df = pl.DataFrame({"y": y, "x": x, "g": [f"G{gi:02d}" for gi in g]})

    sigma_r = float.fromhex("0x1.ca728f9f260a9p-2")

    from hea.family import LogLink

    m = gmm("y ~ x + (1|g)", df, family=GammaFamily(link=LogLink()))
    np.testing.assert_allclose(m.sigma, sigma_r, rtol=1e-8)
    assert m.npar == m.p + len(m.theta) + 1


_GLMER_PREDICT_POISSON_REF = {
    "fit_link": np.array(
        [
            1.410618575763747495,
            1.008984116283886179,
            1.314908011603527438,
            1.258692307627020224,
            1.112650719170245051,
            0.6484802656970650725,
            0.4268356621102136206,
            0.3553131917271484252,
            0.6398406977133539453,
            0.4924301284176147986,
            0.5088883079114701058,
            0.4280186499596442262,
            0.3320296517719327767,
            0.3309303885178981885,
            -0.2516050122900676533,
            0.7256725472931924159,
            0.5423099502373873726,
            0.4422090719232229516,
            -1.19285035831270303,
            -0.817772904069066886,
            -1.073373250908278065,
            -1.032215317690151846,
            -1.340252049583974925,
            -0.6229946817996792063,
            1.576265365936122986,
            2.043052916300658772,
            1.998594910635623556,
            1.578759840006084936,
            1.726129475194391638,
            1.997260828757384754,
            0.8168964107991325552,
            0.9914159586235062882,
            0.8857253582622698351,
            1.033176212246468939,
            0.9954418375734035429,
            1.241942273456929424,
            0.6565879475072170512,
            0.2838177377734819595,
            0.6525121859590568008,
            0.3006016537843976821,
            0.2171896670334557133,
            0.7028948090532111115,
            0.3365015307267892331,
            0.7157126570304641611,
            0.4295046202248447575,
            0.994656000063650847,
            0.8173766763422971593,
            0.5377163455625784128,
            -0.7792054084830456473,
            -0.8727893952269596411,
            -1.273445862655852912,
            -1.031579083177026845,
            -1.213389834148754565,
            -0.8670387118314621944,
            1.09771368937355307,
            1.201463771861822849,
            0.9492449647722798201,
            1.018367398093589449,
            1.293165724508679393,
            1.008805796267273402,
            -1.315437230669789237,
            -1.237935186649913089,
            -1.3298227475379929,
            -1.353017743667277006,
            -1.715226128109039738,
            -1.34837996387266057,
            -0.2705179773180875769,
            0.4705362917442145743,
            -0.07058667896009035436,
            0.2184214870598313318,
            0.3116061315567875689,
            0.1825884680017172412,
        ]
    ),
    "fit_response": np.array(
        [
            4.098489846605073872,
            2.742813219932385138,
            3.72440836713951029,
            3.520814333601276935,
            3.042412296001069105,
            1.912631926846440011,
            1.532400809514812723,
            1.426627392217481471,
            1.896178789626724592,
            1.636287781736086355,
            1.663440932550954932,
            1.534214693742889102,
            1.393794176366830451,
            1.392262871452873974,
            0.777551800827108619,
            2.066120196343083748,
            1.719975334365544395,
            1.55614105182869511,
            0.303355359113717582,
            0.441413631123788508,
            0.3418534129496869634,
            0.3562169521168302988,
            0.2617796788051917067,
            0.536335874946961666,
            4.836858143005048127,
            7.714123860948184586,
            7.37868110539672184,
            4.848938621178506381,
            5.618863814308841853,
            7.368843903923817606,
            2.263464062481340022,
            2.695047848162313908,
            2.424742560807499281,
            2.809976758307406008,
            2.705919654166755617,
            3.462331733318023463,
            1.92820197112095415,
            1.328190829672666995,
            1.920359073417487572,
            1.350671199600845584,
            1.24257975620534511,
            2.01959058272932257,
            1.400041012348513858,
            2.045644005493395312,
            1.53649618585312786,
            2.703794076292931781,
            2.264551387360178136,
            1.712092566649681125,
            0.458770401584667753,
            0.4177845561549925479,
            0.2798655799599198968,
            0.3564436617485257641,
            0.2971881514635524857,
            0.4201940242689446992,
            2.99730541297464903,
            3.324980375089983564,
            2.583758094277295303,
            2.76867093471674286,
            3.644305179962852304,
            2.742324165038875439,
            0.2683569636895323796,
            0.2899823596485366917,
            0.2645241447005106106,
            0.25845911922611714,
            0.1799230304580301809,
            0.2596605796078225725,
            0.7629841834635650022,
            1.600852487021343418,
            0.93184696449925708,
            1.244111333953813681,
            1.365616713760832379,
            1.2003203361980741,
        ]
    ),
    "fit_newdata": np.array(
        [
            2.798223400284284956,
            2.58481846813017091,
            1.540645865305753981,
            3.172352850996323248,
            2.930415146927733527,
            1.198683749816668032,
        ]
    ),
    "fit_no_re": np.array(
        [
            1.52355696444375166,
            1.01960291224287225,
            1.384497343793165136,
            1.308814075241625519,
            1.130974728684837061,
            0.7109944886110036721,
            1.111695226779797485,
            1.03496086172365942,
            1.375601537444076428,
            1.187061051716656879,
            1.206759571820205323,
            1.113011126918823201,
            1.26467586452162184,
            1.26328641663990382,
            0.7055209532333136524,
            1.874718943314101161,
            1.560640250782709737,
            1.411983249326680179,
            1.092452377723830637,
            1.589631949439612724,
            1.231092718786930051,
            1.282819124944775124,
            0.9427287963068671228,
            1.931468768365345978,
            1.353224580357631046,
            2.158207190685331511,
            2.064359207408915431,
            1.356604377639971881,
            1.572009019574181155,
            2.061607019430379051,
            1.170736012711218299,
            1.393964951387209439,
            1.254154410730505154,
            1.4534098598524261,
            1.399588197200379414,
            1.790828719279337289,
            1.551690415784868549,
            1.068840822488273279,
            1.545378966372037866,
            1.086931549021746379,
            0.9999466484474333061,
            1.625233973393697351,
            0.9882285788521697478,
            1.443931892391569383,
            1.08454640168743599,
            1.908491646999511682,
            1.598449173652904731,
            1.208492314925415645,
            1.633971469926817299,
            1.487994959952338991,
            0.99677828275204583,
            1.269521250546169711,
            1.058474912536648826,
            1.496576599356923776,
            1.137189068218839916,
            1.261510194532347251,
            0.9802876433663364475,
            1.050444277992483189,
            1.382663239444161141,
            1.040448213416996559,
            1.29031388559154192,
            1.394293109024702382,
            1.271884926288606055,
            1.242723072321849642,
            0.8651058699795604046,
            1.248499933828213004,
            0.8509936896702776643,
            1.785509312085482136,
            1.039334633291437271,
            1.387618403353868102,
            1.523139314164073665,
            1.338776155293978531,
        ]
    ),
    "se_link_se": np.array(
        [
            0.2440871320377657194,
            0.2369274897127532087,
            0.230815906270152027,
            0.2262148594128431944,
            0.2263634653712263689,
            0.3232384351747241702,
            0.3090922126342824927,
            0.3135896863330352446,
            0.3139177562008805267,
            0.3076580898523741947,
            0.3077083087509580039,
            0.30904332752036906,
            0.3224451789717902028,
            0.3225070651917196218,
            0.4345287048112644879,
            0.3446298218205750552,
            0.3235081207617416243,
            0.3197902169938039441,
            0.5748131590613042574,
            0.5697843497286311232,
            0.5682070386075938062,
            0.5670060487018034889,
            0.589144204959556439,
            0.5851886893889733932,
            0.2002056716332980824,
            0.1809257250980097764,
            0.1729703189109912942,
            0.1995650513227913148,
            0.1697969391033485598,
            0.1727590384954106051,
            0.2548529980277992046,
            0.2409873930278719767,
            0.2467318580580190879,
            0.2410824669811160725,
            0.2409375449262892155,
            0.2610398319781462306,
            0.3126732415119491959,
            0.3215075733318513151,
            0.3123211070079600082,
            0.3193685165509938528,
            0.3314357212546850118,
            0.3173355031360147183,
            0.3206236431395189102,
            0.2826761101780483898,
            0.3036465826993356987,
            0.3121488321244780817,
            0.2879599327600677605,
            0.2897349958884014032,
            0.5733942864542097562,
            0.5688791954792619121,
            0.5819078380983475629,
            0.5677810320302154601,
            0.5766625674403542678,
            0.5690745970662752784,
            0.2299552656334751533,
            0.2326609305218474699,
            0.2410373902369071231,
            0.2337565109380463357,
            0.2420600388704609862,
            0.2345499409027388404,
            0.6455831253414562321,
            0.6467239232289027084,
            0.6455628592275504118,
            0.6456565739052432251,
            0.6670062786414453493,
            0.6456253584789747313,
            0.4074044706759856749,
            0.3733950263743070486,
            0.3722354344021468475,
            0.3540896553167470762,
            0.3574880892470048699,
            0.3539987501635701306,
        ]
    ),
    "se_resp_se": np.array(
        [
            1.000388633225062662,
            0.6498478517521677489,
            0.8596526934113299934,
            0.7964605203026959845,
            0.6886909911984917532,
            0.6182361520591636017,
            0.4736531570845207151,
            0.4473756366841243337,
            0.5952441911713443057,
            0.5034171735920006663,
            0.5118545962728325849,
            0.4741388143137083011,
            0.4494222126318014876,
            0.4490146126314731312,
            0.3378685770984262704,
            0.7120466348521080624,
            0.5564259880533786173,
            0.497638684570495704,
            0.1743726503480499124,
            0.2515105758865468499,
            0.1942435132259601738,
            0.2019771642219961028,
            0.1542259790464217684,
            0.3138576840788409039,
            0.9683664340712575536,
            1.395683453841265687,
            1.276292824727641939,
            0.9676786857496911809,
            0.9540658777239680033,
            1.273034388448805787,
            0.5768506027869364505,
            0.6494725555168608944,
            0.5982612378593433755,
            0.6774361295519044646,
            0.6519576387451900823,
            0.9038064944180618232,
            0.6028971606265641769,
            0.4270234107287606551,
            0.5997686716909937932,
            0.4313618575189892557,
            0.4118353178920082791,
            0.6408877937011118187,
            0.4488862502477867222,
            0.5782546905057768249,
            0.4665518164632190268,
            0.8439861633390796092,
            0.6521000654299515809,
            0.4960531330286978013,
            0.2630563240480818243,
            0.2376689394848166825,
            0.1628559727971052862,
            0.2023819478537558503,
            0.1713772805372896502,
            0.2391217423284673904,
            0.6892461631997580662,
            0.773593028833852614,
            0.6227823088294430764,
            0.6471948584075091215,
            0.8821406543568881542,
            0.6432119716192330472,
            0.1732467242775596328,
            0.187538525986524679,
            0.1707669601851088681,
            0.166875826483454448,
            0.1200097889184357086,
            0.1676434518473451929,
            0.3108431672766777676,
            0.5977503559886035989,
            0.3468664594300374659,
            0.4405269530533396649,
            0.4881917092048277396,
            0.4249118984742671912,
        ]
    ),
    "fit_random_only": np.array(
        [
            0.9895708665079689936,
            0.9895708665079689936,
            0.9895708665079689936,
            0.9895708665079689936,
            0.9895708665079689936,
            0.9895708665079689936,
            0.3209495804845613476,
            0.3209495804845613476,
            0.3209495804845613476,
            0.3209495804845613476,
            0.3209495804845613476,
            0.3209495804845613476,
            0.09721379600562723988,
            0.09721379600562723988,
            0.09721379600562723988,
            0.09721379600562723988,
            0.09721379600562723988,
            0.09721379600562723988,
            -1.281275415166094778,
            -1.281275415166094778,
            -1.281275415166094778,
            -1.281275415166094778,
            -1.281275415166094778,
            -1.281275415166094778,
            1.273775043561228282,
            1.273775043561228282,
            1.273775043561228282,
            1.273775043561228282,
            1.273775043561228282,
            1.273775043561228282,
            0.6592637890781458676,
            0.6592637890781458676,
            0.6592637890781458676,
            0.6592637890781458676,
            0.6592637890781458676,
            0.6592637890781458676,
            0.217243020009267096,
            0.217243020009267096,
            0.217243020009267096,
            0.217243020009267096,
            0.217243020009267096,
            0.217243020009267096,
            0.3483427836059935778,
            0.3483427836059935778,
            0.3483427836059935778,
            0.3483427836059935778,
            0.3483427836059935778,
            0.3483427836059935778,
            -1.270218944503318959,
            -1.270218944503318959,
            -1.270218944503318959,
            -1.270218944503318959,
            -1.270218944503318959,
            -1.270218944503318959,
            0.9691542015173817415,
            0.9691542015173817415,
            0.9691542015173817415,
            0.9691542015173817415,
            0.9691542015173817415,
            0.9691542015173817415,
            -1.570322741609319284,
            -1.570322741609319284,
            -1.570322741609319284,
            -1.570322741609319284,
            -1.570322741609319284,
            -1.570322741609319284,
            -0.1091674116882686563,
            -0.1091674116882686563,
            -0.1091674116882686563,
            -0.1091674116882686563,
            -0.1091674116882686563,
            -0.1091674116882686563,
        ]
    ),
}


def test_glmer_predict_link_and_response_match_lme4_poisson():
    """``predict(m, type="link")`` returns η; ``type="response"`` returns μ."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    p_link = m.predict(type="link")
    p_resp = m.predict(type="response")
    np.testing.assert_allclose(
        p_link["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_link"],
        atol=1e-7,
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        p_resp["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_response"],
        atol=1e-7,
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        p_resp["fit"].to_numpy(),
        np.exp(p_link["fit"].to_numpy()),
        atol=1e-12,
        rtol=1e-12,
    )


def test_glmer_predict_newdata_matches_lme4_poisson():
    """``predict(m, newdata=...)`` matches lme4 with the same newdata."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    nd_x = np.array([-1.0, 0.0, 1.0, -0.5, 0.5, 0.0])
    nd_g = ["G00", "G05", "G11", "G00", "G05", "G11"]
    nd_df = pl.DataFrame({"y": np.zeros(len(nd_x)), "x": nd_x, "g": nd_g})

    p = m.predict(nd_df, type="response")
    np.testing.assert_allclose(
        p["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_newdata"],
        atol=1e-7,
        rtol=1e-7,
    )


def test_glmer_predict_re_form_false_matches_lme4_poisson():
    """``re_form=False`` returns population-level prediction (X·β only)."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    p = m.predict(re_form=False, type="response")
    np.testing.assert_allclose(
        p["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_no_re"],
        atol=1e-7,
        rtol=1e-7,
    )


def test_glmer_predict_allow_new_levels_matches_lme4():
    """New levels in newdata get population-level prediction with ``allow_new_levels=True``."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    nd_x = np.array([0.5, 0.0, -0.5, 0.5])
    nd_g = ["G00", "NEWGROUP1", "NEWGROUP2", "G05"]
    nd_df = pl.DataFrame({"y": np.zeros(len(nd_x)), "x": nd_x, "g": nd_g})

    with pytest.raises(ValueError, match="new level"):
        m.predict(nd_df)

    p = m.predict(nd_df, allow_new_levels=True, type="response")
    eta_pop = nd_df.select(pl.col("x")).to_numpy().ravel() * m._beta[1] + m._beta[0]
    new_rows = [1, 2]
    np.testing.assert_allclose(
        p["fit"].to_numpy()[new_rows],
        np.exp(eta_pop[new_rows]),
        atol=1e-12,
        rtol=1e-12,
    )


def test_glmer_predict_se_fit_link_matches_lme4_poisson():
    """``se.fit`` on link scale matches lme4 at ≤ 1e-7."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    with pytest.warns(UserWarning, match="se.fit computation uses an approximation"):
        p = m.predict(type="link", se_fit=True)
    np.testing.assert_allclose(
        p["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_link"],
        atol=1e-7,
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        p["se.fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["se_link_se"],
        atol=1e-7,
        rtol=1e-6,
    )


def test_glmer_predict_se_fit_response_matches_lme4_poisson():
    """``se.fit`` on response scale uses the delta method ``SE_link · |dμ/dη|``."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    with pytest.warns(UserWarning, match="se.fit computation uses an approximation"):
        p = m.predict(type="response", se_fit=True)
    np.testing.assert_allclose(
        p["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_response"],
        atol=1e-7,
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        p["se.fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["se_resp_se"],
        atol=1e-7,
        rtol=1e-6,
    )


def test_glmer_predict_random_only_matches_lme4_poisson():
    """``random.only=True`` returns Z·b on the link scale (no X·β, no offset)."""
    from hea.family import Poisson as PoissonFamily
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=PoissonFamily())

    p = m.predict(type="link", random_only=True)
    np.testing.assert_allclose(
        p["fit"].to_numpy(),
        _GLMER_PREDICT_POISSON_REF["fit_random_only"],
        atol=1e-7,
        rtol=1e-7,
    )


def test_deriv12_quadratic_matches_lme4():
    """Smooth quadratic — gradient and Hessian are exact at any step."""

    def py_fn(x):
        return float((x[0] - 2.0) ** 2 + 3.0 * (x[1] + 1.0) ** 2 + x[0] * x[1])

    x0 = np.array([0.5, -0.3])
    g_py, H_py = _deriv12(py_fn, x0)
    expected_grad = np.array([-3.2999999999994145, 4.6999999999974840])
    expected_hess = np.array(
        [
            [1.9999999403953552, 1.0000000000000000],
            [1.0000000000000000, 5.9999999403953552],
        ]
    )
    np.testing.assert_allclose(g_py, expected_grad, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(H_py, expected_hess, atol=1e-10, rtol=1e-10)


def test_deriv12_rosenbrock_matches_lme4():
    """Non-quadratic — central differences should still byte-match."""

    def py_fn(x):
        return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

    x0 = np.array([0.7, 0.4])
    g_py, H_py = _deriv12(py_fn, x0)
    expected_grad = np.array([24.600002799994858, -17.999999999998018])
    expected_hess = np.array(
        [
            [4.3000000199675560e02, -2.8000000000000000e02],
            [-2.8000000000000000e02, 2.0000000001490116e02],
        ]
    )
    np.testing.assert_allclose(g_py, expected_grad, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(H_py, expected_hess, atol=1e-10, rtol=1e-10)


def test_deriv12_bound_shrinks_step_matches_lme4():
    """Optimum near upper bound — udelta shrinks; asymmetric central diff."""

    def py_fn(x):
        return float((x[0] - 0.99995) ** 2 + (x[1] + 0.5) ** 2)

    x0 = np.array([0.99995, 0.0])
    upper = np.array([1.0, np.nan])
    lower = np.array([0.0, np.nan])
    g_py, H_py = _deriv12(py_fn, x0, lower=lower, upper=upper)
    expected_grad = np.array([-5.0000000066202634e-05, 9.9999999999988987e-01])
    expected_hess = np.array(
        [
            [2.5000002000011012e07, 3.8888888888889924e03],
            [3.8888888888889924e03, 1.9999999962747097e00],
        ]
    )
    np.testing.assert_allclose(g_py, expected_grad, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(H_py, expected_hess, atol=1e-10, rtol=1e-10)


def test_deriv12_1d_matches_lme4():
    """1D objective — Hessian is a 1×1 matrix, no off-diagonal loop. The
    objective's ``exp`` is the C library's, as in lme4's R evaluation: the
    second difference divides last-bit differences in it by h²."""

    def py_fn(x):
        return float(math.exp(0.3 * x[0]) - 2.0 * x[0])

    x0 = np.array([1.5])
    g_py, H_py = _deriv12(py_fn, x0)
    expected_grad = np.array([-1.5295063442821721])
    expected_hess = np.array([[0.1411481499671936]])
    np.testing.assert_allclose(g_py, expected_grad, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(H_py, expected_hess, atol=1e-10, rtol=1e-10)


def test_family_validation_accepts_instance():
    """Family instance is passed through unchanged."""
    from hea.family import LogLink, Poisson
    from hea.models.gmm import _resolve_lme_family

    fam = Poisson(link=LogLink())
    out = _resolve_lme_family(fam)
    assert out is fam  # same identity, not a copy


def test_family_validation_accepts_class():
    """Family class (callable returning a Family instance) is instantiated."""
    from hea.family import Poisson
    from hea.models.gmm import _resolve_lme_family

    out = _resolve_lme_family(Poisson)
    assert isinstance(out, Poisson)


def test_family_validation_accepts_lowercase_string():
    """String dispatches to the matching ``hea.family`` attribute."""
    from hea.family import Binomial
    from hea.models.gmm import _resolve_lme_family

    out = _resolve_lme_family("binomial")
    assert isinstance(out, Binomial)


def test_family_validation_none_defaults_gaussian():
    """``family=None`` reproduces lme4's lmer-style Gaussian default."""
    from hea.family import Gaussian
    from hea.models.gmm import _resolve_lme_family

    out = _resolve_lme_family(None)
    assert isinstance(out, Gaussian)


def test_family_validation_rejects_quasi_string_with_lme4_message():
    """``family="quasi"`` raises lme4's exact error from modular.R:734."""
    from hea.models.gmm import _resolve_lme_family

    for name in ("quasi", "quasibinomial", "quasipoisson"):
        with pytest.raises(
            ValueError, match='"quasi" families cannot be used in glmer'
        ):
            _resolve_lme_family(name)


def test_family_validation_rejects_quasi_instance():
    """``family=Quasi(...)`` also errors — by class, not just string."""
    from hea.family import Quasi
    from hea.models.gmm import _resolve_lme_family

    with pytest.raises(ValueError, match='"quasi" families cannot be used in glmer'):
        _resolve_lme_family(Quasi(variance="constant"))


def test_family_validation_rejects_unknown_string():
    """glmer looks a family string up with ``get(family, mode = "function")``,
    which stops with R's message when no function has that name; R's dotted
    names find hea's underscored ones."""
    from hea.models.gmm import _resolve_lme_family

    with pytest.raises(
        ValueError, match="^object 'ziggurat' of mode 'function' was not found$"
    ):
        _resolve_lme_family("ziggurat")
    assert _resolve_lme_family("inverse.gaussian").name == "inverse.gaussian"
    with pytest.raises(ValueError, match='"quasi" families cannot be used in glmer'):
        _resolve_lme_family("quasipoisson")


def test_family_validation_rejects_garbage_input():
    """Non-Family, non-callable, non-string input is a TypeError."""
    from hea.models.gmm import _resolve_lme_family

    with pytest.raises(TypeError, match="family must be"):
        _resolve_lme_family(42)


def test_nAGQ_validation_accepts_0_and_1():
    """Both Laplace (1) and θ-only (0) are supported now."""
    from hea.models.gmm import _validate_nagq

    assert _validate_nagq(0) == 0
    assert _validate_nagq(1) == 1


def test_nAGQ_validation_accepts_above_1_for_agq():
    """``nAGQ > 1`` is accepted now that AGQ lands; the
    single-scalar-RE constraint is enforced at fit time, not here."""
    from hea.models.gmm import _validate_nagq

    assert _validate_nagq(7) == 7
    assert _validate_nagq(25) == 25


def test_nAGQ_validation_rejects_negative_or_too_large():
    """nAGQ must be in [0, 100] (modular.R:980-987)."""
    from hea.models.gmm import _validate_nagq

    with pytest.raises(ValueError, match=r"nAGQ must be in \[0, 100\]"):
        _validate_nagq(-1)
    with pytest.raises(ValueError, match=r"nAGQ must be in \[0, 100\]"):
        _validate_nagq(101)


def test_nAGQ_validation_rejects_non_integer():
    """Non-integer nAGQ (1.5 etc.) is rejected — int(1.5) would silently round."""
    from hea.models.gmm import _validate_nagq

    with pytest.raises(ValueError, match="nAGQ must be an integer"):
        _validate_nagq(1.5)
    with pytest.raises(ValueError, match="nAGQ must be an integer"):
        _validate_nagq("not-a-number")


_GHRULE_REF = {
    1: [(0.0, 1.0, -0.918938533204673)],
    2: [(-1.0, 0.5, -1.41893853320467), (1.0, 0.5, -1.41893853320467)],
    3: [
        (-1.73205080756888, 0.166666666666667, -2.41893853320467),
        (-1.34584108632233e-16, 0.666666666666667, -0.918938533204673),
        (1.73205080756888, 0.166666666666667, -2.41893853320467),
    ],
    5: [
        (-2.85697001387281, 0.0112574113277207, -5.00007736328886),
        (-1.35562617997427, 0.222075922005613, -1.83779970312048),
        (3.86509861497841e-17, 0.533333333333333, -0.918938533204673),
        (1.35562617997427, 0.222075922005613, -1.83779970312048),
        (2.85697001387281, 0.0112574113277207, -5.00007736328886),
    ],
}


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_gh_rule_matches_lme4_table(n):
    """``_gh_rule(n)`` reproduces ``lme4:::GHrule(n)`` (z, w, ldnorm) columns."""
    from hea.models.gmm import _gh_rule

    got = _gh_rule(n)
    ref = np.array(_GHRULE_REF[n])
    assert got.shape == (n, 3)
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


def test_gh_rule_spot_checks_high_order():
    """n ∈ {10, 25}: pin the extreme node + a central weight vs lme4."""
    from hea.models.gmm import _gh_rule

    r10 = _gh_rule(10)
    assert r10.shape == (10, 3)
    np.testing.assert_allclose(
        r10[0],
        (-4.85946282833231, 4.31065263071828e-06, -12.7261280231764),
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        r10[4, :2], (-0.484935707515498, 0.344642334932019), rtol=1e-9
    )

    r25 = _gh_rule(25)
    assert r25.shape == (25, 3)
    np.testing.assert_allclose(
        r25[0],
        (-8.71759767839959, 1.5300389979987e-17, -38.9171931744236),
        rtol=1e-9,
        atol=1e-20,
    )
    np.testing.assert_allclose(r25[12, 1], 0.248169351176485, rtol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 4, 7, 10, 25, 100])
def test_gh_rule_structural_properties(n):
    """Weights sum to 1; nodes/weights symmetric; ldnorm = log φ(z)."""
    from hea.models.gmm import _gh_rule

    r = _gh_rule(n)
    z, w, ldnorm = r[:, 0], r[:, 1], r[:, 2]
    assert r.shape == (n, 3)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(z, -z[::-1], rtol=0, atol=1e-13)
    np.testing.assert_allclose(w, w[::-1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        ldnorm, -0.5 * np.log(2 * np.pi) - 0.5 * z**2, rtol=1e-12, atol=0
    )


def test_gh_rule_order_zero_and_out_of_range():
    """ord=0 → empty (0,3) matrix (lme4 asMatrix); ord∉[0,100] raises."""
    from hea.models.gmm import _gh_rule

    assert _gh_rule(0).shape == (0, 3)
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        _gh_rule(101)
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        _gh_rule(-1)


_CBPP_AGQ_REF = {
    1: {
        "theta": 0.642069925403,
        "beta": [-1.398342863999, -0.991924975393, -1.128216216348, -1.579745414126],
        "dev": 73.474283618704,
        "lap": 184.053132779086,
    },
    5: {
        "theta": 0.647369199521,
        "beta": [-1.399201882121, -0.991438021208, -1.127859471008, -1.579506387556],
        "dev": 73.375824032273,
        "lap": 100.011367851843,
    },
    25: {
        "theta": 0.647519912197,
        "beta": [-1.399223727356, -0.991408884230, -1.127809594563, -1.579480951182],
        "dev": 73.373002519661,
        "lap": 100.010030540190,
    },
}


@pytest.fixture(scope="module")
def cbpp_frame():
    from hea import data as hea_data

    return hea_data("cbpp").with_columns(
        (pl.col("incidence") / pl.col("size")).alias("y_prop"),
        pl.col("herd").cast(pl.String),
        pl.col("period").cast(pl.String),
    )


@pytest.mark.parametrize("k", [1, 5, 25])
def test_glmer_cbpp_agq_matches_lme4(cbpp_frame, k):
    """nAGQ ∈ {1, 5, 25} on cbpp matches ``lme4::glmer(..., nAGQ=k)``."""
    from hea.family import Binomial
    from hea.models.gmm import gmm

    size = cbpp_frame["size"].to_numpy().astype(float)
    m = gmm(
        "y_prop ~ period + (1|herd)",
        cbpp_frame,
        family=Binomial(),
        weights=size,
        nAGQ=k,
    )
    ref = _CBPP_AGQ_REF[k]
    np.testing.assert_allclose(m.theta, [ref["theta"]], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(m._beta, ref["beta"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(m.deviance, ref["dev"], atol=1e-6, rtol=1e-7)
    np.testing.assert_allclose(m.deviance_laplace, ref["lap"], atol=1e-6, rtol=1e-7)


def test_glmer_agq_deviance_decreases_with_nagq(cbpp_frame):
    """The AGQ -2logL (nAGQ>1, all on the deviance scale) refines downward as
    node count rises — Laplace (k=1) is the coarsest approximation."""
    from hea.family import Binomial
    from hea.models.gmm import gmm

    size = cbpp_frame["size"].to_numpy().astype(float)
    lap = {
        k: gmm(
            "y_prop ~ period + (1|herd)",
            cbpp_frame,
            family=Binomial(),
            weights=size,
            nAGQ=k,
        ).deviance_laplace
        for k in (5, 10)
    }
    assert lap[5] > lap[10]


def test_glmer_agq_rejects_non_scalar_re():
    """nAGQ>1 requires a single scalar RE (modular.R:918-920): crossed factors
    and vector (random-slope) terms raise lme4's exact message."""
    from hea.family import Binomial
    from hea.models.gmm import gmm

    rng = np.random.default_rng(3)
    n = 80
    df = pl.DataFrame(
        {
            "y": rng.integers(0, 2, n).astype(float),
            "x": rng.normal(size=n),
            "a": (np.arange(n) % 8).astype(str),
            "b": (np.arange(n) % 5).astype(str),
        }
    )
    with pytest.raises(ValueError, match="single, scalar random-effects term"):
        gmm("y ~ x + (1|a) + (1|b)", df, family=Binomial(), nAGQ=3)
    with pytest.raises(ValueError, match="single, scalar random-effects term"):
        gmm("y ~ x + (1 + x|a)", df, family=Binomial(), nAGQ=3)


def _pois_df(n, glevels, *, const_y=False, seed=0):
    rng = np.random.default_rng(seed)
    y = np.ones(n) if const_y else (rng.integers(0, 5, n)).astype(float)
    return pl.DataFrame(
        {
            "y": y,
            "x": rng.normal(size=n),
            "g": np.array([str(i % glevels) for i in range(n)]),
        }
    )


def test_gmm_prefit_single_level_grouping_factor_raises():
    """check.nlev.gtr.1 (default stop): grouping factor with one level."""
    from hea.models.gmm import gmm

    df = pl.DataFrame(
        {"y": np.arange(20.0) % 4, "x": np.linspace(0, 1, 20), "g": ["A"] * 20}
    )
    with pytest.raises(ValueError, match="> 1 sampled level"):
        gmm("y ~ x + (1|g)", df, family=Poisson())


def test_gmm_prefit_constant_response_raises():
    """check.response.not.const (default stop): constant response."""
    from hea.models.gmm import gmm

    df = _pois_df(28, 4, const_y=True)
    with pytest.raises(ValueError, match="Response is constant"):
        gmm("y ~ x + (1|g)", df, family=Poisson())


def test_gmm_prefit_nlevels_eq_nobs():
    """check.nobs.vs.nlev (default stop): lmer stops at as many groups as
    observations; glFormula's ``allow.n = TRUE`` lets a GLMM have them (an
    observation-level random effect)."""
    from hea.models.gmm import gmm

    n = 24
    df = pl.DataFrame(
        {
            "y": np.arange(n) % 5.0,
            "x": np.linspace(0, 1, n),
            "g": [str(i) for i in range(n)],
        }
    )
    with pytest.raises(ValueError, match="must be < number of observations"):
        gmm("y ~ x + (1|g)", df)
    m = gmm("y ~ x + (1|g)", df, family=Poisson())
    assert m.n_groups == {"g": n}


def test_gmm_prefit_few_levels_warns_only_when_enabled():
    """check.nlev.gtreq.5 defaults to ignore (silent); opt-in → warning."""
    from hea.models.gmm import gmm

    df = _pois_df(30, 3)  # 3 < 5 sampled levels
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        gmm("y ~ x + (1|g)", df, family=Poisson())
    assert not any("5 sampled levels" in str(w.message) for w in rec)
    with pytest.warns(UserWarning, match="< 5 sampled levels"):
        gmm(
            "y ~ x + (1|g)",
            df,
            family=Poisson(),
            control={"check.nlev.gtreq.5": "warning"},
        )


def test_gmm_prefit_level_check_downgrade_to_ignore():
    """The stop-by-default level checks are downgradable: a single-level
    factor with check.nlev.gtr.1='ignore' no longer raises *that* error."""
    from hea.models.gmm import gmm

    df = pl.DataFrame(
        {"y": np.arange(20.0) % 4, "x": np.linspace(0, 1, 20), "g": ["A"] * 20}
    )
    try:
        gmm(
            "y ~ x + (1|g)",
            df,
            family=Poisson(),
            control={"check.nlev.gtr.1": "ignore", "check.nobs.vs.nlev": "ignore"},
        )
    except ValueError as e:
        assert "sampled level" not in str(e)


def test_gmm_prefit_checks_pass_for_well_posed_model():
    """≥5 well-sampled levels + varying response → no spurious pre-fit error."""
    from hea.models.gmm import gmm

    m = gmm("y ~ x + (1|g)", _pois_df(40, 8), family=Poisson())
    assert m.theta.shape == (1,)


def test_gmm_prefit_rank_z_is_the_sparse_qr_rank():
    """check.nobs.vs.rankZ's rank is rankMatrix(method = "qr"): a structurally
    deficient Z is padded with a warning, a numerically deficient one counts
    |diag(R)| above the tolerance, and a non-finite diag(R) (rank NA) stops."""
    from scipy.sparse import csc_array

    from hea.models.gmm import _check_zrank, _rank_matrix_qr

    a = np.zeros((6, 3))
    a[:, 0] = [1, 2, 0, 1, 0, 3]
    a[:, 2] = [0, 1, 4, 0, 2, 0]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert _rank_matrix_qr(csc_array(a)) == 2
    assert any("additional 1 row" in str(w.message) for w in rec)
    b = np.column_stack([a[:, 0], a[:, 2], a[:, 0] + a[:, 2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _rank_matrix_qr(csc_array(b)) == 2
    z = csc_array(np.array([[1.0, 0.0], [np.nan, 1.0], [0.0, 1.0]]))
    with (
        pytest.warns(UserWarning, match="finite diag"),
        pytest.raises(ValueError, match="rank\\(Z\\) is NA"),
    ):
        _check_zrank(z, 3, {"check.nobs.vs.rankZ": "warning"})


# ----------------------------------------------------------------------
# 8.16 — autoscale + checkScaleX (modular.R:128-158 / 442-453).
# ----------------------------------------------------------------------


def test_gmm_autoscale_matches_unscaled_fit():
    """autoscale=True is a numerical reparameterization — fitted θ/deviance and
    the *un-scaled* β̂/SE match the unscaled fit to the optimizer floor."""
    from hea.models.gmm import gmm

    rng = np.random.default_rng(1)
    ng, npg = 10, 12
    g = np.repeat(np.arange(ng), npg)
    b = rng.normal(0, 0.5, ng)
    x = rng.normal(500, 200, ng * npg)  # large-scale predictor
    xc = (x - x.mean()) / x.std()
    y = rng.poisson(np.exp(0.4 + 0.8 * xc + b[g])).astype(float)
    df = pl.DataFrame({"y": y, "x": x, "g": g.astype(str)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = gmm("y ~ x + (1|g)", df, family=Poisson())
        m1 = gmm("y ~ x + (1|g)", df, family=Poisson(), control={"autoscale": True})
    np.testing.assert_allclose(m1.theta, m0.theta, atol=1e-3)
    np.testing.assert_allclose(m1.deviance, m0.deviance, atol=1e-2)
    np.testing.assert_allclose(m1._beta, m0._beta, atol=1e-3)
    np.testing.assert_allclose(m1._se_beta, m0._se_beta, atol=1e-3)


def test_gmm_checkscalex_warns_on_disparate_scales():
    """check.scaleX (default 'warning') flags very differently-scaled X cols."""
    from hea.models.gmm import gmm

    rng = np.random.default_rng(2)
    n = 60
    g = (np.arange(n) % 6).astype(str)
    df = pl.DataFrame(
        {
            "y": rng.integers(0, 4, n).astype(float),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1e4, n),  # SD ratio ~ 1e4 > tol=1e3
            "g": g,
        }
    )
    with pytest.warns(UserWarning, match="very different scales"):
        gmm("y ~ x1 + x2 + (1|g)", df, family=Poisson())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gmm(
            "y ~ x1 + x2 + (1|g)",
            df,
            family=Poisson(),
            control={"check.scaleX": "ignore"},
        )


# ----------------------------------------------------------------------
# glmer.nb (negative binomial + θ estimation, nbinom.R:96).
# Reference: lme4::glmer.nb(y ~ x + (1|g)) on the committed synthetic NB data
# (R seed 42, rnbinom size=2). getME(m,"glmer.nb.theta") / theta / fixef /
# -2logLik / AIC.
# ----------------------------------------------------------------------

_NB_REF = {
    "nb_theta": 1.8720849154,
    "cov_theta": 0.8048198320,
    "beta": [0.7458609323, 0.8719223520],
    "m2logL": 1248.88099643,
    "AIC": 1256.88099643,
    "npar": 4,
}


def _nb_frame():
    return pl.read_csv("datasets/synthetic/seed_synth_nb_count.csv").with_columns(
        pl.col("g").cast(pl.String)
    )


def test_glmer_nb_matches_lme4():
    """glmer_nb estimates the NB dispersion θ + (cov θ, β) matching lme4's
    glmer.nb; -2logL/AIC carry the extra θ parameter (npar=4)."""
    from hea.models.gmm import glmer_nb

    m = glmer_nb("y ~ x + (1|g)", _nb_frame())
    np.testing.assert_allclose(m._nb_theta, _NB_REF["nb_theta"], atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(m.theta, [_NB_REF["cov_theta"]], atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(m._beta, _NB_REF["beta"], atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(m.deviance_laplace, _NB_REF["m2logL"], atol=2e-2)
    np.testing.assert_allclose(m.AIC, _NB_REF["AIC"], atol=2e-2)
    assert m.npar == _NB_REF["npar"]


def test_gmm_free_theta_nb_delegates_to_glmer_nb():
    """gmm(family=nb()) with free θ runs the θ-estimation loop (== glmer_nb)."""
    from hea.family import nb
    from hea.models.gmm import glmer_nb, gmm

    df = _nb_frame()
    m_gmm = gmm("y ~ x + (1|g)", df, family=nb())
    m_fn = glmer_nb("y ~ x + (1|g)", df)
    assert hasattr(m_gmm, "_nb_theta")
    np.testing.assert_allclose(m_gmm._nb_theta, m_fn._nb_theta, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(m_gmm._beta, m_fn._beta, atol=1e-9, rtol=1e-9)


def test_gmm_fixed_theta_nb_skips_loop():
    """nb(theta=Θ) (fixed dispersion) fits directly — no θ-estimation loop."""
    from hea.family import nb
    from hea.models.gmm import gmm

    m = gmm("y ~ x + (1|g)", _nb_frame(), family=nb(theta=2.0))
    assert not hasattr(m, "_nb_theta")  # loop not triggered
    assert m.theta.shape == (1,)


# ----------------------------------------------------------------------
# simulate.merMod (predict.R:673-938). numpy RNG; distributions
# (not R's byte-exact stream) — what the parametric bootstrap needs.
# ----------------------------------------------------------------------


def _sim_poisson_model(seed=0):
    from hea.models.gmm import gmm

    rng = np.random.default_rng(seed)
    ng, npg = 12, 12
    g = np.repeat(np.arange(ng), npg)
    b = rng.normal(0, 0.6, ng)
    x = rng.normal(size=ng * npg)
    y = rng.poisson(np.exp(0.4 + 0.7 * x + b[g])).astype(float)
    df = pl.DataFrame({"y": y, "x": x, "g": g.astype(str)})
    return gmm("y ~ x + (1|g)", df, family=Poisson()), df


def test_gmm_simulate_shape_seed_and_refit():
    """simulate → (n × nsim), seed-reproducible, and the draws refit cleanly."""
    from hea.models.gmm import gmm

    m, df = _sim_poisson_model()
    s = m.simulate(nsim=5, seed=1)
    assert s.shape == (m.n, 5)
    assert s.equals(m.simulate(nsim=5, seed=1))  # reproducible
    df2 = df.with_columns(pl.Series("y", s["sim_1"]))
    m2 = gmm("y ~ x + (1|g)", df2, family=Poisson())  # bootMer building block
    assert np.isfinite(m2.theta[0]) and m2._beta.shape == (2,)


def test_gmm_simulate_shares_one_r_stream_with_set_seed():
    """gmm.simulate draws from the ONE process-global R stream that
    :func:`hea.R.set_seed` controls — R keeps a single ``.Random.seed``, so
    ``set_seed(k); simulate()`` must equal ``simulate(seed=k)``, and
    ``simulate(seed=k)`` leaves that shared stream advanced for the public R
    surface (``runif``) to continue. (Regression for the gmm
    ``_GLOBAL_SIM_RNG`` → shared-stream unification.)"""
    from hea import R

    m, _ = _sim_poisson_model()

    s_seeded = m.simulate(nsim=4, seed=314)
    R.set_seed(314)
    s_global = m.simulate(nsim=4)  # seed=None → continue the stream
    assert s_global.equals(s_seeded), (
        "set_seed(k); simulate() must equal simulate(seed=k) — one R stream"
    )

    R.set_seed(314)
    m.simulate(nsim=4)
    a = np.asarray(R.runif(3))
    m.simulate(nsim=4, seed=314)
    b = np.asarray(R.runif(3))
    assert np.array_equal(a, b)


def test_gmm_simulate_conditional_mean_tracks_fitted():
    """use_u=True draws scatter around the fitted μ (conditional simulation)."""
    m, _ = _sim_poisson_model()
    sims = m.simulate(nsim=400, seed=2, use_u=True).to_numpy()
    assert np.corrcoef(sims.mean(axis=1), m.fitted_values)[0, 1] > 0.99


def test_gmm_simulate_binomial_bernoulli_and_gaussian_sd():
    from hea.models.gmm import gmm

    rng = np.random.default_rng(3)
    ng, npg = 12, 12
    g = np.repeat(np.arange(ng), npg)
    b = rng.normal(0, 0.6, ng)
    x = rng.normal(size=ng * npg)
    p = 1 / (1 + np.exp(-(0.2 + 0.6 * x + b[g])))
    yb = (rng.uniform(size=ng * npg) < p).astype(float)
    mb = gmm(
        "y ~ x + (1|g)",
        pl.DataFrame({"y": yb, "x": x, "g": g.astype(str)}),
        family=Binomial(),
    )
    sb = mb.simulate(nsim=3, seed=4).to_numpy()
    assert set(np.unique(sb)).issubset({0.0, 1.0})  # Bernoulli draws

    yg = 0.4 + 0.7 * x + b[g] + rng.normal(0, 0.5, ng * npg)
    mg = gmm("y ~ x + (1|g)", pl.DataFrame({"y": yg, "x": x, "g": g.astype(str)}))
    sg = mg.simulate(nsim=150, seed=5, use_u=True).to_numpy()
    np.testing.assert_allclose((sg - mg.fitted[:, None]).std(), mg.sigma, rtol=0.1)


def test_gmm_simulate_negative_binomial_counts():
    """NB simulate yields non-negative integer counts."""
    from hea.models.gmm import glmer_nb

    m = glmer_nb("y ~ x + (1|g)", _nb_frame())
    s = m.simulate(nsim=3, seed=6).to_numpy()
    assert np.all(s >= 0) and np.all(s == np.round(s))


# ----------------------------------------------------------------------
# bootMer / confint(method=) (bootMer.R, profile.R:807).
# ----------------------------------------------------------------------


def test_boot_ci_conversions_match_boot_package():
    """``_norm_inter`` + the perc/basic/norm conversions byte-match R's
    ``boot::boot.ci`` (which ``confint.bootMer`` calls).
    """
    from hea.models.gmm import _boot_ci_one
    from hea.R.rng import RMersenneTwister

    t = RMersenneTwister(7).rnorm(500, mean=3.4, sd=0.8)
    t0 = 3.5
    np.testing.assert_allclose(
        _boot_ci_one(t0, t, 0.95, "perc"),
        [1.91562019410927, 5.15293511924754],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        _boot_ci_one(t0, t, 0.95, "basic"),
        [1.84706488075246, 5.08437980589073],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        _boot_ci_one(t0, t, 0.95, "norm"),
        [1.99893156024296, 5.12905716082019],
        atol=1e-10,
    )


def test_bootMer_sleepstudy_fixef_ci_matches_lme4():
    """``bootMer(m, fixef, nsim=20, seed=101)``: twenty replicates (each
    ``refit.merMod`` of a ``simulate.merMod`` response), the conditions its
    ``factory`` recorded (one singular-fit message) and lme4's percentile CI.
    """
    m = gmm(
        "Reaction ~ Days + (Days|Subject)",
        load_dataset("lme4", "sleepstudy"),
        REML=True,
    )

    def fixef_fun(x):
        return {n: float(v) for n, v in zip(x.column_names, x._beta)}

    b = m.bootMer(fixef_fun, nsim=20, seed=101, use_u=False)
    assert b.t.shape == (20, 2)
    assert b.nfail == 0 and b.fail_msgs is None
    singular = "boundary (singular) fit: see help('isSingular')"
    assert b.all_msgs == {
        "factory-message": {singular: 1},
        "factory-warning": {},
        "factory-error": {},
    }
    ci = b.confint(type="perc")
    np.testing.assert_allclose(
        ci.filter(pl.col("parameter") == "(Intercept)").row(0)[1:],
        [243.552942479216, 260.474381762565],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        ci.filter(pl.col("parameter") == "Days").row(0)[1:],
        [7.41510477042856, 11.92888251008135],
        atol=1e-4,
    )


def test_bootMer_is_seed_reproducible():
    """Same seed ⇒ identical bootstrap draws. The simulated *responses* are
    bit-identical (the RNG is the bit-exact MT); the refit statistics agree to
    the BLAS cross-fit floor (~1e-12 — refits go through CHOLMOD/BLAS, whose
    reductions aren't bit-stable across separate fits)."""
    m = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"))
    s1 = m.simulate(nsim=15, seed=99).to_numpy()
    s2 = m.simulate(nsim=15, seed=99).to_numpy()
    np.testing.assert_array_equal(s1, s2)

    def f(x):
        return [float(x._beta[0])]

    a = m.bootMer(f, nsim=15, seed=99)
    b = m.bootMer(f, nsim=15, seed=99)
    np.testing.assert_allclose(a.t, b.t, atol=1e-9)


def test_confint_wald_matches_lme4_dyestuff():
    """``confint(method="Wald")`` — β̂ ± z·SE; NaN rows for variance comps."""
    m = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"))
    ci = m.confint(method="Wald")
    row = ci.filter(pl.col("parameter") == "(Intercept)").row(0)
    np.testing.assert_allclose(row[1:], [1489.50921023, 1565.49078977], atol=1e-4)
    sig = ci.filter(pl.col("parameter") == ".sig01").row(0)
    assert np.isnan(sig[1]) and np.isnan(sig[2])


def test_confint_boot_matches_lme4_dyestuff():
    """``confint(method="boot", nsim=100, seed=42)`` matches lme4's
    bootstrap CIs (NLopt fit ⇒ simulate byte-exact). ``.sigma`` and the
    intercept pin tightly; ``.sig01``'s lower bound is a near-zero-variance
    boundary case (one replicate fits θ≈0) so only its upper bound is pinned.
    """
    m = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"))
    ci = m.confint(method="boot", nsim=100, seed=42, boot_type="perc")
    np.testing.assert_allclose(
        ci.filter(pl.col("parameter") == ".sigma").row(0)[1:],
        [31.0015422409, 66.2635695910],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        ci.filter(pl.col("parameter") == "(Intercept)").row(0)[1:],
        [1486.1377486083, 1565.6216518725],
        atol=1e-3,
    )
    assert ci.filter(pl.col("parameter") == ".sig01").row(0)[2] == pytest.approx(
        69.1179477023, abs=1e-2
    )


def test_confint_profile_matches_lme4_dyestuff():
    """``confint(method="profile")`` (the default) inverts the profile-ζ
    curve — the canonical Dyestuff CIs (Bates §1.5).
    """
    m = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"))
    ci = m.confint(method="profile")
    np.testing.assert_allclose(
        ci.filter(pl.col("parameter") == ".sigma").row(0)[1:],
        [38.2299848826, 67.6576962448],
        atol=1e-2,
    )
    np.testing.assert_allclose(
        ci.filter(pl.col("parameter") == "(Intercept)").row(0)[1:],
        [1486.4514999688, 1568.5484943681],
        atol=1e-2,
    )


def test_confint_parm_filter_and_unknown_method():
    """``parm=`` subsets rows (names or indices); a bad method raises."""
    m = gmm("Yield ~ 1 + (1|Batch)", load_dataset("lme4", "Dyestuff"))
    one = m.confint(method="Wald", parm=["(Intercept)"])
    assert one.height == 1 and one["parameter"][0] == "(Intercept)"
    with pytest.raises(ValueError, match="method must be"):
        m.confint(method="nope")


def test_confint_profile_glmm_unknown_scale_raises():
    """Profiling a GLMM whose family has a scale (Gamma) raises lme4's
    message."""
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(8), 6)
    y = rng.gamma(2.0, 2.0, size=48) + 0.1
    df = pl.DataFrame({"y": y, "x": rng.normal(size=48), "g": [f"g{i}" for i in g]})
    m = gmm("y ~ x + (1|g)", df, family=Gamma(link="log"))
    with pytest.raises(NotImplementedError, match="non-fixed scale parameters"):
        m.profile()
    with pytest.raises(NotImplementedError, match="non-fixed scale parameters"):
        m.confint(method="profile")


def test_confint_profile_glmm_scale_known_matches_lme4_cbpp():
    """cbpp's binomial ``(1|herd)`` fit, as proportions with the herd sizes
    as weights: the profile confidence intervals of the variance parameter
    and the fixed effects are lme4's ``confint(method="profile")``."""
    d = load_dataset("lme4", "cbpp")
    df = d.with_columns((pl.col("incidence") / pl.col("size")).alias("yp"))
    size = df["size"].to_numpy().astype(float)
    m = gmm("yp ~ period + (1|herd)", df, family=Binomial(), weights=size)
    ci = m.confint(method="profile")

    def row(p):
        return ci.filter(pl.col("parameter") == p).row(0)[1:]

    np.testing.assert_allclose(row(".sig01"), [0.3460704968, 1.0998887415], atol=1e-6)
    np.testing.assert_allclose(
        row("(Intercept)"), [-1.9011888852, -0.9477681542], atol=1e-6
    )
    np.testing.assert_allclose(
        row("period2"), [-1.6168537016, -0.4077095870], atol=1e-6
    )
    np.testing.assert_allclose(
        row("period4"), [-2.5008377491, -0.8006870282], atol=1e-6
    )


def test_glmer_salamander_crossed_re_binomial_matches_lme4():
    """Crossed-RE binomial — the canonical salamander mating model
    (the 'crossed REs' edge case + a binomial scenario).
    """
    m = gmm(
        "Mate ~ Cross + (1|Male) + (1|Female)",
        load_dataset("lme4", "salamander"),
        family=Binomial(),
    )
    assert m.n_groups == {"Male": 60, "Female": 60}
    assert m.npar == 6
    assert m.AIC == pytest.approx(430.55321272338, abs=1e-3)
    assert m.loglike == pytest.approx(-209.27660636169, abs=1e-3)
    assert m.deviance == pytest.approx(280.05266923684, abs=5e-2)  # residual dev
    np.testing.assert_allclose(
        [m.sd_re["Male"][0], m.sd_re["Female"][0]],
        [1.02031290360, 1.08368233431],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        m._beta,
        [1.0082303061708, -0.7020656417882, -2.9043009109890, -0.0178654949691],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        m._se_beta, [0.3937554830, 0.4614657936, 0.5607604607, 0.5431333131], atol=2e-3
    )


def test_glmer_random_slope_poisson_singular_matches_lme4():
    """Vector-bar (random-slope) Poisson GLMM ``(1+x|g)`` — exercises the
    correlated-RE Laplace path AND a singular fit (θ on the
    boundary, corr → −1). hea lands on lme4's singular fit to ~1e-7.
    """
    import polars as pl

    d = pl.read_csv("datasets/synthetic/seed_synth_vbar_poisson.csv")
    m = gmm("y ~ x + (1+x|g)", d, family=Poisson())
    np.testing.assert_allclose(
        m.theta, [0.13383940, -0.11718276, 3.4184318e-05], atol=1e-6
    )
    np.testing.assert_allclose(m._beta, [0.3396320812, 0.2940939975], atol=1e-6)
    assert m.AIC == pytest.approx(363.072516146, abs=1e-5)
    assert m.loglike == pytest.approx(-176.536258073, abs=1e-5)
    assert m.corr_re["g"][0, 1] == pytest.approx(-0.99999996, abs=1e-6)


def test_glmm_predicates_and_logLik_method():
    """GLMM predicate surface + the logLik() method (gmm-lmer-parity #17/#19)."""
    import polars as pl

    from hea import R

    d = pl.read_csv("datasets/synthetic/seed_synth_vbar_poisson.csv")
    m = gmm("y ~ x + (1+x|g)", d, family=Poisson())
    assert m.isGLMM() is True and m.isLMM() is False
    assert m.isREML() is False and m.isNLMM() is False
    assert m.isSingular() is True  # corr → −1 boundary
    assert m.logLik() == pytest.approx(m.loglike, abs=0)
    assert m.logLik() == pytest.approx(-0.5 * m.deviance_laplace, abs=0)
    assert m.deviance != pytest.approx(m.deviance_laplace, abs=1e-6)
    np.testing.assert_array_equal(R.getME(m, "theta"), m.theta)
    assert R.isGLMM(m) is True and R.isSingular(m) is True
    assert R.logLik(m) == pytest.approx(m.loglike, abs=0)


def test_lmer_sleepstudy_uncorrelated_bars_matches_lme4():
    """gaussian_no_corr — the ``||`` uncorrelated-slopes syntax expands to two
    independent scalar bars. With the NLopt-BOBYQA optimizer θ̂ matches lme4
    to the CHOLMOD floor (~1e-7).
    """
    m = gmm(
        "Reaction ~ Days + (Days || Subject)",
        load_dataset("lme4", "sleepstudy"),
        REML=True,
    )
    assert m.corr_re["Subject"] is None  # bars are independent (no correlation)
    np.testing.assert_allclose(m.theta, [0.97989652794932, 0.23423122533467], atol=1e-7)
    np.testing.assert_allclose(m._beta, [251.4051048485, 10.4672859596], atol=1e-6)
    assert m.sigma == pytest.approx(25.5652792016, abs=1e-6)
    assert m.REML_criterion == pytest.approx(1743.6692935815, abs=1e-6)


# ----------------------------------------------------------------------
# 8.12 / 8.13 — restart_edge + check.boundary (modular.R:688-740 / 879-907).
# ----------------------------------------------------------------------


def test_check_boundary_pins_near_zero_when_improving():
    """check.boundary sets a parameter within boundary.tol of its bound to
    the bound iff that lowers the deviance below opt$fval, then re-evaluates
    the deviance at the resulting par."""
    from hea.models.gmm import _check_boundary

    lower, upper = np.array([0.0]), np.array([np.inf])

    def devfun(p):  # minimised at 0
        return float(p[0] ** 2 + 1.0)

    opt = {"par": np.array([1e-7]), "fval": devfun(np.array([1e-7]))}
    out = _check_boundary(devfun, opt, lower, upper, 1e-5)
    assert out["par"][0] == 0.0
    assert out["fval"] == 1.0
    assert opt["par"][0] == 1e-7  # the given opt is left alone

    def devfun2(p):
        return float((p[0] - 1e-7) ** 2 + 2.0)

    out2 = _check_boundary(
        devfun2, {"par": np.array([1e-7]), "fval": 2.0}, lower, upper, 1e-5
    )
    assert out2["par"][0] == 1e-7
    assert out2["fval"] == 2.0


def test_restart_edge_restarts_only_on_negative_inward_gradient(monkeypatch):
    """optimizeLmer's restart_edge: when pp$theta ends on a bound with a
    negative one-sided inward difference, optwrap runs again from opt$par;
    with a positive one it does not."""
    import sys

    import hea.models.gmm  # noqa: F401

    G = sys.modules["hea.models.gmm"]

    starts = []

    def to_bound(fn, par, lower, upper, control):
        starts.append(np.array(par, dtype=float))
        x = np.array([0.0])
        return {"par": x, "fval": float(fn(x)), "conv": 0}

    monkeypatch.setitem(G._OPTIMIZERS, "to_bound", to_bound)

    def run(dev):
        last = {}

        def devfun(p):
            last["theta"] = np.array(p, dtype=float)
            return dev(last["theta"])

        starts.clear()
        G._optimize_lmer(
            devfun,
            np.array([1.0]),
            np.array([0.0]),
            np.array([np.inf]),
            optimizer="to_bound",
            restart_edge=True,
            boundary_tol=0.0,
            verbose=0,
            control={},
            calc_derivs=False,
            force_calc_derivs=False,
            use_last_params=False,
            last_theta=lambda: last["theta"],
        )
        return [float(s[0]) for s in starts]

    assert run(lambda p: float(1.0 - p[0])) == [1.0, 0.0]
    assert run(lambda p: float((p[0] + 1.0) ** 2)) == [1.0]


def test_gmm_restart_edge_rejected_for_glmer():
    """restart_edge=True is unsupported for glmer (matches lme4 modular.R:869)."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _poisson_re_df()
    with pytest.raises(NotImplementedError, match="restart_edge"):
        gmm("y ~ x + (1|g)", df, family=Poisson(), control={"restart_edge": True})
    m = gmm("y ~ x + (1|g)", df, family=Poisson())
    assert m.theta.shape == (1,)


# ----------------------------------------------------------------------
# 8.9 — devFunOnly=True returns a callable _DevFunHandle (lmer.R:46/151/175).
# ----------------------------------------------------------------------


def _poisson_re_df(seed=0):
    rng = np.random.default_rng(seed)
    ng, npg = 8, 10
    g = np.repeat(np.arange(ng), npg)
    b = rng.normal(0, 0.6, ng)
    x = rng.normal(size=ng * npg)
    y = rng.poisson(np.exp(0.3 + 0.5 * x + b[g])).astype(float)
    return pl.DataFrame({"y": y, "x": x, "g": g.astype(str)})


def test_gmm_devfunonly_glmer_stage1_handle():
    """glmer(devFunOnly=True): a callable [θ, β] handle reproducing the Laplace
    deviance at the fitted optimum."""
    from hea.family import Poisson
    from hea.models.gmm import _DevFunHandle, gmm

    df = _poisson_re_df()
    m = gmm("y ~ x + (1|g)", df, family=Poisson(), nAGQ=1)
    h = gmm("y ~ x + (1|g)", df, family=Poisson(), nAGQ=1, devFunOnly=True)
    assert isinstance(h.devfun, _DevFunHandle)
    assert h.devfun.par_names == ["theta1", "(Intercept)", "x"]
    assert h.devfun.lower.shape == (3,) and h.devfun.upper.shape == (3,)
    assert h.devfun.lower[0] == 0.0  # θ variance bound ≥ 0
    assert np.isinf(h.devfun.lower[1])  # β unbounded
    par = np.concatenate([m.theta, m._beta])
    np.testing.assert_allclose(h.devfun(par), m.deviance_laplace, atol=1e-9, rtol=1e-9)


def test_gmm_devfunonly_glmer_nagq0_theta_only():
    """nAGQ=0 → θ-only Stage-0 closure (lmer.R:151)."""
    from hea.models.gmm import gmm

    df = _poisson_re_df()
    m = gmm("y ~ x + (1|g)", df, family=Poisson(), nAGQ=0)
    h = gmm("y ~ x + (1|g)", df, family=Poisson(), nAGQ=0, devFunOnly=True)
    assert h.devfun.par_names == ["theta1"]
    np.testing.assert_allclose(
        h.devfun(m.theta), m.deviance_laplace, atol=1e-9, rtol=1e-9
    )


def test_gmm_devfunonly_lmer_profiled_deviance():
    """lmer(devFunOnly=True) → the profiled REML deviance closure over θ."""
    from hea.models.gmm import gmm

    rng = np.random.default_rng(1)
    ng, npg = 8, 10
    g = np.repeat(np.arange(ng), npg)
    b = rng.normal(0, 0.6, ng)
    x = rng.normal(size=ng * npg)
    y = 0.3 + 0.5 * x + b[g] + rng.normal(0, 0.4, ng * npg)
    df = pl.DataFrame({"y": y, "x": x, "g": g.astype(str)})
    m = gmm("y ~ x + (1|g)", df)
    h = gmm("y ~ x + (1|g)", df, devFunOnly=True)
    assert h.devfun.par_names == ["theta1"]
    assert h.devfun.lower[0] == 0.0
    np.testing.assert_allclose(
        h.devfun(m.theta), m._optim["fval"], atol=1e-9, rtol=1e-9
    )


def test_glmer_control_defaults_match_lme4():
    """No user override → defaults exactly match ``glmerControl()``."""
    from hea.models.gmm import _normalize_glmer_control

    out = _normalize_glmer_control(None)
    # lme4's glmer default optimizer chain (lmerControl.R:177): bobyqa for
    # Stage 0, Nelder_Mead for Stage 1 — both ported.
    assert out["optimizer"] == ["bobyqa", "Nelder_Mead"]
    assert out["tolPwrss"] == 1e-7
    assert out["calc.derivs"] is None
    assert out["nAGQ0initStep"] is True
    assert out["use.last.params"] is False
    assert out["optCtrl"] == {}
    assert out["restart_edge"] is False
    assert out["boundary.tol"] == 1e-5
    assert out["compDev"] is True
    # Keys added for full glmerControl() surface parity (merControl
    # signature, lmerControl.R:65-185).
    assert out["sparseX"] is False
    assert out["standardize.X"] is False
    assert out["autoscale"] is None
    assert out["check.nobs.vs.rankZ"] == "ignore"
    assert out["check.conv.nobsmax"] == 1e4
    assert out["check.conv.nparmax"] == 20


def test_glmer_control_merges_user_overrides():
    """User-supplied keys overlay the defaults; unspecified keys keep theirs."""
    from hea.models.gmm import _normalize_glmer_control

    out = _normalize_glmer_control({"tolPwrss": 1e-9, "calc.derivs": False})
    assert out["tolPwrss"] == 1e-9
    assert out["calc.derivs"] is False
    assert out["nAGQ0initStep"] is True


def test_glmer_control_rejects_unknown_keys():
    """Typos / R-only keys raise with the list of accepted keys."""
    from hea.models.gmm import _normalize_glmer_control

    with pytest.raises(ValueError, match="unknown control keys"):
        _normalize_glmer_control({"speed": 9000})


def test_glmer_control_optimizer_chain():
    """lme4's glmer optimizer is ``c(stage0, stage1)`` with each entry in
    {bobyqa, Nelder_Mead} (both ported). A scalar replicates to both stages
    (lmerControl.R:109-112). Genuinely unported optimizers (nloptwrap /
    optimx / L-BFGS-B) raise ``NotImplementedError``."""
    from hea.models.gmm import _normalize_glmer_control

    assert _normalize_glmer_control({"optimizer": "bobyqa"})["optimizer"] == [
        "bobyqa",
        "bobyqa",
    ]
    assert _normalize_glmer_control({"optimizer": "Nelder_Mead"})["optimizer"] == [
        "Nelder_Mead",
        "Nelder_Mead",
    ]
    assert _normalize_glmer_control({"optimizer": ["bobyqa", "Nelder_Mead"]})[
        "optimizer"
    ] == ["bobyqa", "Nelder_Mead"]
    for opt in ("nloptwrap", "optimx", "L-BFGS-B"):
        with pytest.raises(NotImplementedError, match="optimizer"):
            _normalize_glmer_control({"optimizer": opt})


def test_glmer_optimizer_dispatch_per_stage():
    """Full per-stage dispatch — ``optimizer=c(stage0, stage1)`` actually
    routes each stage to the named ported optimizer. The default chain
    reproduces the no-control fit byte-for-byte; the other ported combos
    minimise the same Laplace objective, and ``optinfo$optimizer`` names the
    last stage's optimizer, the one optwrap returned last."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    base = gmm("y ~ x + (1|g)", df, family=Poisson())
    explicit = gmm(
        "y ~ x + (1|g)",
        df,
        family=Poisson(),
        control={"optimizer": ["bobyqa", "Nelder_Mead"]},
    )
    np.testing.assert_array_equal(base.theta, explicit.theta)
    assert base.optinfo["optimizer"] == "Nelder_Mead"

    for chain in (
        ["Nelder_Mead", "Nelder_Mead"],
        ["bobyqa", "bobyqa"],
        ["Nelder_Mead", "bobyqa"],
    ):
        m = gmm("y ~ x + (1|g)", df, family=Poisson(), control={"optimizer": chain})
        assert m.optinfo["optimizer"] == chain[1]
        assert m.deviance_laplace == pytest.approx(base.deviance_laplace, abs=1e-4)


def test_lme4_nelder_mead_reads_control_as_r_does(monkeypatch):
    """lme4's Nelder_Mead passes maxfun, FtolAbs, FtolRel and MinfMax to its
    C++ optimizer but not XtolRel, which stays at the C++ default 1e-7."""
    import sys

    import hea.models.gmm  # noqa: F401

    G = sys.modules["hea.models.gmm"]

    seen = {}
    real = G.NelderMead

    class Recording(real):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(G, "NelderMead", Recording)
    out = G._lme4_nelder_mead(
        lambda p: float(np.sum((p - 1.0) ** 2)),
        np.array([0.5, 0.5]),
        control={"maxfun": 5000, "FtolAbs": 1e-9, "XtolRel": 1e-10},
    )
    assert seen["maxeval"] == 5000
    assert seen["ftol_abs"] == 1e-9
    assert "xtol_rel" not in seen
    assert out["control"]["XtolRel"] == 1e-10


def test_glmer_optctrl_unknown_key_warns_per_stage():
    """An optCtrl name neither optimizer knows: minqa's bobyqa (stage 0) and
    lme4's Nelder_Mead (stage 1) each warn "unused control arguments
    ignored"; optinfo$warnings keeps stage 1's."""
    import warnings

    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    base = gmm("y ~ x + (1|g)", df, family=Poisson())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = gmm(
            "y ~ x + (1|g)", df, family=Poisson(), control={"optCtrl": {"bogus": 1}}
        )
    msgs = [str(w.message) for w in caught]
    assert msgs == ["unused control arguments ignored"] * 2
    assert m.optinfo["warnings"] == ["unused control arguments ignored"]
    np.testing.assert_array_equal(m.theta, base.theta)


def test_glmer_control_optCtrl_routes_per_optimizer():
    """One optCtrl list goes to both stages: Nelder_Mead (stage 0) warns
    about ``rhoend``, bobyqa (stage 1) takes it, with optwrap's ``rhobeg``
    and ``iprint`` added — R's ``optinfo$control`` is
    ``list(rhoend = 1e-9, rhobeg = 2e-4, iprint = 0L)``."""
    import warnings

    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = gmm(
            "y ~ x + (1|g)",
            df,
            family=Poisson(),
            control={
                "optimizer": ["Nelder_Mead", "bobyqa"],
                "optCtrl": {"rhoend": 1e-9},
            },
        )
    assert [str(w.message) for w in caught] == ["unused control arguments ignored"]
    assert m.optinfo["optimizer"] == "bobyqa"
    assert m.optinfo["control"] == {"rhoend": 1e-9, "rhobeg": 2e-4, "iprint": 0}
    assert m.optinfo["warnings"] == []


def test_glmer_optCtrl_bobyqa_tuning_runs_end_to_end():
    """Selecting bobyqa AND tuning its ``rhoend`` via ``optCtrl`` fits
    (the knob is wired, not just accepted)."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm(
        "y ~ x + (1|g)",
        df,
        family=Poisson(),
        control={"optimizer": ["bobyqa", "bobyqa"], "optCtrl": {"rhoend": 1e-9}},
    )
    assert m.optinfo["optimizer"] == "bobyqa"
    assert m.optinfo["control"]["rhoend"] == 1e-9
    assert np.isfinite(m.deviance_laplace)


def test_glmer_calc_derivs_null_resolves_to_smart_rule():
    """calc.derivs=None (lme4's default) resolves via the nobsmax/nparmax
    smart rule (lmer.R:51-53). A small fit → True → identical to explicit
    True; squeezing nparmax below the (θ, β) count flips it off → identical
    to explicit False (RX-based vcov). This makes those keys functional."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m_null = gmm("y ~ x + (1|g)", df, family=Poisson())
    m_true = gmm("y ~ x + (1|g)", df, family=Poisson(), control={"calc.derivs": True})
    np.testing.assert_array_equal(m_null._se_beta, m_true._se_beta)
    m_off = gmm(
        "y ~ x + (1|g)", df, family=Poisson(), control={"check.conv.nparmax": 1}
    )
    m_false = gmm("y ~ x + (1|g)", df, family=Poisson(), control={"calc.derivs": False})
    np.testing.assert_array_equal(m_off._se_beta, m_false._se_beta)
    assert np.all(np.isfinite(m_off._se_beta))


def test_gmm_devFunOnly_returns_callable_handle():
    """``devFunOnly=True`` returns an unfitted instance carrying a callable
    ``_DevFunHandle`` (8.9) — no longer raises."""
    from hea.family import Poisson
    from hea.models.gmm import _DevFunHandle, gmm

    df = _synthetic_poisson_grouped(seed=2026)
    h = gmm("y ~ x + (1|g)", df, family=Poisson(), devFunOnly=True)
    assert isinstance(h.devfun, _DevFunHandle)
    val = h.devfun(np.concatenate([np.array([0.5]), np.zeros(2)]))
    assert np.isfinite(val)


def test_gmm_offset_arg_adds_to_formula_offset():
    """``offset=`` is summed with any ``offset(...)`` in the formula. We
    check the Poisson identity: ``glmer(y ~ x + (1|g), offset=v)`` matches
    ``glmer(y ~ x + offset(v) + (1|g))`` to converged-fit precision."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    rng = np.random.default_rng(2026)
    v = rng.normal(0.0, 0.1, size=df.height)
    df_with = df.with_columns(pl.Series("v", v))

    m_arg = gmm("y ~ x + (1|g)", df_with, family=Poisson(), offset=v)
    m_fml = gmm("y ~ x + offset(v) + (1|g)", df_with, family=Poisson())

    np.testing.assert_allclose(m_arg.theta, m_fml.theta, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(
        m_arg.bhat.to_numpy().ravel(),
        m_fml.bhat.to_numpy().ravel(),
        atol=1e-9,
        rtol=1e-9,
    )


def test_gmm_offset_arg_length_mismatch_errors():
    """Wrong-length offset= raises before fitting."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    with pytest.raises(
        ValueError, match=r"variable lengths differ \(found for '\(offset\)'\)"
    ):
        gmm("y ~ x + (1|g)", df, family=Poisson(), offset=np.zeros(df.height + 1))


def test_gmm_subset_bool_mask_matches_pre_filter():
    """``subset=mask`` ≡ caller pre-filtering. Bit-identical fit."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    mask = np.arange(df.height) >= 10  # drop the first 10 rows
    m_arg = gmm("y ~ x + (1|g)", df, family=Poisson(), subset=mask)
    m_pre = gmm("y ~ x + (1|g)", df.filter(pl.Series(mask)), family=Poisson())
    np.testing.assert_allclose(m_arg.theta, m_pre.theta, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        m_arg.bhat.to_numpy().ravel(),
        m_pre.bhat.to_numpy().ravel(),
        atol=1e-12,
        rtol=1e-12,
    )


def test_glmer_cbind_response_is_the_proportion_with_trials_as_weights():
    """``cbind(successes, failures)`` fits as lme4's ``binomial()$initialize``
    makes it: the proportion, weighted by the trials, with ``n`` in the AIC;
    simulate returns (successes, failures) rows, which refit takes back."""
    from hea import data as hea_data
    from hea.family import Binomial, Poisson
    from hea.models.gmm import gmm
    from hea.R.model_generics import refit

    cb = hea_data("cbpp")
    f = "cbind(incidence, size - incidence) ~ period + (1 | herd)"
    m = gmm(f, cb, family=Binomial())
    size = cb["size"].to_numpy().astype(float)
    m_prop = gmm(
        "incidence / size ~ period + (1 | herd)", cb, family=Binomial(), weights=size
    )
    np.testing.assert_array_equal(m.theta, m_prop.theta)
    np.testing.assert_array_equal(m._beta, m_prop._beta)
    np.testing.assert_array_equal(m.prior_weights, size)
    assert m.AIC == m_prop.AIC
    assert "Formula: cbind(incidence, size - incidence) ~ period + (1 | herd)" in (
        repr(m)
    )
    s = m.simulate(nsim=2, seed=101)
    assert s.dtypes == [pl.Array(pl.Float64, 2)] * 2
    counts = s["sim_1"].to_numpy()
    np.testing.assert_array_equal(counts.sum(axis=1), size)
    r = refit(m, s[:, :1])
    assert np.all(np.isfinite(r._beta)) and r.prior_weights.tolist() == size.tolist()
    with pytest.raises(ValueError, match="can't handle matrix-valued responses"):
        gmm(f, cb, family=Poisson())


def test_glmer_factor_response_simulates_its_levels():
    """A factor response simulates as a factor of its levels (lme4's
    ``binomial_simfun``), which refit takes back as level codes."""
    from hea.family import Binomial
    from hea.models.gmm import gmm
    from hea.R.model_generics import refit

    df = _synthetic_poisson_grouped(seed=2026)
    yf = np.where(df["y"].to_numpy() > 1, "yes", "no")
    d = df.with_columns(pl.Series("yf", yf, dtype=pl.Enum(["no", "yes"])))
    m = gmm("yf ~ x + (1|g)", d, family=Binomial())
    s = m.simulate(nsim=2, seed=3)
    assert s.dtypes == [pl.Enum(["no", "yes"])] * 2
    codes = (s["sim_1"] == "yes").cast(pl.Float64).to_numpy()
    np.testing.assert_array_equal(refit(m, s["sim_1"])._beta, refit(m, codes)._beta)


def test_gmm_weights_follow_the_rows_na_action_drops():
    """``weights=`` and ``offset=`` are model-frame variables: the rows
    na.omit drops leave them too, and an NA in them drops the row."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    w = np.linspace(0.5, 2.0, df.height)
    x = df["x"].to_numpy().copy()
    x[3] = np.nan
    w_na = w.copy()
    w_na[7] = np.nan
    keep = np.ones(df.height, dtype=bool)
    keep[[3, 7]] = False
    m_na = gmm(
        "y ~ x + (1|g)",
        df.with_columns(pl.Series("x", x)),
        family=Poisson(),
        weights=w_na,
    )
    m_pre = gmm(
        "y ~ x + (1|g)", df.filter(pl.Series(keep)), family=Poisson(), weights=w[keep]
    )
    np.testing.assert_array_equal(m_na.theta, m_pre.theta)
    np.testing.assert_array_equal(m_na._beta, m_pre._beta)


def test_gmm_subset_positive_int_indices_keep():
    """Non-negative 0-based indices keep the specified rows.
    R's ``subset = 1:50`` (1-based) becomes ``range(50)`` here."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    idx_keep = np.arange(50)
    m_arg = gmm("y ~ x + (1|g)", df, family=Poisson(), subset=idx_keep)
    m_pre = gmm("y ~ x + (1|g)", df.head(50), family=Poisson())
    np.testing.assert_allclose(m_arg.theta, m_pre.theta, atol=1e-12, rtol=1e-12)


def test_gmm_subset_negative_int_indices_drop():
    """Negative indices drop the rows they reference (Python convention:
    -1 is the last row). R's ``subset = -(1:5)`` (drop rows 1..5 1-based)
    is expressed here as ``np.arange(5)`` of POSITIVE values then negated
    via the rule ``-(n - k)``; simplest is to enumerate the rows to drop
    in Python 0-based form."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    n = df.height
    idx_drop = -np.arange(n, n - 5, -1)
    m_arg = gmm("y ~ x + (1|g)", df, family=Poisson(), subset=idx_drop)
    m_pre = gmm("y ~ x + (1|g)", df.tail(df.height - 5), family=Poisson())
    np.testing.assert_allclose(m_arg.theta, m_pre.theta, atol=1e-12, rtol=1e-12)


def test_gmm_na_action_omit_default_drops_silently():
    """Default ``na_action='na.omit'`` drops rows with any NA in referenced
    columns and proceeds (mirrors R's ``na.omit`` model-frame default)."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    x_arr = df["x"].to_numpy().astype(float)
    x_arr[:3] = np.nan
    df_na = df.with_columns(pl.Series("x", x_arr))

    m_na = gmm("y ~ x + (1|g)", df_na, family=Poisson())
    m_ref = gmm("y ~ x + (1|g)", df.tail(df.height - 3), family=Poisson())
    np.testing.assert_allclose(m_na.theta, m_ref.theta, atol=1e-12, rtol=1e-12)


def test_gmm_na_action_fail_raises_on_na():
    """``na_action='na.fail'`` errors if any referenced-column row has NA."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    x_arr = df["x"].to_numpy().astype(float)
    x_arr[0] = np.nan
    df_na = df.with_columns(pl.Series("x", x_arr))

    with pytest.raises(ValueError, match=r"missing values in object"):
        gmm("y ~ x + (1|g)", df_na, family=Poisson(), na_action="na.fail")


def test_gmm_na_action_pass_raises_not_implemented():
    """``na_action='na.pass'`` is not implemented (it would carry NA rows
    through PIRLS); ``'na.exclude'`` IS implemented now (pads fitted/residuals
    back) and fits cleanly when there are no missing rows."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    with pytest.raises(NotImplementedError, match=r"na.pass"):
        gmm("y ~ x + (1|g)", df, family=Poisson(), na_action="na.pass")
    m = gmm("y ~ x + (1|g)", df, family=Poisson(), na_action="na.exclude")
    assert m.n == df.height  # no NA rows → fits normally


def test_glmer_summary_prints_signif_codes_legend(capsys):
    """GLMM ``summary()`` appends R's ``Signif. codes:`` legend with the
    five-band thresholds. Match lme4's ``printCoefmat`` output."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=Poisson())
    m.summary()
    out = capsys.readouterr().out
    assert "---" in out
    assert "Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1" in out, out
    assert "Pr(>|z|)" in out


def _three_level_glmm_df(seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_groups, n_per = 8, 10
    g = np.repeat(np.arange(n_groups), n_per)
    x = np.tile(np.array(["a", "b", "c"]), n_groups * n_per // 3 + 1)[
        : n_groups * n_per
    ]
    u = rng.normal(0, 0.3, n_groups)[g]
    beta = {"a": 1.0, "b": 1.5, "c": 2.0}
    eta = np.array([beta[xi] for xi in x]) + u
    y = rng.poisson(np.exp(eta))
    return pl.DataFrame({"y": y, "x": x, "g": g})


def test_gmm_contrasts_arg_switches_to_contr_sum():
    """contrasts={'x': 'contr.sum'} replaces the default contr.treatment
    coding on factor x. Column names switch from ``xb, xc`` (treatment,
    drop first level) to ``x1, x2`` (sum-to-zero, drop last level)."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _three_level_glmm_df()
    m_def = gmm("y ~ x + (1|g)", df, family=Poisson())
    m_sum = gmm("y ~ x + (1|g)", df, family=Poisson(), contrasts={"x": "contr.sum"})
    assert m_def.column_names == ["(Intercept)", "xb", "xc"]
    assert m_sum.column_names == ["(Intercept)", "x1", "x2"]


def test_gmm_contrasts_arg_helmert():
    """contrasts={'x': 'contr.helmert'} → contrast columns x1, x2."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _three_level_glmm_df()
    m = gmm("y ~ x + (1|g)", df, family=Poisson(), contrasts={"x": "contr.helmert"})
    assert m.column_names == ["(Intercept)", "x1", "x2"]


def test_gmm_contrasts_arg_rejects_unknown_name():
    """Unknown contrast names raise with a clear message listing the
    supported set (mirrors R's ``no contrasts function 'contr.foo'``)."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _three_level_glmm_df()
    with pytest.raises(ValueError, match=r"contrasts\['x'\]"):
        gmm("y ~ x + (1|g)", df, family=Poisson(), contrasts={"x": "contr.bogus"})


def test_gmm_contrasts_arg_rejects_non_string_value():
    """Numeric matrices and function references aren't yet supported."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _three_level_glmm_df()
    with pytest.raises(ValueError, match=r"only string names"):
        gmm("y ~ x + (1|g)", df, family=Poisson(), contrasts={"x": np.eye(3)})


def test_gmm_contrasts_arg_loses_to_inline_C():
    """In-formula ``C(x, contr.sum)`` overrides ``contrasts={x: contr.treatment}``
    (matches R: per-term ``C(...)`` always wins). Column names reflect C()."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _three_level_glmm_df()
    m = gmm(
        "y ~ C(x, contr.sum) + (1|g)",
        df,
        family=Poisson(),
        contrasts={"x": "contr.treatment"},
    )
    assert any(c.endswith("1") for c in m.column_names), m.column_names
    assert any(c.endswith("2") for c in m.column_names), m.column_names


def test_gmm_contrasts_arg_unrelated_column_unaffected():
    """A contrasts entry for a non-existent column is silently ignored,
    matching R's behavior. The fit proceeds as if no override was given."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _three_level_glmm_df()
    m_def = gmm("y ~ x + (1|g)", df, family=Poisson())
    m_nop = gmm(
        "y ~ x + (1|g)", df, family=Poisson(), contrasts={"not_a_column": "contr.sum"}
    )
    np.testing.assert_allclose(m_def.theta, m_nop.theta, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        m_def.bhat.to_numpy().ravel(),
        m_nop.bhat.to_numpy().ravel(),
        atol=1e-12,
        rtol=1e-12,
    )


# ----------------------------------------------------------------------
# 8.14 — convergence diagnostics. Currently only the singular-fit check
# (``check.conv.singular``, lme4 checkConv.R:32-48) fires; gradient and
# Hessian checks are deferred to 8.14b/c.
# ----------------------------------------------------------------------


def test_gmm_optinfo_singular_check_fires_at_boundary(capsys):
    """When a variance component shrinks to its lower bound (θ ≈ 0),
    checkConv emits lme4's singular message (a message, to stderr) and
    returns it as ``optinfo$conv$lme4``, with no code."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    rng = np.random.default_rng(1)
    n_groups, n_per = 3, 100
    g = np.repeat(np.arange(n_groups), n_per)
    y = rng.poisson(2.0, size=n_groups * n_per)
    df = pl.DataFrame({"y": y, "g": g})

    m = gmm("y ~ 1 + (1|g)", df, family=Poisson())
    assert m.isSingular()
    assert m.theta[0] < 1e-4
    wstr = "boundary (singular) fit: see help('isSingular')"
    assert m.optinfo["conv"]["lme4"] == {"messages": [wstr]}
    assert capsys.readouterr().err == wstr + "\n"


def test_gmm_optinfo_singular_check_silent_for_normal_fit():
    """A well-identified RE: checkConv returns its empty list."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=Poisson())
    assert not m.isSingular()
    assert m.optinfo["conv"]["lme4"] == {}


def test_gmm_summary_prints_singular_warning(capsys):
    """The singular message is appended to summary() output (mirrors R's
    ``print.summary.merMod`` convergence block)."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    rng = np.random.default_rng(1)
    n_groups, n_per = 3, 100
    g = np.repeat(np.arange(n_groups), n_per)
    y = rng.poisson(2.0, size=n_groups * n_per)
    df = pl.DataFrame({"y": y, "g": g})

    m = gmm("y ~ 1 + (1|g)", df, family=Poisson())
    m.summary()
    out = capsys.readouterr().out
    assert "boundary (singular) fit" in out
    assert "see help('isSingular')" in out


def test_gmm_summary_omits_convergence_block_when_clean(capsys):
    """A clean fit has no convergence block in summary()."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=Poisson())
    m.summary()
    out = capsys.readouterr().out
    assert "boundary" not in out
    assert "isSingular" not in out
    assert "failed to converge" not in out


def test_gmm_checkconv_gradient_diagnostic(capsys):
    """The scaled-gradient convergence check (lme4 checkConv): a clean fit
    gets checkConv's empty list and carries its (θ, β) derivatives; an
    under-converged fit (Nelder-Mead stopped at maxfun = 40) gets R's code,
    message and warnings — the values R gives for the same data — and
    summary() ends with .prt.warn's block; action="ignore" skips the
    check."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)

    clean = gmm("y ~ x + (1|g)", df, family=Poisson())
    assert clean.optinfo["conv"]["lme4"] == {}
    assert clean.optinfo["derivs"] is not None
    assert clean.optinfo["derivs"]["gradient"].shape == (3,)  # θ + (intercept, x)

    grad_msg = (
        "Model failed to converge with max|grad| = 0.0286541 (tol = 0.002, "
        "component 1)\n  See ?lme4::convergence and ?lme4::troubleshooting."
    )
    with pytest.warns(UserWarning) as caught:
        under = gmm(
            "y ~ x + (1|g)",
            df,
            family=Poisson(),
            control={
                "optimizer": ["Nelder_Mead", "Nelder_Mead"],
                "optCtrl": {"XtolRel": 5e-2, "FtolAbs": 5e-2, "maxfun": 40},
            },
        )
    assert [str(w.message) for w in caught] == [
        "failure to converge in 40 evaluations",
        "convergence code 4 from Nelder_Mead: failure to converge in 40 evaluations",
        grad_msg,
    ]
    assert under.optinfo["conv"] == {
        "opt": 4,
        "lme4": {"code": -1, "messages": grad_msg},
    }
    assert under.optinfo["feval"] == 41
    assert under.optinfo["warnings"] == ["failure to converge in 40 evaluations"]
    under.summary()
    tail = capsys.readouterr().out.split("\n")[-6:]
    assert tail == [
        (
            "optimizer (Nelder_Mead) convergence code: 4 (failure to converge "
            "in 40 evaluations)"
        ),
        *grad_msg.split("\n"),
        "failure to converge in 40 evaluations",
        "",
        "",
    ]
    assert repr(under).split("\n")[-1] == (
        "optimizer (Nelder_Mead) convergence code: 4 (failure to converge in 40 "
        "evaluations) ; 1 optimizer warnings; 1 lme4 warnings "
    )

    with pytest.warns(UserWarning) as caught:
        ignored = gmm(
            "y ~ x + (1|g)",
            df,
            family=Poisson(),
            control={
                "optimizer": ["Nelder_Mead", "Nelder_Mead"],
                "optCtrl": {"XtolRel": 5e-2, "FtolAbs": 5e-2, "maxfun": 40},
                "check.conv.grad": {"action": "ignore", "tol": 2e-3, "relTol": None},
            },
        )
    assert [str(w.message) for w in caught] == [
        "failure to converge in 40 evaluations",
        "convergence code 4 from Nelder_Mead: failure to converge in 40 evaluations",
    ]
    assert ignored.optinfo["conv"]["lme4"] == {}


def test_lmer_summary_omits_signif_codes_legend(capsys):
    """LMM ``summary()`` skips both the p-value column AND the legend —
    lme4's deliberate choice (see ``?lme4::pvalues``)."""
    from hea.models.gmm import gmm

    rng = np.random.default_rng(2026)
    n = 60
    g = np.repeat(np.arange(10), 6)
    x = rng.normal(size=n)
    u = rng.normal(scale=0.5, size=10)[g]
    y = 1.0 + 2.0 * x + u + rng.normal(scale=0.3, size=n)
    df = pl.DataFrame({"y": y, "x": x, "g": g})
    m = gmm("y ~ x + (1|g)", df)
    m.summary()
    out = capsys.readouterr().out
    assert "Signif. codes" not in out
    assert "Pr(>|t|)" not in out
    assert "Pr(>|z|)" not in out
    assert "t value" in out


def test_gmm_subset_and_na_action_compose():
    """subset= filters first, then na_action policy applies to the result.
    Verifies the order of operations matches R's model.frame semantics."""
    from hea.family import Poisson
    from hea.models.gmm import gmm

    df = _synthetic_poisson_grouped(seed=2026)
    x_arr = df["x"].to_numpy().astype(float)
    x_arr[0] = np.nan
    df_na = df.with_columns(pl.Series("x", x_arr))

    mask = np.arange(df_na.height) >= 5
    m = gmm("y ~ x + (1|g)", df_na, family=Poisson(), subset=mask, na_action="na.fail")
    m_ref = gmm("y ~ x + (1|g)", df_na.filter(pl.Series(mask)), family=Poisson())
    np.testing.assert_allclose(m.theta, m_ref.theta, atol=1e-12, rtol=1e-12)


# ----------------------------------------------------------------------
# Canonical Bates lme4 example — fm10: Contraception / Binomial GLMM.
# Reference: Bates (2010), Doug, *lme4: Mixed-effects modeling with R*,
# §6.1 "Contraception data" and Bates et al. (2015), §7.2.
# ----------------------------------------------------------------------


def test_glmer_bates_fm10_contraception_matches_lme4():
    """Match against lme4's default-optimizer Contraception fit::
    This is the canonical Bates-book Binomial GLMM. The fit exercises
    """
    from hea import data
    from hea.family import Binomial
    from hea.models.gmm import gmm
    from hea.R import factor

    contra = data("Contraception").mutate(
        factor("woman"),
        factor("district"),
        factor("use"),
        factor("urban"),
        factor("livch"),
    )
    m = gmm(
        "use ~ poly(age, 2) + urban + livch + (1 | district)",
        data=contra,
        family=Binomial(),
    )

    expected_theta = np.array([0.4752182965556530636064])
    expected_beta = np.array(
        [
            -1.4054610916905971862434,  # (Intercept)
            -5.7989161998034255418588,  # poly(age, 2)1
            -16.3208156149048733141171,  # poly(age, 2)2
            0.6972532152912117586752,  # urbanY
            0.8150193869553590264587,  # livch1
            0.9164624465544630727010,  # livch2
            0.9150483869729737484988,  # livch3+
        ]
    )
    expected_dev_laplace = 2372.728706535781839193
    expected_dev_resid = 2289.732405042512255022

    expected_se_for_beta = np.array(
        [
            0.1522134608573170178047,
            3.2936286686357942876668,
            2.6142087304558478955130,
            0.1208624239243845793768,
            0.1632291674042204154826,
            0.1864493856133159488397,
            0.1875238509232133865545,
        ]
    )
    np.testing.assert_allclose(m.theta, expected_theta, atol=1e-5, rtol=1e-5)
    beta_se_rel = (
        np.abs(m.bhat.to_numpy().ravel() - expected_beta) / expected_se_for_beta
    )
    assert beta_se_rel.max() < 1e-4, f"|Δβ̂|/SE = {beta_se_rel}"
    assert m.deviance_laplace == pytest.approx(expected_dev_laplace, rel=1e-9)
    assert m.deviance == pytest.approx(expected_dev_resid, rel=1e-6)
    assert m.column_names == [
        "(Intercept)",
        "poly(age, 2)1",
        "poly(age, 2)2",
        "urbanY",
        "livch1",
        "livch2",
        "livch3+",
    ]
    assert m.AIC == pytest.approx(2388.728706535781839193, rel=1e-9)
    assert m.BIC == pytest.approx(2433.267471943887812813, rel=1e-9)
    assert m.loglike == pytest.approx(-1186.364353267890919597, rel=1e-9)
    pearson_scaled = m.residuals_of("pearson") / m.sigma
    expected_qs = np.array(
        [
            -1.8437896503140969173273,
            -0.7591760654724690748907,
            -0.4639986075136982579536,
            0.9493036503091371036689,
            3.0714595860118607539846,
        ]
    )
    np.testing.assert_allclose(
        np.quantile(pearson_scaled, [0, 0.25, 0.5, 0.75, 1]),
        expected_qs,
        atol=1e-5,
        rtol=1e-5,
    )
    expected_se = np.array(
        [
            0.1522134608573170178047,
            3.2936286686357942876668,
            2.6142087304558478955130,
            0.1208624239243845793768,
            0.1632291674042204154826,
            0.1864493856133159488397,
            0.1875238509232133865545,
        ]
    )
    np.testing.assert_allclose(m._se_beta, expected_se, atol=3e-2, rtol=1e-2)


# ----------------------------------------------------------------------
# Canonical Bates lme4 vignette sweep — Contraception cm1–cm4.
# Reference: lme4 ``vignettes/glmer.Rnw`` §"Contraception" (cm1..cm6 built by
# ``update()``). Transforms: ``age_s = age / (2*sd(age))``; ``ch = factor(
# livch != 0, labels=c("N","Y"))``. Fits use lme4's DEFAULT optimizer chain
# ``c("bobyqa","Nelder_Mead")``. Reference values were generated against
# byte-identical data — R is never run in CI.
#
# Tolerances follow the fm10 precedent: the Laplace objective (deviance /
# AIC / BIC / logLik) is curvature-independent and pins tight (rel 1e-7);
# θ̂/β̂ sit on a flat, ill-conditioned surface (age_s / I(age_s^2) / livch
# correlated 0.5–0.76) where lme4's gradient-free optimiser only resolves
# ~1e-5, so they pin loose (θ̂ abs 1e-4; β̂ in SE units < 3e-3). The parity
# investigation confirms this is an eval-noise floor, not a
# tolerance bug: tightening both sides closes θ̂ to ~5e-7 but leaves the β̂
# floor on the correlated columns.
# ----------------------------------------------------------------------

_CM_REF = {
    "cm1": {
        "formula": "use ~ age_s + I(age_s^2) + urban + livch + (1|district)",
        "colnames": [
            "(Intercept)",
            "age_s",
            "I(age_s^2)",
            "urbanY",
            "livch1",
            "livch2",
            "livch3+",
        ],
        "theta": [0.47523606313475225],
        "beta": [
            -1.0350274405489304,
            0.063726453536789948,
            -1.4824808685473088,
            0.69728511186961906,
            0.81497673072220556,
            0.91645948135201727,
            0.91502720195197496,
        ],
        "se": [
            0.17575150734060407,
            0.16725908267340714,
            0.23701672177850333,
            0.12086082595584657,
            0.16319404552565814,
            0.1863459657207191,
            0.18731529204621494,
        ],
        "AIC": 2388.7287068547207,
        "BIC": 2433.2674722628267,
        "logLik": -1186.3643534273604,
        "dev_laplace": 2372.7287068547207,
        "dev_resid": 2289.7306592727905,
        "npar": 8,
        "df_resid": 1926,
        "pearson_q": [
            -1.8438164551717313,
            -0.75918383875135065,
            -0.46400094058664731,
            0.94930520663395612,
            3.0714958908257421,
        ],
    },
    "cm2": {
        "formula": "use ~ age_s + I(age_s^2) + urban + ch + (1|district)",
        "colnames": ["(Intercept)", "age_s", "I(age_s^2)", "urbanY", "chY"],
        "theta": [0.47399234899802645],
        "beta": [
            -1.0063736786246373,
            0.11277569344137259,
            -1.5062536618932687,
            0.69292195041328508,
            0.86038209211396821,
        ],
        "se": [
            0.16911401578167221,
            0.14213752282172851,
            0.23418953619202565,
            0.1206581477445645,
            0.14830391129817388,
        ],
        "AIC": 2385.1858190738521,
        "BIC": 2418.5898931299316,
        "logLik": -1186.5929095369261,
        "dev_laplace": 2373.1858190738521,
        "dev_resid": 2290.3956618293355,
        "npar": 6,
        "df_resid": 1928,
        "pearson_q": [
            -1.8150497388800013,
            -0.76198051917562681,
            -0.46193204188532933,
            0.9518062700522788,
            3.1033486907613974,
        ],
    },
    "cm3": {
        "formula": ("use ~ age_s + I(age_s^2) + urban + ch + age_s:ch + (1|district)"),
        "colnames": [
            "(Intercept)",
            "age_s",
            "I(age_s^2)",
            "urbanY",
            "chY",
            "age_s:chY",
        ],
        "theta": [0.47226931870180711],
        "beta": [
            -1.32329838287304,
            -0.85255290282845397,
            -1.8707276887929793,
            0.7140073373117648,
            1.2107566086549038,
            1.2321877016246101,
        ],
        "se": [
            0.21505379700145275,
            0.39318304454754804,
            0.27312648602724332,
            0.12125989955644181,
            0.20733477577072387,
            0.45856006976258906,
        ],
        "AIC": 2379.1813079332615,
        "BIC": 2418.1527276653542,
        "logLik": -1182.5906539666307,
        "dev_laplace": 2365.1813079332615,
        "dev_resid": 2282.9246322145832,
        "npar": 7,
        "df_resid": 1927,
        "pearson_q": [
            -1.8720410335459285,
            -0.75602285608215181,
            -0.46679093243452663,
            0.9485588267712094,
            2.9973591301444071,
        ],
    },
    "cm4": {
        "formula": (
            "use ~ age_s + I(age_s^2) + urban + ch + age_s:ch + (1+urban|district)"
        ),
        "colnames": [
            "(Intercept)",
            "age_s",
            "I(age_s^2)",
            "urbanY",
            "chY",
            "age_s:chY",
        ],
        "theta": [0.61496553579326108, -0.57509470937327523, 0.44190385654424946],
        "beta": [
            -1.3441349102161679,
            -0.8324500403806161,
            -1.8362230871367438,
            0.79013260776466188,
            1.2115315825963644,
            1.1981322762954401,
        ],
        "se": [
            0.223614513550251,
            0.39491862178620152,
            0.27608314721759164,
            0.16332396584891001,
            0.2087001594039371,
            0.46105123099560541,
        ],
        "AIC": 2371.5304045633152,
        "BIC": 2421.6365156474344,
        "logLik": -1176.7652022816576,
        "dev_laplace": 2353.5304045633152,
        "dev_resid": 2235.2914451677857,
        "npar": 9,
        "df_resid": 1925,
        "pearson_q": [
            -1.9336610694581922,
            -0.73354163593473076,
            -0.44574628672232086,
            0.89726774208216042,
            3.0327222434958871,
        ],
    },
}


@pytest.fixture(scope="module")
def cm_frame():
    """Contraception with the vignette transforms (age_s, ch)."""
    from hea import data
    from hea.R import factor

    c = data("Contraception")
    sd_age = c["age"].std()
    return c.with_columns(
        (pl.col("age") / (2 * sd_age)).alias("age_s"),
        pl.when(pl.col("livch") == "0")
        .then(pl.lit("N"))
        .otherwise(pl.lit("Y"))
        .alias("ch"),
    ).mutate(
        factor("district"),
        factor("use"),
        factor("urban"),
        factor("livch"),
        factor("ch"),
    )


@pytest.mark.parametrize("tag", ["cm1", "cm2", "cm3", "cm4"])
def test_glmer_contraception_cm_components_match_lme4(cm_frame, tag):
    from hea.models.gmm import gmm

    ref = _CM_REF[tag]
    m = gmm(ref["formula"], data=cm_frame, family=Binomial())

    assert m.column_names == ref["colnames"]
    assert m.npar == ref["npar"]
    assert m.df_resid == ref["df_resid"]

    assert m.deviance_laplace == pytest.approx(ref["dev_laplace"], rel=1e-7)
    assert m.AIC == pytest.approx(ref["AIC"], rel=1e-7)
    assert m.BIC == pytest.approx(ref["BIC"], rel=1e-7)
    assert m.loglike == pytest.approx(ref["logLik"], rel=1e-7)
    assert m.deviance == pytest.approx(ref["dev_resid"], rel=1e-5)

    np.testing.assert_allclose(m.theta, ref["theta"], atol=1e-4, rtol=1e-4)

    beta_se_rel = np.abs(m.bhat.to_numpy().ravel() - np.array(ref["beta"])) / np.array(
        ref["se"]
    )
    assert beta_se_rel.max() < 3e-3, f"{tag}: |Δβ̂|/SE = {beta_se_rel}"

    np.testing.assert_allclose(m._se_beta, ref["se"], atol=5e-2, rtol=3e-2)

    pearson_scaled = m.residuals_of("pearson") / m.sigma
    np.testing.assert_allclose(
        np.quantile(pearson_scaled, [0, 0.25, 0.5, 0.75, 1]),
        ref["pearson_q"],
        atol=5e-3,
        rtol=5e-3,
    )


def test_glmer_contraception_cm4_summary_layout_matches_lme4(cm_frame, capsys):
    """cm4 (random slope + correlation) exercises the full summary layout:
    the title wrapped at 80 columns, the 1-decimal criterion table, the
    Variance/Std.Dev./Corr random-effects block, the z+Pr fixed-effects
    table, and the fixed-effect correlation matrix — each matching a section
    of lme4's print.summary.merMod."""
    from hea.models.gmm import gmm

    m = gmm(_CM_REF["cm4"]["formula"], data=cm_frame, family=Binomial())
    m.summary()
    out = capsys.readouterr().out

    assert out.startswith(
        "Generalized linear mixed model fit by maximum likelihood (Laplace\n"
        "  Approximation) [glmerMod]\n"
    )
    assert "Family: binomial  ( logit )" in out
    assert "2371.5" in out and "2353.5" in out
    assert "2371.5304" not in out
    assert "Groups   Name        Variance Std.Dev. Corr" in out
    assert "district (Intercept)" in out
    assert "urbanY" in out
    assert "-0.79" in out
    assert "Number of obs: 1934, groups:  district, 60" in out
    assert "z value" in out and "Pr(>|z|)" in out
    assert "Signif. codes:" in out
    assert "Correlation of Fixed Effects:" in out


def test_glmer_contraception_anova_cm1_to_cm4(cm_frame):
    """anova(cm1..cm4): rows sort ascending by npar (cm2<cm3<cm1<cm4). The
    cm1 row has more parameters than cm3 yet a lower logLik, so its LRT is
    negative; lme4 clamps it to 0 (p = 1). R 4.6.0 / lme4 2.0-1 print this
    table for the same frame."""
    from hea.models.gmm import gmm
    from hea.R.model_selection import anova

    cm1 = gmm(_CM_REF["cm1"]["formula"], data=cm_frame, family=Binomial())
    cm2 = gmm(_CM_REF["cm2"]["formula"], data=cm_frame, family=Binomial())
    cm3 = gmm(_CM_REF["cm3"]["formula"], data=cm_frame, family=Binomial())
    cm4 = gmm(_CM_REF["cm4"]["formula"], data=cm_frame, family=Binomial())
    a = anova(cm1, cm2, cm3, cm4)
    body = repr(a).split("Models:\n", 1)[1]
    assert body == (
        "cm2: use ~ age_s + I(age_s^2) + urban + ch + (1 | district)\n"
        "cm3: use ~ age_s + I(age_s^2) + urban + ch + age_s:ch + (1 | district)\n"
        "cm1: use ~ age_s + I(age_s^2) + urban + livch + (1 | district)\n"
        "cm4: use ~ age_s + I(age_s^2) + urban + ch + age_s:ch + "
        "(1 + urban | district)\n"
        "    npar    AIC    BIC  logLik -2*log(L)   Chisq Df Pr(>Chisq)    \n"
        "cm2    6 2385.2 2418.6 -1186.6    2373.2                          \n"
        "cm3    7 2379.2 2418.2 -1182.6    2365.2  8.0045  1   0.004666 ** \n"
        "cm1    8 2388.7 2433.3 -1186.4    2372.7  0.0000  1   1.000000    \n"
        "cm4    9 2371.5 2421.6 -1176.8    2353.5 19.1983  1  1.178e-05 ***\n"
        "---\n"
        "Signif. codes:  0 \u2018***\u2019 0.001 \u2018**\u2019 0.01 \u2018*\u2019 "
        "0.05 \u2018.\u2019 0.1 \u2018 \u2019 1"
    )


def _parse_drop1(out):
    """Parse a printed drop1 table into ``{label: {npar, AIC, LRT}}``."""
    lines = out.splitlines()
    hi = next(i for i, ln in enumerate(lines) if "npar" in ln and "AIC" in ln)
    rows = {}
    for ln in lines[hi + 1 :]:
        if not ln.strip() or ln.lstrip().startswith("---"):
            break
        p = ln.split()
        if p[0] == "<none>":
            rows[p[0]] = {"AIC": float(p[1])}
        else:
            row = {"npar": int(p[1]), "AIC": float(p[2])}
            if len(p) > 3:  # test=Chisq adds LRT/Pr
                row["LRT"] = float(p[3])
            rows[p[0]] = row
    return rows


_DROP1_REF = {
    "cm1": {
        "age_s": {"npar": 1, "AIC": 2386.9, "LRT": 0.14469280800858542},
        "I(age_s^2)": {"npar": 1, "AIC": 2427.6, "LRT": 40.887073899940333},
        "urban": {"npar": 1, "AIC": 2419.7, "LRT": 33.020369708456656},
        "livch": {"npar": 3, "AIC": 2417.9, "LRT": 35.214906898611389},
    },
    "cm3": {  # marginality: bare age_s / ch are NOT droppable (inside age_s:ch)
        "I(age_s^2)": {"npar": 1, "AIC": 2428.3, "LRT": 51.136395895061469},
        "urban": {"npar": 1, "AIC": 2411.6, "LRT": 34.41381832595971},
        "age_s:ch": {"npar": 1, "AIC": 2385.2, "LRT": 8.0045111405906937},
    },
}


@pytest.mark.parametrize("tag", ["cm1", "cm3"])
def test_glmer_contraception_drop1_matches_lme4(cm_frame, capsys, tag):
    """drop1(gmm, test="Chisq") matches lme4's drop1.merMod: single fixed-term
    deletions (bars preserved), marginality-respecting term selection, Δnpar
    column (3 for the 4-level livch), and the Laplace LRT / AIC per row."""
    from hea.models.gmm import gmm
    from hea.R.model_selection import drop1

    m = gmm(_CM_REF[tag]["formula"], data=cm_frame, family=Binomial())
    drop1(m, test="Chisq")
    rows = _parse_drop1(capsys.readouterr().out)

    ref = _DROP1_REF[tag]
    assert set(rows) == {"<none>"} | set(ref)
    for term, exp in ref.items():
        assert rows[term]["npar"] == exp["npar"], term
        assert rows[term]["AIC"] == pytest.approx(exp["AIC"], abs=0.05), term
        assert rows[term]["LRT"] == pytest.approx(exp["LRT"], abs=5e-3), term
    assert rows["<none>"]["AIC"] == pytest.approx(_CM_REF[tag]["AIC"], abs=0.05)


def test_glmer_drop1_no_test_emits_npar_aic_only(cm_frame, capsys):
    """drop1(gmm) without a test prints just npar + AIC (lme4 default
    test="none") — no LRT / Pr(Chi) columns, no signif legend."""
    from hea.models.gmm import gmm
    from hea.R.model_selection import drop1

    m = gmm(_CM_REF["cm1"]["formula"], data=cm_frame, family=Binomial())
    drop1(m)
    out = capsys.readouterr().out
    assert "npar" in out and "AIC" in out
    assert "LRT" not in out and "Pr(Chi)" not in out
    assert "Signif. codes" not in out
    rows = _parse_drop1(out)
    assert rows["livch"]["npar"] == 3  # multi-level factor Δnpar


def test_gmm_refitML_lmm_refits_by_ml():
    """refitML(REML LMM) → an ML fit (lme4 refitML.merMod, bobyqa from the REML
    θ̂): the same optimum as a fresh ML fit to optimizer tolerance; an
    already-ML LMM and any GLMM (ML by construction) are returned unchanged."""
    from hea.family import Poisson
    from hea.models.gmm import gmm
    from hea.R import refitML

    rng = np.random.default_rng(2026)
    n = 120
    g = np.repeat(np.arange(12), 10)
    x = rng.normal(size=n)
    u = rng.normal(scale=0.5, size=12)[g]
    y = 1.0 + 2.0 * x + u + rng.normal(scale=0.3, size=n)
    df = pl.DataFrame({"y": y, "x": x, "g": g})

    m_reml = gmm("y ~ x + (1|g)", df)  # REML=True (default)
    m_ml = refitML(m_reml)
    assert m_reml.REML is True and m_ml.REML is False
    ref = gmm("y ~ x + (1|g)", df, REML=False)
    np.testing.assert_allclose(m_ml.theta, ref.theta, atol=1e-5)
    assert m_ml.AIC == pytest.approx(ref.AIC, rel=1e-9)
    assert refitML(ref) is ref
    pois = gmm("y ~ x + (1|g)", _synthetic_poisson_grouped(seed=7), family=Poisson())
    assert pois.REML is False and refitML(pois) is pois


def test_gmm_refit_newresp_and_validation():
    """refit() re-optimizes from the fitted state, landing near the fit
    (lme4's refit restarts Nelder_Mead from (θ, β) with its default steps, so
    not on the same point); refit(newresp=) with the fit's own response is
    refit(), a perturbed one moves θ; bad type / length / non-gmm raise."""
    from hea.family import Poisson
    from hea.models.gmm import gmm
    from hea.models.lm import lm
    from hea.R import refit

    df = _synthetic_poisson_grouped(seed=2026)
    m = gmm("y ~ x + (1|g)", df, family=Poisson())
    y0 = df["y"].to_numpy().astype(float)
    np.testing.assert_array_equal(refit(m, y0).theta, refit(m).theta)
    np.testing.assert_allclose(refit(m).theta, m.theta, rtol=5e-3)
    assert not np.allclose(refit(m, y0 + 2.0).theta, m.theta, rtol=0.1)
    with pytest.raises(TypeError):
        refit(lm("y ~ x", df))
    with pytest.raises(ValueError, match="length"):
        refit(m, y0[:-1])


def test_deriv12_uses_supplied_fx_to_save_one_eval():
    """``fx`` argument skips the redundant ``fn(x)`` call. Pin: same answer."""

    def py_fn(x):
        return float(x[0] ** 3 + x[1] ** 2)

    x0 = np.array([0.2, 0.4])
    g_a, H_a = _deriv12(py_fn, x0)
    g_b, H_b = _deriv12(py_fn, x0, fx=py_fn(x0))
    np.testing.assert_array_equal(g_a, g_b)
    np.testing.assert_array_equal(H_a, H_b)


# ---------------------------------------------------------------------------
# Pin :class:`hea.gmm.NelderMead` against lme4's ``Nelder_Mead()``.
#
# Both run the same algorithm (NLopt-derived bounded simplex). With identical
# ``x0``, ``xstep``, ``xtol``, and the same objective, every reflection /
# expansion / contraction / shrink step must match — and the final
# ``(xpos, value, evals)`` tuple should agree at floating-point precision.
#
# Reference values were captured by running lme4's ``Nelder_Mead`` locally;
# the R recipe is preserved in a block comment above each test so future-me
# can re-derive after a math change. Tests must NEVER call R at runtime — CI
# has no R installed.


def test_nelder_mead_quadratic_matches_lme4():
    """Minimize ``f(x) = (x[0]-2)^2 + (x[1]-3)^2``, bounded ``[-5, 5]``."""

    def py_fn(x):
        return (x[0] - 2.0) ** 2 + (x[1] - 3.0) ** 2

    x0 = np.array([0.0, 0.0])
    lb = np.array([-5.0, -5.0])
    ub = np.array([5.0, 5.0])
    xst = np.array([0.5, 0.5])
    xt = xst * 5e-4

    nm = NelderMead(lb, ub, xst, x0, xtol_abs=xt)
    nm.minimize(py_fn)

    expected_par = np.array([1.9999241652667235, 2.9999784858794447])
    expected_fval = 6.2137641543925668e-09
    expected_feval = 75

    np.testing.assert_allclose(nm.xpos(), expected_par, atol=1e-12)
    assert nm.value() == pytest.approx(expected_fval, rel=1e-12, abs=1e-12)
    assert nm.nevals == expected_feval


def test_nelder_mead_rosenbrock_matches_lme4():
    """A harder objective — Rosenbrock function, narrow curved valley."""

    def py_fn(x):
        return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2

    x0 = np.array([-1.2, 1.0])
    lb = np.array([-5.0, -5.0])
    ub = np.array([5.0, 5.0])
    xst = np.array([0.1, 0.1])
    xt = xst * 5e-4

    nm = NelderMead(lb, ub, xst, x0, xtol_abs=xt)
    nm.minimize(py_fn)

    expected_par = np.array([1.0000275944324057, 1.0000553049566485])
    expected_fval = 7.6278280955058216e-10
    expected_feval = 199

    np.testing.assert_allclose(nm.xpos(), expected_par, atol=1e-10)
    assert nm.value() == pytest.approx(expected_fval, rel=1e-10, abs=1e-10)
    assert nm.nevals == expected_feval


def test_nelder_mead_bounded_at_optimum_matches_lme4():
    """Optimum on the lower bound — verifies the bound-pinning logic."""

    def py_fn(x):
        return (x[0] + 3) ** 2 + (x[1] - 2) ** 2

    x0 = np.array([0.0, 0.0])
    lb = np.array([0.0, -5.0])
    ub = np.array([5.0, 5.0])
    xst = np.array([0.5, 0.5])
    xt = xst * 5e-4

    nm = NelderMead(lb, ub, xst, x0, xtol_abs=xt)
    nm.minimize(py_fn)

    expected_par = np.array([0.0, 2.00003950484097])
    expected_fval = 9.0000000015606325
    expected_feval = 51

    np.testing.assert_allclose(nm.xpos(), expected_par, atol=1e-12)
    assert nm.value() == pytest.approx(expected_fval, rel=1e-12, abs=1e-12)
    assert nm.nevals == expected_feval


def test_nelder_mead_1d_matches_lme4():
    """1D case — smallest possible simplex (2 vertices)."""

    def py_fn(x):
        return (x[0] - 1.7) ** 2 + 0.1 * np.sin(x[0])

    x0 = np.array([0.0])
    lb = np.array([-5.0])
    ub = np.array([5.0])
    xst = np.array([0.5])
    xt = xst * 5e-4

    nm = NelderMead(lb, ub, xst, x0, xtol_abs=xt)
    nm.minimize(py_fn)

    expected_par = np.array([1.706787109375])
    expected_fval = 9.9122814366828446e-02
    expected_feval = 29

    np.testing.assert_allclose(nm.xpos(), expected_par, atol=1e-12)
    assert nm.value() == pytest.approx(expected_fval, rel=1e-12, abs=1e-12)
    assert nm.nevals == expected_feval


def test_nelder_mead_infeasible_x0_raises():
    """x0 outside [lb, ub] is rejected by the constructor."""
    with pytest.raises(ValueError, match="not a feasible point"):
        NelderMead(
            lb=np.array([0.0]),
            ub=np.array([1.0]),
            xstep=np.array([0.1]),
            x0=np.array([-0.5]),
        )


def test_nelder_mead_zero_xstep_raises():
    """A zero step leaves a vertex on x0: the simplex cannot be built."""
    with pytest.raises(ValueError, match="cannot generate feasible simplex"):
        NelderMead(
            lb=np.array([0.0]),
            ub=np.array([1.0]),
            xstep=np.array([0.0]),
            x0=np.array([0.5]),
        )


# ----------------------------------------------------------------------
# NLopt LN_BOBYQA — lme4's DEFAULT lmer optimizer (``nloptwrap``).
#
# References captured from ``nloptr::nloptr(algorithm="NLOPT_LN_BOBYQA",
# xtol_abs=1e-8, ftol_abs=1e-8, maxeval=1e5)`` — exactly lme4's nloptwrap
# settings (utilities.R:836-839). Tests never call R at runtime.
# ----------------------------------------------------------------------


def test_nlopt_bobyqa_quadratic_matches_nloptr():
    """Anisotropic quadratic with mixed bounds ``lb=(0,-Inf,0)`` — exercises
    the variable rescaling (unequal default steps ⇒ non-trivial ``s``).
    """

    def fq(x):
        return (
            3 * (x[0] - 0.7) ** 2
            + (x[1] + 0.3) ** 2
            + 5 * (x[2] - 0.9) ** 2
            + 0.2 * x[0] * x[1]
        )

    r = _nlopt_ln_bobyqa(
        fq,
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, -np.inf, 0.0]),
        np.array([np.inf, np.inf, np.inf]),
    )
    expected_sol = np.array([0.712374762653482, -0.371237567717368, 0.899999814113911])
    expected_fval = -0.0473578595314938
    np.testing.assert_allclose(r.x, expected_sol, rtol=0, atol=1e-12)
    assert r.fun == pytest.approx(expected_fval, rel=0, abs=1e-12)


def test_nlopt_default_step_matches_nlopt_heuristic():
    """``nlopt_set_default_initial_step`` (options.c): for ``x=(1,0,1)`` with
    ``lb=(0,-Inf,0)``, ``ub=(Inf,Inf,Inf)`` the per-axis steps are
    ``(x-lb)*0.75`` where finite, else 1 (the both-infinite middle axis)."""
    dx = _nlopt_default_step(
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, -np.inf, 0.0]),
        np.array([np.inf, np.inf, np.inf]),
    )
    np.testing.assert_allclose(dx, [0.75, 1.0, 0.75], rtol=0, atol=0)


def test_nlopt_compute_rescaling_makes_steps_equal():
    """``nlopt_compute_rescaling`` (rescale.c): ``s[i]=dx[i]/dx[0]`` when the
    steps differ, so ``dx[i]/s[i]`` is constant; all-ones when equal."""
    s = _nlopt_compute_rescaling(np.array([0.75, 1.0, 0.75]))
    np.testing.assert_allclose(s, [1.0, 1.0 / 0.75, 1.0], rtol=0, atol=0)
    np.testing.assert_array_equal(
        _nlopt_compute_rescaling(np.array([0.2, 0.2, 0.2])), [1.0, 1.0, 1.0]
    )


def test_nlopt_bobyqa_respects_maxeval():
    """``maxeval`` caps the evaluation count (NLopt ``nlopt_stop_evals``)."""

    def fq(x):
        return (x[0] - 0.123) ** 2 + (x[1] + 0.4) ** 2

    r = _nlopt_ln_bobyqa(
        fq,
        np.array([1.0, 1.0]),
        np.array([-np.inf, -np.inf]),
        np.array([np.inf, np.inf]),
        maxeval=8,
    )
    assert r.nfev <= 8

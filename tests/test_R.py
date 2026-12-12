"""hea.R: R's base, stats, cluster and grDevices functions, the
optimisers and LAPACK ports beneath them, and hea.utils' formatters."""

from __future__ import annotations

import builtins
import contextlib
import importlib
import io
import math
import platform
import shutil
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
from conftest import (
    FIXTURE_ROOT,
    PINNED_ARITHMETIC,
    have_rscript,
    load_dataset,
    load_glm_oracle,
    load_hex_fixture,
    r_scalar_values,
)

import hea
from hea import R as R_mod
from hea._dispatch import HAVE_RS, rs_fn
from hea._rlinalg import (
    r_dgeqp3,
    r_dormqr_left,
    r_eigen_sym,
    r_qr,
    r_qr_coef,
    r_qr_lapack,
    r_qr_qy,
    r_qr_qy_lapack,
    r_qr_R,
    r_solve,
    r_svd,
)
from hea.family import Binomial, Gamma, Gaussian, Poisson
from hea.formula import _tp_rlanczos
from hea.models import gam, glm, lm
from hea.R import (
    AIC,
    BIC,
    DF2formula,
    HTest,
    MFclass,
    NAAction,
    Terms,
    add1,
    addmargins,
    anova,
    ansari_test,
    aov,
    as_character,
    as_formula,
    as_integer,
    as_logical,
    as_numeric,
    bartlett_test,
    binom_test,
    chisq_test,
    coef,
    coefficients,
    colnames,
    complete_cases,
    confint,
    cooks_distance,
    cor,
    cor_test,
    cov,
    cov2cor,
    covratio,
    cummax,
    cummin,
    cumprod,
    cumsum,
    cut,
    dbinom,
    dcauchy,
    dchisq,
    delete_response,
    deviance,
    df_residual,
    dfbetas,
    dffits,
    dgeom,
    dhyper,
    diff,
    dim,
    dlnorm,
    dlogis,
    dmultinom,
    dnbinom,
    dnorm,
    dpois,
    drop1,
    drop_terms,
    dsignrank,
    dt,
    duplicated,
    dweibull,
    dwilcox,
    factor,
    findInterval,
    fisher_test,
    fitted,
    fitted_values,
    fixef,
    fligner_test,
    friedman_test,
    get_all_vars,
    hatvalues,
    head,
    influence,
    influence_measures,
    is_factor,
    is_finite,
    is_na,
    is_null,
    is_numeric,
    ks_test,
    length,
    levels,
    logLik,
    ls_diag,
    ls_print,
    lsfit,
    mantelhaen_test,
    mcnemar_test,
    mean,
    median,
    model_frame,
    model_matrix,
    mood_test,
    na_exclude,
    na_fail,
    na_omit,
    na_pass,
    names,
    napredict,
    naprint,
    naresid,
    ncol,
    nlevels,
    nobs,
    nrow,
    oneway_test,
    order,
    p_adjust,
    pairwise_prop_test,
    pairwise_t_test,
    pairwise_wilcox_test,
    pbeta,
    pbinom,
    pbirthday,
    pcauchy,
    pchisq,
    pf,
    pgamma,
    pgeom,
    phyper,
    plnorm,
    plogis,
    pnbinom,
    pnorm,
    poisson_test,
    poly,
    polym,
    power_anova_test,
    power_prop_test,
    power_t_test,
    ppois,
    predict_poly,
    prop_table,
    prop_test,
    prop_trend_test,
    psignrank,
    psmirnov,
    pt,
    ptukey,
    punif,
    pweibull,
    pwilcox,
    qbirthday,
    qcauchy,
    qchisq,
    qexp,
    qf,
    qgeom,
    qhyper,
    qlnorm,
    qlogis,
    qnbinom,
    qnorm,
    qsignrank,
    qsmirnov,
    qt,
    qtukey,
    quade_test,
    quantile,
    qweibull,
    qwilcox,
    r2dtable,
    ranef,
    rcauchy,
    reformulate,
    replications,
    resid,
    rev,
    rgeom,
    rhyper,
    rmultinom,
    rnbinom,
    rnorm,
    rsignrank,
    rsmirnov,
    rstandard,
    rstudent,
    rweibull,
    rwilcox,
    rWishart,
    sd,
    seq,
    seq_along,
    seq_len,
    set_seed,
    shapiro_test,
    sigma,
    signed_rank,
    sort,
    step,
    summary,
    t_test,
    table,
    tabulate,
    tail,
    terms,
    unique,
    update,
    update_formula,
    var,
    var_test,
    vcov,
    weighted_residuals,
    which,
    which_max,
    which_min,
    wilcox_test,
    xtabs,
)
from hea.R import AIC as R_AIC
from hea.R import BIC as R_BIC
from hea.R import factor as R_factor
from hea.R import formula as R_formula
from hea.R import nmath as _nm
from hea.R import ordered as R_ordered
from hea.R import predict as R_predict
from hea.R import rank as R_rank
from hea.R import residuals as R_residuals
from hea.R._anova import Anova, AnovaGam
from hea.R.add import _extract_aic
from hea.R.clustering import (
    Dendrogram,
    Hclust,
    Kmeans,
    _unlist,
    as_dendrogram,
    as_hclust,
    cophenetic,
    cut_dendrogram,
    cutree,
    dendrapply,
    fitted_kmeans,
    hclust,
    is_leaf,
    kmeans,
    labels_dendrogram,
    merge_dendrogram,
    nleaves,
    nobs_dendrogram,
    order_dendrogram,
    print_dendrogram,
    print_hclust,
    print_kmeans,
    reorder,
    rev_dendrogram,
    str_dendrogram,
)
from hea.R.distance import (
    Dist,
    as_dist,
    as_matrix_dist,
    cmdscale,
    dist,
    labels_dist,
    mahalanobis,
)
from hea.R.optimize import nlm, optim, optimHess
from hea.R.rng import RGenerator
from hea.utils import format_pval, format_signif, format_signif_jointly

try:
    import hea._rs as _rs_mod
except ImportError:
    _rs_mod = None


# ---------------------------------------------------------------------------
# Tests for ``hea.R`` — the R-like free-function namespace.
#
# The module is designed for ``from hea.R import *``, so we exercise it
# that way to confirm the public surface is what we advertise and that
# none of it shadows a Python builtin.


def test_no_builtin_collisions():
    """``from hea.R import *`` must not redefine a Python builtin."""
    py_builtins = set(dir(builtins))
    exported = set(R_mod.__all__)
    overlap = exported & py_builtins
    assert overlap == set(), f"R module shadows builtins: {overlap}"


def test_all_exports_are_defined():
    """Every name in ``__all__`` must resolve to an attribute, and every
    lazy export, private ones included, to the module it names."""
    for name in R_mod.__all__:
        assert hasattr(R_mod, name), f"R.{name} declared but not defined"
    for name in R_mod._EXPORTS:
        assert hasattr(R_mod, name), f"R.{name} is in the lazy table but not defined"


@pytest.fixture
def df():
    return pl.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7], "b": list("abcdefg")})


def test_head_tail_dispatch_on_dataframe(df):
    assert head(df, 3).height == 3
    assert tail(df, 2).height == 2


def test_head_tail_on_list():
    assert head([1, 2, 3, 4, 5, 6, 7, 8, 9], 4) == [1, 2, 3, 4]
    assert tail([1, 2, 3, 4, 5, 6, 7, 8, 9], 4) == [6, 7, 8, 9]


def test_nrow_ncol_dim(df):
    assert nrow(df) == 7
    assert ncol(df) == 2
    assert dim(df) == (7, 2)


def test_length_on_dataframe_is_ncol(df):
    """R: ``length(data.frame)`` returns ``ncol``, not ``nrow``."""
    assert length(df) == 2


def test_colnames_and_names(df):
    assert colnames(df) == ["a", "b"]
    assert names(df) == ["a", "b"]
    assert names(df["a"]) == "a"
    assert names({"x": 1, "y": 2}) == ["x", "y"]


def test_summary_dispatches_on_hea_dataframe():
    """``summary(hea.tidy.DataFrame)`` must reach the existing ``.summary()``."""
    d = hea.tidy.tbl(pl.DataFrame({"x": [1.0, 2.0, 3.0]}))
    out = summary(d)
    assert "Min" in repr(out)


def test_summary_raises_on_unsupported():
    with pytest.raises(TypeError, match="no .summary"):
        summary(np.array(["a", "b"]))


def test_complete_cases_and_na_omit_on_dataframe():
    d = pl.DataFrame({"a": [1, None, 3, 4], "b": [10, 20, None, 40]})
    assert complete_cases(d).to_list() == [True, False, False, True]
    assert na_omit(d).height == 2


def test_complete_cases_on_array():
    arr = np.array([1.0, np.nan, 3.0])
    assert complete_cases(arr).tolist() == [True, False, True]
    assert na_omit(arr).tolist() == [1.0, 3.0]


def test_seq_one_arg_is_zero_based():
    """One-arg ``seq(n)`` matches ``np.arange(n)``, not R's ``1:n``."""
    assert seq(5).tolist() == [0, 1, 2, 3, 4]


def test_seq_from_to_is_inclusive():
    """Two-arg ``seq(from, to)`` keeps R's inclusive endpoints."""
    assert seq(2, 6).tolist() == [2, 3, 4, 5, 6]
    assert seq(1, 5).tolist() == [1, 2, 3, 4, 5]


def test_seq_with_by():
    assert seq(2, 10, by=2).tolist() == [2, 4, 6, 8, 10]
    assert seq(10, 2, by=-2).tolist() == [10, 8, 6, 4, 2]


def test_seq_length_out():
    assert seq(0, 1, length_out=5).tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_seq_along_with_is_zero_based():
    assert seq(along_with=["a", "b", "c"]).tolist() == [0, 1, 2]


def test_seq_len_seq_along_zero_based():
    """Both return Python-style indices, safe for ``x[i]`` iteration."""
    assert seq_len(4).tolist() == [0, 1, 2, 3]
    assert seq_along(["x", "y"]).tolist() == [0, 1]


def test_rev():
    assert rev([1, 2, 3]) == [3, 2, 1]
    assert rev(np.array([1, 2, 3])).tolist() == [3, 2, 1]
    assert rev(pl.Series([1, 2, 3])).to_list() == [3, 2, 1]


def test_sort_decreasing():
    assert sort([3, 1, 2]).tolist() == [1, 2, 3]
    assert sort([3, 1, 2], decreasing=True).tolist() == [3, 2, 1]


def test_order_zero_based_python_convention():
    assert order([3, 1, 2]).tolist() == [1, 2, 0]


def test_order_decreasing():
    assert order([3, 1, 2], decreasing=True).tolist() == [0, 2, 1]


def test_which_zero_based():
    assert which([True, False, True, True]).tolist() == [0, 2, 3]


def test_which_max_min():
    assert which_max([1, 5, 3]) == 1
    assert which_min([4, 2, 8, 2]) == 1  # first occurrence


def test_cumulative():
    assert cumsum([1, 2, 3, 4]).tolist() == [1, 3, 6, 10]
    # R 4.6.0: sprintf("%a", cumsum(c(-0, -0, 2, -2, -0))) is all +0 but 2
    z = cumsum(np.array([-0.0, -0.0, 2.0, -2.0, -0.0]))
    assert z.tolist() == [0.0, 0.0, 2.0, 0.0, 0.0]
    assert not np.signbit(z).any()
    assert cumprod([1, 2, 3, 4]).tolist() == [1, 2, 6, 24]
    assert cummax([1, 3, 2, 4, 1]).tolist() == [1, 3, 3, 4, 4]
    assert cummin([4, 3, 5, 1, 2]).tolist() == [4, 3, 3, 1, 1]


def test_diff():
    assert diff([1, 3, 6, 10]).tolist() == [2, 3, 4]
    assert diff([1, 2, 4, 7, 11], differences=2).tolist() == [1, 1, 1]


def test_unique_preserves_order():
    """R's ``unique`` preserves first-occurrence order, unlike np.unique."""
    assert unique([3, 1, 2, 1, 3, 2]).tolist() == [3, 1, 2]


def test_duplicated():
    assert duplicated([1, 2, 2, 3, 1]).tolist() == [False, False, True, False, True]
    s = pl.Series([1, 2, 2, 3, 1])
    assert duplicated(s).to_list() == [False, False, True, False, True]


def test_tabulate_zero_based():
    """hea's ``tabulate`` uses 0-based bins (Python convention).
    R / dplyr's ``tabulate(c(1,2,2,3,3,3))`` -> c(1, 2, 3); hea's
    equivalent is ``tabulate([0,1,1,2,2,2])`` -> [1, 2, 3]."""
    assert tabulate([0, 1, 1, 2, 2, 2]).tolist() == [1, 2, 3]
    assert tabulate([1, 1, 3], nbins=5).tolist() == [0, 2, 0, 1, 0]


def test_mean_median():
    assert mean([1, 2, 3, 4, 5]) == 3.0
    assert median([1, 2, 3, 4, 5]) == 3.0


def test_var_sd_use_n_minus_1():
    assert var([1, 2, 3, 4, 5]) == pytest.approx(2.5)
    assert sd([1, 2, 3, 4, 5]) == pytest.approx(np.sqrt(2.5))


def test_var_two_arg_is_covariance():
    """R: ``var(x, y)`` returns the sample covariance."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert var(x, y) == pytest.approx(cov(x, y))


def test_cor_scalar_and_matrix():
    x = [1, 2, 3, 4, 5]
    y = [2, 4, 6, 8, 10]
    assert cor(x, y) == pytest.approx(1.0)
    m = np.column_stack([x, y])
    assert cor(m).shape == (2, 2)
    # the rank methods see only the order: a monotone transform is 1, one
    # discordant swap in five is tau 0.8 and rho 0.9
    assert cor(x, np.exp(x), method="spearman") == pytest.approx(1.0)
    assert cor(x, [1, 2, 3, 5, 4], method="kendall") == pytest.approx(0.8)
    assert cor(x, [1, 2, 3, 5, 4], method="s") == pytest.approx(0.9)
    with pytest.raises(ValueError, match="cannot handle 'pairwise.complete.obs'"):
        cov(m, use="pairwise", method="kendall")


def test_IQR_eager_list_matches_R_default():
    from hea.R import IQR

    assert IQR([2, 5, 11, 11, 19, 35]) == 10.5


def test_IQR_eager_quantile_types():
    from hea.R import IQR

    x = [2, 5, 11, 11, 19, 35]
    assert IQR(x, type=1) == 14
    assert IQR(x, type=4) == 11.5
    assert IQR(x, type=7) == 10.5  # default


def test_IQR_na_rm_drops_nulls():
    from hea.R import IQR

    assert IQR([1, None, 3], na_rm=True) == 1.0


def test_IQR_invalid_type_raises():
    from hea.R import IQR

    with pytest.raises(ValueError, match="1..9"):
        IQR([1, 2, 3], type=10)
    with pytest.raises(ValueError, match="1..9"):
        IQR([1, 2, 3], type=0)


def test_IQR_series_returns_scalar():
    from hea.R import IQR

    s = pl.Series([2, 5, 11, 11, 19, 35])
    assert IQR(s) == 10.5
    assert IQR(pl.Series([1.0, None, 3.0])) == 1.0
    assert IQR(pl.Series([1.0, None, 3.0]), na_rm=False) is None


def test_interaction_default_matches_R_cartesian_levels():
    from hea.R import interaction

    out = interaction(["a", "b", "a"], [1, 2, 1])
    assert isinstance(out, pl.Series)
    assert out.to_list() == ["a.1", "b.2", "a.1"]
    assert out.dtype.categories.to_list() == ["a.1", "b.1", "a.2", "b.2"]


def test_interaction_drop_true_keeps_observed_only():
    from hea.R import interaction

    out = interaction(["a", "b", "a"], [1, 2, 1], drop=True)
    assert out.dtype.categories.to_list() == ["a.1", "b.2"]


def test_interaction_lex_order_sorts_levels():
    from hea.R import interaction

    out = interaction(["a", "b", "a"], [1, 2, 1], lex_order=True)
    assert out.dtype.categories.to_list() == ["a.1", "a.2", "b.1", "b.2"]


def test_interaction_custom_sep():
    from hea.R import interaction

    out = interaction(["a", "b"], [1, 2], sep="_")
    assert out.to_list() == ["a_1", "b_2"]
    assert out.dtype.categories.to_list() == ["a_1", "b_1", "a_2", "b_2"]


def test_interaction_na_propagates():
    """If any input is null at row i, the result at row i is null."""
    from hea.R import interaction

    out = interaction(["a", None, "b"], [1, 2, None])
    assert out.to_list() == ["a.1", None, None]


def test_interaction_no_args_raises():
    from hea.R import interaction

    with pytest.raises(ValueError, match="No factors specified"):
        interaction()


def test_interaction_recycles_unequal_lengths():
    """R's arithmetic recycles the shorter codes, warning when the lengths
    are not multiples (R: levels a.1 b.1 a.2 b.2 a.3 b.3, codes 1 4 5)."""
    from hea.R import interaction

    with pytest.warns(RuntimeWarning, match="not a multiple of shorter"):
        out = interaction(["a", "b"], [1, 2, 3])
    assert out.to_list() == ["a.1", "b.2", "a.3"]
    assert out.dtype.categories.to_list() == ["a.1", "b.1", "a.2", "b.2", "a.3", "b.3"]


def test_interaction_expr_returns_categorical_expr():
    """In Expr context, returns a Categorical-typed Expr of the eager
    form's values that composes with mutate / group_by / ggplot's group=
    aesthetic."""
    from hea.R import interaction

    df = pl.DataFrame({"day": [1, 2, 1, 2], "month": [1, 1, 2, 2]})
    out = df.with_columns(g=interaction("day", "month"))
    assert out["g"].dtype == pl.Categorical
    assert out["g"].to_list() == ["1.1", "2.1", "1.2", "2.2"]


def test_IQR_non_type_7_on_expr_raises():
    """Polars only has linear interpolation, so an Expr takes type 7 only; a
    Series is materialized and takes R's algorithm for any type."""
    from hea.R import IQR

    with pytest.raises(NotImplementedError, match="type=4"):
        IQR(pl.col("x"), type=4)
    assert IQR(pl.Series([1.0, 2.0]), type=4) == 0.5


def test_quantile_default_probs():
    out = quantile([1, 2, 3, 4, 5])
    assert out.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_na_rm_drops_nans():
    arr = [1.0, 2.0, float("nan"), 4.0]
    assert mean(arr, na_rm=True) == pytest.approx(7.0 / 3)
    assert sd(arr, na_rm=True) > 0


def test_as_numeric_array_and_series():
    assert as_numeric(["1", "2", "3"]).dtype.kind == "f"
    s = pl.Series([1, 2, 3])
    assert as_numeric(s).dtype == pl.Float64


def test_as_integer_character_logical():
    assert as_integer([1.5, 2.7]).dtype == np.int64
    assert as_character([1, 2]).dtype.kind == "U"
    assert as_logical([0, 1, 2]).tolist() == [False, True, True]


def test_is_na_array_and_series():
    assert is_na([1.0, float("nan"), 3.0]).tolist() == [False, True, False]
    s = pl.Series([1, None, 3])
    assert is_na(s).to_list() == [False, True, False]


def test_is_null_is_finite_is_numeric():
    assert is_null(None) is True
    assert is_null(0) is False
    assert is_finite([1.0, float("inf"), float("nan")]).tolist() == [True, False, False]
    assert is_numeric(pl.Series([1, 2, 3]))
    assert not is_numeric(pl.Series(["a", "b"]))


def test_factor_levels_nlevels_is_factor():
    s = factor(pl.Series("g", ["b", "a", "c", "a"]))
    assert is_factor(s)
    assert levels(s) == ["a", "b", "c"]
    assert nlevels(s) == 3
    assert not is_factor(pl.Series([1, 2, 3]))
    assert levels(pl.Series([1, 2, 3])) is None
    assert nlevels(pl.Series([1, 2, 3])) == 0


def test_factor_accepts_list_and_unknown_value_handling():
    """R's ``factor()`` accepts a character vector — bare Python lists
    and numpy arrays should work the same. Unknown values default to
    null (R parity); ``strict=True`` raises (forcats ``fct()`` parity).
    """
    month_levels = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]

    y1 = factor(["Dec", "Apr", "Jan", "Mar"], levels=month_levels)
    assert y1.to_list() == ["Dec", "Apr", "Jan", "Mar"]
    assert levels(y1) == month_levels

    y_np = factor(np.array(["Dec", "Apr"]), levels=month_levels)
    assert y_np.to_list() == ["Dec", "Apr"]

    y2 = factor(["Dec", "Apr", "Jam", "Mar"], levels=month_levels)
    assert y2.to_list() == ["Dec", "Apr", None, "Mar"]

    with pytest.raises(pl.exceptions.InvalidOperationError):
        factor(["Dec", "Apr", "Jam", "Mar"], levels=month_levels, strict=True)

    y3 = factor(["Dec", "Apr"], levels=month_levels, strict=True)
    assert y3.to_list() == ["Dec", "Apr"]


def test_factor_repr_appends_levels_line():
    """R prints ``Levels: ...`` after the values — useful for inspecting
    factor objects. The hea.tidy.Series repr override appends the line when
    dtype is ``pl.Enum``. Non-enum series are unchanged.
    """
    y1 = factor(["Dec", "Apr", "Jan", "Mar"])  # auto: alphabetical
    text = str(y1)
    assert "Levels: Apr Dec Jan Mar" in text

    month_levels = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    y2 = factor(["Dec", "Apr"], levels=month_levels)
    assert "Levels: " + " ".join(month_levels) in str(y2)

    html = y2._repr_html_()
    assert "Levels: " + " ".join(month_levels) in html
    assert html.rstrip().endswith("</div>")

    assert "Levels:" not in str(pl.Series([1, 2, 3]))


def test_ordered_factor_renders_with_lt_separators():
    """R's ``ordered()`` displays ``Levels: a < b < c`` to distinguish
    ordered factors from regular ones. hea matches via two detection
    paths: a local ``_hea_ordered`` marker on the Series (covers
    unnamed inputs like ``ordered([a,b,c])``) and the global
    ``_ORDERED_COLS_CV`` contextvar (covers named columns).
    """
    from hea.formula import _ORDERED_COLS_CV, set_ordered_cols
    from hea.R import ordered

    y = ordered(["a", "b", "c"])
    assert "Levels: a < b < c" in str(y)
    assert "&lt;" in y._repr_html_()

    from hea.R import factor

    y2 = factor(["c", "a", "b"], levels=["a", "b", "c"], ordered=True)
    assert "Levels: a < b < c" in str(y2)

    y3 = factor(["a", "b", "c"])
    assert "Levels: a b c" in str(y3)
    assert "<" not in str(y3).split("Levels:")[1].split("\n")[0]

    prev = _ORDERED_COLS_CV.get()
    try:
        s = pl.Series("g", ["a", "b", "c"]).cast(pl.Enum(["a", "b", "c"]))
        hea_s = hea.tidy.Series._from_pyseries(s._s)
        assert "Levels: a b c" in str(hea_s)
        set_ordered_cols(prev | frozenset({"g"}))
        assert "Levels: a < b < c" in str(hea_s)
    finally:
        set_ordered_cols(prev)


def test_rank_expr_in_expr_out_preserves_average_method():
    """``rank()`` keeps ``ties.method = "average"`` — the lm/Wilcoxon contract."""
    df = pl.DataFrame({"x": [1.0, 5.0, 5.0, 17.0]})
    out = df.select(r=R_rank(pl.col("x")))["r"].to_list()
    assert out == [1.0, 2.5, 2.5, 4.0]


def test_signed_rank_expr_matches_eager_numpy():
    """Expr path must produce the same values as the existing numpy path."""
    arr = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    eager = signed_rank(arr)
    df = pl.DataFrame({"x": arr})
    expr_out = df.select(s=signed_rank(pl.col("x")))["s"].to_numpy()
    np.testing.assert_array_equal(eager, expr_out)


def test_rank_signed_rank_ndarray_backwards_compat():
    """The existing numpy-out contract (used by the tests-as-lm notebook)
    must keep working for ndarray input."""
    arr = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    out = R_rank(arr)
    assert isinstance(out, np.ndarray)
    assert out.tolist() == [3.0, 1.5, 4.0, 1.5, 5.0]
    out2 = signed_rank(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    assert isinstance(out2, np.ndarray)
    assert out2.tolist() == [-4.5, -2.5, 0.0, 2.5, 4.5]


_R_EXPR_SKIP = {
    "t_test",
    "wilcox_test",
    "cor_test",
    "kruskal_test",
    "chisq_test",
    "fisher_test",
    "prop_test",
    "binom_test",
    "var_test",
    "bartlett_test",
    "shapiro_test",
    "ks_test",
    "mcnemar_test",
    "friedman_test",
    "aov",
    "oneway_test",
    "fligner_test",
    "mood_test",
    "quade_test",
    "poisson_test",
    "prop_trend_test",
    "mantelhaen_test",
    "ansari_test",
    "pairwise_t_test",
    "pairwise_wilcox_test",
    "pairwise_prop_test",
    "power_t_test",
    "power_prop_test",
    "power_anova_test",
    "p_adjust",
    "p_adjust_methods",
    "HTest",
    "AnovaTable",
    "PairwiseHTest",
    "PowerHTest",
    "Terms",
    "reformulate",
    "as_formula",
    "update_formula",
    "delete_response",
    "drop_terms",
    "DF2formula",
    "get_all_vars",
    "na_pass",
    "na_fail",
    "na_exclude",
    "na_action",
    "naresid",
    "napredict",
    "naprint",
    "NAAction",
    "MFclass",
    "poly",
    "polym",
    "predict_poly",
    "Poly",
    "coef",
    "coefficients",
    "fixef",
    "ranef",
    "refit",
    "refitML",
    "resid",
    "residuals",
    "fitted",
    "fitted_values",
    "predict",
    "confint",
    "vcov",
    "logLik",
    "deviance",
    "profile",
    "bootMer",
    "nobs",
    "weights",
    "df_residual",
    "formula",
    "model_matrix",
    "model_frame",
    "terms",
    "update",
    "AIC",
    "BIC",
    "effects",
    "simulate",
    "variable_names",
    "case_names",
    "labels",
    "anova",
    "add1",
    "drop1",
    "step",
    "VarCorr",
    "getME",
    "getData",
    "extractAIC",
    "rePCA",
    "isREML",
    "REMLcrit",
    "isLMM",
    "isGLMM",
    "isNLMM",
    "isSingular",
    "hatvalues",
    "rstandard",
    "rstudent",
    "cooks_distance",
    "dffits",
    "dfbeta",
    "dfbetas",
    "influence",
    "sigma",
    "cov2cor",
    "weighted_residuals",
    "covratio",
    "influence_measures",
    "Infl",
    "SSD",
    "Ssd",
    "estVar",
    "mauchly_test",
    "family",
    "qr",
    "kappa",
    "proj",
    "Proj",
    "alias",
    "Alias",
    "dummy_coef",
    "DummyCoef",
    "lsfit",
    "ls_diag",
    "ls_print",
    "lowess",
    "replications",
    "emmeans",
    "EmmGrid",
    "summary_emmgrid_contrasts",
    "dnorm",
    "pnorm",
    "qnorm",
    "rnorm",
    "dt",
    "pt",
    "qt",
    "rt",
    "dchisq",
    "pchisq",
    "qchisq",
    "rchisq",
    "df",
    "pf",
    "qf",
    "rf",
    "dbinom",
    "pbinom",
    "qbinom",
    "rbinom",
    "dpois",
    "ppois",
    "qpois",
    "rpois",
    "dunif",
    "punif",
    "qunif",
    "runif",
    "ptukey",
    "qtukey",
    "dsignrank",
    "psignrank",
    "qsignrank",
    "rsignrank",
    "dwilcox",
    "pwilcox",
    "qwilcox",
    "rwilcox",
    "dhyper",
    "phyper",
    "qhyper",
    "rhyper",
    "dnbinom",
    "pnbinom",
    "qnbinom",
    "rnbinom",
    "dmultinom",
    "rmultinom",
    "pbirthday",
    "qbirthday",
    "r2dtable",
    "rWishart",
    "psmirnov",
    "qsmirnov",
    "rsmirnov",
    "dexp",
    "pexp",
    "qexp",
    "rexp",
    "dgamma",
    "pgamma",
    "qgamma",
    "rgamma",
    "rinvgauss",
    "dbeta",
    "pbeta",
    "qbeta",
    "rbeta",
    "dcauchy",
    "pcauchy",
    "qcauchy",
    "rcauchy",
    "dlogis",
    "plogis",
    "qlogis",
    "rlogis",
    "dlnorm",
    "plnorm",
    "qlnorm",
    "rlnorm",
    "dweibull",
    "pweibull",
    "qweibull",
    "rweibull",
    "dgeom",
    "pgeom",
    "qgeom",
    "rgeom",
    "set_seed",
    "nrow",
    "ncol",
    "dim",
    "length",
    "colnames",
    "names",
    "head",
    "tail",
    "summary",
    "complete_cases",
    "na_omit",
    "rowSums",
    "colSums",
    "rowMeans",
    "colMeans",
    "apply",
    "rbind",
    "cbind",
    "sweep",
    "expand_grid",
    "matrix",
    "R_range",
    "R_round",
    "Dist",
    "dist",
    "as_dist",
    "as_matrix_dist",
    "format_dist",
    "labels_dist",
    "print_dist",
    "mahalanobis",
    "cmdscale",
    "Hclust",
    "hclust",
    "as_hclust",
    "cutree",
    "cophenetic",
    "print_hclust",
    "Kmeans",
    "kmeans",
    "fitted_kmeans",
    "print_kmeans",
    "Dendrogram",
    "as_dendrogram",
    "cophenetic_dendrogram",
    "cut_dendrogram",
    "dendrapply",
    "is_leaf",
    "labels_dendrogram",
    "merge_dendrogram",
    "midcache_dendrogram",
    "nleaves",
    "nobs_dendrogram",
    "order_dendrogram",
    "print_dendrogram",
    "reorder",
    "reorder_dendrogram",
    "rev_dendrogram",
    "str_dendrogram",
    "rep",
    "sample",
    "sapply",
    "tapply",
    "diff",
    "which",
    "tabulate",
    "table",
    "xtabs",
    "prop_table",
    "addmargins",
    "seq",
    "seq_len",
    "seq_along",
    "ppoints",
    "pretty",
    "ts",
    "order",
    "cut",
    "findInterval",
    "approx",
    "approxfun",
    "spline",
    "splinefun",
    "splinefunH",
    "density",
    "kde2d",
    "fft",
    "uniroot",
    "factor",
    "fct",
    "ordered",
    "levels",
    "nlevels",
    "is_factor",
    "is_numeric",
    "is_null",
    "cov",
    "cat",
    "today",
    "now",
    "quote",
    "str_view",
    "str_view_all",
    "ymd",
    "mdy",
    "dmy",
    "ymd_hms",
    "ymd_hm",
    "mdy_hms",
    "mdy_hm",
    "dmy_hms",
    "dmy_hm",
    "str_glue",
    "str_sort",
    "str_equal",
}


_R_EXPR_EXTRA: dict[str, callable] = {
    "cor": lambda c: ((c,), {}),  # cor needs (x, y)
    "quantile": lambda c: ((0.5,), {}),  # Expr needs scalar prob
    "atan2": lambda c: ((c,), {}),  # atan2 needs (y, x)
    "str_detect": lambda c: (("[aeiou]",), {}),  # needs pattern
    "str_count": lambda c: (("[aeiou]",), {}),  # needs pattern
    "str_sub": lambda c: ((1, 3), {}),  # start, end
}


def test_R_vector_functions_dispatch_on_expr():
    """Every R.py function not in ``_R_EXPR_SKIP`` must dispatch on Expr."""
    import hea.R as R_mod

    c = pl.col("x")
    failures = []
    for name in R_mod.__all__:
        if name in _R_EXPR_SKIP:
            continue
        fn = getattr(R_mod, name)
        if not callable(fn):
            continue
        extra_args, extra_kwargs = _R_EXPR_EXTRA.get(name, lambda _: ((), {}))(c)
        try:
            result = fn(c, *extra_args, **extra_kwargs)
        except Exception as e:  # noqa: BLE001
            failures.append(
                f"  hea.R.{name}(pl.col('x'), *{extra_args}) raised "
                f"{type(e).__name__}: {e}"
            )
            continue
        if not isinstance(result, pl.Expr):
            failures.append(
                f"  hea.R.{name}: expected pl.Expr from pl.Expr input, "
                f"got {type(result).__name__}"
            )
    if failures:
        msg = "Expr dispatch missing or broken for:\n" + "\n".join(failures)
        msg += (
            "\n\nFix by adding ``isinstance(x, pl.Expr): return x.<method>()``"
            " dispatch at the top of the function — or add the name to"
            " _R_EXPR_SKIP with the category that applies."
        )
        raise AssertionError(msg)


_R_BITEXACT = sys.platform == "darwin" and have_rscript()


def _assert_r(checks, *, rel_tol=1e-12):
    """``checks``: list of ``(got, r_expr, fallback)`` — bit-exact vs live R on
    macOS, else ``math.isclose`` vs the committed fallback."""
    if _R_BITEXACT:
        ref = r_scalar_values([e for _, e, _ in checks])
        for got, expr, _ in checks:
            assert got == ref[expr], f"{expr}: {got!r} != live R {ref[expr]!r}"
    else:
        for got, expr, fb in checks:
            assert math.isclose(got, fb, rel_tol=rel_tol), (
                f"{expr}: {got!r} !~ R {fb!r}"
            )


def _assert_r_tol(checks, *, rel_tol=1e-12):
    """Like :func:`_assert_r` but compares with ``math.isclose`` on both paths —
    for kernels that carry a documented sub-ulp residual vs R (e.g. anything
    through the lm-QR/FMA path), so a strict ``==`` would spuriously fail."""
    if _R_BITEXACT:
        ref = r_scalar_values([e for _, e, _ in checks])
        for got, expr, _ in checks:
            assert math.isclose(got, ref[expr], rel_tol=rel_tol), (
                f"{expr}: {got!r} !~ live R {ref[expr]!r}"
            )
    else:
        for got, expr, fb in checks:
            assert math.isclose(got, fb, rel_tol=rel_tol), (
                f"{expr}: {got!r} !~ R {fb!r}"
            )


def test_round_is_nmath_fround():
    """``round(x, digits)`` is nmath's ``fround``: the nearer of the two
    decimal neighbours (even on a tie), and ``x`` itself once
    ``log10|x| + digits`` passes 15, where Python's ``round`` and
    ``np.round`` both move it; ``np.round(0.15, 1)`` scales to an exact
    1.5 and rounds up, R keeps the nearer 0.1."""
    from hea import R

    _assert_r(
        [
            (
                R.R_round(472334156667358.25, 1),
                "round(472334156667358.25, 1)",
                472334156667358.25,
            ),
            (R.R_round(0.15, 1), "round(0.15, 1)", 0.1),
            (R.R_round(2.675, 2), "round(2.675, 2)", 2.67),
            (R.R_round(2.5), "round(2.5)", 2.0),
            (R.R_round(-1234.5678, -2), "round(-1234.5678, -2)", -1200.0),
            (R.R_round(1e-300, 302), "round(1e-300, 302)", 1e-300),
        ]
    )
    np.testing.assert_array_equal(
        R.R_round(np.array([0.125, 2.5, -1.5, np.inf]), 0), [0.0, 2.0, -2.0, np.inf]
    )


def test_one_argument_math_is_rs():
    """R's ``exp``, ``cos``, ``log1p``, ... are ``math1_ari``'s: the fixed
    point's exact value (``sin(-0)`` is +0, ``cosh(0)`` 1), the series'
    first terms below the wrapper's bound (``cos`` is ``1 - x*x*0.5``,
    ``exp`` is ``1 + x``), the incoming NaN kept; the same for a scalar, an
    array of any shape and a polars column, whose nulls stay null."""
    from hea import R
    from hea._rmath1 import r_cos, r_cosh, r_exp, r_sin

    x = 1e-5
    assert r_cos(x) == 1.0 - x * x * 0.5
    assert r_exp(1e-9) == 1.0 + 1e-9
    assert math.copysign(1.0, r_sin(-0.0)) == 1.0
    assert r_cosh(0.0) == 1.0 and isinstance(r_exp(0.5), np.float64)
    m = np.array([[x, -0.0], [np.nan, 3.0]])
    got = r_cos(m)
    assert got.shape == (2, 2) and np.isnan(got[1, 0])
    assert got[0, 0] == 1.0 - x * x * 0.5 and got[0, 1] == 1.0
    s = pl.Series("v", [1e-10, None, 0.5])
    out = R.log1p(s)
    assert out.null_count() == 1
    assert math.isclose(out[0], 9.9999999995e-11, rel_tol=4e-16)
    assert math.isclose(R.expm1(s)[0], 1.00000000005e-10, rel_tol=4e-16)
    df = pl.DataFrame({"v": [x, None]}).select(c=R.cos(pl.col("v")))
    assert df["c"].to_list() == [1.0 - x * x * 0.5, None]


def test_dnorm_pnorm_qnorm():
    _assert_r(
        [
            (dnorm(0), "dnorm(0)", 0.3989422804014327),
            (pnorm(1.96), "pnorm(1.96)", 0.97500210485177963),
            (qnorm(0.975), "qnorm(0.975)", 1.9599639845400536),
        ]
    )


def test_pnorm_lower_tail_false():
    _assert_r(
        [
            (
                pnorm(1.96, lower_tail=False),
                "pnorm(1.96, lower.tail=FALSE)",
                0.024997895148220428,
            )
        ]
    )


def test_qnorm_lower_tail_false():
    _assert_r(
        [
            (
                qnorm(0.025, lower_tail=False),
                "qnorm(0.025, lower.tail=FALSE)",
                1.9599639845400538,
            )
        ]
    )


def test_t_distribution():
    _assert_r(
        [
            (qt(0.975, df=10), "qt(0.975, df=10)", 2.2281388519862739),
            (pt(2, df=10), "pt(2, df=10)", 0.96330598261462974),
        ]
    )


def test_chisq_distribution():
    _assert_r(
        [
            (qchisq(0.95, df=1), "qchisq(0.95, df=1)", 3.841458820694124),
            (
                pchisq(3.841458821, df=1),
                "pchisq(3.841458821, df=1)",
                0.9500000000091211,
            ),
        ]
    )


def test_f_distribution():
    _assert_r(
        [
            (qf(0.95, 2, 10), "qf(0.95, 2, 10)", 4.1028210151304005),
            (pf(4.102821, 2, 10), "pf(4.102821, 2, 10)", 0.94999999958445847),
        ]
    )


def test_tukey_studentized_range():
    _assert_r(
        [
            (
                float(_nm.ptukey(3.5, 1, 4, 20, True, False)),
                "ptukey(3.5, 4, 20)",
                0.90504154945144333,
            ),
            (
                float(_nm.ptukey(3.5, 1, 4, 20, False, False)),
                "ptukey(3.5, 4, 20, lower.tail=FALSE)",
                0.094958450548556672,
            ),
            (
                float(_nm.ptukey(3.5, 2, 4, 20, True, False)),
                "ptukey(3.5, 4, 20, nranges=2)",
                0.82597563005997021,
            ),
            (
                float(_nm.qtukey(0.95, 1, 4, 20, True, False)),
                "qtukey(0.95, 4, 20)",
                3.9582934614503928,
            ),
            (
                float(_nm.qtukey(0.99, 1, 6, 30, True, False)),
                "qtukey(0.99, 6, 30)",
                5.2418260490366073,
            ),
        ]
    )


def test_noncentral_t_f_chisq():
    _assert_r(
        [
            (
                float(_nm.pnt(2, 10, 1, True, False)),
                "pt(2, 10, ncp=1)",
                0.80761156253031108,
            ),
            (
                float(_nm.qnt(0.9, 10, 1, True, False)),
                "qt(0.9, 10, ncp=1)",
                2.5260798970603702,
            ),
            (float(_nm.dnt(2, 10, 1, False)), "dt(2, 10, ncp=1)", 0.22542404659006754),
            (
                float(_nm.pnf(3, 4, 20, 5, True, False)),
                "pf(3, 4, 20, ncp=5)",
                0.70573017245554626,
            ),
            (
                float(_nm.qnf(0.9, 4, 20, 5, True, False)),
                "qf(0.9, 4, 20, ncp=5)",
                4.7522167215545368,
            ),
            (
                float(_nm.pnchisq(10, 5, 3, True, False)),
                "pchisq(10, 5, ncp=3)",
                0.71723684643114338,
            ),
            (
                float(_nm.dnchisq(10, 5, 3, False)),
                "dchisq(10, 5, ncp=3)",
                0.061806315927121186,
            ),
            (
                float(_nm.qnchisq(0.9, 5, 3, True, False)),
                "qchisq(0.9, 5, ncp=3)",
                14.322122198979427,
            ),
        ]
    )


def test_noncentral_tukey_hyper_rs_fast_path():
    cases = [
        (float(pt(2, 10, ncp=1)), 0.80761156253031108),
        (float(dt(2, 10, ncp=1)), 0.22542404659006754),
        (float(pf(3, 4, 20, ncp=5)), 0.70573017245554626),
        (float(pchisq(10, 5, ncp=3)), 0.71723684643114338),
        (float(dchisq(10, 5, ncp=3)), 0.061806315927121186),
        (float(qchisq(0.9, 5, ncp=3)), 14.322122198979427),
        (float(ptukey(3.5, 4, 20)), 0.90504154945144333),
        (float(qtukey(0.95, 4, 20)), 3.9582934614503928),
        (float(phyper(5, 20, 25, 15)), 0.22989638312676378),
        (float(dhyper(5, 20, 25, 15)), 0.14695170166964935),
    ]
    for got, ref in cases:
        assert math.isclose(got, ref, rel_tol=1e-9), f"{got!r} !~ R {ref!r}"


def test_signrank_wilcox_distributions():
    _assert_r(
        [
            (float(psignrank(10, 8)), "psignrank(10, 8)", 0.15625000000000003),
            (float(dsignrank(10, 8)), "dsignrank(10, 8)", 0.03125),
            (float(qsignrank(0.975, 12)), "qsignrank(0.975, 12)", 64.0),
            (float(pwilcox(20, 6, 8)), "pwilcox(20, 6, 8)", 0.33100233100233101),
            (float(dwilcox(20, 6, 8)), "dwilcox(20, 6, 8)", 0.044622044622044624),
            (float(qwilcox(0.1, 10, 10)), "qwilcox(0.1, 10, 10)", 33.0),
        ]
    )


def test_cauchy_logis_lnorm_weibull_geom():
    _assert_r(
        [
            (float(dcauchy(1.5, 0, 2)), "dcauchy(1.5, 0, 2)", 0.10185916357881301),
            (float(pcauchy(1.5, 0, 2)), "pcauchy(1.5, 0, 2)", 0.70483276469913347),
            (float(qcauchy(0.9, 0, 2)), "qcauchy(0.9, 0, 2)", 6.1553670743505089),
            (float(dlogis(1.0)), "dlogis(1)", 0.19661193324148188),
            (float(plogis(1.0)), "plogis(1)", 0.7310585786300049),
            (float(qlogis(0.8)), "qlogis(0.8)", 1.3862943611198908),
            (float(dlnorm(2.0)), "dlnorm(2)", 0.15687401927898109),
            (float(plnorm(2.0)), "plnorm(2)", 0.75589140421441725),
            (float(qlnorm(0.9)), "qlnorm(0.9)", 3.6022244792791591),
            (
                float(dweibull(1.5, 2, 1.3)),
                "dweibull(1.5, 2, 1.3)",
                0.46884775144958446,
            ),
            (
                float(pweibull(1.5, 2, 1.3)),
                "pweibull(1.5, 2, 1.3)",
                0.73588243335006742,
            ),
            (float(qweibull(0.9, 2, 1.3)), "qweibull(0.9, 2, 1.3)", 1.9726552682006904),
            (float(dgeom(3, 0.4)), "dgeom(3, 0.4)", 0.086399999999999991),
            (float(pgeom(3, 0.4)), "pgeom(3, 0.4)", 0.87040000000000006),
            (float(qgeom(0.9, 0.4)), "qgeom(0.9, 0.4)", 4.0),
        ]
    )


def test_nbinom_qhyper():
    _assert_r(
        [
            (float(dnbinom(3, 5, 0.4)), "dnbinom(3, 5, 0.4)", 0.077414399999999994),
            (float(dnbinom(3, 5, mu=8)), "dnbinom(3, 5, mu=8)", 0.068650105431054348),
            (float(pnbinom(3, 5, 0.4)), "pnbinom(3, 5, 0.4)", 0.17367040000000014),
            (float(pnbinom(3, 5, mu=8)), "pnbinom(3, 5, mu=8)", 0.15077356023716559),
            (float(qnbinom(0.9, 5, 0.4)), "qnbinom(0.9, 5, 0.4)", 13.0),
            (float(qnbinom(0.9, 5, mu=8)), "qnbinom(0.9, 5, mu=8)", 14.0),
            (
                float(dnbinom(3, 5, 0.4, log=True)),
                "dnbinom(3, 5, 0.4, log=TRUE)",
                -2.558582469179334,
            ),
            (
                float(pnbinom(10, 5, 0.4, lower_tail=False)),
                "pnbinom(10, 5, 0.4, lower.tail=FALSE)",
                0.2172777056501759,
            ),
            (float(qhyper(0.9, 20, 25, 15)), "qhyper(0.9, 20, 25, 15)", 9.0),
            (float(qhyper(0.5, 8, 14, 9)), "qhyper(0.5, 8, 14, 9)", 3.0),
        ]
    )


def test_r_generators_cauchy_weibull_geom():
    set_seed(42)
    assert float(rcauchy(3, 1, 2)[0]) == pytest.approx(0.45155182574632846, rel=1e-12)
    set_seed(13)
    assert float(rweibull(3, 1.7, 2.3)[0]) == pytest.approx(
        1.2236370854093777, rel=1e-12
    )
    set_seed(101)
    assert rgeom(4, 0.08).astype(int).tolist() == [7, 23, 9, 9]


def test_pbirthday_qbirthday_dmultinom():
    _assert_r(
        [
            (float(pbirthday(23)), "pbirthday(23)", 0.5072972343239854),
            (
                float(pbirthday(10, 365, 3)),
                "pbirthday(10, 365, 3)",
                0.0012248510714326258,
            ),
            (float(qbirthday(0.5)), "qbirthday(0.5)", 23.0),
            (float(qbirthday(0.9, 365, 3)), "qbirthday(0.9, 365, 3)", 135.0),
            (
                float(dmultinom([1, 2, 3], prob=[0.2, 0.3, 0.5])),
                "dmultinom(c(1,2,3), prob=c(0.2,0.3,0.5))",
                0.13499999999999993,
            ),
            (
                float(dmultinom([1, 2, 3], prob=[0.2, 0.3, 0.5], log=True)),
                "dmultinom(c(1,2,3), prob=c(0.2,0.3,0.5), log=TRUE)",
                -2.002480500543708,
            ),
        ]
    )


def test_psmirnov_qsmirnov():
    _assert_r(
        [
            (float(psmirnov(0.5, (5, 8))), "psmirnov(0.5, c(5,8))", 0.6837606837606837),
            (
                float(psmirnov(0.4, (5, 8), alternative="greater")),
                "psmirnov(0.4, c(5,8), alternative='greater')",
                0.7016317016317015,
            ),
            (
                float(psmirnov(0.5, (5, 8), lower_tail=False)),
                "psmirnov(0.5, c(5,8), lower.tail=FALSE)",
                0.3162393162393162,
            ),
            (
                float(psmirnov(0.5, (12, 15), exact=False)),
                "psmirnov(0.5, c(12,15), exact=FALSE)",
                0.9286552524988926,
            ),
            (
                float(psmirnov(0.5, (5, 5), z=[1, 1, 2, 3, 3, 4, 5, 6, 7, 7])),
                "psmirnov(0.5, c(5,5), z=c(1,1,2,3,3,4,5,6,7,7))",
                0.6428571428571428,
            ),
            (float(qsmirnov(0.95, (5, 8))), "qsmirnov(0.95, c(5,8))", 0.75),
        ]
    )


def test_r_generators_nbinom_hyper_rank():
    set_seed(42)
    assert rnbinom(6, 5, prob=0.4).astype(int).tolist() == [9, 4, 8, 7, 4, 4]
    set_seed(7)
    assert rnbinom(6, 5, mu=3).astype(int).tolist() == [3, 1, 5, 0, 0, 7]
    set_seed(42)
    assert rhyper(8, 20, 25, 15).astype(int).tolist() == [9, 9, 6, 8, 7, 7, 8, 5]
    set_seed(42)
    assert rsignrank(5, 8).astype(int).tolist() == [25, 20, 25, 27, 21]
    set_seed(42)
    assert rwilcox(5, 6, 8).astype(int).tolist() == [17, 15, 15, 11, 39]


def test_r_multinom_2dtable_wishart_smirnov():
    set_seed(42)
    assert rmultinom(4, 10, [0.2, 0.3, 0.5]).tolist() == [
        [4, 1, 2, 3],
        [4, 5, 3, 1],
        [2, 4, 5, 6],
    ]
    set_seed(7)
    tabs = r2dtable(2, [3, 2], [2, 3])
    assert [t.tolist() for t in tabs] == [[[0, 3], [2, 0]], [[1, 2], [1, 1]]]
    set_seed(101)
    assert rsmirnov(6, (5, 8)).tolist() == pytest.approx(
        [0.25, 0.4, 0.4, 0.2, 0.3, 0.675]
    )
    set_seed(7)
    w = rWishart(1, 5, [[2.0, 0.5], [0.5, 1.0]])[:, :, 0]
    assert w.ravel().tolist() == pytest.approx(
        [26.17012340132881, 10.434953805570906, 10.434953805570906, 4.8473550148401925]
    )


def test_binom():
    assert float(dbinom(3, 10, 0.5)) == pytest.approx(0.1171875)
    assert float(pbinom(3, 10, 0.5)) == pytest.approx(176 / 1024)


def test_poisson_with_lambda_keyword():
    _assert_r(
        [
            (float(dpois(2, lambda_=3)), "dpois(2, 3)", 0.22404180765538773),
            (float(ppois(2, lambda_=3)), "ppois(2, 3)", 0.42319008112684348),
        ]
    )


def test_uniform_exp_gamma_beta():
    assert float(punif(0.3)) == pytest.approx(0.3)
    assert float(qexp(0.5)) == pytest.approx(np.log(2), rel=1e-6)
    _assert_r(
        [
            (
                float(pgamma(1, shape=2, rate=1)),
                "pgamma(1, shape=2, rate=1)",
                0.26424111765711528,
            ),
            (float(pbeta(0.5, 2, 5)), "pbeta(0.5, 2, 5)", 0.890625),
        ]
    )


def test_set_seed_reproducible():
    set_seed(42)
    a = rnorm(5)
    set_seed(42)
    b = rnorm(5)
    np.testing.assert_array_equal(a, b)


def test_rnorm_size_and_params():
    set_seed(0)
    out = rnorm(1000, mean=10, sd=2)
    assert len(out) == 1000
    assert abs(np.mean(out) - 10) < 0.5
    assert abs(np.std(out, ddof=1) - 2) < 0.5


def test_rmersenne_family_samplers_match_r():
    """``RMersenneTwister``'s nmath samplers (exp_rand / rgamma / rpois /
    rbinom / rnbinom) are bit-exact vs R's ``set.seed(); r*()`` — the basis for
    byte-exact ``simulate.merMod`` / ``bootMer``. References from R 4.x."""
    from hea.R.rng import RMersenneTwister as MT

    def f(seed, fn, k):
        r = MT(seed)
        return [fn(r) for _ in range(k)]

    np.testing.assert_allclose(
        f(1, lambda r: r.exp_rand(), 5),
        [
            0.755181833128345,
            1.181642779107106,
            0.145706726703793,
            0.139795261868498,
            0.436068625779175,
        ],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        f(2, lambda r: r.rgamma(3, 2), 5),
        [
            2.56593501810152,
            2.42084845343624,
            2.06431284019708,
            5.40513641980691,
            3.00717049677133,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        f(3, lambda r: r.rgamma(0.4), 5),
        [
            0.01631525060736624,
            0.12958103428420428,
            0.00772927389486502,
            0.00584445661994953,
            1.22420510697687734,
        ],
        rtol=1e-9,
    )
    assert [int(x) for x in f(4, lambda r: r.rpois(3.0), 8)] == [3, 0, 2, 2, 4, 2, 4, 5]
    assert [int(x) for x in f(5, lambda r: r.rpois(25.0), 8)] == [
        20,
        22,
        25,
        33,
        21,
        25,
        20,
        25,
    ]
    assert [int(x) for x in f(6, lambda r: r.rbinom(10, 0.3), 8)] == [
        3,
        5,
        2,
        2,
        4,
        6,
        6,
        4,
    ]
    assert [int(x) for x in f(7, lambda r: r.rbinom(200, 0.4), 8)] == [
        82,
        76,
        76,
        78,
        81,
        85,
        90,
        70,
    ]
    assert [int(x) for x in f(8, lambda r: r.rnbinom(2, 5), 8)] == [
        4,
        5,
        6,
        0,
        8,
        2,
        5,
        13,
    ]


def test_rmersenne_composed_families_match_r():
    """``RMersenneTwister``'s composed continuous families (rchisq/rt/rf central,
    Cheng's rbeta BB+BC) and weighted ``sample_prob`` (ProbSample[No]Replace +
    Walker alias) are bit-exact vs R's ``set.seed(); r*()`` / ``sample(prob=)``.
    References from R 4.6.0 (Rejection sample.kind)."""
    from hea.R.rng import RMersenneTwister as MT

    def f(seed, fn, k):
        r = MT(seed)
        return [fn(r) for _ in range(k)]

    np.testing.assert_allclose(
        f(1, lambda r: r.rchisq(3), 8),
        [
            0.94331456701213001,
            5.5437815656796143,
            5.3543968318754569,
            2.9152466284968503,
            5.0531907965078293,
            3.7492110953605073,
            3.3173247857629455,
            1.4358542591922681,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(1, lambda r: r.rchisq(3, 2.5), 8),
        [
            1.4007473814073526,
            5.3543968318754569,
            4.5570610095050101,
            5.6340352822938744,
            3.092611107839025,
            1.4629708539445847,
            5.7511096054004343,
            8.7129370516950448,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(1, lambda r: r.rt(4), 8),
        [
            -0.67291659996486219,
            -0.5843383715604018,
            0.57211571515607695,
            -0.34111699754345642,
            -0.21805345233165202,
            0.60311428389395705,
            -0.41526835800270151,
            -0.013495013427469081,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(1, lambda r: r.rf(4, 7), 8),
        [
            0.25307567624745586,
            1.6113499786337722,
            1.5400491076567895,
            1.6052631863861921,
            0.58985814242435342,
            0.69212578066138286,
            0.23118802715891759,
            0.84371345838504663,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(2, lambda r: r.rbeta(2, 3), 6),
        [
            0.20153661209123486,
            0.44718349735790824,
            0.16045907961851755,
            0.3800521727916239,
            0.4336392373583321,
            0.58685628551895686,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(2, lambda r: r.rbeta(3, 2), 6),
        [
            0.79846338790876514,
            0.5528165026420917,
            0.83954092038148243,
            0.61994782720837605,
            0.56636076264166801,
            0.4131437144810432,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(3, lambda r: r.rbeta(0.5, 0.8), 6),
        [
            0.61473057792667174,
            0.21442516685532181,
            0.96858430275314145,
            0.25050089115849417,
            0.36212582276500171,
            0.32241222305695116,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        f(4, lambda r: r.rbeta(1, 3), 6),
        [
            0.19073474794599599,
            0.44489425584764741,
            0.070961268480035325,
            0.11254197198550225,
            0.017583976693441462,
            0.097764348433268394,
        ],
        rtol=1e-9,
    )
    p = np.array([0.30, 0.11, 0.24, 0.05, 0.19, 0.07])
    assert [int(x) + 1 for x in MT(5).sample_prob(p, 10, replace=True)] == [
        1,
        5,
        6,
        1,
        1,
        5,
        3,
        2,
        4,
        1,
    ]
    assert [int(x) + 1 for x in MT(6).sample_prob(p, 4, replace=False)] == [5, 4, 1, 3]
    assert [
        int(x) + 1
        for x in MT(9).sample_prob(np.arange(1, 251, dtype=float), 8, replace=True)
    ] == [187, 248, 152, 249, 227, 30, 232, 232]


def test_public_r_surface_routes_through_mersenne_twister():
    """``set_seed`` + ``runif``/``rnorm``/``sample``/``rpois``/``rgamma``/
    ``rbinom``/``rexp`` now draw from R's bit-exact MT stream (subsystem A),
    not numpy. Proven two ways: (1) ``runif``/``rnorm`` match R's canonical
    ``set.seed(1)`` reference values; (2) every routed function reproduces a
    fresh ``RMersenneTwister(seed)`` draw, and all share ONE advancing stream
    like R's global RNG."""
    from hea.R import rbeta, rbinom, rchisq, rexp, rf, rgamma, rpois, rt, runif, sample
    from hea.R.rng import RMersenneTwister as MT

    set_seed(1)
    np.testing.assert_allclose(
        runif(5), [0.2655087, 0.3721239, 0.5728534, 0.9082078, 0.2016819], rtol=1e-6
    )
    set_seed(1)
    np.testing.assert_allclose(
        rnorm(5), [-0.6264538, 0.1836433, -0.8356286, 1.5952808, 0.3295078], rtol=1e-6
    )

    def draws(seed, fn, k):
        r = MT(seed)
        return np.array([fn(r) for _ in range(k)])

    set_seed(11)
    np.testing.assert_array_equal(runif(4), MT(11).unif_rand(4))
    set_seed(11)
    np.testing.assert_array_equal(rnorm(4), MT(11).rnorm(4))
    set_seed(11)
    np.testing.assert_array_equal(rpois(6, 3.0), draws(11, lambda r: r.rpois(3.0), 6))
    set_seed(12)
    np.testing.assert_array_equal(
        rgamma(5, 2.0, scale=1.5), draws(12, lambda r: r.rgamma(2.0, scale=1.5), 5)
    )
    set_seed(13)
    np.testing.assert_array_equal(
        rbinom(7, 20, 0.3), draws(13, lambda r: r.rbinom(20, 0.3), 7)
    )
    set_seed(14)
    np.testing.assert_array_equal(
        rexp(5, 2.0), draws(14, lambda r: r.exp_rand() / 2.0, 5)
    )

    vals = np.arange(1, 11)
    set_seed(2)
    np.testing.assert_array_equal(sample(vals), vals[MT(2).sample_int(10, 10)])

    set_seed(99)
    u, p = runif(2), rpois(3, 4.0)
    r = MT(99)
    np.testing.assert_array_equal(u, r.unif_rand(2))
    np.testing.assert_array_equal(p, np.array([r.rpois(4.0) for _ in range(3)]))

    def mt_draws(seed, fn, k):
        r = MT(seed)
        return np.array([fn(r) for _ in range(k)])

    set_seed(1)
    np.testing.assert_allclose(
        rt(8, 4),
        [
            -0.67291659996486219,
            -0.5843383715604018,
            0.57211571515607695,
            -0.34111699754345642,
            -0.21805345233165202,
            0.60311428389395705,
            -0.41526835800270151,
            -0.013495013427469081,
        ],
        rtol=1e-9,
    )
    set_seed(2)
    np.testing.assert_allclose(
        rbeta(6, 2, 3),
        [
            0.20153661209123486,
            0.44718349735790824,
            0.16045907961851755,
            0.3800521727916239,
            0.4336392373583321,
            0.58685628551895686,
        ],
        rtol=1e-9,
    )
    set_seed(9)
    np.testing.assert_array_equal(
        sample(250, 8, replace=True, prob=list(range(1, 251))),
        [187, 248, 152, 249, 227, 30, 232, 232],
    )
    set_seed(7)
    np.testing.assert_array_equal(rchisq(5, 3), mt_draws(7, lambda r: r.rchisq(3), 5))
    set_seed(8)
    np.testing.assert_array_equal(rf(5, 4, 7), mt_draws(8, lambda r: r.rf(4, 7), 5))

    set_seed(123)
    a = np.random.random()
    set_seed(123)
    b = np.random.random()
    assert a != b


def test_rgenerator_family_rd_matches_r():
    """``RGenerator`` (numpy-Generator facade over ``RMersenneTwister``) drives
    ``family.py``'s ``rd`` hooks bit-exactly vs R's ``set.seed(k); family$rd(...)``
    — the basis for R-exact ``qq.gam(rep>0)``. References from R 4.6.0 / mgcv.
    Covers all ten built-in families: gaussian, Gamma, poisson, binomial,
    gaulss, shash, negbin, scat, inverse.gaussian (mgcv ``rig``) and tweedie
    (per-jump ``rTweedie``)."""
    from hea import family as F
    from hea.R.rng import RGenerator

    mu = np.array([0.5, 1.5, 3.0, 6.0, 10.0])
    wt = np.array([1, 1, 2, 1, 3.0])
    mu2 = np.column_stack([[0.5, 1.5, 3, 6, 10], [0.8, 1.2, 1.5, 0.9, 2.0]])
    mu4 = np.column_stack(
        [
            [0.5, 1.5, 3, 6, 10],
            [-0.2, 0.1, 0.3, 0, 0.2],
            [0.1, -0.1, 0.2, 0, 0.3],
            [-0.3, 0, 0.1, 0.2, -0.1],
        ]
    )

    def chk(got, ref):
        np.testing.assert_allclose(np.asarray(got, float), ref, rtol=1e-9, atol=1e-12)

    chk(F.Poisson().rd(RGenerator(1), mu, wt, 1.0), [0, 1, 3, 9, 7])
    chk(
        F.Gamma().rd(RGenerator(1), mu, wt, 0.7),
        [
            0.148055784081653,
            2.78469406100319,
            5.37491660494231,
            5.75866952765452,
            16.3564500353662,
        ],
    )
    chk(
        F.Gaussian().rd(RGenerator(1), mu, wt, 2.0),
        [
            -0.385939475352115,
            1.75971087975415,
            2.16437138758995,
            8.2560677461767,
            10.2690419690764,
        ],
    )
    chk(
        F.Binomial().rd(
            RGenerator(1),
            np.array([0.2, 0.5, 0.8, 0.3, 0.6]),
            np.array([1, 2, 3, 1, 4.0]),
            1.0,
        ),
        [0, 0.5, 0.666666666666667, 1, 0.75],
    )
    chk(
        F.gaulss().rd(RGenerator(1), mu2, wt, 1.0),
        [
            -0.283067263427916,
            1.6530361035184,
            2.60608089440757,
            7.77253422459755,
            10.0951207003788,
        ],
    )
    chk(
        F.shash().rd(RGenerator(1), mu4, wt, 1.0),
        [
            0.0675404284664644,
            1.02120881215142,
            3.52687189173171,
            7.24982044353249,
            9.4132951645412,
        ],
    )
    chk(F.nb(theta=2.0).rd(RGenerator(1), mu, wt, 1.0), [1, 1, 1, 3, 6])
    chk(
        F.Scat(theta=(4.0, 1.5)).rd(RGenerator(1), mu, wt, 1.0),
        [
            -0.509374899947293,
            0.623492442659397,
            3.85817357273412,
            5.48832450368482,
            9.67291982150252,
        ],
    )

    chk(
        F.InverseGaussian().rd(RGenerator(1), mu, wt, 0.5),
        [
            0.366005266522837,
            1.2796574965637,
            1.12218739016413,
            0.62960207413193,
            20.5664902471926,
        ],
    )
    chk(
        F.Tweedie(p=1.5).rd(RGenerator(1), mu, wt, 2.0),
        [0, 2.21006742517074, 3.56580988134542, 6.63216281011408, 2.46511332727586],
    )


def test_rmvn_matches_r():
    """``RMersenneTwister.rmvn`` (port of ``mgcv::rmvn``) reproduces R's
    ``set.seed(k); mgcv::rmvn(n, mu, V)`` draws. The pivoted-Cholesky root
    (``mroot``, via LAPACK ``dpstrf``) and the column-major ``rnorm(p*n)`` draw
    order are bit-exact; only the trailing ``R %*% Z`` GEMM is BLAS-bound, so
    the vector-``mu`` ``n==1`` branch is bit-identical and ``n>1`` matches to
    machine precision. Reference: ``set.seed(101)`` in R 4.x / mgcv 1.9-4.
    """
    from hea.R.rng import RGenerator, RMersenneTwister

    V = np.array([[2.0, 0.3, -0.4], [0.3, 1.5, 0.2], [-0.4, 0.2, 1.0]])
    mu = np.array([10.0, -5.0, 2.5])

    A_R = np.array(
        [
            [-0.46108522671538527, 0.59723538372992691, -0.4195265282782813],
            [0.30315005420217234, 0.42033284459609094, 1.1035833980527343],
        ]
    )
    A = RMersenneTwister(101).rmvn(2, np.zeros(3), V)
    assert A.shape == (2, 3)
    np.testing.assert_allclose(A, A_R, rtol=0, atol=1e-13)

    b_R = np.array([9.5389147732846151, -4.4027646162700727, 2.0804734717217186])
    b = RMersenneTwister(101).rmvn(1, mu, V)
    assert b.shape == (3,)
    assert np.array_equal(b, b_R), "n=1 vector-mu rmvn must be bit-identical to R"

    sim = RGenerator(101).multivariate_normal(np.zeros(3), V, size=2)
    np.testing.assert_allclose(sim, A_R, rtol=0, atol=1e-13)
    v = RGenerator(101).multivariate_normal(mu, V)  # size=None -> (p,)
    assert v.shape == (3,) and np.array_equal(v, b_R)


@pytest.fixture(scope="module")
def gala():
    return hea.data("gala", package="faraway")


@pytest.fixture(scope="module")
def m_lm(gala):
    return hea.models.lm("Species ~ Area + Elevation", gala)


@pytest.fixture(scope="module")
def m_glm(gala):
    return hea.models.glm(
        "Species ~ Area + Elevation", gala, family=hea.family.poisson()
    )


@pytest.fixture(scope="module")
def m_gam():
    mt = hea.data("mtcars", package="R")
    return hea.models.gam("mpg ~ s(wt) + s(hp)", mt)


@pytest.fixture(scope="module")
def m_lme():
    sleep = hea.data("sleepstudy", package="lme4")
    return hea.models.gmm("Reaction ~ Days + (Days|Subject)", sleep)


def test_coef_returns_named_vector(m_lm):
    c = coef(m_lm)
    from hea.R import NamedVector

    assert isinstance(c, NamedVector)
    assert set(c.names) == {"(Intercept)", "Area", "Elevation"}
    assert c["Area"] == c[1]["Area"]
    assert all(isinstance(v, float) for v in c.values.tolist())


def test_coefficients_alias(m_lm):
    a, b = coefficients(m_lm), coef(m_lm)
    assert a.names == b.names
    assert (a.values == b.values).all()


def test_coef_works_on_glm_gam_lme(m_glm, m_gam, m_lme):
    assert "(Intercept)" in coef(m_glm)
    assert "(Intercept)" in coef(m_gam)
    c = coef(m_lme)
    assert isinstance(c, dict) and set(c) == {"Subject"}
    sub = c["Subject"]
    assert "(Intercept)" in sub.columns and "Days" in sub.columns


def test_fixef_equals_coef_for_non_mixed(m_lm):
    """For a non-mixed model fixef and coef coincide (both the fixed-effect
    NamedVector). For a gmm they differ — coef is the per-group
    coef.merMod dict; fixef is the fixed effects only."""
    a, b = fixef(m_lm), coef(m_lm)
    assert a.names == b.names
    assert (a.values == b.values).all()


def test_fixef_is_fixed_effects_only(m_lme):
    """gmm fixef() = fixed effects β̂ as a NamedVector — not the per-group
    coef.merMod dict."""
    from hea.R import NamedVector

    f = fixef(m_lme)
    assert isinstance(f, NamedVector)
    assert set(f.names) == {"(Intercept)", "Days"}


def test_ranef_returns_random_effects(m_lme):
    re = ranef(m_lme)
    assert re is not None  # actual structure left to the model


def test_ranef_raises_for_non_mixed(m_lm):
    with pytest.raises(TypeError, match="random effects"):
        ranef(m_lm)


def test_resid_shape_and_alias(m_lm):
    r = resid(m_lm)
    assert isinstance(r, np.ndarray)
    assert r.shape == (30,)
    np.testing.assert_array_equal(R_residuals(m_lm), r)


def test_resid_type_dispatch_glm(m_glm):
    """For glm/gam, ``type=`` dispatches via ``residuals_of()``."""
    dev = resid(m_glm)  # default = deviance
    pearson = resid(m_glm, type="pearson")
    response = resid(m_glm, type="response")
    assert dev.shape == pearson.shape == response.shape == (30,)
    assert not np.allclose(dev, response)


def test_resid_type_invalid_for_lm(m_lm):
    with pytest.raises(ValueError, match="not supported"):
        resid(m_lm, type="garbage")


def test_fitted_shape_matches_resid(m_lm, m_glm, m_gam, m_lme):
    for m in (m_lm, m_glm, m_gam, m_lme):
        f = fitted(m)
        r = resid(m)
        assert isinstance(f, np.ndarray)
        assert f.shape == r.shape


def test_fitted_values_alias(m_glm):
    np.testing.assert_array_equal(fitted_values(m_glm), fitted(m_glm))


def test_predict_dispatches_to_method(m_lm):
    out = R_predict(m_lm)
    assert isinstance(out, pl.DataFrame)
    np.testing.assert_array_almost_equal(out["fit"].to_numpy(), fitted(m_lm))


def test_confint_default_level_returns_cached(m_lm):
    out = confint(m_lm)
    assert isinstance(out, pl.DataFrame)
    assert out.shape[0] == 3


def test_confint_custom_level_lm_recomputes(m_lm):
    """``level=0.99`` is wider than ``level=0.95`` for lm."""
    ci_95 = confint(m_lm, level=0.95)
    ci_99 = confint(m_lm, level=0.99)
    assert ci_95.shape == ci_99.shape
    lo95 = ci_95[ci_95.columns[1]].to_numpy()
    hi95 = ci_95[ci_95.columns[2]].to_numpy()
    lo99 = ci_99[ci_99.columns[1]].to_numpy()
    hi99 = ci_99[ci_99.columns[2]].to_numpy()
    assert np.all(lo99 < lo95)
    assert np.all(hi99 > hi95)


def test_confint_dispatches_to_profile_object():
    """``confint(profile(fm))`` defers to the Profile's own ``.confint``,
    mirroring R's S3 ``confint.profile`` dispatch — the
    ``lme4::profile`` workflow Bates uses in the gmm book.
    """
    from hea import data
    from hea.models import gmm

    dye = data("Dyestuff")
    fm = gmm("Yield ~ 1 + (1 | Batch)", dye, REML=False)
    pr = fm.profile()
    out = confint(pr)
    assert isinstance(out, pl.DataFrame)
    assert set(out["parameter"].to_list()) == {".sig01", ".sigma", "(Intercept)"}
    ci99 = confint(pr, level=0.99)
    icpt95 = out.filter(pl.col("parameter") == "(Intercept)")
    icpt99 = ci99.filter(pl.col("parameter") == "(Intercept)")
    assert icpt99[icpt99.columns[1]][0] < icpt95[icpt95.columns[1]][0]
    assert icpt99[icpt99.columns[2]][0] > icpt95[icpt95.columns[2]][0]


def test_vcov_shape_lm_glm(m_lm, m_glm):
    assert vcov(m_lm).shape == (3, 3)
    assert vcov(m_glm).shape == (3, 3)


def test_vcov_gam_uses_Vp(m_gam):
    """gam's vcov is the Bayesian posterior ``Vp``."""
    V = vcov(m_gam)
    assert V.shape == m_gam.Vp.shape
    np.testing.assert_array_equal(V, m_gam.Vp)


def test_vcov_lme_returns_dataframe(m_lme):
    """gmm stores ``vcov_beta`` as a DataFrame with named cols."""
    V = vcov(m_lme)
    assert isinstance(V, pl.DataFrame)
    assert V.shape == (2, 2)


def test_logLik_matches_loglike(m_lm, m_glm, m_gam):
    for m in (m_lm, m_glm, m_gam):
        assert logLik(m) == pytest.approx(m.loglike)


def test_logLik_lme_REML_uses_minus_half_criterion(m_lme):
    """R's ``logLik.lmerMod(REML=TRUE) = -REML_criterion / 2``."""
    expected = -m_lme.REML_criterion / 2.0
    assert logLik(m_lme) == pytest.approx(expected)


def test_deviance_glm_gam(m_glm, m_gam):
    assert deviance(m_glm) == pytest.approx(m_glm.deviance)
    assert deviance(m_gam) == pytest.approx(m_gam.deviance)


def test_deviance_lm_falls_back_to_rss(m_lm):
    """``deviance.lm = sum(resid^2) = rss``."""
    assert deviance(m_lm) == pytest.approx(m_lm.rss)
    np.testing.assert_allclose(deviance(m_lm), float((resid(m_lm) ** 2).sum()))


def test_nobs(m_lm, m_glm, m_gam, m_lme):
    assert nobs(m_lm) == 30
    assert nobs(m_glm) == 30
    assert nobs(m_gam) == 32
    assert nobs(m_lme) == 180


def test_nobs_counts_nonzero_prior_weights():
    """``nobs.lm`` and ``nobs.glm`` (a gam's method too) are
    ``sum(w != 0)``: 8 of these 10 rows."""
    d = pl.DataFrame(
        {
            "y": [1.0, 2, 3, 4, 5, 6, 3, 2, 5, 4],
            "x": [1.0, 2, 3, 4, 5, 7, 2, 8, 3, 1],
        }
    )
    w = np.array([1.0, 0, 1, 1, 0, 1, 1, 1, 1, 1])
    pois = hea.family.poisson()
    assert nobs(hea.models.lm("y ~ x", d, weights=w)) == 8
    assert nobs(hea.models.glm("y ~ x", d, family=pois, weights=w)) == 8
    assert nobs(hea.models.gam("y ~ x", d, family=pois, weights=w)) == 8


def test_weights_working_is_the_fitters_object_weights():
    """``weights(gam or bam, "working")`` is what the fitting routine
    returned: Fisher weights ``w mu_eta^2 / V`` near the final fit for a
    Poisson gam and bam, padded with NA under ``na.exclude``, and nothing
    from a general family's gam.fit5."""
    from hea.R import weights

    rng = np.random.default_rng(4)
    x = rng.uniform(size=60)
    d = pl.DataFrame({"x": x, "c": rng.poisson(np.exp(1 + x)).astype(float)})
    w = np.tile([1.0, 2.0, 0.5], 20)
    pois = hea.family.poisson()
    for fit in (hea.models.gam, hea.models.bam):
        m = fit("c ~ s(x)", d, family=pois, weights=w)
        ww = weights(m, "working")
        assert ww.shape == (60,)
        np.testing.assert_allclose(ww, w * np.asarray(m.fitted_values), rtol=1e-6)
    dna = d.with_columns(
        x=pl.when(pl.int_range(pl.len()) == 7).then(None).otherwise(pl.col("x"))
    )
    m = hea.models.gam("c ~ s(x)", dna, family=pois, weights=w, na_action="exclude")
    ww = weights(m, "working")
    assert ww.shape == (60,) and np.isnan(ww[7]) and np.isfinite(np.delete(ww, 7)).all()
    gl = hea.models.gam(
        ["c ~ s(x)", "~ 1"], d, family=hea.family.gaulss(), method="REML"
    )
    assert weights(gl, "working") is None
    np.testing.assert_array_equal(weights(gl), np.ones(60))


def test_df_residual_lm(m_lm):
    assert df_residual(m_lm) == 27


def test_df_residual_raises_for_reml_lme(m_lme):
    """REML gmm fit has no defined residual df; we raise."""
    with pytest.raises(TypeError, match="residual df"):
        df_residual(m_lme)


def test_formula_returns_string(m_lm):
    assert R_formula(m_lm) == "Species ~ Area + Elevation"


def test_model_matrix_returns_design(m_lm):
    X = model_matrix(m_lm)
    assert isinstance(X, pl.DataFrame)
    assert X.columns == ["(Intercept)", "Area", "Elevation"]
    assert X.height == 30


def test_model_frame_returns_data(m_lm, gala):
    """``model.frame()`` returns the original data passed at fit time."""
    assert model_frame(m_lm) is gala


def test_AIC_single_model_returns_scalar(m_lm):
    assert R_AIC(m_lm) == pytest.approx(m_lm.AIC)
    assert isinstance(R_AIC(m_lm), float)


def test_BIC_single_model_returns_scalar(m_lm):
    assert R_BIC(m_lm) == pytest.approx(m_lm.BIC)
    assert isinstance(R_BIC(m_lm), float)


def test_AIC_multiple_models_returns_table(gala):
    m1 = hea.models.lm("Species ~ Area", gala)
    m2 = hea.models.lm("Species ~ Area + Elevation", gala)
    out = R_AIC(m1, m2)
    assert isinstance(out, pl.DataFrame)
    assert out.height == 2
    assert "df" in out.columns
    assert "AIC" in out.columns
    label_col = out[""]
    assert label_col.to_list() == ["m1", "m2"]


def test_AIC_no_args_raises():
    with pytest.raises(TypeError, match="at least one"):
        R_AIC()


def test_R_AIC_does_not_print_or_return_none(m_lm, capsys):
    """``hea.R.AIC`` must always return; never call ``print()``."""
    out = R_AIC(m_lm)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert out is not None


def test_hatvalues_sum_to_p_full_rank(m_lm):
    """For an unweighted full-rank lm, ``sum(h_ii) == p``."""
    assert hatvalues(m_lm).sum() == pytest.approx(m_lm.p)


def test_hatvalues_in_unit_interval(m_lm, m_glm, m_gam):
    for m in (m_lm, m_glm):
        h = hatvalues(m)
        assert (h >= -1e-9).all()
        assert (h <= 1 + 1e-9).all()
    h = influence(m_gam)  # influence.gam: the fit's hat
    assert (h >= -1e-9).all()
    assert (h <= 1 + 1e-9).all()


def test_rstandard_matches_cached_attribute(m_lm, m_glm):
    """rstandard.glm defaults to Pearson residuals (R 4.6.0)."""
    np.testing.assert_array_equal(rstandard(m_lm), m_lm.std_residuals)
    np.testing.assert_array_equal(rstandard(m_glm), m_glm.std_pearson_residuals)
    np.testing.assert_array_equal(
        rstandard(m_glm, type="deviance"), m_glm.std_dev_residuals
    )


def test_rstandard_pearson_dispatch(m_glm):
    np.testing.assert_array_equal(
        rstandard(m_glm, type="pearson"), m_glm.std_pearson_residuals
    )


def test_rstandard_invalid_type_raises(m_glm):
    with pytest.raises(ValueError, match="not recognized"):
        rstandard(m_glm, type="bogus")


def test_rstandard_algebraic_identity(m_lm):
    """``rstandard_i = e_i / (σ · √(1 − h_i))`` (unweighted lm)."""
    e = m_lm.residuals.to_series().to_numpy()
    h = hatvalues(m_lm)
    expected = e / (m_lm.sigma * np.sqrt(1 - h))
    np.testing.assert_allclose(rstandard(m_lm), expected, rtol=1e-10)


def test_rstudent_closed_form_matches_loo_refit(m_lm, gala):
    """Spot-check ``rstudent`` by refitting lm without observation 0."""
    rs_full = rstudent(m_lm)
    h = hatvalues(m_lm)
    e0 = m_lm.residuals.to_series().to_numpy()[0]
    h0 = h[0]

    gala_drop0 = gala.slice(1)  # drop first row
    m_drop0 = hea.models.lm("Species ~ Area + Elevation", gala_drop0)
    sigma_loo_0 = m_drop0.sigma  # σ from the leave-one-out fit

    expected_rs0 = e0 / (sigma_loo_0 * np.sqrt(1 - h0))
    assert rs_full[0] == pytest.approx(expected_rs0, rel=1e-8)


def test_rstudent_glm_returns_array(m_glm):
    """Used to raise NotImplementedError; now glm uses Williams' likelihood
    residual formula (matches ``rstudent.glm`` in R)."""
    out = rstudent(m_glm)
    assert isinstance(out, np.ndarray)
    assert out.shape == (30,)


def test_cooks_distance_matches_unified_formula_lm(m_lm):
    """``D_i = r_std_i^2 · h_i / ((1 − h_i) · p)`` for lm."""
    h = hatvalues(m_lm)
    r = rstandard(m_lm)
    expected = r**2 * h / ((1 - h) * m_lm.p)
    np.testing.assert_allclose(cooks_distance(m_lm), expected, rtol=1e-12)


def test_cooks_distance_glm_uses_pearson_and_sum_hat(m_glm):
    """``cooks.distance.glm = std_pearson^2 · h / ((1−h) · sum(h))``."""
    h = hatvalues(m_glm)
    rp = rstandard(m_glm, type="pearson")
    expected = rp**2 * h / ((1 - h) * h.sum())
    np.testing.assert_allclose(cooks_distance(m_glm), expected, rtol=1e-12)


def test_dffits_matches_rstudent_x_leverage_term(m_lm):
    """``DFFITS_i = r_i^* · √(h_i / (1 − h_i))``."""
    expected = rstudent(m_lm) * np.sqrt(hatvalues(m_lm) / (1 - hatvalues(m_lm)))
    np.testing.assert_allclose(dffits(m_lm), expected, rtol=1e-12)


def test_dfbetas_shape_and_columns(m_lm):
    out = dfbetas(m_lm)
    assert isinstance(out, pl.DataFrame)
    assert out.shape == (30, 3)
    assert out.columns == ["(Intercept)", "Area", "Elevation"]


def test_dfbetas_matches_loo_refit_first_obs(m_lm, gala):
    """Check ``dfbetas[0, j]`` against an actual leave-one-out refit."""
    out = dfbetas(m_lm).row(0)  # dfbetas for observation 0 across all coefs

    gala_drop0 = gala.slice(1)
    m_drop0 = hea.models.lm("Species ~ Area + Elevation", gala_drop0)
    bhat_full = coef(m_lm).values
    bhat_drop = coef(m_drop0).values
    delta = bhat_full - bhat_drop
    sigma_loo = m_drop0.sigma
    sd_j = np.sqrt(np.diag(m_lm.XtXinv))
    expected = delta / (sigma_loo * sd_j)

    np.testing.assert_allclose(np.array(out), expected, rtol=1e-8)


def test_influence_returns_dict_with_four_keys(m_lm):
    """lm.influence's components, in R's order and with R's names."""
    infl = influence(m_lm)
    assert list(infl.keys()) == ["hat", "coefficients", "sigma", "wt.res"]
    assert len(infl["hat"]) == 30
    assert len(infl["sigma"]) == 30
    assert len(infl["wt.res"]) == 30
    assert isinstance(infl["coefficients"], pl.DataFrame)
    assert infl["coefficients"].shape == (30, 3)


def test_influence_hat_matches_hatvalues(m_lm):
    np.testing.assert_array_equal(influence(m_lm)["hat"], hatvalues(m_lm))


def test_influence_sigma_at_obs0_matches_loo_refit(m_lm, gala):
    """``influence(m)['sigma'][0]`` should equal ``σ`` from the row-0-dropped fit."""
    sigma_full = influence(m_lm)["sigma"]
    m_drop0 = hea.models.lm("Species ~ Area + Elevation", gala.slice(1))
    assert sigma_full[0] == pytest.approx(m_drop0.sigma, rel=1e-8)


def test_dffits_glm_returns_array(m_glm):
    """glm uses ``p_i · √h_i / (σ_(-i) · (1−h_i))`` (R's ``dffits``)."""
    out = dffits(m_glm)
    assert out.shape == (30,)


def test_influence_glm_returns_dict(m_glm):
    """influence.glm: lm.influence's components, then pear.res and dev.res."""
    infl = influence(m_glm)
    assert list(infl.keys()) == [
        "hat",
        "coefficients",
        "sigma",
        "wt.res",
        "pear.res",
        "dev.res",
    ]


def test_weighted_lm_diagnostics_match_loo_refit(gala):
    """Closed-form weighted-lm diagnostics should match an actual
    leave-one-out refit to numerical precision."""
    rng = np.random.default_rng(0)
    w = rng.uniform(0.5, 2.0, gala.height)
    m_w = hea.models.lm("Species ~ Area + Elevation", gala, weights=w)

    m_drop0 = hea.models.lm("Species ~ Area + Elevation", gala.slice(1), weights=w[1:])
    b_full = coef(m_w).values
    b_drop = coef(m_drop0).values
    delta = b_full - b_drop

    e_drop = m_drop0.residuals.to_series().to_numpy()
    weighted_rss_drop = float(np.sum(w[1:] * e_drop * e_drop))
    sigma_loo_0 = np.sqrt(weighted_rss_drop / (m_w.n - m_w.p - 1))

    XtXinv = np.asarray(m_w.XtXinv)
    sd_j = np.sqrt(np.diag(XtXinv))
    expected_dfbetas_0 = delta / (sigma_loo_0 * sd_j)

    np.testing.assert_allclose(
        np.array(dfbetas(m_w).row(0)), expected_dfbetas_0, atol=1e-10
    )
    assert influence(m_w)["sigma"][0] == pytest.approx(sigma_loo_0, rel=1e-12)


def test_weighted_lm_rstudent_dffits_consistent(gala):
    """``DFFITS_i = rstudent_i · √(h_i / (1 - h_i))`` must hold for weighted lm."""
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 2.0, gala.height)
    m_w = hea.models.lm("Species ~ Area + Elevation", gala, weights=w)
    h = hatvalues(m_w)
    expected = rstudent(m_w) * np.sqrt(h / (1 - h))
    np.testing.assert_allclose(dffits(m_w), expected, rtol=1e-12)


def test_consolidation_preserved_existing_tests():
    """The existing stats.py functions still work after the move."""
    out = t_test([1.0, 2.0, 3.0, 4.0, 5.0], mu=3.0)
    assert isinstance(out, HTest)
    assert out.method == "One Sample t-test"
    assert out.p_value == pytest.approx(1.0)


def test_chisq_test_still_works():
    out = chisq_test([10, 10, 10, 10])
    assert isinstance(out, HTest)
    assert out.statistic["X-squared"] == pytest.approx(0.0)
    # observed, expected and the residuals R returns: the squared Pearson
    # residuals sum to the statistic, and a 2 x c table's standardized
    # residuals are equal and opposite down each column
    m = np.array([[12.0, 9.0, 8.0], [5.0, 3.0, 16.0]])
    r = chisq_test(m)
    np.testing.assert_array_equal(r.observed, m)
    np.testing.assert_allclose(r.expected.sum(axis=0), m.sum(axis=0))
    assert np.sum(r.residuals**2) == pytest.approx(r.statistic["X-squared"])
    np.testing.assert_allclose(r.stdres[0], -r.stdres[1])


def test_fisher_test_2x2_bit_exact_vs_r():
    """Fisher exact 2×2: p-value, conditional-MLE odds ratio, and CI all
    bit-exact to R (ported dhyper / phyper / uniroot). Note R's odds ratio is
    the conditional MLE, not scipy's sample ad/bc."""
    tbl = np.array([[8, 2], [1, 5]])
    res = fisher_test(tbl)
    assert res.method == "Fisher's Exact Test for Count Data"
    assert res.null_value == {"odds ratio": 1.0}
    _assert_r(
        [
            (
                res.p_value,
                "fisher.test(matrix(c(8,1,2,5),2,2))$p.value",
                0.034965034965034968,
            ),
            (
                res.estimate["odds ratio"],
                "fisher.test(matrix(c(8,1,2,5),2,2))$estimate",
                15.469687462886908,
            ),
            (
                res.conf_int[0],
                "fisher.test(matrix(c(8,1,2,5),2,2))$conf.int[1]",
                1.008849380396617,
            ),
            (
                res.conf_int[1],
                "fisher.test(matrix(c(8,1,2,5),2,2))$conf.int[2]",
                1049.7914461317548,
            ),
        ]
    )
    res_g = fisher_test(tbl, alternative="greater")
    _assert_r(
        [
            (
                res_g.p_value,
                'fisher.test(matrix(c(8,1,2,5),2,2), alternative="greater")$p.value',
                0.024475524475524479,
            )
        ]
    )


def test_fisher_test_from_two_vectors():
    """Passing parallel vectors should produce the same call as a 2x2 table."""
    x = ["a", "a", "a", "a", "b", "b"]
    y = ["x", "x", "x", "y", "x", "y"]
    res = fisher_test(x, y)
    assert isinstance(res, HTest)
    assert "odds ratio" in res.estimate


def test_fisher_test_exact_rxc_bit_exact_vs_r():
    """r×c Fisher **exact** p-value via the ported FEXACT network algorithm
    (src/fexact.c) — bit-exact to R's fisher.test(x)$p.value across shapes,
    sparsity, transposes, and zero cells."""
    r = fisher_test(np.array([[3, 5, 2], [7, 2, 8], [4, 6, 1]]))
    assert r.method == "Fisher's Exact Test for Count Data"
    assert not r.statistic and not r.parameter  # p-value-only, df = NA
    _assert_r(
        [
            (
                r.p_value,
                "fisher.test(matrix(c(3,5,2,7,2,8,4,6,1),3,3,byrow=TRUE))$p.value",
                0.07481072655669109,
            ),
            (
                fisher_test(np.array([[1, 9, 3], [8, 2, 4]])).p_value,
                "fisher.test(matrix(c(1,9,3,8,2,4),2,3,byrow=TRUE))$p.value",
                0.0068231106325061432,
            ),
            (
                fisher_test(np.array([[1, 8], [5, 3], [10, 1]])).p_value,
                "fisher.test(matrix(c(1,8,5,3,10,1),3,2,byrow=TRUE))$p.value",
                0.0010927377463923423,
            ),
            (
                fisher_test(
                    np.array([[10, 2, 3], [1, 8, 4], [2, 3, 9], [5, 1, 2]])
                ).p_value,
                "fisher.test(matrix(c(10,2,3,1,8,4,2,3,9,5,1,2),4,3,byrow=TRUE))$p.value",
                0.0016923070283238997,
            ),
            (
                fisher_test(
                    np.array(
                        [
                            [1, 8, 5, 4, 4, 2, 2],
                            [5, 3, 3, 4, 3, 1, 0],
                            [10, 1, 4, 0, 0, 0, 0],
                        ]
                    )
                ).p_value,
                (
                    "fisher.test(matrix(c(1,8,5,4,4,2,2,5,3,3,4,3,1,0,"
                    "10,1,4,0,0,0,0),3,7,byrow=TRUE))$p.value"
                ),
                0.0035599802033163706,
            ),
            (
                fisher_test(np.array([[0, 3, 2], [5, 1, 4], [2, 2, 6]])).p_value,
                "fisher.test(matrix(c(0,3,2,5,1,4,2,2,6),3,3,byrow=TRUE))$p.value",
                0.17749332374450155,
            ),
            (
                fisher_test(
                    np.array(
                        [[1, 2, 1, 0], [3, 3, 6, 1], [10, 10, 14, 9], [6, 7, 12, 11]]
                    )
                ).p_value,
                (
                    "fisher.test(matrix(c(1,2,1,0,3,3,6,1,10,10,14,9,6,7,12,11),"
                    "4,4,byrow=TRUE))$p.value"
                ),
                0.78268493896653246,
            ),
        ]
    )
    a = fisher_test(np.array([[1, 9, 3], [8, 2, 4]])).p_value
    b = fisher_test(np.array([[1, 8], [9, 2], [3, 4]])).p_value
    assert a == b


def test_fisher_test_exact_hybrid_vs_r():
    """r×c Fisher hybrid (asymptotic-χ²) p-value — bit-exact to R's
    fisher.test(x, hybrid=TRUE)."""
    m = np.array([[3, 5, 2], [7, 2, 8], [4, 6, 1]])
    r = fisher_test(m, hybrid=True)
    assert "hybrid using asym.chisq." in r.method
    _assert_r(
        [
            (
                r.p_value,
                (
                    "fisher.test(matrix(c(3,5,2,7,2,8,4,6,1),3,3,byrow=TRUE),"
                    "hybrid=TRUE)$p.value"
                ),
                0.07481072655669109,
            ),
        ]
    )


def test_fisher_test_exact_rejects_bad_input():
    with pytest.raises(ValueError, match="at least 2 rows"):
        fisher_test(np.array([[1, 2, 3]]))
    with pytest.raises(ValueError, match="nonnegative"):
        fisher_test(np.array([[1, -2, 3], [4, 5, 6]]))


def test_p_adjust_bit_exact_vs_r():
    p = [0.01, 0.015, 0.005, 0.04, 0.03, 0.2, 0.5, 0.001]
    pv = "c(0.01,0.015,0.005,0.04,0.03,0.2,0.5,0.001)"
    holm = p_adjust(p, "holm")
    homm = p_adjust(p, "hommel")
    hoch = p_adjust(p, "hochberg")
    bh = p_adjust(p, "BH")
    by = p_adjust(p, "BY")
    bonf = p_adjust(p, "bonferroni")
    pna = [0.01, float("nan"), 0.04, 0.03, float("nan"), 0.001]
    pnav = "c(0.01,NA,0.04,0.03,NA,0.001)"
    holm_na = p_adjust(pna, "holm")
    by10 = p_adjust(p, "BY", n=10)
    _assert_r(
        [
            (holm[0], f'p.adjust({pv},"holm")[1]', 0.0599999999999999978),
            (holm[2], f'p.adjust({pv},"holm")[3]', 0.0350000000000000033),
            (homm[0], f'p.adjust({pv},"hommel")[1]', 0.0500000000000000028),
            (homm[1], f'p.adjust({pv},"hommel")[2]', 0.0666666666666666657),
            (homm[4], f'p.adjust({pv},"hommel")[5]', 0.0899999999999999967),
            (hoch[1], f'p.adjust({pv},"hochberg")[2]', 0.0749999999999999972),
            (bh[0], f'p.adjust({pv},"BH")[1]', 0.0266666666666666649),
            (bh[5], f'p.adjust({pv},"BH")[6]', 0.2285714285714285643),
            (by[0], f'p.adjust({pv},"BY")[1]', 0.072476190476190472),
            (by[5], f'p.adjust({pv},"BY")[6]', 0.621224489795918378),
            (by[7], f'p.adjust({pv},"BY")[8]', 0.021742857142857144),
            (bonf[3], f'p.adjust({pv},"bonferroni")[4]', 0.3200000000000000067),
            (holm_na[0], f'p.adjust({pnav},"holm")[1]', 0.0299999999999999989),
            (holm_na[2], f'p.adjust({pnav},"holm")[3]', 0.0599999999999999978),
            (by10[0], f'p.adjust({pv},"BY",n=10)[1]', 0.097632275132275126),
        ]
    )
    assert math.isnan(holm_na[1]) and math.isnan(holm_na[4])
    assert np.array_equal(p_adjust(p, "fdr"), p_adjust(p, "BH"))
    assert np.array_equal(p_adjust([0.3], "holm"), np.array([0.3]))
    assert np.array_equal(
        p_adjust([0.02, 0.03], "hommel"), p_adjust([0.02, 0.03], "hochberg")
    )
    with pytest.raises(ValueError, match="one of"):
        p_adjust(p, "bogus")


def test_oneway_fligner_mood_quade_bit_exact_vs_r():
    OW = (
        "y<-c(23,25,21,30,28,35,33,31,40,42,38,29);"
        'g<-factor(c("a","a","a","a","b","b","b","b","c","c","c","c"))'
    )
    yv = [23.0, 25, 21, 30, 28, 35, 33, 31, 40, 42, 38, 29]
    gv = ["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]
    df = pl.DataFrame({"y": yv, "g": gv})
    ow = oneway_test("y ~ g", df)
    owe = oneway_test("y ~ g", df, var_equal=True)
    fl = fligner_test(np.array(yv), np.array(gv))
    md = mood_test([1.1, 2.3, 4.5, 6.7, 8.9, 3.2], [2.2, 3.3, 5.5, 7.7, 1.6, 9.9, 10.1])
    md2 = mood_test(
        [1.0, 2, 2, 3, 4, 4], [2.0, 3, 3, 4, 5, 5, 1], alternative="greater"
    )
    M = np.array(
        [
            [10.0, 12, 11, 9],
            [8, 7, 9, 6],
            [14, 15, 13, 12],
            [6, 5, 7, 8],
            [11, 13, 10, 9],
        ]
    )
    qd = quade_test(M)
    MQ = (
        "matrix(c(10,12,11,9, 8,7,9,6, 14,15,13,12, 6,5,7,8, 11,13,10,9),"
        "ncol=4, byrow=TRUE)"
    )
    x1 = "c(1.1,2.3,4.5,6.7,8.9,3.2)"
    y1 = "c(2.2,3.3,5.5,7.7,1.6,9.9,10.1)"
    _assert_r(
        [
            (
                ow.statistic["F"],
                f"{{{OW}; oneway.test(y~g)$statistic}}",
                6.7440675723575758,
            ),
            (
                ow.parameter["denom df"],
                f"{{{OW}; oneway.test(y~g)$parameter[2]}}",
                5.6748644038767537,
            ),
            (ow.p_value, f"{{{OW}; oneway.test(y~g)$p.value}}", 0.03165150611520811),
            (
                owe.statistic["F"],
                f"{{{OW}; oneway.test(y~g,var.equal=TRUE)$statistic}}",
                8.2995594713656384,
            ),
            (
                owe.p_value,
                f"{{{OW}; oneway.test(y~g,var.equal=TRUE)$p.value}}",
                0.0090589676833099844,
            ),
            (
                fl.statistic["Fligner-Killeen:med chi-squared"],
                f"{{{OW}; fligner.test(y,g)$statistic}}",
                0.16629686472457417,
            ),
            (fl.p_value, f"{{{OW}; fligner.test(y,g)$p.value}}", 0.92021454746337228),
            (
                md.statistic["Z"],
                f"mood.test({x1},{y1})$statistic",
                -0.64609573838092205,
            ),
            (md.p_value, f"mood.test({x1},{y1})$p.value", 0.51821735512522893),
            (
                md2.statistic["Z"],
                (
                    'mood.test(c(1,2,2,3,4,4),c(2,3,3,4,5,5,1),alternative="greater")'
                    "$statistic"
                ),
                -0.65547418123743129,
            ),
            (
                md2.p_value,
                (
                    'mood.test(c(1,2,2,3,4,4),c(2,3,3,4,5,5,1),alternative="greater")'
                    "$p.value"
                ),
                0.74391874786547685,
            ),
            (
                qd.statistic["Quade F"],
                f"quade.test({MQ})$statistic",
                1.4794520547945205,
            ),
            (qd.p_value, f"quade.test({MQ})$p.value", 0.26972896132077295),
        ]
    )


def test_poisson_test_bit_exact_vs_r():
    p1 = poisson_test(10, 2.0, 4.0)
    p2 = poisson_test(137, 24.19893, 1.0)
    p3 = poisson_test(20, 2.0, 4.0)
    pl_ = poisson_test(10, 2.0, 4.0, alternative="less")
    pg = poisson_test(10, 2.0, 4.0, alternative="greater")
    p2s = poisson_test([11, 21], [800.0, 3011.0])
    _assert_r(
        [
            (p1.p_value, "poisson.test(10,2,4)$p.value", 0.47461180335261433),
            (p1.conf_int[0], "poisson.test(10,2,4)$conf.int[1]", 2.3976943480662172),
            (p1.conf_int[1], "poisson.test(10,2,4)$conf.int[2]", 9.1951780210088891),
            (
                p2.p_value,
                "poisson.test(137,24.19893,1)$p.value",
                2.8452272641144545e-56,
            ),
            (p3.p_value, "poisson.test(20,2,4)$p.value", 0.00025293940209195688),
            (
                pl_.p_value,
                'poisson.test(10,2,4,alternative="less")$p.value',
                0.81588579255854643,
            ),
            (
                pg.p_value,
                'poisson.test(10,2,4,alternative="greater")$p.value',
                0.28337574127298909,
            ),
            (
                p2s.p_value,
                "poisson.test(c(11,21),c(800,3011))$p.value",
                0.079668633033329522,
            ),
            (
                p2s.estimate["rate ratio"],
                "poisson.test(c(11,21),c(800,3011))$estimate",
                1.9714880952380953,
            ),
        ]
    )


def test_ansari_test_bit_exact_vs_r():
    X = "c(-3.1,-1.2,0.4,2.3,4.8,-0.7)"
    Y = "c(-5.2,-2.1,1.6,3.9,6.1,-4.3,0.9)"
    xv = [-3.1, -1.2, 0.4, 2.3, 4.8, -0.7]
    yv = [-5.2, -2.1, 1.6, 3.9, 6.1, -4.3, 0.9]
    ex = ansari_test(xv, yv)
    exl = ansari_test(xv, yv, alternative="less")
    exg = ansari_test(xv, yv, alternative="greater")
    an = ansari_test(xv, yv, exact=False)
    xt = [1.0, 2, 3, 4, 5, 6, 3, 4]
    yt = [2.0, 3, 4, 5, 6, 7, 4, 5, 3]
    with pytest.warns(UserWarning, match="exact p-value with ties"):
        at = ansari_test(xt, yt, exact=True)
    _assert_r(
        [
            (ex.statistic["AB"], f"ansari.test({X},{Y})$statistic", 27.0),
            (ex.p_value, f"ansari.test({X},{Y})$p.value", 0.28205128205128216),
            (
                exl.p_value,
                f'ansari.test({X},{Y},alternative="less")$p.value',
                0.14102564102564108,
            ),
            (
                exg.p_value,
                f'ansari.test({X},{Y},alternative="greater")$p.value',
                0.91491841491841497,
            ),
            (
                an.p_value,
                f"ansari.test({X},{Y},exact=FALSE)$p.value",
                0.21431993135166527,
            ),
            (
                at.p_value,
                (
                    "suppressWarnings(ansari.test(c(1,2,3,4,5,6,3,4),"
                    "c(2,3,4,5,6,7,4,5,3),exact=TRUE))$p.value"
                ),
                0.99117150596872883,
            ),
        ]
    )


def test_mantelhaen_test_bit_exact_vs_r():
    arr = np.zeros((2, 2, 3))
    arr[:, :, 0] = [[10, 5], [3, 12]]
    arr[:, :, 1] = [[8, 4], [6, 9]]
    arr[:, :, 2] = [[11, 3], [2, 14]]
    mh = mantelhaen_test(arr)
    mh0 = mantelhaen_test(arr, correct=False)
    mhl = mantelhaen_test(arr, alternative="less")
    ex = mantelhaen_test(arr, exact=True)
    exg = mantelhaen_test(arr, exact=True, alternative="greater")
    A = "array(c(10,3,5,12, 8,6,4,9, 11,2,3,14), dim=c(2,2,3))"
    _assert_r(
        [
            (ex.statistic["S"], f"mantelhaen.test({A},exact=TRUE)$statistic", 29.0),
            (
                ex.p_value,
                f"mantelhaen.test({A},exact=TRUE)$p.value",
                1.5526722709029144e-05,
            ),
            (
                ex.estimate["common odds ratio"],
                f"mantelhaen.test({A},exact=TRUE)$estimate",
                7.4243814778423571,
            ),
            (
                ex.conf_int[0],
                f"mantelhaen.test({A},exact=TRUE)$conf.int[1]",
                2.6804881596601513,
            ),
            (
                ex.conf_int[1],
                f"mantelhaen.test({A},exact=TRUE)$conf.int[2]",
                22.364348508028733,
            ),
            (
                exg.conf_int[0],
                f'mantelhaen.test({A},exact=TRUE,alternative="greater")$conf.int[1]',
                3.0849851900035081,
            ),
            (
                mh.statistic["Mantel-Haenszel X-squared"],
                f"mantelhaen.test({A})$statistic",
                17.052628013619071,
            ),
            (mh.p_value, f"mantelhaen.test({A})$p.value", 3.6358023465528321e-05),
            (
                mh.estimate["common odds ratio"],
                f"mantelhaen.test({A})$estimate",
                7.4265734265734276,
            ),
            (mh.conf_int[0], f"mantelhaen.test({A})$conf.int[1]", 2.8608907863756419),
            (mh.conf_int[1], f"mantelhaen.test({A})$conf.int[2]", 19.278608300234751),
            (
                mh0.statistic["Mantel-Haenszel X-squared"],
                f"mantelhaen.test({A},correct=FALSE)$statistic",
                18.853825186038229,
            ),
            (
                mhl.p_value,
                f'mantelhaen.test({A},alternative="less")$p.value',
                0.99998182098826727,
            ),
        ]
    )


def test_prop_trend_and_cmh_generalized_vs_r():
    pt = prop_trend_test([10, 15, 20, 25], [50, 55, 60, 50])
    assert math.isclose(pt.statistic["X-squared"], 10.499880346588514, rel_tol=1e-12)
    assert math.isclose(pt.p_value, 0.0011938227500706187, rel_tol=1e-10)
    arr = np.zeros((3, 3, 2))
    arr[:, :, 0] = [[12, 5, 7], [3, 9, 4], [6, 2, 8]]
    arr[:, :, 1] = [[4, 11, 3], [8, 5, 10], [2, 7, 6]]
    cmh = mantelhaen_test(arr)
    assert cmh.parameter["df"] == 4
    assert math.isclose(
        cmh.statistic["Cochran-Mantel-Haenszel M^2"], 3.7347477319105886, rel_tol=1e-12
    )


def test_mantelhaen_test_factor_input():
    x = ["a", "B", "a", "B", "a", "a", "B", "B", "a", "B", "a", "B", None, "a"]
    y = ["u", "V", "V", "u", "u", "V", "u", "V", "V", "u", "u", "u", "V", "V"]
    z = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2]
    # complete cases, levels in R's order ("a" before "B"), strata from z
    arr = np.zeros((2, 2, 2))
    for a, b, c in zip(x, y, z):
        if a is not None:
            arr[("a", "B").index(a), ("u", "V").index(b), c - 1] += 1
    got = mantelhaen_test(x, y, z, correct=False)
    want = mantelhaen_test(arr, correct=False)
    assert got.statistic == want.statistic and got.estimate == want.estimate
    assert got.data_name == "x and y and z"
    with pytest.raises(ValueError, match="at least 2 levels"):
        mantelhaen_test(["a"] * 14, y, z)
    with pytest.raises(ValueError, match="'z' must be given"):
        mantelhaen_test(x, y)
    bad = arr.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NAs are not allowed"):
        mantelhaen_test(bad)


def test_aov_is_car_anova():
    from hea._rmessage import handling_messages

    d = pl.DataFrame(
        {
            "y": [4.2, 5.1, 3.9, 6.3, 5.8, 7.1, 4.4, 6.9, 5.5, 8.2, 7.7, 6.1, 5.0, 6.6],
            "A": ["p", "q", "r"] * 4 + ["p", "q"],
            "B": ["s", "s", "t", "t"] * 3 + ["t", "s"],
        }
    )

    def rss(f, data=d):
        return lm(f, data).rss

    # Type II respects marginality: a main effect is tested ignoring the
    # interaction that contains it
    a2 = aov("y ~ A * B", d)
    ss = {r["term"]: r["sum_sq"] for r in a2.rows}
    assert math.isclose(ss["A"], rss("y ~ B") - rss("y ~ A + B"), rel_tol=1e-9)
    assert math.isclose(ss["A:B"], rss("y ~ A + B") - rss("y ~ A * B"), rel_tol=1e-9)
    assert a2.row_names == ["A", "B", "A:B", "Residuals"]
    assert repr(a2).startswith("Anova Table (Type II tests)\n\nResponse: y\n")
    a3 = aov("y ~ A * B", d, type=3)
    assert a3.row_names[0] == "(Intercept)" and a3.type == "III"
    with pytest.warns(UserWarning, match="only an intercept"):
        assert aov("y ~ 1", d).type == "III"
    # an empty cell aliases A:B; Type II then compares gaussian glm refits
    e = d.filter(~((pl.col("A") == "r") & (pl.col("B") == "t")))
    notes = []
    with handling_messages(notes.append):
        ae = aov("y ~ A * B", e)
    assert notes and notes[0].startswith("Note: model has aliased coefficients")
    se = {r["term"]: r["sum_sq"] for r in ae.rows}
    assert math.isclose(
        se["A:B"], rss("y ~ A + B", e) - rss("y ~ A * B", e), rel_tol=1e-6
    )
    with pytest.raises(ValueError, match="aliased coefficients"):
        aov("y ~ A * B", e, type="III")


def test_pairwise_tests_bit_exact_vs_r():
    xv = [23.0, 25, 21, 30, 28, 35, 33, 31, 40, 42, 38, 29]
    gv = ["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]
    X = "c(23,25,21,30, 28,35,33,31, 40,42,38,29)"
    G = 'factor(c("a","a","a","a","b","b","b","b","c","c","c","c"))'
    pt = pairwise_t_test(xv, gv)  # pooled, holm
    ptb = pairwise_t_test(xv, gv, p_adjust_method="bonferroni", pool_sd=False)
    pw = pairwise_wilcox_test(xv, gv, p_adjust_method="BH")
    xs, ns = [83, 90, 129, 70], [86, 93, 136, 82]
    with pytest.warns(UserWarning, match="Chi-squared approximation"):
        pp = pairwise_prop_test(xs, ns)
    _assert_r(
        [
            (
                pt.p_value[1, 0],
                f"pairwise.t.test({X},{G})$p.value[2,1]",
                0.0084690099067981413,
            ),
            (
                pt.p_value[0, 0],
                f"pairwise.t.test({X},{G})$p.value[1,1]",
                0.0977468778971883612,
            ),
            (
                pt.p_value[1, 1],
                f"pairwise.t.test({X},{G})$p.value[2,2]",
                0.10734866167519812,
            ),
            (
                ptb.p_value[1, 0],
                (
                    f'pairwise.t.test({X},{G},p.adjust.method="bonferroni",'
                    "pool.sd=FALSE)$p.value[2,1]"
                ),
                0.042118794320873593,
            ),
            (
                pw.p_value[1, 0],
                (
                    f"suppressWarnings(pairwise.wilcox.test({X},{G},"
                    'p.adjust.method="BH"))$p.value[2,1]'
                ),
                0.085714285714285715,
            ),
        ]
    )
    assert math.isclose(pp.p_value[2, 0], 0.1185648198595505, rel_tol=1e-12)
    assert math.isclose(pp.p_value[0, 0], 1.0, rel_tol=1e-12)
    assert math.isnan(pt.p_value[0, 1])
    assert pt.method == "t tests with pooled SD"
    assert pw.method == "Wilcoxon rank sum exact test"


def test_power_tests_vs_r():
    cases = [
        (power_t_test(n=20, delta=1.0).params["power"], 0.86895280169249778),
        (power_t_test(delta=1.0, power=0.8).params["n"], 16.714768142328293),
        (
            power_t_test(n=20, delta=1.0, power=0.8, sd=None).params["sd"],
            1.0999518232527679,
        ),
        (
            power_t_test(n=20, delta=1.0, power=0.8, sig_level=None).params[
                "sig.level"
            ],
            0.026623103259687371,
        ),
        (
            power_t_test(n=20, delta=1.0, type="one.sample").params["power"],
            0.98859129454456529,
        ),
        (
            power_t_test(n=20, delta=1.0, strict=True).params["power"],
            0.8689530277245856,
        ),
        (
            power_t_test(n=20, delta=1.0, alternative="one.sided").params["power"],
            0.92790247339534171,
        ),
        (power_prop_test(n=50, p1=0.5, p2=0.75).params["power"], 0.74016590133138793),
        (power_prop_test(p1=0.5, p2=0.75, power=0.9).params["n"], 76.706930114107664),
        (
            power_prop_test(n=50, p1=0.5, power=0.8, p2=None).params["p2"],
            0.76683004417656397,
        ),
        (
            power_anova_test(groups=4, n=20, between_var=1.0, within_var=3.0).params[
                "power"
            ],
            0.96790221226003825,
        ),
        (
            power_anova_test(
                groups=4, between_var=1.0, within_var=3.0, power=0.8
            ).params["n"],
            11.926130957735564,
        ),
    ]
    for got, ref in cases:
        assert math.isclose(got, ref, rel_tol=1e-12), f"{got!r} !~ R {ref!r}"
    with pytest.raises(ValueError, match="exactly one"):
        power_t_test(n=20, delta=1.0, power=0.8)


def test_formula_algebra_helpers_vs_r():
    assert reformulate(["x1", "x2"], "y") == "y ~ x1 + x2"
    assert reformulate(["x1", "x2"]) == "~x1 + x2"
    assert reformulate("x", intercept=False) == "~x - 1"
    assert reformulate(["x1", "x2"], "y", intercept=False) == "y ~ x1 + x2 - 1"
    assert reformulate([], "y") == "y ~ 1"
    assert reformulate(["log(x)", "z:w"], "y") == "y ~ log(x) + z:w"
    assert as_formula("y~x1*x2") == "y ~ x1 * x2"
    assert delete_response("y ~ a*b") == "~a * b"
    assert delete_response("y ~ x1 + x2") == "~x1 + x2"
    assert drop_terms("y~a+b+c", 2, keep_response=True) == "y ~ a + c"
    assert drop_terms("y~a+b+c", [1, 3], keep_response=True) == "y ~ b"
    assert drop_terms("y~a+b+c", 2, keep_response=False) == "~a + c"
    assert DF2formula(pl.DataFrame({"a": [1], "b": [2], "c": [3]})) == "a ~ b + c"
    assert DF2formula(pl.DataFrame({"only": [1]})) == "~only"
    assert update_formula("y ~ x1 + x2", ". ~ . + x3") == "y ~ x1 + x2 + x3"
    assert update_formula("y ~ x1 + x2", ". ~ . - x2") == "y ~ x1"
    assert update_formula("y ~ a*b", ". ~ . - a:b") == "y ~ a + b"
    assert update_formula("y ~ x1 + x2", "z ~ .") == "z ~ x1 + x2"
    assert update_formula("y ~ x1 + x2", ". ~ . - 1") == "y ~ x1 + x2 - 1"
    assert update_formula("y ~ x1*x2", ". ~ .") == "y ~ x1 + x2 + x1:x2"
    assert update_formula("y ~ x", "~ . + z") == "y ~ x + z"
    assert update_formula("y ~ x", ". ~ . - x") == "y ~ 1"
    assert update_formula("y ~ x - 1", ". ~ . - x") == "y ~ 1 - 1"
    assert update_formula("y ~ a + b", ". ~ . + a") == "y ~ a + b"
    assert update_formula("y ~ poly(x,2)", ". ~ . + z") == "y ~ poly(x, 2) + z"


def test_get_all_vars_na_family_mfclass_vs_r():
    gv = get_all_vars(
        "y ~ x1 + log(x2)",
        pl.DataFrame({"y": [1, 2], "x1": [3, 4], "x2": [5, 6], "junk": [7, 8]}),
    )
    assert gv.columns == ["y", "x1", "x2"]

    oa = NAAction(np.array([1, 3, 4]), kind="exclude")
    got = naresid(oa, np.array([10.0, 30.0, 60.0]))
    exp = [10.0, None, 30.0, None, None, 60.0]
    assert [None if np.isnan(v) else v for v in got] == exp
    got2 = napredict(oa, np.array([10.0, 30.0, 60.0]))
    assert [None if np.isnan(v) else v for v in got2] == exp
    assert naprint(oa) == "3 observations deleted due to missingness"
    assert (
        naprint(NAAction(np.array([2]))) == "1 observation deleted due to missingness"
    )
    assert naprint(None) == ""

    assert na_pass([1, None, 3]) == [1, None, 3]
    with pytest.raises(ValueError, match="missing values in object"):
        na_fail(pl.Series([1.0, None, 3.0]))
    assert na_fail(pl.Series([1.0, 2.0, 3.0])) is not None
    cleaned, act = na_exclude(
        pl.DataFrame(
            {
                "y": [1.0, None, 3.0, 4.0, None, 6.0],
                "x": [1.0, 2.0, 3.0, None, 5.0, 6.0],
            }
        )
    )
    assert cleaned.height == 3
    assert list(act.omit) == [1, 3, 4] and act.kind == "exclude"

    assert MFclass(pl.Series([1.0, 2.0])) == "numeric"
    assert MFclass(pl.Series([1, 2, 3])) == "numeric"
    assert MFclass(pl.Series([True, False])) == "logical"
    assert MFclass(pl.Series(["a", "b"])) == "character"
    assert MFclass(np.ones((2, 3))) == "nmatrix.3"
    assert MFclass(R_factor(["a", "b", "c"])) == "factor"
    assert MFclass(R_ordered(["a", "b", "c"])) == "ordered"


def test_poly_polym_vs_r():
    X = "c(1,2.5,3,4.2,5.1,6.9,8,9.3,10,11.4)"
    x = np.array([1.0, 2.5, 3.0, 4.2, 5.1, 6.9, 8.0, 9.3, 10.0, 11.4])
    P = poly(x, 3)
    assert P.shape == (10, 3)
    assert P.colnames == ["1", "2", "3"]
    _assert_r(
        [
            (float(P[0, 0]), f"poly({X}, 3)[1,1]", -0.48794634266742815),
            (float(P[0, 2]), f"poly({X}, 3)[1,3]", -0.48225328622075542),
            (float(P[4, 1]), f"poly({X}, 3)[5,2]", -0.3374283855661212),
            (float(P[9, 2]), f"poly({X}, 3)[10,3]", 0.47507769323390081),
            (
                float(P.coefs["alpha"][2]),
                f'attr(poly({X}, 3), "coefs")$alpha[3]',
                6.1187536040618369,
            ),
            (
                float(P.coefs["norm2"][2]),
                f'attr(poly({X}, 3), "coefs")$norm2[3]',
                110.96400000000006,
            ),
        ]
    )
    Rraw = poly(x, 3, raw=True)
    _assert_r(
        [
            (float(Rraw[1, 2]), f"poly({X}, 3, raw=TRUE)[2,3]", 15.625),
            (float(Rraw[3, 1]), f"poly({X}, 3, raw=TRUE)[4,2]", 17.64),
        ]
    )
    pred = predict_poly(P, np.array([2.0, 5.5, 9.9]))
    _assert_r(
        [
            (
                float(pred[0, 2]),
                f"predict(poly({X}, 3), c(2,5.5,9.9))[1,3]",
                0.045658390552303328,
            ),
            (
                float(pred[2, 0]),
                f"predict(poly({X}, 3), c(2,5.5,9.9))[3,1]",
                0.35694129346877995,
            ),
        ]
    )
    X1 = "c(1,2,3,4,5)"
    X2 = "c(2,1,4,3,6)"
    x1 = np.array([1.0, 2, 3, 4, 5])
    x2 = np.array([2.0, 1, 4, 3, 6])
    M = polym(x1, x2, degree=2)
    assert M.colnames == ["1.0", "2.0", "0.1", "1.1", "0.2"]
    assert M.shape == (5, 5)
    _assert_r(
        [
            (float(M[0, 0]), f"polym({X1}, {X2}, degree=2)[1,1]", -0.632455532033676),
            (float(M[0, 3]), f"polym({X1}, {X2}, degree=2)[1,4]", 0.197278784766429),
            (float(M[4, 4]), f"polym({X1}, {X2}, degree=2)[5,5]", 0.490729242320852),
        ]
    )


_AOV_Y = "c(5.1,6.3,4.0,9.9,9.1,12.2,6.8,7.7,14.0,11.1)"
_AOV_X1 = "c(2.1,3.4,1.9,5.2,4.4,6.1,3.3,2.8,7.0,5.5)"
_AOV_X2 = "c(1.0,0.5,2.2,1.7,3.1,2.4,0.9,4.0,1.1,2.9)"
_AOV_DF = f"data.frame(y={_AOV_Y}, x1={_AOV_X1}, x2={_AOV_X2})"
_AOV_LM = f"lm(y ~ x1 + x2, {_AOV_DF})"
_AOV_LSF = f"lsfit(cbind({_AOV_X1}, {_AOV_X2}), {_AOV_Y})"


def _aov_frame():
    return pl.DataFrame(
        {
            "y": [5.1, 6.3, 4.0, 9.9, 9.1, 12.2, 6.8, 7.7, 14.0, 11.1],
            "x1": [2.1, 3.4, 1.9, 5.2, 4.4, 6.1, 3.3, 2.8, 7.0, 5.5],
            "x2": [1.0, 0.5, 2.2, 1.7, 3.1, 2.4, 0.9, 4.0, 1.1, 2.9],
        }
    )


def test_sigma_cov2cor_weighted_residuals_covratio_vs_r():
    from hea.family import Gamma
    from hea.models.glm import glm
    from hea.models.lm import lm

    d = _aov_frame()
    m = lm("y ~ x1 + x2", d)
    mg = glm("y ~ x1 + x2", d, family=Gamma(link="log"))
    _assert_r_tol(
        [
            (sigma(m), f"sigma({_AOV_LM})", 0.5716136426669162),
            (
                sigma(mg),
                f'sigma(glm(y ~ x1 + x2, {_AOV_DF}, family = Gamma(link = "log")))',
                0.099308330006338305,
            ),
            (
                float(weighted_residuals(m)[6]),
                f"weighted.residuals({_AOV_LM})[7]",
                0.17269690648941216,
            ),
            (float(covratio(m)[7]), f"covratio({_AOV_LM})[8]", 0.36966985150973153),
            (float(covratio(m)[0]), f"covratio({_AOV_LM})[1]", 1.0813620351622721),
        ]
    )
    V = np.array([[4.0, 2.0, 1.0], [2.0, 9.0, 3.0], [1.0, 3.0, 16.0]])
    C = cov2cor(V)
    MAT = "matrix(c(4,2,1,2,9,3,1,3,16), 3, 3)"
    _assert_r(
        [
            (float(C[0, 1]), f"cov2cor({MAT})[1,2]", 1 / 3),
            (float(C[0, 2]), f"cov2cor({MAT})[1,3]", 0.125),
            (float(C[1, 2]), f"cov2cor({MAT})[2,3]", 0.25),
            (float(C[2, 2]), f"cov2cor({MAT})[3,3]", 1.0),
        ]
    )
    w = np.array([1.0, 2.0, 1.0, 0.5, 1.0, 1.5, 1.0, 2.0, 1.0, 1.0])
    mw = lm("y ~ x1 + x2", d, weights=w)
    WLM = f"lm(y ~ x1 + x2, {_AOV_DF}, weights = c(1,2,1,0.5,1,1.5,1,2,1,1))"
    _assert_r_tol(
        [
            (sigma(mw), f"sigma({WLM})", 0.6124170195254237),
            (
                float(weighted_residuals(mw)[0]),
                f"weighted.residuals({WLM})[1]",
                0.6295405349324259,
            ),
        ]
    )


def test_influence_measures_vs_r():
    from hea.models.lm import lm

    im = influence_measures(lm("y ~ x1 + x2", _aov_frame()))
    assert im.infmat.columns == [
        "dfb.1_",
        "dfb.x1",
        "dfb.x2",
        "dffit",
        "cov.r",
        "cook.d",
        "hat",
    ]
    IM = f"influence.measures({_AOV_LM})$infmat"
    _assert_r_tol(
        [
            (float(im.infmat["dfb.x1"][7]), f'{IM}[8,"dfb.x1"]', -1.018964267370979),
            (float(im.infmat["dfb.x2"][7]), f'{IM}[8,"dfb.x2"]', 2.22634508768306),
            (float(im.infmat["dffit"][7]), f'{IM}[8,"dffit"]', 2.6996421200219536),
            (float(im.infmat["cov.r"][0]), f'{IM}[1,"cov.r"]', 1.081362035162268),
            (float(im.infmat["cook.d"][7]), f'{IM}[8,"cook.d"]', 1.3578356303464199),
            (float(im.infmat["hat"][7]), f'{IM}[8,"hat"]', 0.5276606143052539),
        ]
    )
    expected = np.zeros((10, 7), dtype=bool)
    expected[7, [1, 2, 3, 5]] = True  # obs 8: dfb.x1/x2, dffit, cook.d
    expected[8, 1] = True  # obs 9: dfb.x1
    assert np.array_equal(im.is_inf.to_numpy(), expected)


def test_mlm_diagnostics_are_each_responses():
    """An mlm's measures are its responses' single fits', column by column,
    except ``cov.r`` in ``influence.measures``, which takes one ``s`` over
    every response; ``summary.infl`` prints a slice per measure."""
    from hea.models.lm import lm

    d = _aov_frame().with_columns(
        y2=pl.Series([1.2, 0.4, 2.5, 1.9, 3.3, 2.0, 1.1, 3.8, 0.7, 2.6])
    )
    m = lm("cbind(y, y2) ~ x1 + x2", d)
    fits = [lm(f"{r} ~ x1 + x2", d) for r in ("y", "y2")]
    np.testing.assert_allclose(hatvalues(m), hatvalues(fits[0]), rtol=1e-12)
    assert influence(m)["coefficients"].shape == (10, 3, 2)
    assert dfbetas(m).shape == (10, 2, 3)
    for j, f in enumerate(fits):
        for fn in (rstandard, rstudent, cooks_distance, dffits, covratio):
            np.testing.assert_allclose(fn(m)[:, j], fn(f), rtol=1e-12)
        np.testing.assert_allclose(
            dfbetas(m)[:, j, :], dfbetas(f).to_numpy(), rtol=1e-12
        )
        assert deviance(m)[j] == pytest.approx(deviance(f), rel=1e-12)
    im = influence_measures(m)
    assert im.infmat.shape == (10, 2, 7)
    assert im.dimnames[1] == ["y", "y2"]
    assert repr(im.summary()).count(", , ") == 7


def test_anova_of_an_mlm():
    """``anova`` of an mlm is ``anova.mlm`` (a row per term and the
    residuals) and of two ``anova.mlmlist`` (``Df`` the ``diff`` of the
    residual df); ``SSD`` is the residual cross-products, and Mauchly's
    ``W`` lies in (0, 1]."""
    from hea.models.lm import lm
    from hea.R import SSD, anova, estVar, mauchly_test

    d = _aov_frame().with_columns(
        y2=pl.Series([1.2, 0.4, 2.5, 1.9, 3.3, 2.0, 1.1, 3.8, 0.7, 2.6])
    )
    m0 = lm("cbind(y, y2) ~ x1", d)
    m = lm("cbind(y, y2) ~ x1 + x2", d)
    a = anova(m, test="Wilks")
    assert a.row_names == ["(Intercept)", "x1", "x2", "Residuals"]
    assert a.table.columns == ["Df", "Wilks", "approx F", "num Df", "den Df", "Pr(>F)"]
    a2 = anova(m0, m, test="Spherical")
    assert a2.table["Df"].to_list() == [None, -1.0]
    assert a2.table.columns[-2:] == ["G-G Pr", "H-F Pr"]
    r = np.column_stack(
        [resid(f) for f in (lm("y ~ x1 + x2", d), lm("y2 ~ x1 + x2", d))]
    )
    np.testing.assert_allclose(SSD(m).SSD, r.T @ r, rtol=1e-12)
    np.testing.assert_allclose(estVar(m), r.T @ r / 7, rtol=1e-12)
    assert 0 < mauchly_test(m).statistic["W"] <= 1


def test_lm_generics_family_qr_kappa_proj_alias_dummy_coef():
    """The lm generics: ``family`` is gaussian, ``qr`` the fit's QR and
    ``kappa`` its condition estimate (both stop on an empty model);
    ``proj``'s columns add up to the response; ``alias`` writes an aliased
    coefficient as a combination of the others; ``dummy_coef`` puts the
    baseline level of a treatment-coded factor at 0, and an aliased one's
    levels at NA under ``use_na``."""
    from hea.models.lm import lm
    from hea.R import alias, dummy_coef, family, kappa, proj, qr

    d = _aov_frame().with_columns(
        (pl.col("x1") + pl.col("x2")).alias("x3"),
        pl.Series("g", list("abcabcabca")),
    )
    d = d.with_columns(pl.col("g").alias("g2"))
    m = lm("y ~ x1 + x2 + g", d)
    assert family(m).name == "gaussian"
    assert qr(m)["rank"] == 5 and list(qr(m)["pivot"]) == [1, 2, 3, 4, 5]
    assert 1 < kappa(m) < np.inf
    np.testing.assert_allclose(proj(m).x.sum(axis=1), d["y"].to_numpy(), rtol=1e-12)
    assert proj(m).columns == ["(Intercept)", "x1", "x2", "g", "Residuals"]
    a = alias(lm("y ~ x1 + x2 + x3", d))
    _values, fracs, rows, cols = a.Complete
    assert rows == ["x3"] and cols == ["(Intercept)", "x1", "x2"]
    assert fracs == ["0", "1", "1"]
    dc = dict(dummy_coef(m).items)
    assert dc["g"][1] == ["a", "b", "c"] and dc["g"][0][0] == 0.0
    na = dict(dummy_coef(lm("y ~ g + g2", d), use_na=True).items)
    assert np.isnan(na["g2"][0][1:]).all()
    empty = lm("y ~ 0", d)
    with pytest.raises(ValueError, match="does not have a proper 'qr'"):
        qr(empty)
    with pytest.raises(ValueError, match="is not TRUE"):
        kappa(empty)


def test_lsfit_ls_diag_ls_print_vs_r():
    d = _aov_frame()
    x = np.column_stack([d["x1"].to_numpy(), d["x2"].to_numpy()])
    y = d["y"].to_numpy()
    ls1 = lsfit(x, y)
    assert list(ls1["coefficients"].keys()) == ["Intercept", "X1", "X2"]
    ld = ls_diag(ls1)
    lp = ls_print(ls1, print_it=False)
    ct = lp["coef.table"][1]["values"]  # Estimate/Std.Err/t/Pr
    _assert_r_tol(
        [
            (
                float(ls1["coefficients"]["X1"]),
                f"{_AOV_LSF}$coef[2]",
                1.800753384270644,
            ),
            (
                float(ls1["residuals"][0]),
                f"{_AOV_LSF}$residuals[1]",
                0.59415268407955535,
            ),
            (float(ld["std.dev"]), f"ls.diag({_AOV_LSF})$std.dev", 0.57161364266691617),
            (float(ld["hat"][0]), f"ls.diag({_AOV_LSF})$hat[1]", 0.33557569172839014),
            (
                float(ld["stud.res"][7]),
                f"ls.diag({_AOV_LSF})$stud.res[8]",
                2.5542060912640889,
            ),
            (
                float(ld["cooks"][7]),
                f"ls.diag({_AOV_LSF})$cooks[8]",
                1.3578356303464223,
            ),
            (
                float(ld["std.err"].reshape(-1)[1]),
                f"as.vector(ls.diag({_AOV_LSF})$std.err)[2]",
                0.1094608023092585,
            ),
            (
                float(ld["cov.unscaled"][0, 1]),
                f"ls.diag({_AOV_LSF})$cov.unscaled[1,2]",
                -0.1506939600836976201,
            ),
            (
                float(ct[1, 2]),
                f"ls.print({_AOV_LSF}, print.it=FALSE)$coef.table[[1]][2,3]",
                16.45112539174520094,
            ),
            (
                float(ct[1, 3]),
                f"ls.print({_AOV_LSF}, print.it=FALSE)$coef.table[[1]][2,4]",
                7.4798786256017835e-07,
            ),
        ]
    )


def test_replications_vs_r():
    dd = pl.DataFrame(
        {
            "A": ["a"] * 6 + ["b"] * 6,
            "B": ["x", "y", "z"] * 4,
            "resp": list(range(12)),
        }
    )
    assert replications("resp ~ A + B", dd) == {"A": 6, "B": 4}
    assert replications("resp ~ A*B", dd) == {"A": 6, "B": 4, "A:B": 2}
    ub = pl.DataFrame(
        {
            "A": ["a", "a", "a", "b", "b", "b", "b", "b"],
            "B": ["x", "y", "z", "x", "x", "y", "z", "z"],
            "resp": list(range(1, 9)),
        }
    )
    rep = replications("resp ~ A + B", ub)
    assert rep["A"] == {"a": 3, "b": 5}
    assert rep["B"] == {"x": 3, "y": 2, "z": 3}
    rep_ab = replications("resp ~ A:B", ub)["A:B"]
    assert rep_ab == {
        ("a", "x"): 1,
        ("a", "y"): 1,
        ("a", "z"): 1,
        ("b", "x"): 2,
        ("b", "y"): 1,
        ("b", "z"): 2,
    }


def test_chisq_test_simulate_p_value():
    m = np.array([[10, 20, 30], [15, 25, 10], [5, 12, 18]])
    set_seed(42)
    r = chisq_test(m, simulate_p_value=True, B=2000)
    assert r.statistic["X-squared"] == pytest.approx(13.124269005847953)
    assert r.p_value == pytest.approx(0.00849575212393803)
    assert math.isnan(r.parameter["df"])
    assert "X-squared = 13.124, df = NA, p-value = 0.008496" in repr(r)
    set_seed(7)
    r2 = chisq_test(
        [12, 20, 8, 15], p=[0.25, 0.25, 0.25, 0.25], simulate_p_value=True, B=1000
    )
    assert r2.statistic["X-squared"] == pytest.approx(5.581818181818182)
    assert r2.p_value == pytest.approx(0.13886113886113885)


def test_fisher_test_simulate_p_value():
    m = np.array([[3, 5, 2], [7, 2, 8], [4, 6, 1]])
    set_seed(42)
    r = fisher_test(m, simulate_p_value=True, B=2000)
    assert r.p_value == pytest.approx(0.06896551724137931)
    m2 = np.array([[10, 2, 3], [1, 8, 4], [2, 3, 9], [5, 1, 2]])
    set_seed(99)
    r2 = fisher_test(m2, simulate_p_value=True, B=5000)
    assert r2.p_value == pytest.approx(0.0023995200959808036)


def test_prop_test_one_sample_known_value():
    """1-sample prop.test of x=5, n=10, p=0.5 → X²=0 (or 0.1 with correction)."""
    res = prop_test(5, 10, p=0.5, correct=False)
    assert isinstance(res, HTest)
    assert res.statistic["X-squared"] == pytest.approx(0.0)
    assert res.estimate == {"p": 0.5}


def test_prop_test_one_sample_continuity_correction():
    """Yates correction subtracts ``0.5/n`` from |p̂ - p₀|."""
    res = prop_test(4, 10, p=0.5, correct=True)
    assert res.statistic["X-squared"] == pytest.approx(0.1)


def test_prop_test_two_sample_returns_chisq():
    """2-sample prop.test on (5/10, 8/10) — verify against direct chi-sq."""
    from scipy import stats as ss

    tbl = np.array([[5, 5], [8, 2]])
    with pytest.warns(UserWarning, match="Chi-squared approximation"):
        res = prop_test([5, 8], [10, 10])
    expected = ss.chi2_contingency(tbl, correction=True)
    assert res.statistic["X-squared"] == pytest.approx(expected.statistic)
    assert res.p_value == pytest.approx(expected.pvalue)
    assert res.estimate == {"prop 1": 0.5, "prop 2": 0.8}


def test_binom_test_exact_p_value():
    """``P(X ≥ 8 | n=10, p=0.5) + P(X ≤ 2 | n=10, p=0.5)``."""
    res = binom_test(8, 10, p=0.5)
    assert res.p_value == pytest.approx(0.109375, rel=1e-5)
    assert res.estimate == {"probability of success": 0.8}
    assert res.null_value == {"probability of success": 0.5}


def test_binom_test_with_succ_fail_pair():
    """Pass ``(succ, fail)`` as ``x``, omit ``n``."""
    res = binom_test([8, 2])
    assert res.statistic["number of successes"] == 8
    assert res.parameter["number of trials"] == 10


def test_binom_test_ci_brackets_estimate():
    res = binom_test(8, 10, p=0.5)
    lo, hi = res.conf_int
    assert lo < 0.8 < hi


def test_var_test_f_statistic_known():
    """F = var(x)/var(y) when ratio=1."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 50)
    y = rng.normal(0, 1, 60)
    res = var_test(x, y)
    F_expected = float(np.var(x, ddof=1) / np.var(y, ddof=1))
    assert res.statistic["F"] == pytest.approx(F_expected)
    assert res.parameter == {"num df": 49, "denom df": 59}


def test_var_test_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2, 100)
    y = rng.normal(0, 1, 100)
    res = var_test(x, y)
    lo, hi = res.conf_int
    assert lo < res.estimate["ratio of variances"] < hi


def test_var_test_one_sided():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 3, 50)
    y = rng.normal(0, 1, 50)
    res = var_test(x, y, alternative="greater")
    assert res.alternative == "greater"
    assert res.p_value < 1e-3  # variances obviously differ


def test_bartlett_test_matches_scipy():
    from scipy import stats as ss

    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 30)
    b = rng.normal(0, 2, 30)
    c = rng.normal(0, 1.5, 30)
    x = np.concatenate([a, b, c])
    g = ["A"] * 30 + ["B"] * 30 + ["C"] * 30
    res = bartlett_test(x, g)
    expected = ss.bartlett(a, b, c)
    assert res.statistic["Bartlett's K-squared"] == pytest.approx(expected.statistic)
    assert res.p_value == pytest.approx(expected.pvalue)
    assert res.parameter == {"df": 2}


def test_bartlett_test_requires_2_groups():
    with pytest.raises(ValueError, match="all observations are in the same group"):
        bartlett_test([1.0, 2.0, 3.0], ["A", "A", "A"])


def test_shapiro_test_high_p_for_normal_sample():
    rng = np.random.default_rng(4)
    x = rng.normal(size=50)
    res = shapiro_test(x)
    assert isinstance(res, HTest)
    assert 0 < res.statistic["W"] < 1
    assert res.p_value > 0.05


def test_shapiro_test_rejects_obvious_nonnormal():
    """A heavy outlier should drive the W-statistic and p-value down."""
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(size=49), [50.0]])
    res = shapiro_test(x)
    assert res.p_value < 0.001


def test_cor_test_spearman_exact():
    """Spearman exact p-value (AS 89, src/prho.c) — bit-exact to R."""
    x = [3.1, 1.5, 4.2, 2.8, 5.9, 0.7, 3.3, 4.8, 1.1, 2.2]
    y = [2.9, 1.8, 5.1, 2.2, 6.3, 1.2, 2.7, 4.4, 0.9, 3.0]
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    yr = "c(" + ",".join(repr(v) for v in y) + ")"
    res = cor_test(x, y, method="spearman")
    _assert_r(
        [
            (
                res.p_value,
                f'cor.test({xr}, {yr}, method="spearman")$p.value',
                0.0013802671414576686,
            )
        ]
    )
    res_g = cor_test(x, y, method="spearman", alternative="greater")
    _assert_r(
        [
            (
                res_g.p_value,
                (
                    f'cor.test({xr}, {yr}, method="spearman", '
                    f'alternative="greater")$p.value'
                ),
                0.00069013357072883431,
            )
        ]
    )


def test_cor_test_kendall_exact():
    """Kendall exact p-value + integer T statistic (src/kendall.c), bit-exact."""
    x = [3.1, 1.5, 4.2, 2.8, 5.9, 0.7, 3.3, 4.8, 1.1, 2.2]
    y = [2.9, 1.8, 5.1, 2.2, 6.3, 1.2, 2.7, 4.4, 0.9, 3.0]
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    yr = "c(" + ",".join(repr(v) for v in y) + ")"
    res = cor_test(x, y, method="kendall")
    assert res.statistic["T"] == 39.0
    _assert_r(
        [
            (
                res.p_value,
                f'cor.test({xr}, {yr}, method="kendall")$p.value',
                0.0022128527336859882,
            )
        ]
    )
    res_l = cor_test(x, y, method="kendall", alternative="less")
    _assert_r(
        [
            (
                res_l.p_value,
                f'cor.test({xr}, {yr}, method="kendall", alternative="less")$p.value',
                0.99952684082892418,
            )
        ]
    )


def test_wilcox_test_one_sample_exact():
    """One-sample signed-rank, exact, no ties — bit-exact to R."""
    x = [1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30]
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    res = wilcox_test(x, mu=1)
    assert res.statistic["V"] == 43.0
    assert res.method == "Wilcoxon signed rank exact test"
    _assert_r([(res.p_value, f"wilcox.test({xr}, mu=1)$p.value", 0.01171875)])


def test_wilcox_test_ties_permutation_exact():
    """Ties trigger R's exact permutation distribution (src/permdist.c)."""
    x = [1.0, 2, 2, 3, 3, 3, 4, 5, 5, 1]
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    res = wilcox_test(x, mu=3)
    assert res.statistic["V"] == 22.0
    _assert_r(
        [(res.p_value, f"suppressWarnings(wilcox.test({xr}, mu=3))$p.value", 0.9375)]
    )


def test_wilcox_test_two_sample_exact():
    """Two-sample rank-sum, exact, no ties — bit-exact to R."""
    x = [0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46]
    y = [1.15, 0.88, 0.90, 0.74, 1.21]
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    yr = "c(" + ",".join(repr(v) for v in y) + ")"
    res = wilcox_test(x, y)
    assert res.statistic["W"] == 35.0
    _assert_r([(res.p_value, f"wilcox.test({xr}, {yr})$p.value", 0.2544122544122544)])
    # nmath's cache is freed after each call, as stats' wrappers do: one
    # left by a larger exact test would be reused, unrefilled, by this one.
    rng = np.random.default_rng(0)
    wilcox_test(rng.normal(size=20), rng.normal(size=25), conf_int=True)
    assert wilcox_test(x, y).p_value == res.p_value


def test_wilcox_test_two_sample_asymptotic():
    """Large n uses R's continuity-corrected normal (tie-corrected sd)."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=60)
    y = rng.normal(size=65) + 0.3
    xr = "c(" + ",".join(repr(float(v)) for v in x) + ")"
    yr = "c(" + ",".join(repr(float(v)) for v in y) + ")"
    res = wilcox_test(x, y)
    assert "with continuity correction" in res.method
    _assert_r([(res.p_value, f"wilcox.test({xr}, {yr})$p.value", res.p_value)])


def test_wilcox_test_conf_int():
    """The exact interval's ends are Walsh averages (differences) at a
    level no lower than asked, the estimate is their median and lies inside,
    a wider level contains a narrower one, one-sided intervals are open on
    one side, and a constant sample gives R's NaN interval at level 0."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=12)
    y = rng.normal(size=9) + 1
    r = wilcox_test(x, conf_int=True)
    walsh = np.sort((x[:, None] + x[None, :])[np.triu_indices(12)] / 2)
    assert r.conf_level >= 0.95
    assert set(r.conf_int) <= set(walsh)
    assert r.estimate == {"(pseudo)median": float(np.median(walsh))}
    assert r.conf_int[0] <= r.estimate["(pseudo)median"] <= r.conf_int[1]
    r2 = wilcox_test(x, y, conf_int=True)
    assert r2.estimate["difference in location"] == float(np.median(x[:, None] - y))
    wide = wilcox_test(x, y, conf_int=True, conf_level=0.99).conf_int
    narrow = wilcox_test(x, y, conf_int=True, conf_level=0.8).conf_int
    assert wide[0] <= narrow[0] <= narrow[1] <= wide[1]
    assert wilcox_test(x, conf_int=True, alternative="greater").conf_int[1] == np.inf
    assert wilcox_test(x, y, conf_int=True, alternative="less").conf_int[0] == -np.inf
    for exact in (True, False):
        t = np.round(x, 1)
        lo, hi = wilcox_test(t, conf_int=True, exact=exact).conf_int
        assert lo < hi
    with pytest.warns(UserWarning, match="all observations are zero or tied"):
        deg = wilcox_test([2.0, 2.0, 2.0], conf_int=True, exact=False)
    assert np.isnan(deg.conf_int).all() and deg.conf_level == 0
    assert deg.estimate == {"midrange": 2.0}
    with pytest.raises(ValueError, match="'conf.level' must be a single number"):
        wilcox_test(x, conf_int=True, conf_level=1.0)
    assert wilcox_test(x).conf_int is None


def test_ansari_test_conf_int():
    """The exact interval holds its estimate, one-sided intervals end at 0
    or Inf; ties with ``exact`` give R's two warnings and no interval; a
    statistic that never reaches both quantiles gives R's NA interval."""
    rng = np.random.default_rng(6)
    x = rng.normal(size=10) * 3
    y = rng.normal(size=12)
    r = ansari_test(x, y, conf_int=True)
    lo, hi = r.conf_int
    assert 0 < lo < r.estimate["ratio of scales"] < hi
    assert ansari_test(x, y, conf_int=True, alternative="greater").conf_int[1] == np.inf
    assert ansari_test(x, y, conf_int=True, alternative="less").conf_int[0] == 0
    big = ansari_test(rng.normal(size=60) * 3, rng.normal(size=55), conf_int=True)
    assert big.conf_int[0] < big.estimate["ratio of scales"] < big.conf_int[1]
    with pytest.warns(UserWarning) as rec:
        tied = ansari_test([1, 2, 2, 5], [3, 4, 7, 9, 1.5], conf_int=True)
    assert [str(w.message) for w in rec] == [
        "cannot compute exact p-value with ties",
        "cannot compute exact confidence interval with ties",
    ]
    assert tied.conf_int is None and tied.estimate == {}
    xs = [-0.032, -0.295, 0.205, 0.415, -0.822, -0.128, -0.49]
    ys = [-0.173, -1.289, 0.021, -0.038, -0.304, -1.048, -0.396, -1.091, -1.355]
    with pytest.warns(UserWarning, match="samples differ in location"):
        far = ansari_test(xs, ys, conf_int=True)
    assert np.isnan(far.conf_int).all()
    assert 0 < far.estimate["ratio of scales"] < 1


def test_r_str_writes_what_str_default_does():
    """``str()`` of a named double vector with a further attribute, of
    logical NAs, and of strings needing escapes, as R 4.6.0 writes them."""
    from hea._rformat import r_str

    assert r_str(
        [251.405105, 10.467286],
        "num",
        names=["(Intercept)", "Days"],
        attrs=[("factory-message", ["singular\n"])],
    ) == (
        " Named num [1:2] 251.4 10.5\n"
        ' - attr(*, "names")= chr [1:2] "(Intercept)" "Days"\n'
        ' - attr(*, "factory-message")= chr "singular\\n"\n'
    )
    assert r_str([None] * 8, "logi") == " logi [1:8] NA NA NA NA NA NA ...\n"
    assert r_str([1.123456, 2e-12, 3], "num") == " num [1:3] 1.12 2.00e-12 3.00\n"
    assert r_str(['a"\x01'], "chr") == ' chr "a\\"\\001"\n'


def test_r_min_max_and_uniroot_follow_r():
    """``min``/``max`` keep the first of ``-0`` and ``0`` and let NA win over
    NaN; ``uniroot`` takes ``f.lower``/``f.upper`` and stops on an infinite
    end as ``zeroin2`` does."""
    from hea._rbase import r_max, r_min
    from hea._rformat import NA_REAL, r_isna

    assert math.copysign(1, r_min([-0.0, 0.0])) == -1
    assert math.copysign(1, r_max([-0.25, 0.0, -0.0])) == 1
    assert math.copysign(1, r_max([-0.0, 0.0])) == -1
    assert r_isna(r_min([1.0, np.nan, NA_REAL]))
    calls = []

    def f(v):
        calls.append(v)
        return v - 1.0

    root = _nm.uniroot(f, 0.0, 3.0, f_lower=-1.0, f_upper=2.0)
    assert abs(root - 1.0) < 1e-4 and 0.0 not in calls and 3.0 not in calls
    with pytest.raises(ValueError, match="invalid 'xmin' value"):
        _nm.uniroot(lambda v: v, -np.inf, 1.0, f_lower=-1.0)


def test_shapiro_test_bit_exact_vs_r():
    """W and p are 0-ulp to R's ``.Call(C_SWilk)`` (ported ``src/swilk.c``)."""
    x = [2.1, 3.4, 1.9, 5.2, 4.8, 2.7, 3.3, 6.1, 0.8, 4.4, 3.9, 2.2, 5.5, 1.1, 3.7]
    res = shapiro_test(x)
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    _assert_r(
        [
            (res.statistic["W"], f"shapiro.test({xr})$statistic", 0.97403652031051269),
            (res.p_value, f"shapiro.test({xr})$p.value", 0.91267650064222361),
        ]
    )


def test_shapiro_test_n3_exact_p_branch():
    """n == 3 hits swilk's exact closed-form P value; bit-exact to R."""
    x = [1.0, 2.0, 10.0]
    res = shapiro_test(x)
    _assert_r(
        [
            (
                res.statistic["W"],
                "shapiro.test(c(1,2,10))$statistic",
                0.8321917808219178,
            ),
            (res.p_value, "shapiro.test(c(1,2,10))$p.value", 0.19391752148144781),
        ]
    )


def test_ks_test_two_sample_exact_bit_exact_vs_r():
    """Two-sample exact Smirnov (nx*ny < 10000) — D and p bit-exact to R."""
    a = [0.80, 1.83, 0.50, 1.62, 2.48, 1.68, 0.55, 1.30]
    b = [1.15, 0.88, 0.90, 0.74, 1.21, 2.05, 1.53]
    ar = "c(" + ",".join(repr(v) for v in a) + ")"
    br = "c(" + ",".join(repr(v) for v in b) + ")"
    res = ks_test(a, b)
    assert "Exact" in res.method
    _assert_r(
        [
            (res.statistic["D"], f"ks.test({ar}, {br})$statistic", 0.3571428571428571),
            (res.p_value, f"ks.test({ar}, {br})$p.value", 0.58461538461538454),
        ]
    )


def test_ks_test_two_sample_ties_bit_exact_vs_r():
    """Ties trigger R's exact ties recursion (src/ks.c); bit-exact to R."""
    a = [1.0, 2, 2, 3, 3, 4, 5, 1]
    b = [2.0, 3, 3, 3, 4, 5, 6]
    ar = "c(" + ",".join(repr(v) for v in a) + ")"
    br = "c(" + ",".join(repr(v) for v in b) + ")"
    res = ks_test(a, b)
    _assert_r(
        [
            (
                res.statistic["D"],
                f"suppressWarnings(ks.test({ar}, {br}))$statistic",
                0.35714285714285715,
            ),
            (
                res.p_value,
                f"suppressWarnings(ks.test({ar}, {br}))$p.value",
                0.51048951048951052,
            ),
        ]
    )


def test_ks_test_one_sample_exact_bit_exact_vs_r():
    """One-sample exact (n < 100, no ties) vs pnorm — D and p bit-exact to R."""
    x = [
        -0.62,
        0.41,
        1.30,
        -1.05,
        0.72,
        -0.31,
        2.10,
        0.05,
        -1.44,
        0.88,
        0.19,
        -0.77,
        1.61,
        -0.23,
        0.50,
    ]
    xr = "c(" + ",".join(repr(v) for v in x) + ")"
    res = ks_test(x, "pnorm")
    assert "Exact" in res.method
    _assert_r(
        [
            (
                res.statistic["D"],
                f'ks.test({xr}, "pnorm")$statistic',
                0.12576369289434408,
            ),
            (res.p_value, f'ks.test({xr}, "pnorm")$p.value', 0.94765241386502763),
        ]
    )
    res_g = ks_test(x, "pnorm", alternative="greater")
    _assert_r(
        [
            (
                res_g.p_value,
                f'ks.test({xr}, "pnorm", alternative="greater")$p.value',
                0.97710988321079739,
            ),
        ]
    )


def test_mcnemar_test_known_table():
    """Standard textbook example: ``[[101, 121], [59, 33]]`` → χ² ≈ 21.36."""
    tbl = np.array([[101, 121], [59, 33]])
    res = mcnemar_test(tbl, correct=False)
    expected_stat = (121 - 59) ** 2 / (121 + 59)
    assert res.statistic["McNemar's chi-squared"] == pytest.approx(expected_stat)


def test_mcnemar_test_continuity_correction():
    """Yates: ``(|b - c| - 1)² / (b + c)``; verify offset is applied."""
    tbl = np.array([[101, 121], [59, 33]])
    res_raw = mcnemar_test(tbl, correct=False)
    res_corr = mcnemar_test(tbl, correct=True)
    assert (
        res_corr.statistic["McNemar's chi-squared"]
        < res_raw.statistic["McNemar's chi-squared"]
    )


def test_mcnemar_test_rejects_non_square():
    with pytest.raises(ValueError, match="must be square"):
        mcnemar_test(np.array([[1, 2, 3], [4, 5, 6]]))


def test_friedman_test_matches_scipy_long_to_wide():
    """Long-form (y, groups, blocks) reshaped → ``friedmanchisquare(*samples)``."""
    from scipy import stats as ss

    rng = np.random.default_rng(8)
    samples = [rng.normal(loc=mu, size=5) for mu in (0, 0.5, 1.0)]
    y, groups, blocks = [], [], []
    for gi, sample in enumerate(samples):
        for bi, val in enumerate(sample):
            y.append(val)
            groups.append(f"g{gi}")
            blocks.append(f"b{bi}")
    res = friedman_test(y, groups, blocks)
    expected = ss.friedmanchisquare(*samples)
    assert res.statistic["Friedman chi-squared"] == pytest.approx(expected.statistic)
    assert res.parameter == {"df": 2}


def test_friedman_test_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        friedman_test([1.0, 2.0], ["a", "b", "c"], ["1", "2", "3"])


def test_htest_repr_contains_method_and_p():
    out = t_test([1.0, 2.0, 3.0, 4.0, 5.0], mu=3.0)
    s = repr(out)
    assert "One Sample t-test" in s
    assert "p-value" in s


def test_cut_default_is_right_closed():
    """``cut(x, breaks)`` defaults to ``right=True``: ``(a, b]`` semantics."""
    out = cut([1, 2, 5, 10, 0, 11], breaks=[0, 2, 5, 10])
    assert out.to_list() == ["(0,2]", "(0,2]", "(2,5]", "(5,10]", None, None]


def test_cut_left_closed_with_right_false():
    out = cut([0, 2, 5, 10], breaks=[0, 2, 5, 10], right=False)
    assert out.to_list() == ["[0,2)", "[2,5)", "[5,10)", None]


def test_cut_include_lowest_brings_in_boundary():
    out = cut([1, 2, 5, 10, 0, 11], breaks=[0, 2, 5, 10], include_lowest=True)
    assert out.to_list() == [
        "[0,2]",
        "[0,2]",
        "(2,5]",
        "(5,10]",
        "[0,2]",
        None,
    ]


def test_cut_returns_pl_enum_factor():
    out = cut([1, 3, 7], breaks=[0, 2, 5, 10])
    assert isinstance(out, pl.Series)
    assert isinstance(out.dtype, pl.Enum)
    assert out.dtype.categories.to_list() == ["(0,2]", "(2,5]", "(5,10]"]


def test_cut_labels_false_returns_codes():
    out = cut([1, 3, 7, 100], breaks=[0, 2, 5, 10], labels=False)
    assert isinstance(out, np.ndarray)
    assert out[0] == 0
    assert out[1] == 1
    assert out[2] == 2
    assert np.isnan(out[3])


def test_cut_custom_labels():
    out = cut([0.5, 2.5, 6.0], breaks=[0, 2, 5, 10], labels=["lo", "med", "hi"])
    assert out.to_list() == ["lo", "med", "hi"]
    assert out.dtype.categories.to_list() == ["lo", "med", "hi"]


def test_cut_scalar_breaks_makes_n_equal_width_bins():
    """``breaks=4`` should produce 4 bins covering ``[min - eps, max + eps]``."""
    out = cut(np.linspace(0, 10, 11), breaks=4)
    cats = out.dtype.categories.to_list()
    assert len(cats) == 4


def test_cut_sorts_breaks_and_rejects_ties():
    """``cut.default`` sorts the breaks it is given and refuses repeated
    ones, as R does."""
    assert cut([1, 2, 3], breaks=[2, 1, 5]).to_list() == [None, "(1,2]", "(2,5]"]
    with pytest.raises(ValueError, match="'breaks' are not unique"):
        cut([1, 2, 3], breaks=[1, 2, 2, 5])


def test_cut_label_count_must_match_bins():
    with pytest.raises(
        ValueError, match="number of intervals and length of 'labels' differ"
    ):
        cut([1, 2], breaks=[0, 2, 5, 10], labels=["a", "b"])


def test_cut_labels_and_scalar_breaks_match_r():
    """Labels come from ``formatC(breaks, digits = d)``, ``d`` raised from
    ``dig.lab`` until adjacent breaks differ (106.2 prints as 106 at three
    digits); scalar breaks are ``seq.int`` over the range, whose arm64
    multiply-add is fused, with the end breaks pushed out by a thousandth of
    it."""
    x = [-34.8, 9.7, 10.8, 106.2, 1.0]
    assert cut(x, breaks=[-34.8, 9.7, 10.8, 106.2], include_lowest=True).to_list() == [
        "[-34.8,9.7]",
        "[-34.8,9.7]",
        "(9.7,10.8]",
        "(10.8,106]",
        "[-34.8,9.7]",
    ]
    assert cut(
        [1.0, 1.0001, 1.0002], breaks=[1.0, 1.0001, 1.0002], include_lowest=True
    ).dtype.categories.to_list() == ["[1,1.0001]", "(1.0001,1.0002]"]
    assert cut([0.0, 10.0], breaks=4).dtype.categories.to_list() == [
        "(-0.01,2.5]",
        "(2.5,5]",
        "(5,7.5]",
        "(7.5,10]",
    ]
    with pytest.raises(ValueError, match="invalid number of intervals"):
        cut([1.0, 2.0], breaks=1)


def test_cut_one_break_is_a_number_of_intervals():
    """``cut.default`` reads ``breaks`` of length one as the number of
    intervals, a vector as much as a scalar: ``cut(c(1, 2, 3, 7), c(5),
    labels = FALSE)`` is 1 1 2 5 in R."""
    assert cut([1.0, 2.0, 3.0, 7.0], [5], labels=False).tolist() == [0, 0, 1, 4]
    assert cut([1.0, 2.0, 3.0, 7.0], np.array([5.0]), labels=False).tolist() == [
        0,
        0,
        1,
        4,
    ]
    with pytest.raises(ValueError, match="invalid number of intervals"):
        cut([1.0, 2.0], breaks=[1])


def test_findInterval_basic():
    """``findInterval(x, vec)`` returns 0..N where vec[i-1] ≤ x < vec[i]."""
    out = findInterval([0.5, 2.0, 3.5, 7.0, 10.0, 11.0], [1, 5, 10])
    assert out.tolist() == [0, 1, 1, 2, 3, 3]


def test_findInterval_rightmost_closed_pulls_back_endpoint():
    out = findInterval([10.0, 11.0], [1, 5, 10], rightmost_closed=True)
    assert out.tolist() == [2, 3]


def test_findInterval_all_inside_clips():
    out = findInterval([0, 11.0], [1, 5, 10], all_inside=True)
    assert out.tolist() == [1, 2]


def test_findInterval_left_open():
    out = findInterval([1.0, 5.0, 10.0], [1, 5, 10], left_open=True)
    assert out.tolist() == [0, 1, 2]


def test_findInterval_rejects_unsorted_vec():
    with pytest.raises(ValueError, match="sorted non-decreasingly"):
        findInterval([1.0], [3, 1, 2])
    with pytest.raises(ValueError, match="not contain NAs"):
        findInterval([1.0], [1, np.nan])


def test_table_one_way_returns_value_n():
    out = table(["a", "b", "a", "c", "b", "a"])
    assert out.columns == ["value", "n"]
    assert out["value"].to_list() == ["a", "b", "c"]
    assert out["n"].to_list() == [3, 2, 1]


def test_table_two_way_pivots():
    out = table(["a", "a", "b", "b", "b"], ["x", "y", "x", "y", "y"])
    assert out.columns == ["", "x", "y"]
    assert out[""].to_list() == ["a", "b"]
    assert out["x"].to_list() == [1, 1]
    assert out["y"].to_list() == [1, 2]


def test_table_dnn_renames_label_column():
    out = table(["a", "a", "b"], ["x", "y", "y"], dnn=("group", "outcome"))
    assert out.columns[0] == "group"


def test_table_drops_nulls_by_default():
    out = table([1, 2, None, 2, None])
    assert out["value"].to_list() == ["1", "2"]
    assert out["n"].to_list() == [1, 2]


def test_table_levels_are_factor_levels():
    """R's ``factor`` order: numbers increasing (not as text), strings in
    R's collation, FALSE before TRUE; a factor keeps its unused levels,
    counted as 0, and NaN is left out like NA."""
    assert table([10, 2, 1, 2, np.nan])["value"].to_list() == ["1", "2", "10"]
    assert table(["b", "B", "a", "A"])["value"].to_list() == ["a", "A", "b", "B"]
    assert table([True, False])["value"].to_list() == ["FALSE", "TRUE"]
    f = pl.Series(["z", "y", "z"]).cast(pl.Enum(["z", "y", "w"]))
    out = table(f, [10, 2, 10])
    assert out.columns == ["", "2", "10"]
    assert out[""].to_list() == ["z", "y", "w"]
    assert out["10"].to_list() == [2, 0, 0]


def test_xtabs_one_way():
    df = pl.DataFrame({"g": ["a", "b", "a", "b", "a"]})
    out = xtabs("~ g", df)
    assert out["value"].to_list() == ["a", "b"]
    assert out["n"].to_list() == [3, 2]


def test_xtabs_two_way_uses_dnn():
    df = pl.DataFrame(
        {
            "g": ["a", "b", "a", "b", "a"],
            "h": ["x", "x", "y", "y", "y"],
        }
    )
    out = xtabs("~ g + h", df)
    assert out.columns[0] == "g"
    assert sorted(out.columns[1:]) == ["x", "y"]


def test_xtabs_lhs_weighted_one_way():
    """R: ``xtabs(w ~ g, df)`` sums ``w`` per level of ``g``."""
    df = pl.DataFrame({"w": [1.0, 2.0, 3.0], "g": ["a", "b", "a"]})
    out = xtabs("w ~ g", df)
    assert out.columns == ["g", "n"]
    rows = {r["g"]: r["n"] for r in out.iter_rows(named=True)}
    assert rows == {"a": 4.0, "b": 2.0}


def test_xtabs_lhs_weighted_two_way():
    """R: ``xtabs(w ~ a + b, df)`` sums ``w`` per (a, b) cell, wide."""
    df = pl.DataFrame(
        {
            "w": [10, 20, 30, 40],
            "a": ["x", "x", "y", "y"],
            "b": ["p", "q", "p", "q"],
        }
    )
    out = xtabs("w ~ a + b", df)
    rows = {r["a"]: (r["p"], r["q"]) for r in out.iter_rows(named=True)}
    assert rows == {"x": (10, 20), "y": (30, 40)}


def test_prop_table_grand_total_sums_to_one():
    tbl = table(["a", "a", "b", "b", "b"], ["x", "y", "x", "y", "y"])
    out = prop_table(tbl)
    counts = out.select(["x", "y"]).to_numpy().astype(float)
    assert counts.sum() == pytest.approx(1.0)


def test_prop_table_row_proportions_sum_to_one():
    tbl = table(["a", "a", "b", "b", "b"], ["x", "y", "x", "y", "y"])
    out = prop_table(tbl, margin=1)
    rows = out.select(["x", "y"]).to_numpy().astype(float)
    np.testing.assert_allclose(rows.sum(axis=1), 1.0)


def test_prop_table_column_proportions_sum_to_one():
    tbl = table(["a", "a", "b", "b", "b"], ["x", "y", "x", "y", "y"])
    out = prop_table(tbl, margin=2)
    cols = out.select(["x", "y"]).to_numpy().astype(float)
    np.testing.assert_allclose(cols.sum(axis=0), 1.0)


def test_prop_table_works_on_ndarray():
    arr = np.array([[1, 2], [3, 4]], dtype=float)
    out = prop_table(arr)
    assert out.sum() == pytest.approx(1.0)


def test_prop_table_invalid_margin():
    tbl = table(["a"], ["x"])
    with pytest.raises(ValueError, match="must be None, 1, or 2"):
        prop_table(tbl, margin=3)


def test_addmargins_2way_default_adds_both():
    tbl = table(["a", "a", "b", "b", "b"], ["x", "y", "x", "y", "y"])
    out = addmargins(tbl)
    assert "Sum" in out.columns
    assert out[""].to_list()[-1] == "Sum"
    grand_total = float(out.row(-1, named=True)["Sum"])
    assert grand_total == 5.0


def test_addmargins_margin_2_adds_only_row_sums():
    tbl = table(["a", "a", "b"], ["x", "y", "y"])
    out = addmargins(tbl, margin=2)
    assert "Sum" in out.columns
    assert "Sum" not in out[""].to_list()


def test_addmargins_margin_1_adds_only_column_sums():
    tbl = table(["a", "a", "b"], ["x", "y", "y"])
    out = addmargins(tbl, margin=1)
    assert "Sum" in out[""].to_list()
    assert "Sum" not in out.columns


def test_addmargins_oneway_appends_sum_row():
    tbl = table(["a", "b", "a", "c", "b", "a"])
    out = addmargins(tbl)
    assert out["value"].to_list() == ["a", "b", "c", "Sum"]
    assert out["n"].to_list() == [3.0, 2.0, 1.0, 6.0]


@pytest.fixture(scope="module")
def m_glm_gauss(gala):
    """Gaussian glm — used to verify jackknife formulas reduce to lm's."""
    return hea.models.glm(
        "Species ~ Area + Elevation", gala, family=hea.family.gaussian()
    )


def test_glm_rstudent_returns_array(m_glm):
    out = rstudent(m_glm)
    assert isinstance(out, np.ndarray)
    assert out.shape == (30,)


def test_glm_dffits_returns_array(m_glm):
    out = dffits(m_glm)
    assert out.shape == (30,)


def test_glm_dfbetas_shape(m_glm):
    out = dfbetas(m_glm)
    assert isinstance(out, pl.DataFrame)
    assert out.shape == (30, 3)
    assert out.columns == ["(Intercept)", "Area", "Elevation"]


def test_glm_dfbetas_closed_form_vs_loo_refit(gala, m_glm):
    """For a Poisson glm (scale_known=True), the closed-form ``dfbetas[0]``
    should be a tight first-order approximation to the actual change in
    coefficients when we drop observation 0 and refit.
    """
    predicted = np.array(dfbetas(m_glm).row(0))
    m_drop0 = hea.models.glm(
        "Species ~ Area + Elevation",
        gala.slice(1),
        family=hea.family.poisson(),
    )
    bhat_full = coef(m_glm).values
    bhat_drop = coef(m_drop0).values
    delta = bhat_full - bhat_drop
    XtWXinv = np.asarray(m_glm.V_bhat) / m_glm.dispersion
    sd_j = np.sqrt(np.diag(XtWXinv))
    expected = delta / sd_j
    np.testing.assert_allclose(predicted, expected, atol=1e-3)


def test_glm_influence_dict_shape(m_glm):
    infl = influence(m_glm)
    assert len(infl["hat"]) == 30
    assert isinstance(infl["coefficients"], pl.DataFrame)
    assert infl["coefficients"].shape == (30, 3)


def test_glm_known_scale_rstudent_is_rstandard_pearson(m_glm):
    """Poisson fixes the dispersion, so rstudent.glm is rstandard.glm's
    Pearson form and does not use lm.influence's leave-one-out sigma."""
    np.testing.assert_array_equal(rstudent(m_glm), rstandard(m_glm, type="pearson"))
    assert influence(m_glm)["sigma"].std() > 0


def test_glm_unknown_scale_uses_loo_deviance(m_glm_gauss):
    """Gaussian glm is unknown-scale → leave-one-out σ varies by row."""
    sigma = influence(m_glm_gauss)["sigma"]
    assert sigma.shape == (30,)
    assert sigma.std() > 0  # not constant


def test_gam_diagnostics_stop_as_r_does():
    """R's lm and glm diagnostics stop on a gam, which keeps no ``qr``;
    ``influence`` and ``cooks.distance`` are mgcv's own."""
    mt = hea.data("mtcars", package="R")
    g = hea.models.gam("mpg ~ s(wt) + s(hp)", mt)
    with pytest.raises(TypeError, match=r"\$ operator is invalid for atomic vectors"):
        rstudent(g)
    with pytest.raises(ValueError, match="does not have a proper 'qr' component"):
        dffits(g)
    with pytest.raises(ValueError, match="does not have a proper 'qr' component"):
        dfbetas(g)
    h = influence(g)
    assert h.shape == (32,)
    np.testing.assert_allclose(h.sum(), sum(g.edf), rtol=1e-12)


def test_update_full_formula_returns_new_fit(gala, m_lm):
    new = update(m_lm, "Species ~ Area")
    assert new is not m_lm
    assert new.p == 2
    assert "Elevation" not in coef(new)


def test_update_formula_optional_refits_same_model(gala, m_lm):
    """R parity: ``update(fm)`` (no formula) refits with the original
    formula — equivalent to R's default ``formula. = .``. Lets calls
    like ``update(fm, REML=FALSE)`` work without retyping the formula.
    """
    new = update(m_lm)
    assert new is not m_lm
    assert new.formula == m_lm.formula
    assert coef(new).names == coef(m_lm).names


def test_update_delta_add_term(gala, m_lm):
    """``. ~ . + x`` keeps existing RHS and appends a term."""
    new = update(m_lm, ". ~ . + Adjacent")
    assert "Adjacent" in coef(new)
    assert "Area" in coef(new)
    assert "Elevation" in coef(new)


def test_update_delta_drop_term(gala, m_lm):
    new = update(m_lm, ". ~ . - Area")
    assert "Area" not in coef(new)
    assert "Elevation" in coef(new)


def test_update_glm_carries_family(gala, m_glm):
    """``update(glm, …)`` should keep the original family without re-specifying."""
    new = update(m_glm, ". ~ . + Adjacent")
    assert type(new.family).__name__ == type(m_glm.family).__name__


def test_update_glm_can_override_family(gala, m_glm):
    """Explicit ``family=`` in kwargs wins over the auto-forward."""
    new = update(m_glm, "Species ~ Area + Elevation", family=hea.family.gaussian())
    assert type(new.family).__name__ == "Gaussian"


def test_update_requires_tilde():
    with pytest.raises(ValueError, match="must contain '~'"):
        update(m_lm, "Area + Elevation")


def test_update_lhs_dot_substitution(gala, m_lm):
    """``log(y) ~ . - x`` keeps the original RHS structure even when
    transforming the LHS."""
    new = update(m_lm, "Species ~ . - Area")
    assert "Area" not in coef(new)
    assert "Elevation" in coef(new)


def test_update_carries_weights_for_lm(gala):
    """``weights`` is auto-forwarded when the model was fit with weights."""
    rng = np.random.default_rng(0)
    w = rng.uniform(0.5, 2.0, gala.height)
    m_w = hea.models.lm("Species ~ Area", gala, weights=w)
    new = update(m_w, ". ~ . + Elevation")
    assert new.weights is not None
    np.testing.assert_array_equal(new.weights, w)


def test_update_carries_method_for_gam():
    """``method`` (REML/ML) is auto-forwarded for gam."""
    mt = hea.data("mtcars", package="R")
    m_gam_reml = hea.models.gam("mpg ~ s(wt)", mt, method="REML")
    new = update(m_gam_reml, ". ~ . + s(hp)")
    assert new.method == "REML"


def test_update_kwargs_override_auto_forward(gala):
    """Explicit kwargs win over the auto-forward."""
    rng = np.random.default_rng(0)
    w = rng.uniform(0.5, 2.0, gala.height)
    m_w = hea.models.lm("Species ~ Area", gala, weights=w)
    new = update(m_w, ". ~ . + Elevation", weights=None)
    assert new.weights is None


def test_terms_returns_dataclass(m_lm):
    t = terms(m_lm)
    assert isinstance(t, Terms)
    assert t.formula == "Species ~ Area + Elevation"
    assert t.response == "Species"
    assert t.term_labels == ["Area", "Elevation"]


def test_terms_repr_is_human_readable(m_lm):
    s = repr(terms(m_lm))
    assert "Species" in s
    assert "Area" in s


def test_terms_for_glm(m_glm):
    t = terms(m_glm)
    assert t.response == "Species"
    assert "Area" in t.term_labels


def test_prop_test_k_3_returns_chi_squared():
    """3-sample equality test produces a chi-squared with df=2."""
    with pytest.warns(UserWarning, match="Chi-squared approximation"):
        res = prop_test([5, 8, 9], [10, 10, 10])
    assert res.parameter == {"df": 2}
    assert res.method == (
        "3-sample test for equality of proportions without continuity correction"
    )
    assert res.statistic["X-squared"] == pytest.approx(4.431818181818181, rel=1e-12)
    assert res.p_value == pytest.approx(0.10905432887205845, rel=1e-12)


def test_prop_test_k_2_still_supports_continuity_correction():
    """k=2 keeps R's default Yates continuity correction."""
    with pytest.warns(UserWarning, match="Chi-squared approximation"):
        res = prop_test([5, 8], [10, 10])
    assert "continuity correction" in res.method


def test_prop_test_estimates_for_k_3():
    with pytest.warns(UserWarning, match="Chi-squared approximation"):
        res = prop_test([3, 7, 8], [10, 10, 10])
    assert res.estimate == {"prop 1": 0.3, "prop 2": 0.7, "prop 3": 0.8}


def test_star_import_binds_functions_not_submodules():
    """``from hea.R import *`` is the R-user transition path, so every name in
    ``__all__`` must be the *function*, never the sub-module of the same name.
    """
    import types

    import hea.R

    ns = {}
    exec("from hea.R import *", ns)  # noqa: S102 -- the documented ergonomic
    shadowed = [n for n in hea.R.__all__ if isinstance(ns.get(n), types.ModuleType)]
    assert shadowed == [], f"star-import bound sub-modules for {shadowed}"

    for first in ("fct", "factor"):
        mod = importlib.reload(importlib.import_module("hea.R"))
        getattr(mod, first)
        assert callable(mod.factor) and not isinstance(mod.factor, types.ModuleType)


def test_cbind_frames_recycles_to_the_tallest():
    """A shorter frame is tiled to the tallest, ``rep(x, length.out = nr)``."""
    import polars as pl

    from hea.R.matrix import cbind

    tall = pl.DataFrame({"a": [1, 2, 3, 4]})
    assert cbind(tall, pl.DataFrame({"b": [10, 20]}))["b"].to_list() == [10, 20, 10, 20]
    assert cbind(tall, pl.DataFrame({"c": [7]}))["c"].to_list() == [7, 7, 7, 7]
    assert cbind(tall, pl.DataFrame({"z": [9, 9, 9, 9]})).shape == (4, 2)


def test_cbind_frames_rejects_a_non_divisor_height():
    """R errors rather than padding when the height doesn't divide the tallest."""
    import polars as pl

    from hea.R.matrix import cbind

    tall = pl.DataFrame({"a": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match=r"differing number of rows: 4, 3"):
        cbind(tall, pl.DataFrame({"d": [1, 2, 3]}))
    with pytest.raises(ValueError, match=r"differing number of rows: 4, 0"):
        cbind(tall, pl.DataFrame({"e": []}))


def test_kappa_matches_r():
    # base R's kappa(z) at its defaults: qr() (dqrdc2) then LINPACK dtrco on
    # the triangular factor. Pins are R 4.6.0's printed values at %.17g for a
    # symmetric, a wide, a triangular and an ill-conditioned matrix (entries
    # 1/(i+j), kappa ~ 6e7). dqrdc2 and dtrco call the BLAS, so the pins are
    # exact under PINNED_ARITHMETIC; elsewhere the ill-conditioned case's
    # smallest pivot (~1e-7) carries the BLAS's last bits, which the estimate
    # amplifies to ~2.5e-10 relative.
    from hea.R._linpack import _dtrco
    from hea.R.linalg import kappa

    def pin(ref, rel):
        return ref if PINNED_ARITHMETIC else pytest.approx(ref, rel=rel)

    cases = [
        (np.array([[4.0, 2, 1], [2, 5, 3], [1, 3, 6]]), 6.3967740047466632),
        (
            np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 2], dtype=float).reshape(
                2, 5, order="F"
            ),
            3.1960934670835432,
        ),
        (np.array([[2.0, 1, -1], [0, 3, 0.5], [0, 0, 1e-3]]), 6996.0034266133625),
    ]
    for z, ref in cases:
        assert kappa(z) == pin(ref, 1e-13)
    k = np.arange(1, 7)
    assert kappa(1.0 / np.add.outer(k, k)) == pin(61143998.238278121, 1e-9)
    assert kappa(np.zeros((0, 0))) == 0.0

    # dtrco alone, on R's own qr() factor of that matrix: bit-for-bit under
    # PINNED_ARITHMETIC (its dasum/ddot run in the BLAS's order).
    r_factor = np.array(
        [
            [
                -0.7153999246255167,
                -0.5241823308777919,
                -0.4174044486619454,
                -0.3481606098916692,
                -0.29924280875531856,
                -0.2626912394877123,
            ],
            [
                0.0,
                -0.051526072523724285,
                -0.06649420838870491,
                -0.07009016836281279,
                -0.06947778611074845,
                -0.06721859004829395,
            ],
            [
                0.0,
                0.0,
                0.0029438993539924,
                0.005306676406475802,
                0.006897162712885516,
                0.007906255499115252,
            ],
            [
                0.0,
                0.0,
                0.0,
                0.00013137610141517457,
                0.00030106193493496857,
                0.0004629895663748126,
            ],
            [0.0, 0.0, 0.0, 0.0, 4.352834590174995e-06, 1.2040671207277943e-05],
            [0.0, 0.0, 0.0, 0.0, 0.0, -9.360444389376745e-08],
        ]
    )
    assert 1.0 / _dtrco(r_factor, 6, 1) == pin(61143998.238278121, 1e-13)


# ---------------------------------------------------------------------------
# Bit-exact parity for ``hea.R.clustering`` against R's ``stats``.
#
# Committed pins (always run) plus a live-R differential (skipped without
# ``Rscript``). ``merge``/``order`` are integer encodings (exact on every
# platform); ``height`` is strict 0-ulp on macOS (shared Apple libm) and a few-ulp
# tolerance off macOS — same rationale as the distance tests below and test_rs.py.
# On arm64 macOS R's gfortran fuses the Lance-Williams update to ``fmadd`` (hea
# mirrors it per-arch via ``_rfma``), so fma-affected committed heights use a
# small arm64 pin branch (``_HEIGHT_ARM64``); see that table.


_STRICT = sys.platform == "darwin"
_ARM64 = platform.machine().lower() in ("arm64", "aarch64")
_HCLUST_RTOL = 1e-13
_METHODS = [
    "ward.D",
    "single",
    "complete",
    "average",
    "mcquitty",
    "median",
    "centroid",
    "ward.D2",
]

_X = np.array([[0, 0], [1, 0], [0, 1], [5, 5], [6, 5], [5, 6]], dtype=float)

_HCLUST_PINS = {
    "ward.D": (
        [-1, -4, -3, -6, 3, -2, -5, 1, 2, 4],
        [1, 1, 1.2761423749153966, 1.2761423749153966, 19.077909746461739],
        [3, 1, 2, 6, 4, 5],
    ),
    "single": (
        [-1, -3, -4, -6, 2, -2, 1, -5, 3, 4],
        [1, 1, 1, 1, 6.4031242374328485],
        [3, 1, 2, 6, 4, 5],
    ),
    "complete": (
        [-1, -4, -3, -6, 3, -2, -5, 1, 2, 4],
        [1, 1, 1.4142135623730951, 1.4142135623730951, 7.810249675906654],
        [3, 1, 2, 6, 4, 5],
    ),
    "average": (
        [-1, -4, -3, -6, 3, -2, -5, 1, 2, 4],
        [1, 1, 1.2071067811865475, 1.2071067811865475, 7.1180173737923766],
        [3, 1, 2, 6, 4, 5],
    ),
    "mcquitty": (
        [-1, -4, -3, -6, 3, -2, -5, 1, 2, 4],
        [1, 1, 1.2071067811865475, 1.2071067811865475, 7.1194336759327044],
        [3, 1, 2, 6, 4, 5],
    ),
    "median": (
        [-1, -3, -4, -6, 2, -2, 1, -5, 3, 4],
        [1, 0.95710678118654746, 1, 0.95710678118654746, 6.3908802853394313],
        [3, 1, 2, 6, 4, 5],
    ),
    "centroid": (
        [-1, -3, -4, -6, 2, -2, 1, -5, 3, 4],
        [1, 0.95710678118654746, 1, 0.95710678118654746, 6.3593032488205781],
        [3, 1, 2, 6, 4, 5],
    ),
    "ward.D2": (
        [-1, -4, -3, -6, 3, -2, -5, 1, 2, 4],
        [1, 1, 1.2909944487358058, 1.2909944487358058, 12.247448713915889],
        [3, 1, 2, 6, 4, 5],
    ),
}


_HEIGHT_ARM64 = {
    "ward.D2": [1.0, 1.0, 1.2909944487358058, 1.2909944487358058, 12.24744871391589],
}


def _assert_height(got, exp):
    got = np.asarray(got, dtype=float)
    exp = np.asarray(exp, dtype=float)
    if _STRICT:
        assert np.array_equal(got.view(np.int64), exp.view(np.int64)), (got, exp)
    else:
        np.testing.assert_allclose(got, exp, rtol=_HCLUST_RTOL)


@pytest.mark.parametrize("method", _METHODS)
def test_hclust_pins(method):
    merge_exp, height_exp, order_exp = _HCLUST_PINS[method]
    if _ARM64 and method in _HEIGHT_ARM64:
        height_exp = _HEIGHT_ARM64[method]
    h = hclust(dist(_X), method=method)
    assert h.merge.ravel(order="F").tolist() == merge_exp
    assert h.order.tolist() == order_exp
    _assert_height(h.height, height_exp)
    assert h.method == method
    assert h.dist_method == "euclidean"


def test_ward_alias_warns_and_maps():
    with pytest.warns(UserWarning, match="renamed"):
        h = hclust(dist(_X), method="ward")
    assert h.method == "ward.D"


def test_hclust_invalid_method_raises():
    with pytest.raises(ValueError, match="invalid clustering method"):
        hclust(dist(_X), method="nope")


def test_n_too_small_raises():
    with pytest.raises(ValueError, match="n >= 2"):
        hclust(dist(np.array([[1.0, 2.0]])))


def test_as_hclust_identity_and_error():
    h = hclust(dist(_X))
    assert as_hclust(h) is h
    with pytest.raises(TypeError, match="cannot be coerced"):
        as_hclust(object())


def test_print_hclust_summary():
    h = hclust(dist(_X), method="average")
    s = print_hclust(h, _return=True)
    assert "Cluster method   : average" in s
    assert "Distance         : euclidean" in s
    assert "Number of objects: 6" in s


def test_invalid_members_length():
    with pytest.raises(ValueError, match="invalid length of members"):
        hclust(dist(_X), members=np.ones(3))


def test_hclust_object_shapes():
    h = hclust(dist(_X))
    assert isinstance(h, Hclust)
    assert h.merge.shape == (5, 2)
    assert h.height.shape == (5,)
    assert h.order.shape == (6,)


@pytest.mark.parametrize(
    "k,expected",
    [
        (2, [1, 1, 1, 2, 2, 2]),
        (3, [1, 1, 1, 2, 2, 3]),
        (1, [1, 1, 1, 1, 1, 1]),
        (6, [1, 2, 3, 4, 5, 6]),
    ],
)
def test_cutree_by_k(k, expected):
    h = hclust(dist(_X), method="complete")
    assert cutree(h, k=k).tolist() == expected


@pytest.mark.parametrize(
    "hcut,expected",
    [
        (2, [1, 1, 1, 2, 2, 2]),
        (5, [1, 1, 1, 2, 2, 2]),
    ],
)
def test_cutree_by_h(hcut, expected):
    h = hclust(dist(_X), method="complete")
    assert cutree(h, h=hcut).tolist() == expected


def test_cutree_matrix_multi_k():
    h = hclust(dist(_X), method="complete")
    got = cutree(h, k=[2, 3, 4])
    assert got.shape == (6, 3)
    assert got.ravel(order="F").tolist() == [
        1,
        1,
        1,
        2,
        2,
        2,
        1,
        1,
        1,
        2,
        2,
        3,
        1,
        1,
        2,
        3,
        3,
        4,
    ]


def test_cutree_matrix_multi_h():
    h = hclust(dist(_X), method="complete")
    got = cutree(h, h=[1.5, 3, 8])
    assert got.ravel(order="F").tolist() == [
        1,
        1,
        1,
        2,
        2,
        2,
        1,
        1,
        1,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        1,
    ]


def test_cutree_requires_k_or_h():
    with pytest.raises(ValueError, match="either 'k' or 'h'"):
        cutree(hclust(dist(_X)))


def test_cutree_k_out_of_range():
    with pytest.raises(ValueError, match="between 1 and"):
        cutree(hclust(dist(_X)), k=99)


def test_compose_dist_hclust_cutree():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((20, 3))
    h = hclust(dist(x), method="average")
    labels = cutree(h, k=4)
    assert set(labels.tolist()) == {1, 2, 3, 4}


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("method", ["complete", "average", "ward.D2"])
def test_cutree_vs_live_R(method):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((16, 4))
    d = dist(x)
    h = hclust(d, method=method)
    elems = ",".join(float(v).hex() for v in d.data)
    rexpr = (
        f"d<-structure(c({elems}),Size={d.Size}L,Diag=FALSE,Upper=FALSE,"
        f'method="euclidean",class="dist");h<-hclust(d,method="{method}");'
        'cat(as.integer(cutree(h,k=c(2,5,8))),sep=" ");cat("\\n##\\n");'
        'cat(as.integer(cutree(h,h=stats::median(h$height))),sep=" ")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    ksec, hsec = out.split("\n##\n")
    kmat = np.array([int(v) for v in ksec.split()]).reshape(d.Size, 3, order="F")
    hvec = [int(v) for v in hsec.split()]
    assert np.array_equal(cutree(h, k=[2, 5, 8]), kmat)
    assert cutree(h, h=float(np.median(h.height))).tolist() == hvec


_COPH_PINS = {
    "complete": [
        1,
        1.4142135623730951,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        1.4142135623730951,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        1,
        1.4142135623730951,
        1.4142135623730951,
    ],
    "single": [
        1,
        1,
        6.4031242374328485,
        6.4031242374328485,
        6.4031242374328485,
        1,
        6.4031242374328485,
        6.4031242374328485,
        6.4031242374328485,
        6.4031242374328485,
        6.4031242374328485,
        6.4031242374328485,
        1,
        1,
        1,
    ],
}


@pytest.mark.parametrize("method", list(_COPH_PINS))
def test_cophenetic_pins(method):
    h = hclust(dist(_X), method=method)
    _assert_height(cophenetic(h), _COPH_PINS[method])


def test_compose_dist_hclust_cophenetic():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((12, 3))
    h = hclust(dist(x), method="average")
    coph = cophenetic(h)
    assert coph.Size == 12
    assert len(coph) == 12 * 11 // 2


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("method", ["complete", "average", "centroid", "ward.D"])
def test_cophenetic_vs_live_R(method):
    rng = np.random.default_rng(123)
    x = rng.standard_normal((13, 4))
    d = dist(x)
    h = hclust(d, method=method)
    elems = ",".join(float(v).hex() for v in d.data)
    rexpr = (
        f"d<-structure(c({elems}),Size={d.Size}L,Diag=FALSE,Upper=FALSE,"
        f'method="euclidean",class="dist");h<-hclust(d,method="{method}");'
        'cat(sprintf("%.17g",as.vector(cophenetic(h))),sep="\\n")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    expected = np.array([float(s) for s in out.split()])
    _assert_height(cophenetic(h), expected)


def _r_hclust(packed, n, method, members=None):
    """``stats::hclust`` on this machine; returns ``(merge, height, order)``."""
    elems = ",".join(float(v).hex() for v in packed)
    mem = (
        f"members=c({','.join(float(v).hex() for v in members)})"
        if members is not None
        else ""
    )
    rexpr = (
        f"d<-structure(c({elems}),Size={n}L,Diag=FALSE,Upper=FALSE,"
        f'method="euclidean",class="dist");'
        f'h<-hclust(d,method="{method}"{("," + mem) if mem else ""});'
        'cat(as.integer(h$merge),sep=" ");cat("\\n##\\n");'
        'cat(sprintf("%.17g",h$height),sep=" ");cat("\\n##\\n");'
        'cat(as.integer(h$order),sep=" ")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    msec, hsec, osec = out.split("\n##\n")
    merge = np.array([int(v) for v in msec.split()]).reshape(n - 1, 2, order="F")
    height = np.array([float(v) for v in hsec.split()])
    order = [int(v) for v in osec.split()]
    return merge, height, order


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("method", _METHODS)
def test_hclust_vs_live_R(method):
    rng = np.random.default_rng(31)
    x = rng.standard_normal((14, 4))
    d = dist(x)
    h = hclust(d, method=method)
    merge, height, order = _r_hclust(d.data, d.Size, method)
    assert np.array_equal(h.merge, merge)
    assert h.order.tolist() == order
    _assert_height(h.height, height)


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
def test_hclust_members_vs_live_R():
    rng = np.random.default_rng(99)
    x = rng.standard_normal((10, 3))
    d = dist(x)
    members = np.array([1.0, 2, 1, 3, 1, 2, 1, 1, 2, 1])
    h = hclust(d, method="centroid", members=members)
    merge, height, order = _r_hclust(d.data, d.Size, "centroid", members=members)
    assert np.array_equal(h.merge, merge)
    assert h.order.tolist() == order
    _assert_height(h.height, height)


_HAS_RS_HCLUST = hasattr(_rs_mod, "hclust")


def _py_hclust_cols(n, data, iopt, members):
    """Pure-Python reference: ``_hclust_fortran`` + ``_hcass2`` -> the same
    ``(merge_a, merge_b, height, order)`` columns the Rust kernel returns."""
    from hea.R.clustering import _hcass2, _hclust_fortran

    ia, ib, crit = _hclust_fortran(n, data, iopt, members)
    iorder, iia, iib = _hcass2(n, ia, ib)
    return (
        list(iia[1:n]),
        list(iib[1:n]),
        np.asarray(crit[1:n], dtype=float),
        list(iorder[1 : n + 1]),
    )


@pytest.mark.skipif(not _HAS_RS_HCLUST, reason="hea._rs.hclust not built")
@pytest.mark.parametrize("method", _METHODS)
def test_rs_hclust_matches_python(method):
    rng = np.random.default_rng(314)
    x = rng.standard_normal((22, 5))
    d = dist(x)
    data = np.ascontiguousarray(d.data, dtype=float)
    n = d.Size
    iopt = _METHODS.index(method) + 1
    members = np.ones(n)
    p_a, p_b, p_h, p_o = _py_hclust_cols(n, data, iopt, members)
    r_a, r_b, r_h, r_o = _rs_mod.hclust(n, data, iopt, members)
    assert list(r_a) == p_a
    assert list(r_b) == p_b
    assert list(r_o) == p_o
    _assert_height(np.asarray(r_h), p_h)


@pytest.mark.skipif(not hasattr(_rs_mod, "cutree"), reason="hea._rs.cutree not built")
def test_rs_cutree_matches_python():
    from hea.R.clustering import _cutree_c

    rng = np.random.default_rng(11)
    x = rng.standard_normal((60, 4))
    h = hclust(dist(x), method="average")
    merge = np.ascontiguousarray(h.merge, dtype=np.int64)
    which = np.array([2, 3, 5, 7, 12, 30, 60], dtype=np.int64)
    py = _cutree_c(merge, which)
    rs = np.asarray(_rs_mod.cutree(merge, which))
    assert np.array_equal(rs, py)


@pytest.mark.skipif(not _HAS_RS_HCLUST, reason="hea._rs.hclust not built")
def test_rs_hclust_members_matches_python():
    rng = np.random.default_rng(2718)
    x = rng.standard_normal((12, 3))
    d = dist(x)
    n = d.Size
    data = np.ascontiguousarray(d.data, dtype=float)
    members = np.array([1.0, 2, 1, 3, 1, 2, 1, 1, 2, 1, 1, 2])
    for method in ("ward.D", "centroid", "ward.D2"):
        iopt = _METHODS.index(method) + 1
        p_a, p_b, p_h, p_o = _py_hclust_cols(n, data, iopt, members)
        r_a, r_b, r_h, r_o = _rs_mod.hclust(n, data, iopt, members)
        assert list(r_a) == p_a
        assert list(r_b) == p_b
        assert list(r_o) == p_o
        _assert_height(np.asarray(r_h), p_h)


# ---------------------------------------------------------------------------
# Bit-exact parity for the ``hea.R.clustering`` dendrogram subsystem against R's
# ``stats`` (port of ``cluster_dendrogram.R``, non-graphics surface).
#
# Committed pins (always run) plus live-R differentials (skipped without
# ``Rscript``). The dendrogram is a tree of integers + float attributes:
# ``members``/``order``/``merge`` are integer encodings (exact on every platform);
# ``height``/``midpoint``/cophenetic values are strict 0-ulp on macOS (shared Apple
# libm) and a tolerance off macOS — same rationale as the clustering tests above.
#
# ``as.hclust(as.dendrogram(h))`` is **not** an identity on ``merge``: the reverse
# coercion re-derives the merge order from a stable height sort, so equal-height
# merges can swap. The oracle is therefore R's *own* round-trip, not the original
# ``hclust`` — verified to agree bit-for-bit below.

_DENDRO_RTOL = 1e-13


def _assert_close(got, exp):
    got = np.asarray(got, dtype=float)
    exp = np.asarray(exp, dtype=float)
    if _STRICT:
        assert np.array_equal(got.view(np.int64), exp.view(np.int64)), (got, exp)
    else:
        np.testing.assert_allclose(got, exp, rtol=_DENDRO_RTOL)


def _dd_X():
    return as_dendrogram(hclust(dist(_X), method="complete"))


def _preorder_nodes(d, acc):
    """(members, midpoint, height) for each internal node, pre-order."""
    if d.children is None:
        return
    acc.append((d.attrs["members"], d.attrs["midpoint"], d.attrs["height"]))
    for c in d.children:
        _preorder_nodes(c, acc)


def test_as_dendrogram_root_attrs():
    dd = _dd_X()
    assert isinstance(dd, Dendrogram)
    assert not is_leaf(dd)
    assert nobs_dendrogram(dd) == 6
    assert nleaves(dd) == 6
    assert len(dd) == 2  # binary root
    assert dd.attrs["midpoint"] == 2.25
    _assert_close([dd.attrs["height"]], [7.810249675906654])


def test_as_dendrogram_preorder_members_and_midpoints():
    dd = _dd_X()
    acc = []
    _preorder_nodes(dd, acc)
    members = [a[0] for a in acc]
    midpoints = [a[1] for a in acc]
    heights = [a[2] for a in acc]
    assert members == [6, 3, 2, 3, 2]
    assert midpoints == [2.25, 0.75, 0.5, 0.75, 0.5]
    _assert_close(
        heights, [7.810249675906654, 1.4142135623730951, 1.0, 1.4142135623730951, 1.0]
    )


def test_order_and_labels_dendrogram():
    dd = _dd_X()
    assert order_dendrogram(dd).tolist() == [3, 1, 2, 6, 4, 5]
    assert labels_dendrogram(dd).tolist() == [3, 1, 2, 6, 4, 5]


def test_labels_dendrogram_string_labels():
    h = hclust(dist(_X), method="complete")
    h.labels = ["a", "b", "c", "d", "e", "f"]
    dd = as_dendrogram(h)
    assert labels_dendrogram(dd).tolist() == ["c", "a", "b", "f", "d", "e"]


def test_leaf_is_leaf_and_int():
    dd = _dd_X()
    leaf = dd[(1, 1)]  # R dd[[1]][[1]] -> the leaf labelled 3
    assert is_leaf(leaf)
    assert int(leaf) == 3
    assert leaf.attrs["members"] == 1
    assert leaf.attrs["height"] == 0


def test_as_hclust_dendrogram_roundtrip_pins():
    dd = _dd_X()
    h2 = as_hclust(dd)
    assert h2.merge.ravel(order="F").tolist() == [-4, -1, -6, -3, 4, -5, -2, 1, 2, 3]
    assert h2.order.tolist() == [3, 1, 2, 6, 4, 5]
    _assert_close(
        h2.height, [1.0, 1.0, 1.4142135623730951, 1.4142135623730951, 7.810249675906654]
    )
    assert h2.method is None  # NA in R


def test_cut_dendrogram_pins():
    dd = _dd_X()
    ct = cut_dendrogram(dd, 2.0)
    assert ct["upper"].attrs["members"] == 2
    assert order_dendrogram(ct["upper"]).tolist() == [1, 2]
    assert len(ct["lower"]) == 2
    assert [low.attrs["members"] for low in ct["lower"]] == [3, 3]
    assert nleaves(ct["lower"][0]) == 3
    assert [is_leaf(c) for c in ct["upper"].children] == [True, True]
    assert ct["upper"].children[0].attrs["label"] == "Branch 1"


def test_reorder_dendrogram_pins():
    dd = _dd_X()
    rr = reorder(dd, np.array([6.0, 5, 4, 3, 2, 1]))
    assert order_dendrogram(rr).tolist() == [6, 5, 4, 3, 2, 1]


def test_rev_dendrogram_pins():
    dd = _dd_X()
    rv = rev_dendrogram(dd)
    assert order_dendrogram(rv).tolist() == [5, 4, 6, 2, 1, 3]
    assert order_dendrogram(rev_dendrogram(rv)).tolist() == [3, 1, 2, 6, 4, 5]


def test_merge_dendrogram_add_max_pins():
    xa = np.array([[0.0, 0], [0, 1], [1, 1]])
    xb = np.array([[0.0, 0], [5, 5], [6, 5]])
    da = as_dendrogram(hclust(dist(xa)))
    db = as_dendrogram(hclust(dist(xb)))
    m = merge_dendrogram(da, db)
    assert m.attrs["members"] == 6
    assert _unlist(m) == [3, 1, 2, 4, 5, 6]
    assert sorted(_unlist(m)) == [1, 2, 3, 4, 5, 6]
    hmax = max(da.attrs["height"], db.attrs["height"])
    _assert_close([m.attrs["height"]], [1.1 * hmax])


def test_merge_dendrogram_height_too_small_raises():
    da = as_dendrogram(hclust(dist(_X[:3])))
    db = as_dendrogram(hclust(dist(_X[3:])))
    with pytest.raises(ValueError, match="must be at least"):
        merge_dendrogram(da, db, height=0.0)


def test_cophenetic_dendrogram_pins():
    h = hclust(dist(_X), method="complete")
    h.labels = ["a", "b", "c", "d", "e", "f"]
    dd = as_dendrogram(h)
    cd = cophenetic(dd)
    exp = [
        1.4142135623730951,
        1.4142135623730951,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        1.0,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        7.810249675906654,
        1.4142135623730951,
        1.4142135623730951,
        1.0,
    ]
    _assert_close(np.asarray(cd), exp)
    assert cd.Labels == ["c", "a", "b", "f", "d", "e"]


def test_cophenetic_dendrogram_needs_labels():
    leaf = Dendrogram(value=1, attrs={"leaf": True, "members": 1, "height": 0})
    root = Dendrogram(children=[leaf, leaf], attrs={"members": 2, "height": 1})
    with pytest.raises(ValueError, match="all leaves have labels"):
        cophenetic(root)


def test_dendrapply_visits_every_node():
    dd = _dd_X()
    seen = []

    def tag(node):
        seen.append(is_leaf(node))
        return node

    out = dendrapply(dd, tag)
    assert isinstance(out, Dendrogram)
    assert len(seen) == 11
    assert sum(seen) == 6  # six leaves


def test_dendrapply_can_transform_attrs():
    dd = _dd_X()

    def bump(node):
        if not is_leaf(node):
            node = Dendrogram(
                children=node.children, value=node.value, attrs=dict(node.attrs)
            )
            node.attrs["height"] = node.attrs["height"] + 100.0
        return node

    out = dendrapply(dd, bump)
    assert out.attrs["height"] == pytest.approx(107.810249675906654)
    assert order_dendrogram(out).tolist() == [3, 1, 2, 6, 4, 5]


def test_getitem_recursive_1based():
    dd = _dd_X()
    assert dd[2].attrs["members"] == 3
    assert order_dendrogram(dd[(2, 2)]).tolist() == [4, 5]


def test_print_and_str_dendrogram_text():
    dd = _dd_X()
    s = print_dendrogram(dd, _return=True)
    assert "'dendrogram'" in s
    assert "6 members total" in s
    st = str_dendrogram(dd, _return=True)
    assert "dendrogram w/ 2 branches and 6 members" in st
    assert st.count("leaf") == 6


def test_as_dendrogram_identity():
    dd = _dd_X()
    assert as_dendrogram(dd) is dd


def test_order_dendrogram_type_error():
    with pytest.raises(TypeError, match="requires a dendrogram"):
        order_dendrogram(object())


def _r_dend_diff(d, method):
    """Build the same hclust->dendrogram in R; return its accessors."""
    elems = ",".join(float(v).hex() for v in d.data)
    rexpr = (
        f"d<-structure(c({elems}),Size={d.Size}L,Diag=FALSE,Upper=FALSE,"
        f'method="euclidean",class="dist");h<-hclust(d,method="{method}");'
        "dd<-as.dendrogram(h);"
        'cat(order.dendrogram(dd),sep=" ");cat("\\n##\\n");'
        'h2<-as.hclust(dd);cat(as.vector(h2$merge),sep=" ");cat("\\n##\\n");'
        'cat(sprintf("%.17g",h2$height),sep=" ");cat("\\n##\\n");'
        'cat(h2$order,sep=" ");cat("\\n##\\n");'
        "ct<-cut(dd,h=stats::median(h$height));"
        'cat(attr(ct$upper,"members"),length(ct$lower),sep=" ");cat("\\n##\\n");'
        'cat(sapply(ct$lower,function(z)attr(z,"members")),sep=" ");cat("\\n##\\n");'
        'cat(order.dendrogram(reorder(dd,as.double(1:attr(dd,"members")))),sep=" ");'
        'cat("\\n##\\n");'
        'cat(sprintf("%.17g",as.vector(cophenetic(dd))),sep=" ")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    return out.split("\n##\n")


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("method", ["complete", "average", "ward.D2", "single"])
def test_dendrogram_vs_live_R(method):
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((14, 3))
    d = dist(x)
    h = hclust(d, method=method)
    dd = as_dendrogram(h)
    (r_ord, r_merge, r_height, r_rtord, r_cut, r_lowmem, r_reord, r_coph) = (
        _r_dend_diff(d, method)
    )

    assert order_dendrogram(dd).tolist() == [int(v) for v in r_ord.split()]

    h2 = as_hclust(dd)
    assert h2.merge.ravel(order="F").tolist() == [int(v) for v in r_merge.split()]
    _assert_close(h2.height, [float(v) for v in r_height.split()])
    assert h2.order.tolist() == [int(v) for v in r_rtord.split()]

    ct = cut_dendrogram(dd, float(np.median(h.height)))
    up_mem, n_low = (int(v) for v in r_cut.split())
    assert ct["upper"].attrs["members"] == up_mem
    assert len(ct["lower"]) == n_low
    assert [low.attrs["members"] for low in ct["lower"]] == [
        int(v) for v in r_lowmem.split()
    ]

    wts = np.arange(1, h.merge.shape[0] + 2, dtype=float)
    assert order_dendrogram(reorder(dd, wts)).tolist() == [
        int(v) for v in r_reord.split()
    ]

    _assert_close(np.asarray(cophenetic(dd)), [float(v) for v in r_coph.split()])


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
def test_merge_dendrogram_vs_live_R():
    rng = np.random.default_rng(7)
    xa = rng.standard_normal((5, 2))
    xb = rng.standard_normal((4, 2)) + 10
    da = as_dendrogram(hclust(dist(xa)))
    db = as_dendrogram(hclust(dist(xb)))
    m = merge_dendrogram(da, db)

    ea = ",".join(float(v).hex() for v in dist(xa).data)
    eb = ",".join(float(v).hex() for v in dist(xb).data)
    rexpr = (
        f"da<-as.dendrogram(hclust(structure(c({ea}),Size=5L,Diag=FALSE,"
        'Upper=FALSE,method="euclidean",class="dist")));'
        f"db<-as.dendrogram(hclust(structure(c({eb}),Size=4L,Diag=FALSE,"
        'Upper=FALSE,method="euclidean",class="dist")));'
        "m<-merge(da,db);"
        'cat(attr(m,"members"),sep=" ");cat("\\n##\\n");'
        'cat(sprintf("%.17g",attr(m,"height")));cat("\\n##\\n");'
        'cat(order.dendrogram(m),sep=" ");cat("\\n##\\n");cat(unlist(m),sep=" ")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    mem, hgt, ordr, unl = out.split("\n##\n")
    assert m.attrs["members"] == int(mem)
    _assert_close([m.attrs["height"]], [float(hgt)])
    assert order_dendrogram(m).tolist() == [int(v) for v in ordr.split()]
    assert _unlist(m) == [int(v) for v in unl.split()]


# ---------------------------------------------------------------------------
# Bit-exact parity for ``hea.R.distance`` against R's ``stats``.
#
# Two layers, mirroring the project idiom:
#
# * **Committed pins** (always run): values captured from ``stats::dist`` /
#   ``as.dist`` / ``as.matrix`` on fixed inputs, asserted bit-for-bit. Strict
#   (0-ulp) on macOS where hea and R share Apple libm; a few-ulp tolerance off
#   macOS (the glibc/numpy libm floor — same rationale as test_rs.py).
# * **Live-R differential** (skipped without ``Rscript``): random matrices, all
#   six metrics, compared to ``stats::dist`` on this machine.
#
# The R snippet that produced the pins is in :func:`_r_dist` / the docstrings.

_DIST_RTOL = 1e-14


def _assert_eq(got, exp):
    got = np.asarray(got, dtype=float)
    exp = np.asarray(exp, dtype=float)
    if _STRICT:
        gb = got.view(np.int64)
        eb = exp.view(np.int64)
        nan_g, nan_e = np.isnan(got), np.isnan(exp)
        assert np.array_equal(nan_g, nan_e), (got, exp)
        mask = ~nan_g
        assert np.array_equal(gb[mask], eb[mask]), (got, exp)
    else:
        np.testing.assert_allclose(got, exp, rtol=_DIST_RTOL, equal_nan=True)


def _assert_tol(got, exp):
    """Tolerance compare for BLAS-bound results (mahalanobis): its product
    goes through the platform's BLAS, which rounds differently from one
    machine to another — not 0-ulp like the pure-arithmetic ``dist``
    kernels."""
    np.testing.assert_allclose(
        np.asarray(got, float), np.asarray(exp, float), rtol=1e-12, equal_nan=True
    )


_X1 = np.array([[1, 2, 3], [4, 6, 8], [1, 0, 0], [2, 2, 2]], dtype=float)
_X2 = np.array([[1, 2, np.nan], [4, 6, 8], [1, 0, 0], [2, np.nan, 2]], dtype=float)
_X3 = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)

_DIST_PINS = {
    "euclidean": (
        _X1,
        "euclidean",
        2,
        [
            7.0710678118654755,
            3.6055512754639891,
            1.4142135623730951,
            10.440306508910551,
            7.4833147735478827,
            3,
        ],
    ),
    "maximum": (_X1, "maximum", 2, [5, 3, 1, 8, 6, 2]),
    "manhattan": (_X1, "manhattan", 2, [12, 5, 2, 17, 12, 5]),
    "canberra": (
        _X1,
        "canberra",
        2,
        [
            1.5545454545454547,
            2,
            0.53333333333333333,
            2.6000000000000001,
            1.4333333333333331,
            2.333333333333333,
        ],
    ),
    "binary": (
        _X1,
        "binary",
        2,
        [0, 0.66666666666666663, 0, 0.66666666666666663, 0, 0.66666666666666663],
    ),
    "minkowski_p3": (
        _X1,
        "minkowski",
        3,
        [
            5.9999999999999991,
            3.2710663101885897,
            1.2599210498948732,
            9.1057484912345714,
            6.6038544977892526,
            2.5712815906582351,
        ],
    ),
    "minkowski_p1.5": (
        _X1,
        "minkowski",
        1.5,
        [
            8.4071244231919309,
            4.0081889926881784,
            1.5874010519681994,
            12.182384301187385,
            8.6692457442272186,
            3.5387186276812526,
        ],
    ),
    "NA_euclidean": (
        _X2,
        "euclidean",
        2,
        [
            6.1237243569579451,
            2.4494897427831779,
            1.7320508075688772,
            10.440306508910551,
            7.745966692414834,
            2.7386127875258306,
        ],
    ),
    "NA_manhattan": (_X2, "manhattan", 2, [10.5, 3, 3, 17, 12, 4.5]),
    "NA_canberra": (
        _X2,
        "canberra",
        2,
        [1.6500000000000001, 1.5, 1, 2.6000000000000001, 1.4000000000000001, 2],
    ),
    "NA_binary": (_X2, "binary", 2, [0, 0.5, 0, 0.66666666666666663, 0, 0.5]),
    "NA_maximum": (_X2, "maximum", 2, [4, 2, 1, 8, 6, 2]),
    "binary3": (_X3, "binary", 2, [0.66666666666666663, 0.66666666666666663, 1]),
}


@pytest.mark.parametrize("name", list(_DIST_PINS))
def test_dist_pins(name):
    x, method, p, expected = _DIST_PINS[name]
    _assert_eq(dist(x, method=method, p=p), expected)


def test_as_dist_pin():
    m = np.array([[0, 2, 3], [2, 0, 4], [3, 4, 0]], dtype=float)
    _assert_eq(as_dist(m), [2, 3, 4])


def test_as_matrix_dist_pin():
    expected = [
        0,
        7.0710678118654755,
        3.6055512754639891,
        1.4142135623730951,
        7.0710678118654755,
        0,
        10.440306508910551,
        7.4833147735478827,
        3.6055512754639891,
        10.440306508910551,
        0,
        3,
        1.4142135623730951,
        7.4833147735478827,
        3,
        0,
    ]
    _assert_eq(as_matrix_dist(dist(_X1, "euclidean")).ravel(order="F"), expected)


_MX = np.array([[2, 1], [3, 4], [5, 2], [1, 1]], dtype=float)
_MCENTER = np.array([2.5, 2.0])
_MCOV = np.array([[2, 0.5], [0.5, 1]], dtype=float)


def test_mahalanobis_pin():
    _assert_tol(
        mahalanobis(_MX, _MCENTER, _MCOV),
        [1, 4.1428571428571423, 3.5714285714285712, 1.5714285714285712],
    )


def test_mahalanobis_inverted_pin():
    _assert_tol(
        mahalanobis(_MX, _MCENTER, np.linalg.inv(_MCOV), inverted=True),
        [1, 4.1428571428571423, 3.5714285714285712, 1.5714285714285712],
    )


def test_mahalanobis_center_false_pin():
    _assert_tol(
        mahalanobis(_MX, False, _MCOV),
        [
            2.2857142857142856,
            16.571428571428569,
            13.142857142857142,
            1.1428571428571428,
        ],
    )


def test_mahalanobis_vector_input():
    _assert_tol(
        mahalanobis(np.array([4.0, 3.0]), _MCENTER, _MCOV), [1.5714285714285712]
    )


def test_mahalanobis_center_recycles_as_sweep():
    # sweep(x, 2L, center) fills array(center, c(ncol, nrow)), so a short
    # center keeps cycling from row to row, with a warning when its length
    # does not divide ncol(x)
    x3 = np.column_stack([_MX, _MX[:, 0]])
    cov3 = np.diag([2.0, 1.0, 3.0])
    _assert_tol(mahalanobis(_MX, 2.0, _MCOV), mahalanobis(_MX, [2.0, 2.0], _MCOV))
    with pytest.warns(UserWarning, match="STATS does not recycle exactly"):
        got = mahalanobis(x3, [1.0, 2.0], cov3)
    swept = x3 - np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 2.0]] * 2)
    _assert_tol(got, mahalanobis(swept, False, cov3))


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
def test_mahalanobis_vs_live_R():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((10, 3))
    center = x.mean(axis=0)
    cov = np.cov(x, rowvar=False)
    n, k = x.shape
    xs = ",".join(float(v).hex() for v in x.flatten(order="F"))
    cs = ",".join(float(v).hex() for v in center)
    ss = ",".join(float(v).hex() for v in cov.flatten(order="F"))
    rexpr = (
        f"x<-matrix(c({xs}),{n},{k});ctr<-c({cs});S<-matrix(c({ss}),{k},{k});"
        f'cat(sprintf("%.17g",as.double(mahalanobis(x,ctr,S))),sep="\\n")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    expected = np.array([float(s) for s in out.split()])
    _assert_tol(mahalanobis(x, center, cov), expected)


def _assert_points_up_to_sign(got, exp, atol=1e-8):
    got = np.asarray(got, float)
    exp = np.asarray(exp, float)
    assert got.shape == exp.shape, (got.shape, exp.shape)
    for j in range(exp.shape[1]):
        ok = np.allclose(got[:, j], exp[:, j], atol=atol) or np.allclose(
            got[:, j], -exp[:, j], atol=atol
        )
        assert ok, f"column {j}: {got[:, j]} vs +/-{exp[:, j]}"


_XC = np.array([[0, 0], [1, 0], [0, 1], [5, 5], [6, 5], [5, 6]], dtype=float)
_CMD_PTS = np.array(
    [
        -4.0069384267237682,
        -3.2998316455372239,
        -3.2998316455372234,
        3.0641293851417086,
        3.7712361663282552,
        3.7712361663282552,
        0,
        0.7071067811865458,
        -0.70710678118655224,
        -1.1591903465957709e-14,
        0.70710678118654446,
        -0.70710678118654113,
    ]
).reshape(6, 2, order="F")
_CMD_EIG = np.array(
    [
        75.666666666666686,
        1.9999999999999907,
        4.2632564145606011e-14,
        7.9936057773011271e-15,
        1.1899071437799712e-15,
        5.4161430964655891e-16,
    ]
)


def test_cmdscale_points_pin():
    _assert_points_up_to_sign(cmdscale(dist(_XC), k=2), _CMD_PTS)


def test_cmdscale_eig_and_gof():
    res = cmdscale(dist(_XC), k=2, eig=True)
    np.testing.assert_allclose(res["eig"], _CMD_EIG, atol=1e-8)
    np.testing.assert_allclose(res["GOF"], [0.99999999999999922] * 2, atol=1e-12)
    _assert_points_up_to_sign(res["points"], _CMD_PTS)


def test_cmdscale_from_matrix():
    m = as_matrix_dist(dist(_XC))
    _assert_points_up_to_sign(cmdscale(m, k=2), _CMD_PTS)


def test_cmdscale_add_constant():
    res = cmdscale(dist(_XC), k=2, add=True)
    _assert_points_up_to_sign(res["points"], _CMD_PTS, atol=1e-6)
    assert abs(res["ac"]) < 1e-6


def test_cmdscale_k_out_of_range():
    with pytest.raises(ValueError, match=r"'k' must be in"):
        cmdscale(dist(_XC), k=6)  # n-1 == 5
    with pytest.raises(ValueError, match=r"'k' must be in"):
        cmdscale(dist(_XC), k=0)


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
def test_cmdscale_vs_live_R():
    rng = np.random.default_rng(2024)
    x = rng.standard_normal((10, 4))
    d = dist(x)
    res = cmdscale(d, k=3, eig=True)
    elems = ",".join(float(v).hex() for v in d.data)
    rexpr = (
        f"d<-structure(c({elems}),Size={d.Size}L,Diag=FALSE,Upper=FALSE,"
        f'method="euclidean",class="dist");r<-cmdscale(d,k=3,eig=TRUE);'
        'cat(sprintf("%.17g",as.vector(r$points)),sep=" ");cat("\\n##\\n");'
        'cat(sprintf("%.17g",r$eig),sep=" ")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    psec, esec = out.split("\n##\n")
    pts = np.array([float(v) for v in psec.split()]).reshape(d.Size, 3, order="F")
    eig = np.array([float(v) for v in esec.split()])
    _assert_points_up_to_sign(res["points"], pts, atol=1e-8)
    np.testing.assert_allclose(res["eig"], eig, atol=1e-8)


def test_dist_object_is_vector_like():
    d = dist(_X1, "euclidean")
    assert isinstance(d, Dist)
    assert len(d) == 6
    assert d.Size == 4
    assert d.method == "euclidean"
    assert d.p is None
    assert np.asarray(d).shape == (6,)
    assert list(d) == list(d.data)


def test_minkowski_p_stored():
    d = dist(_X1, "minkowski", p=3)
    assert d.p == 3.0


def test_as_matrix_dist_roundtrip_as_dist():
    d = dist(_X1, "manhattan")
    m = as_matrix_dist(d)
    _assert_eq(as_dist(m), d.data)


def test_as_dist_passthrough_sets_diag_upper():
    d = dist(_X1, "euclidean")
    d2 = as_dist(d, diag=True, upper=True)
    assert d2.Diag is True and d2.Upper is True
    _assert_eq(d2, d.data)


def test_labels_dist_default_none():
    assert labels_dist(dist(_X1, "euclidean")) is None


def test_method_partial_match_and_alias():
    _assert_eq(dist(_X1, "euclidian"), dist(_X1, "euclidean").data)
    _assert_eq(dist(_X1, "man"), dist(_X1, "manhattan").data)


def test_dist_invalid_method_raises():
    with pytest.raises(ValueError, match="invalid distance method"):
        dist(_X1, "nope")
    # pmatch's empty string matches nothing, not even the "euclidian" alias
    with pytest.raises(ValueError, match="invalid distance method"):
        dist(_X1, "")


def test_invalid_minkowski_p_raises():
    with pytest.raises(ValueError, match="invalid p"):
        dist(_X1, "minkowski", p=0)
    with pytest.raises(ValueError, match="invalid p"):
        dist(_X1, "minkowski", p=-1)


def test_single_row_empty_dist():
    d = dist(np.array([[1.0, 2.0, 3.0]]), "euclidean")
    assert len(d) == 0
    assert d.Size == 1


def _r_dist(mat, method, p=2):
    """``as.vector(stats::dist(mat, method, p))`` via Rscript on this machine."""
    n, k = mat.shape
    flat = mat.flatten(order="F")
    elems = ",".join("NA" if np.isnan(v) else float(v).hex() for v in flat)
    rexpr = (
        f"x<-matrix(c({elems}),{n},{k});"
        f'cat(sprintf("%.17g",as.double(as.vector('
        f'dist(x,method="{method}",p={p})))),sep="\\n")'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    return np.array([float(s) for s in out.split()]) if out.strip() else np.empty(0)


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize(
    "method", ["euclidean", "maximum", "manhattan", "canberra", "binary", "minkowski"]
)
@pytest.mark.parametrize("with_na", [False, True])
def test_dist_vs_live_R(method, with_na):
    rng = np.random.default_rng(20260621)
    x = rng.standard_normal((9, 5))
    x[0, 0] = 0.0
    x[3, 2] = 0.0
    if with_na:
        x[1, 1] = np.nan
        x[7, 4] = np.nan
    p = 1.7 if method == "minkowski" else 2
    _assert_eq(dist(x, method=method, p=p), _r_dist(x, method, p))


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("p", [1.5, 2.0, 3.0, 4.0, 5.0])
def test_minkowski_pow_vs_live_R(p):
    """``R_pow`` parity across both regimes. For integer ``p in {3,4}`` R uses the
    naive products ``x*x*x``/``x*x*x*x`` (up to 1 ulp off libm ``pow``) when
    ``|dev|<=11``, and falls back to ``pow`` for larger deviations; ``p in {2}``
    is ``x*x`` and non-integer/``p>=5`` is plain ``pow``. The deviations are
    non-integer so the products genuinely differ from ``pow``; large rows force
    the fallback. Caught nothing before because the only integer-p pin used
    integer-valued inputs (``x*x*x == pow`` exactly there)."""
    rng = np.random.default_rng(0xB16B00B5)
    x = np.vstack(
        [
            rng.standard_normal((6, 5)),  # |dev| <= 11  -> naive products
            rng.standard_normal((3, 5)) * 25.0,  # |dev| >  11  -> libm pow fallback
        ]
    )
    _assert_eq(dist(x, method="minkowski", p=p), _r_dist(x, "minkowski", p))


_HAS_CDIST = hasattr(_rs_mod, "cdist")


def _ab_inputs():
    rng = np.random.default_rng(424242)
    x = rng.standard_normal((40, 7))
    x[3, 2] = np.nan
    x[10, 0] = np.nan
    x[25, 5] = np.nan
    x[0, 0] = 0.0  # zeros for binary/canberra signal
    b = (rng.standard_normal((30, 6)) > 0.3).astype(float)
    b[2, 1] = np.nan
    return x, b


@pytest.mark.skipif(not _HAS_CDIST, reason="hea._rs.cdist not built")
@pytest.mark.parametrize(
    "mi,method,p",
    [
        (0, "euclidean", 2.0),
        (1, "maximum", 2.0),
        (2, "manhattan", 2.0),
        (3, "canberra", 2.0),
        (5, "minkowski", 1.7),
        (5, "minkowski", 3.0),
        (5, "minkowski", 4.0),
    ],
)
def test_rs_cdist_matches_python(mi, method, p):
    from hea.R.distance import _cdist

    x, _ = _ab_inputs()
    arr = np.ascontiguousarray(x, dtype=float)
    py = _cdist(arr, mi, p)
    rs = np.asarray(_rs_mod.cdist(arr, mi, float(p)))
    _assert_eq(rs, py)


@pytest.mark.skipif(not _HAS_CDIST, reason="hea._rs.cdist not built")
def test_rs_cdist_binary_matches_python():
    from hea.R.distance import _cdist

    _, b = _ab_inputs()
    arr = np.ascontiguousarray(b, dtype=float)
    py = _cdist(arr, 4, 2.0)
    rs = np.asarray(_rs_mod.cdist(arr, 4, 2.0))
    _assert_eq(rs, py)


@pytest.mark.skipif(not _HAS_CDIST, reason="hea._rs.cdist not built")
def test_rs_cdist_n1_empty():
    arr = np.ascontiguousarray(np.array([[1.0, 2.0, 3.0]]))
    rs = np.asarray(_rs_mod.cdist(arr, 0, 2.0))
    assert rs.size == 0


# ---------------------------------------------------------------------------
# Bit-exact parity for ``hea.R.clustering.kmeans`` against ``stats::kmeans``.
#
# The algorithm itself (Hartigan-Wong / Lloyd / MacQueen) is bit-exact: with
# explicit initial centres the C/Fortran kernels are ported 1:1, so ``cluster`` /
# ``centers`` / ``withinss`` / ``iter`` are 0-ulp on macOS (Apple libm), tolerance
# off macOS.
#
# The ``nstart`` *selection* criterion is ``sum(withinss)``, which R accumulates
# in **long double** while numpy sums in double — so when two starts tie to within
# ~1 ulp, R and hea may pick different (equal-cost) starts. The ``nstart`` tests
# therefore check that the RNG draws match R's ``sample.int`` stream and that the
# achieved ``tot.withinss`` matches (tolerance), not that a near-tied partition is
# reproduced. Same long-double-vs-double reason makes ``totss`` tolerance-bound.

_ALGOS = ["Hartigan-Wong", "Lloyd", "Forgy", "MacQueen"]


def _bits_equal(got, exp):
    got = np.asarray(got, float)
    exp = np.asarray(exp, float)
    return np.array_equal(got.view(np.int64), exp.view(np.int64))


def _assert_centers(got, exp):
    if _STRICT:
        assert _bits_equal(got, exp), (got, exp)
    else:
        np.testing.assert_allclose(got, exp, rtol=1e-13)


def _blobs():
    rng = np.random.default_rng(2026)
    return np.vstack(
        [
            rng.normal(0, 0.5, (8, 2)),
            rng.normal(5, 0.5, (8, 2)),
            rng.normal([0, 5], 0.5, (8, 2)),
        ]
    )


_CENTERS = np.array([[0.2, 0.1], [4.8, 5.1], [0.1, 4.9]])


def _r_kmeans_explicit(x, centers, algo):
    n, p = x.shape
    k = centers.shape[0]
    xs = ",".join(float(v).hex() for v in x.flatten(order="F"))
    cs = ",".join(float(v).hex() for v in centers.flatten(order="F"))
    rexpr = (
        f"x<-matrix(c({xs}),{n},{p});C<-matrix(c({cs}),{k},{p});"
        f'z<-kmeans(x,C,algorithm="{algo}");'
        'cat(z$cluster,sep=" ");cat("\\n##\\n");'
        'cat(sprintf("%.17g",as.vector(z$centers)),sep=" ");cat("\\n##\\n");'
        'cat(sprintf("%.17g",z$withinss),sep=" ");cat("\\n##\\n");cat(z$iter)'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    cl, ce, ws, it = out.split("\n##\n")
    return (
        np.array([int(v) for v in cl.split()]),
        np.array([float(v) for v in ce.split()]).reshape(k, p, order="F"),
        np.array([float(v) for v in ws.split()]),
        int(it),
    )


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("algo", _ALGOS)
def test_kmeans_explicit_centers_vs_R(algo):
    x = _blobs()
    z = kmeans(x, _CENTERS, algorithm=algo)
    rcl, rce, rws, rit = _r_kmeans_explicit(x, _CENTERS, algo)
    assert np.array_equal(z.cluster, rcl)
    _assert_centers(z.centers, rce)
    if _STRICT:
        assert _bits_equal(z.withinss, rws)
    else:
        np.testing.assert_allclose(z.withinss, rws, rtol=1e-13)
    assert z.iter == rit


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize("algo", _ALGOS)
def test_kmeans_explicit_larger_vs_R(algo):
    rng = np.random.default_rng(55)
    x = np.vstack([rng.normal(c, 0.8, (12, 4)) for c in (-4, 0, 4, 8)])
    centers = np.array([x[0], x[15], x[28], x[40]])
    z = kmeans(x, centers, algorithm=algo, iter_max=50)
    rcl, rce, _rws, rit = _r_kmeans_explicit(x, centers, algo)
    assert np.array_equal(z.cluster, rcl)
    _assert_centers(z.centers, rce)
    assert z.iter == rit


def test_totss_is_sum_of_within_plus_between():
    x = _blobs()
    z = kmeans(x, _CENTERS, algorithm="Lloyd")
    np.testing.assert_allclose(z.tot_withinss + z.betweenss, z.totss, rtol=1e-12)
    np.testing.assert_allclose(z.withinss.sum(), z.tot_withinss, rtol=1e-12)


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
@pytest.mark.parametrize(
    "algo,seed,k,nstart",
    [
        ("Hartigan-Wong", 42, 3, 5),
        ("Lloyd", 1, 4, 3),
        ("MacQueen", 99, 3, 4),
    ],
)
def test_kmeans_nstart_cost_vs_R(algo, seed, k, nstart):
    rng = np.random.default_rng(7)
    x = np.vstack(
        [
            rng.normal(0, 1, (15, 3)),
            rng.normal(4, 1, (15, 3)),
            rng.normal(-3, 1, (15, 3)),
        ]
    )
    n, p = x.shape
    set_seed(seed)
    z = kmeans(x, k, nstart=nstart, algorithm=algo)
    xs = ",".join(float(v).hex() for v in x.flatten(order="F"))
    rexpr = (
        f"set.seed({seed});x<-matrix(c({xs}),{n},{p});"
        f'z<-kmeans(x,{k},nstart={nstart},algorithm="{algo}");'
        'cat(sprintf("%.17g",z$tot.withinss))'
    )
    out = subprocess.run(
        ["Rscript", "-e", rexpr],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    np.testing.assert_allclose(z.tot_withinss, float(out), rtol=1e-12)


@pytest.mark.skipif(not have_rscript(), reason="Rscript not on PATH (install R)")
def test_kmeans_nstart_draws_match_R():
    from hea.R.distributions import _r_rng

    set_seed(99)
    draws = np.concatenate([_r_rng().sample_int(45, 3) for _ in range(4)]) + 1
    out = subprocess.run(
        [
            "Rscript",
            "-e",
            "set.seed(99);cat(as.vector(replicate(4, sample.int(45,3))),sep=' ')",
        ],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    r_draws = np.array([int(v) for v in out.split()])
    assert np.array_equal(draws, r_draws)


def test_kmeans_k1_uses_macqueen():
    x = _blobs()
    z = kmeans(x, np.array([[2.0, 2.0]]))
    assert isinstance(z, Kmeans)
    assert set(z.cluster.tolist()) == {1}
    assert z.size.tolist() == [len(x)]


def test_fitted_kmeans_centers_and_classes():
    x = _blobs()
    z = kmeans(x, _CENTERS, algorithm="Lloyd")
    fc = fitted_kmeans(z, "centers")
    assert fc.shape == x.shape
    np.testing.assert_array_equal(fc, z.centers[z.cluster - 1, :])
    assert np.array_equal(fitted_kmeans(z, "classes"), z.cluster)


def test_print_kmeans_summary():
    x = _blobs()
    z = kmeans(x, _CENTERS, algorithm="Lloyd")
    s = print_kmeans(z, _return=True)
    assert "K-means clustering with 3 clusters" in s
    assert "Cluster means:" in s
    assert "between_SS / total_SS" in s


def test_kmeans_duplicate_explicit_centers_raises():
    x = _blobs()
    with pytest.raises(ValueError, match="not distinct"):
        kmeans(x, np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]))


def test_kmeans_more_centers_than_points_raises():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="more cluster centers than data points"):
        kmeans(x, np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))


def test_kmeans_bad_itermax_raises():
    x = _blobs()
    with pytest.raises(ValueError, match="must be positive"):
        kmeans(x, _CENTERS, iter_max=0)


def test_kmeans_column_mismatch_raises():
    x = _blobs()
    with pytest.raises(ValueError, match="same number of columns"):
        kmeans(x, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))


_HAS_RS_KMNS = hasattr(_rs_mod, "kmns")


def _hw_fixture():
    rng = np.random.default_rng(2026)
    x = np.vstack(
        [
            rng.normal(0, 0.5, (15, 4)),
            rng.normal(5, 0.5, (15, 4)),
            rng.normal([0, 5, 0, 5], 0.5, (15, 4)),
            rng.normal(-4, 0.6, (15, 4)),
        ]
    )
    centers = np.array([x[0], x[16], x[31], x[46]])
    return x, centers, 4


@pytest.mark.skipif(not _HAS_RS_KMNS, reason="hea._rs.kmns not built")
@pytest.mark.parametrize("iter_max", [10, 50])
def test_rs_kmns_matches_python(iter_max):
    from hea.R.clustering import _kmns

    x, centers, k = _hw_fixture()
    py = _kmns(x, centers, k, iter_max)
    ifault, cluster, cen_flat, nc, wss, it = _rs_mod.kmns(
        np.ascontiguousarray(x), np.ascontiguousarray(centers), k, iter_max
    )
    assert int(ifault) == py["ifault"]
    assert np.array_equal(np.asarray(cluster), py["cluster"])
    assert np.array_equal(np.asarray(nc), py["nc"])
    assert int(it) == py["iter"]
    cen = np.asarray(cen_flat, dtype=float).reshape(k, x.shape[1])
    assert _bits_equal(cen, py["centers"])  # 0-ulp (pure arithmetic)
    assert _bits_equal(np.asarray(wss), py["wss"])


@pytest.mark.skipif(not _HAS_RS_KMNS, reason="hea._rs.kmns not built")
def test_rs_kmns_ifault3_k_out_of_range():
    x = np.ascontiguousarray(_blobs())
    centers = np.ascontiguousarray(x[:1])
    ifault, cluster, _cen_flat, _nc, _wss, _it = _rs_mod.kmns(x, centers, 1, 10)
    assert int(ifault) == 3
    assert np.asarray(cluster).size == 0


@pytest.mark.skipif(not hasattr(_rs_mod, "lloyd"), reason="hea._rs.lloyd not built")
@pytest.mark.parametrize(
    "algo,rs_name,py_name",
    [
        ("Lloyd", "lloyd", "_kmeans_lloyd"),
        ("MacQueen", "macqueen", "_kmeans_macqueen"),
    ],
)
def test_rs_lloyd_macqueen_matches_python(algo, rs_name, py_name):
    import hea.R.clustering as C

    x, centers, k = _hw_fixture()
    py_kernel = getattr(C, py_name)
    cl, cen, nc, wss, it = py_kernel(x, centers, k, 50)
    r_cl, r_cen, r_nc, r_wss, r_it = getattr(_rs_mod, rs_name)(
        np.ascontiguousarray(x), np.ascontiguousarray(centers), k, 50
    )
    assert np.array_equal(np.asarray(r_cl), cl)
    assert np.array_equal(np.asarray(r_nc), nc)
    assert int(r_it) == it
    assert _bits_equal(np.asarray(r_cen).reshape(k, x.shape[1]), cen)
    assert _bits_equal(np.asarray(r_wss), wss)


# ---------------------------------------------------------------------------
# Bit-exact tests for hea.R.optimize (R's ``nlm`` / ``optim`` ports).
#
# Every float is asserted EXACTLY (``==``, not allclose): the ports were
# validated instruction-order-faithful against R's own compiled ``optif9``
# and ``lbfgsb`` entry points (driven via ctypes) over randomized
# batteries — 72/72 identical full trajectories for uncmin (n ≤ 4) and
# 48/48 for L-BFGS-B with 2 parameters.
#
# The expected values are platform-dependent, because they are *R's*
# values and R's arithmetic differs by platform: clang fuses ``a ± b*c``
# on arm64, Accelerate vs reference BLAS ordering (see
# ``hea/R/_linpack.py`` / ``hea/R/_shared.py``), and libm — uncmin's
# ``qraux2``/``qrupdt`` call ``hypot`` (uncmin.c:364) and ``optdrv``
# calls ``pow`` for ``rnf``, which hea mirrors by delegating to the same
# platform libm (``np.hypot`` / ``**``), so Apple-vs-glibc 1-ulp
# differences legitimately fork trajectories across platforms while
# hea == R holds on each. Two sources:
#
# * darwin/arm64 — the ``_PINS`` below, produced by R 4.6.0 (CRAN arm64
#   build with the Accelerate ``libRblas.vecLib`` symlink). No R needed
#   at test time.
# * everywhere else — a live-R oracle: ``_R_ORACLE`` runs the identical
#   problems in Rscript and ships every result as ``%a`` hex floats
#   (decimal round-trips would hide 1-ulp gaps). Skipped when Rscript is
#   absent. Against R's unfused reference BLAS (Linux CI) the sequential
#   dot order makes the emulation exact at every length, so bit-parity is
#   expected there too. An R whose BLAS fuses multiply-adds (Ubuntu
#   26.04's x86-64-v3 ``libblas3``) rounds differently; the oracle probes
#   for it and skips there.
#
# The Rosenbrock problems, verbatim (the Python objectives below must
# stay literal-for-literal identical — R parses these decimal literals
# to the same doubles Python does)::
#
#     fr <- function(x) {
#         v <- 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
#         attr(v, "gradient") <- c(-400*x[1]*(x[2]-x[1]^2) - 2*(1-x[1]),
#                                  200*(x[2]-x[1]^2))
#         v
#     }
#     nlm(fr, c(-1.2, 1))                          # default config
#     nlm(fr, p0, typsize=p0, fscale=3.5, stepmax=2, ndigit=7,
#         gradtol=1e-6, steptol=1e-4, iterlim=200,
#         check.analyticals=FALSE)                 # mgcv gam.control style
#     nlm(frv, c(-1.2, 1))                         # no gradient → FD path
#     optim(c(-1.2, 1), frv, grv, method="L-BFGS-B",
#           control=list(fnscale=3.7, factr=1e7, lmm=2))
#     optim(c(-1.2, 1), frv, grv, method="L-BFGS-B",
#           lower=c(-2, .3), upper=c(.5, .6), control=list(factr=1e7))
#     nlm(fr, c(-1.2, 1), hessian=TRUE)
#     optimHess(c(-1.2, 1), frv, grv)


_DARWIN_ARM64 = sys.platform == "darwin" and platform.machine() == "arm64"

_OPTIM_PINS = {
    "nlm_default": [
        1.1820961652299623e-20,
        1.0000000000906322,
        1.0000000001752587,
        2.5835205088543604e-09,
        -1.2011280858814644e-09,
        1,
        24,
    ],
    "nlm_mgcv": [
        5.7433811131008786e-16,
        1.0000000207487953,
        1.000000040298318,
        5.2120685075120562e-07,
        -2.3985462505038413e-07,
        1,
        42,
    ],
    "nlm_fd": [3.9737658773242689e-12, 0.9999980066391061, 0.99999601495019041, 1, 23],
    "nlm_hess": [
        802.24001414660472,
        -400.02000003629195,
        -400.02000003629195,
        200.00000000000011,
    ],
    "optim_unb": [
        1.0000001654856896,
        1.0000003405957025,
        3.6648220862233968e-14,
        51,
        51,
        0,
    ],
    "optim_unb_msg": "CONVERGENCE: REL_REDUCTION_OF_F <= FACTR*EPSMCH",
    "optim_bnd": [0.5, 0.29999999999999999, 0.49999999999999989, 4, 4, 0],
    "optim_bnd_msg": "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
    "opthess": [
        1330.0004000000313,
        480.0000000000075,
        480.0000000000075,
        200.00000000000284,
    ],
}

_R_ORACLE = r"""
fr <- function(x) {
    v <- 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
    attr(v, "gradient") <- c(-400*x[1]*(x[2]-x[1]^2) - 2*(1-x[1]),
                             200*(x[2]-x[1]^2))
    v
}
frv <- function(x) 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
grv <- function(x) c(-400*x[1]*(x[2]-x[1]^2) - 2*(1-x[1]),
                     200*(x[2]-x[1]^2))
emit <- function(key, ...) cat(key, sprintf("%a", as.double(c(...))), "\n")

# whether this R's BLAS fuses its multiply-adds: dgemv's second update,
# -1 + (1 + 2^-27)^2, is 2^-26 + 2^-54 fused and 2^-26 rounded twice
emit("blas_probe", drop(matrix(c(-1, 1 + 2^-27), 1) %*% c(1, 1 + 2^-27)))

r <- nlm(fr, c(-1.2, 1))
emit("nlm_default", r$minimum, r$estimate, r$gradient, r$code, r$iterations)

p0 <- c(-1.2, 1)
r <- nlm(fr, p0, typsize=p0, fscale=3.5, stepmax=2, ndigit=7,
         gradtol=1e-6, steptol=1e-4, iterlim=200, check.analyticals=FALSE)
emit("nlm_mgcv", r$minimum, r$estimate, r$gradient, r$code, r$iterations)

r <- nlm(frv, c(-1.2, 1))
emit("nlm_fd", r$minimum, r$estimate, r$code, r$iterations)

r <- nlm(fr, c(-1.2, 1), hessian=TRUE)
emit("nlm_hess", r$hessian)

r <- optim(c(-1.2, 1), frv, grv, method="L-BFGS-B",
           control=list(fnscale=3.7, factr=1e7, lmm=2))
emit("optim_unb", r$par, r$value, r$counts, r$convergence)
cat("optim_unb_msg", r$message, "\n")

r <- optim(c(-1.2, 1), frv, grv, method="L-BFGS-B",
           lower=c(-2, .3), upper=c(.5, .6), control=list(factr=1e7))
emit("optim_bnd", r$par, r$value, r$counts, r$convergence)
cat("optim_bnd_msg", r$message, "\n")

h <- optimHess(c(-1.2, 1), frv, grv)
emit("opthess", h)
"""


@pytest.fixture(scope="module")
def rv(tmp_path_factory):
    """Expected R values: the darwin/arm64 pins, or the live-R oracle."""
    if _DARWIN_ARM64:
        return _OPTIM_PINS
    if shutil.which("Rscript") is None:
        pytest.skip(
            "pins are darwin/arm64 receipts; elsewhere the "
            "live-R oracle needs Rscript on PATH"
        )
    rf = tmp_path_factory.mktemp("r_optimize") / "oracle.R"
    rf.write_text(_R_ORACLE)
    out = subprocess.run(
        ["Rscript", "--vanilla", str(rf)],
        check=True,
        text=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    ).stdout
    vals = {}
    for line in out.splitlines():
        key, _, rest = line.partition(" ")
        if not key:
            continue
        if key.endswith("_msg"):
            vals[key] = rest.strip()
        else:
            vals[key] = [float.fromhex(tok) for tok in rest.split()]
    # hea's dot products off darwin are the unfused in-order loop of the
    # reference BLAS; an R whose BLAS fuses them (Ubuntu 26.04's x86-64-v3
    # libblas3, for one) takes other rounding at every step, so the two
    # trajectories are not meant to agree to the bit
    if vals["blas_probe"][0] != 2.0**-26:
        pytest.skip(
            "this R's BLAS fuses multiply-adds; the bit-exact oracle needs "
            "the unfused reference BLAS hea's dot products follow"
        )
    return vals


def _frv(x):
    # R's x^2 is x*x (R_POW's special case); Python's ** 2 is pow().
    t, u = x[1] - x[0] * x[0], 1 - x[0]
    return float(100 * (t * t) + u * u)


def _grv(x):
    t = x[1] - x[0] * x[0]
    return np.array([-400 * x[0] * t - 2 * (1 - x[0]), 200 * t])


def _fr(x):
    return _frv(x), _grv(x)


def test_nlm_rosenbrock_default_bitexact_vs_r(rv):
    e = rv["nlm_default"]
    r = nlm(_fr, [-1.2, 1])
    assert r["minimum"] == e[0]
    assert r["estimate"][0] == e[1]
    assert r["estimate"][1] == e[2]
    assert r["gradient"][0] == e[3]
    assert r["gradient"][1] == e[4]
    assert r["code"] == int(e[5]) and r["iterations"] == int(e[6])


def test_nlm_rosenbrock_mgcv_config_bitexact_vs_r(rv):
    # the exact knob set mgcv's gam.outer uses (mgcv.r:1697-1703 with
    # gam.control defaults): typsize = initial lsp (negative entries —
    # optchk takes |.|), small stepmax, loose steptol, no analytic
    # checks (msg 15)
    e = rv["nlm_mgcv"]
    p0 = np.array([-1.2, 1.0])
    r = nlm(
        _fr,
        p0,
        typsize=p0,
        fscale=3.5,
        stepmax=2,
        ndigit=7,
        gradtol=1e-6,
        steptol=1e-4,
        iterlim=200,
        check_analyticals=False,
    )
    assert r["minimum"] == e[0]
    assert r["estimate"][0] == e[1]
    assert r["estimate"][1] == e[2]
    assert r["gradient"][0] == e[3]
    assert r["gradient"][1] == e[4]
    assert r["code"] == int(e[5]) and r["iterations"] == int(e[6])


def test_nlm_rosenbrock_fd_gradient_bitexact_vs_r(rv):
    e = rv["nlm_fd"]
    r = nlm(_frv, [-1.2, 1])
    assert r["minimum"] == e[0]
    assert r["estimate"][0] == e[1]
    assert r["estimate"][1] == e[2]
    assert r["code"] == int(e[3]) and r["iterations"] == int(e[4])


def test_nlm_hessian_true_bitexact_vs_r(rv):
    e = rv["nlm_hess"]  # column-major
    r = nlm(_fr, [-1.2, 1], hessian=True)
    h = r["hessian"]
    assert h[0, 0] == e[0]
    assert h[1, 0] == e[1]
    assert h[0, 1] == e[2]
    assert h[1, 1] == e[3]


def test_optim_lbfgsb_unbounded_bitexact_vs_r(rv):
    e = rv["optim_unb"]
    r = optim(
        [-1.2, 1],
        _frv,
        _grv,
        method="L-BFGS-B",
        control={"fnscale": 3.7, "factr": 1e7, "lmm": 2},
    )
    assert r["par"][0] == e[0]
    assert r["par"][1] == e[1]
    assert r["value"] == e[2]
    assert r["counts"] == {"function": int(e[3]), "gradient": int(e[4])}
    assert r["convergence"] == int(e[5])
    assert r["message"] == rv["optim_unb_msg"]


def test_optim_lbfgsb_bounded_bitexact_vs_r(rv):
    e = rv["optim_bnd"]
    r = optim(
        [-1.2, 1],
        _frv,
        _grv,
        method="L-BFGS-B",
        lower=[-2, 0.3],
        upper=[0.5, 0.6],
        control={"factr": 1e7},
    )
    assert r["par"][0] == e[0]
    assert r["par"][1] == e[1]
    assert r["value"] == e[2]
    assert r["counts"] == {"function": int(e[3]), "gradient": int(e[4])}
    assert r["convergence"] == int(e[5])
    assert r["message"] == rv["optim_bnd_msg"]


def test_optim_maxit_and_method_validation():
    r = optim([-1.2, 1], _frv, _grv, method="L-BFGS-B", control={"maxit": 2})
    assert r["convergence"] == 1
    with pytest.raises(NotImplementedError, match="L-BFGS-B"):
        optim([0.0], _frv, _grv, method="BFGS")


def test_optimHess_matches_r(rv):
    e = rv["opthess"]  # column-major
    h = optimHess([-1.2, 1], _frv, _grv)
    assert h[0, 0] == e[0]
    assert h[1, 0] == e[1]
    assert h[0, 1] == e[2]
    assert h[1, 1] == e[3]


def test_nlm_nonfinite_value_mapping():
    def f(x):
        v = _frv(x)
        if x[0] > 1.5:
            return math.inf, _grv(x)
        return v, _grv(x)

    with pytest.warns(UserWarning, match="replaced by maximum positive"):
        r = nlm(f, [1.6, 1.0])
    assert r["code"] in (1, 2, 3)
    assert np.isfinite(r["minimum"])


# ---------------------------------------------------------------------------
# R's ``optim(method = "L-BFGS-B")`` on problems of 3 and 4 parameters, from
# ``tests/fixtures/lbfgsb`` (written by ``tests/scripts/make_lbfgsb_fixtures.R``).
# With three or more stored corrections the ``2 col``-term dot products reach
# five terms, which R hands to its BLAS. Under the arithmetic the fixtures were
# written with (``PINNED_ARITHMETIC``) hea evaluates the objective at R's
# points, to the bit; elsewhere it reaches R's optimum. Both the extension's
# L-BFGS-B and the Python copy in :mod:`hea.R.lbfgsb` run.


_DIR = FIXTURE_ROOT / "lbfgsb"
# off the pinned arithmetic: the optimum, relative to its scale
_OFF_PAR = 1e-9


def _quartic3():
    def fn(x):
        a = x[0] - 1
        b = x[1] + 2
        c3 = x[2] - 3
        e = x[0] * x[1] - 1
        return float(
            ((((a * a) * (a * a) + (b * b) * (b * b)) + (c3 * c3) * (c3 * c3)) + e * e)
            + 0.5 * x[2]
        )

    def gr(x):
        a = x[0] - 1
        b = x[1] + 2
        c3 = x[2] - 3
        e = x[0] * x[1] - 1
        return np.array(
            [
                4 * ((a * a) * a) + 2 * (e * x[1]),
                4 * ((b * b) * b) + 2 * (e * x[0]),
                4 * ((c3 * c3) * c3) + 0.5,
            ]
        )

    return fn, gr


def _rosen4():
    def fn(x):
        s = 0.0
        for i in range(3):
            t = x[i + 1] - x[i] * x[i]
            u = 1 - x[i]
            s = s + (100 * (t * t) + u * u)
        return float(s)

    def gr(x):
        g = np.zeros(4)
        for i in range(3):
            t = x[i + 1] - x[i] * x[i]
            g[i] = g[i] + (-400 * x[i] * t - 2 * (1 - x[i]))
            g[i + 1] = g[i + 1] + 200 * t
        return g

    return fn, gr


_CASES = {
    "quartic3_m3": (_quartic3, [0.3, 0.2, -0.5], 3, None),
    "quartic3_m5": (_quartic3, [0.3, 0.2, -0.5], 5, None),
    "rosen4_m5": (_rosen4, [-1.2, 1.0, -0.5, 0.8], 5, None),
    "rosen4_box": (
        _rosen4,
        [-1.2, 1.0, -0.5, 0.8],
        4,
        ([-1.5, -1.0, -2.0, 0.0], [2.0, 2.0, 1.5, 3.0]),
    ),
}


@pytest.mark.parametrize(
    "impl",
    [
        pytest.param(
            "rs",
            marks=pytest.mark.skipif(not HAVE_RS, reason="the extension is absent"),
        ),
        "py",
    ],
)
@pytest.mark.parametrize("case", sorted(_CASES))
def test_lbfgsb_follows_r(case, impl, monkeypatch):
    """The points L-BFGS-B evaluates the objective at, and the optimum it
    reports, are R's."""
    if impl == "py":
        monkeypatch.setattr("hea.R.optimize._rs_lbfgsb", None)
    make, x0, lmm, box = _CASES[case]
    fn0, gr = make()
    xs: list[np.ndarray] = []

    def fn(x):
        xs.append(np.array(x, dtype=float, copy=True))
        return fn0(x)

    kw = {}
    if box is not None:
        kw = {"lower": np.array(box[0]), "upper": np.array(box[1])}
    res = optim(
        np.array(x0),
        fn,
        gr,
        method="L-BFGS-B",
        control={"lmm": lmm, "fnscale": 2.5, "factr": 1e7},
        **kw,
    )
    want = load_hex_fixture(_DIR / f"{case}.txt.gz")
    par = np.ravel(want["par"])
    if PINNED_ARITHMETIC:
        np.testing.assert_array_equal(np.array(xs), np.asarray(want["xs"], dtype=float))
        np.testing.assert_array_equal(res["par"], par)
        assert res["value"] == float(np.ravel(want["value"])[0])
        return
    scale = max(1.0, float(np.max(np.abs(par))))
    np.testing.assert_allclose(res["par"], par, rtol=0, atol=_OFF_PAR * scale)


# ---------------------------------------------------------------------------
# R's bundled LAPACK as hea reproduces it: base R's ``eigen(symmetric =
# TRUE)`` (``dsyevr``), ``qr(x, LAPACK = TRUE)`` with ``qr.qty``/``qr.qy``
# (``dgeqp3``, ``dormqr``) and ``solve`` (``dgesv``), the default LINPACK
# ``qr`` with ``qr.coef``/``qr.qy``, ``lm.fit``'s ``Cdqrls`` and ``svd``
# (``dgesdd``), and mgcv's ``slanczos`` (Lanczos with
# ``dstedc`` on its tridiagonal), against R's own outputs in
# ``tests/fixtures/lapack`` (written by ``tests/scripts/make_lapack_fixtures.R``).
#
# The inputs are rebuilt here from R's generator (``set.seed``/``runif``
# reproduced by :mod:`hea.R.rng`) or from integer arithmetic, so they hold the
# same bits R used. With the compiled port and the arithmetic the fixtures were
# written under (``PINNED_ARITHMETIC``) every output must be R's to the bit.
# Elsewhere the BLAS rounds differently, so eigenvalues are compared to a
# tolerance and eigenvectors through the residual and orthogonality they must
# satisfy.


FIX = FIXTURE_ROOT / "lapack"
EXACT_EIGEN = PINNED_ARITHMETIC and rs_fn("r_dsyevr") is not None
EXACT_LANCZOS = PINNED_ARITHMETIC and rs_fn("r_dstedc") is not None
EXACT_QR = PINNED_ARITHMETIC and rs_fn("r_dgeqp3") is not None
EXACT_SOLVE = PINNED_ARITHMETIC and rs_fn("r_dgesv") is not None
EXACT_SVD = PINNED_ARITHMETIC and rs_fn("r_dgesdd") is not None


def _unif_sym(seed: int, n: int) -> np.ndarray:
    U = RGenerator(seed).uniform(size=n * n).reshape(n, n, order="F")
    return U + U.T


def _diffpen50() -> np.ndarray:
    D = np.diff(np.eye(50), 2, axis=0)
    return D.T @ D


def _clus36() -> np.ndarray:
    u = RGenerator(4).uniform(size=36)
    return np.kron(np.eye(12), np.ones((3, 3))) + np.diag(u) * 1e-10


def _asym45() -> np.ndarray:
    """Not symmetric: ``eigen(symmetric = TRUE)`` reads the lower triangle."""
    return RGenerator(9).uniform(size=45 * 45).reshape(45, 45, order="F")


CASES = {
    "rand6": lambda: _unif_sym(1, 6),
    "rand40": lambda: _unif_sym(2, 40),
    "rand140": lambda: _unif_sym(3, 140),
    "diffpen50": _diffpen50,
    "clus36": _clus36,
    "asym45": _asym45,
}


def _read(name: str, shape=None) -> np.ndarray:
    x = np.fromfile(FIX / name, dtype="<f8")
    return x if shape is None else x.reshape(shape, order="F")


@pytest.mark.parametrize("name", sorted(CASES))
def test_eigen_symmetric_matches_r(name: str):
    A = CASES[name]()
    n = A.shape[0]
    vals_r = _read(f"eigen_{name}_values.bin")
    vecs_r = _read(f"eigen_{name}_vectors.bin", (n, n))
    only_r = _read(f"eigen_{name}_onlyvalues.bin")
    w, V = r_eigen_sym(A)
    w_only = r_eigen_sym(A, only_values=True)
    if EXACT_EIGEN:
        np.testing.assert_array_equal(w, vals_r)
        np.testing.assert_array_equal(V, vecs_r)
        np.testing.assert_array_equal(w_only, only_r)
        return
    scale = max(1.0, float(np.abs(vals_r).max()))
    np.testing.assert_allclose(w, vals_r, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(w_only, only_r, rtol=0, atol=1e-12 * scale)
    lower = np.tril(A) + np.tril(A, -1).T
    np.testing.assert_allclose(lower @ V, V * w, rtol=0, atol=1e-11 * scale)
    np.testing.assert_allclose(V.T @ V, np.eye(n), rtol=0, atol=1e-12)


@pytest.mark.parametrize("path", ["rs", "py"])
@pytest.mark.parametrize(("seed", "n", "k"), [(5, 120, 10), (6, 300, 20)])
def test_slanczos_matches_mgcv(seed: int, n: int, k: int, path: str, monkeypatch):
    """mgcv's Rlanczos, through the extension's port and through the Python
    loop it falls back to."""
    if path == "rs" and rs_fn("tp_rlanczos") is None:
        pytest.skip("the Rlanczos port lives in hea._rs")
    if path == "py":
        monkeypatch.setattr("hea.formula._tp_rlanczos_rs", None)
    A = _unif_sym(seed, n)
    vals_r = _read(f"slanczos_{n}_{k}_values.bin")
    vecs_r = _read(f"slanczos_{n}_{k}_vectors.bin", (n, k))
    vals, vecs = _tp_rlanczos(A, k, -1, tol=float(np.finfo(float).eps) ** 0.5)
    if EXACT_LANCZOS:
        np.testing.assert_array_equal(vals, vals_r)
        np.testing.assert_array_equal(vecs, vecs_r)
        return
    scale = float(np.abs(vals_r).max())
    np.testing.assert_allclose(vals, vals_r, rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(A @ vecs, vecs * vals, rtol=0, atol=1e-6 * scale)


def _unif_mat(g: RGenerator, n: int, p: int) -> np.ndarray:
    return g.uniform(size=n * p).reshape(n, p, order="F")


def _close(got, ref, scale: float = 1.0) -> None:
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * max(1.0, scale))


def test_qr_lapack_matches_r():
    g = RGenerator(41)
    X = _unif_mat(g, 150, 140)
    Y = _unif_mat(g, 150, 3)
    q = r_qr_lapack(X)
    qty = r_qr_qy_lapack(q, Y, transpose=True)
    qy = r_qr_qy_lapack(q, Y)
    R = r_qr_R(q)
    if EXACT_QR:
        np.testing.assert_array_equal(q["qr"], _read("qrl_qr.bin", (150, 140)))
        np.testing.assert_array_equal(q["qraux"], _read("qrl_qraux.bin", None))
        np.testing.assert_array_equal(
            q["pivot"], _read("qrl_pivot.bin", None).astype(int)
        )
        np.testing.assert_array_equal(qty, _read("qrl_qty.bin", (150, 3)))
        np.testing.assert_array_equal(qy, _read("qrl_qy.bin", (150, 3)))
        np.testing.assert_array_equal(R, _read("qrl_R.bin", (140, 140)))
        return
    full = np.vstack([R, np.zeros((10, 140))])
    _close(r_qr_qy_lapack(q, full), X[:, q["pivot"] - 1], 140.0)
    _close(r_qr_qy_lapack(q, qty), Y, 150.0)


def _dgeqp3_fixed(path: str, monkeypatch) -> tuple:
    if path == "rs" and rs_fn("r_dgeqp3_jpvt") is None:
        pytest.skip("the dgeqp3 port lives in hea._rs")
    if path == "py":
        monkeypatch.setattr("hea._rlinalg._r_dgeqp3_jpvt_rs", None)
        monkeypatch.setattr("hea._rlinalg._r_dormqr_rs", None)
    X = _unif_mat(RGenerator(43), 30, 8)
    X[:, 4] *= 10.0
    # non-zero entries fix columns 0, 2, 3, 5 and 6, as gdiPK's second QR
    # passes the first one's 0-based pivots
    jp = np.array([3, 0, 1, 7, 0, 5, 2, 0])
    return X, jp, r_dgeqp3(X, jp)


@pytest.mark.parametrize("path", ["rs", "py"])
def test_dgeqp3_fixed_columns(path: str, monkeypatch):
    """LAPACK's dgeqp3 with columns fixed through ``JPVT``, through the
    extension's port of R's and through the driver over SciPy's LAPACK it
    falls back to: the fixed columns move to the front in their order, the
    free ones follow by norm (the scaled column first), and ``Q R`` is the
    permuted matrix, ``Q`` applied by ``r_dormqr_left``."""
    X, _, (qr, tau, jpvt) = _dgeqp3_fixed(path, monkeypatch)
    perm = (jpvt - 1).tolist()
    assert perm[:5] == [0, 2, 3, 5, 6]
    assert perm[5] == 4
    assert sorted(perm) == list(range(8))
    R = np.vstack([np.triu(qr[:8]), np.zeros((22, 8))])
    _close(r_dormqr_left(qr, tau, R, False), X[:, jpvt - 1], 10.0)
    _close(r_dormqr_left(qr, tau, X[:, jpvt - 1], True), R, 10.0)


def test_dgeqp3_fixed_columns_paths_agree(monkeypatch):
    """The extension's dgeqp3 and the SciPy driver pick the same
    permutation and the same factor."""
    if rs_fn("r_dgeqp3_jpvt") is None:
        pytest.skip("the dgeqp3 port lives in hea._rs")
    _, _, (qr_rs, tau_rs, jp_rs) = _dgeqp3_fixed("rs", monkeypatch)
    _, _, (qr_py, tau_py, jp_py) = _dgeqp3_fixed("py", monkeypatch)
    np.testing.assert_array_equal(jp_rs, jp_py)
    _close(qr_py, qr_rs, 10.0)
    _close(tau_py, tau_rs)


def test_qr_linpack_matches_r():
    g = RGenerator(42)
    Z = _unif_mat(g, 40, 9)
    Z[:, 8] = Z[:, 0] + Z[:, 1]
    W = _unif_mat(g, 40, 2)
    q = r_qr(Z)
    assert q["rank"] == int(_read("qr_rank.bin", None)[0]) == 8
    np.testing.assert_array_equal(q["pivot"], _read("qr_pivot.bin", None).astype(int))
    coef = r_qr_coef(q, W)
    coef_r = _read("qr_coef.bin", (9, 2))
    np.testing.assert_array_equal(np.isnan(coef), np.isnan(coef_r))
    if EXACT_QR:
        np.testing.assert_array_equal(q["qr"], _read("qr_qr.bin", (40, 9)))
        np.testing.assert_array_equal(q["qraux"], _read("qr_qraux.bin", None))
        np.testing.assert_array_equal(np.nan_to_num(coef), np.nan_to_num(coef_r))
        np.testing.assert_array_equal(r_qr_qy(q, W), _read("qr_qy.bin", (40, 2)))
        return
    _close(np.nan_to_num(coef), np.nan_to_num(coef_r), 10.0)
    _close(r_qr_qy(q, W), _read("qr_qy.bin", (40, 2)), 10.0)


def test_solve_matches_r():
    g = RGenerator(43)
    A = _unif_mat(g, 70, 70)
    B = _unif_mat(g, 70, 2)
    x, inv = r_solve(A, B), r_solve(A)
    if EXACT_SOLVE:
        np.testing.assert_array_equal(x, _read("solve_ab.bin", (70, 2)))
        np.testing.assert_array_equal(inv, _read("solve_inv.bin", (70, 70)))
        return
    _close(A @ x, B, 70.0)
    _close(A @ inv, np.eye(70), 70.0)


def test_solve_reports_singularity_as_r():
    with pytest.raises(np.linalg.LinAlgError, match=r"exactly singular: U\[2,2\] = 0"):
        r_solve(np.array([[1.0, 2.0], [2.0, 4.0]]))


@pytest.mark.parametrize(
    ("name", "n", "p", "deficient"), [("s", 12, 4, False), ("d", 60, 6, True)]
)
def test_cdqrls_matches_r(name: str, n: int, p: int, deficient: bool):
    from hea.R.linalg import Cdqrls

    g = RGenerator(44)
    Xs, ys = _unif_mat(g, 12, 4), g.uniform(size=12)
    Xd, yd = _unif_mat(g, 60, 6), g.uniform(size=60)
    Xd[:, 5] = Xd[:, 0] - Xd[:, 1]
    X, y = (Xs, ys) if name == "s" else (Xd, yd)
    z = Cdqrls(X, y, 1e-7)
    assert z["rank"] == (p - 1 if deficient else p)
    got = np.concatenate(
        [
            np.asarray(z["coefficients"], float),
            np.asarray(z["residuals"], float),
            np.asarray(z["effects"], float),
            np.asarray(z["qraux"], float),
            np.asarray(z["qr"], float).ravel(order="F"),
        ]
    )
    ref = np.fromfile(FIX / f"cdqrls_{name}.bin", dtype="<f8")
    if PINNED_ARITHMETIC:
        np.testing.assert_array_equal(got, ref)
    else:
        # dqrdc2 still builds a Householder reflector for each column it moved
        # past the rank, from what rounding left of that column, scaled to
        # unit length: those rows of qr and that qraux are the residue of
        # this BLAS's rounding, not the data's.
        rank = int(z["rank"])
        keep = np.ones(got.size, dtype=bool)
        at_qraux = p + 2 * n
        keep[at_qraux + rank : at_qraux + p] = False
        at_qr = at_qraux + p
        for j in range(rank, p):
            keep[at_qr + j * n + rank : at_qr + (j + 1) * n] = False
        np.testing.assert_allclose(got[keep], ref[keep], rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    "seed, n, p",
    [
        (51, 12, 8),
        (52, 40, 40),
        (53, 30, 70),
        (54, 200, 30),
        (55, 7, 5),
        (56, 3, 3),
        (57, 140, 140),
    ],
)
def test_svd_matches_r(seed: int, n: int, p: int):
    """``svd(X)`` (``jobu = 'S'``), ``svd(X, 0, 0)`` (``'N'``) and
    ``svd(X, nrow(X), ncol(X))`` (``'A'``): tall, wide and square, past the
    divide-and-conquer threshold and the QR/LQ-first ratio."""
    X = _unif_mat(RGenerator(seed), n, p)
    k = min(n, p)
    for job, nu, nv in (("S", None, None), ("N", 0, 0), ("A", n, p)):
        sv = r_svd(X, nu, nv)
        ref = _read(f"svd_{n}x{p}_{job}.bin", None)
        if job == "N":
            if EXACT_SVD:
                np.testing.assert_array_equal(sv["d"], ref)
            else:
                np.testing.assert_allclose(sv["d"], ref, rtol=1e-12, atol=1e-12)
            continue
        uc, vc = (k, k) if job == "S" else (n, p)
        d = ref[:k]
        u = ref[k : k + n * uc].reshape(n, uc, order="F")
        v = ref[k + n * uc :].reshape(p, vc, order="F")
        if EXACT_SVD:
            np.testing.assert_array_equal(sv["d"], d)
            np.testing.assert_array_equal(sv["u"], u)
            np.testing.assert_array_equal(sv["v"], v)
            continue
        np.testing.assert_allclose(sv["d"], d, rtol=1e-12, atol=1e-12)
        recon = sv["u"][:, :k] @ np.diag(sv["d"]) @ sv["v"][:, :k].T
        _close(recon, X, float(d[0]))
        _close(sv["u"].T @ sv["u"], np.eye(uc))
        _close(sv["v"].T @ sv["v"], np.eye(vc))


@pytest.mark.parametrize(
    ("a", "flag"),
    [
        ([1.0, 2.0, 3.0], False),
        ([1e308, 1e308], True),
        ([0.0, 1e308, 1e308], True),
        ([1e308, 0.0, 1e308], False),
        ([np.nan], True),
        ([[1e308, 1.0], [1e308, 1.0]], True),
        ([[1e308, 1e308], [1.0, 1.0]], False),
    ],
)
def test_matprod_nan_screen_is_rs(a, flag):
    """R's ``%*%`` hands the BLAS only operands its ``mayHaveNaNOrInf``
    (array.c:643) passes: an odd first element, then each pair's sum, taken
    in column-major order, must be finite - so two huge finite entries whose
    sum overflows send the product to the plain loop too."""
    from hea._rlinalg import r_may_have_nan_or_inf

    assert r_may_have_nan_or_inf(np.array(a)) is flag


def test_matprod_safe_covers_every_arrangement():
    """A matrix whose own pairs pass R's screen can still fail it transposed
    or subset; ``r_matprod_safe`` answers for every arrangement, so a caller
    may skip the scans of ``t(x)`` and ``x[good, ]`` too."""
    from hea._rlinalg import r_matprod_safe, r_may_have_nan_or_inf

    a = np.array([[1e308, 1e308], [1.0, 1.0]])
    assert not r_may_have_nan_or_inf(a)
    assert r_may_have_nan_or_inf(np.asfortranarray(a.T))
    assert not r_matprod_safe(a)
    assert r_matprod_safe(np.array([[1.0, -2.0], [3.0, 4.0]]))
    assert not r_matprod_safe(np.array([[1.0, np.inf]]))


# ---------------------------------------------------------------------------
# Model comparison: ``anova``, ``AIC``/``BIC``, ``add1``/``drop1``/``step``.
#
# * ``anova(...)`` — multi-model tables across the lm, glm, gam and gmm
#   dispatch branches, and the single-model forms (``anova(lm)`` Type I,
#   ``anova(gam)`` parametric and smooth tables).
# * ``AIC()`` / ``BIC()`` — printed comparison tables.
# * ``drop1``/``add1``/``step`` — R's printed tables for lm and glm.
#
# Numerical pins come from R / mgcv. The comment next to each test names
# the R behaviour it locks in (denominator choice, label flip, recalibrated
# AIC, marginality scope, …).


# R 4.6.0's printed tables for the calls the tests below make.
R_D_LM_F = """\
Single term deletions

Model:
Sepal.Length ~ Petal.Length + Species
             Df Sum of Sq    RSS     AIC F value    Pr(>F)    
<none>                    16.682 -321.45                      
Petal.Length  1   22.2745 38.956 -196.23 194.950 < 2.2e-16 ***
Species       2    7.8434 24.525 -267.64  34.323 6.053e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_GLM_F = """\
Single term deletions

Model:
Sepal.Length ~ Petal.Length + Species
             Df Deviance    AIC F value    Pr(>F)    
<none>            16.682 106.23                      
Petal.Length  1   38.956 231.45 194.950 < 2.2e-16 ***
Species       2   24.525 160.04  34.323 6.053e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_GLM_CHISQ = """\
Single term deletions

Model:
Sepal.Length ~ Petal.Length + Species
             Df Deviance    AIC scaled dev. Pr(>Chi)    
<none>            16.682 106.23                         
Petal.Length  1   38.956 231.45     127.219  < 2e-16 ***
Species       2   24.525 160.04      57.808  2.8e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_QUINE_CHISQ = """\
Single term deletions

Model:
Days ~ Sex + Age + Eth + Lrn
       Df Deviance    AIC     LRT  Pr(>Chi)    
<none>      1696.7 2299.2                      
Sex     1   1711.1 2311.6  14.404 0.0001475 ***
Age     3   1865.0 2461.5 168.324 < 2.2e-16 ***
Eth     1   1863.5 2464.0 166.845 < 2.2e-16 ***
Lrn     1   1742.5 2343.0  45.798 1.311e-11 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_TREES_CHISQ = """\
Single term deletions

Model:
Volume ~ log(Girth) + log(Height)
            Df Deviance    AIC scaled dev. Pr(>Chi)    
<none>           0.8002 185.65                         
log(Girth)   1   4.8617 336.33     152.678   <2e-16 ***
log(Height)  1   0.8592 185.87       2.219   0.1363    
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_LM_K = """\
Single term deletions

Model:
Sepal.Length ~ Petal.Length + Species
             Df Sum of Sq    RSS     AIC F value    Pr(>F)    
<none>                    16.682 -309.41                      
Petal.Length  1   22.2745 38.956 -187.20 194.950 < 2.2e-16 ***
Species       2    7.8434 24.525 -261.62  34.323 6.053e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_GLM_RAO = """\
Single term deletions

Model:
Sepal.Length ~ Petal.Length + Species
             Df Deviance    AIC scaled Rao sc.  Pr(>Chi)    
<none>            16.682 106.23                             
Petal.Length  1   38.956 231.45        194.950 < 2.2e-16 ***
Species       2   24.525 160.04         68.646 1.241e-15 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_LM_CHISQ = """\
Single term deletions

Model:
Sepal.Length ~ Petal.Length + Species
             Df Sum of Sq    RSS     AIC Pr(>Chi)    
<none>                    16.682 -321.45             
Petal.Length  1   22.2745 38.956 -196.23  < 2e-16 ***
Species       2    7.8434 24.525 -267.64  2.8e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_D_LM_1 = """\
Single term deletions

Model:
Sepal.Length ~ 1
       Df Sum of Sq    RSS     AIC
<none>              102.17 -55.602
"""
R_A_LM_F = """\
Single term additions

Model:
Sepal.Length ~ Petal.Length
            Df Sum of Sq    RSS     AIC F value    Pr(>F)    
<none>                   24.525 -267.64                      
Petal.Width  1    0.6443 23.881 -269.63  3.9663   0.04827 *  
Species      2    7.8434 16.682 -321.45 34.3231 6.053e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_A_GLM_CHISQ = """\
Single term additions

Model:
Sepal.Length ~ Petal.Length
            Df Deviance    AIC scaled dev. Pr(>Chi)    
<none>           24.525 160.04                         
Petal.Width  1   23.881 158.05       3.994  0.04567 *  
Species      2   16.682 106.23      57.808  2.8e-13 ***
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_A_QUINE_CHISQ = """\
Single term additions

Model:
Days ~ Sex
       Df Deviance    AIC     LRT  Pr(>Chi)    
<none>      2057.2 2649.7                      
Age     3   1908.3 2506.8 148.955 < 2.2e-16 ***
Eth     1   1875.1 2469.6 182.139 < 2.2e-16 ***
Lrn     1   2049.2 2643.7   8.032  0.004595 ** 
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_NA_DROP1 = """\
Single term deletions

Model:
y ~ a + b + c + d + e
       Df Deviance    AIC    LRT Pr(>Chi)  
<none>      586.03 598.03                  
a       1   586.85 596.85 0.8208  0.36494  
b       1   589.37 599.37 3.3392  0.06765 .
c       1   586.67 596.67 0.6390  0.42408  
d       1   588.76 598.76 2.7371  0.09804 .
e       1   586.21 596.21 0.1870  0.66541  
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1
"""
R_NA_ADD1 = """\
Single term additions

Model:
y ~ a + b
       Df Deviance    AIC     LRT Pr(>Chi)
<none>      589.54 619.18                 
c       1   589.00 620.64 0.53999   0.4624
d       1   586.90 618.54 2.64101   0.1041
e       1   589.26 620.90 0.27900   0.5974
"""


def _capture(fn, *args, **kwargs) -> str:
    """Run ``fn(*args, **kwargs)`` and return what it printed to stdout,
    followed by its value when that is an anova table, as R's top level
    prints it."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        v = fn(*args, **kwargs)
        if isinstance(v, (Anova, AnovaGam)):
            print(v)
    return buf.getvalue()


def _fits_anova_poisson_quine():
    d = load_dataset("MASS", "quine")
    fam = Poisson(link="log")
    return [
        glm("Days ~ Sex + Age", d, family=fam),
        glm("Days ~ Sex + Age + Eth + Lrn", d, family=fam),
    ]


def _fits_anova_gamma_trees():
    d = load_dataset("R", "trees")
    fam = Gamma(link="inverse")
    return [
        glm("Volume ~ log(Girth)", d, family=fam),
        glm("Volume ~ log(Height) + log(Girth)", d, family=fam),
    ]


def _fits_anova_gaussian_iris():
    d = load_dataset("R", "iris")
    fam = Gaussian()
    return [
        glm("Sepal.Length ~ 1", d, family=fam),
        glm("Sepal.Length ~ Petal.Length", d, family=fam),
        glm("Sepal.Length ~ Petal.Length + Species", d, family=fam),
    ]


def _fits_anova_binomial_menarche():
    d = load_dataset("MASS", "menarche")
    p = (d["Menarche"] / d["Total"]).rename("p")
    d2 = d.with_columns(p)
    w = d["Total"].to_numpy().astype(float)
    fam = Binomial(link="logit")
    return [
        glm("p ~ 1", d2, family=fam, weights=w),
        glm("p ~ Age", d2, family=fam, weights=w),
    ]


ANOVA_CASES = {
    "anova_poisson_quine": _fits_anova_poisson_quine,
    "anova_gamma_trees": _fits_anova_gamma_trees,
    "anova_gaussian_iris": _fits_anova_gaussian_iris,
    "anova_binomial_menarche": _fits_anova_binomial_menarche,
}


@pytest.mark.parametrize("oid", list(ANOVA_CASES.keys()))
def test_anova_glm(oid: str):
    """``anova.glmlist`` on the oracle's fits, in the order given: residual
    df and deviance, the changes, and the default test's columns (Chisq
    for a family whose dispersion is 1, F for one whose is NA)."""
    o = load_glm_oracle(oid)
    t = anova(*ANOVA_CASES[oid]()).table

    np.testing.assert_array_equal(
        t["Resid. Df"].to_numpy(), np.asarray(o["resid_df"], dtype=float)
    )
    np.testing.assert_allclose(t["Resid. Dev"].to_numpy(), o["resid_dev"], atol=5e-3)
    test = o["test"]
    stat_col = "F" if test == "F" else "Deviance"
    p_col = "Pr(>F)" if test == "F" else "Pr(>Chi)"
    assert p_col in t.columns
    for i in range(len(o["df"])):
        if o["df"][i] is None:
            assert t["Df"][i] is None and t["Deviance"][i] is None
            assert t[stat_col][i] is None and t[p_col][i] is None
            continue
        assert t["Df"][i] == o["df"][i]
        np.testing.assert_allclose(t["Deviance"][i], o["deviance"][i], atol=5e-3)
        np.testing.assert_allclose(t[stat_col][i], o["stat"][i], atol=5e-3)
        if o["pvalue"][i] > 1e-10:
            np.testing.assert_allclose(t[p_col][i], o["pvalue"][i], atol=5e-3)
        else:
            assert t[p_col][i] < 1e-6


def test_anova_glm_test_argument():
    """`test=` switches the statistic: Chisq (the binomial default) and LRT
    are the same test; F on a binomial warns as R's ``anova.glmlist``
    does. Wood's heart data, ``cbind(ha, ok) ~ ck`` in the proportion +
    weights form; R's deviance is 234.78."""
    heart = pl.DataFrame(
        {
            "ck": [20, 60, 100, 140, 180, 220, 260, 300, 340, 380, 420, 460],
            "ha": [2, 13, 30, 30, 21, 19, 18, 13, 19, 15, 7, 8],
            "ok": [88, 26, 8, 5, 0, 1, 1, 1, 1, 0, 0, 0],
        }
    ).with_columns(
        n=pl.col("ha") + pl.col("ok"),
        p=pl.col("ha") / (pl.col("ha") + pl.col("ok")),
    )
    n = heart["n"].to_numpy()
    m0 = glm("p ~ 1", data=heart, family=Binomial(link="logit"), weights=n)
    m1 = glm("p ~ ck", data=heart, family=Binomial(link="logit"), weights=n)

    outs = [
        _capture(anova, m0, m1, **kw) for kw in [{}, {"test": "Chisq"}, {"test": "LRT"}]
    ]
    assert outs[0] == outs[1] == outs[2]
    assert "Pr(>Chi)" in outs[0] and "234.78" in outs[0]

    with pytest.warns(UserWarning, match="using F test with a 'binomial' family"):
        out = _capture(anova, m0, m1, test="F")
    assert "Pr(>F)" in out and "234.78" in out


def test_anova_glm_F_on_scale_known_pins_to_R():
    """`test='F'` on a Poisson fit: F = Δdev / Δdf against dispersion 1 on
    infinite df, with R's warning. Pinned to R's ``anova(m0, m1, test='F')``
    on MASS::quine."""
    d = load_dataset("MASS", "quine")
    fam = Poisson(link="log")
    m0 = glm("Days ~ Sex + Age", d, family=fam)
    m1 = glm("Days ~ Sex + Age + Eth + Lrn", d, family=fam)
    with pytest.warns(UserWarning, match="using F test with a 'poisson' family"):
        t = anova(m0, m1, test="F").table
    assert "F" in t.columns and "Pr(>F)" in t.columns
    assert "Pr(>Chi)" not in t.columns
    assert t["Df"][1] == 2
    np.testing.assert_allclose(t["Deviance"][1], 211.5687, atol=5e-3)
    np.testing.assert_allclose(t["F"][1], 105.78436, atol=5e-3)
    assert t["Pr(>F)"][1] < 1e-20


def test_anova_glm_F_three_model_uses_full_dispersion():
    """3+ models with ``test='F'``: every row's denominator is the
    dispersion of the model with the fewest residual df. Pinned to R's
    ``anova(m0, m1, m2, test='F')`` on Gamma trees."""
    d = load_dataset("R", "trees")
    fam = Gamma(link="inverse")
    m0 = glm("Volume ~ 1", d, family=fam)
    m1 = glm("Volume ~ log(Girth)", d, family=fam)
    m2 = glm("Volume ~ log(Height) + log(Girth)", d, family=fam)
    t = anova(m0, m1, m2, test="F").table
    assert t["Resid. Df"].to_list() == [30, 29, 28]
    np.testing.assert_allclose(
        t["Resid. Dev"].to_numpy(), [8.3172, 0.8592, 0.8002], atol=5e-4
    )
    assert t["Df"][1] == 1
    np.testing.assert_allclose(t["Deviance"][1], 7.4580, atol=5e-4)
    np.testing.assert_allclose(t["F"][1], 280.35781, atol=5e-3)
    np.testing.assert_allclose(t["Pr(>F)"][1], 4.0473e-16, rtol=5e-2)
    assert t["Df"][2] == 1
    np.testing.assert_allclose(t["Deviance"][2], 0.05902, atol=5e-4)
    np.testing.assert_allclose(t["F"][2], 2.21882, atol=5e-4)
    np.testing.assert_allclose(t["Pr(>F)"][2], 0.14752, atol=5e-4)


def test_anova_glm_F_explicit_matches_auto_on_unknown_scale():
    """A Gamma family's dispersion is NA, so the default test is F: the
    default and ``test='F'`` give the same table."""
    d = load_dataset("R", "trees")
    fam = Gamma(link="inverse")
    m0 = glm("Volume ~ log(Girth)", d, family=fam)
    m1 = glm("Volume ~ log(Height) + log(Girth)", d, family=fam)
    t_auto = anova(m0, m1).table
    t_f = anova(m0, m1, test="F").table
    assert t_auto.columns == t_f.columns
    assert t_auto.equals(t_f, null_equal=True)


def test_anova_glm_F_printed_table_has_F_and_Pr_columns():
    """The printed ``anova(..., test='F')`` table has the F-test columns."""
    d = load_dataset("R", "trees")
    fam = Gamma(link="inverse")
    m0 = glm("Volume ~ log(Girth)", d, family=fam)
    m1 = glm("Volume ~ log(Height) + log(Girth)", d, family=fam)
    out = _capture(anova, m0, m1, test="F")
    assert "F" in out and "Pr(>F)" in out
    assert "Pr(>Chi)" not in out
    assert "2.2188" in out


def test_anova_lm_test_argument_is_anova_lmlists():
    """``anova.lmlist``'s ``test=``: ``"Chisq"`` replaces the F columns with
    ``Pr(>Chi)``, ``None`` drops the test, a bad name is ``match.arg``'s
    error, and a single lm ignores it."""
    d = load_dataset("R", "iris")
    m1 = lm("Sepal.Length ~ Petal.Length", d)
    m2 = lm("Sepal.Length ~ Petal.Length + Petal.Width", d)
    assert anova(m1, m2, test="Chisq").table.columns[-1] == "Pr(>Chi)"
    assert anova(m1, m2, test=None).table.columns[-1] == "Sum of Sq"
    with pytest.raises(ValueError, match="'arg' should be one of"):
        anova(m1, m2, test="bogus")
    assert repr(anova(m2, test="Chisq")) == repr(anova(m2))


def test_anova_gam_single_pins_to_mgcv_on_trees():
    """``anova(gam_single)`` should produce mgcv's anova.gam single-model
    output: parametric Terms F-table + smooth significance table."""
    trees = load_dataset("mgcv", "trees").with_columns(
        Hclass=((pl.col("Height") / 10).floor() - 5)
        .cast(pl.Int64)
        .replace_strict(
            [1, 2, 3],
            ["small", "medium", "large"],
            return_dtype=pl.Enum(["small", "medium", "large"]),
        ),
    )
    ct7 = gam("Volume ~ Hclass + s(Girth)", family=Gamma(link="log"), data=trees)
    out = _capture(anova, ct7)
    assert "Family: Gamma" in out
    assert "Volume ~ Hclass + s(Girth)" in out
    assert "Parametric Terms:" in out
    assert "Hclass" in out
    assert "6.802" in out  # F-stat
    assert "0.00428" in out  # p-value
    assert "Approximate significance of smooth terms:" in out
    assert "s(Girth)" in out
    assert "2.444" in out
    assert "3.076" in out
    assert "152.7" in out


def test_anova_gam_two_model_F_pins_to_mgcv_on_trees():
    """`anova(gam1, gam2)` on Gamma family auto-picks F (unknown-scale)
    and matches mgcv's ``anova.gam`` numerics. Locks the residual-df
    convention (``n - sum(edf1)``, not ``n - sum(edf)``), the F denom
    (the *full* model's ``scale``), and the F-test against
    ``F(Δdf, df_residual_full)``.
    """
    trees = load_dataset("R", "trees")
    fam = Gamma(link="log")
    g1 = gam("Volume ~ s(Girth)", data=trees, family=fam)
    g2 = gam("Volume ~ s(Girth) + s(Height)", data=trees, family=fam)
    df = anova(g1, g2).table
    assert "F" in df.columns and "Pr(>F)" in df.columns
    np.testing.assert_allclose(
        df["Resid. Df"].to_numpy(), [26.6424, 25.9560], atol=5e-4
    )
    np.testing.assert_allclose(df["Resid. Dev"].to_numpy(), [0.3787, 0.1842], atol=5e-4)
    np.testing.assert_allclose(df["Df"][1], 0.6864, atol=5e-4)
    np.testing.assert_allclose(df["Deviance"][1], 0.1945, atol=5e-4)
    np.testing.assert_allclose(df["F"][1], 41.0742, atol=5e-3)
    np.testing.assert_allclose(df["Pr(>F)"][1], 7.487e-06, rtol=1e-3)


def test_anova_gam_three_model_F_walk_pins_to_mgcv_on_trees():
    """3-model F walk: each row's F denom is the *full* model's scale,
    not the immediately-preceding row's. Pinned to mgcv.
    """
    trees = load_dataset("R", "trees")
    fam = Gamma(link="log")
    g0 = gam("Volume ~ 1", data=trees, family=fam)
    g1 = gam("Volume ~ s(Girth)", data=trees, family=fam)
    g2 = gam("Volume ~ s(Girth) + s(Height)", data=trees, family=fam)
    df = anova(g0, g1, g2, test="F").table
    np.testing.assert_allclose(
        df["Resid. Df"].to_numpy(), [30.0, 26.6424, 25.9560], atol=5e-4
    )
    np.testing.assert_allclose(df["Df"][1], 3.3576, atol=5e-4)
    np.testing.assert_allclose(df["Deviance"][1], 7.9385, atol=5e-4)
    np.testing.assert_allclose(df["F"][1], 342.7106, atol=5e-2)
    assert df["Pr(>F)"][1] < 1e-15
    np.testing.assert_allclose(df["F"][2], 41.0742, atol=5e-3)
    np.testing.assert_allclose(df["Pr(>F)"][2], 7.487e-06, rtol=1e-3)


def test_anova_gam_explicit_chisq_on_unknown_scale():
    """`test='Chisq'` overrides the default F for unknown-scale families.
    Stat = Δdev / dispersion_full, p from chi-square. Pinned to mgcv.
    """
    trees = load_dataset("R", "trees")
    fam = Gamma(link="log")
    g1 = gam("Volume ~ s(Girth)", data=trees, family=fam)
    g2 = gam("Volume ~ s(Girth) + s(Height)", data=trees, family=fam)
    df = anova(g1, g2, test="Chisq").table
    assert "F" not in df.columns
    assert "Pr(>Chi)" in df.columns
    np.testing.assert_allclose(df["Deviance"][1], 0.1945, atol=5e-4)
    np.testing.assert_allclose(df["Pr(>Chi)"][1], 4.8926e-08, rtol=1e-3)


def test_anova_gam_residual_df_uses_edf1_not_edf():
    """anova.gam gives each fit the residual df ``n - sum(edf1)`` (a GCV
    fit has no edf2), not its own ``n - sum(edf)`` (``g.df_residuals``):
    edf1 is the 1-step effective df designed for hypothesis testing.
    """
    trees = load_dataset("R", "trees")
    fam = Gamma(link="log")
    g = gam("Volume ~ s(Girth)", data=trees, family=fam)
    g2 = gam("Volume ~ s(Girth) + s(Height)", data=trees, family=fam)
    rdf_anova = anova(g, g2).table["Resid. Df"][0]
    rdf_naive = g.n - float(np.sum(g.edf))
    rdf_edf1 = g.n - float(np.sum(g.edf1))
    np.testing.assert_allclose(rdf_anova, rdf_edf1, rtol=1e-12)
    assert abs(rdf_anova - rdf_naive) > 0.5  # they really differ
    np.testing.assert_allclose(rdf_anova, 26.6424, atol=5e-4)


def test_anova_gam_test_argument_validation():
    """LRT gives Chisq's p-values; anova.gam refuses any test but Chisq,
    LRT and F among several fits ("un-supported test")."""
    trees = load_dataset("R", "trees")
    fam = Gamma(link="log")
    g1 = gam("Volume ~ s(Girth)", data=trees, family=fam)
    g2 = gam("Volume ~ s(Girth) + s(Height)", data=trees, family=fam)

    df_chi = anova(g1, g2, test="Chisq").table
    df_lrt = anova(g1, g2, test="LRT").table
    assert df_chi.columns == df_lrt.columns
    np.testing.assert_allclose(
        df_chi["Pr(>Chi)"].to_list()[1:],
        df_lrt["Pr(>Chi)"].to_list()[1:],
        rtol=1e-12,
    )

    with pytest.raises(ValueError, match="un-supported test"):
        anova(g1, g2, test="Rao")
    with pytest.raises(ValueError, match="un-supported test"):
        anova(g1, g2, test="bogus")


def test_aic_bic_dispatch_on_glm():
    fits = _fits_anova_gaussian_iris()
    aic_table = AIC(*fits)
    bic_table = BIC(*fits)
    assert aic_table["AIC"].to_list() == pytest.approx([m.AIC for m in fits])
    assert bic_table["BIC"].to_list() == pytest.approx([m.BIC for m in fits])


def test_drop1_lm_F_test_pins_to_R_on_iris():
    """`drop1(lm, test="F")` prints R's drop1.lm table on iris: the
    extractAIC column and the F tests."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length + Species", iris)
    assert _capture(drop1, m, test="F") == R_D_LM_F


def test_drop1_lm_no_test_omits_F_columns():
    """`drop1(lm)` (no test) shows just Df/Sum of Sq/RSS/AIC."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length + Species", iris)
    out = _capture(drop1, m)
    assert "F value" not in out
    assert "Pr(>F)" not in out
    for col in ("Df", "Sum of Sq", "RSS", "AIC"):
        assert col in out


def test_drop1_lm_AIC_uses_extractAIC_not_AIC_lm():
    """The AIC column is ``extractAIC.lm``'s ``n*log(RSS/n) + 2*edf``, not
    ``AIC.lm``; the two differ by a constant (R: -321.44881801365727 and
    106.23274194774459)."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length + Species", iris)
    edf, aic = _extract_aic(m)
    assert edf == 4.0
    np.testing.assert_allclose(aic, -321.44881801365727, rtol=1e-13)
    np.testing.assert_allclose(m.AIC, 106.23274194774459, rtol=1e-13)


def test_drop1_glm_F_pins_to_R_on_iris_gaussian():
    """`drop1(glm, test="F")` on a gaussian iris fit: the F values of the lm
    path, with the glm's Deviance and AIC columns, as R prints them."""
    iris = load_dataset("R", "iris")
    g = glm("Sepal.Length ~ Petal.Length + Species", iris, family=Gaussian())
    assert _capture(drop1, g, test="F") == R_D_GLM_F


def test_drop1_glm_Chisq_gaussian_uses_n_log_dev_ratio():
    """Gaussian Chisq is ``n*log(dev_drop/dev_full)`` under the label
    ``scaled dev.``, not ``Δdev/dispersion``."""
    iris = load_dataset("R", "iris")
    g = glm("Sepal.Length ~ Petal.Length + Species", iris, family=Gaussian())
    assert _capture(drop1, g, test="Chisq") == R_D_GLM_CHISQ


def test_drop1_glm_Chisq_poisson_uses_LRT_label():
    """A family with dispersion 1 labels the deviance change ``LRT``."""
    quine = load_dataset("MASS", "quine")
    g = glm("Days ~ Sex + Age + Eth + Lrn", quine, family=Poisson(link="log"))
    assert _capture(drop1, g, test="Chisq") == R_D_QUINE_CHISQ


def test_drop1_glm_Chisq_gamma_pins_to_R_on_trees():
    """Gamma Chisq: ``Δdev/dispersion`` of the full fit, labelled
    ``scaled dev.``."""
    trees = load_dataset("R", "trees")
    g = glm("Volume ~ log(Girth) + log(Height)", trees, family=Gamma(link="inverse"))
    assert _capture(drop1, g, test="Chisq") == R_D_TREES_CHISQ


def test_drop1_glm_F_gamma_uses_residual_mean_deviance_denom():
    """Gamma F-test denom is dev_full/df_full (residual mean deviance),
    not Pearson dispersion. The two values would give F=152.68 vs the
    correct R-matching F=142.12 — easy to distinguish."""
    trees = load_dataset("R", "trees")
    g = glm("Volume ~ log(Girth) + log(Height)", trees, family=Gamma(link="inverse"))
    out = _capture(drop1, g, test="F")
    assert "142.1225" in out
    assert "2.0654" in out


def test_drop1_glm_AIC_for_Gamma_holds_dispersion_fixed():
    """For Gamma, the drop1.glm AIC of a dropped term is not that model's
    own AIC: R holds the full model's dispersion fixed, so dropping
    log(Girth) gives 336.33 where the refit's AIC is 240.26."""
    trees = load_dataset("R", "trees")
    g = glm("Volume ~ log(Girth) + log(Height)", trees, family=Gamma(link="inverse"))
    g_dropped = glm("Volume ~ log(Height)", trees, family=Gamma(link="inverse"))
    np.testing.assert_allclose(g_dropped.AIC, 240.26246483335962, rtol=1e-13)
    assert _capture(drop1, g, test="Chisq") == R_D_TREES_CHISQ


def test_drop1_none_row_AIC_matches_full_model():
    """The ``<none>`` row's AIC is the full model's ``extractAIC``: for a
    glm its AIC (R: 106.23274194774451)."""
    iris = load_dataset("R", "iris")
    g = glm("Sepal.Length ~ Petal.Length + Species", iris, family=Gaussian())
    np.testing.assert_allclose(g.AIC, 106.23274194774451, rtol=1e-13)
    np.testing.assert_allclose(drop1(g, test="F").table["AIC"][0], g.AIC, rtol=1e-13)


def test_drop1_lm_k_log_n_gives_BIC_style_AIC():
    """``k=log(n)`` puts the BIC penalty in extractAIC's formula, as R's
    ``drop1.lm(..., k = log(150))`` does."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length + Species", iris)
    assert _capture(drop1, m, test="F", k=float(np.log(m.n))) == R_D_LM_K


def test_drop1_glm_LRT_alias_matches_Chisq():
    """test='LRT' must give the same numerics as test='Chisq'."""
    iris = load_dataset("R", "iris")
    g = glm("Sepal.Length ~ Petal.Length + Species", iris, family=Gaussian())
    out_chi = _capture(drop1, g, test="Chisq")
    out_lrt = _capture(drop1, g, test="LRT")
    assert out_chi == out_lrt


def test_drop1_glm_Rao_and_invalid_test():
    """test='Rao' adds the score test; an unknown test is match.arg's
    error."""
    iris = load_dataset("R", "iris")
    g = glm("Sepal.Length ~ Petal.Length + Species", iris, family=Gaussian())
    assert _capture(drop1, g, test="Rao") == R_D_GLM_RAO
    msg = "'arg' should be one of “none”, “Rao”, “LRT”, “Chisq”, “F”"
    with pytest.raises(ValueError) as exc:
        drop1(g, test="bogus")
    assert str(exc.value) == msg


def test_drop1_lm_Chisq_test():
    """drop1.lm's Chisq test: ``n*log(RSS/RSS_full)`` against chi-squared."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length + Species", iris)
    assert _capture(drop1, m, test="Chisq") == R_D_LM_CHISQ


def test_drop1_intercept_only_model():
    """An intercept-only fit has no term to drop: the table is its
    ``<none>`` row."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ 1", iris)
    assert _capture(drop1, m) == R_D_LM_1


def test_drop1_respects_marginality_on_gavote():
    """When an interaction is in the model, R's ``drop1`` (via
    ``drop.scope``) refuses to drop a main effect that participates in
    that interaction. This is the Faraway (2016) Ch.1 ``gavote`` model:
    ``cperAA + cpergore*usage + equip`` should drop only ``cperAA``,
    ``equip``, and ``cpergore:usage`` — never ``cpergore`` or ``usage``
    alone, because they're "marginal to" the interaction.
    """
    from hea import data

    g = data("gavote", package="faraway")
    g = g.mutate(usage=pl.col("rural")).select(pl.exclude("rural"))
    g = g.mutate(
        undercount=(pl.col("ballots") - pl.col("votes")) / pl.col("ballots"),
        pergore=pl.col("gore") / pl.col("votes"),
    )
    g = g.mutate(
        cpergore=pl.col("pergore") - pl.col("pergore").mean(),
        cperAA=pl.col("perAA") - pl.col("perAA").mean(),
    )
    m = lm("undercount ~ cperAA + cpergore*usage + equip", data=g)
    out = _capture(drop1, m, test="F")
    assert "cperAA" in out
    assert "equip" in out
    assert "cpergore:usage" in out
    lines = out.splitlines()
    drop_rows = [
        ln for ln in lines if ln.startswith(("cperAA", "equip", "cpergore", "usage"))
    ]
    starts = {ln.split()[0] for ln in drop_rows}
    assert starts == {"cperAA", "equip", "cpergore:usage"}
    assert "0.8264" in out
    assert "2.4964" in out
    assert "0.0517" in out


def test_drop1_gam_not_implemented():
    """drop1(gam) raises NotImplementedError: mgcv's drop1.gam has
    smoothing-parameter semantics that are not ported."""
    trees = load_dataset("R", "trees")
    g = gam("Volume ~ s(Girth)", data=trees, family=Gamma(link="log"))
    with pytest.raises(NotImplementedError, match="gam"):
        drop1(g)


def test_add1_lm_F_pins_to_R_on_iris():
    """`add1(lm, test='F')` on iris prints R's add1.lm table: each
    augmented fit's own residual mean square in the F denominator."""
    iris = load_dataset("R", "iris")
    m0 = lm("Sepal.Length ~ Petal.Length", iris)
    out = _capture(add1, m0, "Petal.Length + Petal.Width + Species", test="F")
    assert out == R_A_LM_F


def test_add1_glm_Chisq_gaussian_uses_n_log_dev_ratio():
    """add1's gaussian Chisq mirrors drop1's: ``n*log(dev_cur/dev_aug)``,
    150*log(24.525/23.881) = 3.994 for Petal.Width."""
    iris = load_dataset("R", "iris")
    g0 = glm("Sepal.Length ~ Petal.Length", iris, family=Gaussian())
    out = _capture(add1, g0, "Petal.Length + Petal.Width + Species", test="Chisq")
    assert out == R_A_GLM_CHISQ


def test_add1_glm_Chisq_poisson_uses_LRT_label():
    """A family with dispersion 1 labels add1's deviance change ``LRT``."""
    quine = load_dataset("MASS", "quine")
    g0 = glm("Days ~ Sex", quine, family=Poisson(link="log"))
    out = _capture(add1, g0, "Sex + Age + Eth + Lrn", test="Chisq")
    assert out == R_A_QUINE_CHISQ


def test_add1_glm_Chisq_gamma_uses_current_dispersion():
    """For non-Gaussian unknown-scale, R uses the *current* model's
    Pearson dispersion as the Chisq normalizer (different from drop1
    which also uses the current/full model's dispersion — both are
    consistent: 'the smaller-residual side's dispersion'). Pin to R.
    """
    trees = load_dataset("R", "trees")
    g0 = glm("Volume ~ log(Girth)", trees, family=Gamma(link="inverse"))
    out = _capture(add1, g0, "log(Girth) + log(Height)", test="Chisq")
    assert "2.0921" in out
    assert "2.2188" not in out


def test_add1_glm_F_gamma_uses_aug_residual_mean_deviance():
    """add1 F-denom is the *augmented* model's dev/df_resid (mirror of
    drop1's "current model's dev/df_resid"). On Gamma trees adding
    log(Height): F = 2.0654, not 2.2188 (Pearson dispersion alt).
    """
    trees = load_dataset("R", "trees")
    g0 = glm("Volume ~ log(Girth)", trees, family=Gamma(link="inverse"))
    out = _capture(add1, g0, "log(Girth) + log(Height)", test="F")
    assert "2.0654" in out


def test_add1_respects_marginality():
    """add.scope blocks adding ``a:b`` unless both ``a`` and ``b`` are
    already present. With current=``y~a`` and scope=``y~a*b``, only
    ``b`` is addable; ``a:b`` is held until ``b`` is in.
    """
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length", iris)
    out = _capture(add1, m, "Petal.Length * Petal.Width")
    assert "Petal.Width" in out
    rows = [ln for ln in out.splitlines() if ":" in ln and ln.startswith("Petal")]
    assert not rows, f"unexpected interaction rows: {rows}"


def test_add1_raises_on_empty_scope():
    """If scope adds nothing (already in current), R errors —
    we match with a ValueError."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length", iris)
    with pytest.raises(ValueError, match="no terms in scope"):
        add1(m, "Petal.Length")


def test_add1_gam_not_implemented():
    """add1(gam) raises — same boundary as drop1(gam)."""
    trees = load_dataset("R", "trees")
    g = gam("Volume ~ s(Girth)", data=trees, family=Gamma(link="log"))
    with pytest.raises(NotImplementedError, match="gam"):
        add1(g, "s(Girth) + s(Height)")


def test_step_backward_on_gavote_matches_R():
    """Faraway (2016) Ch.1: starting from the saturated two-way
    interaction model on gavote, ``step(biglm, trace=FALSE)`` reduces
    to a smaller model. Pinned against R's actual output (the book
    text has a typo describing the chosen interactions; R's real
    output has ``equip:perAA`` not ``econ:perAA``).
    """
    from hea import data

    g = data("gavote", package="faraway")
    g = g.mutate(usage=pl.col("rural")).select(pl.exclude("rural"))
    g = g.mutate(
        undercount=(pl.col("ballots") - pl.col("votes")) / pl.col("ballots"),
        pergore=pl.col("gore") / pl.col("votes"),
    )
    biglm = lm(
        "undercount ~ (equip+econ+usage+atlanta)^2 + "
        "(equip+econ+usage+atlanta)*(perAA+pergore)",
        g,
    )
    smallm = step(biglm, trace=False)
    final_terms = {t.label for t in smallm._expanded.terms}
    assert final_terms == {
        "equip",
        "econ",
        "usage",
        "perAA",
        "equip:econ",
        "equip:perAA",
        "usage:perAA",
    }
    assert "atlanta" not in final_terms
    assert "pergore" not in final_terms


def test_step_forward_from_intercept_on_iris():
    """Forward selection from intercept-only adds Petal.Length and
    Species (the two strong predictors); Petal.Width's marginal benefit
    over Petal.Length isn't enough to enter."""
    iris = load_dataset("R", "iris")
    m0 = lm("Sepal.Length ~ 1", iris)
    m_final = step(
        m0,
        scope="Petal.Length + Petal.Width + Species",
        direction="forward",
        trace=False,
    )
    final_terms = {t.label for t in m_final._expanded.terms}
    assert final_terms == {"Petal.Length", "Species"}


def test_step_glm_poisson_keeps_full_when_no_drop_helps():
    """On quine + Poisson, every term is significant; backward step
    should keep the full model. Returned model should be ``isinstance``
    of glm and have the same formula (after step's intercept-explicit
    rewrite)."""
    quine = load_dataset("MASS", "quine")
    g_full = glm("Days ~ Sex + Age + Eth + Lrn", quine, family=Poisson(link="log"))
    g_step = step(g_full, trace=False)
    final_terms = {t.label for t in g_step._expanded.terms}
    assert final_terms == {"Sex", "Age", "Eth", "Lrn"}
    assert isinstance(g_step, glm)


def test_step_trace_prints_expected_output():
    """trace=True prints a header (Start: AIC=...), the formula, the
    candidate table, and "Step: AIC=..." for each move. Pinned to R's
    backward step on iris."""
    iris = load_dataset("R", "iris")
    m_full = lm("Sepal.Length ~ Petal.Length + Petal.Width + Species", iris)
    out = _capture(step, m_full, direction="backward", trace=True)
    assert "Start:  AIC=" in out
    assert "-319.45" in out
    assert "- Petal.Width" in out
    assert "Step:  AIC=-321.45" in out
    assert "Petal.Length + Species" in out


def test_step_trace_false_is_silent():
    """trace=False prints nothing; only the final model is returned."""
    iris = load_dataset("R", "iris")
    m_full = lm("Sepal.Length ~ Petal.Length + Petal.Width + Species", iris)
    out = _capture(step, m_full, trace=False)
    assert out == ""


def test_step_with_BIC_penalty():
    """Custom k swaps AIC for BIC (k=log(n)). BIC penalizes models
    more, so step should retain at least as few terms as default AIC.
    """
    iris = load_dataset("R", "iris")
    m_full = lm("Sepal.Length ~ Petal.Length + Petal.Width + Species", iris)
    n_log = float(np.log(m_full.n))
    m_aic = step(m_full, trace=False)
    m_bic = step(m_full, k=n_log, trace=False)
    aic_terms = {t.label for t in m_aic._expanded.terms}
    bic_terms = {t.label for t in m_bic._expanded.terms}
    assert "Petal.Width" not in aic_terms
    assert "Petal.Width" not in bic_terms
    assert len(bic_terms) <= len(aic_terms)


def test_step_dict_scope_with_lower_bound():
    """A dict scope with both ``lower`` and ``upper`` constrains the
    walk on both sides. A term in ``lower`` can never be dropped, even
    if dropping would improve AIC."""
    iris = load_dataset("R", "iris")
    m_full = lm("Sepal.Length ~ Petal.Length + Petal.Width + Species", iris)
    m_kept = step(
        m_full,
        scope={"lower": "Petal.Width", "upper": "Petal.Length + Petal.Width + Species"},
        trace=False,
    )
    final_terms = {t.label for t in m_kept._expanded.terms}
    assert "Petal.Width" in final_terms


def test_step_rejects_invalid_direction():
    """An unknown direction is match.arg's error."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length", iris)
    with pytest.raises(ValueError) as exc:
        step(m, direction="sideways")
    assert str(exc.value) == "'arg' should be one of “both”, “backward”, “forward”"


def test_step_unsupported_model_type():
    """step(gam) and step(gmm) intentionally raise NotImplementedError."""
    trees = load_dataset("R", "trees")
    g = gam("Volume ~ s(Girth)", data=trees, family=Gamma(link="log"))
    with pytest.raises(NotImplementedError, match="gam"):
        step(g)


def test_step_stops_when_a_move_changes_the_rows():
    """With NAs in one predictor only, the fit drops those rows, and
    dropping that predictor would bring them back: R's step stops there
    ("number of rows in use has changed"). drop1 refits on the fit's own
    rows; add1 fits the combined formula on the rows complete for it, and
    warns."""
    np.random.seed(42)
    n = 500
    df = pl.DataFrame(
        {
            "y": np.random.binomial(1, 0.3, n).astype(float),
            "a": np.random.randn(n),
            "b": np.random.randn(n),
            "c": np.random.randn(n),
            "d": np.random.randn(n),
            "e": [None if i % 30 == 0 else float(np.random.randn()) for i in range(n)],
        }
    )
    m = glm("y ~ a + b + c + d + e", data=df, family=Binomial())
    assert m.n == 483
    with pytest.raises(ValueError) as exc:
        step(m, trace=False)
    assert str(exc.value) == "number of rows in use has changed: remove missing values?"
    assert _capture(drop1, m, test="Chisq") == R_NA_DROP1
    m_small = glm("y ~ a + b", data=df, family=Binomial())
    with pytest.warns(UserWarning) as rec:
        out = _capture(add1, m_small, "a + b + c + d + e", test="Chisq")
    assert [str(w.message) for w in rec] == [
        "using the 483/500 rows from a combined fit"
    ]
    assert out == R_NA_ADD1


def test_step_already_minimal_returns_input():
    """If no move improves AIC (the input is already the minimum),
    step returns the input (or an equivalent fit). The returned
    model should at least share the same term set."""
    iris = load_dataset("R", "iris")
    m = lm("Sepal.Length ~ Petal.Length", iris)
    m_out = step(m, trace=False)
    assert {t.label for t in m_out._expanded.terms} == {
        t.label for t in m._expanded.terms
    }


# ---------------------------------------------------------------------------
# Tests for the R-style numeric/p-value formatters in hea.utils.
#
# Each case is anchored to what R's ``format()`` / ``format.pval()`` produce
# (the targets of these helpers).


def test_signif_jointly_smaller_drives_decimals():
    est, se = format_signif_jointly([[470.4444], [4.0817]], digits=4)
    assert est == ["470.444"]
    assert se == ["4.082"]


def test_signif_single_element():
    assert format_signif([115.2562], digits=4) == ["115.3"]


def test_signif_switches_to_scientific_below_1e_minus_4():
    out = format_signif([1e-7, 5.0], digits=4)
    assert out[0].endswith("e-07")
    assert out[1] == "5.000"


def test_signif_handles_none_nan_inf():
    out = format_signif([1.5, None, math.nan, math.inf, -math.inf, 0.0], digits=4)
    assert out == ["1.500", "", "NaN", "Inf", "-Inf", "0.000"]


def test_pval_caps_below_machine_eps():
    out = format_pval([0.0], digits=4)
    assert out[0].startswith("<")
    assert out[0].lstrip("<").lstrip() == "2.2e-16"


def test_pval_printcoefmat_style_eps_display():
    out = format_pval([0.0], digits=3)
    assert out[0] == "<2e-16"


def test_pval_mixed_with_eps_and_big():
    out = format_pval([1e-300, 0.000213, 0.5], digits=3)
    assert out[0] == "< 2e-16"
    assert out[1] == "0.000213"
    assert out[2] == "0.500000"


def test_pval_scientific_below_1e_minus_4():
    out = format_pval([3.8e-11], digits=4)
    assert out[0] == "3.800e-11"

"""End-to-end tests for ``hea.glm``.

Sections (top → bottom):

1. **Oracle presence** — every (family, link, dataset) triple in the
   glm-port plan has a JSON oracle dumped by
   ``tests/scripts/make_glm_oracles.R``, parses to the expected shape,
   and carries the right ``test_kind`` (z for scale-known, t for
   estimated-scale families). Catches a missing fixture before parity
   tests fail with a confusing FileNotFoundError.

2. **Per-oracle parity** — ``hea.models.glm(...)`` outputs pinned against the
   corresponding ``stats::glm(...)`` oracle: engine + core fit, Wald
   inference, null deviance / AIC / BIC / logLik, and predict
   (link/response, se.fit). Tolerances tight (5e-5 on coef / dev /
   dispersion / AIC) — Fisher-IRLS is essentially deterministic.

3. **Edge cases** — API surface that's commonly used in R but
   easy to overlook in a port: cbind LHS, formula-side offset, prior
   weights, intercept-only, rank-deficient X, factor-response
   binomial, Quasi family.

Anova / AIC / BIC / drop1 — anything that exercises ``hea.compare`` —
lives in ``test_R.py`` instead, alongside the lm and gam
dispatch paths.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from conftest import (
    FIXTURE_ROOT,
    PINNED_ARITHMETIC,
    load_dataset,
    load_glm_oracle,
    load_hex_fixture,
)

from hea.family import (
    Binomial,
    Gamma,
    Gaussian,
    InverseGaussian,
    Poisson,
    Quasi,
    power,
)
from hea.models import glm, lm


def _with_r_warnings(fit, *messages):
    """Run ``fit()`` and check it raises exactly R's warnings ``messages``
    (glm.fit warns the same for the same data)."""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        m = fit()
    seen = sorted({str(w.message) for w in got})
    assert seen == sorted(messages), seen
    return m


EXPECTED = [
    ("gaussian_identity_iris", "gaussian", "identity"),
    ("gaussian_log_insurance", "gaussian", "log"),
    ("gamma_inverse_trees", "Gamma", "inverse"),
    ("gamma_log_trees", "Gamma", "log"),
    ("poisson_log_quine", "poisson", "log"),
    ("poisson_sqrt_quine", "poisson", "sqrt"),
    ("binomial_logit_menarche", "binomial", "logit"),
    ("binomial_probit_menarche", "binomial", "probit"),
    ("binomial_cauchit_menarche", "binomial", "cauchit"),
    ("binomial_cloglog_menarche", "binomial", "cloglog"),
    ("ig_canonical_insurance", "inverse.gaussian", "1/mu^2"),
]

REQUIRED_KEYS = {
    "id",
    "formula",
    "family_name",
    "link_name",
    "n",
    "coef_names",
    "coefficients",
    "std_error",
    "test_stat",
    "p_value",
    "test_kind",
    "ci_lower",
    "ci_upper",
    "vcov",
    "deviance",
    "null_deviance",
    "df_residual",
    "df_null",
    "aic",
    "bic",
    "loglik",
    "loglik_df",
    "dispersion",
    "iter",
    "converged",
    "fitted_values",
    "linear_pred",
    "res_deviance",
    "res_pearson",
    "res_working",
    "res_response",
    "pred_link_fit",
    "pred_link_se",
    "pred_resp_fit",
    "pred_resp_se",
}


@pytest.mark.parametrize("oid,family,link", EXPECTED)
def test_oracle_present(oid: str, family: str, link: str):
    o = load_glm_oracle(oid)
    assert o["family_name"] == family, f"{oid}: family mismatch"
    assert o["link_name"] == link, f"{oid}: link mismatch"
    missing = REQUIRED_KEYS - set(o.keys())
    assert not missing, f"{oid}: missing keys {sorted(missing)}"
    p = len(o["coefficients"])
    assert len(o["std_error"]) == p
    assert len(o["test_stat"]) == p
    assert len(o["p_value"]) == p
    assert len(o["coef_names"]) == p
    n = o["n"]
    assert len(o["fitted_values"]) == n
    assert len(o["linear_pred"]) == n
    assert len(o["res_deviance"]) == n
    assert o["test_kind"] in ("z", "t")
    if family in ("poisson", "binomial"):
        assert o["test_kind"] == "z"
    else:
        assert o["test_kind"] == "t"


def _build_iris():
    d = load_dataset("R", "iris")
    return glm("Sepal.Length ~ Petal.Length + Species", d, family=Gaussian())


def _build_insurance_gaussian_log():
    d = load_dataset("MASS", "Insurance").filter(
        load_dataset("MASS", "Insurance")["Claims"] > 0
    )
    off = np.log(d["Holders"].to_numpy().astype(float))
    # the oracle starts glm.fit from lm(log(y + 1e-3) ~ District + Group)
    d_start = d.with_columns(
        (pl.col("Claims").cast(pl.Float64) + 1e-3).log().alias("logy")
    )
    start = np.asarray(lm("logy ~ District + Group", d_start).coef, dtype=float)
    return glm(
        "Claims ~ District + Group",
        d,
        family=Gaussian(link="log"),
        offset=off,
        start=start,
    )


def _build_trees(link: str):
    d = load_dataset("R", "trees")
    return glm("Volume ~ log(Height) + log(Girth)", d, family=Gamma(link=link))


def _build_quine(link: str):
    d = load_dataset("MASS", "quine")
    return glm("Days ~ Sex + Age + Eth + Lrn", d, family=Poisson(link=link))


def _build_menarche(link: str):
    d = load_dataset("MASS", "menarche")
    d2 = d.with_columns([(d["Menarche"] / d["Total"]).alias("p")])

    def fit():
        return glm(
            "p ~ Age",
            d2,
            family=Binomial(link=link),
            weights=d["Total"].to_numpy().astype(float),
        )

    if link == "cloglog":
        return _with_r_warnings(
            fit, "glm.fit: fitted probabilities numerically 0 or 1 occurred"
        )
    return fit()


def _build_ig_insurance():
    d = load_dataset("MASS", "Insurance").filter(
        load_dataset("MASS", "Insurance")["Claims"] > 0
    )
    return glm("Claims ~ Group", d, family=InverseGaussian())


CASES = {
    "gaussian_identity_iris": _build_iris,
    "gaussian_log_insurance": _build_insurance_gaussian_log,
    "gamma_inverse_trees": lambda: _build_trees("inverse"),
    "gamma_log_trees": lambda: _build_trees("log"),
    "poisson_log_quine": lambda: _build_quine("log"),
    "poisson_sqrt_quine": lambda: _build_quine("sqrt"),
    "binomial_logit_menarche": lambda: _build_menarche("logit"),
    "binomial_probit_menarche": lambda: _build_menarche("probit"),
    "binomial_cauchit_menarche": lambda: _build_menarche("cauchit"),
    "binomial_cloglog_menarche": lambda: _build_menarche("cloglog"),
    "ig_canonical_insurance": _build_ig_insurance,
}

ALL_ORACLES = list(CASES.keys())


def _allclose(actual, expected, *, atol, rtol=0.0, name=""):
    np.testing.assert_allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        err_msg=f"{name}: hea={actual} R={expected}",
    )


@pytest.mark.parametrize("oid", ALL_ORACLES)
def test_glm_core_fit(oid: str):
    o = load_glm_oracle(oid)
    m = CASES[oid]()

    assert m.column_names == o["coef_names"]
    assert m.n == o["n"]
    assert m.df_residual == o["df_residual"]
    assert m.converged == o["converged"]
    assert m.iter <= o["iter"] + 2, f"iter: hea={m.iter} R={o['iter']}"

    _allclose(m._bhat_arr, np.asarray(o["coefficients"]), atol=5e-5, name="coef")
    _allclose(m.deviance, o["deviance"], atol=5e-4, name="deviance")
    _allclose(m.fitted_values, np.asarray(o["fitted_values"]), atol=5e-4, name="fitted")
    _allclose(
        m.linear_predictors, np.asarray(o["linear_pred"]), atol=5e-4, name="linear_pred"
    )
    _allclose(
        m.residuals_of("response"),
        np.asarray(o["res_response"]),
        atol=5e-4,
        name="res_response",
    )
    _allclose(
        m.residuals_of("working"),
        np.asarray(o["res_working"]),
        atol=5e-4,
        name="res_working",
    )
    _allclose(
        m.residuals_of("pearson"),
        np.asarray(o["res_pearson"]),
        atol=5e-4,
        name="res_pearson",
    )
    _allclose(
        m.residuals_of("deviance"),
        np.asarray(o["res_deviance"]),
        atol=5e-4,
        name="res_deviance",
    )


@pytest.mark.parametrize("oid", ALL_ORACLES)
def test_glm_inference(oid: str):
    o = load_glm_oracle(oid)
    m = CASES[oid]()

    _allclose(m.vcov, np.asarray(o["vcov"]), atol=5e-6, name="vcov")
    _allclose(m._se_bhat_arr, np.asarray(o["std_error"]), atol=5e-5, name="se")

    expected_kind = o["test_kind"]
    assert m._test_kind == expected_kind, (
        f"test kind: hea={m._test_kind} R={expected_kind}"
    )
    _allclose(m._stat_arr, np.asarray(o["test_stat"]), atol=5e-3, name="test_stat")

    p_hea = np.asarray(m.p_values.row(0), dtype=float)
    p_R = np.asarray(o["p_value"])
    mask_meaningful = p_R > 1e-10
    if mask_meaningful.any():
        _allclose(
            p_hea[mask_meaningful],
            p_R[mask_meaningful],
            atol=5e-3,
            name="p_value(meaningful)",
        )
    if (~mask_meaningful).any():
        assert np.all(p_hea[~mask_meaningful] < 1e-6), (
            f"p-value(tiny): hea={p_hea} R={p_R}"
        )

    ci_low = m.ci_bhat[m.ci_bhat.columns[1]].to_numpy()
    ci_hi = m.ci_bhat[m.ci_bhat.columns[2]].to_numpy()
    _allclose(ci_low, np.asarray(o["ci_lower"]), atol=5e-4, name="CI lower")
    _allclose(ci_hi, np.asarray(o["ci_upper"]), atol=5e-4, name="CI upper")

    _allclose(m.dispersion, o["dispersion"], atol=5e-5, name="dispersion")


@pytest.mark.parametrize("oid", ALL_ORACLES)
def test_glm_aic_bic_loglik(oid: str):
    o = load_glm_oracle(oid)
    m = CASES[oid]()

    _allclose(m.null_deviance, o["null_deviance"], atol=5e-4, name="null_deviance")
    assert m.df_null == o["df_null"]
    _allclose(m.aic, o["aic"], atol=5e-3, name="aic")
    _allclose(m.loglike, o["loglik"], atol=5e-3, name="loglik")
    assert m.npar == o["loglik_df"], (
        f"npar (= logLik$df): hea={m.npar} R={o['loglik_df']}"
    )
    _allclose(m.bic, o["bic"], atol=5e-3, name="bic")


@pytest.mark.parametrize("oid", ALL_ORACLES)
def test_glm_predict(oid: str):
    o = load_glm_oracle(oid)
    m = CASES[oid]()

    pred_link = m.predict(type="link", se_fit=True)
    fit_link = pred_link["fit"].to_numpy()
    se_link = pred_link["se.fit"].to_numpy()
    _allclose(fit_link, np.asarray(o["pred_link_fit"]), atol=5e-4, name="pred_link_fit")
    _allclose(se_link, np.asarray(o["pred_link_se"]), atol=5e-5, name="pred_link_se")

    pred_resp = m.predict(type="response", se_fit=True)
    fit_resp = pred_resp["fit"].to_numpy()
    se_resp = pred_resp["se.fit"].to_numpy()
    _allclose(fit_resp, np.asarray(o["pred_resp_fit"]), atol=5e-4, name="pred_resp_fit")
    _allclose(
        se_resp,
        np.asarray(o["pred_resp_se"]),
        atol=5e-5,
        rtol=5e-4,
        name="pred_resp_se",
    )

    _allclose(
        m.predict(type="link")["fit"].to_numpy(), fit_link, atol=0.0, name="link no-se"
    )
    _allclose(
        m.predict(type="response")["fit"].to_numpy(),
        fit_resp,
        atol=0.0,
        name="response no-se",
    )


def test_cbind_lhs_matches_proportion_weights_form():
    """``cbind(s, f) ~ x`` and ``p ~ x, weights=s+f`` must produce the
    same fit, since hea rewrites the former into the latter internally.
    """
    d = pl.DataFrame(
        {
            "s": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "f": [9.0, 8, 7, 6, 5, 4, 3, 2, 1, 0.1],
            "x": np.arange(10, dtype=float),
        }
    )
    with pytest.warns(UserWarning, match="non-integer counts"):
        m_cb = glm("cbind(s, f) ~ x", d, family=Binomial())

    p = d["s"] / (d["s"] + d["f"])
    w = (d["s"] + d["f"]).to_numpy()
    d2 = d.with_columns(p.alias("p"))
    m_pw = glm("p ~ x", d2, family=Binomial(), weights=w)

    np.testing.assert_allclose(m_cb._bhat_arr, m_pw._bhat_arr, atol=1e-10)
    np.testing.assert_allclose(m_cb.deviance, m_pw.deviance, atol=1e-10)
    np.testing.assert_allclose(m_cb.fitted_values, m_pw.fitted_values, atol=1e-10)


def test_cbind_lhs_matches_menarche_oracle():
    """The R menarche oracle was generated from ``cbind(Menarche, Total -
    Menarche) ~ Age`` with logit. hea's cbind path must reproduce the
    same coefficients and deviance as R."""
    o = load_glm_oracle("binomial_logit_menarche")
    d = load_dataset("MASS", "menarche")
    m = glm("cbind(Menarche, Total - Menarche) ~ Age", d, family=Binomial(link="logit"))
    np.testing.assert_allclose(m._bhat_arr, np.asarray(o["coefficients"]), atol=5e-5)
    np.testing.assert_allclose(m.deviance, o["deviance"], atol=5e-4)


def test_cbind_lhs_rejects_non_binomial():
    d = pl.DataFrame({"s": [1.0, 2], "f": [3.0, 4], "x": [1.0, 2]})
    with pytest.raises(ValueError, match="cbind.*Binomial"):
        glm("cbind(s, f) ~ x", d, family=Gaussian())


def test_bracket_lhs_equals_cbind_binomial():
    """`[s, f] ~ x` is hea-dialect sugar for `cbind(s, f) ~ x`: identical AST,
    identical code path → byte-for-byte the same binomial two-column fit."""
    d = pl.DataFrame(
        {
            "s": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "f": [9.0, 8, 7, 6, 5, 4, 3, 2, 1, 0.1],
            "x": np.arange(10, dtype=float),
        }
    )
    with pytest.warns(UserWarning, match="non-integer counts"):
        m_br = glm("[s, f] ~ x", d, family=Binomial())
    with pytest.warns(UserWarning, match="non-integer counts"):
        m_cb = glm("cbind(s, f) ~ x", d, family=Binomial())
    np.testing.assert_array_equal(m_br._bhat_arr, m_cb._bhat_arr)
    np.testing.assert_array_equal(m_br._se_bhat_arr, m_cb._se_bhat_arr)
    assert m_br.deviance == m_cb.deviance


def test_bracket_lhs_rejects_non_binomial():
    d = pl.DataFrame({"s": [1.0, 2], "f": [3.0, 4], "x": [1.0, 2]})
    with pytest.raises(ValueError, match="cbind.*Binomial"):
        glm("[s, f] ~ x", d, family=Gaussian())


def test_cbind_prior_weights_and_na_drop_match_r():
    """The two C10 corners on glm's cbind path:
    (1) prior weights pw≠1 — R's binomial aic evaluates dbinom at the
    true counts with coefficient wt/n = pw, so the trials vector has to
    stay distinct from the merged weights; (2) counts evaluated
    pre-NA-drop — both cbind columns ride the design frame so
    prepare_design's NA-omit keeps trials/proportions row-aligned, and the
    weights, one per row of the data as in R, lose the same row.
    """
    import json
    from pathlib import Path

    fx = Path(__file__).parent / "fixtures" / "glm_cbind_pw.json"
    data = json.loads(fx.read_text())
    d = pl.DataFrame({k: np.asarray(v, dtype=float) for k, v in data.items()})
    pw = d["pw"].to_numpy()
    m = glm("cbind(s, f) ~ x", d, family=Binomial(), weights=pw)
    np.testing.assert_allclose(
        m._bhat_arr, [-0.3590009136, 1.8278292807], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(m.deviance, 77.4834446946, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m.AIC, 246.1291034502, rtol=0, atol=1e-8)
    np.testing.assert_allclose(m.null_deviance, 116.3366152535, rtol=0, atol=1e-9)
    d2 = d.with_columns(
        pl.when(pl.arange(0, d.height) == 6)
        .then(None)
        .otherwise(pl.col("x"))
        .alias("x")
    )
    m2 = glm("cbind(s, f) ~ x", d2, family=Binomial(), weights=pw)
    assert m2.n == 39
    np.testing.assert_allclose(
        m2._bhat_arr, [-0.3540628519, 1.7828651293], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(m2.deviance, 74.1404894214, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m2.AIC, 240.8651231928, rtol=0, atol=1e-8)


def test_formula_offset_matches_kwarg_offset():
    """``y ~ x + offset(log(t))`` must produce the same fit as
    ``y ~ x, offset=log(t)``. Both are valid R syntax and ``glm.fit`` adds
    them together when both are present."""
    d = pl.DataFrame(
        {
            "y": [1, 5, 12, 30, 50, 80],
            "x": [1.0, 2, 3, 4, 5, 6],
            "t": [1.0, 2, 5, 10, 20, 30],
        }
    )
    log_t = np.log(d["t"].to_numpy().astype(float))

    m_form = glm("y ~ x + offset(log(t))", d, family=Poisson())
    m_kw = glm("y ~ x", d, family=Poisson(), offset=log_t)
    np.testing.assert_allclose(m_form._bhat_arr, m_kw._bhat_arr, atol=1e-12)
    np.testing.assert_allclose(m_form.deviance, m_kw.deviance, atol=1e-12)


def test_formula_offset_sums_with_kwarg_offset():
    """When both are present, R sums them (η = Xβ + Σ formula_offsets +
    kwarg_offset). Verify hea does the same by checking that splitting an
    offset between formula and kwarg gives the same fit as putting it all
    on one side."""
    d = pl.DataFrame(
        {
            "y": [1, 5, 12, 30, 50, 80],
            "x": [1.0, 2, 3, 4, 5, 6],
            "t": [1.0, 2, 5, 10, 20, 30],
        }
    )
    log_t = np.log(d["t"].to_numpy().astype(float))
    half = log_t / 2

    m_split = glm("y ~ x + offset(log(t)/2)", d, family=Poisson(), offset=half)
    m_all = glm("y ~ x", d, family=Poisson(), offset=log_t)
    np.testing.assert_allclose(m_split._bhat_arr, m_all._bhat_arr, atol=1e-10)


def test_weighted_poisson_matches_r():
    """``glm(y ~ x, weights=...)`` for Poisson. R-pinned literals from:
    d <- data.frame(y=c(1,2,3,4,5), x=c(1,2,3,4,5))
    coef(glm(y~x, data=d, family=poisson(), weights=c(1,2,1,3,2)))
    """
    d = pl.DataFrame({"y": [1.0, 2, 3, 4, 5], "x": [1.0, 2, 3, 4, 5]})
    w = np.array([1.0, 2, 1, 3, 2])
    m = glm("y ~ x", d, family=Poisson(), weights=w)
    np.testing.assert_allclose(
        m._bhat_arr,
        [-0.009707952, 0.3360234],
        atol=5e-7,
    )


def test_intercept_only_gaussian():
    """``y ~ 1`` Gaussian: β̂_0 = mean(y); deviance = Σ (y-ȳ)²; df_residual = n-1."""
    y = np.array([1.0, 2, 3, 4, 5])
    d = pl.DataFrame({"y": y})
    m = glm("y ~ 1", d, family=Gaussian())
    np.testing.assert_allclose(m._bhat_arr, [y.mean()], atol=1e-12)
    np.testing.assert_allclose(m.deviance, ((y - y.mean()) ** 2).sum(), atol=1e-12)
    assert m.df_residual == len(y) - 1
    assert m.df_null == len(y) - 1
    np.testing.assert_allclose(m.null_deviance, m.deviance, atol=1e-12)


def test_intercept_only_poisson():
    """``y ~ 1`` Poisson/log: β̂_0 = log(mean(y))."""
    y = np.array([1, 2, 3, 4, 5, 4, 6, 8])
    d = pl.DataFrame({"y": y})
    m = glm("y ~ 1", d, family=Poisson())
    np.testing.assert_allclose(m._bhat_arr, [np.log(y.mean())], atol=1e-7)


def test_rank_deficient_x_drops_to_NA_slot():
    """``y ~ x + z`` with z = 2x is rank-deficient. R sets the dropped
    coef to NA, lowers the model rank, and bumps df_residual accordingly.
    hea does the same via the QR pivot."""
    n = 8
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    z = 2 * x  # perfectly collinear
    y = 1 + 0.5 * x + rng.normal(scale=0.1, size=n)
    d = pl.DataFrame({"y": y, "x": x, "z": z})
    m = glm("y ~ x + z", d, family=Gaussian())

    coefs = m._bhat_arr
    assert np.sum(np.isnan(coefs)) == 1, f"expected exactly 1 NaN coef, got {coefs}"
    assert m.rank == 2
    assert m.df_residual == n - m.rank
    np.testing.assert_allclose(
        m.deviance, ((y - m.fitted_values) ** 2).sum(), atol=1e-12
    )


def test_factor_response_binomial_string():
    """``y ~ x`` with y a 2-level string column. R uses level-1 = failure
    (=0), level-2 = success (=1), with factor levels in alphabetical order
    when not explicitly declared. R-pinned literals from:
        d <- data.frame(y=factor(c("a","b","a","b","a","b","a","b")),
                        x=c(1.0,2,3,4,5,6,7,8))
        coef(glm(y ~ x, data=d, family=binomial()))
    """
    d = pl.DataFrame(
        {
            "y": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "x": [1.0, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    m = glm("y ~ x", d, family=Binomial())
    np.testing.assert_allclose(m._bhat_arr, [-0.8822461, 0.1960547], atol=5e-7)
    np.testing.assert_allclose(
        m.fitted_values[:3], [0.3348809, 0.3798614, 0.4270048], atol=5e-6
    )


def test_factor_response_binomial_enum_respects_declared_order():
    """``pl.Enum`` declares level order explicitly; R's ``factor(..., levels=)``
    is equivalent. Reverse the levels and the encoding flips sign on β̂_x.
    """
    base = pl.DataFrame(
        {
            "y": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "x": [1.0, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    d_ab = base.with_columns(pl.col("y").cast(pl.Enum(["a", "b"])))
    d_ba = base.with_columns(pl.col("y").cast(pl.Enum(["b", "a"])))
    m_ab = glm("y ~ x", d_ab, family=Binomial())
    m_ba = glm("y ~ x", d_ba, family=Binomial())
    np.testing.assert_allclose(m_ab._bhat_arr, -m_ba._bhat_arr, atol=1e-10)


def test_factor_response_binomial_three_levels_first_is_failure():
    """binomInitialize's ``y != levels(y)[1]``: any further level is success."""
    d = pl.DataFrame({"y": ["a", "b", "c", "a", "c", "b"], "x": [1.0, 2, 3, 4, 5, 6]})
    m = glm("y ~ x", d, family=Binomial())
    d01 = d.with_columns((pl.col("y") != "a").cast(pl.Float64).alias("y"))
    np.testing.assert_array_equal(
        m._bhat_arr, glm("y ~ x", d01, family=Binomial())._bhat_arr
    )


def test_factor_response_binomial_drops_unused_enum_levels():
    """An Enum response with N declared levels but only 2 *present* in
    the data should fit cleanly — R's ``glm()`` does this via
    ``model.frame(drop.unused.levels=TRUE)``. Common case: ``data("iris")``
    filtered to two species, where ``Species`` keeps the third level
    in its dtype but no rows. Pinned to R's coefficients.
    """
    iris = load_dataset("R", "iris")
    irisr = iris.filter(pl.col("Species") != "virginica").select(
        "Sepal.Width", "Sepal.Length", "Species"
    )
    assert irisr["Species"].dtype.categories.to_list() == [
        "setosa",
        "versicolor",
        "virginica",
    ]
    assert set(irisr["Species"].unique().to_list()) == {"setosa", "versicolor"}

    m = _with_r_warnings(
        lambda: glm(
            "Species ~ Sepal.Width + Sepal.Length", data=irisr, family=Binomial()
        ),
        "glm.fit: algorithm did not converge",
        "glm.fit: fitted probabilities numerically 0 or 1 occurred",
    )
    np.testing.assert_allclose(
        m._bhat_arr,
        [-360.6100, -110.1258, 131.7941],
        atol=5e-3,
    )


def test_factor_response_binomial_drops_unused_when_first_level_absent():
    """Edge case: the first declared level isn't present in the data.
    R's drop-unused-levels filters it out, so the *remaining* levels
    in declared order become the {0, 1} reference. Without the drop,
    the naive ``y != levels[0]`` would map every row to 1.
    """
    iris = load_dataset("R", "iris")
    irisr = iris.filter(pl.col("Species") != "virginica").with_columns(
        pl.col("Species")
        .cast(pl.String)
        .cast(pl.Enum(["virginica", "setosa", "versicolor"]))
    )
    m = _with_r_warnings(
        lambda: glm(
            "Species ~ Sepal.Width + Sepal.Length", data=irisr, family=Binomial()
        ),
        "glm.fit: algorithm did not converge",
        "glm.fit: fitted probabilities numerically 0 or 1 occurred",
    )
    np.testing.assert_allclose(
        m._bhat_arr,
        [-360.6100, -110.1258, 131.7941],
        atol=5e-3,
    )


def test_factor_response_binomial_boolean():
    d = pl.DataFrame(
        {
            "y": [False, True, False, True, False, True, False, True],
            "x": [1.0, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    m = glm("y ~ x", d, family=Binomial())
    np.testing.assert_allclose(m._bhat_arr, [-0.8822461, 0.1960547], atol=5e-7)


def test_quasi_poisson_matches_poisson_betas_with_estimated_dispersion():
    d = load_dataset("MASS", "quine")  # over-dispersed counts — Wood §3.3.5 territory
    m_pois = glm("Days ~ Sex + Age + Eth + Lrn", d, family=Poisson(link="log"))
    m_quasi = glm(
        "Days ~ Sex + Age + Eth + Lrn", d, family=Quasi(link="log", variance="mu")
    )

    np.testing.assert_allclose(m_quasi._bhat_arr, m_pois._bhat_arr, atol=1e-10)
    np.testing.assert_allclose(m_quasi.deviance, m_pois.deviance, atol=1e-10)
    assert m_quasi.df_residual == m_pois.df_residual

    assert m_pois.dispersion == 1.0
    assert m_quasi.dispersion != 1.0
    assert m_quasi.dispersion > 1.0  # quine is overdispersed

    # quasi starts from y + 0.1 at the zero counts only, poisson from y + 0.1
    # everywhere, so the two IRLS runs end on different last steps and the
    # covariances (from the last step's weights) agree only to that, in R
    # as here; the quasi SEs are R's.
    np.testing.assert_allclose(
        m_quasi._se_bhat_arr,
        np.sqrt(m_quasi.dispersion) * m_pois._se_bhat_arr,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        m_quasi._se_bhat_arr,
        [
            0.23471000417201979,
            0.1543416136599528,
            0.25434227033246415,
            0.22649585974762856,
            0.24560774111641531,
            0.15197764987498516,
            0.18884466824855917,
        ],
        rtol=1e-12,
    )

    assert np.isnan(m_quasi.aic) and np.isnan(m_quasi.bic) and np.isnan(m_quasi.loglike)
    assert m_quasi._test_kind == "t"
    assert m_pois._test_kind == "z"


def test_quasi_rejects_unknown_variance():
    with pytest.raises(ValueError, match="variance must be"):
        Quasi(variance="bogus")


def test_quasibinomial_quasipoisson_constructors_through_glm():
    from hea.family import quasibinomial, quasipoisson

    d = load_dataset("MASS", "quine")
    m_q = glm("Days ~ Sex + Age", d, family=Quasi(link="log", variance="mu"))
    m_qp = glm("Days ~ Sex + Age", d, family=quasipoisson)
    np.testing.assert_allclose(m_qp._bhat_arr, m_q._bhat_arr, atol=1e-10)
    # quasipoisson starts like poisson, quasi(variance = "mu") from y + 0.1 at
    # the zero counts only: R's dispersions differ by their last IRLS steps.
    np.testing.assert_allclose(m_q.dispersion, 14.970477630167553, rtol=1e-12)
    np.testing.assert_allclose(m_qp.dispersion, 14.970470794496475, rtol=1e-12)
    assert m_qp.family.name == "quasipoisson"
    assert np.isnan(m_qp.aic)

    men = load_dataset("MASS", "menarche")
    m_qb = glm("cbind(Menarche, Total - Menarche) ~ Age", men, family=quasibinomial)
    m_b = glm("cbind(Menarche, Total - Menarche) ~ Age", men, family=Binomial())
    np.testing.assert_allclose(m_qb._bhat_arr, m_b._bhat_arr, atol=1e-8)
    assert m_qb.dispersion != 1.0 and m_qb._test_kind == "t"
    assert np.isnan(m_qb.aic)


_GLM_FIT = FIXTURE_ROOT / "glm_fit"

_GLM_FIT_CASES = {
    "pois": ("yp ~ x1 + x2 + g", {"family": Poisson()}),
    "pois_off": ("yp ~ x1 + x2 + offset(off)", {"family": Poisson()}),
    "binom": ("yb ~ x1 + x2", {"family": Binomial()}),
    "gamma": ("yg ~ x1 + g", {"family": Gamma(link="log")}),
    "gauss_w": ("yn ~ x1 + x2", {"weights": "w"}),
    "quasi_mu": ("yp ~ x1 + x2", {"family": Quasi(link="log", variance="mu")}),
    "quasi_power": (
        "yg ~ x1 + x2",
        {"family": Quasi(link=power(1 / 3), variance="mu^2")},
    ),
}


@pytest.mark.parametrize("case", list(_GLM_FIT_CASES))
def test_glm_matches_r_exactly(case):
    """glm is R's glm.fit (each IRLS step a Cdqrls fit, R's start and step
    halving), glm's null-deviance refit with an offset, summary.glm's
    dispersion from the working weights and residuals and its chol2inv
    covariance, and predict.lm's standard errors."""
    D = load_hex_fixture(_GLM_FIT / "data.txt")
    df = pl.DataFrame(
        {
            "x1": D["x1"],
            "x2": D["x2"],
            "g": np.array(["a", "b", "c"])[D["g"].astype(int) - 1],
            "off": D["off"],
            "yp": D["yp"],
            "yb": D["yb"],
            "yg": D["yg"],
            "yn": D["yn"],
        }
    )
    formula, kw = _GLM_FIT_CASES[case]
    kw = dict(kw)
    if kw.get("weights") == "w":
        kw["weights"] = D["w"]
    m = glm(formula, df, **kw)
    want = load_hex_fixture(_GLM_FIT / f"{case}.txt")
    got = {
        "coef": m._bhat_arr,
        "se": m._se_bhat_arr,
        "dispersion": m.dispersion,
        "deviance": m.deviance,
        "null_deviance": m.null_deviance,
        "fitted": m.fitted_values,
        "vcov": m.vcov,
        "iter": float(m.iter),
        "pse": m.predict(type="link", se_fit=True)["se.fit"].to_numpy(),
    }
    if not case.startswith("quasi"):
        got["aic"] = m.aic
    for name, value in got.items():
        if PINNED_ARITHMETIC:
            np.testing.assert_array_equal(value, want[name], err_msg=name)
        else:
            np.testing.assert_allclose(
                value, want[name], rtol=1e-10, atol=1e-12, err_msg=name
            )


def test_glm_family_string_is_looked_up():
    """glm.R:36: ``get(family, mode = "function")`` turns a string into the
    family function, which glm then calls; a name with no function stops
    with ``get``'s message, and the call keeps the string."""
    rng = np.random.default_rng(5)
    d = pl.DataFrame({"x": rng.uniform(size=40)}).with_columns(
        yp=pl.Series(rng.poisson(np.exp(1 + rng.uniform(size=40))).astype(float))
    )
    a = glm("yp ~ x", d, family="poisson")
    b = glm("yp ~ x", d, family=Poisson())
    assert np.array_equal(a.coefficients, b.coefficients)
    assert 'family = "poisson"' in a._print_text()
    with pytest.raises(
        ValueError, match="^object 'nope' of mode 'function' was not found$"
    ):
        glm("yp ~ x", d, family="nope")

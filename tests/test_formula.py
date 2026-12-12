"""hea.formula: the parser, term expansion, the model frame and matrix,
lme4's bars, the splines bases and mgcv's smooth constructors."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from conftest import (
    FIXTURE_ROOT,
    PINNED_ARITHMETIC,
    _apply_schema,
    fixture_meta,
    fixtures_by_kind,
    load_dataset,
)
from scipy.io import mmread
from scipy.sparse import csc_array, issparse

from hea._rsplines import spline_design
from hea.formula import (
    Call,
    ParseError,
    Subscript,
    _bs_basis,
    _harmonic_basis,
    _ns_basis,
    deparse,
    expand,
    materialize,
    materialize_bars,
    materialize_smooths,
    parse,
    prepare_design,
    referenced_columns,
)
from hea.models import lm
from hea.models.bam import bam
from hea.models.gam import gam
from hea.R import fitted
from hea.R.rng import RGenerator

# ---------------------------------------------------------------------------
# R's arithmetic in formulas: the response and the model-matrix columns
# hea evaluates from a formula's expressions round as R's do.


def test_formula_arithmetic_is_r_arithmetic():
    """Formula arithmetic is R's: the response's ``y/3`` is an IEEE division
    (polars would round it through the reciprocal), ``^`` is ``R_pow``
    (libm ``pow``, also at 0.5 where numpy takes ``sqrt``), and ``log(x, 10)``
    and ``log(x, 2)`` are ``log10`` and ``log2`` as R's ``logbase`` makes
    them, not the ratio of logs."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0.1, 20.0, 400)
    y = rng.normal(0.0, 3.0, 400)
    df = pl.DataFrame({"x": x, "y": y})
    d = prepare_design("y/3 ~ log(x, 10) + log(x, 2) + I(x^0.5) + I(x^1.7)", df)
    np.testing.assert_array_equal(d.y.to_numpy(), y / 3)
    X = d.X.to_numpy()
    np.testing.assert_array_equal(X[:, 1], np.log10(x))
    np.testing.assert_array_equal(X[:, 2], np.log2(x))
    np.testing.assert_array_equal(X[:, 3], [math.pow(v, 0.5) for v in x])
    np.testing.assert_array_equal(X[:, 4], [math.pow(v, 1.7) for v in x])
    d2 = prepare_design("I(y^0.5 + x) ~ x", df.with_columns(pl.col("y").abs()))
    np.testing.assert_array_equal(
        d2.y.to_numpy(), [math.pow(abs(u), 0.5) + v for u, v in zip(y, x)]
    )


# ---------------------------------------------------------------------------
# Namespaced calls (``pkg::fn``, ``pkg:::fn``) and the variables of a model
# frame as R reads them.


def test_namespaced_call_parses_and_is_no_special():
    """``::`` and ``:::`` bind a package to a function, keep their text
    (string sides included) when deparsed, and leave ``a:b`` an
    interaction. A namespaced ``s()`` or ``offset()`` is an ordinary term:
    R finds a special by its bare function name and an offset by its text
    starting ``offset(``."""
    for src in (
        "y ~ splines::ns(x, 3) + a:b",
        'y ~ "splines"::ns(x) + splines::"ns"(x)',
        "y ~ -stats::poly(x, 2) + splines:::bs(x)",
        "y ~ datasets::women + x:::z",
    ):
        f = parse(src)
        assert f"{deparse(f.lhs)} ~ {deparse(f.rhs)}" == src
    call = parse("y ~ splines::ns(x, 3)").rhs
    assert isinstance(call, Call) and call.fn == "ns" and call.ns.pkg == "splines"
    e = expand(parse("y ~ mgcv::s(x) + s(z) + stats::offset(w) + offset(v)"))
    assert [t.label for t in e.terms] == ["mgcv::s(x)", "stats::offset(w)"]
    assert [deparse(s) for s in e.smooths] == ["s(z)"]
    assert [deparse(o) for o in e.offsets] == ["v"]


def test_namespaced_call_evaluates_from_its_namespace():
    """A namespaced call evaluates the function it names, its columns named
    by its text; a function the package does not hold is R's error."""
    rng = np.random.default_rng(5)
    df = pl.DataFrame({"y": rng.normal(size=20), "x": rng.uniform(size=20)})
    bare = prepare_design("y ~ ns(x, 3) + log(x)", df).X
    ns = prepare_design("y ~ splines::ns(x, 3) + base:::log(x)", df).X
    np.testing.assert_array_equal(ns.to_numpy(), bare.to_numpy())
    assert ns.columns == [
        "(Intercept)",
        "splines::ns(x, 3)1",
        "splines::ns(x, 3)2",
        "splines::ns(x, 3)3",
        "base:::log(x)",
    ]
    for src, msg in (
        ("y ~ stats::log(x)", "'log' is not an exported object from 'namespace:stats'"),
        ("y ~ base::poly(x, 2)", "object 'poly' not found"),
        ("y ~ stats:::ns(x)", "object 'ns' not found"),
        ("y ~ mgcv::s(x)", "invalid type (list) for variable 'mgcv::s(x)'"),
    ):
        with pytest.raises(ValueError, match=re.escape(msg)):
            prepare_design(src, df)


def test_model_frame_variables_as_r_reads_them():
    """``C()`` reads a bare ``sum``, ``helmert``, ... as that contrast; a
    variable that is a single value (``I(2)``, ``pi``, ``x[1]``) is
    model.frame's length error unless the data has one row; and ``.``
    expansion keeps a call's arguments in the order written."""
    df = pl.DataFrame(
        {
            "y": [1.0, 3.0, 2.0, 5.0],
            "x": [4.0, 5.0, 7.0, 6.0],
            "f": ["a", "a", "b", "b"],
        }
    )
    X = prepare_design("y ~ C(f, sum) + C(f, contr = helmert)", df).X
    assert X["C(f, sum)1"].to_list() == [1.0, 1.0, -1.0, -1.0]
    assert X["C(f, contr = helmert)1"].to_list() == [-1.0, -1.0, 1.0, 1.0]
    for term in ("I(2)", "pi", "x[1]", "base::pi"):
        with pytest.raises(ValueError, match=re.escape(f"(found for '{term}')")):
            prepare_design(f"y ~ x + {term}", df)
    assert prepare_design("y ~ x + I(2)", df.head(1)).X.columns[-1] == "I(2)"
    assert prepare_design("y ~ I(x - x[1])", df).X[:, 1].to_list() == [0, 1, 3, 2]
    e = expand(parse("y ~ . + poly(degree = 2, x)"), data_columns=["y", "x"])
    assert [t.label for t in e.terms] == ["x", "poly(degree = 2, x)"]


# ---------------------------------------------------------------------------
# Round-trip every corpus formula through hea.formula.parse.
#
# One test per (corpus, case id). Failures show which formulas still break
# the parser — there are no xfail markers, a failing test is the signal
# that something is unimplemented or has regressed.


CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
CORPORA = ("wr", "lme4", "mgcv", "curated")


def _load_cases():
    cases = []
    for name in CORPORA:
        doc = yaml.safe_load((CORPUS_DIR / f"{name}.yaml").read_text())
        for case in doc["cases"]:
            cases.append((name, case["id"], case["formula"]))
    return cases


CASES = _load_cases()
IDS = [f"{corpus}/{fid}" for corpus, fid, _ in CASES]


@pytest.mark.parametrize("corpus,fid,formula", CASES, ids=IDS)
def test_parse(corpus: str, fid: str, formula: str):
    try:
        parse(formula)
    except ParseError as e:
        pytest.fail(f"ParseError: {e}")


# ---------------------------------------------------------------------------
# Compare hea.formula.expand() against R's X_meta.json ground truth.
#
# Per WR fixture: parse + expand, then assert `intercept` and `term_labels`
# match R exactly. One test per fixture.


WR_FIXTURES = fixtures_by_kind("wr")
WR_IDS = [e["id"] for e in WR_FIXTURES]


def _normalize_labels(tl) -> list[str]:
    if tl is None:
        return []
    if isinstance(tl, str):
        return [tl]
    return list(tl)


@pytest.mark.parametrize("fx_id", WR_IDS)
def test_wr_expand_matches_R(fx_id: str):
    meta, xmeta = fixture_meta(fx_id)
    formula_src = meta["formula"]
    want_intercept = xmeta.get("intercept", True)
    want_labels = _normalize_labels(xmeta.get("term_labels"))

    f = parse(formula_src)
    data_cols = None
    if "." in formula_src:
        ds = meta["dataset"]
        data_cols = list(load_dataset(ds["pkg"], ds["name"]).columns)
    ef = expand(f, data_columns=data_cols)

    assert ef.intercept == want_intercept, (
        f"intercept: got {ef.intercept}, want {want_intercept}"
    )
    assert ef.term_labels == want_labels, (
        f"term_labels:\n  got:  {ef.term_labels}\n  want: {want_labels}"
    )


# ---------------------------------------------------------------------------
# Compare hea.formula.materialize() against R's X.csv fixture by fixture.
#
# Per WR fixture: parse + expand + materialize, then assert shape and values
# match R's stats::model.matrix output.


def _load_X_ref(fx_id: str, n_rows: int) -> pl.DataFrame:
    path = FIXTURE_ROOT / fx_id / "X.csv"
    head = path.read_text().splitlines()[:1]
    if not head or not head[0].strip() or "," not in head[0] and '"' not in head[0]:
        return pl.DataFrame()
    return pl.read_csv(path, null_values="NA", infer_schema_length=0).cast(pl.Float64)


@pytest.mark.parametrize("fx_id", WR_IDS)
def test_wr_materialize_matches_R(fx_id: str):
    meta, _ = fixture_meta(fx_id)
    pkg, name = meta["dataset"]["pkg"], meta["dataset"]["name"]
    data = load_dataset(pkg, name)

    X_ref = _load_X_ref(fx_id, len(data))

    f = parse(meta["formula"])
    data_cols = list(data.columns) if "." in meta["formula"] else None
    ef = expand(f, data_columns=data_cols)
    X_got = materialize(ef, data)

    got_shape = X_got.shape if X_got.width > 0 else (len(data), 0)
    ref_shape = X_ref.shape if X_ref.width > 0 else (len(data), 0)
    assert got_shape == ref_shape, (
        f"shape: got {got_shape} want {ref_shape}  formula={meta['formula']!r}"
    )

    if X_got.width > 0:
        np.testing.assert_allclose(
            X_got.to_numpy().astype(float),
            X_ref.to_numpy().astype(float),
            rtol=1e-6,
            atol=1e-8,
            err_msg=(
                f"formula={meta['formula']!r}\n"
                f"  got cols: {list(X_got.columns)}\n"
                f"  ref cols: {list(X_ref.columns)}"
            ),
        )


def test_referenced_columns_includes_smooth_vars():
    ef = expand(parse("y ~ x + s(z, bs='cr') + te(u, v, by=g)"))
    assert referenced_columns(ef) >= {"x", "z", "u", "v", "g"}


def test_prepare_design_drops_na_on_smooth_only_var():
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "z": [0.1, None, 0.3, 0.4, None],
        }
    )
    d = prepare_design("y ~ s(z)", df)
    assert d.data.height == 3
    assert d.X.height == 3
    assert d.y.len() == 3


@pytest.mark.parametrize(
    "formula,want",
    [
        ("y ~ a + b:a", ["a", "a:b"]),
        ("y ~ z + x:z", ["z", "z:x"]),
        ("y ~ c + a:b:c", ["c", "c:a:b"]),
        ("y ~ x:z + a:z", ["x:z", "z:a"]),
        ("y ~ a:c + c:b", ["a:c", "c:b"]),
        ("y ~ (x1 + x2):f2", ["x1:f2", "x2:f2"]),
        ("y ~ x2:f2 + x1:f2", ["x2:f2", "f2:x1"]),
    ],
)
def test_within_term_var_order_matches_R(formula, want):
    assert expand(parse(formula)).term_labels == want


def test_within_term_order_model_matrix_columns():
    d = pl.DataFrame(
        {
            "a": pl.Series(
                [["A1", "A2"][i % 2] for i in range(12)], dtype=pl.Enum(["A1", "A2"])
            ),
            "b": pl.Series(
                [["B1", "B2", "B3"][i % 3] for i in range(12)],
                dtype=pl.Enum(["B1", "B2", "B3"]),
            ),
            "x": np.arange(12, dtype=float),
            "z": np.arange(12, dtype=float) + 0.5,
        }
    )
    assert materialize(expand(parse("~ b + a:b")), d).columns == [
        "(Intercept)",
        "bB2",
        "bB3",
        "bB1:aA2",
        "bB2:aA2",
        "bB3:aA2",
    ]
    assert materialize(expand(parse("~ z + x:z")), d).columns == [
        "(Intercept)",
        "z",
        "z:x",
    ]
    d2 = pl.DataFrame(
        {
            "x1": np.arange(6, dtype=float),
            "x2": np.arange(6, dtype=float) + 0.5,
            "f2": pl.Series(["P", "Q"] * 3, dtype=pl.Enum(["P", "Q"])),
        }
    )
    assert materialize(expand(parse("~ (x1+x2):f2")), d2).columns == [
        "(Intercept)",
        "x1:f2P",
        "x1:f2Q",
        "x2:f2P",
        "x2:f2Q",
    ]


def test_no_intercept_factor_coding_matches_R():
    d = pl.DataFrame(
        {
            "a": pl.Series(
                [["A1", "A2"][i % 2] for i in range(12)], dtype=pl.Enum(["A1", "A2"])
            ),
            "b": pl.Series(
                [["B1", "B2", "B3"][i % 3] for i in range(12)],
                dtype=pl.Enum(["B1", "B2", "B3"]),
            ),
            "c": pl.Series(
                [["C1", "C2"][i % 2] for i in range(12)], dtype=pl.Enum(["C1", "C2"])
            ),
        }
    )
    assert materialize(expand(parse("~ a + b - 1")), d).columns == [
        "aA1",
        "aA2",
        "bB2",
        "bB3",
    ]
    assert materialize(expand(parse("~ 0 + b + a")), d).columns == [
        "bB1",
        "bB2",
        "bB3",
        "aA2",
    ]
    assert materialize(expand(parse("~ 0 + a + b + c")), d).columns == [
        "aA1",
        "aA2",
        "bB2",
        "bB3",
        "cC2",
    ]
    assert materialize(expand(parse("~ a:b + b:c - 1")), d).columns == [
        "aA1:bB1",
        "aA2:bB1",
        "aA1:bB2",
        "aA2:bB2",
        "aA1:bB3",
        "aA2:bB3",
        "bB1:cC2",
        "bB2:cC2",
        "bB3:cC2",
    ]
    X = materialize(expand(parse("~ a + b - 1")), d).to_numpy()
    assert np.linalg.matrix_rank(X) == X.shape[1]


def test_logical_is_two_level_factor_matches_R():
    d = pl.DataFrame(
        {"l": [True, False, True, True, False, False], "x": [1.0, 2, 3, 4, 5, 6]}
    )
    assert materialize(expand(parse("~ l")), d).columns == ["(Intercept)", "lTRUE"]
    assert materialize(expand(parse("~ 0 + l")), d).columns == ["lFALSE", "lTRUE"]
    assert materialize(expand(parse("~ l:x")), d).columns == [
        "(Intercept)",
        "lFALSE:x",
        "lTRUE:x",
    ]
    assert materialize(expand(parse("~ l*x")), d).columns == [
        "(Intercept)",
        "lTRUE",
        "x",
        "lTRUE:x",
    ]
    assert materialize(expand(parse("~ l")), d)["lTRUE"].to_list() == [
        1.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
    ]


def test_logical_expression_is_two_level_factor_matches_R():
    d = pl.DataFrame(
        {
            "x1": [-1.0, 2, -3, 4, 0.5, -0.5],
            "f2": pl.Series(["P", "Q", "P", "Q", "P", "Q"], dtype=pl.Enum(["P", "Q"])),
        }
    )
    assert materialize(expand(parse("~ I(x1>0)")), d).columns == [
        "(Intercept)",
        "I(x1 > 0)TRUE",
    ]
    assert materialize(expand(parse("~ I(x1>0) - 1")), d).columns == [
        "I(x1 > 0)FALSE",
        "I(x1 > 0)TRUE",
    ]
    assert materialize(expand(parse("~ x1>0")), d).columns == [
        "(Intercept)",
        "x1 > 0TRUE",
    ]
    assert materialize(expand(parse("~ I(x1>0):f2")), d).columns == [
        "(Intercept)",
        "I(x1 > 0)FALSE:f2P",
        "I(x1 > 0)TRUE:f2P",
        "I(x1 > 0)FALSE:f2Q",
        "I(x1 > 0)TRUE:f2Q",
    ]
    assert materialize(expand(parse("~ I(x1>0)*f2")), d).columns == [
        "(Intercept)",
        "I(x1 > 0)TRUE",
        "f2Q",
        "I(x1 > 0)TRUE:f2Q",
    ]
    assert materialize(expand(parse("~ I(x1>0)")), d)["I(x1 > 0)TRUE"].to_list() == [
        0.0,
        1.0,
        0.0,
        1.0,
        1.0,
        0.0,
    ]
    assert materialize(expand(parse("~ I((x1>0) + 1)")), d).columns == [
        "(Intercept)",
        "I((x1 > 0) + 1)",
    ]


def test_cut_breaks_and_diglab_labels_match_R():
    import hea.formula as _F

    d = pl.DataFrame({"x": [-3.0, -1, 0, 1.5, 3, 5.2, 7, 9]})

    def _cut(expr):
        blk = _F._eval_call(parse("~ " + expr).rhs, d)
        codes = [int(c) + 1 for c in blk.codes]  # R's 1-based integer codes
        return blk.levels, codes

    lev, codes = _cut("cut(x,3)")
    assert lev == ["(-3.01,1]", "(1,5]", "(5,9.01]"]
    assert codes == [1, 1, 1, 2, 2, 3, 3, 3]
    lev, _ = _cut("cut(x,4,dig.lab=4)")
    assert lev == ["(-3.012,0]", "(0,3]", "(3,6]", "(6,9.012]"]
    lev, codes = _cut("cut(x,c(-5,0,5,10),right=FALSE)")
    assert lev == ["[-5,0)", "[0,5)", "[5,10)"]
    assert codes == [1, 1, 2, 2, 2, 3, 3, 3]


def test_contrasts_arg_matrix_and_options_default():
    from hea.formula import with_contrasts, with_default_contrasts

    d = pl.DataFrame(
        {"f": pl.Series(["a", "b", "c", "a", "b", "c"], dtype=pl.Enum(["a", "b", "c"]))}
    )
    M = np.array([[1.0, 0], [-1, 1], [0, -1]])  # k×(k-1)
    with with_contrasts({"f": M}):
        X = materialize(expand(parse("~ f")), d)
        assert X.columns == ["(Intercept)", "f1", "f2"]
        np.testing.assert_allclose(
            X.select(["f1", "f2"]).head(3).to_numpy(), [[1, 0], [-1, 1], [0, -1]]
        )
        assert materialize(expand(parse("~ 0 + f")), d).columns == ["fa", "fb", "fc"]
    with with_contrasts({"f": (M, ["lo", "hi"])}):
        assert materialize(expand(parse("~ f")), d).columns == [
            "(Intercept)",
            "flo",
            "fhi",
        ]
    with with_default_contrasts("contr.sum", "contr.poly"):
        X = materialize(expand(parse("~ f")), d)
        assert X.columns == ["(Intercept)", "f1", "f2"]
        np.testing.assert_allclose(
            X.select(["f1", "f2"]).head(3).to_numpy(), [[1, 0], [0, 1], [-1, -1]]
        )  # contr.sum
    assert materialize(expand(parse("~ f")), d).columns == ["(Intercept)", "fb", "fc"]


def test_prepare_design_na_action():
    d = pl.DataFrame({"y": [1.0, 2, None, 4, 5], "x": [1.0, 2, 3, None, 5]})
    assert prepare_design("y ~ x", d).X.height == 3
    assert prepare_design("y ~ x", d, na_action="exclude").X.height == 3
    des = prepare_design("y ~ x", d, na_action="pass")
    assert des.X.height == 5 and des.y.len() == 5
    assert np.isnan(des.X.to_numpy()).any()
    with pytest.raises(ValueError, match="missing values"):
        prepare_design("y ~ x", d, na_action="fail")
    with pytest.raises(ValueError, match="na_action must be"):
        prepare_design("y ~ x", d, na_action="bogus")
    clean = pl.DataFrame({"y": [1.0, 2, 3], "x": [1.0, 2, 3]})
    assert prepare_design("y ~ x", clean, na_action="fail").X.height == 3


def test_bs_predict_extrapolates_beyond_boundary_matches_R():
    trn = pl.DataFrame(
        {"x1": [-1.2, -0.5, 0.1, 0.3, 0.7, 0.9, 1.1, 1.4, 1.8, 2.0, 2.3, 2.6]}
    )
    new = pl.DataFrame({"x1": [-2.0, -1.5, 0.5, 3.0, 3.5]})
    state: dict = {}
    materialize(expand(parse("~ bs(x1, df=5)")), trn, basis_state=state)
    Xn = materialize(expand(parse("~ bs(x1, df=5)")), new, basis_state=state)
    cols = [c for c in Xn.columns if c != "(Intercept)"]
    got = Xn.select(cols).to_numpy()
    want = np.array(
        [
            [-2.562925, 0.524316, -0.027902, 0.000000, 0.000000],
            [-0.661962, 0.062595, -0.001471, 0.000000, 0.000000],
            [0.152626, 0.579579, 0.267742, 0.000000, 0.000000],
            [0.000000, -0.007765, 0.271253, -1.863097, 2.599609],
            [0.000000, -0.088452, 1.689254, -6.868472, 6.267670],
        ]
    )
    assert np.allclose(got, want, atol=1e-6)


def test_scale_center_false_uses_rms_matches_R():
    import hea.formula as _F

    d = pl.DataFrame({"x": [2.0, 4, 4, 4, 5, 5, 7, 9]})

    def _col(expr):
        return np.asarray(_F._eval_call(parse("~ " + expr).rhs, d).values).ravel()

    assert np.allclose(
        _col("scale(x, center=FALSE)"),
        [
            0.347404,
            0.694808,
            0.694808,
            0.694808,
            0.868510,
            0.868510,
            1.215915,
            1.563319,
        ],
        atol=1e-6,
    )
    assert np.allclose(
        _col("scale(x)"),
        [-1.403122, -0.467707, -0.467707, -0.467707, 0.0, 0.0, 0.935414, 1.870829],
        atol=1e-6,
    )


def test_log_positional_base_matches_R():
    import hea.formula as _F

    d = pl.DataFrame({"x": [2.0, 4, 5, 8]})

    def _col(expr):
        return np.asarray(_F._eval_call(parse("~ " + expr).rhs, d).values).ravel()

    assert np.allclose(_col("log(x, 2)"), [1.0, 2.0, 2.321928, 3.0], atol=1e-6)
    assert np.allclose(_col("log(x, base=2)"), [1.0, 2.0, 2.321928, 3.0], atol=1e-6)
    assert np.allclose(
        _col("log(x)"), [0.693147, 1.386294, 1.609438, 2.079442], atol=1e-6
    )


def test_factor_labels_rename_matches_R():
    d = pl.DataFrame({"f3": ["A", "B", "C", "A", "B", "C"]})

    def _suffixes(expr):
        cols = materialize(expand(parse("~ " + expr)), d).columns
        pre = expr  # the whole call deparse is the column prefix
        return [c[len(pre) :] for c in cols if c != "(Intercept)"]

    assert _suffixes('factor(f3, labels = c("L1", "L2", "L3"))') == ["L2", "L3"]
    assert _suffixes(
        'factor(f3, levels = c("C", "B", "A"), labels = c("z1", "z2", "z3"))'
    ) == ["z2", "z3"]
    assert _suffixes('factor(f3, labels = "g")') == ["g2", "g3"]
    X = materialize(expand(parse('~ factor(f3, labels = c("L1", "L2", "L3"))')), d)
    assert X.to_numpy()[:, 1].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]


def test_bracket_response_is_cbind_alias():
    assert parse("[y1, y2] ~ x") == parse("cbind(y1, y2) ~ x")
    lhs = parse("[y1, y2] ~ x").lhs
    assert isinstance(lhs, Call) and lhs.fn == "cbind" and not lhs.kwargs
    assert parse("[log(a), b] ~ x") == parse("cbind(log(a), b) ~ x")
    assert parse("[succ, fail] ~ s(x)") == parse("cbind(succ, fail) ~ s(x)")


def test_bracket_response_deparses_to_cbind():
    assert deparse(parse("[y1, y2] ~ x").lhs) == "cbind(y1, y2)"
    assert deparse(parse("[log(a), b] ~ x").lhs) == "cbind(log(a), b)"


def test_bracket_single_element_stays_cbind():
    lhs = parse("[y1] ~ x").lhs
    assert isinstance(lhs, Call) and lhs.fn == "cbind"
    assert lhs == parse("cbind(y1) ~ x").lhs


def test_bracket_does_not_disturb_subscript():
    assert isinstance(parse("y[1] ~ x").lhs, Subscript)
    assert isinstance(parse("y ~ x[1]").rhs, Subscript)
    assert isinstance(parse("y ~ a[b]").rhs, Subscript)


@pytest.mark.parametrize("formula", ["[] ~ x", "[a,] ~ x", "[a,,b] ~ x", "[,a] ~ x"])
def test_bracket_response_rejects_empty_and_trailing(formula):
    with pytest.raises(ParseError):
        parse(formula)


# ---------------------------------------------------------------------------
# Compare hea.formula.materialize_bars() against R/lme4's Z, Lambdat, theta.
#
# Per lme4 fixture: parse + expand + materialize_bars, then assert Z, the
# Lambdat template (integer-indexed) and theta match R's output. Z and Lambdat
# are sparse, as mkReTrms builds them: Z holds exactly the entries of lme4's
# drop0()'d Zt.


LME4_FIXTURES = fixtures_by_kind("lme4")
LME4_IDS = [e["id"] for e in LME4_FIXTURES]


def _load_theta(path) -> np.ndarray:
    return pl.read_csv(path)[:, 0].to_numpy().astype(float)


@pytest.mark.parametrize("fx_id", LME4_IDS)
def test_lme4_bars_matches_R(fx_id: str):
    meta, _ = fixture_meta(fx_id)
    fx = FIXTURE_ROOT / fx_id

    pkg, name = meta["dataset"]["pkg"], meta["dataset"]["name"]
    data = load_dataset(pkg, name)

    f = parse(meta["formula"])
    data_cols = list(data.columns) if "." in meta["formula"] else None
    ef = expand(f, data_columns=data_cols)
    got = materialize_bars(ef, data)

    Z_ref = mmread(fx / "Z.mtx", spmatrix=False).toarray()
    Lt_ref = mmread(fx / "Lambdat.mtx", spmatrix=False).toarray()
    theta_ref = _load_theta(fx / "theta.csv")

    assert got.Z.shape == Z_ref.shape, f"Z shape: got {got.Z.shape} want {Z_ref.shape}"
    assert got.Lambdat.shape == Lt_ref.shape, (
        f"Lambdat shape: got {got.Lambdat.shape} want {Lt_ref.shape}"
    )
    assert got.theta.shape == theta_ref.shape, (
        f"theta shape: got {got.theta.shape} want {theta_ref.shape}"
    )

    assert issparse(got.Z) and got.Z.format == "csc", type(got.Z)
    assert issparse(got.Lambdat) and got.Lambdat.format == "csc", type(got.Lambdat)
    assert got.Z.nnz == csc_array(Z_ref).nnz, (
        f"Z stored entries: got {got.Z.nnz} want {csc_array(Z_ref).nnz} [{fx_id}]"
    )
    np.testing.assert_allclose(
        got.Z.toarray(),
        Z_ref,
        rtol=1e-6,
        atol=1e-8,
        err_msg=f"Z values diverge [{fx_id}]",
    )
    assert np.array_equal(got.Lambdat.toarray().astype(int), Lt_ref.astype(int)), (
        f"Lambdat template (int indices) differs [{fx_id}]"
    )
    np.testing.assert_allclose(
        got.theta,
        theta_ref,
        rtol=1e-6,
        atol=1e-8,
        err_msg=f"theta values diverge [{fx_id}]",
    )


# ---------------------------------------------------------------------------
# B-splines as R evaluates them: ``splines::splineDesign``, ``bs()`` and
# ``ns()``, and mgcv's B-spline smooth classes (``ps``, ``cp``, ``ad``)
# through ``smoothCon`` and ``PredictMat``, against R's own outputs in
# ``tests/fixtures/splines`` (written by
# ``tests/scripts/make_spline_fixtures.R``).
#
# The inputs are rebuilt from R's generator (:mod:`hea.R.rng`) and plain
# arithmetic, so they hold R's bits. Under the arithmetic the fixtures were
# written with (``PINNED_ARITHMETIC``: arm64, where R's ``splines.so`` fuses
# two statements of the de Boor recurrence) every output must be R's to the
# bit; elsewhere to a tolerance.


FIX = FIXTURE_ROOT / "splines"


def _read(name: str, shape) -> np.ndarray:
    return np.fromfile(FIX / name, dtype="<f8").reshape(shape, order="F")


def _check(got: np.ndarray, name: str) -> None:
    ref = _read(name, got.shape)
    if PINNED_ARITHMETIC:
        np.testing.assert_array_equal(got, ref)
    else:
        scale = max(1.0, float(np.abs(ref).max()))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * scale)


def _design_inputs():
    g = RGenerator(21)
    knots = np.sort(-2 + 5 * g.uniform(size=12))
    x = knots[3] + (knots[8] - knots[3]) * g.uniform(size=60)
    x2 = -3 + 7 * g.uniform(size=40)
    k4 = np.concatenate([np.zeros(4), np.sort(g.uniform(size=5)), np.ones(4)])
    x4 = np.concatenate([g.uniform(size=30), [0.0, 1.0, k4[5]]])
    return knots, x, x2, k4, x4


def test_spline_design_matches_r():
    knots, x, x2, k4, x4 = _design_inputs()
    _check(spline_design(knots, x, 4), "sd_values.bin")
    _check(spline_design(knots, x, 4, np.tile(np.arange(4), 15)), "sd_derivs.bin")
    _check(spline_design(knots, x2, 3, outer_ok=True), "sd_outer.bin")
    _check(spline_design(k4, x4, 4), "sd_repeated.bin")
    _check(spline_design(k4, x4, 4, 2), "sd_repeated_d2.bin")


def test_spline_design_rejects_x_outside_without_outer_ok():
    knots, _x, x2, _k4, _x4 = _design_inputs()
    with pytest.raises(ValueError, match="outer.ok"):
        spline_design(knots, x2, 3)


def test_bs_ns_match_r_with_extrapolation():
    x = -2 + 7 * RGenerator(22).uniform(size=120)
    kn = np.array([-0.5, 0.75, 1.875, 3.25])
    bnd = (-1.0, 4.0)
    assert np.any(x < bnd[0]) and np.any(x > bnd[1])
    _check(_bs_basis(x, 3, bnd, kn, None, False), "bs3.bin")
    _check(_bs_basis(x, 2, bnd, kn, None, True), "bs2_int.bin")
    _check(_ns_basis(x, bnd, kn, None, False), "ns.bin")
    _check(_ns_basis(x, bnd, kn, None, True), "ns_int.bin")


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("ps", "s(x, bs='ps')"),
        ("cp", "s(x, bs='cp')"),
        ("ad", "s(x, bs='ad', k=20)"),
        ("ad2", "s(x, z, bs='ad', k=8)"),
    ],
)
def test_bspline_smooths_match_mgcv(name: str, spec: str):
    g = RGenerator(23)
    x = 3 * g.uniform(size=150)
    z = -1 + 2 * g.uniform(size=150)
    data = pl.DataFrame({"x": x, "z": z, "y": x})
    nd = pl.DataFrame(
        {
            "x": [-0.375, 0.0, 1.25, 2.9375, 3.25, 3.625, 0.75],
            "z": [0.125, -1.25, 0.5, 0.875, 1.375, -0.25, 0.0],
        }
    )
    (blk,) = materialize_smooths(expand(parse("y ~ " + spec)), data)[0]
    _check(blk.X, f"sc_{name}_X.bin")
    for j, S in enumerate(blk.S, start=1):
        _check(S, f"sc_{name}_S{j}.bin")
    _check(np.asarray(blk.spec.predict_mat(nd), dtype=float), f"sc_{name}_P.bin")


@pytest.mark.parametrize(
    ("name", "spec", "n_pen"),
    [
        ("b32", "s(x, bs='bs')", 1),
        ("b5", "s(x, bs='bs', k=5)", 1),
        ("b321", "s(x, bs='bs', m=c(3,2,1))", 2),
        ("b42", "s(x, bs='bs', m=c(4,2))", 1),
        ("b21", "s(x, bs='bs', m=c(2,1))", 1),
        ("b33", "s(x, bs='bs', m=c(3,3))", 1),
        ("b11", "s(x, bs='bs', m=c(1,1))", 1),
        ("b52", "s(x, bs='bs', m=c(5,2), k=12)", 1),
    ],
)
def test_bs_smooth_penalties_match_mgcv(name: str, spec: str, n_pen: int):
    # smooth.construct.bs.smooth.spec's penalties: W1 = t(P) %*% H %*% P, the
    # band of W factored by mgcv's bandchol (LAPACK dpbtrf), crossprod.
    from hea.formula import _bs_raw

    data = pl.DataFrame({"x": RGenerator(9).uniform(size=80)})
    call = expand(parse("y ~ " + spec)).smooths[0]
    _X, S_list, _kn, _m0 = _bs_raw(call, data, ["x"])
    assert len(S_list) == n_pen
    for j, S in enumerate(S_list, 1):
        _check(S, f"bspen_{name}_S{j}.bin")


def test_bs_smooth_with_one_interval_fails_as_mgcv_does():
    # k = m[1] + 1 leaves one knot interval; mgcv's band assembly then hands
    # bandchol a square matrix it reads as a full one, and stops.
    from hea.formula import _bs_raw

    data = pl.DataFrame({"x": RGenerator(9).uniform(size=80)})
    call = expand(parse("y ~ s(x, bs='bs', k=4)")).smooths[0]
    with pytest.raises(ValueError, match="not positive definite"):
        _bs_raw(call, data, ["x"])


@pytest.mark.parametrize("name", ["u", "r", "z", "e"])
@pytest.mark.parametrize("df", [4, 5, 7, 12])
def test_bs_ns_df_knots_match_r(name: str, df: int):
    # The interior knots bs()/ns() choose for df: quantile type 7 of the
    # points inside the boundary knots, ties at a boundary shoved inside.
    import warnings

    from hea.formula import _r_df_knots

    x = np.fromfile(FIX / f"dfk_{name}_x.bin")
    bnd = (float(x.min()), float(x.max()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got_bs = _r_df_knots(x, df - 3, bnd, ns=False)
        got_ns = _r_df_knots(x, df - 1, bnd, ns=True)
    _check(got_bs, f"dfk_{name}_bs{df}.bin")
    _check(got_ns, f"dfk_{name}_ns{df}.bin")


# ---------------------------------------------------------------------------
# Compare hea smooth basis machinery against mgcv per-smooth fixtures.
#
# Two parametrised tests, both walking the same mgcv fixture corpus:
#
# 1. ``test_mgcv_smooths_match_R`` — fit-time basis: ``materialize_smooths``
#    produces ``X`` and ``S`` (penalties) matching R per block. Skips
#    fixtures where R's ``smoothCon`` errored.
# 2. ``test_mgcv_predict_mat_matches_R`` — predict-time basis:
#    ``BasisSpec.predict_mat`` produces the design at ``predict_data``
#    matching R's ``PredictMat``. Skips fixtures missing ``predict_data.csv``
#    or per-block ``Xpred.mtx``.
#
# Sign conventions for basis columns are arbitrary between np.linalg.eigh
# and mgcv's Rlanczos, so we match each column up to sign and apply the
# same flip to S. Tolerances are normalized against max|ref| because S
# (and X, for high-k tp) spans several orders of magnitude.


def _fs_null_layout(r_meta, ncol):
    """Column layout of an fs.interaction block."""
    p = r_meta["bs_dim"]
    null_d = r_meta["n_penalties"] - 1
    rank = p - null_d
    nf = ncol // p
    null_cols = np.array(
        [j * p + rank + i for j in range(nf) for i in range(null_d)],
        dtype=int,
    )
    return p, rank, null_d, nf, null_cols


MGCV_FIXTURES = fixtures_by_kind("mgcv")


def _reparameterization(X_got, X_ref, tol):
    """The change of basis ``T`` with ``X_ref @ T == X_got`` to ``tol``.

    Off PINNED_ARITHMETIC a basis built from Lanczos or eigen() vectors can be
    mgcv's smooth in another parameterization: one sign of a Ritz vector,
    passed through the QR against the null space, rotates every wiggly
    column. What stays fixed is the function space, so ``X_got`` must be an
    exact linear image of ``X_ref``.
    """
    T, *_ = np.linalg.lstsq(X_ref, X_got, rcond=None)
    resid = float(np.max(np.abs(X_ref @ T - X_got)))
    assert resid < tol, f"column space differs (residual {resid:.2e})"
    return T


def _assert_congruent(S_got, S_ref, T, tol, what):
    """``S_got`` is ``T' S_ref T`` up to a positive scale, which mgcv's
    penalty normalization (by ``norm(X, "I")^2 / norm(S)``) sets per basis."""
    C = T.T @ S_ref @ T
    scale = float(np.vdot(C, S_got) / np.vdot(C, C)) if np.any(C) else 1.0
    assert scale > 0 and np.allclose(S_got, scale * C, atol=tol, rtol=0), (
        f"{what}: penalty is not congruent under the change of basis"
    )


def _has_error(fx_id: str) -> bool:
    sm_meta = json.loads((FIXTURE_ROOT / fx_id / "smooth_meta.json").read_text())
    return any("error" in s for s in sm_meta.get("smooths", []))


MGCV_OK = [e["id"] for e in MGCV_FIXTURES if not _has_error(e["id"])]


def _tp_smooth_fixtures() -> list[str]:
    out = []
    for fx_id in MGCV_OK:
        sm_meta = json.loads((FIXTURE_ROOT / fx_id / "smooth_meta.json").read_text())
        if any(
            s["class"] in ("tp.smooth.spec", "ts.smooth.spec")
            for s in sm_meta["smooths"]
        ):
            out.append(fx_id)
    return out


@pytest.mark.skipif(
    not PINNED_ARITHMETIC,
    reason="Lanczos signs follow the BLAS's rounding; fixtures are R on Accelerate",
)
@pytest.mark.parametrize("fx_id", _tp_smooth_fixtures())
def test_tp_basis_column_signs_match_mgcv(fx_id: str):
    # Thin-plate basis columns are Lanczos Ritz vectors; their signs follow the
    # exact arithmetic of mgcv's Rlanczos and of the tridiagonal eigensolver
    # (LAPACK dstedc, via mgcv_trisymeig). Here every tp/ts column must match
    # mgcv's values *with* its sign; the sign-agnostic comparison in
    # test_mgcv_smooths_match_R would accept any solver. The signs hang on the
    # last bit of dsymv/ddot, so this holds only under PINNED_ARITHMETIC. The
    # tolerance leaves room for fixtures written under another BLAS (~2e-8 on
    # mgcv_0018's k = 40, m = 3 basis); a flipped column is off by O(1).
    meta, _ = fixture_meta(fx_id)
    fx = FIXTURE_ROOT / fx_id
    sm_meta = json.loads((fx / "smooth_meta.json").read_text())
    data = load_dataset(meta["dataset"]["pkg"], meta["dataset"]["name"])
    need = set(meta.get("need_vars", [])) & set(data.columns)
    if need:
        data = data.drop_nulls(subset=list(need))
    data_cols = list(data.columns) if "." in meta["formula"] else None
    ours = materialize_smooths(
        expand(parse(meta["formula"]), data_columns=data_cols), data
    )
    for i, r_meta in enumerate(sm_meta["smooths"], start=1):
        if r_meta["class"] not in ("tp.smooth.spec", "ts.smooth.spec"):
            continue
        for k, blk in enumerate(ours[i - 1], start=1):
            X_ref = np.asarray(
                mmread(fx / f"smooth_{i}_{k}_X.mtx", spmatrix=False).toarray(),
                dtype=float,
            )
            tol = 1e-7 * max(1.0, float(np.abs(X_ref).max()))
            np.testing.assert_allclose(
                blk.X, X_ref, rtol=0, atol=tol, err_msg=f"smooth {i} block {k}"
            )


@pytest.mark.parametrize("fx_id", MGCV_OK)
def test_mgcv_smooths_match_R(fx_id: str):
    meta, _ = fixture_meta(fx_id)
    fx = FIXTURE_ROOT / fx_id
    sm_meta = json.loads((fx / "smooth_meta.json").read_text())

    pkg, name = meta["dataset"]["pkg"], meta["dataset"]["name"]
    data = load_dataset(pkg, name)

    f = parse(meta["formula"])
    data_cols = list(data.columns) if "." in meta["formula"] else None
    ef = expand(f, data_columns=data_cols)

    need = set(meta.get("need_vars", [])) & set(data.columns)
    if need:
        data = data.drop_nulls(subset=list(need))

    ours = materialize_smooths(ef, data)

    assert len(ours) == len(sm_meta["smooths"]), (
        f"n smooths: got {len(ours)} want {len(sm_meta['smooths'])}"
    )

    for i, (ours_blocks, r_meta) in enumerate(zip(ours, sm_meta["smooths"]), start=1):
        assert len(ours_blocks) == r_meta["n_blocks"], (
            f"smooth #{i}: got {len(ours_blocks)} blocks want {r_meta['n_blocks']}"
        )

        for k, blk in enumerate(ours_blocks, start=1):
            X_ref = np.asarray(
                mmread(fx / f"smooth_{i}_{k}_X.mtx", spmatrix=False).toarray(),
                dtype=float,
            )
            assert blk.X.shape == X_ref.shape, (
                f"smooth #{i} block {k}: X shape got {blk.X.shape} want {X_ref.shape}"
            )

            is_null = np.zeros(blk.X.shape[1], dtype=bool)
            s_scale_ratio = 1.0
            if r_meta["class"] == "fs.smooth.spec":
                p_lev, fs_rank, null_d, nf, null_cols = _fs_null_layout(
                    r_meta, blk.X.shape[1]
                )
                is_null[null_cols] = True
                maXX_ours = float(np.abs(blk.X).sum(axis=1).max()) ** 2
                maXX_ref = float(np.abs(X_ref).sum(axis=1).max()) ** 2
                s_scale_ratio = maXX_ours / maXX_ref

            signs = np.ones(blk.X.shape[1])
            X_got = blk.X.copy()
            for c in range(blk.X.shape[1]):
                plus = float(np.max(np.abs(blk.X[:, c] - X_ref[:, c])))
                minus = float(np.max(np.abs(blk.X[:, c] + X_ref[:, c])))
                if minus < plus:
                    signs[c] = -1.0
                    X_got[:, c] = -blk.X[:, c]

            tol_X = max(1e-6, 1e-5 * float(np.max(np.abs(X_ref))))
            same_cols = np.allclose(
                X_got[:, ~is_null], X_ref[:, ~is_null], atol=tol_X, rtol=0
            )
            if not same_cols and not PINNED_ARITHMETIC:
                T = _reparameterization(blk.X, X_ref, tol_X)
                assert len(blk.S) == r_meta["n_penalties"]
                for j, S_got in enumerate(blk.S, start=1):
                    S_ref = np.asarray(
                        mmread(
                            fx / f"smooth_{i}_{k}_S_{j}.mtx", spmatrix=False
                        ).toarray(),
                        dtype=float,
                    )
                    tol_S = max(1e-6, 1e-5 * float(np.max(np.abs(S_got))))
                    _assert_congruent(
                        S_got, S_ref, T, tol_S, f"smooth #{i} block {k} S_{j}"
                    )
                continue
            assert same_cols, (
                f"smooth #{i} block {k} ({r_meta['class']}): X values diverge"
            )
            if is_null.any():
                for j in range(nf):
                    cols = np.arange(j * p_lev + fs_rank, (j + 1) * p_lev)
                    A, B = X_got[:, cols], X_ref[:, cols]
                    G, *_ = np.linalg.lstsq(A, B, rcond=None)
                    assert float(np.max(np.abs(A @ G - B))) < tol_X, (
                        f"smooth #{i} block {k}: fs null span diverges (level {j})"
                    )
                    assert np.allclose(G.T @ G, np.eye(null_d), atol=1e-6), (
                        f"smooth #{i} block {k}: fs null relative rotation "
                        f"not orthogonal (level {j})"
                    )

            assert len(blk.S) == r_meta["n_penalties"], (
                f"smooth #{i} block {k}: got {len(blk.S)} penalties want {r_meta['n_penalties']}"
            )
            for j, S_got in enumerate(blk.S, start=1):
                S_ref = (
                    np.asarray(
                        mmread(
                            fx / f"smooth_{i}_{k}_S_{j}.mtx", spmatrix=False
                        ).toarray(),
                        dtype=float,
                    )
                    * s_scale_ratio
                )
                assert S_got.shape == S_ref.shape, (
                    f"smooth #{i} block {k} S_{j}: got {S_got.shape} want {S_ref.shape}"
                )
                S_got_flipped = S_got * signs[:, None] * signs[None, :]
                tol_S = max(1e-6, 1e-5 * float(np.max(np.abs(S_ref))))
                assert np.allclose(S_got_flipped, S_ref, atol=tol_S, rtol=0), (
                    f"smooth #{i} block {k} S_{j} ({r_meta['class']}): penalty values diverge"
                )


def _load_predict_data(fx_id: str, pkg: str, name: str) -> pl.DataFrame:
    """Load `predict_data.csv` and re-apply factor schema (CSV round-trip
    erases R factor types — without this, fs/sz/by=factor smooths fail to
    match levels in our predict closure)."""
    df = pl.read_csv(FIXTURE_ROOT / fx_id / "predict_data.csv", null_values="NA")
    return _apply_schema(df, pkg, name)


def _has_predict_data(fx_id: str) -> bool:
    return (FIXTURE_ROOT / fx_id / "predict_data.csv").exists()


MGCV_OK_PREDICT = [
    e["id"]
    for e in MGCV_FIXTURES
    if not _has_error(e["id"]) and _has_predict_data(e["id"])
]


@pytest.mark.parametrize("fx_id", MGCV_OK_PREDICT)
def test_mgcv_predict_mat_matches_R(fx_id: str):
    meta, _ = fixture_meta(fx_id)
    fx = FIXTURE_ROOT / fx_id
    sm_meta = json.loads((fx / "smooth_meta.json").read_text())

    pkg, name = meta["dataset"]["pkg"], meta["dataset"]["name"]
    data = load_dataset(pkg, name)

    f = parse(meta["formula"])
    data_cols = list(data.columns) if "." in meta["formula"] else None
    ef = expand(f, data_columns=data_cols)

    need = set(meta.get("need_vars", [])) & set(data.columns)
    if need:
        data = data.drop_nulls(subset=list(need))

    ours = materialize_smooths(ef, data)
    new = _load_predict_data(fx_id, pkg, name)

    assert len(ours) == len(sm_meta["smooths"]), (
        f"n smooths: got {len(ours)} want {len(sm_meta['smooths'])}"
    )

    for i, (ours_blocks, r_meta) in enumerate(zip(ours, sm_meta["smooths"]), start=1):
        for k, blk in enumerate(ours_blocks, start=1):
            xpred_path = fx / f"smooth_{i}_{k}_Xpred.mtx"
            if not xpred_path.exists():
                continue

            assert blk.spec is not None, (
                f"smooth #{i} block {k} ({r_meta['class']}): missing BasisSpec"
            )

            X_pred_ref = np.asarray(
                mmread(xpred_path, spmatrix=False).toarray(), dtype=float
            )
            X_pred_ours = blk.spec.predict_mat(new)

            assert X_pred_ours.shape == X_pred_ref.shape, (
                f"smooth #{i} block {k}: predict shape "
                f"got {X_pred_ours.shape} want {X_pred_ref.shape}"
            )

            xpredfit_path = fx / f"smooth_{i}_{k}_Xpredfit.mtx"
            use_predfit_anchor = (
                xpredfit_path.exists()
                and blk.spec is not None
                and blk.spec.Xp is not None
            )
            if use_predfit_anchor:
                anchor_ref = np.asarray(
                    mmread(xpredfit_path, spmatrix=False).toarray(), dtype=float
                )
                anchor_ours = np.asarray(blk.spec.predict_mat(data), dtype=float)
            else:
                anchor_ref = np.asarray(
                    mmread(fx / f"smooth_{i}_{k}_X.mtx", spmatrix=False).toarray(),
                    dtype=float,
                )
                anchor_ours = blk.X

            signs = np.ones(blk.X.shape[1])
            for c in range(blk.X.shape[1]):
                plus = float(np.max(np.abs(anchor_ours[:, c] - anchor_ref[:, c])))
                minus = float(np.max(np.abs(anchor_ours[:, c] + anchor_ref[:, c])))
                if minus < plus:
                    signs[c] = -1.0
            tol = max(1e-6, 1e-5 * float(np.max(np.abs(X_pred_ref))))
            aligned = anchor_ours * signs[None, :]
            tol_anchor = max(1e-6, 1e-5 * float(np.max(np.abs(anchor_ref))))
            if not PINNED_ARITHMETIC and not np.allclose(
                aligned, anchor_ref, atol=tol_anchor, rtol=0
            ):
                T = _reparameterization(anchor_ours, anchor_ref, tol_anchor)
                assert np.allclose(X_pred_ref @ T, X_pred_ours, atol=tol, rtol=0), (
                    f"smooth #{i} block {k} ({r_meta['class']}): predict_mat "
                    "diverges under the fit's change of basis"
                )
                continue
            X_pred_aligned = X_pred_ours * signs[None, :]

            if r_meta["class"] == "fs.smooth.spec":
                p_lev, fs_rank, _null_d, nf, _ = _fs_null_layout(r_meta, blk.X.shape[1])
                for j in range(nf):
                    cols = np.arange(j * p_lev + fs_rank, (j + 1) * p_lev)
                    G, *_ = np.linalg.lstsq(
                        anchor_ours[:, cols], anchor_ref[:, cols], rcond=None
                    )
                    X_pred_aligned[:, cols] = X_pred_ours[:, cols] @ G

            assert np.allclose(X_pred_aligned, X_pred_ref, atol=tol, rtol=0), (
                f"smooth #{i} block {k} ({r_meta['class']}): predict_mat diverges "
                f"(max abs diff = {float(np.max(np.abs(X_pred_aligned - X_pred_ref))):.2e}, "
                f"tol = {tol:.2e})"
            )


def test_smooth_ranks_match_mgcv():
    # initial.spg reads each penalty's rank from mgcv's G$rank (set by the
    # smooth constructors); hea counts it from the penalty. The two agree
    # for every class here (G$rank from tests/scripts/make_initial_spg_fixtures.R).
    import polars as pl

    from hea.formula import expand, materialize_smooths, parse
    from hea.models.gam import _penalty_rank
    from hea.R.rng import RGenerator

    fx = FIXTURE_ROOT / "initial_spg"
    specs = (fx / "rank_specs.txt").read_text().split("\n")
    specs = [s for s in specs if s]
    ref = [
        [int(v) for v in line.split()]
        for line in (fx / "rank_values.txt").read_text().split("\n")
        if line
    ]
    g = RGenerator(7)
    n = 300
    x, z, w = g.uniform(size=n), g.uniform(size=n), g.uniform(size=n)
    fi = np.floor(g.uniform(size=n) * 4).astype(int)
    data = pl.DataFrame(
        {
            "x": x,
            "z": z,
            "w": w,
            "f": pl.Series([f"L{i}" for i in fi]).cast(pl.Categorical),
            "y": x,
        }
    )
    for spec, r in zip(specs, ref, strict=True):
        blocks = [
            b
            for grp in materialize_smooths(expand(parse("y ~ " + spec)), data)
            for b in grp
        ]
        got = [_penalty_rank(S) for b in blocks for S in b.S]
        assert got == r, f"{spec}: hea {got} mgcv {r}"


@pytest.mark.parametrize("bs", ["cr", "cs", "cc"])
@pytest.mark.parametrize("k", [4, 5, 12])
def test_cubic_regression_bases_match_mgcv(bs, k):
    # mgcv's cr/cs (C getFS + crspl, LAPACK dptsv; knots by quantile type 7)
    # and cc (getBD, solve, pred.mat) without constraints or penalty
    # scaling, and Predict.matrix at points on and outside the knot range
    # (tests/scripts/make_crspl_fixtures.R). Exact under the arithmetic the
    # fixtures were written with.
    import polars as pl
    from conftest import PINNED_ARITHMETIC

    from hea._crspl import crspl
    from hea.formula import (
        _cc_basis,
        _cc_raw,
        _cr_raw,
        _shrink_null_penalty,
        expand,
        parse,
    )

    fx = FIXTURE_ROOT / "crspl"
    x = np.fromfile(fx / "x.bin")
    xp = np.fromfile(fx / "xp.bin")
    data = pl.DataFrame({"x": x})
    call = expand(parse(f"y ~ s(x, bs='{bs}', k={k})")).smooths[0]
    if bs == "cc":
        X, S_list, kn, BD = _cc_raw(call, data, ["x"])
        P = _cc_basis(xp, kn, BD)
    else:
        X, S_list, kn = _cr_raw(call, data, ["x"])
        if bs == "cs":
            S_list = [_shrink_null_penalty(S_list[0], null_dim=2, cascade=True)]
        P = crspl(xp, kn)[0]
    tag = f"{bs}_{k}"
    for got, name in ((X, "X"), (S_list[0], "S"), (kn, "knots"), (P, "P")):
        ref = np.fromfile(fx / f"{tag}_{name}.bin").reshape(got.shape, order="F")
        scale = max(1.0, float(np.abs(ref).max()))
        if PINNED_ARITHMETIC:
            np.testing.assert_array_equal(got, ref, err_msg=f"{tag} {name}")
        elif bs == "cs" and name == "S":
            _assert_cs_penalty_matches(got, ref, kn, 1e-11 * scale)
        else:
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * scale)


def _assert_cs_penalty_matches(S, S_ref, knots, atol):
    """cs's penalty is cr's with its two null-space eigenvalues raised by
    unequal amounts, along whichever orthonormal pair of eigenvectors the
    symmetric eigensolver returns for that degenerate space, a pair that
    follows the arithmetic. The space is that of the straight lines,
    span{1, knots}, so split along it the penalty's range block and its
    coupling to the null space must be mgcv's, and its null block mgcv's up
    to a rotation: the same eigenvalues."""
    N = np.linalg.qr(np.column_stack([np.ones_like(knots), knots]))[0]
    R = np.eye(knots.size) - N @ N.T
    for got, want, what in (
        (R @ S @ R, R @ S_ref @ R, "range block"),
        (R @ S @ N, R @ S_ref @ N, "coupling"),
        (
            np.linalg.eigvalsh(N.T @ S @ N),
            np.linalg.eigvalsh(N.T @ S_ref @ N),
            "null block",
        ),
    ):
        np.testing.assert_allclose(got, want, rtol=0, atol=atol, err_msg=what)


def test_r_var_matches_r():
    # apply(X, 2, var) picks the column sweep-and-drop removes; R's var is
    # stats' C cov (two-pass mean, then the compiled accumulation). Values
    # from set.seed(3); var() of runif(5), runif(8), runif(13),
    # rnorm(100, 1e6, 1), rnorm(1000), runif(31) * 1e-8 + 3, and one fixed
    # vector with cancellation.
    from conftest import PINNED_ARITHMETIC

    from hea._rsum import r_var
    from hea.R.rng import RGenerator

    g = RGenerator(3)
    cases = [
        g.uniform(size=5),
        g.uniform(size=8),
        g.uniform(size=13),
        g.normal(1e6, 1, size=100),
        g.normal(size=1000),
        g.uniform(size=31) * 1e-8 + 3,
        np.array([1e16, 1, -1e16, 3.5, 2, 7, 11, 13, 1e-3]),
    ]
    want = [
        0.06232729495017453,
        0.030374799189426715,
        0.11398326756259443,
        0.7214558056170995,
        1.0617213091961508,
        5.3378144671802664e-18,
        2.4999999999999997e31,
    ]
    for x, w in zip(cases, want, strict=True):
        if PINNED_ARITHMETIC:
            assert r_var(x) == w
        else:
            np.testing.assert_allclose(r_var(x), w, rtol=1e-12)
    assert np.isnan(r_var([1.0]))


def test_t2_prediction_map_matches_mgcv():
    # gam.setup's G$P for t2 (dgeqp3 of the prediction-basis model matrix,
    # Rrank, qr.qty, backsolve), with and without a parametric term, and the
    # t2 block bam fits in the prediction basis (modCon = 2)
    # (tests/scripts/make_t2_P_fixtures.R).
    import polars as pl
    from conftest import PINNED_ARITHMETIC, assert_allclose_up_to_signs

    from hea.models import bam, gam
    from hea.R.rng import RGenerator

    g = RGenerator(2)
    n = 100
    x = g.uniform(size=n)
    z = g.uniform(size=n)
    y = np.sin(3 * x) + z**2 + g.normal(size=n) * 0.2
    w = g.uniform(size=n)
    data = pl.DataFrame({"x": x, "z": z, "y": y, "w": w})
    fx = FIXTURE_ROOT / "t2_P"

    def check(got, name, rows):
        # Off PINNED_ARITHMETIC the marginal bases' eigenvectors may change
        # sign, flipping columns of the model matrix and rows and columns of
        # the map between the two parameterizations.
        ref = np.fromfile(fx / name).reshape(got.shape, order="F")
        if PINNED_ARITHMETIC:
            np.testing.assert_array_equal(got, ref)
        else:
            assert_allclose_up_to_signs(got, ref, rows=rows, atol=1e-12, err_msg=name)

    check(gam("y ~ t2(x, z)", data, method="REML")._G_P, "P.bin", True)
    check(
        gam("y ~ t2(x, z, k=c(4, 5)) + w", data, method="REML")._G_P,
        "P_param.bin",
        True,
    )
    b = bam("y ~ t2(x, z)", data)
    check(np.column_stack([np.ones(n), b._blocks[0].X]), "bam_X.bin", False)


# ---------------------------------------------------------------------------
# hea↔mgcv parity for the ``gam``/``bam`` ``knots=`` named-list override.
#
# mgcv's ``gam(..., knots=list(var=...))`` threads a per-covariate knot override
# to every smooth's ``smooth.construct.*.smooth.spec``; each basis consumes it its
# own way. This module pins the resolved knot vectors for every per-basis branch
# plus an end-to-end cyclic fit against **mgcv 1.9.4** references (generated
# locally with the same hardcoded covariate vectors; CI has no R).
#
# Why resolved-knot parity is sufficient for X/S parity: hea's basis builders
# (``_cc_basis``/``_cp_basis``/``_cr_basis``/``_ps_basis``/``_bs_design`` and the
# penalties) are pure functions of ``(x, knots)`` and are already matched against
# mgcv's ``smoothCon`` for the default-knot path by the smooth tests above. The only
# thing ``knots=`` changes is the knot vector, so matching the resolved knots here
# (+ that corpus) pins X and S under ``knots=`` too. The end-to-end test below
# corroborates this: the full REML fit reproduces mgcv to ~1e-11.
#
# References: mgcv 1.9.4 ``smoothCon`` / ``gam``, generated 2026-06-09.


XA = np.array(  # cyclic covariate strictly inside (0, 2*pi)
    [0.3, 0.7, 1.1, 1.6, 2.0, 2.4, 2.9, 3.3, 3.8, 4.2, 4.7, 5.1, 5.6, 6.0, 6.2]
)
XB = np.array(  # non-uniform covariate on [1, 11]
    [
        1.0,
        1.3,
        1.7,
        2.2,
        2.6,
        3.1,
        3.5,
        4.0,
        4.6,
        5.2,
        5.9,
        6.5,
        7.2,
        8.0,
        8.7,
        9.4,
        10.1,
        11.0,
    ]
)
TWO_PI = 2.0 * np.pi

DA = pl.DataFrame({"xa": XA})
DB = pl.DataFrame({"xb": XB})

KNOT_ATOL = 1e-8  # resolved-knot arithmetic: observed <= 4.3e-11
FIT_ATOL = 1e-4  # end-to-end REML fit vs mgcv: observed ~1.5e-11, kept loose

MGCV_KNOTS = {
    "cc_len2": [
        0.0,
        0.966666666667,
        2.13333333333,
        3.3,
        4.53333333333,
        5.73333333333,
        6.28318530718,
    ],
    "cc_verb": [
        0.0,
        1.0471975512,
        2.09439510239,
        3.14159265359,
        4.18879020479,
        5.23598775598,
        6.28318530718,
    ],
    "cp_len2": [
        0.0,
        0.897597901026,
        1.79519580205,
        2.69279370308,
        3.5903916041,
        4.48798950513,
        5.38558740615,
        6.28318530718,
    ],
    "cp_verb": [
        0.0,
        0.897597901026,
        1.79519580205,
        2.69279370308,
        3.5903916041,
        4.48798950513,
        5.38558740615,
        6.28318530718,
    ],
    "cr_verb": [1.0, 4.0, 6.5, 9.0, 11.0],
    "cs_verb": [1.0, 4.0, 6.5, 9.0, 11.0],
    "ps_len2": [
        -5.16514285714,
        -3.44742857143,
        -1.72971428571,
        -0.012,
        1.70571428571,
        3.42342857143,
        5.14114285714,
        6.85885714286,
        8.57657142857,
        10.2942857143,
        12.012,
        13.7297142857,
        15.4474285714,
        17.1651428571,
    ],
    "bs_len2": [
        -5.16514285714,
        -3.44742857143,
        -1.72971428571,
        -0.012,
        1.70571428571,
        3.42342857143,
        5.14114285714,
        6.85885714286,
        8.57657142857,
        10.2942857143,
        12.012,
        13.7297142857,
        15.4474285714,
        17.1651428571,
    ],
    "bs_len4": [
        -5.14285714286,
        -3.42857142857,
        -1.71428571429,
        0.0,
        2.0,
        3.6,
        5.2,
        6.8,
        8.4,
        10.0,
        12.0,
        13.7142857143,
        15.4285714286,
        17.1428571429,
    ],
}

KNOT_CASES = [
    ("cc_len2", 'y ~ s(xa, bs="cc", k=7)', DA, {"xa": [0.0, TWO_PI]}),
    ("cc_verb", 'y ~ s(xa, bs="cc", k=7)', DA, {"xa": list(np.linspace(0, TWO_PI, 7))}),
    ("cp_len2", 'y ~ s(xa, bs="cp", k=7)', DA, {"xa": [0.0, TWO_PI]}),
    ("cp_verb", 'y ~ s(xa, bs="cp", k=7)', DA, {"xa": list(np.linspace(0, TWO_PI, 8))}),
    ("cr_verb", 'y ~ s(xb, bs="cr", k=5)', DB, {"xb": [1.0, 4.0, 6.5, 9.0, 11.0]}),
    ("cs_verb", 'y ~ s(xb, bs="cs", k=5)', DB, {"xb": [1.0, 4.0, 6.5, 9.0, 11.0]}),
    ("ps_len2", 'y ~ s(xb, bs="ps", k=10)', DB, {"xb": [0.0, 12.0]}),
    ("bs_len2", 'y ~ s(xb, bs="bs", k=10)', DB, {"xb": [0.0, 12.0]}),
    ("bs_len4", 'y ~ s(xb, bs="bs", k=10)', DB, {"xb": [0.0, 2.0, 10.0, 12.0]}),
]


def _resolved_knots(formula: str, data: pl.DataFrame, knots) -> np.ndarray:
    """Build the (single) smooth and read back the knot vector the basis used."""
    blocks = materialize_smooths(expand(parse(formula)), data, knots=knots)
    return np.asarray(blocks[0][0].spec.raw.knots, dtype=float)


@pytest.mark.parametrize("case, formula, data, knots", KNOT_CASES)
def test_resolved_knots_match_mgcv(case, formula, data, knots):
    got = _resolved_knots(formula, data, knots)
    want = np.asarray(MGCV_KNOTS[case], dtype=float)
    assert got.shape == want.shape, f"{case}: got {got.shape} want {want.shape}"
    assert np.allclose(got, want, atol=KNOT_ATOL, rtol=0), (
        f"{case}: resolved knots diverge from mgcv "
        f"(max|diff|={float(np.max(np.abs(got - want))):.2e})"
    )


def test_cc_len2_is_adaptive_not_linspace():
    """Guards the origin-spec bug: cc length-2 interior is place.knots-adaptive,
    NOT an even linspace (that rule is cp's). On non-uniform data the two differ."""
    got = _resolved_knots('y ~ s(xa, bs="cc", k=7)', DA, {"xa": [0.0, TWO_PI]})
    even = np.linspace(0.0, TWO_PI, 7)
    assert got[0] == pytest.approx(0.0)
    assert got[-1] == pytest.approx(TWO_PI)
    assert not np.allclose(got, even, atol=1e-3)


def test_cp_len2_is_even_not_adaptive():
    """cp length-2 is the complementary rule: an even linspace over [lo,hi]."""
    got = _resolved_knots('y ~ s(xa, bs="cp", k=7)', DA, {"xa": [0.0, TWO_PI]})
    spacing = np.diff(got)
    assert np.allclose(spacing, spacing[0], atol=KNOT_ATOL)


@pytest.mark.parametrize(
    "formula, data",
    [
        ('y ~ s(xa, bs="cc", k=7)', DA),
        ('y ~ s(xa, bs="cp", k=7)', DA),
        ('y ~ s(xb, bs="cr", k=5)', DB),
        ('y ~ s(xb, bs="ps", k=10)', DB),
        ('y ~ s(xb, bs="bs", k=10)', DB),
    ],
)
def test_no_knots_equals_empty_and_ignores_irrelevant_keys(formula, data):
    base = _resolved_knots(formula, data, None)
    assert np.array_equal(base, _resolved_knots(formula, data, {}))
    assert np.array_equal(base, _resolved_knots(formula, data, {"zzz": [0.0, 1.0]}))


@pytest.mark.parametrize(
    "formula, data, knots",
    [
        ('y ~ s(xb, bs="cp", k=7)', DB, {"xb": [2.0, 10.0]}),
        ('y ~ s(xb, bs="ps", k=10)', DB, {"xb": [2.0, 10.0]}),
        ('y ~ s(xb, bs="bs", k=10)', DB, {"xb": [2.0, 10.0]}),
        ('y ~ s(xa, bs="cc", k=7)', DA, {"xa": [0.0, 1.0, 2.0]}),
        ('y ~ s(xa, bs="cp", k=7)', DA, {"xa": [0.0, 1.0, 2.0]}),
        ('y ~ s(xb, bs="cr", k=5)', DB, {"xb": [1.0, 5.0, 11.0]}),
    ],
)
def test_bad_knots_raise(formula, data, knots):
    with pytest.raises(ValueError):
        _resolved_knots(formula, data, knots)


@pytest.mark.parametrize("model", [gam, bam])
def test_non_dict_knots_rejected(model):
    with pytest.raises(TypeError):
        model(
            'y ~ s(xa, bs="cc", k=7)',
            DA.with_columns(y=pl.Series(XA)),
            knots=[0.0, TWO_PI],
        )


_MONTH = np.arange(1, 13)
_THETA = (np.pi / 6.0) * _MONTH
_KNOTS_Y = 2.0 * np.sin(_THETA) + 1.5 * np.cos(_THETA)
_KNOTS_DF = pl.DataFrame({"theta": _THETA, "y": _KNOTS_Y})

MGCV_FIT_KNOTS = np.array(
    [
        2.29433162013,
        2.48709409373,
        1.99590569157,
        0.984046239426,
        -0.298425928558,
        -1.50304785431,
        -2.29433162013,
        -2.48709409373,
        -1.99590569157,
        -0.984046239426,
        0.298425928558,
        1.50304785431,
    ]
)
MGCV_GAP_KNOTS = 0.791283765816  # fit[Jan] - fit[Dec]
MGCV_PRED_AT_1 = 2.49811578643  # predict at theta = 1.0
MGCV_PRED_AT_4 = -2.49588668767  # predict at theta = 4.0


def test_cc_period_correctness_matches_mgcv():
    gk = gam(
        'y ~ s(theta, bs="cc", k=7)',
        _KNOTS_DF,
        knots={"theta": [0.0, TWO_PI]},
        method="REML",
    )
    g0 = gam('y ~ s(theta, bs="cc", k=7)', _KNOTS_DF, method="REML")

    fk = np.asarray(gk.fitted_values, dtype=float).ravel()
    f0 = np.asarray(g0.fitted_values, dtype=float).ravel()

    assert abs(f0[0] - f0[11]) < 1e-6
    assert abs(fk[0] - fk[11]) > 0.5

    assert np.allclose(fk, MGCV_FIT_KNOTS, atol=FIT_ATOL, rtol=0)
    assert (fk[0] - fk[11]) == pytest.approx(MGCV_GAP_KNOTS, abs=FIT_ATOL)


def test_cc_predict_reuses_supplied_period():
    gk = gam(
        'y ~ s(theta, bs="cc", k=7)',
        _KNOTS_DF,
        knots={"theta": [0.0, TWO_PI]},
        method="REML",
    )
    nd = pl.DataFrame({"theta": [1.0, 1.0 + TWO_PI, 4.0, 4.0 + TWO_PI]})
    p = np.asarray(gk.predict(nd), dtype=float).ravel()
    assert p[0] == pytest.approx(p[1], abs=1e-8)
    assert p[2] == pytest.approx(p[3], abs=1e-8)
    assert p[0] == pytest.approx(MGCV_PRED_AT_1, abs=FIT_ATOL)
    assert p[2] == pytest.approx(MGCV_PRED_AT_4, abs=FIT_ATOL)


_I = np.arange(64)
_GX = 1.0 + 10.0 * (_I % 8) / 7.0
_GZ = 0.0 + 10.0 * (_I // 8) / 7.0
_GY = np.sin(_GX / 2) + np.cos(_GZ / 3) + 0.5 * np.sin(_GX * _GZ / 20)
_DGRID = pl.DataFrame({"x": _GX, "z": _GZ, "y": _GY})
_CR_MARGIN_KNOTS = [
    0.0,
    3.0,
    6.0,
    9.0,
    12.0,
]  # length k=5 (te default), brackets [1,11]

_TENSOR_REF = {
    "te": (
        [1.488167379, 1.950615789, 1.943195215, 1.482116663, 0.804951035, 0.2042411712],
        9.67081174,
    ),
    "ti": (
        [
            -0.2017852234,
            -0.1009608832,
            -0.0001362798873,
            0.1006891471,
            0.2015162364,
            0.3023452372,
        ],
        9.67081174,
    ),
    "t2": (
        [1.487610899, 1.950943544, 1.943587776, 1.481921192, 0.8041563889, 0.203241685],
        9.67081174,
    ),
}


@pytest.mark.parametrize("fn", ["te", "ti", "t2"])
def test_tensor_cr_margin_knots_match_mgcv(fn):
    g = gam(f"y ~ {fn}(x, z)", _DGRID, knots={"x": _CR_MARGIN_KNOTS}, method="REML")
    g0 = gam(f"y ~ {fn}(x, z)", _DGRID, method="REML")
    fit = np.asarray(g.fitted_values, dtype=float).ravel()
    fit0 = np.asarray(g0.fitted_values, dtype=float).ravel()
    ref6, refsum = _TENSOR_REF[fn]
    assert np.sum(np.abs(fit - fit0)) > 1e-5
    assert np.allclose(fit[:6], np.array(ref6), atol=FIT_ATOL, rtol=0)
    assert fit.sum() == pytest.approx(refsum, abs=1e-3)


def test_tensor_tp_margin_ignores_fewer_knots_than_k():
    """tprs_setup uses the covariates when given fewer knots than the
    margin's k = 5 (tprs.c:350-357)."""
    a = gam('y ~ te(x, z, bs="tp")', _DGRID, knots={"x": [0.0, 12.0]}, method="REML")
    b = gam('y ~ te(x, z, bs="tp")', _DGRID, method="REML")
    assert np.allclose(
        np.asarray(a.fitted_values, dtype=float),
        np.asarray(b.fitted_values, dtype=float),
        atol=1e-8,
    )


def test_tensor_unsupported_margin_raises_not_silent():
    with pytest.raises(NotImplementedError):
        materialize_smooths(expand(parse('y ~ te(x, z, bs="so")')), _DGRID)


def test_tensor_unrelated_knots_ignored():
    blocks = materialize_smooths(
        expand(parse("y ~ te(x, z)")), _DGRID, knots={"zzz": [0.0, 1.0]}
    )
    assert blocks


_J = np.arange(64)
_TGX = 0.15 + (2 * np.pi - 0.3) * (_J % 8) / 7.0  # x in (0, 2pi)
_TGZ = (_J // 8) / 7.0 * 10.0  # z in [0, 10]
_TGY = np.sin(_TGX) + np.cos(_TGZ / 3) + 0.4 * np.sin(_TGX) * _TGZ / 10
_DTENS = pl.DataFrame({"x": _TGX, "z": _TGZ, "y": _TGY})

_TE_MARGIN_REF = {
    "cc": (
        [0.0, 2 * np.pi],
        [
            1.170485472,
            1.897275812,
            1.946279596,
            1.390922313,
            0.6339380525,
            0.07987115742,
        ],
        -3.067510149,
    ),
    "cp": (
        [0.0, 2 * np.pi],
        [
            1.158396002,
            1.857008723,
            1.965038429,
            1.428696211,
            0.5922861809,
            0.05574713466,
        ],
        -3.067510149,
    ),
    "ps": (
        [0.0, 7.0],
        [1.15036304, 1.963036709, 1.920773823, 1.371115039, 0.6615983155, 0.133281978],
        -3.067510149,
    ),
    "bs": (
        [0.0, 7.0],
        [
            1.150526902,
            1.963300792,
            1.921058023,
            1.371374024,
            0.6618215159,
            0.1334866525,
        ],
        -3.067510149,
    ),
}


@pytest.mark.parametrize("margin", ["cc", "cp", "ps", "bs"])
def test_te_new_margin_knots_match_mgcv(margin):
    kn, ref6, refsum = _TE_MARGIN_REF[margin]
    f = f'y ~ te(x, z, bs=c("{margin}","tp"))'
    g = gam(f, _DTENS, knots={"x": kn}, method="REML")
    if margin == "cp":
        # the default knots span the data, so the ends of the grid np
        # evaluates the cyclic margin on are one point: mgcv warns too
        with pytest.warns(UserWarning, match="reparameterization unstable"):
            g0 = gam(f, _DTENS, method="REML")
    else:
        g0 = gam(f, _DTENS, method="REML")
    fit = np.asarray(g.fitted_values, dtype=float).ravel()
    fit0 = np.asarray(g0.fitted_values, dtype=float).ravel()
    assert np.sum(np.abs(fit - fit0)) > 1e-3  # margin knots took effect
    assert np.allclose(fit[:6], np.array(ref6), atol=FIT_ATOL, rtol=0)
    assert fit.sum() == pytest.approx(refsum, abs=1e-3)


_SX = np.linspace(0.0, 1.0, 40)
_SY = np.sin(4 * _SX) + 0.5 * _SX + 0.2 * np.cos(8 * _SX)
_DSHRINK = pl.DataFrame({"x": _SX, "y": _SY})

_SHRINK_REF = {
    "cs": (
        [
            0.2050605341,
            0.3080972801,
            0.4081741552,
            0.5023312884,
            0.5876088086,
            0.6612796069,
        ],
        26.77717736,
        "cr",
    ),
    "ts": (
        [0.2046326916, 0.308104904, 0.408655978, 0.5028161393, 0.587536063, 0.66108276],
        26.77717736,
        "tp",
    ),
}


@pytest.mark.parametrize("bs", ["cs", "ts"])
def test_shrinkage_basis_matches_mgcv(bs):
    ref6, refsum, base = _SHRINK_REF[bs]
    g = gam(f'y ~ s(x, bs="{bs}", k=10)', _DSHRINK, method="REML")
    gbase = gam(f'y ~ s(x, bs="{base}", k=10)', _DSHRINK, method="REML")
    fit = np.asarray(g.fitted_values, dtype=float).ravel()
    fitb = np.asarray(gbase.fitted_values, dtype=float).ravel()
    assert np.sum(np.abs(fit - fitb)) > 1e-5
    assert np.allclose(fit[:6], np.array(ref6), atol=1e-5, rtol=0)
    assert fit.sum() == pytest.approx(refsum, abs=1e-4)


# --- ds (Duchon spline, Tier 2) --------------------------------------
# Reproducible NON-GRID points (√2,√3,√5 mod 1). A regular grid's symmetry makes
# the kernel eigenvalues degenerate at the rank-k truncation boundary, where
# eigh and mgcv's slanczos pick different (equally valid) bases of the degenerate
# eigenspace — an arbitrary truncation, not a bug; generic data has no such
# degeneracy and matches mgcv to ~1e-9. Covers odd kernel exponents (1-D default
# ke=3, 2-D s=0.5 ke=3, 3-D ke=1 — the spherical R³-embedding case).
_DI = np.arange(120)
_DDX = ((_DI + 1) * np.sqrt(2)) % 1
_DDY = ((_DI + 1) * np.sqrt(3)) % 1
_DDZ = ((_DI + 1) * np.sqrt(5)) % 1
_DDRESP = np.sin(3 * _DDX) + np.cos(3 * _DDY) + 0.5 * _DDX * _DDY
_DDUCHON = pl.DataFrame({"x": _DDX, "y": _DDY, "z": _DDZ, "resp": _DDRESP})

_DS_REF = {
    'resp~s(x,bs="ds")': (
        [
            1.018977856,
            0.8944856975,
            0.7266364385,
            1.082800301,
            0.2868604633,
            1.085883881,
        ],
        99.1190289,
    ),
    'resp~s(x,y,bs="ds",m=c(2,0.5),k=15)': (
        [
            0.513294058,
            0.9854715318,
            1.519510961,
            0.2893410526,
            -0.1647833207,
            1.481446076,
        ],
        99.1190289,
    ),
    'resp~s(x,y,z,bs="ds",m=c(2,0),k=15)': (
        [
            0.5989270326,
            0.8611405181,
            1.459403579,
            0.1248205412,
            -0.08803478233,
            1.53621942,
        ],
        99.1190289,
    ),
}


@pytest.mark.parametrize("formula", list(_DS_REF))
def test_duchon_spline_matches_mgcv(formula):
    ref6, refsum = _DS_REF[formula]
    fit = np.asarray(
        gam(formula, _DDUCHON, method="REML").fitted_values, dtype=float
    ).ravel()
    assert np.allclose(fit[:6], np.array(ref6), atol=1e-5, rtol=0)
    assert fit.sum() == pytest.approx(refsum, abs=1e-4)


_SI = np.arange(100)
_SLA = -90 + 180 * (((_SI + 1) * np.sqrt(2)) % 1)
_SLO = -180 + 360 * (((_SI + 1) * np.sqrt(3)) % 1)
_SOSRESP = (
    np.sin(_SLA * np.pi / 180)
    + np.cos(_SLO * np.pi / 180)
    + 0.3 * np.sin(2 * _SLA * np.pi / 180)
)
_DSOS = pl.DataFrame({"la": _SLA, "lo": _SLO, "resp": _SOSRESP})

_SOS_REF = {
    0: (
        [
            -0.305692179,
            2.180044305,
            -1.419174683,
            -0.1965701097,
            -0.5825114232,
            0.7050912758,
        ],
        0.1032882204,
    ),
    1: (
        [
            -0.2999685876,
            2.200354645,
            -1.419732277,
            -0.1657718073,
            -0.5563202624,
            0.6917979824,
        ],
        0.1032882204,
    ),
    2: (
        [
            -0.3071683682,
            2.206072393,
            -1.426163737,
            -0.1890717838,
            -0.5646068575,
            0.7029232916,
        ],
        0.1032882204,
    ),
}


@pytest.mark.parametrize("m", [0, 1, 2])
def test_sos_matches_mgcv(m):
    """sos incl. the DEFAULT order m=0 (the rksos series) and closed forms."""
    ref6, refsum = _SOS_REF[m]
    fit = np.asarray(
        gam(f'resp~s(la,lo,bs="sos",m={m},k=30)', _DSOS, method="REML").fitted_values,
        dtype=float,
    ).ravel()
    assert np.allclose(fit[:6], np.array(ref6), atol=1e-5, rtol=0)
    assert fit.sum() == pytest.approx(refsum, abs=1e-4)


@pytest.mark.parametrize("discrete", [False, True])
def test_bam_knots_passthrough_both_paths(discrete):
    """knots= must reach the builder on BOTH bam materialize_smooths sites."""
    bk = bam(
        'y ~ s(theta, bs="cc", k=7)',
        _KNOTS_DF,
        knots={"theta": [0.0, TWO_PI]},
        method="fREML",
        discrete=discrete,
    )
    b0 = bam('y ~ s(theta, bs="cc", k=7)', _KNOTS_DF, method="fREML", discrete=discrete)
    fk = np.asarray(bk.fitted_values, dtype=float).ravel()
    f0 = np.asarray(b0.fitted_values, dtype=float).ravel()
    assert abs(f0[0] - f0[11]) < 1e-6  # default period: collapsed
    assert abs(fk[0] - fk[11]) > 0.5  # supplied period: distinct
    assert (fk[0] - fk[11]) == pytest.approx(MGCV_GAP_KNOTS, abs=1e-3)


# ---------------------------------------------------------------------------
# hea ``harmonic()`` formula term — R-parity + behaviour tests.
#
# ``harmonic(x, K, period=p)`` is a hea-native periodic basis (the trig sibling
# of ``poly``/``bs``/``ns``): ``K`` raw cos/sin harmonic pairs ``cos(2πj x/p)``,
# ``sin(2πj x/p)``, cos-first interleaved with recoverable ``cos{j}``/``sin{j}``
# column suffixes. Its name is aligned with ``TSA::harmonic`` but it is NOT a
# port — it always emits ``2K`` columns (no integer-``ts`` Nyquist drop) and
# takes an explicit ``period`` (hea has no ``ts`` frequency to infer one from).
#
# R references generated with R 4.6.0 (base ``lm``) on the deterministic data
# below — no RNG: an exact two-harmonic signal at period 12 plus a ``0.3*x``
# linear trend the ``K=2`` basis cannot represent, so the least-squares fit is
# non-trivial (a genuine cross-check, not a tautology).


_X = np.arange(36, dtype=float)
_P = 12.0
_HARMONIC_Y = (
    5.0
    + 3.0 * np.cos(2 * np.pi * _X / _P)
    - 2.0 * np.sin(2 * np.pi * _X / _P)
    + 1.5 * np.cos(2 * np.pi * 2 * _X / _P)
    + 0.5 * np.sin(2 * np.pi * 2 * _X / _P)
    + 0.3 * _X
)
_HARMONIC_DF = pl.DataFrame({"x": _X, "y": _HARMONIC_Y})

_R_COEF = np.array([10.25, 2.7, -3.11961524227, 1.2, -0.01961524227])
_R_SIGMA = 3.207784437
_R_PRED_X = [36.0, 42.5, 50.0]  # fresh x, incl. non-integer
_R_PRED = [14.15, 9.478838971, 8.281346652]


def test_harmonic_basis_helper_values_and_order():
    x = np.array([0.0, 1.0, 3.0, 7.5])
    cols, suffixes = _harmonic_basis(x, 3, 12.0)
    assert suffixes == ["cos1", "sin1", "cos2", "sin2", "cos3", "sin3"]
    assert cols.shape == (4, 6)
    for j in (1, 2, 3):
        w = 2 * np.pi * j * x / 12.0
        np.testing.assert_allclose(cols[:, 2 * (j - 1)], np.cos(w))
        np.testing.assert_allclose(cols[:, 2 * (j - 1) + 1], np.sin(w))


def test_harmonic_lm_coef_parity_R():
    m = lm("y ~ harmonic(x, 2, period=12)", _HARMONIC_DF)
    np.testing.assert_allclose(np.asarray(m.coef), _R_COEF, atol=1e-8)
    np.testing.assert_allclose(m.sigma, _R_SIGMA, atol=1e-6)


def test_harmonic_coef_labels_carry_suffixes():
    m = lm("y ~ harmonic(x, 2, period=12)", _HARMONIC_DF)
    names = list(m.bhat.columns)
    assert names[0] == "(Intercept)"
    assert [n.rsplit(")", 1)[-1] for n in names[1:]] == ["cos1", "sin1", "cos2", "sin2"]


def test_harmonic_predict_is_stateless_R():
    m = lm("y ~ harmonic(x, 2, period=12)", _HARMONIC_DF)
    pred = m.predict(newdata=pl.DataFrame({"x": _R_PRED_X}))
    np.testing.assert_allclose(np.asarray(pred["fit"]), _R_PRED, atol=1e-6)


def test_harmonic_equals_explicit_cos_sin_terms():
    m_h = lm("y ~ harmonic(x, 2, period=12)", _HARMONIC_DF)
    m_e = lm(
        "y ~ cos(2*pi*x/12) + sin(2*pi*x/12) + cos(2*pi*2*x/12) + sin(2*pi*2*x/12)",
        _HARMONIC_DF,
    )
    np.testing.assert_allclose(
        np.asarray(fitted(m_h)), np.asarray(fitted(m_e)), atol=1e-9
    )


def test_harmonic_positional_and_keyword_forms_agree():
    a = lm("y ~ harmonic(x, 2, 12)", _HARMONIC_DF)  # all positional
    for f in (
        "y ~ harmonic(x, 2, period=12)",  # period keyword
        "y ~ harmonic(x, k=2, period=12)",  # lowercase k
        "y ~ harmonic(x, K=2, period=12)",  # capital K
    ):
        np.testing.assert_allclose(
            np.asarray(lm(f, _HARMONIC_DF).coef), np.asarray(a.coef)
        )


def test_harmonic_period_2pi_angular():
    th = np.linspace(0.0, 2 * np.pi, 40, endpoint=False)
    yy = 1.0 + 0.8 * np.cos(th) - 0.5 * np.sin(th) + 0.3 * np.cos(2 * th)
    m = lm("y ~ harmonic(theta, 2, period=2*pi)", pl.DataFrame({"theta": th, "y": yy}))
    np.testing.assert_allclose(
        np.asarray(m.coef), [1.0, 0.8, -0.5, 0.3, 0.0], atol=1e-9
    )


def test_harmonic_composes_with_smooth():
    x = np.arange(60, dtype=float)
    d = pl.DataFrame(
        {
            "x": x,
            "z": np.sin(x / 7.0),
            "y": np.cos(2 * np.pi * x / 12) + 0.5 * x / 60,
        }
    )
    m = gam("y ~ harmonic(x, 2, period=12) + s(z)", d, method="REML")
    assert np.isfinite(m.edf_total)
    assert any("cos1" in c for c in m.X.columns)


@pytest.mark.parametrize(
    "formula, match",
    [
        ("y ~ harmonic(x, 2)", "period"),  # missing period
        ("y ~ harmonic(x, 2, period=0)", "must be positive"),  # period <= 0
        ("y ~ harmonic(x, 2, period=-3)", "must be positive"),
        ("y ~ harmonic(x, 0, period=12)", "positive integer"),  # K < 1
        ("y ~ harmonic(x, 2.5, period=12)", "positive integer"),  # non-integer K
    ],
)
def test_harmonic_errors(formula, match):
    with pytest.raises(ValueError, match=match):
        lm(formula, _HARMONIC_DF)

"""R's multivariate linear model methods (``stats/R/mlm.R``): the sums of
squares and products of an mlm's residuals (``SSD``, ``estVar``),
Mauchly's test of sphericity, and the multivariate analysis of variance of
one fit or of several (``anova.mlm``, ``anova.mlmlist``) with its four
statistics and the sphericity-corrected univariate F tests."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl

from .._rformat import NA_REAL, r_format_chr, r_format_num, r_zapsmall
from .._rlinalg import (
    r_crossprod,
    r_det,
    r_eigen,
    r_matprod,
    r_qr,
    r_qr_coef,
    r_solve,
    r_tcrossprod,
)
from .._rpow import _r_pow_scalar
from .._rsum import r_all_equal_msg, r_prod, r_rowsums, r_sum
from ..formula import deparse, deparse_lines, parse, prepare_design
from . import distributions as _dist
from ._anova import Anova, _deparse_chr
from ._shared import match_arg
from .htest import HTest

_TESTS = ["Pillai", "Wilks", "Hotelling-Lawley", "Roy", "Spherical"]
_DBL_EPS = float(np.finfo(float).eps)


@dataclass
class Ssd:
    """R's ``"SSD"`` object (``SSD.mlm``): ``SSD`` the residuals' sums of
    squares and products, ``call`` the fit's call as ``deparse`` gives
    it, ``df`` the residual degrees of freedom."""

    SSD: np.ndarray
    call: list[str]
    df: int


def _r_class(obj) -> str:
    """``class(obj)`` as R's dispatch error shows it: one class quoted,
    several as ``c('a', 'b')``."""
    from ..models.bam import bam
    from ..models.gam import gam
    from ..models.glm import glm

    if getattr(obj, "_is_mlm", False):
        cls = ["mlm", "lm"]
    elif isinstance(obj, bam):
        cls = ["bam", "gam", "glm", "lm"]
    elif isinstance(obj, gam):
        cls = ["gam", "glm", "lm"]
    elif isinstance(obj, glm):
        cls = ["glm", "lm"]
    else:
        cls = [type(obj).__name__]
    if len(cls) == 1:
        return cls[0]
    return "c(" + ", ".join(f"'{c}'" for c in cls) + ")"


def SSD(object) -> Ssd:
    """R's ``SSD`` (``SSD.mlm``): ``crossprod`` of an mlm's residual
    matrix over its fitted rows (``na.exclude`` adds no NA rows), with its
    call and residual df. An mlm with weights is R's error."""
    if not getattr(object, "_is_mlm", False):
        raise TypeError(
            "no applicable method for 'SSD' applied to an object of class "
            f'"{_r_class(object)}"'
        )
    m0 = object._mlm_models[object._response_names[0]]
    if m0.weights is not None:
        raise ValueError("'mlm' objects with weights are not supported")
    return Ssd(
        SSD=r_crossprod(object._mlm_residual_matrix()),
        call=object._call_lines(),
        df=int(object.df_residuals),
    )


def estVar(object) -> np.ndarray:
    """R's ``estVar``: ``SSD / df`` of an :class:`Ssd`, or of
    :func:`SSD` of an mlm."""
    s = object if isinstance(object, Ssd) else SSD(object)
    return s.SSD / np.float64(s.df)


def _r_log(x: float) -> float:
    """R's ``log`` of a double (``R_log``): C ``log`` of a positive
    value, ``-Inf`` at 0, NaN with R's warning below 0."""
    x = float(x)
    if x > 0:
        return math.log(x)
    if x == 0:
        return -math.inf
    if x < 0:
        warnings.warn("NaNs produced", stacklevel=3)
        return math.nan
    return x


def _tr(m) -> float:
    """``Tr``: ``sum(diag(m))``."""
    return r_sum(np.diagonal(np.asarray(m, dtype=float)))


def _zap(X, tol: float) -> np.ndarray:
    """``zapsmall(X, digits = -log10(tol) + 5)``."""
    return r_zapsmall(np.asarray(X, dtype=float), -math.log10(tol) + 5)


def _rank(X, tol: float = 1e-7) -> int:
    """``Rank``: the LINPACK ``qr`` rank of the zapped ``X``."""
    return int(r_qr(_zap(X, tol), tol)["rank"])


def _thin_row(X, tol: float = 1e-7) -> np.ndarray:
    """``Thin.row``: the rows of the zapped ``X`` that ``qr(t(X))``
    pivots to the first ``rank`` places, in that order."""
    X = _zap(X, tol)
    q = r_qr(np.ascontiguousarray(X.T), tol)
    return X[np.asarray(q["pivot"], dtype=int)[: q["rank"]] - 1, :]


def _thin_col(X, tol: float = 1e-7) -> np.ndarray:
    """``Thin.col``: the columns of the zapped ``X`` that ``qr(X)``
    pivots to the first ``rank`` places, in that order."""
    X = _zap(X, tol)
    q = r_qr(X, tol)
    return X[:, np.asarray(q["pivot"], dtype=int)[: q["rank"]] - 1]


def _proj(X) -> np.ndarray:
    """``Proj``: the projection onto the columns of ``Thin.col(X)``,
    ``X %*% solve(crossprod(X), t(X))``, zero when there are none."""
    X = _thin_col(X)
    n = X.shape[0]
    if X.shape[1] == 0:
        return np.zeros((n, n))
    return r_matprod(X, r_solve(r_crossprod(X), np.ascontiguousarray(X.T)))


def _sandwich(T, A) -> np.ndarray:
    """``T %*% A %*% t(T)``, the left product first."""
    return r_matprod(r_matprod(T, A), np.ascontiguousarray(np.asarray(T).T))


def _is_symmetric(x, tol: float = 100 * _DBL_EPS) -> bool:
    """``isSymmetric.matrix`` of a double matrix without dimnames: square;
    when n > 1, rows and columns 1, 2, n - 1 and n each ``all.equal`` at
    ``8 * tol``; then the matrix ``all.equal`` to its transpose at
    ``tol``."""
    n = x.shape[0]
    if n != x.shape[1]:
        return False
    if n > 1:
        for i in dict.fromkeys([1, 2, n - 1, n]):
            if r_all_equal_msg(x[i - 1, :], x[:, i - 1], 8 * tol) is not None:
                return False
    return r_all_equal_msg(x, x.T, tol) is None


def _eigen_values(x, symmetric: bool | None = None) -> np.ndarray:
    """``Re(eigen(x, symmetric, only.values = TRUE)$values)``, an unset
    ``symmetric`` decided by ``isSymmetric.matrix``."""
    x = np.asarray(x, dtype=float)
    if symmetric is None:
        symmetric = _is_symmetric(x)
    return np.real(np.asarray(r_eigen(x, True, symmetric=symmetric)))


def _model_matrix(arg, idata) -> np.ndarray:
    """An ``M`` or ``X`` argument as a matrix: a formula string through
    ``model.matrix(arg, idata)``, anything else as given."""
    if isinstance(arg, str):
        d = prepare_design(arg, idata)
        if d.X_values is None:
            return np.zeros((d.data.height, 0))
        return np.asarray(d.X_values, dtype=float)
    return np.asarray(arg, dtype=float)


def _format_matrix(A) -> np.ndarray:
    """``format(A)`` of a numeric matrix: every entry at the common
    ``formatReal`` width and digits."""
    A = np.asarray(A, dtype=float)
    return np.array(r_format_num(A.ravel(), digits=7), dtype=object).reshape(A.shape)


def _transform(p: int, Sigma, T, M, X, idata) -> tuple[np.ndarray, np.ndarray, list]:
    """The defaults and checks the mlm methods share. ``Sigma`` defaults
    to the identity. Without ``T``: ``M`` (the identity) and ``X``
    (``~0``), a formula taken through ``model.matrix`` on ``idata``
    (``data.frame(index = seq_len(p))``), R's error unless ``X`` lies in
    the span of ``M``, and ``T = Thin.row(Proj(M) - Proj(X))``. Returns
    ``Sigma``, ``T`` and the heading's ``transformnote``: the rows of
    ``format(T)`` when ``T`` was given; else, only when ``X`` was given,
    the columns of ``format(X)`` or the deparsed formula, followed (when
    ``M`` was given too) by ``M``'s."""
    Sigma = np.eye(p) if Sigma is None else np.asarray(Sigma, dtype=float)
    if T is not None:
        T = np.asarray(T, dtype=float)
        if T.ndim == 1:
            T = T.reshape(1, -1)
        F = _format_matrix(T)
        return Sigma, T, ["\nContrast matrix", *(" ".join(r) for r in F.tolist())]
    if idata is None:
        idata = pl.DataFrame({"index": np.arange(1, p + 1, dtype=np.int32)})
    Mm = np.eye(p) if M is None else _model_matrix(M, idata)
    Xm = _model_matrix("~0" if X is None else X, idata)
    if _rank(np.column_stack([Mm, Xm])) != _rank(Mm):
        raise ValueError("X does not define a subspace of M")

    def described(orig, mat) -> list[str]:
        if isinstance(orig, str):
            return deparse_lines(parse(orig))
        F = _format_matrix(mat)
        return [" ".join(F[:, j].tolist()) for j in range(F.shape[1])]

    note: list[str] = []
    if X is not None:
        note += ["\nContrasts orthogonal to", *described(X, Xm), ""]
        if M is not None:
            note += ["\nContrasts spanned by", *described(M, Mm), ""]
    return Sigma, _thin_row(_proj(Mm) - _proj(Xm)), note


def _sphericity(ssd: Ssd, T, Sigma) -> tuple[float, float, float]:
    """``sphericity``: from ``U = solve(Psi, B)``, ``Psi`` and ``B`` the
    contrasts of ``Sigma`` and of the SSD, the Greenhouse-Geisser epsilon
    ``sum(lambda)^2 / sum(lambda^2) / pp`` over ``U``'s eigenvalues, the
    Huynh-Feldt epsilon, and ``sigma = Tr(U) / pp / df``."""
    Psi = _sandwich(T, Sigma)
    B = _sandwich(T, ssd.SSD)
    pp = T.shape[0]
    U = r_solve(Psi, B)
    with np.errstate(all="ignore"):
        sigma = np.float64(_tr(U)) / pp / ssd.df
        lam = _eigen_values(U)
        s = np.float64(r_sum(lam))
        gg = s * s / np.float64(r_sum(lam * lam)) / pp
        n = ssd.df
        hf = ((n + 1) * pp * gg - 2) / (pp * (n - pp * gg))
    return float(gg), float(hf), float(sigma)


def _epsnote(gg: float, hf: float) -> list[str]:
    """The heading's epsilons: the labels ``format``ted to one width, the
    values together at 4 digits."""
    labels = r_format_chr(["Greenhouse-Geisser epsilon:", "Huynh-Feldt epsilon:"])
    vals = r_format_num([gg, hf], digits=4)
    return [f"{labels[0]} {vals[0]}", f"{labels[1]} {vals[1]}", ""]


def _pillai(eig, q, df_res) -> list:
    """``Pillai``: the trace of ``H (H + E)^-1`` and its F approximation."""
    q = np.float64(q)
    test = np.float64(r_sum(eig / (1 + eig)))
    p = eig.size
    s = min(p, q)
    n = 0.5 * (df_res - p - 1)
    m = 0.5 * (abs(p - q) - 1)
    tmp1 = 2 * m + s + 1
    tmp2 = 2 * n + s + 1
    return [test, (tmp2 / tmp1 * test) / (s - test), s * tmp1, s * tmp2]


def _wilks(eig, q, df_res) -> list:
    """``Wilks``: the product of ``1 / (1 + eig)`` and Rao's F."""
    q = np.float64(q)
    test = np.float64(r_prod(1 / (1 + eig)))
    p = eig.size
    tmp1 = df_res - 0.5 * (p - q + 1)
    tmp2 = (p * q - 2) / 4
    tmp3 = p * p + q * q - 5
    pq = p * q
    tmp3 = np.sqrt((pq * pq - 4) / tmp3) if tmp3 > 0 else np.float64(1)
    pw = np.float64(_r_pow_scalar(float(test), float(-1 / tmp3)))
    den = tmp1 * tmp3 - 2 * tmp2
    return [test, ((pw - 1) * den) / p / q, p * q, den]


def _hl(eig, q, df_res) -> list:
    """``HL``: the Hotelling-Lawley trace and its F approximation."""
    q = np.float64(q)
    test = np.float64(r_sum(eig))
    p = eig.size
    m = 0.5 * (abs(p - q) - 1)
    n = 0.5 * (df_res - p - 1)
    s = min(p, q)
    tmp1 = 2 * m + s + 1
    tmp2 = 2 * (s * n + 1)
    return [test, (tmp2 * test) / s / s / tmp1, s * tmp1, tmp2]


def _roy(eig, q, df_res) -> list:
    """``Roy``: the largest root and its F upper bound."""
    q = np.float64(q)
    p = eig.size
    test = np.float64(np.max(eig))
    tmp1 = max(p, q)
    tmp2 = df_res - tmp1 + q
    return [test, (tmp2 * test) / tmp1, tmp1, tmp2]


_STAT = {"Pillai": _pillai, "Wilks": _wilks, "Hotelling-Lawley": _hl, "Roy": _roy}


def _sapply_diag(mats: list) -> np.ndarray:
    """``sapply(mats, diag)`` of square matrices of one order ``pp``: the
    diagonals as the columns of a ``pp x length(mats)`` matrix, or a plain
    vector when ``pp`` is 1."""
    cols = [np.diagonal(m) for m in mats]
    if cols[0].size == 1:
        return np.array([float(c[0]) for c in cols])
    return np.column_stack(cols)


def _recycle(a, b, op) -> np.ndarray:
    """R's arithmetic on two vectors, the shorter recycled."""
    n = max(a.size, b.size)
    return op(np.resize(a, n), np.resize(b, n))


def _scaling(sc, D) -> np.ndarray:
    """``tcrossprod(ifelse(sc/D < 1e-6, 1, 1/sc))``: unit scale for a
    response whose residual sum of squares is negligible against ``D``,
    ``1/sc`` otherwise (NA where the ratio is NA)."""
    with np.errstate(all="ignore"):
        ratio = _recycle(sc, D, np.divide)
        out = np.where(ratio < 1e-6, 1.0, np.resize(1.0 / sc, ratio.size))
    out[np.isnan(ratio)] = NA_REAL
    return r_tcrossprod(out.reshape(-1, 1))


def _times(A, scm) -> np.ndarray:
    """R's ``A * scm`` for two matrices: elementwise, R's error when their
    dimensions differ."""
    if A.shape != scm.shape:
        raise ValueError("non-conformable arrays")
    return A * scm


def _rss_qr(E, scm, pp: int, tol: float) -> dict:
    """``qr(E * scm, tol)``, R's error when its rank is below ``pp``."""
    q = r_qr(_times(E, scm), tol)
    if q["rank"] < pp:
        raise ValueError(f"residuals have rank {q['rank']} < {pp}")
    return q


def _pf_upper(x, df1, df2, na) -> np.ndarray:
    """``pf(x, df1, df2, lower.tail = FALSE)`` per row; a row with an NA
    argument (``na``) is NA."""
    out = np.full(np.shape(x), NA_REAL)
    keep = ~na
    if keep.any():
        out[keep] = np.asarray(
            _dist.pf(x[keep], df1[keep], df2[keep], lower_tail=False), dtype=float
        )
    return out


def _spherical_p(stats, na, gg: float, hf: float) -> None:
    """The Spherical test's p-value columns from its F, num Df and den Df:
    uncorrected, then with both df times the Greenhouse-Geisser epsilon,
    then times ``min(1, Huynh-Feldt epsilon)``."""
    hf1 = hf if math.isnan(hf) else min(1.0, hf)
    rows_na = na[:, 0] | na[:, 1] | na[:, 2]
    with np.errstate(all="ignore"):
        for j, e in ((3, None), (4, gg), (5, hf1)):
            d1 = stats[:, 1] if e is None else stats[:, 1] * e
            d2 = stats[:, 2] if e is None else stats[:, 2] * e
            stats[:, j] = _pf_upper(stats[:, 0], d1, d2, rows_na)
            na[:, j] = rows_na


def _multivariate_p(stats, na) -> None:
    """``stats[ok, 5] <- pf(approx F, num Df, den Df, lower.tail =
    FALSE)`` where the F is at least 0 and both df positive."""
    with np.errstate(invalid="ignore"):
        ok = (stats[:, 1] >= 0) & (stats[:, 2] > 0) & (stats[:, 3] > 0)
    ok &= ~(na[:, 1] | na[:, 2] | na[:, 3])
    stats[:, 4] = _pf_upper(stats[:, 1], stats[:, 2], stats[:, 3], ~ok)
    na[:, 4] = ~ok


def _frame(columns: dict) -> pl.DataFrame:
    """The anova data frame from ``name: (values, na)``: NA cells as
    nulls, other NaN kept."""
    return pl.DataFrame(
        {
            k: pl.Series(
                [None if m else float(v) for v, m in zip(vals, na, strict=True)],
                dtype=pl.Float64,
                nan_to_null=False,
            )
            for k, (vals, na) in columns.items()
        }
    )


def _stat_columns(test: str, stats, na) -> dict:
    names = (
        ["F", "num Df", "den Df", "Pr(>F)", "G-G Pr", "H-F Pr"]
        if test == "Spherical"
        else [test, "approx F", "num Df", "den Df", "Pr(>F)"]
    )
    return {nm: (stats[:, j], na[:, j]) for j, nm in enumerate(names)}


def anova_mlm(
    object,
    test=None,
    Sigma=None,
    T=None,
    M=None,
    X=None,
    idata=None,
    tol: float = 1e-7,
) -> Anova:
    """R's ``anova.mlm`` of one fit: each term's sums of squares and
    products (``crossprod`` of its rows of the effects) against the
    residuals', after the contrasts ``T``, with the term and residual df.
    ``test`` (``match.arg`` over Pillai, Wilks, Hotelling-Lawley, Roy and
    Spherical) is the multivariate statistic on the eigenvalues of
    ``qr.coef(qr(E), H)``, both scaled by the residuals' diagonal, with
    its F approximation; or, for Spherical, the univariate F tests with
    the Greenhouse-Geisser and Huynh-Feldt corrections."""
    ssd = SSD(object)
    p = ssd.SSD.shape[1]
    Sigma, T, transformnote = _transform(p, Sigma, T, M, X, idata)
    m0 = object._mlm_models[object._response_names[0]]
    rk = int(m0.rank)
    pp = T.shape[0]
    if rk > 0:
        comp = np.column_stack(
            [
                np.asarray(object._mlm_models[r].effects, dtype=float)[:rk]
                for r in object._response_names
            ]
        )
        asgn = np.asarray(m0.assign)[np.asarray(m0._fit["pivot"]) - 1][:rk]
        nmeffects = ["(Intercept)", *m0._expanded.term_labels]
        tlabels = [nmeffects[a] for a in dict.fromkeys(asgn.tolist())]
        levels = sorted(set(asgn.tolist()))
        ss = [r_crossprod(comp[asgn == a]) for a in levels]
        df = [int(np.count_nonzero(asgn == a)) for a in levels]
    test = match_arg(test, _TESTS)
    if rk <= 0:
        raise ValueError("object 'ss' not found")
    nmodels = len(ss)
    df_res = ssd.df
    stats = np.full((nmodels + 1, 6 if test == "Spherical" else 5), NA_REAL)
    na = np.ones(stats.shape, dtype=bool)
    epsnote: list[str] = []
    with np.errstate(all="ignore"):
        if test == "Spherical":
            gg, hf, sph_sigma = _sphericity(ssd, T, Sigma)
            epsnote = _epsnote(gg, hf)
            Psi = _sandwich(T, Sigma)
            for i in range(nmodels):
                s2 = np.float64(_tr(r_solve(Psi, _sandwich(T, ss[i])))) / pp / df[i]
                stats[i, :3] = np.abs([s2 / sph_sigma, df[i] * pp, df_res * pp])
                na[i, :3] = False
            _spherical_p(stats, na, gg, hf)
        else:
            E = _sandwich(T, ssd.SSD)
            sc = np.sqrt(np.diagonal(E))
            D = np.sqrt(
                _recycle(
                    sc * sc,
                    r_rowsums(_sapply_diag([_sandwich(T, s) for s in ss])),
                    np.add,
                )
            )
            scm = _scaling(sc, D)
            rss_qr = _rss_qr(E, scm, pp, tol)
            for i in range(nmodels):
                H = _times(_sandwich(T, ss[i]), scm)
                eig = _eigen_values(r_qr_coef(rss_qr, H), symmetric=False)
                stats[i, :4] = _STAT[test](eig, df[i], df_res)
                na[i, :4] = False
            _multivariate_p(stats, na)
    columns = {
        "Df": (np.array([*df, df_res], dtype=float), np.zeros(nmodels + 1, bool)),
        **_stat_columns(test, stats, na),
    }
    return Anova(
        _frame(columns),
        [*tlabels, "Residuals"],
        ["Analysis of Variance Table\n", *transformnote, *epsnote],
    )


def anova_mlmlist(
    objects: list,
    test=None,
    Sigma=None,
    T=None,
    M=None,
    X=None,
    idata=None,
    tol: float = 1e-7,
) -> Anova:
    """R's ``anova.mlmlist``: the fits in the order given, each row its
    residual df, the change in df from the row before (``diff``, so
    negative for a larger model) and the generalized variance
    ``det(T %*% (SSD/df) %*% t(T))^(1/pp)``; each later row tests the
    change in SSD against the residuals of the fit with the fewest
    residual df, as :func:`anova_mlm` tests a term (the sign of the df
    change carried into the SSD and the statistic). A fit whose response
    differs from the first's is dropped with R's warning, and one fit
    left is :func:`anova_mlm` of the first with its defaults."""
    from ..models.gmm import gmm
    from .model_selection import _lm_formula, _n_residuals

    object = objects[0]
    p = SSD(object).SSD.shape[1]
    Sigma, T, transformnote = _transform(p, Sigma, T, M, X, idata)
    pp = T.shape[0]
    if any(isinstance(x, gmm) for x in objects):
        raise TypeError("$ operator not defined for this S4 class")
    responses = [deparse(parse(x.formula).lhs) for x in objects]
    same = [r == responses[0] for r in responses]
    if not all(same):
        dropped = [r for r, k in zip(responses, same) if not k]
        objects = [x for x, k in zip(objects, same) if k]
        warnings.warn(
            f"models with response ‘{_deparse_chr(dropped)}’ removed "
            "because response differs from model 1",
            stacklevel=3,
        )
    ns = [
        x._mlm_residual_matrix().size
        if getattr(x, "_is_mlm", False)
        else _n_residuals(x)
        for x in objects
    ]
    if any(k != ns[0] for k in ns):
        raise ValueError("models were not all fitted to the same size of dataset")
    nmodels = len(objects)
    if nmodels == 1:
        return anova_mlm(object)
    resdf = np.array([float(x.df_residuals) for x in objects])
    df = np.concatenate([[NA_REAL], np.diff(resdf)])
    resssd = [SSD(x) for x in objects]
    deltassd = [resssd[i + 1].SSD - resssd[i].SSD for i in range(nmodels - 1)]
    with np.errstate(all="ignore"):
        resdet = np.array(
            [
                _r_pow_scalar(
                    r_det(_sandwich(T, x.SSD / np.float64(x.df))), 1 / np.float64(pp)
                )
                for x in resssd
            ]
        )
    variables = ["\n".join(deparse_lines(_lm_formula(x))) for x in objects]
    idx = r_format_num(np.arange(1, nmodels + 1, dtype=float))
    topnote = "\n".join(f"Model {i}: {v}" for i, v in zip(idx, variables))
    test = match_arg(test, _TESTS)
    bigmodel = int(np.argsort(resdf, kind="stable")[0])
    df_res = resdf[bigmodel]
    stats = np.full((nmodels, 6 if test == "Spherical" else 5), NA_REAL)
    na = np.ones(stats.shape, dtype=bool)
    epsnote: list[str] = []
    with np.errstate(all="ignore"):
        if test == "Spherical":
            gg, hf, sph_sigma = _sphericity(resssd[bigmodel], T, Sigma)
            epsnote = _epsnote(gg, hf)
            Psi = _sandwich(T, Sigma)
            for i in range(1, nmodels):
                s2 = (
                    np.float64(_tr(r_solve(Psi, _sandwich(T, deltassd[i - 1]))))
                    / pp
                    / df[i]
                )
                stats[i, :3] = np.abs([s2 / sph_sigma, df[i] * pp, df_res * pp])
                na[i, :3] = False
            _spherical_p(stats, na, gg, hf)
        else:
            E = _sandwich(T, resssd[bigmodel].SSD)
            sc = np.sqrt(np.diagonal(E))
            diags = _sapply_diag([_sandwich(T, d) for d in deltassd])
            if diags.ndim < 2:
                raise ValueError("dim(X) must have a positive length")
            D = np.sqrt(sc * sc + np.max(np.abs(diags), axis=1))
            scm = _scaling(sc, D)
            rss_qr = _rss_qr(E, scm, pp, tol)
            for i in range(1, nmodels):
                sg = int(df[i] > 0) - int(df[i] < 0)
                H = _times(sg * _sandwich(T, deltassd[i - 1]), scm)
                eig = _eigen_values(r_qr_coef(rss_qr, H), symmetric=False)
                stats[i, :4] = _STAT[test](eig, sg * df[i], df_res)
                na[i, :4] = False
            _multivariate_p(stats, na)
    columns = {
        "Res.Df": (resdf, np.zeros(nmodels, bool)),
        "Df": (df, np.arange(nmodels) == 0),
        "Gen.var.": (resdet, np.zeros(nmodels, bool)),
        **_stat_columns(test, stats, na),
    }
    return Anova(
        _frame(columns),
        [str(i) for i in range(1, nmodels + 1)],
        ["Analysis of Variance Table\n", topnote, *transformnote, *epsnote],
    )


def mauchly_test(object, Sigma=None, T=None, M=None, X=None, idata=None) -> HTest:
    """R's ``mauchly.test`` of an mlm (through :func:`SSD`) or an
    :class:`Ssd`: Mauchly's test that the contrasts ``T`` of the residual
    covariance are proportional to those of ``Sigma`` (the identity). ``T``,
    ``M``, ``X`` and ``idata`` are :func:`anova_mlm`'s. The statistic is
    ``W = det(U) / Tr(U/pp)^pp`` for ``U = solve(Psi, B)``, and the p-value
    the chi-squared approximation with its second-order term."""
    ssd = object if isinstance(object, Ssd) else SSD(object)
    p = ssd.SSD.shape[1]
    Sigma, T, transformnote = _transform(p, Sigma, T, M, X, idata)
    Psi = _sandwich(T, Sigma)
    B = _sandwich(T, ssd.SSD)
    pp = T.shape[0]
    U = r_solve(Psi, B)
    n = ssd.df
    with np.errstate(all="ignore"):
        logW = np.float64(_r_log(r_det(U))) - pp * _r_log(_tr(U / np.float64(pp)))
        rho = 1 - (2 * pp * pp + pp + 2) / np.float64(6 * pp * n)
        npr = n * pp * rho
        w2 = (
            (pp + 2.0)
            * (pp - 1.0)
            * (pp - 2.0)
            * (2 * _r_pow_scalar(float(pp), 3.0) + 6 * pp * pp + 3 * p + 2)
            / (288 * (npr * npr))
        )
        z = -n * rho * logW
        f = pp * (pp + 1.0) / 2 - 1
        Pr1 = float(_dist.pchisq(z, f, lower_tail=False))
        Pr2 = float(_dist.pchisq(z, f + 4, lower_tail=False))
        pval = Pr1 + w2 * (Pr2 - Pr1)
    try:
        W = math.exp(float(logW))
    except OverflowError:
        W = math.inf
    return HTest(
        method=["Mauchly's test of sphericity", *transformnote],
        statistic={"W": W},
        p_value=float(pval),
        alternative=None,
        data_name=" ".join(f"SSD matrix from {ln}" for ln in ssd.call),
    )

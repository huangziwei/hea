"""R's ``stats/R/add.R``: ``add1`` and ``drop1`` for lm and glm fits,
``extractAIC``, ``step``, and the scope rules ``add.scope``,
``drop.scope`` and ``factor.scope``.

``add1``/``drop1`` refit on column subsets of the model matrix (``lm.fit``
/ ``lm.wfit`` / ``glm.fit``), never through a new formula, and return R's
``anova`` table; ``step`` walks the AIC of ``extractAIC`` through them,
refitting the chosen model from its updated formula."""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl

from .._rformat import _MISSING, NA_REAL, r_format_num
from .._rpow import r_pmax
from .._rsum import r_sum
from ..formula import (
    Formula,
    _contains_dot,
    _expand_dot,
    _response_names,
    deparse,
    deparse_lines,
    expand,
    parse,
    prepare_design,
)
from ..models.gam import gam
from ..models.glm import glm
from ..models.lm import _lm_fit, _model_frame_keep_mask, lm
from . import distributions as _dist
from ._anova import Anova, _r_frame
from ._shared import match_arg
from .formula_helpers import _deparse_formula, update_formula
from .glm_fit import glm_fit
from .model_generics import nobs

_DBL_EPSILON = 2.220446049250313e-16


def _model_formula(m) -> Formula:
    """``formula(x)``: the model formula with ``.`` expanded over the data's
    columns."""
    f = parse(m.formula)
    if _contains_dot(f.rhs):
        f = Formula(
            lhs=f.lhs,
            rhs=_expand_dot(f.rhs, list(m.data.columns), _response_names(f.lhs)),
        )
    return f


def _updated(m, new) -> Formula:
    """``update.formula(m, new)``: ``new`` a formula string (one without
    ``~`` is a right-hand side)."""
    s = new if "~" in new else "~ " + new
    return parse(update_formula(_model_formula(m), s))


def _factors(f: Formula) -> list:
    """The columns of ``attr(terms(f), "factors")``: each term's label and
    its set of variables, in R's term order."""
    return [(t.label, t._key) for t in expand(f).terms]


def _model_factors(m) -> list:
    return [(t.label, t._key) for t in m._expanded.terms]


def _sorted_label(label: str) -> str:
    """``paste(sort(strsplit(label, ":")[[1]]), collapse = ":")``."""
    return ":".join(sorted(label.split(":")))


def _r_log(x) -> np.ndarray:
    """R's ``log`` of a double vector: libm ``log``, ``-Inf`` at 0, NaN below,
    a NaN (or NA) passed through."""
    out = []
    for v in np.asarray(x, dtype=float).ravel().tolist():
        if v > 0:
            out.append(math.log(v))
        elif v == 0:
            out.append(-math.inf)
        else:
            out.append(v if math.isnan(v) else math.nan)
    return np.array(out)


def _sq(x: str) -> str:
    return f"‘{x}’"


def _lgl_subset_chr(x: list, keep: list) -> list:
    """R's ``x[keep]`` for a character ``x`` and a logical ``keep``,
    recycled, with ``"NA"`` where it selects past the end of ``x``."""
    n = max(len(x), len(keep))
    if not keep:
        return []
    k = [keep[i % len(keep)] for i in range(n)]
    return [x[i] if i < len(x) else "NA" for i in range(n) if k[i]]


def _factor_scope(factor: list, drop=None, add=None) -> dict:
    """``factor.scope(factor, list(drop = drop, add = add))``. ``factor``
    and the scopes are factor-matrix columns (``_factors``); ``None`` is
    R's ``NULL`` and ``[]`` an empty scope. A term can be dropped when no
    other remaining term holds all its variables, added when no other
    candidate term's variables are all among its own."""
    if factor and drop is not None:
        nmdrop = [c[0] for c in drop]
        facs = list(factor)
        if drop:
            nmfac = [c[0] for c in factor]
            nmfac0 = [_sorted_label(x) for x in nmfac]
            nmdrop0 = [_sorted_label(x) for x in nmdrop]
            where = [nmfac0.index(x) + 1 if x in nmfac0 else 0 for x in nmdrop0]
            if any(w == 0 for w in where):
                bad = [nmdrop[i] for i, w in enumerate(where) if w == 0]
                word = "term" if len(bad) == 1 else "terms"
                raise ValueError(
                    f"lower scope has {word} {', '.join(_sq(b) for b in bad)} "
                    "not included in model"
                )
            facs = [c for j, c in enumerate(factor) if j + 1 not in where]
            nmdrop = [x for j, x in enumerate(nmfac) if j + 1 not in where]
        else:
            nmdrop = [c[0] for c in factor]
        if len(facs) > 1:
            f = [[len(a[1] & b[1]) for b in facs] for a in facs]
            keep = [
                max(f[i][j] for j in range(len(facs)) if j != i) != f[i][i]
                for i in range(len(facs))
            ]
            nmdrop = [x for x, kp in zip(nmdrop, keep) if kp]
    else:
        nmdrop = []
    if not add:
        nmadd = []
    else:
        nmadd = [c[0] for c in add]
        addc = list(add)
        if factor:
            nmfac0 = [_sorted_label(c[0]) for c in factor]
            nmadd0 = [_sorted_label(x) for x in nmadd]
            where = [nmadd0.index(x) + 1 if x in nmadd0 else 0 for x in nmfac0]
            if any(w == 0 for w in where):
                nbad = sum(w == 0 for w in where)
                bad = _lgl_subset_chr(nmdrop, [w == 0 for w in where])
                word = "term" if nbad == 1 else "terms"
                raise ValueError(
                    f"upper scope has {word} {', '.join(_sq(b) for b in bad)} "
                    "not included in model"
                )
            nmadd = [x for j, x in enumerate(nmadd) if j + 1 not in where]
            addc = [c for j, c in enumerate(addc) if j + 1 not in where]
        if len(addc) > 1:
            keep = [True] * len(addc)
            f = [[len(a[1] & b[1]) for b in addc] for a in addc]
            for i in range(len(addc)):
                for j in range(len(addc)):
                    if j != i:
                        keep[j] = keep[j] and f[i][j] < f[i][i]
            nmadd = [x for x, kp in zip(nmadd, keep) if kp]
    return {"drop": nmdrop, "add": nmadd}


def _add_scope(factor1: list, factor2: list) -> list[str]:
    """``add.scope(terms1, terms2)``."""
    return _factor_scope(factor1, add=factor2)["add"]


def _drop_scope(factor1: list, factor2=_MISSING) -> list[str]:
    """``drop.scope(terms1, terms2)``."""
    return _factor_scope(factor1, drop=[] if factor2 is _MISSING else factor2)["drop"]


def _safe_pchisq(q, df) -> np.ndarray:
    """``safe_pchisq(q, df, lower.tail = FALSE)``: NA where ``df <= 0``."""
    df = np.asarray(df, dtype=float).copy()
    df[df <= 0] = NA_REAL
    return np.asarray(_dist.pchisq(q, df, lower_tail=False), dtype=float)


def _safe_pf(q, df1, df2) -> np.ndarray:
    """``safe_pf(q, df1, df2, lower.tail = FALSE)``: NA where ``df1 <= 0``."""
    df1 = np.asarray(df1, dtype=float).copy()
    df1[df1 <= 0] = NA_REAL
    return np.asarray(_dist.pf(q, df1, df2, lower_tail=False), dtype=float)


def _check_exact(object) -> None:
    """``check_exact``: warn when the residual sum of squares is below
    ``1e-10`` of the fitted values'."""
    w = object.weights
    fv = np.asarray(object._fit["fitted"], dtype=float)
    r = np.asarray(object._residuals_arr, dtype=float)
    if w is None:
        mss = r_sum(fv * fv)
        rss = r_sum(r * r)
    else:
        mss = r_sum(w * (fv * fv))
        rss = r_sum(w * (r * r))
    if rss < 1e-10 * mss:
        warnings.warn(
            "attempting model selection on an essentially perfect fit is nonsense",
            stacklevel=4,
        )


def _lm_wfit(x, y, w, offset) -> dict:
    """``lm.fit(x, y, offset)`` (``w`` None) or ``lm.wfit(x, y, w,
    offset)``: for an ``x`` without columns ``lm.fit`` returns ``y`` with
    the offset still in it, and ``lm.wfit`` ``y - offset`` on the rows of
    nonzero weight, as it does when every weight is zero; otherwise
    :func:`hea.models.lm._lm_fit`. ``weights`` is the fit's own."""
    n, p = x.shape
    if n == 0:
        raise ValueError("0 (non-NA) cases")
    if w is None:
        if p == 0:
            return {"residuals": np.asarray(y, dtype=float), "rank": 0, "weights": None}
        z = _lm_fit(x, y, None, offset)
        return {"residuals": z["residuals"], "rank": z["rank"], "weights": None}
    w = np.asarray(w, dtype=float)
    yy = np.asarray(y, dtype=float) if offset is None else y - offset
    ok = w != 0
    if p == 0 or not ok.any():
        if ok.all():
            return {"residuals": yy, "rank": 0, "weights": w}
        return {"residuals": yy[ok], "rank": 0, "weights": w[ok]}
    z = _lm_fit(x, y, w, offset)
    return {"residuals": z["residuals"], "rank": z["rank"], "weights": w}


def _deviance_lm(z: dict) -> float:
    """``deviance.lm`` of an ``lm.fit``/``lm.wfit`` result."""
    r = np.asarray(z["residuals"], dtype=float)
    res = r if z["weights"] is None else r * np.sqrt(z["weights"])
    return r_sum(res * res)


def _extract_aic(fit, scale: float = 0.0, k: float = 2.0) -> tuple[float, float]:
    """``extractAIC``: ``extractAIC.lm`` (``n log(RSS/n)``, or ``RSS/scale -
    n``, plus ``k`` per residual-df-unaccounted case; an mlm's ``n`` counts
    every residual and its ``RSS`` sums over every response) or
    ``extractAIC.glm``, which a gam and a bam take too (the fit's ``aic``
    with the penalty ``k``)."""
    if isinstance(fit, glm):
        n = len(fit._fit["residuals"])
        edf = n - fit.df_residual
        return float(edf), float(fit.aic + (k - 2) * edf)
    if isinstance(fit, gam):  # extractAIC.glm on mgcv's residuals and aic
        # gam.fit5 (a general family) returns no residuals: n is 0
        n = 0 if getattr(fit, "_fit5", None) is not None else len(fit.prior_weights)
        edf = n - fit.df_residuals
        return float(edf), float(fit._mgcv_aic + (k - 2) * edf)
    if getattr(fit, "_is_mlm", False):
        # length(fit$residuals) and deviance.lm, both over every response
        n = fit._mlm_residual_matrix().size
        edf = n - fit.df_residuals
        dres = fit._mlm_residuals("deviance").ravel(order="F")
        dres = dres[~np.isnan(dres)]
        rss = r_sum(dres * dres)
        dev = rss / scale - n if scale > 0 else n * float(_r_log([rss / n])[0])
        return float(edf), dev + k * edf
    n = len(fit._residuals_arr)
    edf = n - fit.df_residuals
    rss = fit._deviance()
    dev = rss / scale - n if scale > 0 else n * float(_r_log([rss / n])[0])
    return float(edf), dev + k * edf


def _scale_line(scale: float) -> list[str]:
    return [f"\nscale:  {r_format_num([float(scale)])[0]} \n"] if scale > 0 else []


def _scope_labels(m, scope) -> list[str]:
    """A ``drop1`` scope given as a formula: its term labels after
    ``update.formula``; a list is R's character vector."""
    if isinstance(scope, (list, tuple)):
        return list(scope)
    return expand(_updated(m, scope)).term_labels


def _drop1_lm(
    object: lm, scope=_MISSING, scale=0.0, all_cols=True, test="none", k=2.0
) -> Anova:
    """R's ``drop1.lm``."""
    _check_exact(object)
    x = object._model_matrix()
    offset = object._offset if object._has_offset else None
    wt = object.weights
    n = x.shape[0]
    asgn = np.asarray(object.assign)
    tl = object._expanded.term_labels
    if scope is _MISSING:
        scope = _drop_scope(_model_factors(object))
    else:
        scope = _scope_labels(object, scope)
        if not all(s in tl for s in scope):
            raise ValueError("scope is not a subset of term labels")
    ndrop = [tl.index(s) + 1 for s in scope]
    ns = len(scope)
    chisq = object._deviance()
    dfs = np.zeros(ns)
    RSS = np.zeros(ns)
    y = object._residuals_arr + object._fit["fitted"]
    coef = np.asarray(object._fit["coefficients"], dtype=float)
    na_coef = [j for j in range(coef.size) if not math.isnan(coef[j])]
    for i in range(ns):
        ii = [j for j in range(asgn.size) if asgn[j] == ndrop[i]]
        base = range(x.shape[1]) if all_cols else na_coef
        jj = [j for j in base if j not in ii]
        z = _lm_wfit(x[:, jj], y, wt, offset)
        dfs[i] = z["rank"]
        RSS[i] = _deviance_lm(z)
    rows = ["<none>", *scope]
    dfs = np.r_[float(object.rank), dfs]
    RSS = np.r_[chisq, RSS]
    if scale > 0:
        aic = RSS / scale - n + k * dfs
    else:
        aic = n * _r_log(RSS / n) + k * dfs
    dfs = dfs[0] - dfs
    dfs[0] = NA_REAL
    sos = np.r_[NA_REAL, RSS[1:] - RSS[0]]
    cols = {
        "Df": dfs,
        "Sum of Sq": sos,
        "RSS": RSS,
        ("Cp" if scale > 0 else "AIC"): aic,
    }
    test = match_arg(test, ("none", "Chisq", "F"))
    if test == "Chisq":
        if scale == 0:
            dev = n * _r_log(RSS / n)
            dev = dev - dev[0]
            dev[0] = NA_REAL
        else:
            dev = sos / scale
        nas = ~np.isnan(dfs)
        dev[nas] = _safe_pchisq(dev[nas], dfs[nas])
        cols["Pr(>Chi)"] = dev
    elif test == "F":
        rdf = object.df_residuals
        rms = RSS[0] / rdf
        with np.errstate(divide="ignore", invalid="ignore"):
            Fs = (sos / dfs) / rms
        Fs[dfs < 1e-4] = NA_REAL
        P = Fs.copy()
        nas = ~np.isnan(Fs)
        P[nas] = _safe_pf(Fs[nas], dfs[nas], rdf)
        cols["F value"] = Fs
        cols["Pr(>F)"] = P
    head = [
        "Single term deletions",
        "\nModel:",
        *deparse_lines(_model_formula(object)),
        *_scale_line(scale),
    ]
    return Anova(_r_frame(cols), rows, head)


def _combined(object, new_form: Formula):
    """``model.frame``/``model.matrix`` of ``add1``'s combined formula over
    the fit's rows: the design, its ``assign`` and term labels, and the
    rows it keeps (``add1`` warns when that loses rows)."""
    lhs = (
        "`_hea_cbind_p`"
        if isinstance(object, glm) and object._binom_n is not None
        else deparse(new_form.lhs)
    )
    f_c = f"{lhs} ~ {deparse(new_form.rhs)}"
    data = object._design_data
    keep = _model_frame_keep_mask(f_c, data)
    kw = {"contrasts": object.contrasts} if isinstance(object, lm) else {}
    d = prepare_design(f_c, data, **kw)
    x = d.X_values if d.X_values is not None else d.X.to_numpy()
    x = np.asarray(x, dtype=np.float64)
    oldn = int(data.height)
    newn = int(keep.sum())
    if newn < oldn:
        rows = "row" if newn == 1 else "rows"
        warnings.warn(
            f"using the {newn}/{oldn} {rows} from a combined fit", stacklevel=4
        )
    return x, np.asarray(d.param_assign), d.expanded.term_labels, keep


def _add1_cols(object, Terms, asgn, scope):
    """``add1``'s column sets: the fit's own terms' columns (and the
    intercept), then those plus each scope term's."""
    oTerms = object._expanded.term_labels
    opos = {Terms.index(t) + 1 for t in oTerms if t in Terms}
    ousex = np.array([a in opos for a in asgn.tolist()], dtype=bool)
    if object._expanded.intercept and ousex.size:
        ousex[0] = True
    sTerms = [_sorted_label(t) for t in Terms]
    usex = []
    for tt in scope:
        stt = _sorted_label(tt)
        pos = sTerms.index(stt) + 1 if stt in sTerms else -1
        usex.append(np.array([a == pos for a in asgn.tolist()], dtype=bool) | ousex)
    return ousex, usex


def _add_scope_of(object, scope) -> list[str]:
    if scope is None:
        raise ValueError("no terms in scope")
    if isinstance(scope, (list, tuple)):
        return list(scope)
    return _add_scope(_model_factors(object), _factors(_updated(object, scope)))


def _add1_lm(object: lm, scope, scale=0.0, test="none", k=2.0) -> Anova:
    """R's ``add1.lm``."""
    _check_exact(object)
    scope = _add_scope_of(object, scope)
    if not scope:
        raise ValueError("no terms in scope for adding to object")
    ns = len(scope)
    dfs = np.zeros(ns + 1)
    RSS = np.zeros(ns + 1)
    new_form = _updated(object, "~ . +" + "+".join(scope))
    x, asgn, Terms, keep = _combined(object, new_form)
    y = np.asarray(object.y.to_numpy(), dtype=float)[keep]
    wt = None if object.weights is None else np.asarray(object.weights)[keep]
    offset = object._offset[keep] if object._has_offset else None
    n = x.shape[0]
    ousex, usex = _add1_cols(object, Terms, asgn, scope)
    z = _lm_wfit(x[:, ousex], y, wt, offset)
    dfs[0] = z["rank"]
    RSS[0] = _deviance_lm(z)
    for i, cols_i in enumerate(usex, start=1):
        z = _lm_wfit(x[:, cols_i], y, wt, offset)
        dfs[i] = z["rank"]
        RSS[i] = _deviance_lm(z)
    if scale > 0:
        aic = RSS / scale - n + k * dfs
    else:
        aic = n * _r_log(RSS / n) + k * dfs
    dfs = dfs - dfs[0]
    dfs[0] = NA_REAL
    sos = np.r_[NA_REAL, RSS[0] - RSS[1:]]
    cols = {
        "Df": dfs,
        "Sum of Sq": sos,
        "RSS": RSS,
        ("Cp" if scale > 0 else "AIC"): aic,
    }
    test = match_arg(test, ("none", "Chisq", "F"))
    if test == "Chisq":
        if scale == 0:
            dev = n * _r_log(RSS / n)
            dev = dev[0] - dev
            dev[0] = NA_REAL
        else:
            dev = sos / scale
        nas = ~np.isnan(dfs)
        dev[nas] = _safe_pchisq(dev[nas], dfs[nas])
        cols["Pr(>Chi)"] = dev
    elif test == "F":
        rdf = object.df_residuals
        with np.errstate(divide="ignore", invalid="ignore"):
            rms = (RSS[0] - sos) / (rdf - dfs)
            Fs = (sos / dfs) / rms
        Fs[dfs < _DBL_EPSILON] = NA_REAL
        P = Fs.copy()
        nas = ~np.isnan(Fs)
        P[nas] = _safe_pf(Fs[nas], dfs[nas], rdf - dfs[nas])
        cols["F value"] = Fs
        cols["Pr(>F)"] = P
    head = [
        "Single term additions",
        "\nModel:",
        *deparse_lines(_model_formula(object)),
        *_scale_line(scale),
    ]
    return Anova(_r_frame(cols), ["<none>", *scope], head)


def _glm_fit(object: glm, x, y, wt, offset, family=None) -> dict:
    """``glm.fit(x, y, wt, offset = offset, family = object$family,
    control = object$control)``; with ``family`` given, that family and
    the default control."""
    ctl = object._control if family is None else {"epsilon": 1e-8, "maxit": 25}
    return glm_fit(
        x,
        y,
        family=object.family if family is None else family,
        weights=wt,
        offset=offset,
        epsilon=ctl["epsilon"],
        maxit=ctl["maxit"],
    )


def _glm_tests(object: glm, cols, dev, dfs, loglik, score, dispersion, test, dropping):
    """The test columns ``drop1.glm``/``add1.glm`` append."""
    fam = object.family.name
    if test == "LRT":
        d = r_pmax(0.0, loglik - loglik[0] if dropping else loglik[0] - loglik)
        d[0] = NA_REAL
        nas = ~np.isnan(d)
        cols["LRT" if dispersion == 1 else "scaled dev."] = d.copy()
        d[nas] = _safe_pchisq(d[nas], cols["Df"][nas])
        cols["Pr(>Chi)"] = d
    elif test == "Rao":
        d = r_pmax(0.0, score)
        d[0] = NA_REAL
        nas = ~np.isnan(d)
        d = d / dispersion
        cols["Rao score" if dispersion == 1 else "scaled Rao sc."] = d.copy()
        d[nas] = _safe_pchisq(d[nas], cols["Df"][nas])
        cols["Pr(>Chi)"] = d
    elif test == "F":
        if fam in ("binomial", "poisson"):
            q = f"'quasi{fam}'" if dropping else f"quasi{fam}"
            warnings.warn(f"F test assumes {q} family", stacklevel=4)
        rdf = object.df_residual
        if dropping:
            rms = dev[0] / rdf
            d = r_pmax(0.0, dev - dev[0])
            with np.errstate(divide="ignore", invalid="ignore"):
                Fs = (d / dfs) / rms
            Fs[dfs < 1e-4] = NA_REAL
            P = Fs.copy()
            nas = ~np.isnan(Fs)
            P[nas] = _safe_pf(Fs[nas], dfs[nas], rdf)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = r_pmax(0.0, (dev[0] - dev) / dfs)
                Fs = diff / (dev / (rdf - dfs))
            Fs[dfs < _DBL_EPSILON] = NA_REAL
            P = Fs.copy()
            nas = ~np.isnan(Fs)
            P[nas] = _safe_pf(Fs[nas], dfs[nas], rdf - dfs[nas])
        cols["F value"] = Fs
        cols["Pr(>F)"] = P


def _glm_dispersion(object: glm, scale) -> float:
    """``summary(object, dispersion = NULL)$dispersion``, or ``scale`` when
    positive."""
    return object._summary_dispersion() if scale == 0 else scale


def _glm_loglik(object: glm, dev, n, scale, dispersion):
    """``drop1.glm``/``add1.glm``'s ``loglik``: ``n log(dev/n)`` (or
    ``dev/scale - n``) for the gaussian family, ``dev/dispersion``
    otherwise."""
    if object.family.name == "gaussian":
        return dev / scale - n if scale > 0 else n * _r_log(dev / n)
    return dev / dispersion


def _drop1_glm(object: glm, scope=_MISSING, scale=0.0, test="none", k=2.0) -> Anova:
    """R's ``drop1.glm``."""
    test = match_arg(test, ("none", "Rao", "LRT", "Chisq", "F"))
    if test == "Chisq":
        test = "LRT"
    x = np.asarray(object._X, dtype=float)
    n = x.shape[0]
    asgn = np.asarray(object.assign)
    tl = object._expanded.term_labels
    if scope is _MISSING:
        scope = _drop_scope(_model_factors(object))
    else:
        scope = _scope_labels(object, scope)
        if not all(s in tl for s in scope):
            raise ValueError("scope is not a subset of term labels")
    ndrop = [tl.index(s) + 1 for s in scope]
    ns = len(scope)
    chisq = object.deviance
    dfs = np.zeros(ns)
    dev = np.zeros(ns)
    score = np.zeros(ns)
    y = object._y_numeric
    wt = object._prior_w
    for i in range(ns):
        ii = [j for j in range(asgn.size) if asgn[j] == ndrop[i]]
        jj = [j for j in range(x.shape[1]) if j not in ii]
        z = _glm_fit(object, x[:, jj], y, wt, object._offset)
        dfs[i] = z["rank"]
        dev[i] = z["deviance"]
        if test == "Rao":
            from ..family import Gaussian

            zz = glm_fit(x, z["residuals"], family=Gaussian(), weights=z["weights"])
            score[i] = zz["null_deviance"] - zz["deviance"]
    rows = ["<none>", *scope]
    dfs = np.r_[float(object.rank), dfs]
    dev = np.r_[chisq, dev]
    score = np.r_[NA_REAL, score] if test == "Rao" else score
    dispersion = _glm_dispersion(object, scale)
    loglik = _glm_loglik(object, dev, n, scale, dispersion)
    aic = loglik + k * dfs
    dfs = dfs[0] - dfs
    dfs[0] = NA_REAL
    aic = aic + (_extract_aic(object, k=k)[1] - aic[0])
    cols = {"Df": dfs, "Deviance": dev, "AIC": aic}
    if np.isnan(aic).all():
        del cols["AIC"]
    _glm_tests(object, cols, dev, dfs, loglik, score, dispersion, test, dropping=True)
    head = [
        "Single term deletions",
        "\nModel:",
        *deparse_lines(_model_formula(object)),
        *_scale_line(scale),
    ]
    return Anova(_r_frame(cols), rows, head)


def _add1_glm(object: glm, scope, scale=0.0, test="none", k=2.0) -> Anova:
    """R's ``add1.glm``."""
    test = match_arg(test, ("none", "Rao", "LRT", "Chisq", "F"))
    if test == "Chisq":
        test = "LRT"
    scope = _add_scope_of(object, scope)
    if not scope:
        raise ValueError("no terms in scope for adding to object")
    ns = len(scope)
    dfs = np.zeros(ns + 1)
    dev = np.zeros(ns + 1)
    score = np.zeros(ns + 1)
    new_form = _updated(object, "~ . +" + "+".join(scope))
    x, asgn, Terms, keep = _combined(object, new_form)
    y = object._y_numeric[keep]
    wt = object._prior_w[keep]
    offset = object._offset[keep]
    n = x.shape[0]
    ousex, usex = _add1_cols(object, Terms, asgn, scope)
    z = _glm_fit(object, x[:, ousex], y, wt, offset)
    dfs[0] = z["rank"]
    dev[0] = z["deviance"]
    r = z["residuals"]
    w = z["weights"]
    for i, cols_i in enumerate(usex, start=1):
        z = _glm_fit(object, x[:, cols_i], y, wt, offset)
        dfs[i] = z["rank"]
        dev[i] = z["deviance"]
        if test == "Rao":
            from ..family import Gaussian

            zz = glm_fit(x[:, cols_i], r, family=Gaussian(), weights=w, offset=offset)
            score[i] = zz["null_deviance"] - zz["deviance"]
    dispersion = _glm_dispersion(object, scale)
    loglik = _glm_loglik(object, dev, n, scale, dispersion)
    aic = loglik + k * dfs
    aic = aic + (_extract_aic(object, k=k)[1] - aic[0])
    dfs = dfs - dfs[0]
    dfs[0] = NA_REAL
    cols = {"Df": dfs, "Deviance": dev, "AIC": aic}
    if np.isnan(aic).all():
        del cols["AIC"]
    _glm_tests(object, cols, dev, dfs, loglik, score, dispersion, test, dropping=False)
    head = [
        "Single term additions",
        "\nModel:",
        *deparse_lines(_model_formula(object)),
        *_scale_line(scale),
    ]
    return Anova(_r_frame(cols), ["<none>", *scope], head)


def drop1(object, scope=_MISSING, scale=0.0, test=None, k=2.0, all_cols=True):
    """``drop1`` for an lm or glm fit (R's ``drop1.lm`` / ``drop1.glm``)."""
    test = "none" if test is None else test
    if isinstance(object, glm):
        return _drop1_glm(object, scope, scale=scale, test=test, k=k)
    if getattr(object, "_is_mlm", False):
        raise ValueError("no 'drop1' method for \"mlm\" models")
    return _drop1_lm(object, scope, scale=scale, all_cols=all_cols, test=test, k=k)


def add1(object, scope, scale=0.0, test=None, k=2.0):
    """``add1`` for an lm or glm fit (R's ``add1.lm`` / ``add1.glm``)."""
    test = "none" if test is None else test
    if isinstance(object, glm):
        return _add1_glm(object, scope, scale=scale, test=test, k=k)
    if getattr(object, "_is_mlm", False):
        raise ValueError("no 'add1' method implemented for \"mlm\" models")
    return _add1_lm(object, scope, scale=scale, test=test, k=k)


def _refit(fit, formula: Formula):
    """``update(fit, ~ . <change>)``: the fit's call evaluated again with
    ``formula``."""
    return type(fit)(_deparse_formula(formula), **fit._call)


def _deviance(fit) -> float:
    return float(fit.deviance) if isinstance(fit, glm) else float(fit._deviance())


def _re_arrange(keep: list) -> np.ndarray:
    """``re.arrange``: ``keep``'s results for the models of the path as the
    columns of an array with as many rows as the first result has
    elements (a dict's values, in order), the data recycled to fill it."""
    cols = [
        list(k.values()) if isinstance(k, dict) else np.ravel(np.asarray(k)).tolist()
        for k in keep
    ]
    nr, nc = len(cols[0]), len(cols)
    flat = [v for c in cols for v in c]
    if flat:
        flat = [flat[i % len(flat)] for i in range(nr * nc)]
    return np.array(flat).reshape(nc, nr).T


def _cut_string(lines: list[str]) -> str:
    return "".join([lines[0], *("\n" + s for s in lines[1:])])


def step(
    object,
    scope=_MISSING,
    scale=0.0,
    direction=_MISSING,
    trace=1,
    keep=None,
    steps=1000,
    k=2.0,
):
    """R's ``step``: from ``object``, repeatedly take the ``drop1``/``add1``
    move with the lowest ``extractAIC`` until none improves it. ``scope`` is
    a formula for the upper model or a dict with ``lower``/``upper``; with
    no scope only drops are tried unless ``direction`` is given. Returns
    the final fit with ``anova``, the path's table (and ``keep``'s
    results, if given)."""
    md = direction is _MISSING
    direction = match_arg(None if md else direction, ("both", "backward", "forward"))
    backward = direction in ("both", "backward")
    forward = direction in ("both", "forward")
    if scope is _MISSING:
        fdrop: list | None = []
        fadd = _model_factors(object)
        if md:
            forward = False
    elif isinstance(scope, dict):
        lower = scope.get("lower")
        upper = scope.get("upper")
        fdrop = [] if lower is None else _factors(_updated(object, lower))
        fadd = None if upper is None else _factors(_updated(object, upper))
    else:
        fadd = None if scope is None else _factors(_updated(object, scope))
        fdrop = []
    models = []
    keep_list = []
    n = nobs(object)
    fit = object
    edf, bAIC = _extract_aic(fit, scale, k=k)
    if math.isnan(bAIC):
        raise ValueError("AIC is not defined for this model, so 'step' cannot proceed")
    if bAIC == -math.inf:
        raise ValueError("AIC is -infinity for this model, so 'step' cannot proceed")
    if trace:
        print(
            f"Start:  AIC={r_format_num(_dist_round([bAIC]))[0]}\n"
            f"{_cut_string(deparse_lines(_model_formula(fit)))}\n"
        )
    models.append(
        {"deviance": _deviance(fit), "df.resid": n - edf, "change": "", "AIC": bAIC}
    )
    if keep is not None:
        keep_list.append(keep(fit, bAIC))
    using_cp = False
    while steps > 0:
        steps -= 1
        aic_cur = bAIC
        sc = _factor_scope(_model_factors(fit), drop=fdrop, add=fadd)
        aod = None
        change = None
        if backward and sc["drop"]:
            aod = drop1(fit, sc["drop"], scale=scale, k=k)
            aod.row_names = [aod.row_names[0], *("- " + r for r in aod.row_names[1:])]
            df = aod.table["Df"].to_numpy()
            zdf = (df == 0) & ~np.isnan(df)
            if zdf.any():
                change = [r for r, z in zip(aod.row_names, zdf) if z][-1]
        if change is None:
            if forward and sc["add"]:
                aodf = add1(fit, sc["add"], scale=scale, k=k)
                aodf.row_names = [
                    aodf.row_names[0],
                    *("+ " + r for r in aodf.row_names[1:]),
                ]
                if aod is None:
                    aod = aodf
                else:
                    aod = Anova(
                        pl.concat([aod.table, aodf.table.slice(1)]),
                        aod.row_names + aodf.row_names[1:],
                        [],
                    )
            if aod is None:
                break
            aod.heading = []
            df = aod.table["Df"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            nz = (df != 0) | np.isnan(df)
            aod = Anova(
                aod.table.filter(pl.Series(nz)),
                [r for r, z in zip(aod.row_names, nz) if z],
                [],
            )
            if aod.table.width == 0:
                break
            nc = "Cp" if "Cp" in aod.table.columns else "AIC"
            vals = aod.table[nc].cast(pl.Float64).fill_null(np.nan).to_numpy()
            o = np.argsort(vals, kind="stable")
            if trace:
                print(
                    repr(
                        Anova(
                            aod.table[o.tolist()],
                            [aod.row_names[i] for i in o],
                            [],
                        )
                    )
                )
            if o[0] == 0:
                break
            change = aod.row_names[o[0]]
        using_cp = "Cp" in aod.table.columns
        fit = _refit(fit, _updated(fit, "~ . " + change))
        nnew = nobs(fit)
        if nnew != n:
            raise ValueError(
                "number of rows in use has changed: remove missing values?"
            )
        edf, bAIC = _extract_aic(fit, scale, k=k)
        if trace:
            print(
                f"\nStep:  AIC={r_format_num(_dist_round([bAIC]))[0]}\n"
                f"{_cut_string(deparse_lines(_model_formula(fit)))}\n"
            )
        if bAIC >= aic_cur + 1e-7:
            break
        models.append(
            {
                "deviance": _deviance(fit),
                "df.resid": n - edf,
                "change": change,
                "AIC": bAIC,
            }
        )
        if keep is not None:
            keep_list.append(keep(fit, bAIC))
    if keep is not None:
        fit.keep = _re_arrange(keep_list)
    rd = np.array([m["deviance"] for m in models])
    rdf = np.array([m["df.resid"] for m in models], dtype=float)
    fit.anova = pl.DataFrame(
        {
            "Step": [m["change"] for m in models],
            "Df": pl.Series([None, *np.diff(rdf).tolist()], dtype=pl.Float64),
            "Deviance": pl.Series(
                [None, *np.abs(np.diff(rd)).tolist()], dtype=pl.Float64
            ),
            "Resid. Df": rdf,
            "Resid. Dev": rd,
            ("Cp" if using_cp else "AIC"): [m["AIC"] for m in models],
        }
    )
    return fit


def _dist_round(x) -> np.ndarray:
    """``round(x, 2)``."""
    from .nmath import fround_vec

    return fround_vec(np.asarray(x, dtype=float), 2)

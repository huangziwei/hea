"""R's model-comparison verbs: ``anova``, ``add1`` / ``drop1`` / ``step``.

``anova`` dispatches on its first argument's class, as R's generic does:
``_anova_lm`` / ``_anova_lmlist`` (R's ``anova.lm`` / ``anova.lmlist``),
``_anova_glm`` / ``_anova_glmlist`` (R's ``anova.glm`` /
``anova.glmlist``), ``_anova_gam_single`` / ``_anova_gamlist`` (mgcv's
``anova.gam``, the second through ``anova.glmlist``), ``_anova_merMod``
(lme4's ``anova.merMod``) and ``_anova_loess`` (R's ``anova.loess``). Each returns an :class:`Anova` that prints
through ``print.anova``, except mgcv's one-fit form, an
:class:`AnovaGam` printed as ``print.anova.gam`` prints.

``add1`` / ``drop1`` / ``step`` for lm and glm fits are R's ``add.R``,
ported in :mod:`hea.R.add`.
"""

from __future__ import annotations

import inspect
import math
import re
import warnings

import numpy as np
import polars as pl

from .._rformat import _MISSING, NA_REAL, r_format_num
from .._rlinalg import r_matprod
from .._rmessage import message as _message
from .._rpow import r_pmax
from .._rsum import r_sum
from ..family import Gaussian
from ..formula import (
    BinOp,
    Call,
    Formula,
    Name,
    Paren,
    UnaryOp,
    _contains_dot,
    _expand_dot,
    _response_names,
    deparse,
    deparse_lines,
    expand,
    parse,
)
from ..models.gam import gam
from ..models.glm import glm
from ..models.gmm import gmm
from ..models.lm import lm
from ..models.loess import loess
from ..utils import (
    format_df,
    significance_code,
)
from . import add as _add
from . import distributions as _dist
from . import mlm as _mlm
from ._anova import Anova, AnovaGam, _deparse_chr, _r_frame, _stat_anova
from ._shared import _caller_names
from .glm_fit import glm_fit
from .model_generics import deviance, logLik, nobs, refitML
from .nmath import fround


def anova(
    *models,
    test=_MISSING,
    freq: bool = False,
    dispersion: float | None = None,
    scale: float = 0.0,
    refit=_MISSING,
    model_names=_MISSING,
    Sigma=None,
    T=None,
    M=None,
    X=None,
    idata=None,
    tol: float = 1e-7,
):
    """Compare nested fits, or decompose one fit term by term; R's
    ``anova`` generic, dispatched on the first fit's class.

    - An ``lm``: alone, ``anova.lm``'s sequential (Type I) table; with
      others, ``anova.lmlist`` (a glm or gam among them counted by its
      deviance), an F test by default.
    - An mlm (an ``lm`` with a matrix response): alone, ``anova.mlm``'s
      multivariate tests of each term's sums of squares and products;
      with others, ``anova.mlmlist``'s of the change from fit to fit
      (:func:`hea.R.mlm.anova_mlm`, :func:`hea.R.mlm.anova_mlmlist`).
    - A ``glm``: alone, ``anova.glm``'s deviance as each term is added;
      with other glm or gam fits, ``anova.glmlist`` (an lm is dropped).
    - A ``gam``: alone, mgcv's ``anova.gam``, ``summary.gam``'s whole-term
      tests (an :class:`~hea.R._anova.AnovaGam`); with other glm or gam
      fits, ``anova.glmlist`` on copies with mgcv's residual df ``n -
      sum(edf1)`` and, for an extended family, deviance ``-2 logLik``.
    - A ``loess``: R's ``anova.loess``, the F tests between two or more
      loess fits of the same response (others dropped with R's warning).
      It takes no other argument.
    - A ``gmm``: lme4's ``anova.merMod``. Alone, the fixed effects'
      sequential sums of squares and F values; with other mixed models or
      lm/glm/gam fits, the likelihood-ratio tests between them ordered by
      their number of parameters, REML fits refitted by ML.

    Parameters
    ----------
    test : {"Chisq", "LRT", "F", "Rao", "Cp", None, False}, optional
        ``stat.anova``'s test, matched as R's ``match.arg`` matches (so
        ``"Chi"`` is ``"Chisq"``). For glm fits ``None`` (the default)
        picks Chisq when ``dispersion`` is given or the family's
        ``dispersion`` is 1 (binomial, Poisson), F when it is NA (the
        other stats families) and no test when the family has none
        (mgcv's); ``False`` is no test. A single ``lm`` ignores it, as R
        does; a single ``gam`` warns that it is ignored; several gam fits
        accept only Chisq, LRT and F.
    scale : float
        ``anova.lmlist``'s ``scale``: the error variance for the tests, or
        ``0`` to estimate it from the largest model.
    dispersion : float, optional
        For glm and gam fits, the dispersion the tests use in place of
        ``summary.glm``'s (``summary.gam``'s for one gam).
    freq : bool
        mgcv's ``anova.gam(freq=)``: the frequentist ``Ve`` for the
        parametric terms' tests of one gam.
    refit : bool
        lme4's ``refit``: refit REML mixed models by ML before comparing
        (the default); ``False`` compares them as fitted.
    model_names : list of str, optional
        lme4's ``model.names``: the row names; by default the names the
        caller bound the fits to.
    Sigma, T, M, X, idata, tol
        ``anova.mlm``'s, for an mlm first: the covariance ``Sigma`` the
        Spherical test is relative to (the identity); the contrasts ``T``
        of the responses, by default ``Thin.row(Proj(M) - Proj(X))`` from
        a matrix or one-sided formula ``M`` (the identity) and ``X``
        (``"~0"``), formulas evaluated on the data frame ``idata``
        (``index = 1..p``); ``tol`` for the residuals' rank. ``test`` is
        then one of Pillai (the default), Wilks, Hotelling-Lawley, Roy and
        Spherical.

    For a gmm first, ``test``, ``dispersion``, ``freq`` and ``scale`` are
    arguments ``anova.merMod`` does not take: with one fit they are
    ignored with lme4's warning, with several silently.
    """
    if len(models) == 0:
        raise TypeError("anova(): need at least one model")
    first = models[0]
    if isinstance(first, loess):
        given = (
            test is not _MISSING,
            bool(freq),
            dispersion is not None,
            scale != 0.0,
            refit is not _MISSING,
            model_names is not _MISSING,
            any(v is not None for v in (Sigma, T, M, X, idata)),
            tol != 1e-7,
        )
        if any(given):
            # anova.loess takes every argument as a model and reads its $terms
            raise TypeError("$ operator is invalid for atomic vectors")
        return _anova_loess(list(models))
    if isinstance(first, gmm):
        given = {
            "test": test is not _MISSING,
            "freq": bool(freq),
            "dispersion": dispersion is not None,
            "scale": scale != 0.0,
        }
        mods = [m for m in models if isinstance(m, (gmm, lm, glm, gam))]
        labels = _caller_names(mods, inspect.currentframe().f_back)
        return _anova_merMod(
            first,
            *models[1:],
            refit=True if refit is _MISSING else bool(refit),
            model_names=None if model_names is _MISSING else model_names,
            labels=labels,
            ignored=[k for k, v in given.items() if v],
        )
    if refit is not _MISSING or model_names is not _MISSING:
        raise TypeError("anova(): refit= and model_names= apply to gmm fits only")
    mlm_args = {"Sigma": Sigma, "T": T, "M": M, "X": X, "idata": idata, "tol": tol}
    if getattr(first, "_is_mlm", False):
        if freq or dispersion is not None or scale != 0.0:
            raise TypeError(
                "anova(): freq=, dispersion= and scale= do not apply to an mlm"
            )
        t = None if test is _MISSING else test
        if len(models) > 1:
            return _mlm.anova_mlmlist(list(models), test=t, **mlm_args)
        return _mlm.anova_mlm(first, test=t, **mlm_args)
    if any(v is not None for v in (Sigma, T, M, X, idata)) or tol != 1e-7:
        raise TypeError(
            "anova(): Sigma=, T=, M=, X=, idata= and tol= apply to mlm fits only"
        )
    if freq and not isinstance(first, gam):
        raise TypeError("anova(): freq= applies to gam fits only")
    if dispersion is not None and not isinstance(first, (gam, glm)):
        raise TypeError("anova(): dispersion= applies to glm and gam fits only")
    if scale != 0.0 and not (isinstance(first, lm) and not isinstance(first, glm)):
        raise TypeError("anova(): scale= applies to lm fits only")
    if isinstance(first, lm) and not isinstance(first, glm):
        if len(models) == 1:
            return _anova_lm(first)
        return _anova_lmlist(*models, scale=scale, test=test)
    if isinstance(first, glm):
        others = [_as_listed(m) for m in models[1:] if isinstance(m, (glm, gam))]
        t = None if test is _MISSING else test
        if others:
            return _anova_glmlist([first, *others], dispersion=dispersion, test=t)
        return _anova_glm(first, dispersion=dispersion, test=t)
    if isinstance(first, gam):
        others = [m for m in models[1:] if isinstance(m, (glm, gam))]
        t = None if test is _MISSING else test
        if others:
            return _anova_gamlist([first, *others], dispersion=dispersion, test=t)
        if t is not None:
            warnings.warn("test argument ignored", stacklevel=2)
        return _anova_gam_single(first, freq=freq, dispersion=dispersion)
    raise TypeError(
        f"anova(): no method for a {type(first).__name__} (lm, glm, gam, gmm or loess)"
    )


def drop1(model, scope=_MISSING, *, scale=0.0, all_cols=True, test=None, k=2.0):
    """Single-term deletions: R's ``drop1.lm`` / ``drop1.glm`` /
    ``drop1.merMod``.

    For an lm or glm fit, each term of ``scope`` (by default every term no
    other term contains, R's ``drop.scope``; a formula, or a list of term
    labels) is dropped by refitting on the model matrix without its
    columns, and the table compares each to the full fit (``<none>``):
    ``Df``, ``Sum of Sq``/``RSS`` (lm) or ``Deviance`` (glm), and the AIC of
    ``extractAIC`` with penalty ``k`` (``Cp`` when ``scale > 0``). ``test``:
    ``None`` for none, ``"F"``, ``"Chisq"``, and for a glm ``"LRT"``,
    ``"Rao"``. Returns an :class:`~hea.R._anova.Anova`.

    For a ``gmm``, refits without each droppable fixed-effect term (random-
    effect bars and offsets kept), comparing by the Laplace-deviance LRT:
    ``npar`` / ``AIC`` (``-2logL + k·npar``) and, with ``test`` ``"Chisq"``/
    ``"LRT"``, ``LRT`` / ``Pr(Chi)``, as ``drop1.merMod`` prints them.
    """
    if isinstance(model, gam):
        raise NotImplementedError(
            "drop1(gam): not implemented yet — mgcv's drop1.gam has "
            "smoothing-parameter caveats we haven't ported."
        )
    if isinstance(model, gmm):
        return _drop1_gmm(model, test=test, k=k)
    if isinstance(model, (lm, glm)):
        return _add.drop1(model, scope, scale=scale, test=test, k=k, all_cols=all_cols)
    raise TypeError(f"drop1(): unsupported model type {type(model).__name__}")


def add1(model, scope, *, scale=0.0, test=None, k=2.0):
    """Single-term additions: R's ``add1.lm`` / ``add1.glm``.

    ``scope`` is a formula for the upper model (a string; one without ``~``
    is its right-hand side) or a list of term labels; of its terms, those
    not in ``model`` whose margins are (R's ``add.scope``) are each added
    by refitting on the model matrix of the combined formula, and the
    table compares each to the current fit (``<none>``), with the columns
    and tests of :func:`drop1`. Returns an :class:`~hea.R._anova.Anova`.
    """
    if isinstance(model, gam):
        raise NotImplementedError(
            "add1(gam): not implemented yet — mgcv's add1.gam has "
            "smoothing-parameter caveats we haven't ported."
        )
    if isinstance(model, gmm):
        raise NotImplementedError("add1(gmm): not implemented yet.")
    if isinstance(model, (lm, glm)):
        return _add.add1(model, scope, scale=scale, test=test, k=k)
    raise TypeError(f"add1(): unsupported model type {type(model).__name__}")


def step(
    model,
    scope=_MISSING,
    *,
    scale=0.0,
    direction=_MISSING,
    trace=1,
    keep=None,
    steps=1000,
    k=2.0,
):
    """Stepwise model selection — R's ``step``.

    From ``model`` (an lm or glm fit), repeatedly takes the single-term
    drop or addition with the lowest ``extractAIC`` (penalty ``k``: 2 for
    AIC, ``log(n)`` for BIC; Mallows' Cp with ``scale > 0``) until none
    improves it, or ``steps`` moves. ``scope`` is the upper model as a
    formula, or a dict with ``lower`` and ``upper`` formulas; without one,
    only drops are tried unless ``direction`` (``"both"``, ``"backward"``,
    ``"forward"``) is given. With ``trace`` each step's table prints as R
    prints it. Returns the final fit, with ``anova``: the path as a frame.
    """
    if isinstance(model, gam):
        raise NotImplementedError("step(gam): not implemented yet")
    if isinstance(model, gmm):
        raise NotImplementedError("step(gmm): not implemented yet")
    if not isinstance(model, (lm, glm)):
        raise TypeError(f"step(): unsupported model type {type(model).__name__}")
    return _add.step(
        model,
        scope,
        scale=scale,
        direction=direction,
        trace=trace,
        keep=keep,
        steps=steps,
        k=k,
    )


def _drop1_gmm(model, *, test, k):
    """Single fixed-term deletions for a ``gmm`` fit — lme4's ``drop1.merMod``."""
    if test is not None and test.upper() not in ("CHISQ", "LRT"):
        raise ValueError(
            f"drop1(gmm): test must be 'Chisq'/'LRT' or None; got {test!r}"
        )
    do_test = test is not None
    if model.REML:
        print("refitting model(s) with ML (instead of REML)")
        m = gmm(model.formula, model.data, REML=False)
    else:
        m = model

    terms = m._expanded.terms
    if not terms:
        raise TypeError("drop1(gmm): need at least one fixed-effect term to drop")
    lhs = m.formula.split("~", 1)[0].strip()
    intercept_str = "1" if m._expanded.intercept else "0"
    keep_tail = [f"({deparse(b)})" for b in m._expanded.bars]
    keep_tail += [f"offset({deparse(o)})" for o in m._expanded.offsets]

    def _dev(mm):
        return float(getattr(mm, "deviance_laplace", mm.deviance))

    def _aic_table(dev, npar):
        return dev + k * npar

    dev_full = _dev(m)
    npar_full = m.npar
    fam = m.family
    droppable = _add._drop_scope(_add._model_factors(m))
    scope = [i for i, t in enumerate(terms) if t.label in droppable]

    labels = ["<none>"]
    npar_col: list[int | None] = [None]
    aic_col: list[float] = [round(_aic_table(dev_full, npar_full), 1)]
    lrt_col: list[float | None] = [None]
    p_col: list[float | None] = [None]
    sig_col: list[str] = [""]

    for j in scope:
        rest = [terms[i].label for i in range(len(terms)) if i != j]
        rhs_parts = [intercept_str] + rest + keep_tail
        sub_formula = f"{lhs} ~ " + " + ".join(rhs_parts)
        m_sub = gmm(sub_formula, m.data, family=fam, REML=False)
        d_df = npar_full - m_sub.npar
        lrt = _dev(m_sub) - dev_full

        labels.append(terms[j].label)
        npar_col.append(d_df)
        aic_col.append(round(_aic_table(_dev(m_sub), m_sub.npar), 1))
        if do_test and d_df > 0:
            p = float(_dist.pchisq(lrt, d_df, lower_tail=False))
            lrt_col.append(round(lrt, 4))
            p_col.append(float(f"{p:.4g}"))
            sig_col.append(significance_code([p])[0])
        else:
            lrt_col.append(None)
            p_col.append(None)
            sig_col.append("")

    cols: dict[str, list] = {"": labels, "npar": npar_col, "AIC": aic_col}
    if do_test:
        cols["LRT"] = lrt_col
        cols["Pr(Chi)"] = p_col
        cols[" "] = sig_col

    print(f"Single term deletions\n\nModel:\n{m.formula}\n")
    print(format_df(pl.DataFrame(cols)))
    if do_test:
        print("---")
        print("Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1")


def _lm_formula(m: lm) -> Formula:
    """``formula(x$terms)``: the model formula with ``.`` expanded over the
    data's columns."""
    f = parse(m.formula)
    if _contains_dot(f.rhs):
        f = Formula(
            lhs=f.lhs,
            rhs=_expand_dot(f.rhs, list(m.data.columns), _response_names(f.lhs)),
        )
    return f


def _anova_lm(m: lm) -> Anova:
    """R's ``anova.lm`` for one fit: the sequential sums of squares of the
    QR effects, split by ``assign[pivot]`` over the first ``rank``, then
    the residual row; the intercept's row is dropped when the terms have
    one."""
    if getattr(m, "_is_mlm", False):
        return _mlm.anova_mlm(m)
    w = m.weights
    r = np.asarray(m._residuals_arr, dtype=float)
    fv = np.asarray(m._fit["fitted"], dtype=float)
    ssr = r_sum(r * r if w is None else w * (r * r))
    mss = r_sum(fv * fv if w is None else w * (fv * fv))
    if ssr < 1e-10 * mss:
        warnings.warn(
            "ANOVA F-tests on an essentially perfect fit are unreliable", stacklevel=3
        )
    dfr = int(m.df_residuals)
    p = int(m.rank)
    if p > 0:
        comp = np.asarray(m.effects, dtype=float)[:p]
        asgn = np.asarray(m.assign)[np.asarray(m._fit["pivot"]) - 1][:p]
        nmeffects = ["(Intercept)", *m._expanded.term_labels]
        uniq = list(dict.fromkeys(asgn.tolist()))
        tlabels = [nmeffects[a] for a in uniq]
        levels = sorted(set(asgn.tolist()))
        sq = comp * comp
        ss = [r_sum(sq[asgn == a]) for a in levels] + [ssr]
        df = [int(np.count_nonzero(asgn == a)) for a in levels] + [dfr]
    else:
        ss = [ssr]
        df = [dfr]
        tlabels = []
    ss_a = np.array(ss, dtype=float)
    df_a = np.array(df, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ms = ss_a / df_a
        f = ms / (ssr / np.float64(dfr))
    P = np.asarray(_dist.pf(f, df_a, dfr, lower_tail=False), dtype=float)
    f_col: list = f.tolist()
    p_col: list = P.tolist()
    f_col[-1] = None
    p_col[-1] = None
    table = pl.DataFrame(
        {
            "Df": pl.Series(df, dtype=pl.Int64),
            "Sum Sq": pl.Series(ss_a.tolist(), dtype=pl.Float64, nan_to_null=False),
            "Mean Sq": pl.Series(ms.tolist(), dtype=pl.Float64, nan_to_null=False),
            "F value": pl.Series(f_col, dtype=pl.Float64, nan_to_null=False),
            "Pr(>F)": pl.Series(p_col, dtype=pl.Float64, nan_to_null=False),
        }
    )
    rows = [*tlabels, "Residuals"]
    if m._expanded.intercept:
        table = table.slice(1)
        rows = rows[1:]
    lhs = parse(m.formula).lhs
    heading = [
        "Analysis of Variance Table\n",
        *(f"Response: {ln}" for ln in deparse_lines(lhs)),
    ]
    return Anova(table, rows, heading)


def _n_residuals(x) -> int:
    """``length(x$residuals)``: a glm's are its working residuals, a gam's
    mgcv's ``object$residuals``."""
    fit = x._of if isinstance(x, _ListedFit) else x
    if isinstance(fit, glm):
        return len(fit._fit["residuals"])
    if isinstance(fit, gam):
        return len(fit.residuals)
    return len(fit._residuals_arr)


def _anova_lmlist(*models, scale: float = 0.0, test=_MISSING) -> Anova:
    """R's ``anova.lmlist``: the models in the order given (an lm first;
    a glm among the rest counts by its own ``deviance``), each row its
    residual df and deviance, each later row the change from the row
    before; then ``stat.anova``'s test (``"F"`` by default, none for
    ``test=None``) against the model with the fewest residual df, with
    ``scale`` its deviance per residual df unless given."""
    test = "F" if test is _MISSING else test
    objects = list(models)
    if any(isinstance(x, gmm) for x in objects):
        # ``x$terms`` on lme4's S4 merMod
        raise TypeError("$ operator not defined for this S4 class")
    responses = [deparse(parse(x.formula).lhs) for x in objects]
    same = [r == responses[0] for r in responses]
    if not all(same):
        dropped = [r for r, k in zip(responses, same) if not k]
        objects = [x for x, k in zip(objects, same) if k]
        warnings.warn(
            f"models with response \u2018{_deparse_chr(dropped)}\u2019 removed "
            "because response differs from model 1",
            stacklevel=3,
        )
    ns = [_n_residuals(x) for x in objects]
    if any(k != ns[0] for k in ns):
        raise ValueError("models were not all fitted to the same size of dataset")
    nmodels = len(objects)
    if nmodels == 1:
        return _anova_lm(models[0])
    resdf = np.array([float(x.df_residuals) for x in objects])
    resdev = np.array([deviance(x) for x in objects])
    table = pl.DataFrame(
        {
            "Res.Df": resdf,
            "RSS": resdev,
            "Df": pl.Series([None, *(-np.diff(resdf)).tolist()], dtype=pl.Float64),
            "Sum of Sq": pl.Series(
                [None, *(-np.diff(resdev)).tolist()], dtype=pl.Float64
            ),
        }
    )
    variables = ["\n".join(deparse_lines(_lm_formula(x))) for x in objects]
    idx = r_format_num(np.arange(1, nmodels + 1, dtype=float))
    topnote = "\n".join(f"Model {i}: {v}" for i, v in zip(idx, variables))
    if test is not None:
        bigmodel = int(np.argsort(resdf, kind="stable")[0])
        scale = scale if scale > 0 else resdev[bigmodel] / resdf[bigmodel]
        table = _stat_anova(
            table,
            test=test,
            scale=scale,
            df_scale=resdf[bigmodel],
            n=ns[bigmodel],
        )
    rows = [str(i) for i in range(1, nmodels + 1)]
    return Anova(table, rows, ["Analysis of Variance Table\n", topnote])


def _r_as_character(node) -> list[str]:
    """``as.character`` of a formula side: a symbol's name, a call's
    function name then each argument deparsed."""
    if isinstance(node, Name):
        return [node.ident]
    if isinstance(node, Paren):
        return ["(", deparse(node.expr)]
    if isinstance(node, BinOp):
        return [node.op, deparse(node.left), deparse(node.right)]
    if isinstance(node, UnaryOp):
        return [node.op, deparse(node.operand)]
    if isinstance(node, Call):
        return [node.fn, *(deparse(a) for a in node.args)]
    return [deparse(node)]


def _anova_loess(objects: list) -> Anova:
    """R's ``anova.loess``: fits whose response differs from the first's
    dropped with a warning; then each fit's ENP and ``RSS = s^2 *
    one.delta``, and for each later fit the F value of the change in RSS
    over the change in ``one.delta``, scaled by the residual variance of
    the fit with the largest ENP, against ``pf`` on ``d1diff^2 /
    |diff(two.delta)|`` and that fit's ``one.delta^2 / two.delta``
    degrees of freedom (the numerator df recycled to the table's length,
    as R's ``pf`` recycles them)."""
    for x in objects:
        if not isinstance(x, loess):
            raise TypeError("non-numeric argument to binary operator")
    responses = []
    for x in objects:
        parts = _r_as_character(parse(x._call["formula"]).lhs)
        responses.append(parts[0] if len(parts) == 1 else _deparse_chr(parts))
    same = [r == responses[0] for r in responses]
    if not all(same):
        dropped = [r for r, k in zip(responses, same) if not k]
        objects = [x for x, k in zip(objects, same) if k]
        warnings.warn(
            f"models with response \u2018{_deparse_chr(dropped)}\u2019 removed "
            "because response differs from model 1",
            stacklevel=3,
        )
    nmodels = len(objects)
    if nmodels <= 1:
        raise ValueError("no models to compare")
    models = ["\n".join(x._call_lines(500)) for x in objects]
    idx = r_format_num(np.arange(1, nmodels + 1, dtype=float))
    descr = "\n".join(f"Model {i}: {m}" for i, m in zip(idx, models))
    delta1 = np.array([float(x.one_delta) for x in objects])
    delta2 = np.array([float(x.two_delta) for x in objects])
    s = np.array([float(x.s) for x in objects])
    enp = np.array([float(x.enp) for x in objects])
    rss = s**2 * delta1
    max_enp = int(np.argsort(enp, kind="stable")[nmodels - 1])
    d1diff = np.abs(np.diff(delta1))
    with np.errstate(divide="ignore", invalid="ignore"):
        dfnum = d1diff**2 / np.abs(np.diff(delta2))
        dfden = (delta1**2 / delta2)[max_enp]
        fvalue = (np.abs(np.diff(rss)) / d1diff) / s[max_enp] ** 2
    pr = [
        float(
            _dist.pf(
                float(fvalue[i - 1]),
                float(dfnum[i % (nmodels - 1)]),
                dfden,
                lower_tail=False,
            )
        )
        for i in range(1, nmodels)
    ]
    table = pl.DataFrame(
        {
            "ENP": [fround(float(e), 2.0) for e in enp],
            "RSS": rss,
            "F-value": pl.Series([None, *fvalue.tolist()], dtype=pl.Float64),
            "Pr(>F)": pl.Series([None, *pr], dtype=pl.Float64),
        }
    )
    heading = (
        f"{descr}\n\nAnalysis of Variance:   denominator df "
        f"{r_format_num([fround(float(dfden), 2.0)])[0]}\n"
    )
    return Anova(table, None, [heading])


def _anova_gam_single(m: gam, freq: bool = False, dispersion=None) -> AnovaGam:
    """mgcv's ``anova.gam`` of one fit: ``summary.gam(object, dispersion,
    freq)`` reclassed, printed by ``print.anova.gam`` — the whole-term
    tests of the parametric terms (Chi.sq, or F when the scale was
    estimated and no ``dispersion`` is given) and of the smooths."""
    est_disp = m.scale_estimated and dispersion is None
    stat = "F" if est_disp else "Chi.sq"
    p_rows = m._pterms_rows(freq=freq, dispersion=dispersion)
    s_rows = m._smooth_significance_rows(dispersion=dispersion) if m._blocks else []
    p_table = _r_frame(
        {
            "df": np.array([r[1] for r in p_rows], dtype=float),
            stat: np.array([r[2] for r in p_rows], dtype=float),
            "p-value": np.array([r[3] for r in p_rows], dtype=float),
        }
    )
    s_table = _r_frame(
        {
            "edf": np.array([r[1] for r in s_rows], dtype=float),
            "Ref.df": np.array([r[2] for r in s_rows], dtype=float),
            stat: np.array([r[3] for r in s_rows], dtype=float),
            "p-value": np.array([r[4] for r in s_rows], dtype=float),
        }
    )
    if getattr(m.family, "is_general", False):
        link = " ".join(m.family.r_link)
    else:
        link = m.family.link.name
    forms = m.formula if isinstance(m.formula, (list, tuple)) else [m.formula]
    return AnovaGam(
        m._family_display_name(),
        link,
        [ln for f in forms for ln in deparse_lines(parse(f))],
        p_table,
        [r[0] for r in p_rows],
        s_table,
        [r[0] for r in s_rows],
        len(m._blocks),
    )


def _is_extended(fit) -> bool:
    """``inherits(family, "extended.family")``: mgcv's extended families,
    and its general families, which inherit the class."""
    return bool(
        getattr(fit, "_family_mgcv_extended", False)
        or getattr(fit.family, "is_general", False)
    )


def _anova_gamlist(objects: list, *, dispersion=None, test=None) -> Anova:
    """mgcv's ``anova.gam`` of several fits: ``anova.glmlist`` on copies of
    them whose ``df.residual`` is ``n - sum(edf1) - (sum(edf2) -
    sum(edf))`` (``n`` the first fit's number of responses; a glm has no
    ``edf1``), and, when the first fit's family is extended, whose
    ``deviance`` is ``-2 logLik`` (for each extended one) times the
    dispersion, the test then Chisq. Only Chisq, LRT and F are tests
    here."""
    if test is not None and test not in ("Chisq", "LRT", "F"):
        raise ValueError("un-supported test")
    obj = objects[0]
    n = np.shape(obj._y_arr)[0]

    def resid_df(m) -> float:
        edf2 = getattr(m, "edf2", None)
        dfc = 0.0 if edf2 is None else r_sum(edf2) - r_sum(m.edf)
        edf1 = getattr(m, "edf1", None)
        return n - (0.0 if edf1 is None else r_sum(edf1)) - dfc

    df0 = resid_df(obj)
    dev0 = float(obj.deviance)
    ext0 = _is_extended(obj)
    if ext0:
        min_df = df0
        disp = obj.sigma_squared if dispersion is None else dispersion
        dev0 = -2.0 * float(logLik(obj))
        if test is not None:
            test = "Chisq"
    rest = []
    for m in objects[1:]:
        dfi = resid_df(m)
        devi = float(m.deviance)
        if _is_extended(m):
            if not ext0:
                raise ValueError("object 'min.df' not found")
            if df0 < min_df:
                min_df = df0
                disp = m.sigma_squared if dispersion is None else dispersion
            devi = -2.0 * float(logLik(m))
        rest.append([m, dfi, devi])
    if ext0:
        dev0 = dev0 * disp
        for r in rest:
            r[2] = r[2] * disp
    listed = [_ListedFit(obj, df0, dev0)] + [_ListedFit(*r) for r in rest]
    return _anova_glmlist(listed, dispersion=dispersion, test=test)


class _ListedFit:
    """A fit as ``anova.glmlist`` reads it, with the ``df.residual`` and
    ``deviance`` given (mgcv's ``anova.gam`` resets them on its copies);
    every other field is the fit's."""

    def __init__(self, fit, df_residual: float, deviance: float):
        self._of = fit
        self.df_residual = df_residual
        self.deviance = deviance

    def __getattr__(self, name):
        return getattr(self._of, name)

    def _summary_dispersion(self) -> float:
        """``summary(x)$dispersion``: ``summary.glm``'s for a glm,
        ``summary.gam``'s (``sig2``) for a gam."""
        if isinstance(self._of, glm):
            return self._of._summary_dispersion()
        return float(self._of.sigma_squared)


def _as_listed(m):
    """A gam in ``anova.glmlist``'s list keeps its own ``df.residual`` and
    ``deviance``."""
    if isinstance(m, gam):
        return _ListedFit(m, float(m.df_residuals), float(m.deviance))
    return m


def _fake_term_labels(fit) -> list[str]:
    """``attr(object$terms, "term.labels")`` of a gam: the labels of
    mgcv's fake formula (``interpret.gam``), the parametric terms followed
    by every smooth's variables and its ``by`` variable, over all of a
    list formula's formulae (the responses after the first included)."""
    forms = fit.formula if isinstance(fit.formula, (list, tuple)) else [fit.formula]
    cols = list(fit.data.columns)
    av: list[str] = []
    for i, f in enumerate(forms):
        pf = parse(f)
        e = expand(pf, cols)
        av += list(e.term_labels)
        for c in e.smooths:
            av += [deparse(a) for a in c.args]
            by = c.kwargs.get("by")
            if by is not None and deparse(by) != "NA":
                av.append(deparse(by))
        if i > 0 and pf.lhs is not None:
            av.append(deparse(pf.lhs))
    av = list(dict.fromkeys(av))
    if not av:
        return []
    return list(expand(parse("y ~ " + " + ".join(av)), cols).term_labels)


def _rao_inputs(m1):
    """``m1$residuals``, ``m1$weights`` and ``attr(m1$terms,
    "intercept")`` for ``anova.glmlist``'s score test. A gam's are mgcv's
    working residuals, its Fisher weights (zero where the fit dropped the
    row), and its fake formula's intercept, which a list formula always
    has."""
    g = getattr(m1, "_of", None)
    if isinstance(g, gam):
        n = np.shape(g._y_arr)[0]
        fw = g._fisher_w
        w = np.ones(n) if fw is None else np.asarray(fw, dtype=float)
        icpt = isinstance(g.formula, (list, tuple)) or g._expanded.intercept
        return g._working_resid, w, icpt
    fit = m1 if g is None else g
    return fit._fit["residuals"], fit._fit["weights"], fit._expanded.intercept


def _formula_of(x) -> Formula:
    """``formula(x)``: mgcv's ``formula.gam`` is the formula as given (the
    first of a list); a glm's has its ``.`` expanded."""
    fit = x._of if isinstance(x, _ListedFit) else x
    if isinstance(fit, gam):
        f = fit.formula
        return parse(f[0] if isinstance(f, (list, tuple)) else f)
    return _add._model_formula(fit)


def _anova_glm(object: glm, *, dispersion=None, test=None) -> Anova:
    """R's ``anova.glm`` of one fit: the deviance after each term in turn,
    from ``glm.fit`` on the model matrix's columns of the terms so far,
    with ``Rao`` the score statistics when ``test="Rao"``. The test is
    ``stat.anova``'s against ``summary.glm``'s dispersion (or
    ``dispersion``); by default Chisq when the family fixes its
    dispersion, F when it is NA, none when the family has none
    (``test=False`` for none)."""
    doscore = test == "Rao"
    is_gam = isinstance(object, _ListedFit) and isinstance(object._of, gam)
    fam = object.family
    if is_gam:
        # model.matrix.gam is the lpmatrix, which has no "assign": no
        # sequential fits, the table the null and the fitted rows.
        n_x = np.shape(object._y_arr)[0]
        varseq = np.zeros(0, dtype=int)
        nvars = 0
    else:
        x = np.asarray(object._X, dtype=float)
        n_x = x.shape[0]
        varseq = np.asarray(object.assign, dtype=int)
        nvars = max(0, int(varseq.max())) if varseq.size else 0
        ctl = object._control
        y = object._y_numeric

    def fit(cols):
        return glm_fit(
            x[:, cols],
            y,
            family=fam,
            weights=object._prior_w,
            offset=object._offset,
            epsilon=ctl["epsilon"],
            maxit=ctl["maxit"],
        )

    resdev: list[float] = []
    resdf: list[float] = []
    if doscore:
        score = np.zeros(nvars)
        f0 = fit(varseq == 0)
        r, w = f0["residuals"], f0["weights"]
        icpt = object._expanded.intercept
    if nvars > 1 or doscore:
        for i in range(1, max(nvars - 1, 0) + 1):
            f = fit(varseq <= i)
            if doscore:
                zz = glm_fit(
                    x[:, varseq <= i], r, family=Gaussian(), weights=w, intercept=icpt
                )
                score[i - 1] = zz["null_deviance"] - zz["deviance"]
                r, w = f["residuals"], f["weights"]
            resdev.append(f["deviance"])
            resdf.append(f["df_residual"])
        if doscore and nvars > 0:
            zz = glm_fit(x, r, family=Gaussian(), weights=w, intercept=icpt)
            score[nvars - 1] = zz["null_deviance"] - zz["deviance"]
    rdf = np.array(
        [object.df_null, *resdf, object.df_residual],
        dtype=float if is_gam else np.int64,
    )
    rdev = np.array([object.null_deviance, *resdev, object.deviance], dtype=float)
    cols = {
        "Df": np.r_[NA_REAL, (-np.diff(rdf)).astype(float)],
        "Deviance": np.r_[NA_REAL, r_pmax(0.0, -np.diff(rdev))],
        "Resid. Df": rdf.astype(float),
        "Resid. Dev": rdev,
    }
    tl = _fake_term_labels(object._of) if is_gam else object._expanded.term_labels
    if not tl:
        cols = {k: v[:1] for k, v in cols.items()}
    rows = ["NULL", *tl]
    if len(rows) != len(cols["Df"]):
        raise ValueError("invalid 'dimnames' given for data frame")
    if doscore:
        cols["Rao"] = np.r_[NA_REAL, score][: len(rows)]
    table = _r_frame(cols)
    if is_gam:
        fname = object._of._family_display_name()
        links = (
            [lk.name for lk in fam.links]
            if getattr(fam, "is_general", False)
            else [fam.link.name]
        )
    else:
        fname, links = fam.name, [fam.link.name]
    response = deparse(_formula_of(object).lhs)
    title = [
        f"Analysis of Deviance Table\n\nModel: {fname}, link: {lk}\n\nResponse: "
        f"{response}\n\nTerms added sequentially (first to last)\n\n"
        for lk in links
    ]
    if test is None:
        if dispersion is not None:
            test = "Chisq"
        elif fam.dispersion is not None:
            test = "F" if math.isnan(fam.dispersion) else "Chisq"
        else:
            test = False
    if test is not False:
        if dispersion is None:
            dispersion = object._summary_dispersion()
        if fam.dispersion is None:
            df_disp = math.inf if dispersion == 1 else float(object.df_residual)
        elif math.isnan(fam.dispersion):
            df_disp = float(object.df_residual)
        else:
            df_disp = math.inf
        if test == "F" and df_disp == 0:
            test = False
    if test is not False:
        _warn_f_fixed(test, df_disp, fam.name)
        table = _stat_anova(table, test=test, scale=dispersion, df_scale=df_disp, n=n_x)
    return Anova(table, rows, title)


def _warn_f_fixed(test, df_disp: float, fname: str) -> None:
    """``anova.glm``'s warning for an F test where the dispersion is fixed."""
    if test == "F" and df_disp == math.inf:
        if fname in ("binomial", "poisson"):
            msg = f"using F test with a '{fname}' family is inappropriate"
        else:
            msg = "using F test with a fixed dispersion is inappropriate"
        warnings.warn(msg, stacklevel=4)


def _anova_glmlist(objects: list, *, dispersion=None, test=None) -> Anova:
    """R's ``anova.glmlist``: the fits in the order given (those whose
    response differs from the first's dropped, with a warning), each row
    its residual df and deviance and the change from the row before, with
    ``Rao`` the score statistics when ``test="Rao"``; the test as
    :func:`_anova_glm`'s, against the fit with the fewest residual df."""
    doscore = test == "Rao"
    responses = [deparse(_formula_of(x).lhs) for x in objects]
    same = [r == responses[0] for r in responses]
    if not all(same):
        dropped = [r for r, k in zip(responses, same) if not k]
        objects = [x for x, k in zip(objects, same) if k]
        warnings.warn(
            f"models with response \u2018{_deparse_chr(dropped)}\u2019 removed "
            "because response differs from model 1",
            stacklevel=3,
        )
    ns = [_n_residuals(x) for x in objects]
    if any(k != ns[0] for k in ns):
        raise ValueError("models were not all fitted to the same size of dataset")
    nmodels = len(objects)
    if nmodels == 1:
        return _anova_glm(objects[0], dispersion=dispersion, test=test)
    resdf = np.array([float(x.df_residual) for x in objects])
    resdev = np.array([float(x.deviance) for x in objects])
    cols = {
        "Resid. Df": resdf,
        "Resid. Dev": resdev,
        "Df": np.r_[NA_REAL, -np.diff(resdf)],
        "Deviance": np.r_[NA_REAL, -np.diff(resdev)],
    }
    if doscore:
        score = np.zeros(nmodels)
        score[0] = NA_REAL
        df = -np.diff(resdf)
        for i in range(nmodels - 1):
            m1, m2 = (
                (objects[i], objects[i + 1])
                if df[i] > 0
                else (objects[i + 1], objects[i])
            )
            if isinstance(getattr(m2, "_of", None), gam):
                # m2$method names gam's smoothness selection criterion,
                # which eval(call(method, ...)) cannot call.
                method = m2._of._print_score()[0]
                raise TypeError(f'could not find function "{method}"')
            r, w, icpt = _rao_inputs(m1)
            zz = glm_fit(
                np.asarray(m2._X, dtype=float),
                r,
                family=Gaussian(),
                weights=w,
                intercept=icpt,
            )
            score[i + 1] = zz["null_deviance"] - zz["deviance"]
            if df[i] < 0:
                score[i + 1] = -score[i + 1]
        cols["Rao"] = score
    table = _r_frame(cols)
    variables = ["\n".join(deparse_lines(_formula_of(x))) for x in objects]
    idx = r_format_num(np.arange(1, nmodels + 1, dtype=float))
    topnote = "\n".join(f"Model {i}: {v}" for i, v in zip(idx, variables))
    big = objects[int(np.argsort(resdf, kind="stable")[0])]
    bigdisp = big.family.dispersion
    if test is None:
        if dispersion is not None:
            test = "Chisq"
        elif bigdisp is not None:
            test = "F" if math.isnan(bigdisp) else "Chisq"
        else:
            test = False
    if test is not False:
        if dispersion is None:
            dispersion = big._summary_dispersion()
        if bigdisp is not None:
            df_disp = float(big.df_residual) if math.isnan(bigdisp) else math.inf
        else:
            df_disp = math.inf if dispersion == 1 else float(resdf.min())
        if test == "F" and df_disp == 0:
            test = False
    if test is not False:
        _warn_f_fixed(test, df_disp, big.family.name)
        table = _stat_anova(
            table,
            test=test,
            scale=dispersion,
            df_scale=df_disp,
            n=_n_residuals(big),
        )
    rows = [str(i) for i in range(1, nmodels + 1)]
    return Anova(table, rows, ["Analysis of Deviance Table\n", topnote])


def _anova_merMod(object, *dots, refit=True, model_names=None, labels, ignored=()):
    """lme4's ``anova.merMod`` (``anovaLmer``). With other fits (mixed
    models, or lm/glm/gam fits, which are ``lm`` by class): the fits
    ordered by their number of parameters, each one's AIC, BIC, logLik
    and ``-2*log(L)``, and the likelihood-ratio test against the row
    before; REML fits refitted by ML unless ``refit=False``. Alone: the
    sequential sums of squares of the fixed effects, ``(RX beta)^2``
    summed by term, and the F values against ``sigma^2``. ``labels`` are
    the fits' names as the caller bound them, ``ignored`` the names of
    arguments lme4 receives in ``...`` and does not use."""
    mods = [object, *[d for d in dots if isinstance(d, (gmm, lm, glm, gam))]]
    if len(mods) == 1:
        if ignored:
            names = ", ".join(f"\u2018{n}\u2019" for n in ignored)
            warnings.warn(f"additional arguments ignored: {names}", stacklevel=3)
        return _anova_merMod_single(object)
    nobs_vec = [nobs(m) for m in mods]
    if any(k != nobs_vec[0] for k in nobs_vec):
        raise ValueError("models were not all fitted to the same size of dataset")
    mnms = list(labels) if model_names is None else list(model_names)
    if (
        any(n[:4] == "new(" for n in mnms)
        or len(set(mnms)) < len(mnms)
        or max(len(n) for n in mnms) > 200
    ):
        warnings.warn(
            "failed to find model names, assigning generic names", stacklevel=3
        )
        mnms = [f"MODEL{i}" for i in range(1, len(mnms) + 1)]
    if len(mnms) != len(mods):
        raise ValueError("model names vector and model list have different lengths")
    mnms = [re.sub(r"@env$", "", n) for n in mnms]
    reml = [isinstance(m, gmm) and m.isREML() for m in mods]
    ghq = [isinstance(m, gmm) and m._is_glmm() and m._nAGQ > 1 for m in mods]
    if any(ghq) and any(isinstance(m, (glm, gam)) for m in mods):
        raise ValueError(
            "GLMMs with nAGQ>1 have log-likelihoods incommensurate with glm() objects"
        )
    calls = [_call_of(m) for m in mods]
    if refit:
        if any(reml):
            _message("refitting model(s) with ML (instead of REML)")
        mods = [refitML(m) if r else m for m, r in zip(mods, reml)]
    elif any(reml) and not all(reml):
        warnings.warn("some models fit with REML = TRUE, some not", stacklevel=3)
    llks = [_loglik_attrs(m) for m in mods]
    npar = np.array([df for _, df, _ in llks], dtype=float)
    ii = np.argsort(npar, kind="stable")
    mods = [mods[i] for i in ii]
    llks = [llks[i] for i in ii]
    npar = npar[ii]
    mnms = [mnms[i] for i in ii]
    calls = [calls[i] for i in ii]
    data = [c[1] for c in calls]
    if any(d != data[0] for d in data):
        raise ValueError("all models must be fit to the same data object")
    header = [] if data[0] is None else [f"Data: {data[0]}"]
    subset = [c[2] for c in calls]
    if any(x != subset[0] for x in subset):
        raise ValueError("all models must use the same subset")
    if subset[0] is not None:
        header.append(f"Subset: {subset[0]}")
    llk = np.array([v for v, _, _ in llks], dtype=float)
    chisq = 2.0 * r_pmax(0.0, np.r_[NA_REAL, np.diff(llk)])
    df_chisq = np.r_[NA_REAL, np.diff(npar)]
    with np.errstate(invalid="ignore"):
        pv = np.asarray(_dist.pchisq(chisq, df_chisq, lower_tail=False), dtype=float)
    pv = np.where(df_chisq == 0, NA_REAL, pv)
    pv[0] = NA_REAL
    table = _r_frame(
        {
            "npar": npar,
            "AIC": [_aic_loglik(v, df) for v, df, _ in llks],
            "BIC": [_bic_loglik(v, df, n) for v, df, n in llks],
            "logLik": llk,
            "-2*log(L)": -2.0 * llk,
            "Chisq": chisq,
            "Df": df_chisq,
            "Pr(>Chisq)": pv,
        }
    )
    heading = [*header, "Models:", *[f"{n}: {c[0]}" for n, c in zip(mnms, calls)]]
    return Anova(table, mnms, heading)


def _anova_merMod_single(object) -> Anova:
    """``anovaLmer`` of one fit: the squares of ``RX %*% beta`` summed by
    the fixed-effect term each column belongs to, the term's number of
    columns, mean squares, and F values ``ms / sigma^2``; no intercept
    row."""
    from ..formula import materialize

    _, asgn = materialize(object._expanded, object.data, return_assign=True)
    asgn = np.asarray(asgn, dtype=int)
    RX, _ = object._getme_rx_rzx()
    beta = np.asarray(object._beta, dtype=float).reshape(-1, 1)
    ss = r_matprod(np.asarray(RX, dtype=float), beta)[:, 0] ** 2
    tl = object._expanded.term_labels
    nmeffects = [tl[a - 1] for a in dict.fromkeys(asgn.tolist()) if a > 0]
    if object._expanded.intercept:
        nmeffects = ["(Intercept)", *nmeffects]
    levels = sorted(set(asgn.tolist()))
    ss_t = np.array([r_sum(ss[asgn == a]) for a in levels])
    df = np.array([np.count_nonzero(asgn == a) for a in levels], dtype=float)
    ms = ss_t / df
    f = ms / (float(object.sigma) * float(object.sigma))
    if len(ss_t) != len(nmeffects):
        raise ValueError("length(ss) == length(nmeffects) is not TRUE")
    keep = list(range(len(nmeffects)))
    if "(Intercept)" in nmeffects:
        keep.remove(nmeffects.index("(Intercept)"))
    table = _r_frame(
        {
            "npar": df[keep],
            "Sum Sq": ss_t[keep],
            "Mean Sq": ms[keep],
            "F value": f[keep],
        }
    )
    return Anova(table, [nmeffects[i] for i in keep], ["Analysis of Variance Table"])


def _call_of(m) -> tuple[str, str | None, str | None]:
    """What ``anovaLmer`` reads of ``getCall(m)``: the formula deparsed as
    ``deparse1`` writes it, and the ``data`` and ``subset`` arguments as
    the caller named them (``None`` when not named)."""
    ca = getattr(m, "_call_args", {})
    data = ca.get("data")
    subset = ca.get("subset")
    if isinstance(m, gmm):
        form = " ".join(m._formula_lines(500))
    else:
        f = m.formula
        if isinstance(f, (list, tuple)):
            form = "list(" + ", ".join(deparse(parse(x)) for x in f) + ")"
        else:
            form = " ".join(deparse_lines(parse(f), 500))
    return (
        form,
        None if data is None else data[0],
        None if subset is None else subset[0],
    )


def _loglik_attrs(m) -> tuple[float, float, float | None]:
    """``logLik(m)`` with its ``df`` and ``nobs`` attributes: lme4's
    ``nobs.merMod``, ``logLik.lm``'s rows of nonzero weight,
    ``logLik.glm``'s non-NA working residuals, and none for mgcv's
    ``logLik.gam``."""
    if isinstance(m, gmm):
        return float(m.logLik()), float(m.npar), float(nobs(m))
    if isinstance(m, gam):
        return float(m.loglike), float(m.npar), None
    if isinstance(m, glm):
        r = np.asarray(m._fit["residuals"], dtype=float)
        return float(m.loglike), float(m.npar), float(np.count_nonzero(~np.isnan(r)))
    return float(m.loglike), float(m.npar), float(nobs(m))


def _aic_loglik(val: float, df: float) -> float:
    """``AIC.logLik``: ``-2 * logLik + 2 * df``."""
    return -2.0 * val + 2.0 * df


def _bic_loglik(val: float, df: float, n: float | None) -> float:
    """``BIC.logLik``: ``-2 * logLik + df * log(nobs)``; ``nobs.logLik``
    refuses a logLik without the attribute."""
    if n is None:
        raise ValueError('no "nobs" attribute is available')
    return -2.0 * val + df * math.log(n)

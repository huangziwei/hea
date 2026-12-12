"""R's ``lm`` / ``aov`` "extras" — the diagnostics-and-least-squares periphery
of ``stats`` that sits just outside the core ``lm`` / ``glm`` fit:

* **Model accessors** — ``sigma`` (``vcov.R``), ``cov2cor`` (``cor.R``),
  ``weighted.residuals`` (``lm.influence.R``).
* **Influence table** — ``covratio`` and ``influence.measures`` (the
  ``infmat`` / ``is.inf`` bundle, ``lm.influence.R``), over ``lm.influence``
  (:func:`hea.R.diagnostics.influence`).
* **Standalone least squares** — ``lsfit`` / ``ls.diag`` / ``ls.print``
  (``lsfit.R``), the pre-``lm`` QR interface. Built directly on
  :func:`hea.R.linalg.Cdqrls` (the same ``dqrls`` LINPACK kernel ``lm.fit``
  uses) and :func:`hea.R.linalg.dqrsl` (``qr.qy`` for the hat diagonal), so
  the fit inherits the documented ≤2-ulp lm-QR/FMA residual and the diagnostics
  match R's ``ls.diag`` exactly.
* **Design replication counts** — ``replications`` (``model.tables.R``),
  self-contained over hea's formula expander (no fitted model needed).
* **Projections** — ``proj`` (``proj.R``'s ``proj.lm``): the fitted values
  split into each term's part, from the fit's QR and effects.
* **Aliasing** — ``alias`` (``aov.R``'s ``alias.lm``): the aliased
  coefficients as combinations of the others, printed as MASS's
  ``fractions``, and the partial correlations of the estimates.
* **Full coefficients** — ``dummy_coef`` (``dummy.coef.R``'s
  ``dummy.coef.lm``): each term's effect at every level of its factors.

Faithful to base R 4.6.0; verified against live ``Rscript``.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl

from .._rformat import NA_REAL
from .._rlinalg import r_matprod, r_qr_qy, r_solve, r_tcrossprod
from .._rpow import _rpow
from .._rsum import r_colsums, r_rowsums, r_sum
from .diagnostics import influence
from .linalg import Cdqrls
from .model_generics import coef, deviance, nobs, residuals, weights

__all__ = [
    "Alias",
    "DummyCoef",
    "Infl",
    "alias",
    "cov2cor",
    "covratio",
    "dummy_coef",
    "influence_measures",
    "ls_diag",
    "ls_print",
    "lsfit",
    "proj",
    "replications",
    "sigma",
    "weighted_residuals",
]


def cov2cor(V):
    """R: ``cov2cor(V)`` — covariance matrix → correlation matrix.

    ``r[i,j] = V[i,j] / sqrt(V[i,i]·V[j,j])`` with the diagonal forced to
    exactly 1 (``cor.R``). Non-positive / NA variances give ``NaN`` rows and a
    warning, as in R. Accepts any square array-like; returns an ``ndarray``.
    """
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.shape[0] != V.shape[1]:
        raise ValueError("'V' is not a square numeric matrix")
    p = V.shape[0]
    D = np.diag(V).copy()
    pos = (~np.isnan(D)) & (D > 0)
    Is = np.empty(p, dtype=float)
    Is[pos] = np.sqrt(1.0 / D[pos])
    Is[~pos] = np.nan
    if (not pos.all()) or (not np.all(np.isfinite(Is))):
        warnings.warn(
            "diag(V) had non-positive or NA entries; "
            "the non-finite result may be dubious",
            stacklevel=2,
        )
    r = Is[:, None] * V * Is[None, :]  # D %*% V %*% D, D = diag(Is)
    if p:
        np.fill_diagonal(r, 1.0)  # exact in diagonal
    return r


def _is_mlm(object) -> bool:
    """True for hea's multivariate lm (``cbind(...)`` response)."""
    return hasattr(object, "_mlm_models")


def sigma(object, use_fallback=True):
    """R: ``sigma(object)`` — the residual scale of an ``lm``/``glm``-like fit.

    * ``sigma.default`` — ``sqrt(deviance / (nobs − #non-NA coef))``
      (``vcov.R``); for an ``lm`` this is exactly ``summary(m)$sigma``.
    * ``sigma.glm`` — ``sqrt(summary(object)$dispersion)``: for a glm
      ``summary.glm``'s (1 for binomial/poisson, the Pearson estimate
      otherwise); for a gam or bam ``summary.gam``'s, mgcv's ``sig2``.
    * ``sigma.mlm`` — per-response ``sqrt(colSums(resid²) / df.residual)``.
    * ``sigma.merMod`` — lme4's: ``sigmaREML`` for a REML fit, else
      ``sigmaML``, or 1 for a GLMM whose family has no scale.
    """
    cls = object.__class__.__name__
    if _is_mlm(object):  # sigma.mlm, over the fit's residuals (not naresid's)
        R = object._mlm_residual_matrix()
        dfres = float(object.df_residual)
        return np.sqrt(r_colsums(R * R) / dfres)
    if cls == "glm":  # sigma.glm
        return float(np.sqrt(object._summary_dispersion()))
    if cls in ("gam", "bam"):  # sigma.glm
        return float(np.sqrt(object.sigma_squared))
    if cls == "gmm":  # sigma.merMod
        return float(object.sigma)
    cf = np.asarray(coef(object), dtype=float).reshape(-1)  # sigma.default
    k = int(np.sum(~np.isnan(cf)))
    return float(np.sqrt(deviance(object) / (nobs(object) - k)))


def _is_glm_like(object) -> bool:
    return object.__class__.__name__ in ("glm", "gam", "bam")


def weighted_residuals(obj, drop0=True):
    """R: ``weighted.residuals(obj, drop0=TRUE)`` (``lm.influence.R``).

    Working residuals scaled by ``sqrt`` of the working weights; for an ``lm``
    that is the response residual times ``sqrt(prior weight)`` (unchanged when
    unweighted). With ``drop0=True`` the zero-(prior-)weight rows are dropped.
    """
    if _is_mlm(obj):
        return obj._mlm_weighted_residuals(drop0)
    if hasattr(obj, "_weighted_residuals"):
        return obj._weighted_residuals(drop0)
    if _is_glm_like(obj):
        w = getattr(obj, "w", None)  # IRLS working weights
        r = np.asarray(residuals(obj, type="working"), dtype=float)
        if w is not None:
            r = r * np.sqrt(np.asarray(w, dtype=float))
        w = getattr(obj, "_prior_w", None)  # prior weights
    else:  # lm
        w = weights(obj)
        r = np.asarray(residuals(obj), dtype=float)
        if w is not None:
            r = r * np.sqrt(np.asarray(w, dtype=float))
    if drop0 and w is not None:
        w = np.asarray(w, dtype=float)
        r = r[w != 0]
    return r


def _qr_list(model) -> dict:
    """``qr.lm(model)``; an mlm's responses share one."""
    if _is_mlm(model):
        return model._mlm_models[model._response_names[0]]._qr_list()
    return model._qr_list()


def covratio(model, infl=None, res=None):
    """R: ``covratio(model, infl, res)`` (``lm.influence.R``):
    ``1/(omh*(((n - p - 1) + e*^2)/(n - p))^p)`` with ``omh = 1 - hat``,
    ``n = nrow(qr)``, ``p`` the rank and ``e* = res/(sigma_i*sqrt(omh))``
    (``sigma(model)`` in place of ``sigma_i`` for a glm with a fixed
    dispersion; infinite values NaN); ``infl`` defaults to
    ``lm.influence(model, do.coef = FALSE)`` and ``res`` to the weighted
    residuals. An mlm gives an ``n x q`` array.
    """
    from ..models.glm import _est_disp
    from .diagnostics import (
        _QR_LM_STOP,
        _is_glm,
        _is_mgcv,
        _mgcv_lm_influence,
        _sigma_glm,
    )

    if _is_mgcv(model):
        # nrow(qr.lm(model)$qr): qr.lm stops on a gam; a bam's qr has no $qr,
        # and lm.influence stops next
        if model.__class__.__name__ != "bam":
            raise ValueError(_QR_LM_STOP)
        _mgcv_lm_influence(model)
    if infl is None:
        infl = model.lm_influence(do_coef=False)
    if res is None:
        res = weighted_residuals(model)
    res = np.asarray(res, dtype=float)
    n = int(np.shape(_qr_list(model)["qr"])[0])
    p = int(model.rank)
    omh = 1 - np.asarray(infl["hat"], dtype=float)
    if res.ndim == 2:  # an mlm: the hat recycled over the responses
        omh = omh[:, None]
    if _is_glm(model) and not _est_disp(model.family):
        s = _sigma_glm(model)
    else:
        s = np.asarray(infl["sigma"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        e_star = res / (s * np.sqrt(omh))
        e_star[np.isinf(e_star)] = np.nan
        return 1 / (omh * _rpow(((n - p - 1) + e_star * e_star) / (n - p), p))


class Infl:
    """R's ``"infl"`` object — result of :func:`influence_measures`.

    * ``infmat`` — an ``n × (p+4)`` polars DataFrame: the standardized
      ``dfb.*`` columns, then ``dffit``, ``cov.r``, ``cook.d``, ``hat``. For
      an mlm, R's ``n × q × (p+4)`` array, a numpy array whose axes
      ``dimnames`` names (rows, responses, measures).
    * ``is_inf`` — the same shape, flagging each measure that crosses R's
      cut-off: a boolean DataFrame with nulls, or for an mlm an object array
      of ``True``, ``False`` and ``None`` where R's flag is NA.
    * ``call`` — the model's call as ``deparse`` writes it (its lines
      joined by spaces, as ``cat`` prints them).
    * ``row_names`` — the model frame's row names.
    """

    def __init__(
        self,
        infmat,
        is_inf,
        call: str,
        row_names: list[str] | None = None,
        dimnames: tuple | None = None,
    ):
        self.infmat = infmat
        self.is_inf = is_inf
        self.call = call
        n = infmat.shape[0]
        self.row_names = (
            row_names if row_names is not None else [str(i + 1) for i in range(n)]
        )
        self.dimnames = dimnames

    def _flags(self) -> np.ndarray:
        """``is.inf`` as an array, NA as ``False`` (``na.rm`` in ``any``)."""
        if self.dimnames is None:
            return self.is_inf.fill_null(False).to_numpy().astype(bool)
        return np.vectorize(
            lambda v: bool(v) if v is not None else False, otypes=[bool]
        )(self.is_inf)

    def _columns(self) -> tuple[list[str], np.ndarray]:
        """The column names and values ``data.frame(infmat)`` gives: an mlm's
        array as ``as.data.frame.array`` lays it out, a column per response
        and measure, the responses varying fastest, named ``response.measure``."""
        if self.dimnames is None:
            return list(self.infmat.columns), self.infmat.to_numpy()
        n, q, m = self.infmat.shape
        _, resp, meas = self.dimnames
        names = [f"{r}.{v}" for v in meas for r in resp]
        return names, self.infmat.reshape(n, q * m, order="F")

    def _print_text(self, digits: int = 3, max_print: int = 99999) -> str:
        """``print.infl``: the call, then ``print.data.frame`` of ``infmat``
        with the ``inf`` column (``*`` where any measure is influential):
        each column formatted on its own at ``digits``, printed
        right-justified, rows past ``max.print %/% ncol`` left out with
        R's note."""
        from .._rformat import r_format_num, r_make_names, r_print_string_matrix

        star = self._flags().reshape(self.infmat.shape[0], -1).any(axis=1)
        out = ["Influence measures of\n\t " + self.call + " :\n\n"]
        names, M = self._columns()
        names = r_make_names([*names, "inf"], unique=True)
        n = M.shape[0]
        ncol = M.shape[1] + 1
        n0 = max_print // ncol
        nshow = min(n, n0)
        cols = [r_format_num(M[:nshow, j], digits=digits) for j in range(M.shape[1])]
        cols.append(["*" if v else " " for v in star[:nshow]])
        cells = [[col[i] for col in cols] for i in range(nshow)]
        out.append(
            r_print_string_matrix(
                cells,
                self.row_names[:nshow],
                names,
                right=True,
                max_print=max_print,
            )
        )
        if n0 < n:
            out.append(
                f" [ reached 'max' / getOption(\"max.print\") -- omitted {n - n0} rows ]\n"
            )
        return "".join(out)

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

    def summary(self, digits: int = 2) -> InflSummary:
        """``summary.infl``: the rows with a measure past its cut-off, each
        value ``round``ed to ``digits`` and formatted as one vector, a
        flagged one suffixed ``_*``; for an mlm a slice per measure."""
        return InflSummary(self, digits)


class InflSummary:
    """What ``summary.infl`` prints, ``__repr__``; ``imat`` is the rows of
    ``infmat`` it prints (empty when none are influential)."""

    def __init__(self, infl: Infl, digits: int = 2):
        from .._rformat import r_format_num, r_print_string_matrix
        from .nmath import fround_vec

        flags = infl._flags()
        n = infl.infmat.shape[0]
        star = flags.reshape(n, -1).any(axis=1)
        out = ["Potentially influential observations of\n\t " + infl.call + " :\n"]
        mat = infl.infmat if infl.dimnames is not None else infl.infmat.to_numpy()
        self.imat = mat[star]
        if not star.any():
            out.append("NONE\n")
            self.text = "".join(out)
            return
        rows = [nm for nm, k in zip(infl.row_names, star, strict=True) if k]
        imat = self.imat
        flat = imat.ravel(order="F")
        ch = r_format_num(fround_vec(flat, digits))
        tag = flags[star].ravel(order="F")
        cells = np.array(
            [c + ("_*" if t else "") for c, t in zip(ch, tag, strict=True)],
            dtype=object,
        ).reshape(imat.shape, order="F")
        out.append("\n")
        if infl.dimnames is None:
            out.append(
                r_print_string_matrix(
                    cells.tolist(), rows, list(infl.infmat.columns), right=False
                )
            )
        else:
            _, resp, meas = infl.dimnames
            for k, v in enumerate(meas):
                out.append(f", , {v}\n\n")
                out.append(
                    r_print_string_matrix(cells[:, :, k].tolist(), rows, list(resp))
                )
                out.append("\n")
        self.text = "".join(out)

    def __repr__(self) -> str:
        return self.text.removesuffix("\n")


def _model_row_names(model, n: int) -> list[str]:
    """The row names of ``n`` rows of an influence measure: those of the
    fitted rows of nonzero prior weight (``weighted.residuals``' ``drop0``),
    spread by ``naresid.exclude`` under ``na.exclude``: in order over the
    places the ``na.action`` does not name, its names at the places it
    does."""
    w = getattr(model, "_w", None)
    if w is None:
        w = getattr(model, "_prior_w", None)
    if w is None and _is_mlm(model):
        w = model._mlm_models[model._response_names[0]].weights
    rows = [
        str(int(i) + 1)
        for k, i in enumerate(model._frame_rows)
        if w is None or w[k] != 0
    ]
    act = getattr(model, "_na_action", None)
    if act is None or act.kind != "exclude" or n == len(rows):
        return rows
    slots = np.ones(n, dtype=bool)
    slots[act.omit[act.omit < n]] = False
    full = np.empty(n, dtype=object)
    full[slots] = np.resize(np.asarray(rows, dtype=object), int(slots.sum()))
    for j, nm in zip(act.omit, act.names, strict=True):
        if j < n:
            full[j] = nm
    return [str(v) for v in full]


def _is_influential(infmat: np.ndarray, n: int) -> list[np.ndarray]:
    """``is.influential``: per measure of ``infmat`` along its last axis
    (``k`` dfbetas, then dffit, cov.r, cook.d, hat) whether it passes R's
    cut-off, as values 1/0 with NaN where R's comparison is NA."""
    from .distributions import pf

    k = infmat.shape[-1] - 4
    if n <= k:
        raise ValueError("too few cases i with h_ii > 0), n < k")
    absmat = np.abs(infmat)

    def gt(x, c):
        x = np.asarray(x, dtype=float)
        return np.where(np.isnan(x), np.nan, (x > c).astype(float))

    def pf_(x):
        return np.asarray(pf(x.ravel(order="F"), k, n - k), dtype=float).reshape(
            x.shape, order="F"
        )

    cols = [gt(absmat[..., j], 1) for j in range(k)]
    cols.append(gt(absmat[..., k], 3 * math.sqrt(k / (n - k))))
    cols.append(gt(np.abs(1 - infmat[..., k + 1]), (3 * k) / (n - k)))
    cols.append(gt(pf_(infmat[..., k + 2]), 0.5))
    cols.append(gt(infmat[..., k + 3], (3 * k) / n))
    return cols


def influence_measures(model, infl=None):
    """R: ``influence.measures(model, infl = influence(model))``
    (``lm.influence.R``) for an ``lm``, a ``glm`` or an mlm.

    ``infmat``: the ``dfbetas`` (``coefficients / outer(sigma,
    sqrt(diag(chol2inv(qr, rank))))``, columns ``dfb.`` plus the
    abbreviated coefficient names), ``dffit``, ``cov.r`` (``(sigma/s)^(2p)
    / (1 - hat)``), ``cook.d`` (from the Pearson residuals and the
    dispersion for a glm) and ``hat``, infinite values NaN, with ``s`` the
    root mean square of the weighted residuals (over every response of an
    mlm). ``is_inf`` flags each value past R's cut-off (null where R's
    comparison is NA). An mlm's are ``n x q x (p+4)`` arrays. Returns an
    :class:`Infl`.
    """
    from .._rformat import r_abbreviate
    from .._rlinalg import r_chol2inv
    from .diagnostics import _is_mgcv, _mgcv_qr_chol2inv
    from .model_generics import df_residual

    if _is_mgcv(model):
        # weighted.residuals, then chol2inv(qr.lm(model)$qr, ...)
        model.residuals_of("working")
        _mgcv_qr_chol2inv(model)
    mlm = _is_mlm(model)
    if infl is None:
        infl = influence(model)
    p = int(model.rank)
    e = np.asarray(weighted_residuals(model), dtype=float)
    ee = e.ravel(order="F")
    ee = ee[~np.isnan(ee)]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = float(np.sqrt(np.float64(r_sum(ee * ee)) / df_residual(model)))
    mqr = _qr_list(model)
    xxi = r_chol2inv(mqr["qr"], mqr["rank"])
    si = np.asarray(infl["sigma"], dtype=float)
    h = np.asarray(infl["hat"], dtype=float)
    if mlm:  # aperm(coefficients, c(1, 3, 2)); the hat recycled over responses
        cf = np.transpose(infl["coefficients"], (0, 2, 1))
        hh = h[:, None]
        sd = si[:, :, None] * np.sqrt(np.diag(xxi))[None, None, :]
    else:
        cf = infl["coefficients"].to_numpy()
        hh = h
        sd = si[:, None] * np.sqrt(np.diag(xxi))[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        dfbetas = cf / sd
        dffits = e * np.sqrt(hh) / (si * (1 - hh))
        dffits[np.isinf(dffits)] = np.nan
        cov_ratio = _rpow(si / s, 2 * p) / (1 - hh)
        if model.__class__.__name__ == "glm":
            x = infl["pear.res"] / (1 - h)
            cooks_d = (x * x) * h / (np.float64(model._summary_dispersion()) * p)
        else:
            x = e / (s * (1 - hh))
            cooks_d = ((x * x) * hh) / p
    est = model._mlm_models[model._response_names[0]] if mlm else model
    estimable = est._estimable_names()
    vn = ["1_" if v == "(Intercept)" else v for v in estimable]
    names = [f"dfb.{a}" for a in r_abbreviate(vn)]
    names += ["dffit", "cov.r", "cook.d", "hat"]
    rows = _model_row_names(model, e.shape[0])
    call = " ".join(model._call_lines())
    if mlm:
        n, q = e.shape
        M = np.empty((n, q, p + 4))
        M[:, :, :p] = dfbetas
        M[:, :, p] = dffits
        M[:, :, p + 1] = cov_ratio
        M[:, :, p + 2] = cooks_d
        M[:, :, p + 3] = np.broadcast_to(hh, (n, q))
        M[np.isinf(M)] = np.nan
        flags = _is_influential(M, int(np.count_nonzero(h > 0)))
        is_inf = np.empty(M.shape, dtype=object)
        for j, f in enumerate(flags):
            is_inf[:, :, j] = np.where(np.isnan(f), None, f.astype(bool))
        return Infl(M, is_inf, call, rows, (rows, list(model._response_names), names))
    M = np.column_stack([dfbetas, dffits, cov_ratio, cooks_d, h])
    M[np.isinf(M)] = np.nan
    flags = _is_influential(M, int(np.count_nonzero(h > 0)))
    infmat = pl.DataFrame({c: M[:, i] for i, c in enumerate(names)})
    is_inf = pl.DataFrame(
        {
            c: pl.Series(c, [None if np.isnan(v) else bool(v) for v in f], pl.Boolean)
            for c, f in zip(names, flags, strict=True)
        }
    )
    return Infl(infmat, is_inf, call, rows)


def _as_matrix(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a


def lsfit(x, y, wt=None, intercept=True, tolerance=1e-7, yname=None):
    """R: ``lsfit(x, y, wt, intercept, tolerance)`` (``lsfit.R``).

    Least-squares fit via the ``dqrls`` QR (same LINPACK kernel as ``lm.fit``).
    Returns a dict mirroring R's list: ``coefficients`` (named by the design
    columns, ``Intercept`` prepended when ``intercept=True``), ``residuals``,
    optional ``wt``, ``intercept``, and a ``qr`` sub-dict (``qt``/``qr``/
    ``qraux``/``rank``/``pivot``/``tol``) that :func:`ls_diag` / :func:`ls_print`
    consume. ``x`` may be a vector or matrix; a single-column ``x`` is named
    ``"X"`` (else ``X1``, ``X2``, …) when it has no column names.
    """
    xcols = list(x.columns) if isinstance(x, pl.DataFrame) else None
    x = _as_matrix(x)
    y = _as_matrix(y)
    ncx0 = x.shape[1]
    if xcols is not None:
        xnames = xcols
    else:
        xnames = [f"X{i + 1}" for i in range(ncx0)] if ncx0 > 1 else ["X"]
    if intercept:
        x = np.column_stack([np.ones(x.shape[0]), x])
        xnames = ["Intercept"] + xnames

    if isinstance(yname, str):
        yname = [yname]
    if yname is None and y.shape[1] > 1:
        yname = [f"Y{i + 1}" for i in range(y.shape[1])]

    # complete.cases: NA and NaN are missing; Inf is not, and Cdqrls stops on it
    good = ~np.any(np.isnan(x), axis=1) & ~np.any(np.isnan(y), axis=1)
    if wt is not None:
        wt = np.asarray(wt, dtype=float)
        good = good & ~np.isnan(wt)
    dimy = y.shape
    if not good.all():
        ndel = int(np.sum(~good))
        warnings.warn(
            f"{ndel} missing value{'s' if ndel != 1 else ''} deleted", stacklevel=2
        )
        x = x[good]
        y = y[good]
        if wt is not None:
            wt = wt[good]

    nrx, ncx = x.shape
    nry, ncy = y.shape
    if nry != nrx:
        xs = "case (row)" if nrx == 1 else "cases (rows)"
        ys = "case (row)" if nry == 1 else "cases (rows)"
        raise ValueError(f"'X' matrix has {nrx} {xs}, 'Y' has {nry} {ys}")
    if nry < ncx:
        cs = "case" if nry == 1 else "cases"
        vs = "variable" if ncx == 1 else "variables"
        raise ValueError(f"only {nry} {cs}, but {ncx} {vs}")

    invmult = None
    xzero = yzero = None
    if wt is not None:
        if np.any(wt < 0):
            raise ValueError("negative weights not allowed")
        if wt.size != nry:
            raise ValueError(
                f"number of weights = {wt.size} should equal {nry} "
                "(number of responses)"
            )
        wtmult = np.sqrt(wt)
        if np.any(wt == 0):
            xzero = x[wt == 0]
            yzero = y[wt == 0]
        x = x * wtmult[:, None]
        y = y * wtmult[:, None]
        invmult = 1.0 / np.where(wt == 0, 1.0, wtmult)

    z = Cdqrls(x, y, tolerance)
    coefs = np.asarray(z["coefficients"], dtype=float).reshape(ncx, ncy, order="F")
    resid_w = np.asarray(z["residuals"], dtype=float).reshape(nry, ncy, order="F")
    rank = z["rank"]
    pivot = z["pivot"]
    qraux = z["qraux"]
    qr_factor = np.asarray(z["qr"]).reshape(nrx, ncx)
    effects = np.asarray(z["effects"], dtype=float)

    resids = np.full(dimy, NA_REAL)
    if wt is not None:
        if np.any(wt == 0):
            fitted_zeros = r_matprod(xzero, coefs)
            resid_w[wt == 0, :] = yzero - fitted_zeros
        resid_w = resid_w * invmult[:, None]
    resids[good, :] = resid_w

    coef_names = list(xnames)
    if dimy[1] == 1 and yname is None:
        resids = resids.reshape(-1)
        coef_out = _NamedVec(coef_names, coefs[:, 0])
    else:
        coef_out = coefs

    qr_colnames = list(coef_names)
    if rank != ncx:
        qr_colnames = [qr_colnames[int(j) - 1] for j in pivot]
        warnings.warn("'X' matrix was collinear", stacklevel=2)

    qr_obj = {
        "qt": effects.reshape(-1) if ncy == 1 else effects,
        "qr": qr_factor,
        "qraux": qraux,
        "rank": rank,
        "pivot": pivot,
        "tol": tolerance,
        "qr_colnames": qr_colnames,
    }
    out = {
        "coefficients": coef_out,
        "residuals": resids,
        "intercept": intercept,
        "qr": qr_obj,
        # colnames(residuals): none for one unnamed response
        "_ynames": None if (dimy[1] == 1 and yname is None) else list(yname),
    }
    if wt is not None:
        wfull = np.full(dimy[0], NA_REAL)
        wfull[good] = wt
        out["wt"] = wfull
    return out


class _NamedVec(dict):
    """Minimal ordered name→value vector (``lsfit`` coefficients)."""

    def __init__(self, names, values):
        super().__init__(zip(names, [float(v) for v in values]))
        self._names = list(names)
        self._values = np.asarray(values, dtype=float)

    @property
    def values(self):
        return self._values

    def to_numpy(self):
        return self._values


def ls_diag(ls_out):
    """R: ``ls.diag(ls.out)`` (``lsfit.R``) — diagnostics from an :func:`lsfit`.

    Returns a dict: ``std.dev`` (residual σ), ``hat`` (leverage), ``std.res``
    (internally studentized), ``stud.res`` (externally studentized), ``cooks``,
    ``dfits``, ``correlation`` / ``cov.scaled`` / ``cov.unscaled`` (coefficient
    covariance) and ``std.err``. A single response without a name (vector
    residuals) returns vectors (R's ``as.vector`` collapse). The hat diagonal is ``rowSums(qr.qy(qr,
    rbind(diag(p), 0))^2)`` and the unscaled covariance
    ``tcrossprod(solve(R))``, each through R's own routine.
    """
    resids = _as_matrix(ls_out["residuals"])
    d0 = resids.shape
    qr_obj = ls_out["qr"]

    # complete.cases: NA and NaN are missing, Inf is not
    good = ~np.any(np.isnan(resids), axis=1)
    wt = ls_out.get("wt")
    if wt is not None:
        good = good & ~np.isnan(np.asarray(wt, dtype=float))
    if not good.all():
        warnings.warn("missing observations deleted", stacklevel=2)
        resids = resids[good]
    if wt is not None:
        wt = np.asarray(wt, dtype=float)
        if np.any(wt[good] == 0):
            warnings.warn(
                "observations with 0 weight not used in calculating standard deviation",
                stacklevel=2,
            )
        resids = resids * np.sqrt(wt[good])[:, None]

    p = int(qr_obj["rank"])
    n = resids.shape[0]
    hatdiag = np.full(d0[0], NA_REAL)
    ncy = resids.shape[1]

    e_basis = np.zeros((n, p))
    e_basis[:p, :] = np.eye(p)
    q = r_qr_qy(qr_obj, e_basis)
    hatdiag[good] = r_rowsums(q * q)

    stddev = np.sqrt(r_colsums(resids * resids) / (n - p))
    stddevmat = np.broadcast_to(stddev, (int(np.sum(good)), ncy))
    hg = hatdiag[good]
    stdres = np.full(d0, NA_REAL)
    studres = np.full(d0, NA_REAL)
    dfits = np.full(d0, NA_REAL)
    cooks = np.full(d0, NA_REAL)
    sr = resids / (np.sqrt(1 - hg)[:, None] * stddevmat)
    stdres[good] = sr
    studres[good] = (sr * stddevmat) / np.sqrt(
        ((n - p) * stddevmat**2 - resids**2 / (1 - hg)[:, None]) / (n - p - 1)
    )
    dfits[good] = np.sqrt(hg / (1 - hg))[:, None] * studres[good]
    cooks[good] = ((sr**2 * hg[:, None]) / p) / (1 - hg)[:, None]

    R = np.asarray(qr_obj["qr"], dtype=float)[:p, :p].copy()
    R[np.tril_indices(p, -1)] = 0.0
    covmat_unscaled = r_tcrossprod(r_solve(R))
    covmat_scaled = r_sum(stddev * stddev) * covmat_unscaled
    dg = np.diag(covmat_scaled)
    cormat = covmat_scaled / np.sqrt(np.outer(dg, dg))
    stderr = np.outer(np.sqrt(np.diag(covmat_unscaled)), stddev)

    # a single response without a name (lsfit's vector residuals) collapses
    if ncy == 1 and np.ndim(ls_out["residuals"]) == 1:
        stdres = stdres.reshape(-1)
        cooks = cooks.reshape(-1)
        studres = studres.reshape(-1)
        dfits = dfits.reshape(-1)
        stddev = float(stddev[0])
    return {
        "std.dev": stddev,
        "hat": hatdiag,
        "std.res": stdres,
        "stud.res": studres,
        "cooks": cooks,
        "dfits": dfits,
        "correlation": cormat,
        "std.err": stderr,
        "cov.scaled": covmat_scaled,
        "cov.unscaled": covmat_unscaled,
    }


def ls_print(ls_out, digits=4, print_it=True):
    """R: ``ls.print(ls.out, digits, print.it)`` (``lsfit.R``).

    Regression-summary tables for an :func:`lsfit`. Returns a dict with
    ``summary`` (RSE / R² / F / dfs / p, ``rows`` the response names or
    ``None`` where R has none) and ``coef.table`` (one entry per response:
    Estimate / Std.Err / t-value / Pr(>|t|), keyed by the response name, or
    by position without one). With ``print_it=True`` each response is
    written to stdout as R writes it: the summary lines through
    ``format(round(., digits))``, then ``print(round(coef.table, digits))``.
    """
    import sys

    from .._rformat import r_format_num, r_print_matrix
    from .distributions import pf, pt
    from .nmath import fround_vec

    resids = _as_matrix(ls_out["residuals"])
    wt = ls_out.get("wt")
    if wt is not None:
        wt = np.asarray(wt, dtype=float)
        if np.any(wt == 0):
            warnings.warn("observations with 0 weights not used", stacklevel=2)
        resids = resids * np.sqrt(wt)[:, None]
    n = resids.shape[0] - np.sum(np.isnan(resids), axis=0).astype(float)
    lsqr = ls_out["qr"]
    p = int(lsqr["rank"])
    qt = np.asarray(lsqr["qt"], dtype=float)

    if ls_out["intercept"]:
        if qt.ndim == 2:
            q1 = qt[1:, :]
            totss = r_colsums(q1 * q1)
        else:
            totss = np.array([r_sum(qt[1:] * qt[1:])])
        degfree = p - 1.0
    else:
        q = _as_matrix(qt)
        totss = r_colsums(q * q)
        degfree = float(p)

    resss = r_colsums(resids * resids, na_rm=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        resse = np.sqrt(resss / (n - p))
        regss = totss - resss
        rsquared = regss / totss
        fstat = (regss / degfree) / (resss / (n - p))
    pvalue = np.asarray(pf(fstat, degfree, n - p, lower_tail=False), dtype=float)
    ynames = ls_out.get("_ynames")

    mat = _as_matrix(np.asarray(lsqr["qr"], dtype=float)[:p, :p]).copy()
    mat[np.tril_indices(p, -1)] = 0.0
    uVar = np.diag(r_tcrossprod(r_solve(mat))).copy()

    m_y = resids.shape[1]
    coef_in = ls_out["coefficients"]
    coef_arr = (
        coef_in.to_numpy().reshape(-1, 1)
        if isinstance(coef_in, _NamedVec)
        else _as_matrix(coef_in)
    )
    xnames = lsqr["qr_colnames"]
    cols = ["Estimate", "Std.Err", "t-value", "Pr(>|t|)"]
    coef_table = {}
    for i in range(m_y):
        se = np.sqrt((resss[i] / (n[i] - p)) * uVar)
        est = coef_arr[:, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            tval = est / se
        pv = 2 * np.asarray(pt(np.abs(tval), n[i] - p, lower_tail=False))
        tbl = np.column_stack([est, se, tval, pv])
        key = ynames[i] if ynames is not None else i + 1
        coef_table[key] = {"rows": xnames, "cols": cols, "values": tbl}
        if print_it:
            out = sys.stdout
            if m_y > 1:
                out.write(f"Response: {ynames[i]} \n\n")

            def fmt(v):
                return r_format_num([v])[0]

            out.write(
                f"Residual Standard Error={fmt(fround_vec(resse[i], digits))}"
                f"\nR-Square={fmt(fround_vec(rsquared[i], digits))}"
                f"\nF-statistic (df={fmt(degfree)}, {fmt(n[i] - p)})="
                f"{fmt(fround_vec(fstat[i], digits))}"
                f"\np-value={fmt(fround_vec(pvalue[i], digits))}\n\n"
            )
            out.write(r_print_matrix(fround_vec(tbl, digits), xnames, cols))
            out.write("\n\n")
    return {
        "summary": {
            "rows": ynames,
            "resse": resse,
            "rsquared": rsquared,
            "fstat": fstat,
            "df1": degfree,
            "df2": n - p,
            "pvalue": pvalue,
        },
        "coef.table": coef_table,
    }


def replications(formula, data):
    """R: ``replications(formula, data)`` (``model.tables.R``).

    Number of replications of each term in an experimental-design formula. For
    a balanced design returns a name→count dict (R's ``unlist``); if any term
    is unbalanced the whole result is a dict whose unbalanced entries are the
    full cross-tabulation of counts (R returns a list). Non-factor terms are
    ignored with a warning, as in R.
    """
    from ..formula import Name, expand, parse

    f = parse(formula) if isinstance(formula, str) else formula
    ef = expand(f, data_columns=list(data.columns))
    terms = [t for t in ef.terms if t.atoms]  # drop intercept
    labels = [t.label for t in terms]

    def is_factor(colname):
        if colname not in data.columns:
            return False
        dt = data.schema[colname]
        return dt in (pl.Categorical, pl.String, pl.Utf8) or isinstance(dt, pl.Enum)

    z = {}
    for term, label in zip(terms, labels):
        if label.startswith("Error"):
            continue
        select = []
        for a in term.atoms:
            if isinstance(a, Name):
                if a.ident not in select:
                    select.append(a.ident)
            else:
                select = None
                break
        if select is None:
            continue
        notfac = [v for v in select if not is_factor(v)]
        if notfac:
            warnings.warn("non-factors ignored: " + ", ".join(notfac), stacklevel=2)
            continue
        if select:
            tble = data.group_by(select).agg(pl.len().alias("__n__"))
            counts = tble["__n__"].to_numpy()
            level_sets = [sorted(data[v].unique().to_list()) for v in select]
            ncell = int(np.prod([len(s) for s in level_sets]))
            nrep = np.unique(counts)
            if len(nrep) > 1 or len(counts) < ncell:
                grid = {tuple(row[:-1]): row[-1] for row in tble.iter_rows()}
                z[label] = _fill_grid(level_sets, [], grid, single=len(select) == 1)
            else:
                z[label] = int(nrep[0])
        else:
            z[label] = 0
    return z


def _fill_grid(level_sets, prefix, grid, *, single):
    """Enumerate the full factor-combination grid (counts, 0-filled)."""
    out = {}

    def rec(remaining, pre):
        if not remaining:
            key = pre[0] if single else tuple(pre)
            out[key] = int(grid.get(tuple(pre), 0))
            return
        for lv in remaining[0]:
            rec(remaining[1:], pre + [lv])

    rec(level_sets, list(prefix))
    return out


class Proj:
    """R's ``proj.lm`` result, a matrix with attributes: ``x`` the
    projections (a column per term, or per coefficient with ``onedf``,
    then ``Residuals`` when the fit has residual df), ``row_names`` and
    ``columns`` its dimnames (``row_names`` ``None`` where R has none), and
    the attributes ``df`` (per column), ``formula`` (the call's, deparsed),
    ``onedf``, and ``unweighted_scale`` (``None`` for a fit without
    weights, where R sets none). ``repr`` is ``print.default``'s."""

    def __init__(self, x, row_names, columns, df, formula, onedf, unweighted_scale):
        self.x = x
        self.row_names = row_names
        self.columns = list(columns)
        self.df = list(df)
        self.formula = list(formula)
        self.onedf = bool(onedf)
        self.unweighted_scale = unweighted_scale

    def _print_text(self) -> str:
        from .._rformat import r_print_matrix, r_print_named_vector

        def lgl(v: bool) -> str:
            return f"[1] {'TRUE' if v else 'FALSE'}\n"

        out = r_print_matrix(self.x, self.row_names, self.columns)
        out += 'attr(,"df")\n' + r_print_named_vector(self.df, self.columns)
        out += 'attr(,"formula")\n' + "".join(f"{ln}\n" for ln in self.formula)
        out += 'attr(,"onedf")\n' + lgl(self.onedf)
        if self.unweighted_scale is not None:
            out += 'attr(,"unweighted.scale")\n' + lgl(self.unweighted_scale)
        return out

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def proj(object, onedf: bool = False, unweighted_scale: bool = False) -> Proj:
    """R's ``proj.lm`` for an lm or glm fit: the projections of the
    response onto the fit's terms. ``proj.default``'s
    ``qr.Q(qr, Dvec = c(effects[1:rank], 0, ...))`` gives a column per
    coefficient (``onedf``), summed over each term's columns otherwise
    (``prj %*% 1``); the residuals (weighted by ``sqrt`` of the fit's
    weights, a glm's working ones, unless ``unweighted_scale``, which
    instead divides the projections by them) are the last column when
    there are residual df. An mlm, and a fit without a QR, are R's
    errors."""
    from ..formula import deparse_lines, parse
    from ..models.gam import gam
    from ..models.glm import glm

    if _is_mlm(object):
        raise ValueError("'proj' is not implemented for multiple responses")
    is_glm = isinstance(object, glm)
    rank = int(object.rank)
    resid = np.asarray(
        object._fit["residuals"] if is_glm else object._residuals_arr, dtype=float
    )
    wt = object._fit["weights"] if is_glm else object.weights
    wt = None if wt is None else np.asarray(wt, dtype=float)
    row_names = [str(int(i) + 1) for i in object._frame_rows]
    result = None
    rows = None
    df: list[float] = []
    cols: list[str] = []
    if rank > 0:
        if isinstance(object, gam):
            raise ValueError("argument does not include a 'qr' component")
        q = object._qr_list()
        eff = np.asarray(
            object._fit["effects"] if is_glm else object.effects, dtype=float
        )
        n, p = q["qr"].shape
        rb = np.concatenate([eff[:rank], np.zeros(n - rank)])
        ncols = min(n, p)
        D = np.zeros((n, ncols))
        D[np.arange(ncols), np.arange(ncols)] = rb[:ncols]
        prj = r_qr_qy(q, D)[:, :rank]
        pivot = np.asarray(q["pivot"], dtype=int)
        names = getattr(object, "_full_names", None) or list(object.column_names)
        if onedf:
            df = [1.0] * rank
            result = prj
            cols = [names[j - 1] for j in pivot[:rank]]
            rows = row_names
        else:
            asgn = np.asarray(object.assign)[pivot[:rank] - 1]
            uasgn = list(dict.fromkeys(asgn.tolist()))
            nmeffect = ["(Intercept)", *object._expanded.term_labels]
            cols = [nmeffect[a] for a in uasgn]
            result = np.zeros((resid.size, len(uasgn)))
            if prj.shape[0] != resid.size:
                raise ValueError(
                    "number of items to replace is not a multiple of replacement length"
                )
            for i, a in enumerate(uasgn):
                sel = asgn == a
                df.append(float(sel.sum()))
                result[:, i] = r_matprod(prj[:, sel], np.ones((int(sel.sum()), 1)))[
                    :, 0
                ]
            rows = None
    if wt is not None and unweighted_scale and result is not None:
        result = result / np.resize(np.sqrt(wt), result.shape[0])[:, None]
    use_wt = wt is not None and not unweighted_scale
    if object.df_residuals > 0:
        res = resid * np.sqrt(wt) if use_wt else resid
        if result is None:
            result = res.reshape(-1, 1)
            cols = ["Residuals"]
        else:
            d0, d1 = result.shape
            if res.size != d0:
                raise ValueError(
                    f"dims [product {d0 * (d1 + 1)}] do not match the length of "
                    f"object [{d0 * d1 + res.size}]"
                )
            result = np.column_stack([result, res])
            cols = [*cols, "Residuals"]
        rows = row_names
        df.append(float(object.df_residuals))
    f = getattr(object, "_call_formula", None) or parse(object.formula)
    return Proj(
        result,
        rows,
        cols,
        df,
        deparse_lines(f),
        onedf,
        None if wt is None else unweighted_scale,
    )


def _rat(x, cycles: int = 10, max_denominator: int = 2000) -> np.ndarray:
    """MASS's ``.rat``: each value's continued fraction, at most ``cycles``
    terms and stopping once the remainder is at most ``1/max_denominator``,
    folded back into ``(numerator, denominator)`` rows; a non-finite
    value is its own numerator."""
    x = np.asarray(x, dtype=float).ravel(order="F")
    n = x.size
    a0 = np.zeros(n)
    b0 = np.ones(n)
    A = [b0.copy()]
    fin = np.isfinite(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = [np.floor(x)]
        r = x - B[0]
        ln = 0
        while True:
            which = fin & (r > 1 / max_denominator)
            if not which.any():
                break
            ln += 1
            if ln > cycles:
                break
            a = a0.copy()
            b = b0.copy()
            a[which] = 1
            r[which] = 1 / r[which]
            b[which] = np.floor(r[which])
            r[which] = r[which] - b[which]
            A.append(a)
            B.append(b)
        pq1 = np.column_stack([b0, a0])
        pq = np.column_stack([B[0], b0])
        for k in range(1, len(B)):
            pq0 = pq1
            pq1 = pq
            pq = B[k][:, None] * pq1 + A[k][:, None] * pq0
    pq[~fin, 0] = x[~fin]
    return pq


def _fractions(x) -> list[str]:
    """MASS's ``fractions``' ``fracs``: ``"p/q"`` from :func:`_rat`,
    ``as.character(p)`` where ``q`` is 1 (column-major order)."""
    from .._rformat import r_as_character_double

    pq = _rat(x)
    return [
        r_as_character_double(p)
        if q == 1
        else f"{r_as_character_double(p)}/{r_as_character_double(q)}"
        for p, q in pq.tolist()
    ]


class Alias:
    """R's ``alias.lm`` result (a ``"listof"``): ``Model`` the model
    formula (deparsed lines); ``Complete`` ``None`` (no aliasing) or
    ``(values, fracs, rows, cols)``, each aliased coefficient (row) as a
    combination of the others (columns), its entries as MASS's
    ``fractions``; ``Partial`` ``None`` or ``(values, rows, cols)``, the
    correlations of the estimates above the diagonal, or with
    ``partial_pattern`` the strings of R's ``mtable`` pattern in place of
    the values. ``repr`` is ``print.listof``'s."""

    def __init__(self, model, complete=None, partial=None, partial_pattern=False):
        self.Model = list(model)
        self.Complete = complete
        self.Partial = partial
        self.partial_pattern = partial_pattern

    def _print_text(self) -> str:
        from .._rformat import r_print_matrix, r_print_string_matrix

        out = "Model :\n" + "".join(f"{ln}\n" for ln in self.Model) + "\n"
        if self.Complete is not None:
            values, fracs, rows, cols = self.Complete
            mc = max(len(f) for f in fracs)
            padded = [f.rjust(mc) for f in fracs]
            nr, nc = values.shape
            cells = [[padded[i + j * nr] for j in range(nc)] for i in range(nr)]
            out += "Complete :\n" + r_print_string_matrix(cells, rows, cols) + "\n"
        if self.Partial is not None:
            values, rows, cols = self.Partial
            if self.partial_pattern:
                text = r_print_string_matrix([list(r) for r in values], rows, cols)
            else:
                text = r_print_matrix(values, rows, cols)
            out += "Partial :\n" + text + "\n"
        return out

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def _part_patt(x, names):
    """``alias.lm``'s ``PartPatt``: each entry not zapped to 0 as its sign
    (a space for positive) and ``abs(signif(x, 2))``, cut into 9 classes
    when there are more than 10 such values and all shown positive when
    there is only one; the zapped entries blank; the columns named by
    ``abbreviate`` to 3 characters of the names without their first
    ``"."``, or numbered when ``x`` has none (``names`` ``None``)."""
    from .._rformat import r_abbreviate, r_as_character_double, r_zapsmall
    from .nmath import fprec
    from .vector import cut

    x = np.array(x, dtype=float)
    z = r_zapsmall(x) != 0
    out = np.array(
        [[r_as_character_double(v) for v in row] for row in x.tolist()], dtype=object
    )
    if z.any():
        zf = z.ravel(order="F")
        xf = x.ravel(order="F")
        xx = np.abs(np.array([fprec(v, 2) for v in xf[zf]]))
        ll = len(set(xx.tolist()))
        if ll > 10:
            labs = [str(v) for v in cut(xx, 9).to_list()]
        else:
            labs = [r_as_character_double(v) for v in xx]
            if ll == 1:
                xf = np.ones_like(xf)
        sign = [" " if v > 0 else "-" for v in xf[zf]]
        flat = out.ravel(order="F")
        if ll == 1:
            flat[:] = "1"
        flat[np.flatnonzero(zf)] = [s + lab for s, lab in zip(sign, labs, strict=True)]
        out = flat.reshape(x.shape, order="F")
    out[~z] = ""
    if names is None:
        return out.tolist(), [str(j + 1) for j in range(x.shape[1])]
    cols = r_abbreviate([nm.replace(".", "", 1) for nm in names], 3)
    return out.tolist(), cols


def alias(
    object,
    data=None,
    complete: bool = True,
    partial: bool = False,
    partial_pattern: bool = False,
) -> Alias:
    """R's ``alias`` of an lm, mlm or glm fit (``alias.lm``), or of a
    formula fitted to ``data`` (``alias.formula``). ``complete``: when the
    fit is rank-deficient, ``qr.coef(qr(R11), R12)`` from the fit's QR
    triangle, transposed (a row per aliased coefficient), entries below
    ``1e-6`` set to 0. ``partial``: ``summary.lm``'s ``cov.unscaled``
    scaled to correlations, the lower triangle and diagonal and the
    entries below ``1e-6`` set to 0, dropped when nothing is left, and as
    a pattern with ``partial_pattern``."""
    from .._rlinalg import r_chol2inv, r_qr, r_qr_coef
    from ..formula import deparse_lines
    from ..models.lm import lm as _lm
    from .model_generics import qr as _qr
    from .model_selection import _lm_formula

    if isinstance(object, str):
        object = _lm(object, data)
    q = _qr(object)
    R = np.asarray(q["qr"], dtype=float)
    R = np.triu(R[: min(R.shape), :])
    rank = int(q["rank"])
    p = R.shape[1]
    m0 = object._mlm_models[object._response_names[0]] if _is_mlm(object) else object
    names = getattr(m0, "_full_names", None) or list(m0.column_names)
    piv = [names[j - 1] for j in np.asarray(q["pivot"], dtype=int)]
    comp = None
    if complete and rank != p:
        # R's ``p1 <- 1L:rank`` is c(1, 0) at rank 0: X the scalar R[1, 1]
        r1 = max(rank, 1)
        X = R[:r1, :r1]
        Y = R[:r1, r1:]
        beta12 = np.asarray(r_qr_coef(r_qr(X, 1e-7), Y), dtype=float).reshape(
            r1, Y.shape[1]
        )
        x = np.array(beta12.T)
        x[np.abs(x) < 1e-6] = 0.0
        comp = (x, _fractions(x), piv[r1:], None if r1 == 1 else piv[:rank])
    part = None
    if partial and rank > 0:
        tmp = r_chol2inv(R[:rank, :rank])
        ses = np.sqrt(np.diagonal(tmp))
        beta11 = tmp / np.outer(ses, ses)
        beta11[np.tril(np.ones(beta11.shape, dtype=bool))] = 0.0
        beta11[np.abs(beta11) < 1e-6] = 0.0
        if not np.all(beta11 == 0):
            # summary.lm names cov.unscaled by ``z$coefficients[pivot]``,
            # which drops the names of an mlm's coefficient matrix
            nm = None if _is_mlm(object) else piv[:rank]
            if partial_pattern:
                cells, cols = _part_patt(beta11, nm)
                part = (cells, nm, cols)
            else:
                part = (beta11, nm, nm)
    model = deparse_lines(_lm_formula(object))
    return Alias(model, comp, part, partial_pattern)


class DummyCoef:
    """R's ``dummy.coef.lm`` result. ``items`` is a list of ``(name,
    value)``: for class ``"dummy_coef"`` (``kind == "dummy_coef"``) each
    term's ``(values, level_names)`` (``values`` a vector, or a responses x
    levels matrix when ``matrix``, an mlm's), the intercept first; for a fit
    without factors (``kind == "list"``) R's ``as.list(coef(object))``,
    each item one coefficient (``name`` ``None`` for an mlm, whose
    coefficient matrix ``as.list`` unnames). ``responses`` names an mlm's
    rows. ``repr`` is ``print.dummy_coef`` (or ``print.default`` of the
    list)."""

    def __init__(self, items, kind="dummy_coef", matrix=False, responses=None):
        self.items = list(items)
        self.kind = kind
        self.matrix = bool(matrix)
        self.responses = None if responses is None else list(responses)

    def _print_list(self) -> str:
        from .._rformat import r_is_valid_name, r_print_vector

        out = ""
        for k, (nm, v) in enumerate(self.items):
            if nm is None:
                tag = f"[[{k + 1}]]"
            else:
                tag = "$" + (nm if r_is_valid_name(nm) else f"`{nm}`")
            out += tag + "\n" + r_print_vector([v]) + "\n"
        return out

    def _print_text(self) -> str:
        from .._rformat import r_format_num, r_print_string_matrix

        if self.kind == "list":
            return self._print_list()
        n = len(self.items)
        line = 0
        if self.matrix:
            mats = []
            for _nm, (vals, labs) in self.items:
                v = np.asarray(vals, dtype=float)
                if v.ndim == 1:
                    mats.append((v.reshape(-1, 1), [""]))
                else:
                    mats.append((v, list(labs)))
            nrx = [m.shape[0] for m, _ in mats]
            addcol = max(nrx) - 1
            nm = addcol + max(m.shape[1] for m, _ in mats)
            ans = [[""] * nm for _ in range(sum(1 + r for r in nrx))]
            rn = [""] * len(ans)
            for j, (this, coln) in enumerate(mats):
                nr1, nc1 = this.shape
                cells = r_format_num(this.ravel(order="F"))
                if nc1 > 1:
                    lin0 = line + 2
                    line = line + nr1 + 1
                    for c in range(nc1):
                        ans[lin0 - 2][addcol + c] = coln[c]
                    rn[lin0 - 2] = f"{self.items[j][0]}:   "
                else:
                    lin0 = line + 1
                    line = line + nr1
                    rn[lin0 - 1] = f"{self.items[j][0]}:   "
                for r in range(nr1):
                    for c in range(nc1):
                        ans[lin0 - 1 + r][addcol + c] = cells[r + c * nr1]
                if addcol > 0:
                    for r in range(nr1):
                        ans[lin0 - 1 + r][addcol - 1] = self.responses[r]
        else:
            nm = max(len(np.atleast_1d(v)) for _nm, (v, _l) in self.items)
            ans = [[""] * nm for _ in range(2 * n)]
            rn = [""] * (2 * n)
            for name, (vals, labs) in self.items:
                v = np.atleast_1d(np.asarray(vals, dtype=float))
                n1 = v.size
                cells = r_format_num(v)
                if n1 > 1:
                    line += 2
                    ans[line - 2][:n1] = list(labs)
                    ans[line - 1][:n1] = cells
                    rn[line - 2] = f"{name}:   "
                else:
                    line += 1
                    ans[line - 1][:n1] = cells
                    rn[line - 1] = f"{name}:   "
        text = r_print_string_matrix(
            ans[:line], rn[:line], [""] * nm, quote=False, right=True
        )
        return "Full coefficients are \n" + text

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def _dummy_templates(object, frame, nodes) -> tuple[dict, dict]:
    """For ``dummy.coef``: each variable's levels (R's ``levels(x)`` of
    the model-frame column, ``None`` for one that is not a factor or a
    character vector: a logical, a number, a matrix) and the
    :func:`hea.formula.model_frame_vars` template that reads the dummy
    frame's column of an expression variable: a factor-valued one's levels,
    contrasts and ordering, else one numeric column, as the dummy frame
    holds ``1`` in its place."""
    from ..formula import Name, _deparse, _eval_atom, _FactorBlock, _NumBlock

    xl = object._basis_state.get("__xlevels__", {})
    levels: dict = {}
    templates: dict = {}
    for node in nodes:
        lab = _deparse(node)
        if lab in levels:
            continue
        if isinstance(node, Name):
            levels[lab] = xl.get(lab)
            continue
        blk = _eval_atom(node, frame)
        if isinstance(blk, _FactorBlock) and (
            lab in xl or blk.forced_contrast is not None
        ):
            levels[lab] = [str(v) for v in blk.levels]
            templates[lab] = _FactorBlock(
                codes=np.empty(0, dtype=np.int64),
                levels=list(blk.levels),
                ordered=blk.ordered,
                label=blk.label,
                forced_contrast=blk.forced_contrast,
                how_many=blk.how_many,
            )
        else:
            levels[lab] = None
            templates[lab] = _NumBlock(
                values=np.empty((0, 1)), suffixes=[""], label=lab
            )
    return levels, templates


def dummy_coef(object, use_na: bool = False) -> DummyCoef:
    """R's ``dummy.coef`` of an lm, mlm or glm fit (``dummy.coef.lm``):
    the coefficients expanded to every level of each term's factors, from
    ``model.matrix`` of a frame holding each combination of the levels
    (every other variable ``1``), coded with the fit's levels and
    contrasts. Aliased coefficients count as 0, unless ``use_na``, when
    the levels they reach are NA. A fit without factors gives
    ``as.list(coef(object))``."""
    import itertools

    from .._rformat import NA_REAL
    from ..formula import (
        _deparse,
        materialize,
        model_frame_vars,
        with_contrasts,
    )
    from ..models.gam import gam
    from ..models.glm import glm
    from ..models.lm import lm as _lm

    if isinstance(object, gam) or not isinstance(object, (_lm, glm)):
        raise TypeError(
            "no applicable method for 'dummy.coef' applied to an object of class "
            f'"{type(object).__name__}"'
        )
    is_m = _is_mlm(object)
    cf_all = coef(object)
    if is_m:
        resp = list(object._response_names)
        coef_mat = cf_all.select(resp).to_numpy().astype(float)
        names = list(cf_all["term"])
    else:
        resp = None
        coef_vec = np.asarray(cf_all.values, dtype=float)
        names = list(cf_all.names)
    m0 = object._mlm_models[object._response_names[0]] if is_m else object
    terms = list(m0._expanded.terms)
    tl = list(m0._expanded.term_labels)
    nodes = [a for t in terms for a in t.atoms]
    xl = {
        k: v
        for k, v in m0._basis_state.get("__xlevels__", {}).items()
        if k in {_deparse(a) for a in nodes}
    }
    if not xl:
        if is_m:
            vals = coef_mat.ravel(order="F")
            return DummyCoef([(None, float(v)) for v in vals], kind="list")
        return DummyCoef(
            [(nm, float(v)) for nm, v in zip(names, coef_vec, strict=True)],
            kind="list",
        )
    frame = m0.data[np.asarray(m0._frame_rows, dtype=np.int64)]
    xtlv, templates = _dummy_templates(m0, frame, nodes)
    nxl = {v: max(len(lv) if lv is not None else 0, 1) for v, lv in xtlv.items()}
    lterms = [math.prod(nxl[_deparse(a)] for a in t.atoms) for t in terms]
    nl = sum(lterms)
    cols: dict = {v: ([1.0] * nl if nxl[v] == 1 else [xtlv[v][0]] * nl) for v in xtlv}
    rn = [lab for lab, k in zip(tl, lterms, strict=True) for _ in range(k)]
    rnn = [""] * nl
    pos = 0
    for j, t in enumerate(terms):
        ivars = [_deparse(a) for a in t.atoms]
        ifac = [v for v in ivars if nxl[v] > 1]
        lt = lterms[j]
        if not ifac:
            rnn[pos] = tl[j]
        elif len(ifac) == 1:
            cols[ifac[0]][pos : pos + lt] = list(xtlv[ifac[0]])
            rnn[pos : pos + lt] = [str(v) for v in xtlv[ifac[0]]]
        else:
            grid = [
                tuple(reversed(c))
                for c in itertools.product(*[xtlv[v] for v in reversed(ifac)])
            ]
            for k, v in enumerate(ifac):
                cols[v][pos : pos + lt] = [g[k] for g in grid]
            rnn[pos : pos + lt] = [":".join(str(x) for x in g) for g in grid]
        pos += lt
    series = []
    for v, vals in cols.items():
        if nxl[v] == 1:
            series.append(pl.Series(v, vals, dtype=pl.Float64))
        else:
            levs = [str(x) for x in xtlv[v]]
            series.append(pl.Series(v, [str(x) for x in vals], dtype=pl.Enum(levs)))
    dummy = pl.DataFrame(series)
    with with_contrasts(getattr(m0, "contrasts", None)), model_frame_vars(templates):
        X, asgn = materialize(
            m0._expanded, dummy, return_assign=True, basis_state=m0._basis_state
        )
    mm = X.to_numpy().astype(float) if X.width else np.zeros((nl, 0))
    asgn = np.asarray(asgn, dtype=int)
    if np.isnan(mm).any():
        warnings.warn(
            "some terms will have NAs due to the limits of the method", stacklevel=2
        )
        mm[np.isnan(mm)] = NA_REAL
    rn_arr = np.asarray(rn, dtype="O")
    rnn_arr = np.asarray(rnn, dtype="O")
    items = []
    if is_m:
        cmat = coef_mat.copy()
        if not use_na:
            cmat[np.isnan(cmat)] = 0.0
        for j, lab in enumerate(tl, start=1):
            keep = np.flatnonzero(asgn == j)
            cf = cmat[keep, :]
            ij = rn_arr == lab
            if np.isnan(cf).any():
                raise ValueError(
                    "multivariate case with missing coefficients is not yet implemented"
                )
            val = r_matprod(mm[ij][:, keep], cf).T
            items.append((lab, (val, list(rnn_arr[ij]))))
        if m0._expanded.intercept:
            items.insert(0, ("(Intercept)", (cmat[0, :], resp)))
        return DummyCoef(items, matrix=True, responses=resp)
    cvec = coef_vec.copy()
    if not use_na:
        cvec[np.isnan(cvec)] = 0.0
    for j, lab in enumerate(tl, start=1):
        keep = np.flatnonzero(asgn == j)
        cf = cvec[keep]
        ij = rn_arr == lab
        na = np.isnan(cf)
        sub = mm[ij]
        if na.any():
            rj = r_matprod(sub[:, keep[~na]], cf[~na].reshape(-1, 1))[:, 0]
            rj[np.any(sub[:, keep[na]] != 0, axis=1)] = NA_REAL
        else:
            rj = r_matprod(sub[:, keep], cf.reshape(-1, 1))[:, 0]
        items.append((lab, (rj, list(rnn_arr[ij]))))
    if m0._expanded.intercept:
        items.insert(0, ("(Intercept)", (cvec[:1], ["(Intercept)"])))
    return DummyCoef(items)

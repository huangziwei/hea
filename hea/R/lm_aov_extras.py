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
    "Infl",
    "cov2cor",
    "covratio",
    "influence_measures",
    "ls_diag",
    "ls_print",
    "lsfit",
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
    if _is_mlm(object):  # sigma.mlm
        R = np.asarray(object.residuals.to_numpy(), dtype=float)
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
    if hasattr(obj, "_weighted_residuals") and not _is_mlm(obj):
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


def covratio(model, infl=None, res=None):
    """R: ``covratio(model, infl, res)`` (``lm.influence.R``):
    ``1/(omh*(((n - p - 1) + e*^2)/(n - p))^p)`` with ``omh = 1 - hat``,
    ``n = nrow(qr)``, ``p`` the rank and ``e* = res/(sigma_i*sqrt(omh))``
    (``sigma(model)`` in place of ``sigma_i`` for a glm with a fixed
    dispersion; infinite values NaN); ``infl`` defaults to
    ``lm.influence(model, do.coef = FALSE)`` and ``res`` to the weighted
    residuals.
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
    n = int(np.shape(model._qr_list()["qr"])[0])
    p = int(model.rank)
    omh = 1 - np.asarray(infl["hat"], dtype=float)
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
      ``dfb.*`` columns, then ``dffit``, ``cov.r``, ``cook.d``, ``hat``.
    * ``is_inf`` — a boolean DataFrame of the same shape flagging each measure
      that crosses R's cut-off.
    * ``call`` — the model's call as ``deparse`` writes it (its lines
      joined by spaces, as ``cat`` prints them).
    * ``row_names`` — the model frame's row names.
    """

    def __init__(
        self,
        infmat: pl.DataFrame,
        is_inf: pl.DataFrame,
        call: str,
        row_names: list[str] | None = None,
    ):
        self.infmat = infmat
        self.is_inf = is_inf
        self.call = call
        self.row_names = (
            row_names
            if row_names is not None
            else [str(i + 1) for i in range(infmat.height)]
        )

    def _print_text(self, digits: int = 3, max_print: int = 99999) -> str:
        """``print.infl``: the call, then ``print.data.frame`` of ``infmat``
        with the ``inf`` column (``*`` where any measure is influential):
        each column formatted on its own at ``digits``, printed
        right-justified, rows past ``max.print %/% ncol`` left out with
        R's note."""
        from .._rformat import r_format_num, r_print_string_matrix

        star = self.is_inf.fill_null(False).to_numpy().any(axis=1)
        out = ["Influence measures of\n\t " + self.call + " :\n\n"]
        n = self.infmat.height
        ncol = self.infmat.width + 1
        n0 = max_print // ncol
        nshow = min(n, n0)
        cols = [
            r_format_num(self.infmat[c].to_numpy()[:nshow], digits=digits)
            for c in self.infmat.columns
        ]
        cols.append(["*" if v else " " for v in star[:nshow]])
        cells = [[col[i] for col in cols] for i in range(nshow)]
        out.append(
            r_print_string_matrix(
                cells,
                self.row_names[:nshow],
                [*self.infmat.columns, "inf"],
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


def _model_row_names(model, n: int) -> list[str]:
    """The row names of ``n`` rows of an influence measure: those of the
    fitted rows of nonzero prior weight (``weighted.residuals``' ``drop0``),
    spread by ``naresid.exclude`` under ``na.exclude``: in order over the
    places the ``na.action`` does not name, its names at the places it
    does."""
    w = getattr(model, "_w", None)
    if w is None:
        w = getattr(model, "_prior_w", None)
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
    """``is.influential``: per column of ``infmat`` (``k`` dfbetas, then
    dffit, cov.r, cook.d, hat) whether it passes R's cut-off, as values
    1/0 with NaN where R's comparison is NA."""
    from .distributions import pf

    k = infmat.shape[1] - 4
    if n <= k:
        raise ValueError("too few cases i with h_ii > 0), n < k")
    absmat = np.abs(infmat)

    def gt(x, c):
        x = np.asarray(x, dtype=float)
        return np.where(np.isnan(x), np.nan, (x > c).astype(float))

    cols = [gt(absmat[:, j], 1) for j in range(k)]
    cols.append(gt(absmat[:, k], 3 * math.sqrt(k / (n - k))))
    cols.append(gt(np.abs(1 - infmat[:, k + 1]), (3 * k) / (n - k)))
    cols.append(gt(np.asarray(pf(infmat[:, k + 2], k, n - k), dtype=float), 0.5))
    cols.append(gt(infmat[:, k + 3], (3 * k) / n))
    return cols


def influence_measures(model, infl=None):
    """R: ``influence.measures(model, infl = influence(model))``
    (``lm.influence.R``) for an ``lm`` or a ``glm``.

    ``infmat``: the ``dfbetas`` (``coefficients / outer(sigma,
    sqrt(diag(chol2inv(qr, rank))))``, columns ``dfb.`` plus the
    abbreviated coefficient names), ``dffit``, ``cov.r`` (``(sigma/s)^(2p)
    / (1 - hat)``), ``cook.d`` (from the Pearson residuals and the
    dispersion for a glm) and ``hat``, infinite values NaN, with ``s`` the
    root mean square of the weighted residuals. ``is_inf`` flags each value past R's
    cut-off (null where R's comparison is NA). Returns an :class:`Infl`.
    """
    from .._rformat import r_abbreviate
    from .._rlinalg import r_chol2inv
    from .diagnostics import _is_mgcv, _mgcv_qr_chol2inv
    from .model_generics import df_residual

    if _is_mgcv(model):
        # weighted.residuals, then chol2inv(qr.lm(model)$qr, ...)
        model.residuals_of("working")
        _mgcv_qr_chol2inv(model)
    if infl is None:
        infl = influence(model)
    p = int(model.rank)
    e = np.asarray(weighted_residuals(model), dtype=float)
    ee = e[~np.isnan(e)]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = float(np.sqrt(np.float64(r_sum(ee * ee)) / df_residual(model)))
    mqr = model._qr_list()
    xxi = r_chol2inv(mqr["qr"], mqr["rank"])
    si = np.asarray(infl["sigma"], dtype=float)
    h = np.asarray(infl["hat"], dtype=float)
    cf = infl["coefficients"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        dfbetas = cf / (si[:, None] * np.sqrt(np.diag(xxi))[None, :])
        dffits = e * np.sqrt(h) / (si * (1 - h))
        dffits[np.isinf(dffits)] = np.nan
        cov_ratio = _rpow(si / s, 2 * p) / (1 - h)
        if model.__class__.__name__ == "glm":
            x = infl["pear.res"] / (1 - h)
            cooks_d = (x * x) * h / (np.float64(model._summary_dispersion()) * p)
        else:
            x = e / (s * (1 - h))
            cooks_d = ((x * x) * h) / p
    vn = ["1_" if v == "(Intercept)" else v for v in model._estimable_names()]
    names = [f"dfb.{a}" for a in r_abbreviate(vn)]
    names += ["dffit", "cov.r", "cook.d", "hat"]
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
    return Infl(
        infmat,
        is_inf,
        " ".join(model._call_lines()),
        _model_row_names(model, M.shape[0]),
    )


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

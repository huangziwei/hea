import contextvars
import math
import warnings
from functools import cached_property
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.linalg import qr, solve_triangular

from .._libm import c_log
from .._rcall import call_arg_names, call_lines
from .._rformat import (
    NA_REAL,
    r_cat,
    r_format_num,
    r_format_pval,
    r_formatC,
    r_print_coefmat,
    r_print_named_vector,
    r_print_string_matrix,
    r_zapsmall,
)
from .._rlinalg import (
    r_backsolve,
    r_chol2inv,
    r_matprod,
    r_qr,
    r_qr_coef,
    r_qr_qy,
    r_qr_R,
)
from .._rquantile import r_median, r_quantile
from .._rsum import r_colsums, r_mean, r_sum, r_var
from ..formula import (
    Formula,
    Name,
    _eval_atom,
    _lhs_referenced_cols,
    _na_mask_with_matrix_cols,
    expand,
    materialize,
    parse,
    prepare_design,
    referenced_columns,
    with_contrasts,
)
from ..R import distributions as _dist
from ..R import linalg as _linalg
from ..R import nmath as _nmath
from ..R.formula_helpers import NAAction, naprint

__all__ = ["lm"]


def _row_frame(values: np.ndarray, columns: list[str]) -> pl.DataFrame:
    """Build a 1-row pl.DataFrame from a flat numpy array + column names."""
    arr = np.asarray(values, dtype=float).reshape(1, -1)
    return pl.DataFrame(arr, schema=list(columns))


# R's na.action functions by the names a fit's ``na_action=`` takes
_NA_ACTIONS = {
    "omit": "omit",
    "na.omit": "omit",
    "exclude": "exclude",
    "na.exclude": "exclude",
    "fail": "fail",
    "na.fail": "fail",
    "pass": "pass",
    "na.pass": "pass",
}


def _subset_keep(n: int, subset) -> list[int]:
    """0-based row indices kept by R's ``subset=`` argument."""
    if isinstance(subset, (pl.Series, np.ndarray, list, tuple)):
        arr = np.asarray(subset)
        if arr.dtype == bool:
            return [int(i) for i in np.flatnonzero(arr)]
        ints = arr.astype(int)
    else:
        ints = np.asarray([int(subset)])
    has_nonneg = bool((ints >= 0).any())
    has_neg = bool((ints < 0).any())
    if has_nonneg and has_neg:
        raise ValueError("subset=: cannot mix non-negative and negative indices")
    if has_neg:
        drop_set = {n + int(idx) for idx in ints.tolist()}
        return [i for i in range(n) if i not in drop_set]
    return [int(i) for i in ints.tolist()]


def _apply_subset(data: pl.DataFrame, subset) -> pl.DataFrame:
    """R: ``subset=`` filter for ``lm()`` / ``glm()`` / etc. — see
    :func:`_subset_keep` for the index semantics."""
    return data[_subset_keep(data.height, subset)]


def _referenced_model_cols(formula: str, data: pl.DataFrame) -> list[str]:
    """Columns of ``data`` referenced by the formula (response + RHS), in the
    original column order — R's model-frame variable set."""
    parsed = parse(formula)
    columns = set(data.columns)
    if parsed.lhs is None:
        lhs_cols: set[str] = set()
    elif isinstance(parsed.lhs, Name):
        lhs_cols = {parsed.lhs.ident} & columns
    else:
        lhs_cols = _lhs_referenced_cols(parsed.lhs, columns)
    expanded = expand(parsed, data_columns=list(data.columns))
    ref = (referenced_columns(expanded) | lhs_cols) & columns
    return [c for c in data.columns if c in ref]  # preserve original order


def _model_frame_na_keep(formula, data, na_action, weights=None, offset=None):
    """The rows ``na.action`` keeps of R's model frame, whose columns are
    the formula's variables and ``(weights)`` / ``(offset)``: an NA in any
    of them drops the row (``omit``/``exclude``), stops the fit
    (``fail``), or stays (``pass``)."""
    if na_action == "pass":
        return np.ones(data.height, dtype=bool)
    keep = _model_frame_keep_mask(formula, data)
    for v in (weights, offset):
        if v is not None:
            keep &= ~np.isnan(v)
    if na_action == "fail" and not keep.all():
        raise ValueError("missing values in object")  # R: na.fail
    return keep


def _check_lm_weights(w: np.ndarray) -> None:
    """``lm.wfit``'s checks on the model frame's weights: NA or negative
    stops; an infinite one fails ``Cdqrls``' finiteness check."""
    if np.isnan(w).any() or (w < 0.0).any():
        raise ValueError("missing or negative weights not allowed")
    if np.isinf(w).any():
        raise ValueError("NA/NaN/Inf in 'x'")


def _model_frame_keep_mask(formula: str, data: pl.DataFrame) -> np.ndarray:
    """Boolean keep-mask matching ``prepare_design``'s ``na.omit`` policy."""
    na_cols = set(_referenced_model_cols(formula, data))
    if not na_cols:
        return np.ones(data.height, dtype=bool)
    return _na_mask_with_matrix_cols(data, na_cols)


def _resolve_subset(subset, data: pl.DataFrame):
    """Evaluate R's ``subset=`` to a form :func:`_subset_keep` accepts."""
    if isinstance(subset, str):
        from ..translate import translate_r  # local: avoid import cycle

        py_src = translate_r(subset)
        ns = {c: data[c] for c in data.columns}
        result = eval(py_src, {"__builtins__": {}}, ns)
        return np.asarray(result).astype(bool)
    if isinstance(subset, pl.Expr):
        return (
            data.select(subset.alias("__subset__"))["__subset__"]
            .to_numpy()
            .astype(bool)
        )
    return subset


def _lowess(x, y, iter=3):
    """``panel.smooth``'s curve: R's ``lowess(x[ok], y[ok], f = 2/3,
    iter)`` over the finite pairs, as sorted points and their fit.
    ``plot.lm`` passes ``iter = 0`` for a glm, 3 otherwise."""
    from ..R.smoothing import lowess

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return np.empty(0), np.empty(0)
    fit = lowess(x[ok], y[ok], f=2 / 3, iter=iter)
    return fit["x"], fit["y"]


def _r_order_desc_abs(scores) -> np.ndarray:
    """plot.lm's ``sort.list(abs(x), decreasing = TRUE)`` (and its
    ``order(-cook)`` for scores that are not negative): the radix order,
    stable, so tied points keep their order, with NaN last."""
    return np.argsort(-np.abs(np.asarray(scores, dtype=float)), kind="stable")


def _label_top_n(ax, xs, ys, scores, n=3, indices=None):
    """Annotate the n points with the largest |scores|, chosen as plot.lm
    chooses its ``id.n`` points (:func:`_r_order_desc_abs`)."""
    if not n:
        return
    n = min(int(n), len(scores))
    if n == 0:
        return
    top = _r_order_desc_abs(scores)[:n]
    for i in top:
        label = str(int(indices[i]) if indices is not None else int(i))
        ax.annotate(
            label,
            (xs[i], ys[i]),
            fontsize=8,
            color="black",
            xytext=(3, 3),
            textcoords="offset points",
        )


def _qq_plot(
    ax,
    vals,
    labels=None,
    label_n=3,
    xlabel="Theoretical Quantiles",
    ylabel="Standardized Residuals",
    title="Normal Q-Q",
    halfnormal=False,
):
    """``qqnorm`` and ``qqline`` on ax, labelling the ``label_n`` largest
    ``|vals|`` as plot.lm does. ``halfnormal``: plot.lm's ``qqhalfnorm`` of
    ``|vals|`` for a glm, against ``qnorm((p + 1)/2)``, and ``qqline`` with
    that distribution."""
    vals = np.asarray(vals, dtype=float)
    if halfnormal:
        vals = np.abs(vals)
    n = len(vals)
    if n < 2:
        return
    sort_idx = np.argsort(vals, kind="stable")
    v = vals[sort_idx]
    a = 3.0 / 8.0 if n <= 10 else 0.5
    probs = (np.arange(1, n + 1) - a) / (n + 1 - 2 * a)
    quartiles = np.array([0.25, 0.75])
    if halfnormal:
        probs = (probs + 1) / 2
        quartiles = (quartiles + 1) / 2
    q = _nmath.qnorm5_vec(probs)
    ax.scatter(q, v, facecolor="none", edgecolor="black")
    ry1, ry3 = r_quantile(v, [0.25, 0.75])
    qx1, qx3 = _nmath.qnorm5_vec(quartiles)
    slope = (ry3 - ry1) / (qx3 - qx1)
    intercept = ry1 - slope * qx1
    xs = np.array([q.min(), q.max()])
    ax.plot(xs, slope * xs + intercept, color="black", linestyle="--")
    if label_n:
        n_lab = min(int(label_n), n)
        top = _r_order_desc_abs(vals)[:n_lab]
        rank = np.empty(n, dtype=int)
        rank[sort_idx] = np.arange(n)
        for orig_i in top:
            pos = rank[orig_i]
            text = str(labels[orig_i]) if labels is not None else str(int(orig_i))
            ax.annotate(
                text,
                (q[pos], v[pos]),
                fontsize=8,
                color="black",
                xytext=(3, 3),
                textcoords="offset points",
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


class SummaryLm:
    """R: ``summary.lm()`` return value.

    Mirrors the components R exposes via ``$``:

    - ``.sigma`` (Residual SE), partial-matched as ``["sig"]``
    - ``.r_squared`` / ``.adj_r_squared``
    - ``.fstatistic`` — numpy array ``[F, df1, df2]`` (R's vector shape)
    - ``.coefficients`` — DataFrame with Estimate / Std. Error / t / p
      (R's coefficient matrix)
    - ``.df`` — R's df triple ``(rank, residual_df, total_columns)``
      (total columns counts aliased/dropped columns, like ``NCOL(qr)``)
    - ``.cov_unscaled`` — ``(X'X)^-1`` matrix
    - ``.residuals`` — raw residual Series

    ``__repr__`` prints the R-style summary block. ``__getitem__``
    supports R's ``$`` access including partial-name matching: ``["sig"]``
    resolves to ``sigma`` if it's the unique prefix match.
    """

    def __init__(self, model, *, digits: int = 4, cor: bool = False):
        self._model = model
        self._digits = digits
        self._cor = cor
        resvar = model.sigma_squared
        if model.rank > 0 and math.isfinite(resvar):
            f = model._summary_fitted()
            mf = r_mean(f)
            if resvar < (mf * mf + r_var(f)) * 1e-30:
                import warnings

                warnings.warn(
                    "essentially perfect fit: summary may be unreliable", stacklevel=2
                )
        self.sigma = model.sigma
        self.r_squared = float(model.r_squared)
        self.adj_r_squared = float(model.r_squared_adjusted)
        self.fstatistic = (
            np.array([model.fstats, model.df_model, model.df_residuals])
            if model.fstats is not None
            else None
        )
        if model.rank == 0:
            self.df = (0, len(model._residuals_arr), len(model._full_names))
        else:
            self.df = (model.p, model.df_residuals, len(model._full_names))
        self.cov_unscaled = np.asarray(model.XtXinv)
        r = model._residuals_arr
        if model.weights is not None:
            r = np.sqrt(model._w) * r
        self._resid = np.asarray(r, dtype=float)
        self.residuals = pl.DataFrame({"residuals": r})
        self._na_action = model._na_action if model.rank > 0 else None
        if cor:
            if model.rank > 0:
                cu = self.cov_unscaled
                resvar = model.sigma_squared
                se_ = np.sqrt(np.diag(cu) * resvar)
                self.correlation = (cu * resvar) / np.outer(se_, se_)
            else:
                self.correlation = np.empty((0, 0))
        bhat = np.asarray(model._bhat_arr, dtype=float)
        se = np.asarray(model._se_bhat_arr, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = bhat / se
        p = 2.0 * _dist.pt(np.abs(t), model.df_residuals, lower_tail=False)
        self.coefficients = np.column_stack([bhat, se, t, p])
        self._coef_rownames = list(model.column_names)
        self._coef_colnames = ("Estimate", "Std. Error", "t value", "Pr(>|t|)")
        self.aliased = ~np.isfinite(np.asarray(model._bhat_disp, dtype=float))

    _ALIASES: ClassVar[dict[str, str]] = {
        "sig": "sigma",
        "sigma": "sigma",
        "r.squared": "r_squared",
        "adj.r.squared": "adj_r_squared",
        "fstatistic": "fstatistic",
        "df": "df",
        "cov.unscaled": "cov_unscaled",
        "coefficients": "coefficients",
        "coef": "coefficients",
        "residuals": "residuals",
    }

    def __getitem__(self, key):
        key = str(key)
        if key in self._ALIASES:
            return getattr(self, self._ALIASES[key])
        matches = [a for a in self._ALIASES if a.startswith(key)]
        if len(matches) == 1:
            return getattr(self, self._ALIASES[matches[0]])
        if len(matches) > 1:
            raise KeyError(f"summary(lm)[{key!r}] ambiguous; matches: {matches}")
        raise KeyError(f"summary(lm) has no component {key!r}")

    def __getattr__(self, name):
        try:
            return self.__getitem__(name)
        except KeyError as e:
            raise AttributeError(str(e))

    def _print_text(self, digits: int | None = None, signif_stars: bool = True) -> str:
        """``print.summary.lm``: the call; the (weighted) residuals, as
        their quartiles through ``zapsmall`` when the residual df pass 5, one
        by one when they are 1 to 5; the coefficient matrix through
        ``printCoefmat`` with the aliased rows NA; the residual standard
        error ``format(signif(sigma, digits))``, the ``naprint`` line, the
        R-squared and F lines through ``formatC`` and ``format.pval``, and
        the lower triangle of the correlations when asked for."""
        m = self._model
        digits = self._digits if digits is None else digits
        out = ["\nCall:\n" + "\n".join(m._call_lines()) + "\n\n"]
        resid = self._resid
        rank, rdf, ncol = self.df
        w = m.weights
        weighted = w is not None and w.size > 0 and float(np.max(w) - np.min(w)) != 0
        out.append(("Weighted " if weighted else "") + "Residuals:\n")
        if rdf > 5:
            rq = r_zapsmall(r_quantile(resid), digits + 1)
            out.append(
                r_print_named_vector(
                    rq, ["Min", "1Q", "Median", "3Q", "Max"], digits=digits
                )
            )
        elif rdf > 0:
            names = [str(int(i) + 1) for i in m._frame_rows]
            out.append(r_print_named_vector(resid, names, digits=digits))
        else:
            out.append(f"ALL {rank} residuals are 0: no residual degrees of freedom!\n")
        aliased = self.aliased
        if aliased.size == 0:
            out.append("\nNo Coefficients\n")
        else:
            nsing = ncol - rank
            out.append(
                f"\nCoefficients: ({nsing} not defined because of singularities)\n"
                if nsing
                else "\nCoefficients:\n"
            )
            coefs = np.full((aliased.size, 4), NA_REAL)
            coefs[~aliased] = self.coefficients
            out.append(
                r_print_coefmat(
                    coefs,
                    list(m._names_disp),
                    list(self._coef_colnames),
                    digits=digits,
                    signif_stars=signif_stars,
                    na_print="NA",
                )
            )
        out.append(
            r_cat(
                "\nResidual standard error:",
                r_format_num([_nmath.fprec(self.sigma, digits)])[0],
                "on",
                int(rdf),
                "degrees of freedom",
            )
            + "\n"
        )
        mess = naprint(self._na_action)
        if mess:
            out.append(f"  ({mess})\n")
        if self.fstatistic is not None:
            fval, numdf, dendf = (float(v) for v in self.fstatistic)
            out.append(
                r_cat("Multiple R-squared: ", r_formatC([self.r_squared], digits)[0])
            )
            pv = _dist.pf(fval, numdf, dendf, lower_tail=False)
            out.append(
                r_cat(
                    ",\tAdjusted R-squared: ",
                    r_formatC([self.adj_r_squared], digits)[0],
                    "\nF-statistic:",
                    r_formatC([fval], digits)[0],
                    "on",
                    numdf,
                    "and",
                    dendf,
                    "DF,  p-value:",
                    r_format_pval([pv], digits)[0],
                )
                + "\n"
            )
        if self._cor:
            corr = self.correlation
            k = corr.shape[1]
            if k > 1:
                out.append("\nCorrelation of Coefficients:\n")
                cells = np.asarray(
                    r_format_num(
                        _nmath.fround_vec(corr, 2).ravel(order="F"),
                        digits=digits,
                        nsmall=2,
                    ),
                    dtype=object,
                ).reshape(corr.shape, order="F")
                cells[~np.tri(k, k, -1, dtype=bool)] = ""
                names = list(m.column_names)
                out.append(
                    r_print_string_matrix(
                        cells[1:, : k - 1].tolist(), names[1:], names[: k - 1]
                    )
                )
        out.append("\n")
        return "".join(out)

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


class SummaryMlm:
    """R's ``summary.mlm`` — a list of per-response ``summary.lm`` objects.

    Printed as ``Response <name> :`` blocks; indexable by 1-based position,
    0-based position, or the ``"Response <name>"`` / ``<name>`` key, returning
    the underlying :class:`SummaryLm` for that response column.
    """

    def __init__(self, model, *, digits: int = 4, cor: bool = False):
        self._names = list(model._response_names)
        self._summaries = {
            name: model._mlm_models[name].summary(digits=digits, cor=cor)
            for name in self._names
        }

    def __len__(self) -> int:
        return len(self._names)

    @property
    def names(self) -> list[str]:
        return [f"Response {n}" for n in self._names]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._summaries[self._names[key - 1 if key > 0 else key]]
        k = key[len("Response ") :] if str(key).startswith("Response ") else key
        return self._summaries[k]

    def __iter__(self):
        return iter(self._summaries.values())

    def _print_text(self) -> str:
        """``print.listof``: each response's ``Response <name> :`` line, its
        ``summary.lm`` print and an empty line."""
        return "".join(
            f"Response {name} :\n" + self._summaries[name]._print_text() + "\n"
            for name in self._names
        )

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


class lm:
    def __new__(
        cls,
        formula: str | None = None,
        data: pl.DataFrame = None,
        weights=None,
        method: str = "qr",
        subset=None,
        na_action: str = "omit",
        contrasts=None,
        singular_ok: bool = True,
        offset=None,
    ):
        if method == "model.frame":
            return cls._model_frame(formula, data, subset=subset, na_action=na_action)
        return super().__new__(cls)

    @staticmethod
    def _model_frame(formula, data, *, subset=None, na_action="omit"):
        """R's ``lm(method="model.frame")``: the model frame — the formula's
        referenced columns (response + RHS) after ``subset=`` and the
        ``na.action`` row-drops — with no fit. ``na.fail`` errors on any NA;
        ``omit``/``exclude`` drop NA rows (R keeps NA rows under exclude in the
        frame, but the fit-facing frame is complete-case either way here)."""
        norm = {
            "omit": "omit",
            "na.omit": "omit",
            "exclude": "omit",
            "na.exclude": "omit",
            "fail": "fail",
            "na.fail": "fail",
        }
        na = norm.get(str(na_action))
        if na is None:
            raise ValueError(f"na_action must be omit/exclude/fail; got {na_action!r}")
        if subset is not None:
            keep = _subset_keep(data.height, _resolve_subset(subset, data))
            data = data[keep]
        mask = _model_frame_keep_mask(formula, data)
        if na == "fail" and not mask.all():
            raise ValueError("missing values in object")  # R: na.fail
        mf = data.select(_referenced_model_cols(formula, data))
        return mf.filter(pl.Series(mask)) if not mask.all() else mf

    def __init__(
        self,
        formula: str,
        data: pl.DataFrame,
        weights: np.ndarray | None = None,
        method: str = "qr",
        subset=None,
        na_action: str = "omit",
        contrasts=None,
        singular_ok: bool = True,
        offset: np.ndarray | None = None,
    ):

        from hea.formula import _multivariate_lhs_specs
        from hea.formula import parse as _parse

        self._call = {
            "data": data,
            "weights": weights,
            "method": method,
            "subset": subset,
            "na_action": na_action,
            "contrasts": contrasts,
            "singular_ok": singular_ok,
            "offset": offset,
        }
        self._call_args = call_arg_names(
            data=data, weights=weights, offset=offset, subset=subset
        )
        _lhs = _parse(formula).lhs
        _mv = _multivariate_lhs_specs(_lhs) if _lhs is not None else None
        if _mv is not None:
            self._init_mlm(
                formula,
                data,
                _mv,
                weights=weights,
                method=method,
                subset=subset,
                na_action=na_action,
                contrasts=contrasts,
                singular_ok=singular_ok,
                offset=offset,
            )
            return
        self._is_mlm = False

        self.formula = formula
        # R supports only method="qr" for the fit (method="model.frame" is
        # intercepted in __new__). Any other value warns and falls back to qr
        # (lm.R:38-39) — hea keeps no alternative solvers.
        if method != "qr":
            import warnings

            warnings.warn(
                f"method = '{method}' is not supported. Using 'qr'",
                stacklevel=2,
            )
            method = "qr"
        self.method = method
        self.contrasts = contrasts

        self.na_action = _NA_ACTIONS.get(str(na_action))
        if self.na_action is None:
            raise ValueError(
                "na_action must be one of 'omit' / 'exclude' / 'fail' / 'pass'; "
                f"got {na_action!r}"
            )

        if weights is not None:
            w_arr = np.asarray(weights, dtype=float).reshape(-1)
            if w_arr.shape[0] != data.height:
                raise ValueError(
                    "Length of weights should be the same as the number of rows in the dataframe"
                )
        else:
            w_arr = None

        if offset is not None:
            off_arg = np.asarray(offset, dtype=float).reshape(-1)
            if off_arg.shape[0] != data.height:
                raise ValueError(
                    "Length of offset should be the same as the number of rows in the dataframe"
                )
        else:
            off_arg = None

        frame_rows = np.arange(data.height)
        if subset is not None:
            subset = _resolve_subset(subset, data)
            keep = _subset_keep(data.height, subset)
            data = data[keep]
            frame_rows = np.asarray(keep, dtype=np.intp)
            if w_arr is not None:
                w_arr = w_arr[keep]
            if off_arg is not None:
                off_arg = off_arg[keep]

        self._n_full = data.height  # model-frame length (post-subset, pre-na)
        need_mask = (
            self.na_action in ("fail", "exclude")
            or w_arr is not None
            or off_arg is not None
        )
        design_data = data
        if need_mask:
            na_keep = _model_frame_na_keep(
                formula, data, self.na_action, w_arr, off_arg
            )
            self._na_mask = na_keep
            if not na_keep.all():
                design_data = data.filter(pl.Series(na_keep))
                if w_arr is not None:
                    w_arr = w_arr[na_keep]
                if off_arg is not None:
                    off_arg = off_arg[na_keep]
        else:
            self._na_mask = None
        if w_arr is not None:
            _check_lm_weights(w_arr)

        self.data = data
        self.weights = w_arr
        self._offset_arg = off_arg

        self._basis_state: dict = {}
        d = prepare_design(
            formula,
            design_data,
            contrasts=contrasts,
            na_action="pass" if self.na_action == "pass" else "omit",
            basis_state=self._basis_state,
        )
        self._set_frame_rows(
            frame_rows, self._na_mask if self._na_mask is not None else d.keep
        )
        self._expanded = d.expanded
        self._design_data = d.data
        self.X = d.X
        self.y = d.y  # pl.Series
        self._X_values = d.X_values

        if self.na_action == "pass" and not np.all(np.isfinite(self.X.to_numpy())):
            raise ValueError("NA/NaN/Inf in 'x'")

        _assign = getattr(d, "param_assign", None)
        self._col_assign = (
            {c: int(a) for c, a in zip(self.X.columns, _assign)}
            if _assign is not None
            else None
        )

        # R's lm(): one lm.fit / lm.wfit on the whole design; dqrdc2's
        # limited pivoting moves the aliased columns past the rank and their
        # coefficients are NA. The estimable columns keep their order, so the
        # leading rank x rank block of the pivoted QR is theirs.
        _full_cols = list(self.X.columns)
        if self._X_values is not None:
            X_full = self._X_values
            if X_full.dtype != np.float64:
                X_full = X_full.astype(np.float64)
        else:
            X_full = self.X.to_numpy().astype(float)
        y = self.y.to_numpy().astype(float).flatten()
        n = y.size
        if X_full.shape[1] == 0:  # an empty model: a frame without columns has no rows
            X_full = np.zeros((n, 0))

        # model.offset(): the `offset` argument, then each offset() term
        off = self._offset_arg
        for off_node in d.expanded.offsets:
            o = _eval_atom(off_node, d.data).values.flatten().astype(float)
            off = o if off is None else off + o
        self._offset = np.zeros(n) if off is None else off
        self._has_offset = off is not None

        joint = _MLM_JOINT.get()
        j = (
            joint["labels"].index(self.y.name)
            if joint is not None and self.y.name in joint["labels"]
            else -1
        )
        if (
            j >= 0
            and joint["Y"].shape[0] == n
            and np.array_equal(joint["Y"][:, j], y, equal_nan=True)
        ):
            # R's mlm: one lm.fit / lm.wfit of every response on the design
            # the responses share
            if joint["fit"] is None:
                joint["fit"] = _lm_fit(X_full, joint["Y"], self.weights, off)
            fit = _lm_fit_column(joint["fit"], j)
        else:
            fit = _lm_fit(X_full, y, self.weights, off)
        self._fit = fit
        rank = fit["rank"]
        pivot = fit["pivot"]
        self._aliased_cols: list[str] = [
            _full_cols[i]
            for i in sorted(int(pivot[j]) - 1 for j in range(rank, len(_full_cols)))
        ]
        if self._aliased_cols and not singular_ok:
            raise ValueError("singular fit encountered")
        self._X_full_train = None
        if self._aliased_cols:
            self._X_full_train = X_full
            keep = [c for c in self.X.columns if c not in self._aliased_cols]
            self.X = self.X.select(keep)
            self._X_values = None

        self.column_names = list(self.X.columns)
        self._full_names = _full_cols
        self._kept_idx = [_full_cols.index(c) for c in self.column_names]
        self.feature_names = (
            self.column_names[1:]
            if "(Intercept)" in self.column_names
            else self.column_names
        )
        self._has_intercept = "(Intercept)" in _full_cols

        self.n = n
        self.p = rank
        self._w = (
            np.ones(n)
            if self.weights is None
            else np.asarray(self.weights, dtype=float)
        )
        self._n_eff = (
            n if self.weights is None else int(np.count_nonzero(self._w != 0.0))
        )
        self.df_model = rank - 1 if self._has_intercept else rank
        self.df_residuals = fit["df_residual"]
        self.npar = rank + 1

        self._qr_R = np.triu(fit["qr"][:rank, :rank])
        self.effects = fit["effects"]
        self.qraux = fit["qraux"]
        self.rank = rank
        self.assign = (
            np.array([self._col_assign[c] for c in self._full_names])
            if self._col_assign is not None
            else None
        )

        self._bhat_arr = np.asarray(fit["coefficients"], dtype=float)[self._kept_idx]
        from ..R import NamedVector

        self.bhat = _row_frame(self._bhat_arr, self.column_names)
        self.coef = NamedVector(self.column_names, self._bhat_arr)
        self.coefficients = self.coef

        fitted = fit["fitted"]
        self.yhat = pl.DataFrame({"fit": fitted})
        residuals = fit["residuals"]
        self._residuals_arr = residuals
        self.residuals = pl.DataFrame({"residuals": residuals})

        # summary.lm: rss = sum(r^2), or sum(w * r^2) with weights
        if self.weights is None:
            self.rss = r_sum(residuals * residuals)
        else:
            self.rss = r_sum(self._w * (residuals * residuals))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.sigma_squared = float(np.float64(self.rss) / self.df_residuals)
        self.sigma = math.sqrt(self.sigma_squared)

        self.XtXinv = self.compute_XtXinv()

        se_bhat, V_bhat = self.compute_se_bhat()
        self.V_bhat = V_bhat
        self._se_bhat_arr = np.asarray(se_bhat).reshape(-1)
        self.se_bhat = _row_frame(self._se_bhat_arr, self.column_names)

        self.ci_bhat = self.compute_ci_bhat()

        self.t_values = self.compute_t_values()

        self.p_values = self.compute_p_values()

        self._bhat_disp = self._bhat_arr
        self._se_disp = self._se_bhat_arr
        self._p_disp = np.asarray(self.p_values.row(0), dtype=float)
        self._names_disp = self.column_names
        if self._aliased_cols:
            self._widen_public_coefs()

        (
            self.tss,
            self.r_squared,
            self.r_squared_adjusted,
        ) = self.compute_goodness_of_fit()

        self.fstats, self.f_p_value = self.compute_fstats()

        self.loglike = self.compute_loglikelihood()

        self.AIC = self.compute_AIC()

        self.BIC = self.compute_BIC()

    def _init_mlm(
        self,
        formula,
        data,
        mv_specs,
        *,
        weights,
        method,
        subset,
        na_action,
        contrasts,
        singular_ok,
        offset,
    ):
        """Fit a multivariate linear model: one `lm` per response column, all
        sharing a single jointly-na-omitted model frame (so every column has the
        identical X/QR — R's mlm), each taking its column of the one
        ``lm.fit`` of all the responses that R makes. Combined accessors (coef
        p×m, fitted/residuals n×m, sigma per-column) delegate to the
        per-column sub-models."""
        from hea.formula import _eval_lhs_series
        from hea.formula import deparse as _deparse
        from hea.formula import parse as _parse

        self._is_mlm = True
        self.formula = formula
        self.method = method
        self.contrasts = contrasts

        self.na_action = _NA_ACTIONS.get(str(na_action))
        if self.na_action in (None, "pass"):
            raise ValueError(
                "na_action must be one of 'omit' / 'exclude' / "
                f"'fail'; got {na_action!r}"
            )

        rhs_src = _deparse(_parse(formula).rhs)
        resp_names = [lbl for lbl, _ in mv_specs]
        if len(set(resp_names)) != len(resp_names):
            raise ValueError(f"duplicate response columns in {resp_names}")
        self._response_names = resp_names

        w_arr = (
            None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        )
        off_arr = (
            None if offset is None else np.asarray(offset, dtype=float).reshape(-1)
        )
        if w_arr is not None and w_arr.shape[0] != data.height:
            raise ValueError(
                "Length of weights should be the same as the "
                "number of rows in the dataframe"
            )
        if off_arr is not None and off_arr.shape[0] != data.height:
            raise ValueError(
                "Length of offset should be the same as the number "
                "of rows in the dataframe"
            )
        frame_rows = np.arange(data.height)
        if subset is not None:
            keep = _subset_keep(data.height, _resolve_subset(subset, data))
            data = data[keep]
            frame_rows = np.asarray(keep, dtype=np.intp)
            if w_arr is not None:
                w_arr = w_arr[keep]
            if off_arr is not None:
                off_arr = off_arr[keep]
        na_keep = _model_frame_na_keep(formula, data, self.na_action, w_arr, off_arr)
        self._n_full = data.height
        self._na_mask = na_keep
        self._set_frame_rows(frame_rows, na_keep)
        if not na_keep.all():
            data = data.filter(pl.Series(na_keep))
            if w_arr is not None:
                w_arr = w_arr[na_keep]
            if off_arr is not None:
                off_arr = off_arr[na_keep]
        if w_arr is not None:
            _check_lm_weights(w_arr)

        cols = set(data.columns)
        add = {}
        for lbl, node in mv_specs:
            if lbl not in cols:
                add[lbl] = _eval_lhs_series(node, data, lbl).to_numpy()
        if add:
            data = data.with_columns([pl.Series(k, v) for k, v in add.items()])

        Y = np.column_stack([data[lbl].to_numpy().astype(float) for lbl in resp_names])
        token = _MLM_JOINT.set({"labels": resp_names, "Y": Y, "fit": None})
        try:
            self._mlm_models = {
                lbl: lm(
                    f"`{lbl}` ~ {rhs_src}",
                    data,
                    weights=w_arr,
                    method=method,
                    contrasts=contrasts,
                    singular_ok=singular_ok,
                    offset=off_arr,
                    na_action="omit",
                )
                for lbl in resp_names
            }
        finally:
            _MLM_JOINT.reset(token)
        # summary.mlm: each response's summary.lm is the mlm's object with
        # the call's response replaced by ``as.name(<response>)``
        rhs = parse(formula).rhs
        for lbl, sub in self._mlm_models.items():
            sub._call = self._call
            sub._call_args = self._call_args
            sub._call_formula = Formula(Name(lbl), rhs)
            sub.na_action = self.na_action
            sub._frame_rows = self._frame_rows
            sub._na_action = self._na_action
        self.response_models = self._mlm_models
        m0 = self._mlm_models[resp_names[0]]

        self.data = data
        self.column_names = m0.column_names
        self.X = m0.X
        self._aliased_cols = m0._aliased_cols
        self.df_residuals = m0.df_residuals
        self.df_residual = m0.df_residuals
        self.rank = m0.rank

        # coef(<mlm>): every coefficient, NA (NaN) in an aliased one's row
        full = {r: self._mlm_models[r]._bhat_disp for r in resp_names}
        self._names_disp = list(m0._names_disp)
        self._coef_matrix = np.column_stack(list(full.values()))
        self.coef = self._mlm_matrix_frame(
            full, index="term", index_vals=self._names_disp
        )
        self.coefficients = self.coef
        self.bhat = self.coef
        self.fitted = self._mlm_matrix_frame(
            {
                r: self._mlm_pad(self._mlm_models[r].yhat["fit"].to_numpy())
                for r in resp_names
            }
        )
        self.yhat = self.fitted
        self.residuals = self._mlm_matrix_frame(
            {
                r: self._mlm_pad(self._mlm_models[r].residuals.to_series(0).to_numpy())
                for r in resp_names
            }
        )
        self.sigma = np.array([self._mlm_models[r].sigma for r in resp_names])

    def _mlm_residual_matrix(self) -> np.ndarray:
        """An mlm's ``object$residuals``: the ``n x q`` residuals of the
        fitted rows, before ``naresid``."""
        return np.column_stack(
            [self._mlm_models[r]._residuals_arr for r in self._response_names]
        )

    def _mlm_weighted_residuals(self, drop0: bool = True) -> np.ndarray:
        """``weighted.residuals`` of an mlm: the residual matrix through
        ``naresid``, each row times ``sqrt`` of its prior weight (also
        through ``naresid``), the rows of weight 0 dropped with ``drop0``
        (an NA weight keeping its row of NA)."""
        r = self._na_pad(self._mlm_residual_matrix())
        w = self._mlm_models[self._response_names[0]].weights
        if w is None:
            return r
        w = self._na_pad(w)
        r = r * np.sqrt(w)[:, None]
        return r[w != 0] if drop0 else r

    def _mlm_residuals(self, type: str = "working") -> np.ndarray:
        """``residuals.lm`` of an mlm: the ``n x q`` residuals, times
        ``sqrt`` of the prior weights for ``"deviance"`` and ``"pearson"``,
        through ``naresid``; ``"partial"`` adds ``predict.mlm``'s
        ``fitted.values`` (it takes no ``type``), the fitted rows only."""
        from ..R._shared import match_arg

        type = match_arg(
            type, ("working", "response", "deviance", "pearson", "partial")
        )
        r = self._mlm_residual_matrix()
        w = self._mlm_models[self._response_names[0]].weights
        if type in ("deviance", "pearson") and w is not None:
            r = r * np.sqrt(np.asarray(w, dtype=float))[:, None]
        r = self._na_pad(r)
        if type == "partial":
            fv = np.column_stack(
                [self._mlm_models[k]._fit["fitted"] for k in self._response_names]
            )
            if fv.shape != r.shape:
                raise ValueError("non-conformable arrays")
            r = r + fv
        return r

    def _mlm_vcov(self, complete: bool = True) -> np.ndarray:
        """``vcov.mlm``: ``kronecker(estVar(object), cov.unscaled)``, the
        second through ``.vcov.aliased`` (NA rows and columns for aliased
        coefficients when ``complete``), ``estVar`` being ``SSD.mlm``'s
        ``crossprod(residuals) / df.residual``, which stops on weights. The
        rows and columns go response by response, each over the
        coefficients (``response:coefficient``, :meth:`_mlm_vcov_names`)."""
        from .._rlinalg import r_crossprod

        m0 = self._mlm_models[self._response_names[0]]
        if m0.weights is not None:
            raise ValueError("'mlm' objects with weights are not supported")
        est_var = r_crossprod(self._mlm_residual_matrix()) / np.float64(
            self.df_residuals
        )
        cu = np.asarray(m0.XtXinv, dtype=float)
        aliased = np.array([c not in m0.column_names for c in m0._full_names])
        if complete and cu.shape[0] < aliased.size and aliased.any():
            full = np.full((aliased.size, aliased.size), np.nan)
            j = np.flatnonzero(~aliased)
            full[np.ix_(j, j)] = cu
            cu = full
        return np.kron(est_var, cu)

    def _mlm_vcov_names(self, complete: bool = True) -> list[str]:
        """``kronecker``'s ``make.dimnames`` names of :meth:`_mlm_vcov`:
        ``response:coefficient``."""
        m0 = self._mlm_models[self._response_names[0]]
        names = m0._full_names if complete else m0.column_names
        return [f"{r}:{c}" for r in self._response_names for c in names]

    def _mlm_deviance(self) -> np.ndarray:
        """``deviance.mlm``: ``colSums`` of the squared residuals of the
        fitted rows, times the prior weights when weighted."""
        R = self._mlm_residual_matrix()
        w = self._mlm_models[self._response_names[0]].weights
        sq = R * R if w is None else np.asarray(w, dtype=float)[:, None] * (R * R)
        return r_colsums(sq)

    def _mlm_pad(self, arr: np.ndarray) -> np.ndarray:
        """na.action="exclude": pad a per-response fit-row vector back to the
        model-frame length with NA (R's naresid for an mlm). No-op otherwise."""
        arr = np.asarray(arr, dtype=float)
        if self.na_action != "exclude" or self._na_mask.all():
            return arr
        out = np.full(self._n_full, NA_REAL, dtype=float)
        out[self._na_mask] = arr
        return out

    def _mlm_matrix_frame(self, col_map, index=None, index_vals=None):
        """Bundle per-response arrays into a hea.DataFrame (one column per
        response). With ``index=``, prepend a label column (used by coef)."""
        from ..tidy import DataFrame as _DF

        cols = {}
        if index is not None:
            cols[index] = list(index_vals)
        for name, arr in col_map.items():
            cols[name] = np.asarray(arr, dtype=float)
        return _DF(pl.DataFrame(cols))

    def _mlm_predict(self, newdata, interval, se_fit, type_):
        from ..tidy import DataFrame as _DF

        if interval is not None or se_fit or type_ != "response":
            raise NotImplementedError(
                "predict() on a multivariate (mlm) fit returns point predictions "
                "only (type='response', no interval/se_fit) — matching R's "
                "predict.mlm. For per-column inference use "
                ".response_models['<name>'].predict(...)."
            )
        return _DF(
            pl.DataFrame(
                {
                    r: self._mlm_models[r].predict(newdata)["fit"].to_numpy()
                    for r in self._response_names
                }
            )
        )

    def _set_frame_rows(self, frame_rows: np.ndarray, keep) -> None:
        """R's model-frame bookkeeping: ``_frame_rows``, the 0-based rows of
        the caller's data the fit used (their 1-based numbers are R's row
        names), and ``_na_action``, R's ``na.action``: the model-frame
        positions ``na.omit`` / ``na.exclude`` dropped, named by their rows
        (``None`` when none were)."""
        if keep is None or keep.all():
            self._frame_rows = frame_rows
            self._na_action = None
            return
        self._frame_rows = frame_rows[keep]
        omit = np.flatnonzero(~keep)
        self._na_action = NAAction(
            omit,
            kind="exclude" if self.na_action == "exclude" else "omit",
            names=[str(int(frame_rows[i]) + 1) for i in omit],
        )

    def _call_lines(self) -> list[str]:
        """``deparse(x$call)``: ``lm(formula = ...)`` with the other
        arguments the call gave, in lm's formals order; ``data``,
        ``subset``, ``weights`` and ``offset`` by the variable the caller
        passed (left out when there is no single name for it), a string
        ``subset`` as the expression it is, ``na.action``, ``singular.ok``
        and a dict of contrast names when not the defaults."""
        from ..formula import Call, Literal

        ca = getattr(self, "_call_args", {})
        args = [
            ("formula", getattr(self, "_call_formula", None) or parse(self.formula))
        ]
        if "data" in ca:
            args.append(("data", Name(ca["data"][0])))
        sub = self._call.get("subset")
        if isinstance(sub, str):
            args.append(("subset", parse("~" + sub).rhs))
        elif "subset" in ca:
            args.append(("subset", Name(ca["subset"][0])))
        if "weights" in ca:
            args.append(("weights", Name(ca["weights"][0])))
        if self.na_action != "omit":
            args.append(("na.action", Name("na." + self.na_action)))
        if not self._call["singular_ok"]:
            args.append(("singular.ok", Literal(False, "bool")))
        con = self._call.get("contrasts")
        if isinstance(con, dict) and all(isinstance(v, str) for v in con.values()):
            args.append(
                (
                    "contrasts",
                    Call("list", [], {k: Literal(v, "str") for k, v in con.items()}),
                )
            )
        if "offset" in ca:
            args.append(("offset", Name(ca["offset"][0])))
        return call_lines("lm", args)

    def _print_text(self, digits: int = 4) -> str:
        """``print.lm``: the call, then ``format(coef(x), digits)`` printed
        with ``print.gap = 2`` (a matrix, one column per response, for an
        mlm), or ``No coefficients``."""
        out = "\nCall:\n" + "\n".join(self._call_lines()) + "\n\n"
        if getattr(self, "_is_mlm", False):
            cm = np.asarray(self._coef_matrix, dtype=float)
            if cm.size:
                cells = np.asarray(r_format_num(cm.ravel(order="F"), digits=digits))
                cells = cells.reshape(cm.shape, order="F").tolist()
                out += "Coefficients:\n" + r_print_string_matrix(
                    cells, self._names_disp, list(self._response_names), gap=2
                )
            else:
                out += "No coefficients\n"
        elif len(self._names_disp):
            out += "Coefficients:\n" + r_print_named_vector(
                r_format_num(self._bhat_disp, digits=digits),
                list(self._names_disp),
                gap=2,
            )
        else:
            out += "No coefficients\n"
        return out + "\n"

    def __repr__(self):
        return self._print_text().removesuffix("\n")

    def __str__(self):

        return self.__repr__()

    def compute_XtXinv(self):
        """(XᵀWX)⁻¹ via ``chol2inv`` of the QR ``R`` factor — R's ``summary.lm``
        (``chol2inv(Qr$qr[p1,p1])``, lm.R:326). More accurate than inverting an
        explicitly-formed XᵀWX (which squares the condition number) and matches
        R's path; this is R's ``cov.unscaled`` (``V_bhat = σ²·XtXinv``)."""
        if self.rank == 0:
            return np.zeros((0, 0))
        return r_chol2inv(self._qr_R)

    def compute_se_bhat(self):
        """``(se, V)``: summary.lm's ``sqrt(diag(R) * resvar)`` and vcov.lm's
        ``sigma^2 * cov.unscaled``, where ``sigma = sqrt(resvar)``; the two
        differ in the last place as R's do."""
        se_bhat = np.sqrt(np.diag(self.XtXinv) * self.sigma_squared)[:, None]
        V_bhat = (self.sigma * self.sigma) * self.XtXinv
        return se_bhat, V_bhat

    def _weighted_residuals(self, drop0: bool = True) -> np.ndarray:
        """``weighted.residuals(model, drop0)``: ``residuals(model,
        "working")`` (padded with NA by ``naresid`` under ``na.exclude``)
        times ``sqrt(weights)``, the cases of zero weight dropped with
        ``drop0``."""
        r = self._na_pad(self._residuals_arr)
        if self.weights is None:
            return r
        w = self._na_pad(self.weights)
        r = r * np.sqrt(w)
        return r[w != 0] if drop0 else r

    def _deviance(self) -> float:
        """``deviance.lm``: ``sum(residuals(model, "deviance")^2, na.rm =
        TRUE)``, the residuals times ``sqrt(w)`` when weighted."""
        r = self._residuals_arr
        if self.weights is not None:
            r = r * np.sqrt(self.weights)
        return r_sum(r * r)

    def _sigma_default(self) -> float:
        """``sigma(model)`` (``sigma.default``): ``sqrt(deviance /
        (nobs - rank))``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(
                np.sqrt(np.float64(self._deviance()) / (self._n_eff - self.rank))
            )

    @property
    def _na_dropped(self) -> bool:
        """Whether rows were dropped for missing values (R's
        ``model$na.action`` is not NULL)."""
        return self.n != self._n_full

    def _estimable_names(self) -> list[str]:
        """``names(coef(model))[!is.na(coef(model))]``."""
        return list(self.column_names) if self.rank else []

    def lm_influence(self, do_coef: bool = True) -> dict:
        """R's ``lm.influence(model, do.coef)``: ``hat``, ``coefficients``
        (with ``do_coef``; the change in each estimable coefficient when the
        case is dropped, a frame named by the coefficients), ``sigma`` and
        ``wt.res``, from R's ``lminfl`` on the fit's QR. The cases of zero
        weight are left out. When rows were dropped for missing values
        (and the rank is positive) each component goes through ``naresid``
        and its NA or NaN entries become hat 0, coefficients 0 and sigma
        ``sqrt(sum(e^2)/df.residual)``. Hat values above ``1 - 10 * eps``
        are 1. An mlm's are R's for several responses (see
        :func:`_mlm_influence`)."""
        if getattr(self, "_is_mlm", False):
            return _mlm_influence(self, do_coef)
        return _lm_influence(self, do_coef)

    def _on_fit_rows(self, values) -> np.ndarray:
        """Values over the cases of nonzero weight spread over every fitted
        case, 0 at those of zero weight."""
        out = np.zeros(self.n)
        keep = np.ones(self.n, dtype=bool) if self.weights is None else self._w != 0
        out[keep] = values
        return out

    @cached_property
    def leverage(self) -> np.ndarray:
        """``hatvalues(model)`` (``lm.influence``'s ``hat``) on every fitted
        case, 0 at those of zero weight, which R leaves out."""
        if self.rank == 0:
            return np.zeros(self.n)
        core = _lm_influence_core(self, False)
        hat = np.array(core["hat"])
        hat[hat > 1 - 10 * 2.0**-52] = 1.0
        return self._on_fit_rows(hat)

    @cached_property
    def std_residuals(self) -> np.ndarray:
        """``rstandard(model)``: ``wt.res / (sqrt(1 - hat) * sigma(model))``
        with infinite values NaN, on every fitted case (0 at those of zero
        weight)."""
        core = _lm_influence_core(self, False)
        hat = np.array(core["hat"])
        hat[hat > 1 - 10 * 2.0**-52] = 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = core["e"] / (np.sqrt(1 - hat) * self._sigma_default())
        r[np.isinf(r)] = np.nan
        return self._on_fit_rows(r)

    def compute_ci_bhat(self, alpha=0.05):
        """R's ``confint.lm`` at ``level = 1 - alpha``: ``cf + ses %o% fac``
        with ``ses = sqrt(diag(vcov))`` and ``fac = qt(c(a, 1 - a), rdf)``,
        ``a = (1 - level)/2``."""
        level = 1 - alpha
        a = (1 - level) / 2
        fac = np.array(
            [
                float(_dist.qt(a, self.df_residuals)),
                float(_dist.qt(1 - a, self.df_residuals)),
            ]
        )
        ses = np.sqrt(np.diag(self.V_bhat))
        ci = self._bhat_arr[:, None] + ses[:, None] * fac[None, :]
        return pl.DataFrame(
            {
                "coef": self.column_names,
                f"CI[{alpha / 2 * 100}%]": ci[:, 0],
                f"CI[{100 - alpha / 2 * 100}]%": ci[:, 1],
            }
        )

    def compute_ci_bhat_bootstrap(self, num_bootstrap=4000, alpha=0.05, *, seed=None):
        """Residual bootstrap CI for the coefficients.

        hea-original (``stats::lm`` has no bootstrap-CI method), so this is
        **not an R-parity target** — it draws from numpy, not ``hea.R.rng``.
        ``seed=None`` (default) uses numpy's global RNG, so results vary across
        runs; pass an ``int`` or ``numpy.random.Generator`` for a reproducible
        bootstrap.
        """

        X = self.X.to_numpy().astype(float)
        sw = np.sqrt(self._w)  # √w row-scaling
        bhat = self._bhat_arr[:, None]
        residuals = self._residuals_arr
        n = len(residuals)

        Xhat = sw[:, None] * X
        Q, R = qr(Xhat, mode="economic")
        X_bhat_flat = (X @ bhat).flatten()

        if seed is None:
            gen = np.random
        elif isinstance(seed, np.random.Generator):
            gen = seed
        else:
            gen = np.random.default_rng(seed)
        residuals_star = gen.choice(residuals, size=(num_bootstrap, n), replace=True)

        bhat_stars = np.zeros([num_bootstrap, self.p])
        for i in range(num_bootstrap):
            y_flat = X_bhat_flat + residuals_star[i]
            f = Q.T @ (sw * y_flat)
            bhat_stars[i] = solve_triangular(R, f)

        quantiles = np.quantile(bhat_stars, q=[alpha / 2, 1 - alpha / 2], axis=0).T
        ci_bhat_bootstrap = pl.DataFrame(
            {
                "coef": self.column_names,
                f"CI[{alpha / 2 * 100}%]": quantiles[:, 0],
                f"CI[{100 - alpha / 2 * 100}]%": quantiles[:, 1],
            }
        )
        self.ci_bhat_bootstrap = ci_bhat_bootstrap
        self.bhat_bootstrap = pl.DataFrame(
            {c: bhat_stars[:, i] for i, c in enumerate(self.column_names)}
        )

        return ci_bhat_bootstrap

    def _model_matrix(self) -> np.ndarray:
        """``model.matrix(object)``: the training design, aliased columns
        included."""
        if self._X_full_train is not None:
            return self._X_full_train
        if self._X_values is not None:
            return np.asarray(self._X_values, dtype=float)
        X = self.X.to_numpy().astype(float)
        return X if X.shape[1] else np.zeros((self.n, 0))

    def _newdata_matrix(self, newdata) -> np.ndarray:
        """predict.lm's ``model.matrix(Terms, model.frame(Terms, newdata,
        xlev = object$xlevels), contrasts.arg = object$contrasts)``: every
        column of the fit, coded on the fit's levels and contrasts."""
        if not self._full_names:
            return np.zeros((newdata.height, 0))
        with with_contrasts(self.contrasts):
            X = materialize(self._expanded, newdata, basis_state=self._basis_state)
        return X.select(self._full_names).to_numpy().astype(float)

    def _newdata_offset(self, newdata, offset):
        """predict.lm's offset on ``newdata``: ``model.offset`` of its frame
        (``0`` plus each ``offset()`` term in turn; ``NULL`` without one),
        plus the call's ``offset``. R evaluates that expression in
        ``newdata``; hea's ``offset=`` is an array, so its values on
        ``newdata`` come as ``predict(offset=)``."""
        off = None
        if self._expanded.offsets:
            off = 0.0
            for off_node in self._expanded.offsets:
                off = off + _eval_atom(off_node, newdata).values.flatten().astype(float)
        if offset is None:
            if self._offset_arg is not None:
                raise ValueError(
                    "the fit has an offset= argument, which R re-evaluates on "
                    "newdata; pass its values for newdata as predict(offset=)"
                )
            return off
        add = np.asarray(offset, dtype=float).reshape(-1)
        return add if off is None else off + add

    def _model_matrix(self) -> np.ndarray:
        """``model.matrix(object)``: the design with every column, the
        aliased ones included, in the formula's order (``self.assign``)."""
        if self._X_full_train is not None:
            return self._X_full_train
        if self._X_values is not None:
            return np.asarray(self._X_values, dtype=np.float64)
        if not self._full_names:
            return np.zeros((self.n, 0))
        return self.X.to_numpy().astype(np.float64)

    def _qr_list(self) -> dict:
        """``qr.lm(object)``: the fit's LINPACK QR as R's list. ``lm`` fits
        an empty model without one, and R stops."""
        if not self._full_names:
            raise ValueError(
                "lm object does not have a proper 'qr' component.\n"
                " Rank zero or should not have used lm(.., qr=FALSE)."
            )
        f = self._fit
        return {
            "qr": f["qr"],
            "rank": f["rank"],
            "qraux": f["qraux"],
            "pivot": f["pivot"],
        }

    def _rinv(self) -> np.ndarray:
        """``qr.solve(qr.R(qr.lm(object))[p1, p1])``: a LINPACK QR of the
        leading triangle, ``qr.coef`` against the identity, NA set to 0."""
        p = self.rank
        if p == 0:
            return np.zeros((0, 0))
        Rp = r_qr_R(self._qr_list())[:p, :p]
        q = r_qr(Rp)
        if q["rank"] != p:
            raise ValueError("singular matrix 'a' in solve")
        Rinv = r_qr_coef(q, np.eye(p))
        Rinv[np.isnan(Rinv)] = 0.0
        return Rinv

    def _res_var(self, scale, df):
        """predict.lm's ``(res.var, df)``: ``sum(r^2)/df.residual`` (``r^2 *
        w`` summed for a weighted fit) and ``df.residual``, or ``scale^2``
        and ``df`` (``Inf`` by default) when ``scale`` is given."""
        if scale is not None:
            s = float(scale)
            return s * s, (math.inf if df is None else float(df))
        r = self._residuals_arr
        rss = r_sum(r * r) if self.weights is None else r_sum((r * r) * self.weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            res_var = float(np.float64(rss) / self.df_residuals)
        return res_var, self.df_residuals

    def _nonestimable(self, X: np.ndarray, tol: float) -> np.ndarray:
        """predict.lm's non-estimable rows of ``X`` (0-based): with ``tR =
        t(qr.R(qrX))``, padded square with zero columns and with ones on the
        diagonal past the rank, the null basis is the trailing columns of
        ``qr.Q(qr(tR))``; a row is non-estimable when ``tol * norm(x) <=
        norm(x[pivot] %*% nbasis)``, each norm ``sqrt(sum(x*x))``."""
        q = self._qr_list()
        p = self.rank
        tR = np.array(r_qr_R(q).T)
        pp = tR.shape[0]
        if tR.shape[1] < pp:
            tR = np.hstack([tR, np.zeros((pp, pp - tR.shape[1]))])
        d = np.arange(p, pp)
        tR[d, d] = 1.0
        nbasis = r_qr_qy(r_qr(tR), np.eye(pp))[:, p:pp]
        Xb = r_matprod(np.ascontiguousarray(X[:, np.asarray(q["pivot"]) - 1]), nbasis)
        return np.flatnonzero(tol * _row_norm2(X) <= _row_norm2(Xb))

    def compute_t_values(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            t_values = self._bhat_arr / self._se_bhat_arr
        return _row_frame(t_values, self.column_names)

    def compute_p_values(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            t_arr = self._bhat_arr / self._se_bhat_arr
        p_values = 2 * _dist.pt(np.abs(t_arr), self.df_residuals, lower_tail=False)
        return _row_frame(p_values, self.column_names)

    def _expand_to_full(self, kept_vals) -> np.ndarray:
        """Scatter estimable-column values into the full column set, with R's
        NA in the aliased slots — the inverse of the rank-deficiency drop."""
        out = np.full(len(self._full_names), NA_REAL, dtype=float)
        out[self._kept_idx] = np.asarray(kept_vals, dtype=float)
        return out

    def _widen_public_coefs(self) -> None:
        """Rank-deficient parity: present every original column in the public
        coefficient views (``coef`` / ``bhat`` / ``se_bhat`` / ``t_values`` /
        ``p_values`` / ``ci_bhat``), with NA for the aliased columns. The fit
        itself stays on the estimable columns — ``_bhat_arr`` / ``XtXinv`` /
        ``df_residuals`` are unchanged — so only the *display* widens, exactly
        like R (``coef(m)`` carries NA rows; ``summary`` prints them)."""
        from ..R import NamedVector

        names = self._full_names
        bhat_f = self._expand_to_full(self._bhat_arr)
        se_f = self._expand_to_full(self._se_bhat_arr)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_f = bhat_f / se_f
        p_f = 2.0 * _dist.pt(
            np.abs(t_f), self.df_residuals, lower_tail=False
        )  # NaN stays NaN
        lo_col, hi_col = self.ci_bhat.columns[1], self.ci_bhat.columns[2]
        cilo = self._expand_to_full(self.ci_bhat[lo_col].to_numpy())
        cihi = self._expand_to_full(self.ci_bhat[hi_col].to_numpy())

        self._bhat_disp = bhat_f
        self._se_disp = se_f
        self._p_disp = p_f
        self._names_disp = names

        self.bhat = _row_frame(bhat_f, names)
        self.coef = NamedVector(names, bhat_f)
        self.coefficients = self.coef
        self.se_bhat = _row_frame(se_f, names)
        self.t_values = _row_frame(t_f, names)
        self.p_values = _row_frame(p_f, names)
        self.ci_bhat = pl.DataFrame({"coef": names, lo_col: cilo, hi_col: cihi})

    def _summary_fitted(self) -> np.ndarray:
        """summary.lm's ``f``: the fitted values, less the offset if any."""
        f = self.yhat["fit"].to_numpy().astype(float)
        return f - self._offset if self._has_offset else f

    def compute_goodness_of_fit(self):
        """summary.lm's ``mss``, ``r.squared`` and ``adj.r.squared``
        (lm.R:264). ``tss`` is ``mss + rss``, the denominator of
        ``r.squared``."""
        f = self._summary_fitted()
        w = self._w
        if self.weights is None:
            if self._has_intercept:
                d = f - r_mean(f)
                mss = r_sum(d * d)
            else:
                mss = r_sum(f * f)
        elif self._has_intercept:
            m = r_sum(w * f / r_sum(w))
            d = f - m
            mss = r_sum(w * (d * d))
        else:
            mss = r_sum(w * (f * f))
        self._mss = mss
        df_int = 1 if self._has_intercept else 0
        if self.rank == df_int:
            return mss + self.rss, 0.0, 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = float(np.float64(mss) / (mss + self.rss))
            ratio = np.float64(self._n_eff - df_int) / self.df_residuals
            adj = float(1 - (1 - r2) * ratio)
        return mss + self.rss, r2, adj

    def compute_fstats(self):
        """summary.lm's ``fstatistic`` value ``(mss/(p - df.int))/resvar`` and
        print.summary.lm's ``pf(value, numdf, dendf, lower.tail = FALSE)``;
        ``(None, None)`` for an intercept-only (or empty) model."""
        df_int = 1 if self._has_intercept else 0
        if self.rank == df_int:
            return None, None
        numdf = self.rank - df_int
        with np.errstate(divide="ignore", invalid="ignore"):
            fstats = float((np.float64(self._mss) / numdf) / self.sigma_squared)
        f_p_value = float(_dist.pf(fstats, numdf, self.df_residuals, lower_tail=False))
        return fstats, f_p_value

    def compute_loglikelihood(self):
        """R's ``logLik.lm`` (logLik.R): ``.5*(sum(log(w)) - N*(log(2*pi) +
        1 - log(N) + log(sum(w*res^2))))`` over the cases of nonzero
        weight."""
        res = self._residuals_arr
        if self.weights is None:
            w = np.ones(res.size)
        else:
            keep = self._w != 0
            res = res[keep]
            w = self._w[keep]
        n = res.size
        slw = r_sum(np.array([math.log(v) for v in w]))
        s = r_sum(w * (res * res))
        return 0.5 * (slw - n * (math.log(2 * math.pi) + 1 - math.log(n) + c_log(s)))

    def compute_AIC(self):
        return -2 * self.loglike + 2 * self.npar

    def compute_BIC(self):
        return -2 * self.loglike + math.log(self._n_eff) * self.npar

    def predict(
        self,
        newdata=None,
        interval=None,
        alpha=0.05,
        *,
        level=None,
        se_fit=False,
        type="response",
        terms=None,
        rankdeficient="warnif",
        tol=1e-6,
        scale=None,
        df=None,
        pred_var=None,
        weights=None,
        offset=None,
    ):
        """R: ``predict.lm`` - fitted/predicted values on ``newdata``.

        The prediction is ``X[, piv] %*% beta[piv]`` plus the offset, where
        ``piv`` are the estimable columns; without ``newdata``, ``X`` is the
        fit's design (so it can differ from the fitted values ``y -
        residuals`` in the last place, as R's does).

        ``interval`` in ``{None, "confidence", "prediction", True}`` adds
        ``lwr``/``upr`` columns (``True`` returns both, ``ci_*``/``pi_*``):
        ``fit + qt((1 - level)/2, df) * sqrt(ip)``, with ``ip + pred.var``
        under the root for a prediction interval. ``level=`` is R's name;
        ``alpha`` gives ``level = 1 - alpha``.

        ``se_fit=True`` adds an ``se.fit`` column, ``sqrt(ip)`` with ``ip =
        (XRinv)^2 %*% rep(res.var, p)``; ``XRinv`` is ``qr.Q`` of the fit's
        QR without ``newdata`` for an unweighted fit, else ``X[, piv]``
        times the inverse of the QR's triangle. The frame also carries R's
        other list elements as attributes, ``.df`` and ``.residual_scale``
        (``sqrt(res.var)``).

        ``scale=`` / ``df=`` set ``res.var = scale^2`` and the quantile df
        (``Inf`` by default); without ``scale`` they are the fit's
        ``sum(w*r^2)/df.residual`` and ``df.residual``. ``pred_var=`` is R's
        ``pred.var``, by default ``res.var / weights`` with ``weights=``
        (default 1; for a prediction interval on the fit's own data, the
        fit's weights, with R's warning).

        ``offset=`` is the fit's ``offset=`` argument evaluated on
        ``newdata``, which R re-evaluates from the call: required with
        ``newdata`` when the fit has one; added after the formula's
        ``offset()`` terms.

        ``type="terms"`` returns one column per term, ``X`` centered on the
        fit's column means when there is an intercept, with the constant
        ``sum(avx[piv] * beta[piv])`` (0 without an intercept) as the
        ``.constant`` attribute and ``se.{term}`` / ``lwr.{term}`` /
        ``upr.{term}`` columns as asked; ``terms=`` (a label or list)
        selects columns.

        With ``na_action="exclude"`` and no ``newdata``, the result is padded
        back to the model-frame length with NA at the omitted rows (R's
        ``napredict``).

        For a rank-deficient fit and ``newdata``, ``rankdeficient=`` says
        what to do with *non-estimable* rows: ``"warnif"`` (default) warns
        when there are any and attaches their 0-based indices as
        ``.non_estim``; ``"non-estim"`` attaches them silently;
        ``"simple"`` only warns; ``"NA"`` sets their prediction to NA;
        ``"NAwarn"`` does so and warns. As in R, ``.non_estim`` is not kept
        alongside an interval, and ``se.fit`` is not set to NA.

        For a multivariate (mlm) fit the result is an ``n x m`` frame of
        point predictions (one column per response); ``interval``/``se_fit``
        are not supported there (R's ``predict.mlm`` returns points only).
        """
        if getattr(self, "_is_mlm", False):
            return self._mlm_predict(newdata, interval, se_fit, type)
        valid = ("warnif", "simple", "non-estim", "NA", "NAwarn")
        if rankdeficient not in valid:
            raise ValueError(
                f"predict(): rankdeficient must be one of {valid}, got {rankdeficient!r}"
            )
        if type not in ("response", "terms"):
            raise ValueError(
                f"predict(): type must be 'response' or 'terms', got {type!r}"
            )
        if interval not in (None, True, "confidence", "prediction"):
            raise ValueError(
                "Please enter a valid value: [None, True, 'prediction', 'confidence']"
            )
        if level is None:
            level = 1.0 - alpha
        no_data = newdata is None
        if no_data and offset is not None:
            raise ValueError("predict(offset=) applies to newdata")
        if no_data:
            X = self._model_matrix()
            off = self._offset if self._has_offset else None
        else:
            X = self._newdata_matrix(newdata)
            off = None if type == "terms" else self._newdata_offset(newdata, offset)
        p = self.rank
        piv = np.asarray(self._fit["pivot"])[:p] - 1
        has_nonest = p < X.shape[1] and not no_data
        nonest = np.zeros(0, dtype=np.intp)
        msg1 = "prediction from rank-deficient fit"
        if has_nonest:
            if rankdeficient == "simple":
                warnings.warn(
                    f'{msg1}; consider predict(rankdeficient="NA")', stacklevel=2
                )
            else:
                if not (isinstance(tol, (int, float)) and tol > 0):
                    raise ValueError("tol must be a positive number")
                nonest = self._nonestimable(X, float(tol))
                if rankdeficient == "warnif" and nonest.size:
                    warnings.warn(
                        f"{msg1}; .non_estim has doubtful cases", stacklevel=2
                    )
        beta = np.asarray(self._fit["coefficients"], dtype=float)
        attach_nonest = False
        pred = None
        if type != "terms":
            pred = r_matprod(np.ascontiguousarray(X[:, piv]), beta[piv].reshape(-1, 1))[
                :, 0
            ]
            if off is not None:
                pred = pred + off
            if rankdeficient.startswith("NA") and nonest.size:
                pred[nonest] = np.nan
                if rankdeficient == "NAwarn":
                    warnings.warn(
                        f"{msg1}: NAs produced for non-estimable cases", stacklevel=2
                    )
            elif rankdeficient == "non-estim" or (has_nonest and nonest.size):
                attach_nonest = True
        if interval in ("prediction", True):
            if no_data:
                warnings.warn(
                    "predictions on current data refer to _future_ responses\n",
                    stacklevel=2,
                )
            if no_data and weights is None and self.weights is not None:
                weights = self.weights
                warnings.warn(
                    "assuming prediction variance inversely proportional to "
                    "weights used for fitting\n",
                    stacklevel=2,
                )
            if (
                not no_data
                and weights is None
                and self.weights is not None
                and pred_var is None
            ):
                warnings.warn(
                    "Assuming constant prediction variance even though model "
                    "fit is weighted\n",
                    stacklevel=2,
                )
        if weights is None:
            weights = 1.0
        need_ip = se_fit or interval is not None
        res_var = df_q = None
        if need_ip:
            res_var, df_q = self._res_var(scale, df)
        if type == "terms":
            out = self._predict_terms(
                X=X,
                se_fit=se_fit,
                terms=terms,
                interval=interval,
                level=level,
                res_var=res_var,
                df_q=df_q,
                pred_var=pred_var,
                weights=weights,
            )
            if no_data and self.na_action == "exclude" and not self._na_mask.all():
                out = self._na_pad_frame(out)
            if need_ip:
                out.df = df_q
                out.residual_scale = math.sqrt(res_var)
            return out
        ip = None
        if need_ip:
            if p > 0:
                if no_data and self.weights is None:
                    qrx = self._qr_list()
                    D = np.eye(X.shape[0], min(np.shape(qrx["qr"])))
                    XRinv = r_qr_qy(qrx, D)[:, :p]
                else:
                    XRinv = r_matprod(np.ascontiguousarray(X[:, piv]), self._rinv())
                ip = r_matprod(XRinv * XRinv, np.full((p, 1), res_var))[:, 0]
            else:
                ip = np.zeros(pred.size)
        cols = {"fit": pred}
        if se_fit:
            cols["se.fit"] = np.sqrt(ip)
        if interval is not None:
            tfrac = float(_dist.qt((1 - level) / 2, df_q))
            if interval in ("confidence", True):
                hwid = tfrac * np.sqrt(ip)
                pre = "ci_" if interval is True else ""
                cols[pre + "lwr"] = pred + hwid * 1.0
                cols[pre + "upr"] = pred + hwid * -1.0
            if interval in ("prediction", True):
                pv = (
                    res_var / np.asarray(weights, dtype=float)
                    if pred_var is None
                    else pred_var
                )
                hwid = tfrac * np.sqrt(ip + pv)
                pre = "pi_" if interval is True else ""
                cols[pre + "lwr"] = pred + hwid * 1.0
                cols[pre + "upr"] = pred + hwid * -1.0
        out = pl.DataFrame(cols)
        if no_data and self.na_action == "exclude" and not self._na_mask.all():
            out = self._na_pad_frame(out)
        if se_fit or (attach_nonest and interval is None):
            from ..tidy import DataFrame as _DF  # local: avoid import cycle

            out = _DF(out)
            if se_fit:
                out.df = df_q
                out.residual_scale = math.sqrt(res_var)
            if attach_nonest and interval is None:
                out.non_estim = nonest
        return out

    def _na_pad(self, values) -> np.ndarray:
        """R's ``naresid`` / ``napredict`` for the fit's ``na.action``: under
        ``na.exclude`` with omitted rows, ``naresid.exclude`` — ``values``
        (a vector, or a matrix by rows) spread over ``NROW(values) +
        length(omit)`` places, NA at the omitted row numbers and the values
        in order at the rest (recycled, with R's warning, if more places are
        left than values). Identity otherwise."""
        arr = np.asarray(values, dtype=float)
        if self.na_action != "exclude" or self._na_mask.all():
            return arr
        omit = np.flatnonzero(~self._na_mask)
        n = arr.shape[0]
        total = n + omit.size
        slots = np.ones(total, dtype=bool)
        slots[omit[omit < total]] = False
        m = int(slots.sum())
        if m % n:
            warnings.warn(
                "number of items to replace is not a multiple of replacement length",
                stacklevel=2,
            )
        keep = np.full(total, -1)
        keep[slots] = np.resize(np.arange(n), m)
        out = np.full((total, *arr.shape[1:]), NA_REAL)
        out[keep >= 0] = arr[keep[keep >= 0]]
        return out

    def _na_pad_frame(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Row-pad a (complete-case) predict frame to the model-frame length
        with NA at the omitted rows — the ``na.action="exclude"`` form of
        :meth:`_na_pad` for the multi-column predict output."""
        idx = np.flatnonzero(self._na_mask)
        cols = {}
        for c in frame.columns:
            out = np.full(self._n_full, NA_REAL, dtype=float)
            out[idx] = frame[c].to_numpy().astype(float)
            cols[c] = out
        padded = pl.DataFrame(cols)
        constant = getattr(frame, "constant", None)
        if constant is not None:
            from ..tidy import DataFrame as _DF

            padded = _DF(padded)
            padded.constant = constant
        return padded

    def _predict_terms(
        self,
        X=None,
        *,
        se_fit=False,
        terms=None,
        interval=None,
        level=0.95,
        res_var=None,
        df_q=None,
        pred_var=None,
        weights=1.0,
    ):
        """predict.lm's ``type = "terms"`` on the design ``X`` (the fit's
        own by default): per term, ``X[, cols] %*% beta[cols]`` over its
        estimable columns (0 when there are none), ``X`` centered on
        ``colMeans(model.matrix(object))`` when there is an intercept, and
        for ``se.fit``/intervals ``(X[, cols] %*% Rinv[ii, ])^2 %*%
        rep(res.var, p)``. The constant ``sum(avx[piv] * beta[piv])`` (0
        without an intercept) is the ``.constant`` attribute."""
        if self.assign is None:
            raise RuntimeError(
                "predict(type='terms') needs the column→term map "
                "(no param_assign on the design)"
            )
        mm = self._model_matrix()
        if X is None:
            X = mm
        p = self.rank
        piv = np.asarray(self._fit["pivot"])[:p] - 1
        beta = np.asarray(self._fit["coefficients"], dtype=float)
        aa = np.asarray(self.assign)
        hasint = self._has_intercept
        need_ip = se_fit or interval is not None
        if need_ip and res_var is None:
            res_var, df_q = self._res_var(None, None)
        constant = 0.0
        if hasint:
            avx = r_colsums(mm, mean=True)
            constant = r_sum(avx[piv] * beta[piv])
            X = X - avx
        unpiv = np.zeros(X.shape[1], dtype=np.intp)
        unpiv[piv] = np.arange(1, p + 1)
        Rinv = self._rinv() if need_ip else None
        nX = X.shape[0]
        data: dict[str, np.ndarray] = {}
        ip: dict[str, np.ndarray] = {}
        for a in sorted({int(v) for v in aa if v != 0}):
            label = self._expanded.terms[a - 1].label
            iipiv = np.flatnonzero(aa == a)
            ii = unpiv[iipiv]
            cols = iipiv[ii != 0]
            rows = ii[ii != 0] - 1
            Xt = np.ascontiguousarray(X[:, cols])
            if cols.size:
                data[label] = r_matprod(Xt, beta[cols].reshape(-1, 1))[:, 0]
            else:
                data[label] = np.zeros(nX)
            if need_ip:
                if cols.size:
                    xr = r_matprod(Xt, np.ascontiguousarray(Rinv[rows, :]))
                    ip[label] = r_matprod(xr * xr, np.full((p, 1), res_var))[:, 0]
                else:
                    ip[label] = np.zeros(nX)
        if terms is not None:
            sel = [terms] if isinstance(terms, str) else list(terms)
            missing = [t for t in sel if t not in data]
            if missing:
                raise ValueError(f"predict(): no term(s) {missing} in the model")
            data = {k: data[k] for k in sel}
            ip = {k: ip[k] for k in sel} if need_ip else ip
        out_cols = dict(data)
        if se_fit:
            for k in data:
                out_cols[f"se.{k}"] = np.sqrt(ip[k])
        if interval is not None:
            tfrac = float(_dist.qt((1 - level) / 2, df_q))
            w = np.asarray(weights, dtype=float)
            pv = res_var / w if pred_var is None else np.asarray(pred_var, dtype=float)
            kinds = []
            if interval in ("confidence", True):
                kinds.append(("ci_" if interval is True else "", False))
            if interval in ("prediction", True):
                kinds.append(("pi_" if interval is True else "", True))
            for pre, pred_int in kinds:
                for k in data:
                    hwid = tfrac * np.sqrt(ip[k] + pv if pred_int else ip[k])
                    out_cols[f"{pre}lwr.{k}"] = data[k] + hwid
                    out_cols[f"{pre}upr.{k}"] = data[k] - hwid
        from ..tidy import DataFrame as _DF  # local: avoid import cycle

        out = _DF(out_cols)
        out.constant = constant
        return out

    def summary(self, digits=4, cor=False):
        """R: ``summary.lm()`` — returns a :class:`SummaryLm` whose
        ``__repr__`` is the R-style print block and whose attributes
        (``.sigma``, ``.r_squared``, ``.fstatistic``, …) mirror the
        components of R's ``summary.lm`` return value.

        For a multivariate (mlm) fit, returns a :class:`SummaryMlm` — R's
        ``summary.mlm``: a list of per-response ``summary.lm`` objects, printed
        and indexable as ``Response <name>``.
        """
        if getattr(self, "_is_mlm", False):
            return SummaryMlm(self, digits=digits, cor=cor)
        return SummaryLm(self, digits=digits, cor=cor)

    def plot_observed_fitted(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        label_n=3,
    ):

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        y = self.y.to_numpy().astype(float)
        yhat = self.yhat["fit"].to_numpy().astype(float)
        ax.scatter(yhat, y, facecolor=facecolor, edgecolor=edgecolor)
        lo = float(min(y.min(), yhat.min()))
        hi = float(max(y.max(), yhat.max()))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--")
        _label_top_n(ax, yhat, y, scores=self._residuals_arr, n=label_n)
        ax.set_xlabel("Fitted")
        ax.set_ylabel("Observed")
        ax.set_title("Observed vs. Fitted")
        return ax

    def plot_residuals(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        smooth=True,
        label_n=3,
    ):

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        yhat = self.yhat["fit"].to_numpy().astype(float)
        r = self._residuals_arr
        ax.scatter(yhat, r, facecolor=facecolor, edgecolor=edgecolor)
        ax.axhline(0, color="black", linestyle="--")
        if smooth:
            xs, ys = _lowess(yhat, r)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, yhat, r, scores=r, n=label_n)
        ax.set_xlabel("Fitted")
        ax.set_ylabel("Residuals")
        ax.set_title("Residuals vs. Fitted Plot")
        return ax

    def plot_qq(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        label_n=3,
    ):

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        _qq_plot(ax, self.std_residuals, label_n=label_n)
        return ax

    def plot_scale_location(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        smooth=True,
        label_n=3,
    ):

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        yhat = self.yhat["fit"].to_numpy().astype(float)
        s = np.sqrt(np.abs(self.std_residuals))
        ax.scatter(yhat, s, facecolor=facecolor, edgecolor=edgecolor)
        if smooth:
            xs, ys = _lowess(yhat, s)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        _label_top_n(ax, yhat, s, scores=self.std_residuals, n=label_n)
        ax.set_xlabel("Fitted")
        ax.set_ylabel(r"$\sqrt{|\mathrm{Std.\ Residuals}|}$")
        ax.set_title("Scale-Location")
        return ax

    def plot_leverage(
        self,
        ax=None,
        figsize=None,
        facecolor="none",
        edgecolor="black",
        cook_levels=(0.5, 1.0),
        smooth=True,
        label_n=3,
    ):

        if ax is None:
            _fig, ax = plt.subplots(figsize=figsize)
        h = self.leverage
        r = self.std_residuals

        h_mean = float(np.mean(h))
        if h_mean > 0 and bool(np.all(np.abs(h - h_mean) < 1e-10 * h_mean)):
            return self._plot_constant_leverage(
                ax=ax,
                r=r,
                facecolor=facecolor,
                edgecolor=edgecolor,
                label_n=label_n,
            )

        ax.scatter(h, r, facecolor=facecolor, edgecolor=edgecolor)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        if smooth:
            xs, ys = _lowess(h, r)
            ax.plot(xs, ys, color="red", linewidth=1.0)
        ymin, ymax = ax.get_ylim()
        h_max = float(np.clip(h.max() * 1.1, 1e-3, 0.999))
        h_grid = np.linspace(1e-3, h_max, 200)
        for c in cook_levels:
            rline = np.sqrt(c * self.p * (1 - h_grid) / h_grid)
            ax.plot(h_grid, rline, color="red", linestyle="--", linewidth=0.8)
            ax.plot(h_grid, -rline, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylim(ymin, ymax)
        from ..R.diagnostics import cooks_distance

        _label_top_n(ax, h, r, scores=cooks_distance(self), n=label_n)
        ax.set_xlabel("Leverage")
        ax.set_ylabel("Standardized Residuals")
        ax.set_title("Residuals vs. Leverage")
        return ax

    def _plot_constant_leverage(self, *, ax, r, facecolor, edgecolor, label_n):
        """Stripchart of standardized residuals vs factor-level combinations
        — R's fallback for plot.lm panel 5 when leverage is constant.
        Levels of every categorical RHS predictor are concatenated with
        ``:`` (matching R's ``apply(..., paste, collapse=":")``); models
        with no categorical predictor fall back to observation index."""
        from ..formula import referenced_columns

        referenced = referenced_columns(self._expanded)
        factor_cols = [
            c
            for c in self._design_data.columns
            if c in referenced
            and self._design_data[c].dtype in (pl.Enum, pl.Categorical, pl.Utf8)
        ]

        if factor_cols:
            keys = self._design_data.select(factor_cols).to_numpy().astype(str)
            level_labels = [":".join(row) for row in keys]
            unique_levels = list(dict.fromkeys(level_labels))
            level_to_x = {lab: i for i, lab in enumerate(unique_levels)}
            x_pos = np.array([level_to_x[lab] for lab in level_labels], dtype=float)
            ax.scatter(x_pos, r, facecolor=facecolor, edgecolor=edgecolor)
            ax.set_xticks(range(len(unique_levels)))
            ax.set_xticklabels(unique_levels)
            ax.set_xlim(-0.5, len(unique_levels) - 0.5)
            ax.set_xlabel("Factor Level Combinations")
        else:
            x_pos = np.arange(len(r), dtype=float)
            ax.scatter(x_pos, r, facecolor=facecolor, edgecolor=edgecolor)
            ax.set_xlabel("Obs. number")

        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        if label_n:
            _label_top_n(ax, x_pos, r, scores=np.abs(r), n=label_n)
        ax.set_ylabel("Standardized Residuals")
        ax.set_title("Constant Leverage:\nResiduals vs Factor Levels")
        return ax

    def plot(self, figsize=None, smooth=True, label_n=3):
        """4-panel diagnostic display: Residuals, Q-Q, Scale-Location, Leverage."""
        if figsize is None:
            figsize = (10, 8)
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        self.plot_residuals(ax=axes[0, 0], smooth=smooth, label_n=label_n)
        self.plot_qq(ax=axes[0, 1], label_n=label_n)
        self.plot_scale_location(ax=axes[1, 0], smooth=smooth, label_n=label_n)
        self.plot_leverage(ax=axes[1, 1], smooth=smooth, label_n=label_n)
        fig.tight_layout()
        return fig

    def plot_contrast(
        self, features=None, figsize=None, subplots=None, away_from="median"
    ):
        """Visreg style contrast plot.

        "It showed the effect of changing Xj away from an arbitrary point xj*;
        the choice of xj* thereby determines the intercept, as the line by definition passes through (xj*, 0.)
        The equation of this line is y = (x - xj*)bj.

        Ref:
            Breheny & Burchett (2017)
        Note:
            https://stats.stackexchange.com/questions/520774/questions-concerning-visualizing-model-results-with-the-r-package-visreg
        """

        if features is None:
            num_subplots = self.df_model
            features = self.feature_names
        else:
            if type(features) is str:
                num_subplots = 1
                features = [features]
            else:
                num_subplots = len(features)

        if figsize is None:
            figsize = np.array([4 * num_subplots, 3])

        if subplots is None:
            subplots = (1, num_subplots)

        if num_subplots > 1:
            fig, ax = plt.subplots(subplots[0], subplots[1], figsize=figsize)
        else:
            fig, ax = plt.subplots(figsize=figsize)
        ax = np.array([ax]).flatten()

        for i, name in enumerate(features):
            xx = self.X[name].to_numpy().astype(float)

            if away_from == "median":
                xxbar = float(np.median(xx))
            elif away_from == "mean":
                xxbar = float(np.mean(xx))
            elif away_from == "0":
                xxbar = 0.0
            else:
                raise ValueError(f'The Input value for "{away_from}" is not supported.')

            X_arr = (
                self.X.with_columns(pl.lit(xxbar).alias(name)).to_numpy().astype(float)
            )
            rj = self.y.to_numpy().astype(float) - (X_arr @ self._bhat_arr)
            ax[i].scatter(xx, rj, color="gray", facecolor="none", edgecolor="black")
            ax[i].set_xlabel(name)
            ax[i].set_ylabel("Δ" + self.y.name)
            ax[i].spines["top"].set_visible(False)
            ax[i].spines["right"].set_visible(False)

            se_scalar = float(self.se_bhat[name].item())
            Vx = (xx - xxbar) ** 2 * se_scalar**2
            se = np.sqrt(Vx)

            tt = _dist.qt(1 - 0.05 / 2, self.df_residuals)
            yy = (xx - xxbar) * float(self.bhat[name].item())
            idx_sorted = np.argsort(xx)
            ax[i].plot(xx[idx_sorted], yy[idx_sorted], color="black")
            ax[i].fill_between(
                xx[idx_sorted],
                yy[idx_sorted] + tt * se[idx_sorted],
                yy[idx_sorted] - tt * se[idx_sorted],
                alpha=0.5,
            )

        fig.tight_layout()
        return fig

    def plot_conditional(
        self, features=None, figsize=None, subplots=None, away_from="median"
    ):
        """Visreg style conditional plot.

        It showed the relationship between E(Y) and Xj while holding other variables constant (mean or median).

        Ref:
            Breheny & Burchett (2017)
        Note:
            https://stats.stackexchange.com/questions/520774/questions-concerning-visualizing-model-results-with-the-r-package-visreg
        """

        if features is None:
            num_subplots = self.df_model
            features = self.feature_names
        else:
            if type(features) is str:
                num_subplots = 1
                features = [features]
            else:
                num_subplots = len(features)

        if figsize is None:
            figsize = np.array([4 * num_subplots, 3])

        if subplots is None:
            subplots = (1, num_subplots)

        if num_subplots > 1:
            fig, ax = plt.subplots(subplots[0], subplots[1], figsize=figsize)
        else:
            fig, ax = plt.subplots(figsize=figsize)
        ax = np.array([ax]).flatten()

        for i, name in enumerate(features):
            xx = self.X[name].to_numpy().astype(float)

            if away_from == "median":
                repl = {
                    name1: float(self.X[name1].median())
                    for name1 in self.column_names
                    if name1 != name
                }
            elif away_from == "mean":
                repl = {
                    name1: float(self.X[name1].mean())
                    for name1 in self.column_names
                    if name1 != name
                }
            elif away_from == "0":
                repl = {name1: 0.0 for name1 in self.column_names if name1 != name}
            else:
                raise ValueError('The Input value for "away_from" is not supported.')

            Xnew = (
                self.X.with_columns([pl.lit(v).alias(k) for k, v in repl.items()])
                .to_numpy()
                .astype(float)
            )

            rj = self._residuals_arr + (Xnew @ self._bhat_arr)
            ax[i].scatter(xx, rj, color="gray", facecolor="none", edgecolor="black")
            ax[i].set_xlabel(name)
            ax[i].set_ylabel(self.y.name)
            ax[i].spines["top"].set_visible(False)
            ax[i].spines["right"].set_visible(False)

            Vx = Xnew @ self.V_bhat @ Xnew.T
            se = np.sqrt(np.diag(Vx))

            tt = _dist.qt(1 - 0.05 / 2, self.df_residuals)
            yy = (Xnew @ self._bhat_arr).flatten()

            ax[i].plot(xx[np.argsort(xx)], yy[np.argsort(xx)], color="black")
            ax[i].fill_between(
                xx[np.argsort(xx)],
                yy[np.argsort(xx)] + tt * se[np.argsort(xx)],
                yy[np.argsort(xx)] - tt * se[np.argsort(xx)],
                alpha=0.5,
            )

        fig.tight_layout()
        return fig


def _lm_influence_core(model, do_coef: bool) -> dict:
    """``lm.influence`` before ``naresid``, for an lm or a glm: over the
    cases fitted with nonzero (prior) weight, ``hat``, ``sigma``, ``e``
    (the weighted residuals without NA, those below ``100 * eps *
    median(|e|)`` in size set to 0) and, with ``do_coef``,
    ``coefficients`` (``t(backsolve(R, t(Q))) * ifelse(hat == 1, 0,
    e/(1 - hat))``)."""
    wt_res = model._weighted_residuals()
    e = wt_res[~np.isnan(wt_res)]
    eps = 2.0**-52
    if model.rank == 0:
        n = wt_res.size
        with np.errstate(divide="ignore", invalid="ignore"):
            sig = float(np.sqrt(np.float64(r_sum(e * e)) / model.df_residuals))
        return {
            "hat": np.zeros(n),
            "coefficients": np.zeros((n, 0)),
            "sigma": np.full(n, sig),
            "e": e,
        }
    e = e.copy()
    e[np.abs(e) < 100 * eps * r_median(np.abs(e))] = 0.0
    qrl = model._qr_list()
    n = qrl["qr"].shape[0]
    if e.size != n:
        raise ValueError("non-NA residual length does not match cases used in fitting")
    k = model.rank
    hat, sigma = _linalg.lminfl(qrl["qr"], qrl["qraux"], k, e, 10 * eps)
    out = {"hat": hat, "sigma": sigma, "e": e}
    if do_coef:
        Q = r_qr_qy(qrl, np.eye(n, min(qrl["qr"].shape)))[:, :k]
        R = r_qr_R(qrl)[:k, :k]
        inv_rqtt = r_backsolve(R, np.ascontiguousarray(Q.T)).T
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(hat == 1, 0.0, e / (1 - hat))
        out["coefficients"] = inv_rqtt * v[:, None]
    return out


def _lm_influence(model, do_coef: bool) -> dict:
    """R's ``lm.influence(model, do.coef)`` for an lm or a glm (see
    :meth:`lm.lm_influence`)."""
    core = _lm_influence_core(model, do_coef)
    hat, sigma, e = core["hat"], core["sigma"], core["e"]
    coefficients = core.get("coefficients")
    if model.rank > 0 and model._na_dropped:
        hat = np.array(model._na_pad(hat))
        hat[np.isnan(hat)] = 0.0
        if coefficients is not None:
            coefficients = np.array(model._na_pad(coefficients))
            coefficients[np.isnan(coefficients)] = 0.0
        sigma = np.array(model._na_pad(sigma))
        with np.errstate(divide="ignore", invalid="ignore"):
            fill = float(np.sqrt(np.float64(r_sum(e * e)) / model.df_residuals))
        sigma[np.isnan(sigma)] = fill
    wt_res = model._na_pad(e)
    hat = np.array(hat)
    hat[hat > 1 - 10 * 2.0**-52] = 1.0
    out = {"hat": hat}
    if do_coef:
        names = model._estimable_names()
        out["coefficients"] = pl.DataFrame(
            {c: coefficients[:, i] for i, c in enumerate(names)}
        )
    out["sigma"] = sigma
    out["wt.res"] = wt_res
    return out


def _mlm_influence(model, do_coef: bool) -> dict:
    """R's ``lm.influence(model, do.coef)`` for an mlm: ``hat`` (``n``),
    ``coefficients`` (``n x k x q``, the change in each estimable
    coefficient of each response when the case is dropped), ``sigma`` and
    ``wt.res`` (``n x q``), from ``lminfl`` on the QR the responses share
    with every residual column. Residuals below ``100 * eps`` times the
    median of all of them in size are set to 0; when rows were dropped for
    missing values each component goes through ``naresid``, its NA or NaN
    entries becoming hat 0, coefficients 0 and sigma ``sqrt(sum(e^2) /
    df.residual)`` over every response. A model of rank 0 with ``do_coef``
    stops where R names its three dimensions on a matrix."""
    wt_res = model._mlm_weighted_residuals()
    e = wt_res[~np.isnan(wt_res).any(axis=1)]
    eps = 2.0**-52
    m0 = model._mlm_models[model._response_names[0]]
    dropped = not model._na_mask.all()
    with np.errstate(divide="ignore", invalid="ignore"):
        fill = float(
            np.sqrt(np.float64(r_sum(e.ravel(order="F") ** 2)) / model.df_residuals)
        )
    if model.rank == 0:
        n = wt_res.size
        if do_coef:
            raise ValueError("length of 'dimnames' [3] must match that of 'dims' [2]")
        hat, sigma, coefficients = np.zeros(n), np.full(n, fill), None
    else:
        e = e.copy()
        e[np.abs(e) < 100 * eps * r_median(np.abs(e).ravel(order="F"))] = 0.0
        qrl = m0._qr_list()
        n = qrl["qr"].shape[0]
        if e.shape[0] != n:
            raise ValueError(
                "non-NA residual length does not match cases used in fitting"
            )
        k = model.rank
        hat, sigma = _linalg.lminfl(qrl["qr"], qrl["qraux"], k, e, 10 * eps)
        coefficients = None
        if do_coef:
            Q = r_qr_qy(qrl, np.eye(n, min(qrl["qr"].shape)))[:, :k]
            R = r_qr_R(qrl)[:k, :k]
            inv_rqtt = r_backsolve(R, np.ascontiguousarray(Q.T)).T
            coefficients = np.zeros((n, k, e.shape[1]))
            with np.errstate(divide="ignore", invalid="ignore"):
                for j in range(e.shape[1]):
                    v = np.where(hat == 1, 0.0, e[:, j] / (1 - hat))
                    coefficients[:, :, j] = inv_rqtt * v[:, None]
        if dropped:
            hat = np.array(model._na_pad(hat))
            hat[np.isnan(hat)] = 0.0
            if coefficients is not None:
                coefficients = np.array(model._na_pad(coefficients))
                coefficients[np.isnan(coefficients)] = 0.0
            sigma = np.array(model._na_pad(sigma))
            sigma[np.isnan(sigma)] = fill
    hat = np.array(hat)
    hat[hat > 1 - 10 * eps] = 1.0
    out = {"hat": hat}
    if do_coef:
        out["coefficients"] = coefficients
    out["sigma"] = sigma
    out["wt.res"] = model._na_pad(e)
    return out


def _row_norm2(M: np.ndarray) -> np.ndarray:
    """``apply(M, 1, function(x) sqrt(sum(x*x)))``: each row's squares
    summed left to right from zero, as ``sum`` does, then the root."""
    acc = np.zeros(M.shape[0])
    for j in range(M.shape[1]):
        c = M[:, j]
        acc = acc + c * c
    return np.sqrt(acc)


_MLM_JOINT: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_hea_mlm_joint", default=None
)
"""An mlm's responses while its per-response models are built: ``labels``,
the ``n x ny`` matrix ``Y`` and, once the first model has formed it on the
design they share, the joint ``fit`` they each take their column of."""


def _lm_fit_column(fit: dict, j: int) -> dict:
    """Response ``j`` of a matrix-response :func:`_lm_fit` as that
    response's own fit: the shared QR with column ``j`` of the
    coefficients, residuals, fitted values and effects."""
    out = dict(fit)
    for key in ("coefficients", "residuals", "fitted", "effects"):
        v = fit[key]
        if v is not None and np.ndim(v) == 2:
            out[key] = np.ascontiguousarray(v[:, j])
    return out


def _lm_fit(x, y, w=None, offset=None, tol: float = 1e-7) -> dict:
    """R's ``lm.fit`` (``w`` None) and ``lm.wfit`` (lm.R:93, 151) on the full
    design ``x``, with ``lm()``'s branch for an empty model (lm.R:57).

    One ``Cdqrls`` (LINPACK ``dqrdc2`` with limited pivoting, then
    ``dqrsl``) of ``x * sqrt(w)`` against ``(y - offset) * sqrt(w)``; the
    coefficients past the rank are NA and the rest go back to their columns
    through the pivot; residuals are ``Cdqrls``'s divided by ``sqrt(w)`` and
    fitted values ``y - residuals`` plus the offset. Rows of weight 0 are
    left out of the fit and filled in from ``x0 %*% coef`` (NA coefficients
    as 0). ``qr``, ``qraux`` and ``effects`` belong to the rows fitted.

    A matrix ``y`` (an mlm's ``n x ny`` responses) is solved in the same
    one ``Cdqrls`` call, as R's ``lm.fit`` does: the coefficients are
    ``p x ny`` and the residuals, fitted values and effects ``n x ny``,
    with the offset and the weights applied to every column."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mat = y.ndim == 2
    if not mat:
        y = y.reshape(-1)
    n, p = x.shape
    n_ok = n if w is None else int(np.count_nonzero(w != 0))
    if offset is not None and mat:
        offset = np.asarray(offset, dtype=float)[:, None]
    if p == 0:
        return {
            "coefficients": np.zeros((0, y.shape[1])) if mat else np.zeros(0),
            "residuals": y if offset is None else y - offset,
            "fitted": 0.0 * y
            if offset is None
            else np.broadcast_to(offset, y.shape) + 0.0,
            "effects": None,
            "rank": 0,
            "pivot": np.zeros(0, dtype=int),
            "qr": np.zeros((n_ok, 0)),
            "qraux": np.zeros(0),
            "df_residual": n_ok,
        }
    if offset is not None:
        y = y - offset
    ok = None if w is None else (w != 0)
    if ok is not None and not ok.any():
        return {
            "coefficients": np.full(p, np.nan),
            "residuals": y[ok],
            "fitted": 0.0 * y[ok],
            "effects": None,
            "rank": 0,
            "pivot": np.arange(1, p + 1),
            "qr": np.zeros((0, p)),
            "qraux": np.zeros(p),
            "df_residual": 0,
        }
    if ok is None:
        z = _linalg.Cdqrls(x, y, tol)
    else:
        wts = np.sqrt(w[ok])
        wcol = wts[:, None] if mat else wts
        z = _linalg.Cdqrls(x[ok] * wts[:, None], y[ok] * wcol, tol)
    rank = int(z["rank"])
    pivot = np.asarray(z["pivot"], dtype=int)
    cz = np.array(z["coefficients"], dtype=float)
    if mat:
        cz = cz.reshape(p, -1)
    cz[rank:] = np.nan
    coef = np.empty_like(cz)
    coef[pivot - 1] = cz
    if ok is None:
        res = np.asarray(z["residuals"], dtype=float)
        fit = y - res
    else:
        res = np.asarray(z["residuals"], dtype=float) / wcol
        fit = y[ok] - res
        if not ok.all():
            c0 = np.where(np.isnan(coef), 0.0, coef)
            f0 = r_matprod(x[~ok], c0.reshape(p, -1))
            if not mat:
                f0 = f0.reshape(-1)
            res_all = y.copy()
            fit_all = y.copy()
            res_all[ok] = res
            res_all[~ok] = y[~ok] - f0
            fit_all[ok] = fit
            fit_all[~ok] = f0
            res, fit = res_all, fit_all
    if offset is not None:
        fit = fit + offset
    return {
        "coefficients": coef,
        "residuals": res,
        "fitted": fit,
        "effects": np.asarray(z["effects"], dtype=float),
        "rank": rank,
        "pivot": pivot,
        "qr": np.asarray(z["qr"], dtype=float),
        "qraux": np.asarray(z["qraux"], dtype=float),
        "df_residual": n_ok - rank,
    }

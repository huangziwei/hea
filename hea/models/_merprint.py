"""lme4 2.0-1's printing of a merMod fit (``R/lmer.R``: ``methTitle``, the
``.prt.*`` helpers, ``print.merMod``, ``print.summary.merMod``) and
reformulas 0.4.4's ``formatVC`` (``R/VarCorr.R``), on hea's R printing
primitives. Each function returns the text R writes, newlines included."""

from __future__ import annotations

import numpy as np

from .._rformat import (
    r_abbreviate,
    r_as_character_double,
    r_cat,
    r_format_num,
    r_print_coefmat,
    r_print_named_vector,
    r_print_string_matrix,
    r_strwrap,
    r_zapsmall,
)
from .._rquantile import r_quantile
from ..R.nmath import fround_vec

_COR_MAX = 12  # options(lme4.summary.cor.max = 12), lme4's zzz.R


def meth_title(glmm: bool, reml: bool, nagq: int = 1, nlmm: bool = False) -> str:
    """``methTitle(dims)``. ``paste("maximum likelihood", NULL)`` keeps its
    separator, so a linear or nonlinear ML title ends with a space."""
    kind = ("Linear", "Nonlinear", "Generalized linear", "Generalized nonlinear")[
        2 * int(glmm) + int(nlmm)
    ]
    if reml:
        how = "REML"
    elif glmm:
        how = "maximum likelihood " + (
            "(Laplace Approximation)"
            if nagq == 1
            else f"(Adaptive Gauss-Hermite Quadrature, nAGQ = {nagq})"
        )
    else:
        how = "maximum likelihood "
    return f"{kind} mixed model fit by {how}"


def prt_meth_tit(mtit: str, cls: str, width: int = 80) -> str:
    """``.prt.methTit``: one line, or the title wrapped by ``strwrap(width =
    w - 2, exdent = 2)`` with ``" [class]"`` after it."""
    if len(mtit) + 5 + len(cls) > width:
        lines = r_strwrap(mtit, width - 2, exdent=2)
        return r_cat(lines, " [", cls, "]", sep="", fill=True, width=width)
    return f"{mtit} ['{cls}']\n"


def prt_family(family: str | None, link: str | None) -> str:
    """``.prt.family``: ``cat(" Family:", f, paste(" (", link, ")"), fill =
    TRUE)``, nothing for a linear mixed model."""
    if family is None:
        return ""
    return r_cat(
        " Family:", family, None if link is None else f" ( {link} )", fill=True
    )


def prt_call(
    formula_lines: list[str],
    *,
    data=None,
    weights=None,
    offset=None,
    control=None,
    subset=None,
    long: bool = True,
) -> str:
    """``.prt.call``: the formula, then each of ``data``, ``weights``,
    ``offset``, ``control`` (``long`` only, and not ``"lmerControl()"``) and
    ``subset`` given (each a list of deparsed lines), labelled as R
    labels them."""
    out = r_cat("Formula:", formula_lines, fill=True)
    for label, value in (
        ("   Data:", data),
        ("Weights:", weights),
        (" Offset:", offset),
    ):
        if value is not None:
            out += r_cat(label, value, fill=True)
    if long and control and control != ["lmerControl()"]:
        out += r_cat("Control:", control, fill=True)
    if subset is not None:
        out += r_cat(" Subset:", subset, fill=True)
    return out


def prt_aictab(names: list[str], values, digits: int = 1) -> str:
    """``.prt.aictab``: ``round(aictab, digits)``; a lone REML criterion
    through ``cat`` (7 significant digits), else the table formatted jointly
    with ``df.resid`` formatted alone, printed as a named character vector."""
    t4 = fround_vec(np.asarray(values, dtype=float), digits)
    if names == ["REML"]:
        return r_cat("REML criterion at convergence:", float(t4[0]), fill=True)
    t4f = r_format_num(t4)
    k = names.index("df.resid")
    t4f[k] = r_format_num(t4[k : k + 1])[0]
    return r_print_named_vector(t4f, names, quote=False)


def prt_resids(resids, digits: int, title: str = "Scaled residuals:") -> str:
    """``.prt.resids``: ``zapsmall(quantile(resids, na.rm = TRUE), digits +
    1)`` named Min/1Q/Median/3Q/Max, printed at ``digits``, then a blank
    line."""
    r = np.asarray(resids, dtype=float)
    q = r_zapsmall(r_quantile(r[~np.isnan(r)]), digits + 1)
    out = r_cat(title, "\n")
    out += r_print_named_vector(q, ["Min", "1Q", "Median", "3Q", "Max"], digits=digits)
    return out + "\n"


def _format_corr(cor: np.ndarray, digits: int, maxdim: int) -> list[list[str]]:
    """``format_corr.default``: ``format(round(cor, digits), nsmall =
    digits)`` over the leading ``maxdim`` block, the diagonal and upper
    triangle blanked, a ``"..."`` row when truncated."""
    nr = cor.shape[0]
    newdim = min(maxdim, nr)
    x = cor[:newdim, :newdim]
    vals = r_format_num(fround_vec(x.ravel(order="F"), digits), nsmall=digits)
    cc = [
        [vals[i + j * newdim] if i > j else "" for j in range(newdim)]
        for i in range(newdim)
    ]
    if nr > maxdim:
        cc.append(["..."] * newdim)
    return cc


_COMP_OPTS = ("Variance", "Std.Dev.")


def _pmatch(x: list[str], table) -> list[int | None]:
    """``pmatch(x, table)``: exact matches first, then unique partial
    matches among the entries not yet matched; ``""`` matches nothing."""
    res: list[int | None] = [None] * len(x)
    used: set[int] = set()
    for i, v in enumerate(x):
        if v:
            for k, t in enumerate(table):
                if t == v and k not in used:
                    res[i] = k
                    used.add(k)
                    break
    for i, v in enumerate(x):
        if res[i] is None and v:
            cand = [k for k, t in enumerate(table) if k not in used and t.startswith(v)]
            if len(cand) == 1:
                res[i] = cand[0]
                used.add(cand[0])
    return res


def format_vc(
    terms,
    sc: float,
    use_scale: bool,
    *,
    digits: int,
    comp=("Std.Dev.",),
    maxdim: int = 10,
):
    """reformulas' ``formatVC``: ``terms`` is a list of ``(name, cnms,
    stddev, correlation)`` per random-effect term. All standard deviations
    (with the residual's when ``use_scale``) are formatted together, the
    variances as ``stddev^2``; correlations by :func:`_format_corr` at
    ``max(2, digits - 2)``; ``assemble_sdcor`` lays them out with the group
    name on each term's first row and the ``Corr`` columns dropped when all
    empty. ``comp`` is resolved by ``pmatch`` against ``Variance`` and
    ``Std.Dev.``. Returns ``(rows, col_labels)``."""
    comp = [comp] if isinstance(comp, str) else list(comp)
    mcc = _pmatch(comp, _COMP_OPTS)
    if any(m is None for m in mcc):
        raise ValueError(
            "Illegal 'comp': " + "".join(c for c, m in zip(comp, mcc) if m is None)
        )
    if not mcc:
        raise ValueError("Must report either standard deviations or variances")
    use_c = [_COMP_OPTS[m] for m in mcc]
    corr_digits = max(2, digits - 2)
    names = [t[0] for t in terms]
    sds = [np.asarray(t[2], dtype=float) for t in terms]
    rown = [list(t[1]) for t in terms]
    corr_out = [
        _format_corr(np.asarray(t[3], dtype=float), corr_digits, maxdim) for t in terms
    ]
    if use_scale:
        names.append("Residual")
        sds.append(np.array([sc]))
        rown.append([""])
        corr_out.append([[""]])
    flat = np.concatenate(sds)
    cols = []
    if "Variance" in use_c:
        cols.append(r_format_num(flat * flat, digits=digits))
    if "Std.Dev." in use_c:
        cols.append(r_format_num(flat, digits=digits))
    nm_flat = [n for r in rown for n in r]
    sdvar_out = []
    off = 0
    for s in sds:
        block = [[nm_flat[off + i], *(c[off + i] for c in cols)] for i in range(s.size)]
        if len(block) > maxdim:
            block = block[:maxdim] + [["..."] * len(block[0])]
        sdvar_out.append(block)
        off += s.size
    max_cols = max(len(c[0]) if c else 0 for c in corr_out)
    rows: list[list[str]] = []
    corr_rows: list[list[str]] = []
    for name, sv, cc in zip(names, sdvar_out, corr_out):
        nrow = max(len(sv), len(cc))
        width_sv = len(sv[0])
        for i in range(nrow):
            rows.append(
                [name if i == 0 else "", *(sv[i] if i < len(sv) else [""] * width_sv)]
            )
            crow = list(cc[i]) if i < len(cc) else []
            corr_rows.append(crow + [""] * (max_cols - len(crow)))
    col_labels = ["Groups", "Name", *(c for c in _COMP_OPTS if c in use_c)]
    if any(c != "" for r in corr_rows for c in r):
        rows = [r + c for r, c in zip(rows, corr_rows)]
        col_labels += ["Corr"] + [""] * (max_cols - 1)
    return rows, col_labels


def prt_vc(
    terms, sc: float, use_scale: bool, *, digits: int, comp=("Std.Dev.",)
) -> str:
    """``.prt.VC``: ``"Random effects:"`` and ``formatVC``'s character
    matrix printed unquoted, left-justified, with empty row names."""
    rows, cl = format_vc(terms, sc, use_scale, digits=digits, comp=comp)
    return "Random effects:\n" + r_print_string_matrix(rows, [""] * len(rows), cl)


def prt_grps(ngrps: dict, nobs: int, as_double: bool) -> str:
    """``.prt.grps``. ``summary``'s ``ngrps`` are doubles (``as.character``
    writes ``1e+05``), ``print``'s integers."""
    cnt = [
        r_as_character_double(float(v)) if as_double else str(int(v))
        for v in ngrps.values()
    ]
    groups = "; ".join(f"{k}, {v}" for k, v in zip(ngrps, cnt))
    return r_cat(f"Number of obs: {nobs}, groups: ", groups, fill=True)


def prt_fixef(names: list[str], values, digits: int) -> str:
    """``print.merMod``'s fixed effects: ``format(cf, digits)`` printed as a
    named character vector with ``print.gap = 2``."""
    if len(names) == 0:
        return "No fixed effect coefficients\n"
    vals = r_format_num(np.asarray(values, dtype=float), digits=digits)
    return "Fixed Effects:\n" + r_print_named_vector(vals, names, gap=2, quote=False)


def prt_fixef_corr(names: list[str], vcov: np.ndarray) -> str:
    """``print.summary.merMod``'s correlation block: Matrix's ``corMatrix``
    of the covariance (``x/sd/rep(sd, each = n)``, unit diagonal),
    ``format(round(x, 3), nsmall = 3)`` over the whole matrix, the
    strict lower triangle printed with ``abbreviate(rn, 11)`` rows and
    ``abbreviate(rn, 6)`` columns, first row and last column dropped."""
    p = vcov.shape[0]
    if p <= 1:
        return ""
    sd = np.sqrt(np.diag(vcov).copy())
    with np.errstate(invalid="ignore", divide="ignore"):
        x = vcov / sd[:, None] / sd[None, :]
    np.fill_diagonal(x, 1.0)
    vals = r_format_num(fround_vec(x.ravel(order="F"), 3), nsmall=3)
    rns = r_abbreviate(names, 11)
    cns = r_abbreviate(names, 6)
    rows = [
        [vals[i + j * p] if i > j else "" for j in range(p - 1)] for i in range(1, p)
    ]
    return "\nCorrelation of Fixed Effects:\n" + r_print_string_matrix(
        rows, rns[1:], cns[:-1]
    )


def corr_not_shown_message(p: int, nam: str = "x") -> str:
    """The message ``print.summary.merMod`` sends when ``p`` exceeds
    ``lme4.summary.cor.max``; ``nam`` is ``deparse(substitute(x))``, ``x``
    when the summary is auto-printed."""
    return (
        f"\nCorrelation matrix not shown by default, as p = {p} > {_COR_MAX}.\n"
        f"Use print({nam}, correlation=TRUE)  or\n"
        f"    vcov({nam})        if you need it\n"
    )


def show_correlation(p: int) -> bool:
    """``summary.merMod``'s default ``correlation = (p <= cor.max)``."""
    return p <= _COR_MAX


def coef_table(est, se, glmm: bool, use_sc: bool):
    """``summary.merMod``'s coefficient matrix: estimates, standard errors,
    their ratio as ``t value`` (``useSc``) or ``z value``, and for a GLMM
    ``Pr(>|z|) = 2*pnorm(|t|, lower.tail = FALSE)``. Returns
    ``(matrix, col_labels)``."""
    from ..R import nmath as _nmath

    est = np.asarray(est, dtype=float)
    se = np.asarray(se, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cf3 = est / se
    cols = [est, se, cf3]
    labels = ["Estimate", "Std. Error", "t value" if use_sc else "z value"]
    if glmm:
        cols.append(2.0 * _nmath.pnorm5_vec(np.abs(cf3), lower_tail=False))
        labels.append("Pr(>|z|)")
    return np.column_stack(cols), labels


def print_coefs(mat, row_labels, col_labels, digits: int) -> str:
    """``cat("\\nFixed effects:\\n")`` and ``printCoefmat(coefs, digits,
    signif.stars = TRUE)``."""
    return "\nFixed effects:\n" + r_print_coefmat(
        mat, row_labels, col_labels, digits=digits, signif_stars=True
    )

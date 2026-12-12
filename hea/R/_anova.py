"""R's ``anova`` data frame (``stats/R/anova.R``): :class:`Anova` with
``print.anova``, and ``stat.anova``'s test columns."""

from __future__ import annotations

import math
import re

import numpy as np
import polars as pl

from .._rformat import NA_REAL, r_cat, r_isna, r_print_coefmat
from . import distributions as _dist
from ._shared import match_arg


class Anova:
    """R's ``"anova"`` data frame: ``table`` holds its columns (an NA is a
    null), ``row_names`` its row names (``None`` for automatic ones, which
    print as ``[i,]``), and ``heading`` the lines ``print.anova`` writes
    above the table."""

    def __init__(
        self, table: pl.DataFrame, row_names: list[str] | None, heading: list[str]
    ):
        self.table = table
        self.row_names = None if row_names is None else list(row_names)
        self.heading = list(heading)

    def _print_text(self) -> str:
        """``print.anova``: the heading through ``cat(heading, sep = "\\n")``,
        then ``printCoefmat`` at ``digits = 5`` with no estimate columns,
        the ``" value"``/``F``/``Cp``/``Chisq`` columns as test statistics,
        the other non-``Df`` columns zapped, a last ``P(``/``Pr(`` column
        as p-values, and NA printed blank."""
        out = r_cat(*self.heading, sep="\n") if self.heading else ""
        cn = self.table.columns
        nc = len(cn)
        has_p = re.match(r"(P|Pr)\(", cn[nc - 1]) is not None
        zap_i = list(range(nc - 1 if has_p else nc))
        i = [j for j, c in enumerate(cn) if c[1:7] == " value"]
        i += [j for j, c in enumerate(cn) if c in ("F", "Cp", "Chisq")]
        if i:
            zap_i = [z for z in zap_i if z not in i]
        tst_i = i
        i = [j for j, c in enumerate(cn) if c.endswith("Df")]
        if i:
            zap_i = [z for z in zap_i if z not in i]
        x = np.empty((self.table.height, nc))
        for j, c in enumerate(cn):
            vals, na = _na_col(self.table, c)
            vals[na] = NA_REAL
            x[:, j] = vals
        return out + r_print_coefmat(
            x,
            self.row_names,
            cn,
            digits=5,
            has_pvalue=has_p,
            p_values=has_p,
            cs_ind=None,
            zap_ind=zap_i,
            tst_ind=tst_i,
            na_print="",
        )

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


class AnovaGam:
    """mgcv's ``anova.gam`` of one fit, ``summary.gam`` reclassed:
    ``pTerms_table`` holds the parametric terms' tests (``df``, ``F`` or
    ``Chi.sq``, ``p-value``) with row names ``pTerms_rows``, ``s_table``
    the smooths' (``edf``, ``Ref.df``, ``F`` or ``Chi.sq``, ``p-value``)
    with row names ``s_rows``; ``m`` is the number of smooths."""

    def __init__(
        self,
        family: str,
        link: str,
        formula_lines: list[str],
        pTerms_table: pl.DataFrame,
        pTerms_rows: list[str],
        s_table: pl.DataFrame,
        s_rows: list[str],
        m: int,
    ):
        self.family = family
        self.link = link
        self.formula_lines = list(formula_lines)
        self.pTerms_table = pTerms_table
        self.pTerms_rows = list(pTerms_rows)
        self.s_table = s_table
        self.s_rows = list(s_rows)
        self.m = m

    def _print_text(self) -> str:
        """``print.anova.gam``: ``print.family``, the formula, then each
        table through ``printCoefmat`` at ``digits = 4`` with a p-value
        column, no significance stars, NA printed as ``NA``."""
        link = f"{self.link} " if self.link else ""
        out = f"\nFamily: {self.family} \nLink function: {link}\n\n"
        out += "Formula:\n" + "".join(f"{ln}\n" for ln in self.formula_lines)
        if self.pTerms_rows:
            out += "\nParametric Terms:\n" + _gam_coefmat(
                self.pTerms_table, self.pTerms_rows
            )
        out += "\n"
        if self.m > 0:
            out += "Approximate significance of smooth terms:\n" + _gam_coefmat(
                self.s_table, self.s_rows
            )
        return out

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def _gam_coefmat(table: pl.DataFrame, rows: list[str]) -> str:
    """``printCoefmat(table, digits = 4, signif.stars = FALSE, has.Pvalue =
    TRUE, na.print = "NA")``."""
    x = np.empty((table.height, table.width))
    for j, c in enumerate(table.columns):
        vals, na = _na_col(table, c)
        vals[na] = NA_REAL
        x[:, j] = vals
    return r_print_coefmat(
        x,
        rows,
        table.columns,
        digits=4,
        signif_stars=False,
        has_pvalue=True,
        na_print="NA",
    )


def _deparse_chr(x: list[str]) -> str:
    """``deparse()`` of a character vector: one quoted string, or ``c(...)``."""
    q = [f'"{v}"' for v in x]
    return q[0] if len(q) == 1 else "c(" + ", ".join(q) + ")"


def _stat_anova(table: pl.DataFrame, *, test, scale, df_scale, n) -> pl.DataFrame:
    """R's ``stat.anova``: the test columns for an anova table's
    ``Deviance`` (or ``Rao``, or ``Sum of Sq``) column against ``scale``.
    ``"Chisq"``/``"LRT"``/``"Rao"`` add ``Pr(>Chi)``; ``"F"`` adds ``F`` and
    ``Pr(>F)`` on ``df_scale``; ``"Cp"`` adds ``Cp`` on ``n`` cases. A row
    with zero or NA df, or a negative statistic, tests NA."""
    test = match_arg(test, ("Rao", "LRT", "Chisq", "F", "Cp"))
    cn = table.columns
    dev_col = "Deviance" if "Deviance" in cn else None
    if test == "Rao":
        dev_col = "Rao" if "Rao" in cn else None
    if dev_col is None:
        dev_col = "Sum of Sq" if "Sum of Sq" in cn else None
    if test in ("Rao", "LRT", "Chisq"):
        dfs, dfs_na = _na_col(table, "Df")
        dev, dev_na = _na_col(table, dev_col)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = dev / scale * np.sign(dfs)
        na = dev_na | dfs_na
        na |= ~dfs_na & (dfs == 0)
        na |= vals < 0
        pv = _dist.pchisq(
            np.where(na, 0.0, vals),
            np.abs(np.where(dfs_na, 1.0, dfs)),
            lower_tail=False,
        )
        return table.with_columns(_na_series("Pr(>Chi)", pv, na))
    if test == "F":
        dfs, dfs_na = _na_col(table, "Df")
        dev, dev_na = _na_col(table, dev_col)
        with np.errstate(divide="ignore", invalid="ignore"):
            fvalue = (dev / dfs) / scale
        na = dev_na | dfs_na
        na |= ~dfs_na & (dfs == 0)
        na |= fvalue < 0
        pv = _dist.pf(
            np.where(na, 0.0, fvalue),
            np.abs(np.where(dfs_na, 1.0, dfs)),
            df_scale,
            lower_tail=False,
        )
        return table.with_columns(
            _na_series("F", fvalue, na), _na_series("Pr(>F)", pv, na)
        )
    if "RSS" in cn:
        rss, _ = _na_col(table, "RSS")
        rdf, _ = _na_col(table, "Res.Df")
    else:
        rss, _ = _na_col(table, "Resid. Dev")
        rdf, _ = _na_col(table, "Resid. Df")
    cp = rss + 2 * scale * (n - rdf)
    return table.with_columns(pl.Series("Cp", cp, dtype=pl.Float64, nan_to_null=False))


def _na_col(table: pl.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """A table column as doubles (NaN at an NA) and its NA (null) mask."""
    col = table[name]
    vals = col.cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    return vals, col.is_null().to_numpy()


def _na_series(name: str, values, na: np.ndarray) -> pl.Series:
    """``values`` as a Float64 column, null where ``na``."""
    vals = np.asarray(values, dtype=float).tolist()
    out = [None if k else v for v, k in zip(vals, na.tolist())]
    return pl.Series(name, out, dtype=pl.Float64, nan_to_null=False)


def _r_frame(cols: dict) -> pl.DataFrame:
    """A table from columns of doubles in R's coding: R's NA (``NA_REAL``,
    as R's arithmetic propagates it) becomes a null, any other NaN stays
    NaN."""
    out = {}
    for name, v in cols.items():
        vals = np.asarray(v, dtype=float).tolist()
        out[name] = pl.Series(
            name,
            [None if (math.isnan(x) and r_isna(x)) else x for x in vals],
            dtype=pl.Float64,
            nan_to_null=False,
        )
    return pl.DataFrame(out)

"""R's hypothesis-test family plus the ``htest`` / ``Anova`` print
containers and the rank-based helpers used by Lindeløv-style "tests as
lm" notebook constructions.

Every test function returns an :class:`HTest`; :func:`aov` returns an
:class:`AnovaTable`. R parameter conventions are kept: ``alternative`` ∈
{"two.sided", "greater", "less"}, ``conf_level=0.95``, ``correct=``
(continuity correction) where applicable.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .._dispatch import rs_fn
from .._rbase import r_max, r_min
from .._rformat import (
    NA_REAL,
    r_as_character_double,
    r_cat,
    r_deparse_scalar,
    r_format_num,
    r_format_pval,
    r_print_named_vector,
    r_print_string_matrix,
    r_strwrap,
)
from .._rlinalg import r_crossprod
from .._rmath1 import r_atanh, r_exp, r_expm1, r_log1p, r_tanh
from .._rpow import _r_div, _r_pow_di, _r_pow_scalar, _rpow_int
from .._rquantile import r_median
from .._rsum import (
    r_all_equal_msg,
    r_colsums,
    r_corcov,
    r_cumsum,
    r_mean,
    r_rowsums,
    r_sum,
    r_var,
    r_var_complete,
)
from . import _fexact
from . import distributions as _dist
from . import nmath as _nm
from ._shared import _as_array, _rfma
from .car import AnovaTable, anova_lm

_rs_dpermdist1 = rs_fn("dpermdist1")
_rs_dpermdist2 = rs_fn("dpermdist2")


def _avg_rank(a) -> np.ndarray:
    """R's ``rank(x)`` with ``ties.method = "average"`` on a numeric vector —
    stable (mergesort) order, tied runs share their mid-rank. Matches R and
    ``scipy.stats.rankdata(method="average")`` without the scipy dependency."""
    a = np.asarray(a, dtype=float)
    n = a.size
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    # tie runs i..j of the sorted values share the 1-based rank (i + j)/2 + 1
    start = np.flatnonzero(np.concatenate([[True], sa[1:] != sa[:-1]]))
    end = np.append(start[1:], n) - 1
    out = np.empty(n, dtype=float)
    out[order] = np.repeat((start + end) / 2.0 + 1.0, end - start + 1)
    return out


@dataclass
class HTest:
    """R's ``htest`` class as a Python dataclass.

    The fields are the list elements of R's object: ``method`` (a string,
    or R's character vector as a list of strings, each wrapped apart),
    ``statistic``, ``parameter`` and ``estimate`` as ``{name: value}``
    (R's named vectors), ``p_value``, ``conf_int`` with its
    ``conf_level`` attribute, ``null_value`` as ``{name: value}``,
    ``alternative`` (``None`` where R's test has none), ``data_name``; for
    a t-test ``stderr``, and for ``chisq.test`` the ``observed`` and
    ``expected`` counts and the Pearson ``residuals`` and standardized
    ``stdres``. ``None`` or an empty dict is R's ``NULL``. :meth:`print`
    and ``repr`` write ``stats:::print.htest``.
    """

    method: str | list[str]
    statistic: dict = field(default_factory=dict)
    parameter: dict = field(default_factory=dict)
    p_value: float | None = None
    conf_int: tuple | None = None
    estimate: dict = field(default_factory=dict)
    null_value: dict | None = None
    alternative: str | None = "two.sided"
    data_name: str = ""
    conf_level: float = 0.95
    stderr: float | None = None
    observed: np.ndarray | None = None
    expected: np.ndarray | None = None
    residuals: np.ndarray | None = None
    stdres: np.ndarray | None = None

    def _print_text(self, digits: int = 7, prefix: str = "\t") -> str:
        """``print.htest(x, digits, prefix)``."""
        width = int(0.9 * 80)  # strwrap's default, 0.9 * getOption("width")
        out = "\n"
        methods = [self.method] if isinstance(self.method, str) else self.method
        lines = []
        for m in methods:
            # strwrap gives an element without words a bare "", no prefix
            wrapped = r_strwrap(m, width)
            lines += [""] if wrapped == [""] else [prefix + ln for ln in wrapped]
        out += r_cat(lines, sep="\n")
        out += "\n"
        out += f"data:  {self.data_name}\n"
        items = []
        for part in (self.statistic, self.parameter):
            if part:
                vals = r_format_num(list(part.values()), digits=max(1, digits - 2))
                items += [f"{k} = {v}" for k, v in zip(part, vals)]
        if self.p_value is not None:
            fp = r_format_pval([self.p_value], digits=max(1, digits - 3))[0]
            items.append("p-value " + (fp if fp.startswith("<") else "= " + fp))
        out += r_cat(r_strwrap(", ".join(items), width), sep="\n")
        if self.alternative is not None:
            out += "alternative hypothesis: "
            nv = self.null_value
            if nv is not None:
                if len(nv) == 1:
                    alt_char = {
                        "two.sided": "not equal to",
                        "less": "less than",
                        "greater": "greater than",
                    }.get(self.alternative)
                    ((name, value),) = nv.items()
                    out += r_cat(
                        "true ", name, " is ", alt_char, " ", value, "\n", sep=""
                    )
                else:
                    out += f"{self.alternative}\nnull values:\n"
                    out += r_print_named_vector(
                        list(nv.values()), list(nv), digits=digits
                    )
            else:
                out += f"{self.alternative}\n"
        if self.conf_int is not None:
            lvl = r_format_num(
                [100 * self.conf_level],
                digits=max(2, digits - 4),
                trim=True,
                scipen=100,
            )[0]
            ci = r_format_num(list(self.conf_int[:2]), digits=digits)
            out += f"{lvl} percent confidence interval:\n {' '.join(ci)}\n"
        if self.estimate:
            out += "sample estimates:\n"
            out += r_print_named_vector(
                list(self.estimate.values()), list(self.estimate), digits=digits
            )
        return out + "\n"

    def print(self, digits: int = 7) -> None:
        """``print(x, digits)``."""
        sys.stdout.write(self._print_text(digits))

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def rank(x):
    """R's ``rank()`` with ``ties.method = "average"`` (R's default).

    Type-in / type-out: ``pl.Expr`` → ``pl.Expr``; ``pl.Series`` →
    ``pl.Series``; list / tuple / ndarray → ``np.ndarray`` (float, so
    downstream lm() formulas treat it as numeric).
    """
    if isinstance(x, pl.Expr):
        return x.rank("average")
    if isinstance(x, pl.Series):
        return x.rank("average")
    return _avg_rank(_as_array(x))


def signed_rank(x):
    """Lindeløv's ``signed_rank = function(x) sign(x) * rank(abs(x))``.

    Used to turn Wilcoxon signed-rank into an intercept-only ``lm``.
    Dispatches on input like :func:`rank`.
    """
    if isinstance(x, pl.Expr):
        return x.sign() * x.abs().rank("average")
    if isinstance(x, pl.Series):
        return x.sign() * x.abs().rank("average")
    arr = _as_array(x)
    return np.sign(arr) * _avg_rank(np.abs(arr))


p_adjust_methods = (
    "holm",
    "hochberg",
    "hommel",
    "bonferroni",
    "BH",
    "BY",
    "fdr",
    "none",
)


def p_adjust(p, method: str = "holm", n: int | None = None):
    """Adjust p-values for multiple comparisons — R's ``p.adjust``.

    Faithful port of ``stats::p.adjust`` (``p.adjust.R``). ``method`` is
    one of :data:`p_adjust_methods` (``"fdr"`` is an alias for ``"BH"``);
    ``n`` is the number of comparisons and defaults to the count of
    non-``NaN`` entries in ``p`` (matching R's lazy-evaluated
    ``n = length(p)`` after ``NA`` removal). ``NaN`` p-values pass through
    unchanged. Returns an :class:`numpy.ndarray`.
    """
    if method not in p_adjust_methods:
        raise ValueError(f"p_adjust: 'method' must be one of {p_adjust_methods!r}")
    if method == "fdr":  # back compatibility
        method = "BH"
    p0 = np.asarray(p, dtype=float).ravel().copy()  # output holder
    nna = ~np.isnan(p0)
    all_nna = bool(nna.all())
    pv = p0 if all_nna else p0[nna]
    lp = pv.size
    if n is None:
        n = lp
    if n < lp:
        raise ValueError("p_adjust: n >= length(p) is not TRUE")
    if n <= 1:
        return p0
    if n == 2 and method == "hommel":
        method = "hochberg"

    if method == "bonferroni":
        out = np.minimum(1.0, n * pv)
    elif method == "holm":
        i = np.arange(1, lp + 1)
        o = np.argsort(pv, kind="stable")
        ro = np.argsort(o)
        out = np.minimum(1.0, np.maximum.accumulate((n + 1 - i) * pv[o]))[ro]
    elif method == "hommel":
        if n > lp:
            pv = np.concatenate([pv, np.ones(n - lp)])
        i = np.arange(1, n + 1)
        o = np.argsort(pv, kind="stable")
        pv = pv[o]
        ro = np.argsort(o)
        qval = np.min(n * pv / i)
        q = np.full(n, qval)
        pa = q.copy()
        for j in range(n - 1, 1, -1):
            ij = np.arange(0, n - j + 1)
            i2 = np.arange(n - j + 1, n)
            q1 = np.min(j * pv[i2] / np.arange(2, j + 1))
            q[ij] = np.minimum(j * pv[ij], q1)
            q[i2] = q[n - j]
            pa = np.maximum(pa, q)
        res = np.maximum(pa, pv)
        out = res[ro[:lp]] if lp < n else res[ro]
    elif method == "hochberg":
        i = np.arange(lp, 0, -1)
        o = np.argsort(-pv, kind="stable")
        ro = np.argsort(o)
        out = np.minimum(1.0, np.minimum.accumulate((n + 1 - i) * pv[o]))[ro]
    elif method == "BH":
        i = np.arange(lp, 0, -1)
        o = np.argsort(-pv, kind="stable")
        ro = np.argsort(o)
        out = np.minimum(1.0, np.minimum.accumulate(n / i * pv[o]))[ro]
    elif method == "BY":
        i = np.arange(lp, 0, -1)
        o = np.argsort(-pv, kind="stable")
        ro = np.argsort(o)
        qsum = r_sum(1.0 / np.arange(1, n + 1))  # R's sum() is LDOUBLE
        out = np.minimum(1.0, np.minimum.accumulate(qsum * n / i * pv[o]))[ro]
    else:  # "none"
        out = pv

    p0[nna] = out
    return p0


def t_test(
    x,
    y=None,
    *,
    paired: bool = False,
    var_equal: bool = False,
    mu: float = 0.0,
    alternative: str = "two.sided",
    conf_level: float = 0.95,
) -> HTest:
    """R's ``t.test`` — faithful port of ``stats:::t.test.default``.

    - ``y=None``                       → one-sample t-test on ``x``.
    - ``y`` given, ``paired=True``     → paired t-test on ``x - y``.
    - ``y`` given, ``var_equal=False`` → Welch two-sample (**R's default**).
    - ``y`` given, ``var_equal=True``  → Student's pooled two-sample.

    Means and variances are R's ``mean`` and ``var``; the p-value and CI go
    through nmath's ``pt`` / ``qt``. NA and NaN are dropped (``!is.na``,
    both for the paired test), infinities kept, as in R.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"t_test(): unknown alternative {alternative!r}")
    if np.ndim(mu) != 0 or math.isnan(float(mu)):
        raise ValueError("'mu' must be a single number")
    if not (math.isfinite(conf_level) and 0.0 <= conf_level <= 1.0):
        raise ValueError("'conf.level' must be a single number between 0 and 1")
    mu = float(mu)
    x = _as_array(x)
    has_y = y is not None
    if has_y:
        y = _as_array(y)
        if paired:
            xok = yok = ~np.isnan(x) & ~np.isnan(y)
        else:
            yok = ~np.isnan(y)
            xok = ~np.isnan(x)
        y = y[yok]
    else:
        if paired:
            raise ValueError("'y' is missing for paired test")
        xok = ~np.isnan(x)
    x = x[xok]
    if paired:
        x = x - y
        y = None
    nx = len(x)
    mx = r_mean(x)
    vx = r_var(x)
    if y is None:
        if nx < 2:
            raise ValueError("not enough 'x' observations")
        df = float(nx - 1)
        stderr = math.sqrt(vx / nx)
        if not math.isnan(stderr) and stderr < 10 * _DBL_EPS * abs(mx):
            raise ValueError("data are essentially constant")
        tstat = (mx - mu) / stderr
        method = "Paired t-test" if paired else "One Sample t-test"
        estimate = {"mean difference" if paired else "mean of x": mx}
    else:
        ny = len(y)
        if nx < 1 or (not var_equal and nx < 2):
            raise ValueError("not enough 'x' observations")
        if ny < 1 or (not var_equal and ny < 2):
            raise ValueError("not enough 'y' observations")
        if var_equal and nx + ny < 3:
            raise ValueError("not enough observations")
        my = r_mean(y)
        vy = r_var(y)
        method = ("Welch " if not var_equal else "") + "Two Sample t-test"
        estimate = {"mean of x": mx, "mean of y": my}
        if var_equal:
            df = float(nx + ny - 2)
            v = 0.0
            if nx > 1:
                v = v + (nx - 1) * vx
            if ny > 1:
                v = v + (ny - 1) * vy
            v = v / df
            stderr = math.sqrt(v * (1 / nx + 1 / ny))
        else:
            stderrx = math.sqrt(vx / nx)
            stderry = math.sqrt(vy / ny)
            stderr = math.sqrt(stderrx * stderrx + stderry * stderry)
            df = _r_pow_scalar(stderr, 4.0) / (
                _r_pow_scalar(stderrx, 4.0) / (nx - 1)
                + _r_pow_scalar(stderry, 4.0) / (ny - 1)
            )
        if not math.isnan(stderr) and stderr < 10 * _DBL_EPS * max(abs(mx), abs(my)):
            raise ValueError("data are essentially constant")
        tstat = (mx - my - mu) / stderr

    if alternative == "less":
        pval = float(_dist.pt(tstat, df))
        cint = (-math.inf, tstat + float(_dist.qt(conf_level, df)))
    elif alternative == "greater":
        pval = float(_dist.pt(tstat, df, lower_tail=False))
        cint = (tstat - float(_dist.qt(conf_level, df)), math.inf)
    else:
        pval = float(2 * _dist.pt(-abs(tstat), df))
        alpha = 1 - conf_level
        c = float(_dist.qt(1 - alpha / 2, df))
        cint = (tstat + -c, tstat + c)
    null_name = (
        "mean difference" if paired else "difference in means" if has_y else "mean"
    )
    return HTest(
        method=method,
        statistic={"t": float(tstat)},
        parameter={"df": float(df)},
        p_value=pval,
        conf_int=(mu + cint[0] * stderr, mu + cint[1] * stderr),
        estimate=estimate,
        null_value={null_name: mu},
        alternative=alternative,
        conf_level=conf_level,
        data_name="x and y" if has_y else "x",
        stderr=float(stderr),
    )


def _dpermdist1(scores) -> list:
    """One-sample permutation density (permdist.c ``dpermdist1``): density of
    the sum of the positive elements over all sign-flips, for integer
    ``scores``. Returns the density over ``0 .. sum(scores)``."""
    if _rs_dpermdist1 is not None:
        return _rs_dpermdist1([int(v) for v in scores])
    n = len(scores)
    sum_a = int(sum(scores))
    dH = [0.0] * (sum_a + 1)
    dH[0] = 1.0
    s_a = 0
    for k in range(n):
        sk = int(scores[k])
        s_a += sk
        for i in range(s_a, sk - 1, -1):
            dH[i] += dH[i - sk]
    msum = 0.0
    for i in range(sum_a + 1):
        if not math.isfinite(dH[i]):
            raise ValueError("overflow error: cannot compute exact distribution")
        msum += dH[i]
    if not math.isfinite(msum) or msum == 0.0:
        raise ValueError("overflow error: cannot compute exact distribution")
    return [v / msum for v in dH]


def _dpermdist2(scores, m: int) -> list:
    """Two-sample permutation density (permdist.c ``dpermdist2``): density of
    ``sum(scores[first m])`` over all splits, for sorted integer ``scores``.
    Returns the density over the support ``min(scores) .. sum(scores)``."""
    if _rs_dpermdist2 is not None:
        return _rs_dpermdist2([int(v) for v in scores], int(m))
    n = len(scores)
    sum_a = m
    sum_b = 0
    for i in range(n - sum_a, n):
        sum_b += int(scores[i])
    sum_bp1 = sum_b + 1
    dH = [0.0] * ((sum_a + 1) * sum_bp1)
    dH[0] = 1.0
    s_a = 0
    s_b = 0
    for k in range(n):
        sk = int(scores[k])
        s_a = k + 1
        s_b += sk
        min_b = min(sum_b, s_b)
        for i in range(min(sum_a, s_a), 0, -1):
            idx = i * sum_bp1
            idx2 = (i - 1) * sum_bp1 - sk
            for j in range(min_b, sk - 1, -1):
                dH[idx + j] += dH[idx2 + j]
    idx = sum_a * sum_bp1 + 1
    ret = [dH[idx + j] for j in range(sum_b)]
    msum = 0.0  # naive sequential double (C's `double msum`); not Python sum()
    for v in ret:
        if not math.isfinite(v):
            raise ValueError("overflow error; cannot compute exact distribution")
        msum += v
    if not math.isfinite(msum) or msum == 0.0:
        raise ValueError("overflow error; cannot compute exact distribution")
    return [v / msum for v in ret]


def _rank_scores(z) -> tuple[int, list]:
    """``f <- 2 - all(z == floor(z))`` and ``sort(as.integer(f * z))``, after
    the rank-vector check of ``.dsignrank`` / ``.dwilcox``."""
    z = np.asarray(z, dtype=float)
    if not np.all(2 * z == np.floor(2 * z)) or np.any(z < 1):
        raise ValueError("'z' is not a rank vector")
    f = 2 - int(np.all(z == np.floor(z)))
    return f, np.sort((f * z).astype(np.int64)).tolist()


def _match_density(d, xv) -> np.ndarray:
    """``ifelse(is.na(w), 0, d[w])`` with ``w`` the 0-based position where
    ``xv`` matches ``0:(length(d) - 1)`` exactly."""
    d = np.asarray(d, dtype=float)
    xv = np.asarray(xv, dtype=float)
    ok = (xv == np.floor(xv)) & (xv >= 0) & (xv < d.size)
    out = np.zeros(xv.size)
    out[ok] = d[xv[ok].astype(np.int64)]
    return out


def _dsignrank_z(s, z) -> np.ndarray:
    """R's internal ``.dsignrank(s, n, z)`` — signed-rank density on support
    ``s`` given the rank vector ``z`` (ties/zeroes present)."""
    f, scores = _rank_scores(z)
    return _match_density(_dpermdist1(scores), f * np.asarray(s, dtype=float))


def _signrank_support(n, z) -> np.ndarray:
    """``.psignrank``'s support of V: ``0:(n(n+1)/2)``, halves when a score
    is not whole."""
    if np.all(z == np.floor(z)):
        return np.arange(0, int(n * (n + 1) / 2) + 1, dtype=float)
    return np.arange(0, int(n * (n + 1)) + 1, dtype=float) / 2.0


def _psignrank_z(q, n, z, lower_tail=True, cache=None) -> float:
    """R's internal ``.psignrank(q, n, z)`` — signed-rank CDF with ties.
    ``cache`` (a dict) keeps each density by its sorted ranks, which is all
    it depends on, for callers that evaluate it at many ``q``."""
    if z is None:
        return float(_nm.psignrank(q, n, lower_tail, False))
    z = np.asarray(z, dtype=float)
    key = (n, np.sort(z).tobytes()) if cache is not None else None
    sd = cache.get(key) if cache is not None else None
    if sd is None:
        s = _signrank_support(n, z)
        sd = (s, _dsignrank_z(s, z))
        if cache is not None:
            cache[key] = sd
    s, d = sd
    y = r_sum(d[s < q + 1e-8])
    return y if lower_tail else 1.0 - y


def _dwilcox_z(s, m, n, z) -> np.ndarray:
    """R's internal ``.dwilcox(s, m, n, z)`` — rank-sum density with ties."""
    if len(z) != m + n:
        raise ValueError("length(z) == m + n is not TRUE")
    f, scores = _rank_scores(z)
    d = _dpermdist2(scores, int(m))
    return _match_density(d, f * (np.asarray(s, dtype=float) + m * (m + 1) / 2.0) - 1)


def _pwilcox_z(q, m, n, z, lower_tail=True, cache=None) -> float:
    """R's internal ``.pwilcox(q, m, n, z)`` — rank-sum CDF with ties;
    ``cache`` as in :func:`_psignrank_z`. Without ties it is stats'
    ``pwilcox``, which frees nmath's cache on exit."""
    if z is None:
        return float(_dist.pwilcox(q, m, n, lower_tail, False))
    z = np.asarray(z, dtype=float)
    key = (m, n, np.sort(z).tobytes()) if cache is not None else None
    sd = cache.get(key) if cache is not None else None
    if sd is None:
        if np.all(z == np.floor(z)):
            s = np.arange(0, int(m * n) + 1, dtype=float)
        else:
            s = np.arange(0, int(2 * m * n) + 1, dtype=float) / 2.0
        sd = (s, _dwilcox_z(s, m, n, z))
        if cache is not None:
            cache[key] = sd
    s, d = sd
    y = r_sum(d[s < q + 1e-8])
    return y if lower_tail else 1.0 - y


def _wilcox_correct_level(correct) -> int:
    """R's ``correct`` normalization: logical TRUE→0 / FALSE→-1 (continuity
    on / off); an integer 0..3 selects the Edgeworth-expansion order."""
    if isinstance(correct, bool):
        return (1 if correct else 0) - 1
    ic = int(correct)
    if ic not in (0, 1, 2, 3):
        raise ValueError("'correct' must be an integer between 0 and 3")
    return ic


def wilcox_test(
    x,
    y=None,
    *,
    mu: float = 0.0,
    paired: bool = False,
    alternative: str = "two.sided",
    exact: bool | None = None,
    correct=True,
    conf_int: bool = False,
    conf_level: float = 0.95,
    tol_root: float = 1e-4,
    digits_rank: float = math.inf,
) -> HTest:
    """R's ``wilcox.test`` — Wilcoxon signed-rank / rank-sum test.

    Port of R 4.6.0's ``wilcox.test.default``: the statistic (``V``
    signed-rank, ``W`` rank-sum) and the p-value from the exact
    distribution for small samples (``exact = (n < 50)``, resp. ``n.x < 50
    && n.y < 50``) through nmath's ``psignrank``/``pwilcox``, or with ties
    or zeroes the exact permutation distribution (Streitberg-Röhmel,
    ``permdist.c``); otherwise R's normal approximation with the
    tie-corrected variance.

    ``correct`` follows R: ``True`` (default) applies the continuity
    correction, ``False`` disables it, and an integer 0..3 selects the
    Edgeworth-expansion order for the asymptotic tail. ``digits_rank``
    rounds the data to that many significant digits before ranking.

    ``conf_int`` adds R's interval for the location (shift) at
    ``conf_level`` and its estimate: exact, the order statistics of the
    Walsh averages (differences) at the null quantiles, or with ties the
    permutation distribution scanned over them, with the Hodges-Lehmann
    estimate and the level achieved; asymptotic, the roots of the normal
    approximation found by ``uniroot`` to ``tol_root``.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"wilcox_test(): unknown alternative {alternative!r}")
    if np.ndim(mu) != 0 or not math.isfinite(float(mu)):
        raise ValueError("'mu' must be a single number")
    if conf_int and not (
        np.ndim(conf_level) == 0
        and math.isfinite(float(conf_level))
        and 0 < conf_level < 1
    ):
        raise ValueError("'conf.level' must be a single number between 0 and 1")
    mu = float(mu)
    icorrect = _wilcox_correct_level(correct)
    x = _as_array(x)

    null_name = "location shift" if (paired or y is not None) else "location"
    if y is not None:
        y = _as_array(y)
        data_name = "x and y"
        if paired:
            if len(x) != len(y):
                raise ValueError("'x' and 'y' must have the same length")
            ok = ~np.isnan(x) & ~np.isnan(y)
            x = x[ok] - y[ok]
            y = None
        else:
            y = y[~np.isnan(y)]
    else:
        data_name = "x"
        if paired:
            raise ValueError("'y' is missing for paired test")
    x = x[~np.isnan(x)]
    if len(x) < 1:
        raise ValueError("not enough (non-missing) 'x' observations")

    cint = None
    if y is None:  # one-sample / paired: Wilcoxon signed-rank
        method = "Wilcoxon signed rank test"
        n = float(len(x))
        use_exact = (n < 50) if exact is None else exact
        xm = x - mu
        if use_exact:
            zero = np.any(xm == 0)
            r = _avg_rank(np.abs(_signif_rank(xm, digits_rank)))
            ties = len(np.unique(r)) != len(r)
            V = r_sum(r[xm > 0])
            z = r[xm != 0] if (ties or zero) else None
            method = "Wilcoxon signed rank exact test"
            if alternative == "two.sided":
                m = (r_sum(z) / 2.0) if z is not None else n * (n + 1) / 4
                p = (
                    _psignrank_z(V - 0.25, n, z, lower_tail=False)
                    if V > m
                    else _psignrank_z(V, n, z)
                )
                pval = min(2.0 * p, 1.0)
            elif alternative == "greater":
                pval = _psignrank_z(V - 0.25, n, z, lower_tail=False)
            else:  # less
                pval = _psignrank_z(V, n, z)
            if conf_int:
                cint = _wilcox_one_cint_exact(x, n, z, alternative, conf_level)
        else:
            zero = np.any(xm == 0)
            nz = n
            if zero:
                xm = xm[xm != 0]
                nz = float(len(xm))
            r = _avg_rank(np.abs(_signif_rank(xm, digits_rank)))
            ties = len(np.unique(r)) != len(r)
            V = r_sum(r[xm > 0])
            mean = nz * (nz + 1) / 4.0
            sigma = math.sqrt(nz * (nz + 1) * (2 * nz + 1) / 24.0 - _ties_sum(r) / 48.0)
            ic = 0 if (icorrect > 0 and (ties or zero)) else icorrect
            pval = _wilcox_pval_asymp(V - mean, sigma, alternative, ic, n=n)
            if icorrect >= 0:
                method += " with continuity correction"
            if conf_int:
                cint = _wilcox_one_cint_asymp(
                    x, n, alternative, conf_level, icorrect >= 0, tol_root, digits_rank
                )
        return _wilcox_result(
            method, {"V": V}, pval, null_name, mu, alternative, data_name, cint
        )

    if len(y) < 1:
        raise ValueError("not enough 'y' observations")
    method = "Wilcoxon rank sum test"
    n_x = float(len(x))
    n_y = float(len(y))
    use_exact = ((n_x < 50) and (n_y < 50)) if exact is None else exact
    r = _avg_rank(_signif_rank(np.concatenate([x - mu, y]), digits_rank))
    ties = len(np.unique(r)) != len(r)
    W = r_sum(r[: len(x)]) - n_x * (n_x + 1) / 2.0
    if use_exact:
        z = r if ties else None
        method = "Wilcoxon rank sum exact test"
        if alternative == "two.sided":
            cache: dict = {}
            pval = min(
                2.0 * _pwilcox_z(W, n_x, n_y, z, cache=cache),
                2.0 * _pwilcox_z(W - 0.25, n_x, n_y, z, lower_tail=False, cache=cache),
                1.0,
            )
        elif alternative == "greater":
            pval = _pwilcox_z(W - 0.25, n_x, n_y, z, lower_tail=False)
        else:  # less
            pval = _pwilcox_z(W, n_x, n_y, z)
        if conf_int:
            cint = _wilcox_two_cint_exact(x, y, n_x, n_y, z, alternative, conf_level)
    else:
        mean = n_x * n_y / 2.0
        sigma = math.sqrt(
            (n_x * n_y / 12.0)
            * ((n_x + n_y + 1) - _ties_sum(r) / ((n_x + n_y) * (n_x + n_y - 1)))
        )
        ic = 0 if (icorrect > 0 and ties) else icorrect
        pval = _wilcox_pval_asymp(W - mean, sigma, alternative, ic, m=n_x, n=n_y)
        if icorrect >= 0:
            method += " with continuity correction"
        if conf_int:
            cint = _wilcox_two_cint_asymp(
                x,
                y,
                n_x,
                n_y,
                alternative,
                conf_level,
                icorrect >= 0,
                tol_root,
                digits_rank,
            )
    return _wilcox_result(
        method, {"W": W}, pval, null_name, mu, alternative, data_name, cint
    )


def _wilcox_result(method, stat, pval, null_name, mu, alternative, data_name, cint):
    """The ``htest`` list, with ``c(RVAL, CINT)``'s interval, its level and
    the estimate when ``cint`` is given."""
    out = HTest(
        method=method,
        statistic=stat,
        p_value=float(pval),
        null_value={null_name: mu},
        alternative=alternative,
        data_name=data_name,
    )
    if cint is not None:
        out.conf_int, out.conf_level, out.estimate = cint
    return out


def _signif_rank(v: np.ndarray, digits_rank: float) -> np.ndarray:
    """``if(is.finite(digits.rank)) signif(x, digits.rank) else x``."""
    if not math.isfinite(digits_rank):
        return v
    return np.array([_nm.fprec(float(t), digits_rank) for t in v], dtype=float)


def _ties_sum(r: np.ndarray) -> float:
    """``sum(NTIES^3 - NTIES)`` for ``NTIES <- table(r)``."""
    nties = np.unique(r, return_counts=True)[1].astype(float)
    return r_sum(_rpow_int(nties, 3) - nties)


def _r_at(v: np.ndarray, k) -> float | None:
    """``v[k]`` for a whole double ``k``: NA past the end, ``None`` for
    R's empty ``v[0]``."""
    k = math.trunc(k)
    if k < 1:
        return None
    return float(v[k - 1]) if k <= v.size else NA_REAL


def _r_mid(a: float | None, b: float | None) -> float | None:
    """``(a + b) / 2`` where an empty operand makes the result empty."""
    return None if a is None or b is None else (a + b) / 2


def _r_true(v: float, test) -> bool:
    """``if (test(v))``: a NaN ``v`` is R's NA condition, an error."""
    if math.isnan(v):
        raise ValueError("missing value where TRUE/FALSE needed")
    return test(v)


def _r_sort_drop_na(v: np.ndarray) -> np.ndarray:
    """``sort(v)``: increasing, NA and NaN left out, equal values (``-0``
    and ``0``) in their order, as R's radix sort leaves them."""
    return np.sort(v[~np.isnan(v)], kind="stable")


def _cint_lower(diffs, ptail, alpha, toler):
    """wilcox.test.R's ``lower(alpha)``: the smallest ``diffs[k]`` past
    which the upper tail at the midpoint exceeds ``alpha``, and the tail
    achieved before it. ``ptail`` takes ``None`` for R's empty vector and
    gives NaN for an NA shift."""
    n_d = diffs.size
    alpha = alpha + toler
    pi = 0.0
    mu = -math.inf
    first = _r_at(diffs, 1)
    if _r_true(ptail(None if first is None else first - 1, False), lambda p: p > alpha):
        return mu, pi
    for k in range(1, n_d):
        p = ptail(_r_mid(_r_at(diffs, k), _r_at(diffs, k + 1)), False)
        if _r_true(p, lambda v: v > alpha):
            mu = _r_at(diffs, k)
            break
        pi = p
    if not math.isfinite(mu):
        mu = _r_at(diffs, n_d)
    return mu, pi


def _cint_upper(diffs, ptail, alpha, toler):
    """wilcox.test.R's ``upper(alpha)``, the mirror of :func:`_cint_lower`
    from the top. ``seq(n.d - 1L, 1L)`` counts up through 0 and 1 when
    ``n.d`` is 1."""
    n_d = diffs.size
    alpha = alpha + toler
    pi = 0.0
    mu = math.inf
    last = _r_at(diffs, n_d)
    if _r_true(ptail(None if last is None else last + 1), lambda p: p > alpha):
        return mu, pi
    for k in range(n_d - 1, 0, -1) if n_d >= 2 else range(n_d - 1, 2):
        p = ptail(_r_mid(_r_at(diffs, k), _r_at(diffs, k + 1)))
        if _r_true(p, lambda v: v > alpha):
            mu = _r_at(diffs, k + 1)
            break
        pi = p
    if not math.isfinite(mu):
        mu = _r_at(diffs, 1)
    return mu, pi


def _cint_scan(diffs, ptail, alternative, alpha, toler):
    """The tied branch of the exact intervals: the interval and the
    achieved ``alpha``."""
    if alternative == "two.sided":
        lo, lp = _cint_lower(diffs, ptail, alpha / 2, toler)
        hi, up = _cint_upper(diffs, ptail, alpha / 2, toler)
        return (lo, hi), lp + up
    if alternative == "greater":
        lo, lp = _cint_lower(diffs, ptail, alpha, toler)
        return (lo, math.inf), lp
    hi, up = _cint_upper(diffs, ptail, alpha, toler)
    return (-math.inf, hi), up


def _cint_quantile(diffs, alternative, alpha, toler, qdist, pdist, total):
    """The untied branch of the exact intervals: the order statistics of
    ``diffs`` at the quantiles ``qdist`` of the null distribution ``pdist``
    (``total`` its largest value), and the achieved ``alpha``."""
    a = alpha / 2 if alternative == "two.sided" else alpha
    qu = qdist(a)
    if pdist(qu) <= a + toler:
        qu = qu + 1
    if qu == 0:
        return (-math.inf, math.inf), 0.0
    ql = total - qu
    tail = pdist(math.trunc(qu) - 1)
    if alternative == "two.sided":
        return (_r_at(diffs, qu), _r_at(diffs, ql + 1)), 2 * tail
    if alternative == "greater":
        return (_r_at(diffs, qu), math.inf), tail
    return (-math.inf, _r_at(diffs, ql + 1)), tail


def _wilcox_one_cint_exact(x, n, z, alternative, conf_level):
    """``.wilcox_test_one_cint_exact``: the interval from the Walsh averages
    (``qsignrank`` without ties or zeroes, the permutation distribution
    scanned over them otherwise), its achieved level, and the
    Hodges-Lehmann estimate ``median(diffs)``."""
    alpha = 1 - conf_level
    i, j = np.triu_indices(x.size)
    diffs = _r_sort_drop_na(x[i] + x[j]) / 2
    toler = 10 * _nm._DBL_EPSILON
    if z is None:
        ci, achieved = _cint_quantile(
            diffs,
            alternative,
            alpha,
            toler,
            lambda a: _nm.qsignrank(a, n),
            lambda q: _nm.psignrank(q, n),
            n * (n + 1) / 2,
        )
    else:
        cache: dict = {}

        def ptail(mu, lower=True):
            if mu is not None and math.isnan(mu):
                return math.nan
            xm = x[:0] if mu is None else x - mu
            zz = _avg_rank(np.abs(xm))
            v = r_sum(zz[xm > 0])
            return _psignrank_z(v, n, zz, lower_tail=lower, cache=cache)

        ci, achieved = _cint_scan(diffs, ptail, alternative, alpha, toler)
    return ci, 1 - achieved, {"(pseudo)median": r_median(diffs)}


def _wilcox_two_cint_exact(x, y, n_x, n_y, z, alternative, conf_level):
    """``.wilcox_test_two_cint_exact``: as :func:`_wilcox_one_cint_exact`
    over the differences ``x[i] - y[j]`` with stats' ``qwilcox``/``pwilcox``,
    each freeing nmath's cache on exit: a cache left by a larger ``(m, n)``
    is reused, unrefilled, for a smaller one."""
    alpha = 1 - conf_level
    diffs = _r_sort_drop_na(np.subtract.outer(x, y).ravel(order="F"))
    toler = 10 * _nm._DBL_EPSILON
    if z is None:
        ci, achieved = _cint_quantile(
            diffs,
            alternative,
            alpha,
            toler,
            lambda a: _dist.qwilcox(a, n_x, n_y),
            lambda q: _dist.pwilcox(q, n_x, n_y),
            n_x * n_y,
        )
    else:
        cache: dict = {}
        nx = x.size

        def ptail(mu, lower=True):
            if mu is not None and math.isnan(mu):
                return math.nan
            zz = _avg_rank(np.concatenate([x[:0] if mu is None else x - mu, y]))
            w = r_sum(zz[:nx]) - n_x * (n_x + 1) / 2
            if lower:
                return _pwilcox_z(w, n_x, n_y, zz, cache=cache)
            return _pwilcox_z(w - 0.25, n_x, n_y, zz, lower_tail=False, cache=cache)

        ci, achieved = _cint_scan(diffs, ptail, alternative, alpha, toler)
    return ci, 1 - achieved, {"difference in location": r_median(diffs)}


def _r_or(a: float, b: float, test_a, test_b) -> bool:
    """R's ``test_a(a) || test_b(b)`` with NA for a NaN operand."""
    ta = None if math.isnan(a) else test_a(a)
    if ta:
        return True
    tb = None if math.isnan(b) else test_b(b)
    if tb:
        return True
    if ta is None or tb is None:
        raise ValueError("missing value where TRUE/FALSE needed")
    return False


def _wilcox_one_cint_asymp(
    x, n, alternative, conf_level, correct, tol_root, digits_rank
):
    """``.wilcox_test_one_cint_asymp``: the limits where the normal
    approximation of the signed-rank statistic of ``x - d`` (zeroes
    dropped) reaches the quantiles, found by ``uniroot`` between ``min(x)``
    and ``max(x)``, ``alpha`` doubled until they are within reach; the
    estimate is the root without continuity correction."""
    alpha = 1 - conf_level
    state = {"correct": correct}
    mumin = mumax = math.nan
    w_min = w_max = math.nan
    if n > 0:
        mumin = r_min(x)
        mumax = r_max(x)

        def W(d):
            xd = x - d
            xd = xd[xd != 0]
            nx = float(xd.size)
            dr = _avg_rank(np.abs(_signif_rank(xd, digits_rank)))
            zd = r_sum(dr[xd > 0]) - nx * (nx + 1) / 4
            sigma = math.sqrt(nx * (nx + 1) * (2 * nx + 1) / 24 - _ties_sum(dr) / 48)
            if sigma == 0:
                warnings.warn(
                    "cannot compute confidence interval when all observations "
                    "are zero or tied",
                    stacklevel=2,
                )
            corr = _wilcox_sign_half(zd, alternative) if state["correct"] else 0.0
            return _r_div(zd - corr, sigma)

        w_min = W(mumin)
        w_max = W(mumax) if math.isfinite(w_min) else NA_REAL
    if n == 0 or not math.isfinite(w_max):
        ci = (
            -math.inf if alternative == "less" else math.nan,
            math.inf if alternative == "greater" else math.nan,
        )
        return ci, 0.0, {"midrange": (mumin + mumax) / 2}

    def root(zq):
        return _nm.uniroot(
            lambda d: W(d) - zq,
            mumin,
            mumax,
            tol=tol_root,
            f_lower=w_min - zq,
            f_upper=w_max - zq,
        )

    def qn(p, lower=True):
        return _nm.qnorm5(p, 0.0, 1.0, lower, False)

    def unreachable():
        return alpha >= 1 or 1 - conf_level < alpha * 0.75

    level = conf_level
    if alternative == "two.sided":
        while _r_or(
            w_min - qn(alpha / 2, False),
            w_max - qn(alpha / 2),
            lambda v: v < 0,
            lambda v: v > 0,
        ):
            alpha = alpha * 2
        if unreachable():
            level = 1 - min(1.0, alpha)
            warnings.warn("requested conf.level not achievable", stacklevel=2)
        if alpha < 1:
            ci = (root(qn(alpha / 2, False)), root(qn(alpha / 2)))
        else:
            ci = (r_median(x), r_median(x))
    elif alternative == "greater":
        while _r_true(w_min - qn(alpha, False), lambda v: v < 0):
            alpha = alpha * 2
        if unreachable():
            level = 1 - min(1.0, alpha)
            warnings.warn("requested conf.level not achievable", stacklevel=2)
        ci = (root(qn(alpha, False)) if alpha < 1 else r_median(x), math.inf)
    else:
        while _r_true(w_max - qn(alpha / 2), lambda v: v > 0):
            alpha = alpha * 2
        if unreachable():
            level = 1 - min(1.0, alpha)
            warnings.warn("requested conf.level not achievable", stacklevel=2)
        ci = (-math.inf, root(qn(alpha)) if alpha < 1 else r_median(x))
    state["correct"] = False
    est = _nm.uniroot(W, mumin, mumax, tol=tol_root)
    return ci, level, {"(pseudo)median": est}


def _wilcox_two_cint_asymp(
    x, y, n_x, n_y, alternative, conf_level, correct, tol_root, digits_rank
):
    """``.wilcox_test_two_cint_asymp``: the limits where the normal
    approximation of the rank-sum statistic of ``x - d`` against ``y``
    reaches the quantiles, by ``uniroot`` between ``min(x) - max(y)`` and
    ``max(x) - min(y)`` (an end when the root lies beyond it); the estimate
    is the root without continuity correction."""
    alpha = 1 - conf_level
    mumin = r_min(x) - r_max(y)
    mumax = r_max(x) - r_min(y)
    state = {"correct": correct}
    nx = x.size

    def W(d):
        dr = _avg_rank(_signif_rank(np.concatenate([x - d, y]), digits_rank))
        dz = r_sum(dr[:nx]) - n_x * (n_x + 1) / 2 - n_x * n_y / 2
        corr = _wilcox_sign_half(dz, alternative) if state["correct"] else 0.0
        sigma = math.sqrt(
            (n_x * n_y / 12)
            * ((n_x + n_y + 1) - _ties_sum(dr) / ((n_x + n_y) * (n_x + n_y - 1)))
        )
        if sigma == 0:
            warnings.warn(
                "cannot compute confidence interval when all observations are tied",
                stacklevel=2,
            )
        return _r_div(dz - corr, sigma)

    w_min = W(mumin)
    w_max = W(mumax)

    def root(zq):
        f_lower = w_min - zq
        if f_lower <= 0:
            return mumin
        f_upper = w_max - zq
        if f_upper >= 0:
            return mumax
        return _nm.uniroot(
            lambda d: W(d) - zq,
            mumin,
            mumax,
            tol=tol_root,
            f_lower=f_lower,
            f_upper=f_upper,
        )

    def qn(p, lower=True):
        return _nm.qnorm5(p, 0.0, 1.0, lower, False)

    if alternative == "two.sided":
        ci = (root(qn(alpha / 2, False)), root(qn(alpha / 2)))
    elif alternative == "greater":
        ci = (root(qn(alpha, False)), math.inf)
    else:
        ci = (-math.inf, root(qn(alpha)))
    state["correct"] = False
    est = _nm.uniroot(W, mumin, mumax, tol=tol_root)
    return ci, conf_level, {"difference in location": est}


def _wilcox_sign_half(z: float, alternative: str) -> float:
    """The continuity correction: ``sign(z) * 0.5`` two-sided, ``0.5``
    for ``"greater"``, ``-0.5`` for ``"less"``."""
    if alternative == "two.sided":
        if math.isnan(z):
            return z
        return 0.5 if z > 0 else (-0.5 if z < 0 else 0.0)
    return 0.5 if alternative == "greater" else -0.5


def _wilcox_pval_asymp(zdiff, sigma, alternative, icorrect, *, n, m=None):
    """R's ``.wilcox_test_*_pval_asymp`` tail: continuity-corrected normal, with
    the Fellingham-Stoker Edgeworth expansion when ``icorrect >= 1``.
    ``m`` distinguishes the two-sample (``m`` set) from one-sample kernel."""
    if icorrect >= 0:
        correction = {
            "two.sided": math.copysign(0.5, zdiff) if zdiff != 0 else 0.0,
            "greater": 0.5,
            "less": -0.5,
        }[alternative]
    else:
        correction = 0.0
    z = (zdiff - correction) / sigma

    def F(zz, lower_tail=True):
        y = float(_nm.pnorm5(zz, 0.0, 1.0, lower_tail, False))
        if icorrect < 1:
            return y
        # R's n, n.x and n.y are doubles and its ^ is R_pow: x*x at 2, the
        # sequential products at 3 and 4 for |x| <= 11, libm pow otherwise
        if m is None:  # one-sample signed-rank Edgeworth
            nf = float(n)
            n4 = 12 * (3 * (nf * nf) + 3 * nf - 1)
            d4 = 5 * nf * (nf + 1) * (2 * nf + 1)
            l4 = -n4 / d4
            n6 = 576 * (3 * _r_pow_scalar(nf, 4.0) + 6 * (nf * nf) - 3 * nf + 1)
            v = nf * (nf + 1) * (2 * nf + 1)
            d6 = 7 * (v * v)
            l6 = n6 / d6
        else:  # two-sample rank-sum Edgeworth
            mf, nf = float(m), float(n)
            n4 = mf * mf + nf * nf + mf * nf + mf + nf
            d4 = 20 * mf * nf * (mf + nf + 1)
            l4 = -n4 / d4
            n6 = (
                2 * (_r_pow_scalar(mf, 4.0) + _r_pow_scalar(nf, 4.0))
                + 4 * mf * nf * (mf * mf + nf * nf)
                + 6 * (mf * mf) * (nf * nf)
                + 4 * (_r_pow_scalar(mf, 3.0) + _r_pow_scalar(nf, 3.0))
                + 7 * mf * nf * (mf + nf)
                + (mf * mf + nf * nf)
                + 2 * mf * nf
                - (mf + nf)
            )
            w = mf + nf + 1
            d6 = 210 * (mf * mf) * (nf * nf) * (w * w)
            l6 = n6 / d6
        z2, z4 = zz * zz, _r_pow_scalar(zz, 4.0)
        e = l4 / 24 * zz * (z2 - 3)
        if icorrect > 1:
            e += l6 / 720 * zz * (z4 - 10 * z2 + 15)
        if icorrect > 2:
            e += (
                35
                * (l4 * l4)
                / 40320
                * zz
                * (_r_pow_scalar(zz, 6.0) - 21 * z4 + 105 * z2 - 105)
            )
        return (y - e) if lower_tail else (y + e)

    if alternative == "less":
        return F(z)
    if alternative == "greater":
        return F(z, lower_tail=False)
    p = F(z)
    return 2.0 * min(p, 1.0 - p)


_PRHO_C = (
    0.2274,
    0.2531,
    0.1745,
    0.0758,
    0.1033,
    0.3932,
    0.0879,
    0.0151,
    0.0072,
    0.0831,
    0.0131,
    4.6e-4,
)


def _prho(n, is_, lower_tail):
    """AS 89 (src/prho.c) — Pr[S >= is] (or Pr[S < is] if ``lower_tail``) for the
    Spearman statistic S = (n^3-n)(1-rho)/6. Exact for n <= 9, Edgeworth else."""
    (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12) = _PRHO_C
    n_small = 9
    pv = 0.0 if lower_tail else 1.0
    if n <= 1:
        return pv
    if is_ <= 0.0:
        return pv
    n3 = float(n)
    n3 *= _rfma(n3, n3, -1.0) / 3.0  # (n^3 - n)/3
    if is_ > n3:
        return 1 - pv
    if n <= n_small:  # exact by full permutation enumeration
        import itertools

        nfac = math.factorial(n)
        if is_ == n3:
            ifr = 1
        else:
            ifr = 0
            for perm in itertools.permutations(range(1, n + 1)):
                ise = 0
                for i in range(n):
                    d = i + 1 - perm[i]
                    ise += d * d
                if is_ <= ise:
                    ifr += 1
        return (nfac - ifr if lower_tail else ifr) / nfac
    y = float(n)
    b = 1 / y
    x = (6.0 * (is_ - 1) * b / _rfma(y, y, -1.0) - 1) * math.sqrt(y - 1)
    y = x * x
    u = (
        x
        * b
        * _rfma(
            y,
            _rfma(
                -(y * b),
                _rfma(
                    -y,
                    _rfma(y * b, _rfma(-c12, y, c11), _rfma(-c10, b, c9)),
                    _rfma(c8, b, c7),
                ),
                _rfma(b, _rfma(c6, b, c5), -c4),
            ),
            _rfma(b, _rfma(c3, b, c2), c1),
        )
    )
    y = u / math.exp(y / 2.0)
    pv = (-y if lower_tail else y) + _nm.pnorm5(x, 0.0, 1.0, lower_tail, False)
    if pv < 0:
        pv = 0.0
    if pv > 1:
        pv = 1.0
    return pv


def _ckendall(k, n, w):
    """Count permutations of size n with T = k concordant pairs (kendall.c)."""
    u = n * (n - 1) // 2
    if k < 0 or k > u:
        return 0.0
    if w[n] is None:
        w[n] = [-1.0] * (u + 1)
    if w[n][k] < 0:
        if n == 1:
            w[n][k] = 1.0 if k == 0 else 0.0
        else:
            s = 0.0
            for i in range(n):
                s += _ckendall(k - i, n - 1, w)
            w[n][k] = s
    return w[n][k]


def _pkendall(q, n):
    """R's ``pKendall`` (src/kendall.c) — P(T <= q) for Kendall's exact stat."""
    q = math.floor(q + 1e-7)
    if q < 0:
        return 0.0
    if q > n * (n - 1) // 2:
        return 1.0
    w = [None] * (n + 1)
    p = 0.0
    j = 0
    while j <= q:
        p += _ckendall(j, n, w)
        j += 1
    return p / _nm.gammafn(n + 1)


def _r_cor_kendall(x: np.ndarray, y: np.ndarray) -> float:
    """``cor(x, y, method = "kendall")`` for two vectors without NA:
    ``cor``'s ``rank`` of each, then cov.c's ``cov_na_2`` Kendall branch
    (a vector with no unequal pair gives NA with R's warning)."""
    return float(r_corcov(_avg_rank(x), _avg_rank(y), cor=True, kendall=True)[0])


def cor_test(
    x,
    y,
    *,
    method: str = "pearson",
    alternative: str = "two.sided",
    conf_level: float = 0.95,
    continuity: bool = False,
    exact: bool | None = None,
) -> HTest:
    """R's ``cor.test`` (``cor.test.default``) with ``method`` in
    {pearson, kendall, spearman}, on the complete cases of ``x`` and ``y``.

    - **pearson**: ``t`` on ``n - 2`` df from ``cor(x, y)``, and for
      ``n > 3`` the Fisher-z interval.
    - **kendall**: the exact ``T`` (``pKendall``) when ``exact`` (default
      ``n < 50``) and there are no ties, else the normal ``z`` with the
      tie-corrected variance and, with ``continuity``, the correction.
    - **spearman**: ``S = (n^3 - n)(1 - rho)/6`` with AS 89 (``pRho``) when
      ``exact`` (default) and ``n <= 1290`` without ties, else the ``t``
      approximation.

    The estimates are stats' C ``cor``: Pearson's two-pass covariance, the
    same on ranks for Spearman, and cov.c's sign sums for Kendall.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"cor_test(): unknown alternative {alternative!r}")
    if method not in ("pearson", "kendall", "spearman"):
        raise ValueError(f"unknown method: {method}")
    x = _as_array(x)
    y = _as_array(y)
    if len(x) != len(y):
        raise ValueError("'x' and 'y' must have the same length")
    ok = ~(np.isnan(x) | np.isnan(y))
    x = x[ok]
    y = y[ok]
    n = len(x)

    if method == "pearson":
        if n < 3:
            raise ValueError("not enough finite observations")
        r = float(r_corcov(x, y, cor=True)[0])
        df = n - 2
        stat = math.sqrt(df) * r / math.sqrt(1 - r * r)
        conf_int = None
        if n > 3:
            if not (math.isfinite(conf_level) and 0 <= conf_level <= 1):
                raise ValueError("'conf.level' must be a single number between 0 and 1")
            z = r_atanh(r)
            sigma = 1 / math.sqrt(n - 3)
            if alternative == "less":
                cint = (-math.inf, z + sigma * float(_dist.qnorm(conf_level)))
            elif alternative == "greater":
                cint = (z - sigma * float(_dist.qnorm(conf_level)), math.inf)
            else:
                q = float(_dist.qnorm((1 + conf_level) / 2))
                cint = (z + -sigma * q, z + sigma * q)
            conf_int = (r_tanh(cint[0]), r_tanh(cint[1]))
        if alternative == "less":
            pval = float(_dist.pt(stat, df))
        elif alternative == "greater":
            pval = float(_dist.pt(stat, df, lower_tail=False))
        else:
            pval = 2 * min(
                float(_dist.pt(stat, df)), float(_dist.pt(stat, df, lower_tail=False))
            )
        return HTest(
            method="Pearson's product-moment correlation",
            statistic={"t": stat},
            parameter={"df": df},
            p_value=pval,
            conf_int=conf_int,
            estimate={"cor": r},
            null_value={"correlation": 0.0},
            alternative=alternative,
            conf_level=conf_level,
            data_name="x and y",
        )

    if n < 2:
        raise ValueError("not enough finite observations")
    ties = min(len(np.unique(x)), len(np.unique(y))) < n
    if method == "kendall":
        r = _r_cor_kendall(x, y)
        if not math.isfinite(r):
            return HTest(
                method="Kendall's rank correlation tau",
                statistic={"T": NA_REAL},
                p_value=NA_REAL,
                estimate={"tau": NA_REAL},
                null_value={"tau": 0.0},
                alternative=alternative,
                data_name="x and y",
            )
        if exact is None:
            exact = n < 50
        if exact and not ties:
            q = float(round((r + 1) * n * (n - 1) / 4))
            if alternative == "two.sided":
                if q > n * (n - 1) / 4:
                    p = 1 - _pkendall(q - 1, n)
                else:
                    p = _pkendall(q, n)
                pval = min(2 * p, 1)
            elif alternative == "greater":
                pval = 1 - _pkendall(q - 1, n)
            else:
                pval = _pkendall(q, n)
            return HTest(
                method="Kendall's rank correlation tau",
                statistic={"T": q},
                p_value=float(pval),
                estimate={"tau": r},
                null_value={"tau": 0.0},
                alternative=alternative,
                data_name="x and y",
            )
        xties = _tie_counts(x)
        yties = _tie_counts(y)
        T0 = n * (n - 1.0) / 2
        T1 = r_sum(xties * (xties - 1)) / 2
        T2 = r_sum(yties * (yties - 1)) / 2
        S = r * math.sqrt((T0 - T1) * (T0 - T2))
        v0 = n * (n - 1.0) * (2 * n + 5.0)
        vt = r_sum(xties * (xties - 1) * (2 * xties + 5))
        vu = r_sum(yties * (yties - 1) * (2 * yties + 5))
        v1 = r_sum(xties * (xties - 1)) * r_sum(yties * (yties - 1))
        v2 = r_sum(xties * (xties - 1) * (xties - 2)) * r_sum(
            yties * (yties - 1) * (yties - 2)
        )
        var_S = (
            (v0 - vt - vu) / 18
            + v1 / (2.0 * n * (n - 1.0))
            + v2 / (9.0 * n * (n - 1.0) * (n - 2.0))
        )
        if exact and ties:
            warnings.warn("cannot compute exact p-value with ties")
        if continuity:
            S = float(np.sign(S)) * (abs(S) - 1)
        stat = S / math.sqrt(var_S)
        if alternative == "less":
            pval = float(_dist.pnorm(stat))
        elif alternative == "greater":
            pval = float(_dist.pnorm(stat, lower_tail=False))
        else:
            pval = 2 * min(
                float(_dist.pnorm(stat)), float(_dist.pnorm(stat, lower_tail=False))
            )
        return HTest(
            method="Kendall's rank correlation tau",
            statistic={"z": stat},
            p_value=pval,
            estimate={"tau": r},
            null_value={"tau": 0.0},
            alternative=alternative,
            data_name="x and y",
        )

    if exact is None:
        exact = True
    r = float(r_corcov(_avg_rank(x), _avg_rank(y), cor=True)[0])
    if not math.isfinite(r):
        return HTest(
            method="Spearman's rank correlation rho",
            statistic={"S": NA_REAL},
            p_value=NA_REAL,
            estimate={"rho": NA_REAL},
            null_value={"rho": 0.0},
            alternative=alternative,
            data_name="x and y",
        )
    n3 = _r_pow_scalar(float(n), 3.0)

    def pspearman(q, lower_tail):
        if n <= 1290 and exact:
            return float(_prho(n, round(q) + 2 * int(lower_tail), lower_tail))
        den = (n * (float(n) * n - 1)) / 6
        if continuity:
            den = den + 1
        rr = 1 - q / den
        return float(
            _dist.pt(
                rr / math.sqrt((1 - rr * rr) / (n - 2)),
                df=n - 2,
                lower_tail=not lower_tail,
            )
        )

    q = (n3 - n) * (1 - r) / 6
    if ties and exact:
        exact = False
        warnings.warn("Cannot compute exact p-value with ties")
    if alternative == "two.sided":
        p = pspearman(q, False) if q > (n3 - n) / 6 else pspearman(q, True)
        pval = min(2 * p, 1)
    elif alternative == "greater":
        pval = pspearman(q, True)
    else:
        pval = pspearman(q, False)
    return HTest(
        method="Spearman's rank correlation rho",
        statistic={"S": q},
        p_value=float(pval),
        estimate={"rho": r},
        null_value={"rho": 0.0},
        alternative=alternative,
        data_name="x and y",
    )


def _r_vec(v) -> np.ndarray:
    """A copy of ``v`` laid out as R lays out a double vector of its
    length, the address the vendor BLAS rounds by."""
    from .linalg import r_vector_like

    out = r_vector_like(np.size(v))
    out[:] = np.ravel(v)
    return out


def _r_qr_solve(a: np.ndarray, b, tol: float = 1e-7) -> np.ndarray:
    """``qr.solve(a, b, tol)`` for a vector ``b``: LINPACK ``dqrdc2`` and
    R's full-rank test, then ``qr.coef``'s ``dqrcf``, which is ``dqrsl``
    with job 100 overwriting a copy of ``b`` with ``Q'b`` and writing the
    coefficients. The copies are laid out as R's ``.Fortran`` copies."""
    from .linalg import dqrdc2, dqrsl, r_vector_like

    a = np.asarray(a, dtype=float)
    nr, nc = a.shape
    qr, qraux, _, rank = dqrdc2(a, tol)
    if rank != min(nr, nc):
        raise ValueError("singular matrix 'a' in solve")
    y = _r_vec(b)
    coef = r_vector_like(rank)
    *_, info = dqrsl(qr, nr, rank, qraux, y, 100, qty=y, b=coef)
    if info:
        raise ValueError("exact singularity in 'qr.coef'")
    return coef


def _tie_counts(v: np.ndarray) -> np.ndarray:
    """``table(v[duplicated(v)]) + 1``: ``duplicated`` compares the values
    exactly; ``table``'s factor then has the sorted values as
    ``as.character`` writes them for levels (15 significant digits, so two
    values that print alike are counted together)."""
    v = np.asarray(v, dtype=float)
    _, first = np.unique(v, return_index=True)
    dup = np.ones(v.size, dtype=bool)
    dup[first] = False
    vals = v[dup]
    levels = dict.fromkeys(r_as_character_double(float(t)) for t in np.unique(vals))
    cnt = Counter(r_as_character_double(float(t)) for t in vals)
    return np.array([cnt[lab] + 1 for lab in levels], dtype=float)


def kruskal_test(formula: str, data: pl.DataFrame) -> HTest:
    """R's ``kruskal.test(y ~ group, data)``.

    Only the formula form is supported here — that's what the notebook
    uses. The numeric LHS is grouped by the RHS factor; the tie-corrected H
    statistic and its p-value (nmath ``pchisq``) match ``kruskal.test.R`` —
    bit-exact to R, no scipy.
    """
    if "~" not in formula:
        raise ValueError("formula must look like 'y ~ group'")
    lhs, rhs = [s.strip() for s in formula.split("~", 1)]
    x, gc, k = _complete_groups(
        data[lhs], data[rhs], "all observations are in the same group"
    )
    n = len(x)
    if n < 2:
        raise ValueError("not enough observations")
    r = _avg_rank(x)
    # TIES <- table(x): x's levels as factor() writes them
    tc, nt = _r_factor_codes(pl.Series(x), keep_unused=False)
    ties = np.bincount(tc, minlength=nt).astype(float)
    rs = np.array([r_sum(rg) for rg in _split_groups(r, gc, k)])
    stat = r_sum(rs * rs / np.bincount(gc, minlength=k))
    nf = float(n)
    H = (12.0 * stat / (n * (n + 1)) - 3.0 * (n + 1)) / (
        1.0 - r_sum(_rpow_int(ties, 3) - ties) / (_r_pow_scalar(nf, 3.0) - n)
    )
    pval = float(_dist.pchisq(H, k - 1, lower_tail=False))
    return HTest(
        method="Kruskal-Wallis rank sum test",
        statistic={"Kruskal-Wallis chi-squared": float(H)},
        parameter={"df": int(k - 1)},
        p_value=pval,
        alternative=None,
        data_name=f"{lhs} by {rhs}",
    )


def _complete_groups(x, g, few_groups: str) -> tuple[np.ndarray, np.ndarray, int]:
    """``OK <- complete.cases(x, g); x <- x[OK]; g <- factor(g[OK])``, the
    head kruskal.test, fligner.test and (through model.frame's ``na.omit``)
    oneway.test share: the values as doubles (an infinite one stays), each
    one's 0-based level, and the level count, with R's stop ``few_groups``
    below two levels."""
    sx = _as_series(x)
    sg = _as_series(g)
    if len(sx) != len(sg):
        raise ValueError("'x' and 'g' must have the same length")
    ok = pl.Series(~(_is_na(sx) | _is_na(sg)))
    xv = sx.filter(ok).cast(pl.Float64).to_numpy()
    codes, k = _r_factor_codes(sg.filter(ok), keep_unused=False)
    if k < 2:
        raise ValueError(few_groups)
    return xv, codes, k


def _block_design(y, groups, blocks) -> np.ndarray:
    """The blocks x groups matrix friedman.test and quade.test rank within
    rows, its rows with an NA dropped (``y[complete.cases(y), ]``): ``y``
    itself when it is a matrix, else ``y`` placed by the levels of
    ``factor(blocks)`` and ``factor(groups)``, after R's stops for an NA
    label, unequal lengths and a design that is not unreplicated and
    complete (``table(groups, blocks) != 1``)."""
    if groups is None and blocks is None and np.ndim(y) == 2:
        mat = np.array(y, dtype=float)
    else:
        sy, sg, sb = _as_series(y), _as_series(groups), _as_series(blocks)
        if _is_na(sg).any() or _is_na(sb).any():
            raise ValueError("NAs are not allowed in 'groups' or 'blocks'")
        if not len(sy) == len(sg) == len(sb):
            raise ValueError("'y', 'groups' and 'blocks' must have the same length")
        gc, ng = _r_factor_codes(sg, keep_unused=True)
        bc, nb = _r_factor_codes(sb, keep_unused=True)
        tab = np.zeros((ng, nb), dtype=np.int64)
        np.add.at(tab, (gc, bc), 1)
        if np.any(tab != 1):
            raise ValueError("not an unreplicated complete block design")
        mat = np.empty((nb, ng))
        mat[bc, gc] = sy.cast(pl.Float64).to_numpy()
    return mat[~np.isnan(mat).any(axis=1)]


def _as_series(v) -> pl.Series:
    """A vector argument as a Series (nulls and NaN kept). A numpy string
    array goes through a list, which polars reads twice as fast."""
    if isinstance(v, pl.Series):
        return v
    if isinstance(v, np.ndarray):
        return pl.Series(v.tolist()) if v.dtype.kind == "U" else pl.Series(v)
    return pl.Series(list(v), strict=False)


def _split_groups(x: np.ndarray, codes: np.ndarray, k: int) -> list[np.ndarray]:
    """``split(x, g)`` for ``g``'s 0-based level ``codes`` (none NA): the
    elements of each level, in level order, each in the order they come in;
    one stable (radix, for fewer than 2^15 levels) sort."""
    o = np.argsort(codes.astype(np.int16 if k < 1 << 15 else np.int64), kind="stable")
    return np.split(x[o], np.cumsum(np.bincount(codes, minlength=k))[:-1])


def _is_na(s: pl.Series) -> np.ndarray:
    """``is.na``: null, and NaN in a float column."""
    na = s.is_null()
    if s.dtype.is_float():
        na = na | s.is_nan().fill_null(True)
    return na.to_numpy()


def _r_factor_parts(s: pl.Series, keep_unused: bool):
    """``as.factor(s)`` (``keep_unused``: an Enum keeps every category) or
    ``factor(s)`` (only the levels present): each element's 0-based level,
    -1 where ``s`` is NA, the level count, and a function giving the
    levels. A column that is not a factor has its sorted distinct values for
    levels, a double written as ``as.character`` writes it, so two doubles
    that agree to 15 significant digits share a level."""
    from .._polars_compat import cat_pool
    from .._uniquecombs import _r_text_classes
    from ..formula import _factor_levels

    na = _is_na(s)
    codes = np.full(len(s), -1, dtype=np.int64)
    if s.dtype == pl.Enum and keep_unused:
        codes[~na] = s.to_physical().to_numpy()[~na].astype(np.int64)
        levels = cat_pool(s).to_list()
        return codes, len(levels), lambda: levels
    present = s.filter(pl.Series(~na))
    if s.dtype.is_float():
        u, inv = np.unique(present.to_numpy(), return_inverse=True)
        cls = _r_text_classes(u)
        codes[~na] = cls[inv.reshape(-1)]
        nlev = int(cls[-1]) + 1 if cls.size else 0

        def float_levels():
            first = np.zeros(nlev, dtype=np.int64)
            first[cls[::-1]] = np.arange(cls.size - 1, -1, -1)
            return [r_as_character_double(float(u[i])) for i in first]

        return codes, nlev, float_levels
    levels = _factor_levels(present)
    if present.dtype in (pl.Categorical, pl.Enum):
        keys, lk = present.cast(pl.String), [str(v) for v in levels]
    else:
        keys, lk = present, levels
    idx = keys.replace_strict(lk, list(range(len(levels))), return_dtype=pl.Int64)
    codes[~na] = idx.to_numpy()
    return codes, len(levels), lambda: levels


def _r_factor(s: pl.Series, keep_unused: bool = False) -> tuple[np.ndarray, list]:
    """The codes and the levels of :func:`_r_factor_parts`."""
    codes, _, levels = _r_factor_parts(s, keep_unused)
    return codes, levels()


def _r_factor_codes(s: pl.Series, keep_unused: bool) -> tuple[np.ndarray, int]:
    """The codes and the level count of :func:`_r_factor_parts`, without
    writing the levels."""
    codes, nlev, _ = _r_factor_parts(s, keep_unused)
    return codes, nlev


def _r_xtab(x, y, *, keep_unused: bool) -> tuple[np.ndarray, int, int]:
    """``OK <- complete.cases(x, y)`` then ``table(f(x[OK]), f(y[OK]))``
    with ``f`` as in :func:`_r_factor_codes`: the counts over every pair of
    levels, and the two level counts."""
    sx = _as_series(x)
    sy = _as_series(y)
    ok = pl.Series(~(_is_na(sx) | _is_na(sy)))
    cx, nx = _r_factor_codes(sx.filter(ok), keep_unused)
    cy, ny = _r_factor_codes(sy.filter(ok), keep_unused)
    tbl = np.zeros((nx, ny))
    np.add.at(tbl, (cx, cy), 1.0)
    return tbl, nx, ny


def chisq_test(
    x,
    y=None,
    *,
    p=None,
    correct: bool = True,
    rescale_p: bool = False,
    simulate_p_value: bool = False,
    B: int = 2000,
) -> HTest:
    """R's ``chisq.test``.

    A matrix (a data frame is taken as one) is a contingency table, unless
    one of its dimensions is 1; two vectors are cross-tabulated
    (``factor`` of each on their complete cases); one vector is tested
    against the probabilities ``p`` (uniform by default, rescaled to sum
    to 1 with ``rescale_p``). Yates' correction applies to a 2x2 table
    when ``correct``. ``simulate_p_value`` gives the Monte Carlo p-value
    from ``B`` tables with the margins fixed (``r2dtable``) or ``B``
    multinomial samples, drawn from R's random stream, with ``df = NA``.
    R's warning that the approximation may be incorrect is raised when an
    expected count is below 5.
    """
    dname = "x"
    if isinstance(x, pl.DataFrame):
        x = x.to_numpy()
    is_matrix = isinstance(x, np.ndarray) and x.ndim == 2
    if is_matrix and min(x.shape) == 1:
        x = x.ravel(order="F")
        is_matrix = False
    if not is_matrix and y is not None:
        if len(x) != len(y):
            raise ValueError("'x' and 'y' must have the same length")
        x, nlx, nly = _r_xtab(x, y, keep_unused=False)
        if nlx < 2 or nly < 2:
            raise ValueError("'x' and 'y' must have at least 2 levels")
        is_matrix = True
        dname = "x and y"
    xa = np.asarray(x, dtype=float)
    if np.any(xa < 0) or np.any(np.isnan(xa)):
        raise ValueError("all entries of 'x' must be nonnegative and finite")
    n = r_sum(xa)
    if n == 0:
        raise ValueError("at least one entry of 'x' must be positive")
    almost_1 = 1 - 64 * _nm._DBL_EPSILON
    sim_meth = (
        f" with simulated p-value\n\t (based on {r_as_character_double(float(B))}"
        " replicates)"
    )
    if is_matrix:
        method = "Pearson's Chi-squared test"
        nr, nc = xa.shape
        sr = r_rowsums(xa)
        sc = r_colsums(xa)
        E = np.outer(sr, sc) / n
        # the cell residual variance, Agresti (2007) (2.9), through outer()
        r_, c_ = sr[:, None], sc[None, :]
        V = c_ * r_ * (n - r_) * (n - c_) / _r_pow_scalar(n, 3.0)
        if simulate_p_value and np.all(sr > 0) and np.all(sc > 0):
            method += sim_meth
            tmp = _chisq_sim(sr, sc, int(B), E, _dist._r_rng())
            d = xa - E
            stat = r_sum(np.sort((d * d / E).ravel(order="F"))[::-1])
            parameter = NA_REAL
            pval = (1 + r_sum(tmp >= almost_1 * stat)) / (B + 1)
        else:
            if simulate_p_value:
                warnings.warn("cannot compute simulated p-value with zero marginals")
            yates = 0.0
            if correct and nr == 2 and nc == 2:
                yates = min(0.5, float(np.min(np.abs(xa - E))))
                if yates > 0:
                    method += " with Yates' continuity correction"
            d = np.abs(xa - E) - yates
            stat = r_sum(d * d / E)
            parameter = (nr - 1) * (nc - 1)
            pval = float(_dist.pchisq(stat, parameter, lower_tail=False))
    else:
        if xa.ndim > 1:
            raise ValueError("invalid 'x'")
        if len(xa) == 1:
            raise ValueError("'x' must at least have 2 elements")
        pv = (
            np.full(len(xa), 1 / len(xa))
            if p is None
            else np.atleast_1d(np.asarray(p, dtype=float))
        )
        if len(xa) != len(pv):
            raise ValueError("'x' and 'p' must have the same number of elements")
        if np.any(pv < 0):
            raise ValueError("probabilities must be non-negative.")
        if abs(r_sum(pv) - 1) > math.sqrt(_nm._DBL_EPSILON):
            if rescale_p:
                pv = pv / r_sum(pv)
            else:
                raise ValueError("probabilities must sum to 1.")
        method = "Chi-squared test for given probabilities"
        E = n * pv
        V = n * pv * (1 - pv)
        d = xa - E
        stat = r_sum(d * d / E)
        if simulate_p_value:
            method += sim_meth
            nx = len(xa)
            nn = int(n)
            idx = _dist._r_rng().sample_prob(pv, int(B) * nn, replace=True)
            sm = np.asarray(idx).reshape((int(B), nn))
            ss = np.empty(int(B))
            for b in range(int(B)):
                tab = np.bincount(sm[b], minlength=nx).astype(float)
                db = tab - E
                ss[b] = r_sum(db * db / E)
            parameter = NA_REAL
            pval = (1 + r_sum(ss >= almost_1 * stat)) / (B + 1)
        else:
            parameter = len(xa) - 1
            pval = float(_dist.pchisq(stat, parameter, lower_tail=False))
    if np.any(E < 5) and math.isfinite(parameter):
        warnings.warn("Chi-squared approximation may be incorrect")
    return HTest(
        method=method,
        statistic={"X-squared": stat},
        parameter={"df": parameter},
        p_value=float(pval),
        alternative=None,
        data_name=dname,
        observed=xa,
        expected=E,
        residuals=(xa - E) / np.sqrt(E),
        stdres=(xa - E) / np.sqrt(V),
    )


def _mc_fact(n):
    """Cumulative log-factorial ``fact[i] = fact[i-1] + log(i)`` — the exact
    array chisqsim.c/Smirnov_sim build (NOT ``lgammafn``)."""
    fact = [0.0] * (n + 1)
    for i in range(2, n + 1):
        fact[i] = fact[i - 1] + math.log(i)
    return fact


def _chisq_sim(sr, sc, B, expected, rng):
    """R's ``chisq_sim`` (chisqsim.c) — ``B`` Pearson X² statistics from random
    tables (rcont2) with the given margins. Column-major cell traversal and the
    cumulative ``fact`` match the C, so the stream is bit-exact to ``set.seed``."""
    sr = [int(v) for v in sr]
    sc = [int(v) for v in sc]
    n = int(sum(sr))
    fact = _mc_fact(n)
    e = np.asarray(expected, dtype=float)
    nrow = len(sr)
    ncol = len(sc)
    out = np.empty(B, dtype=float)
    for it in range(B):
        obs = rng.rcont2(sr, sc, n, fact)
        chisq = 0.0
        for j in range(ncol):  # column-major, as C
            for i in range(nrow):
                ev = e[i, j]
                ov = obs[i][j]
                chisq += (ov - ev) * (ov - ev) / ev
        out[it] = chisq
    return out


def _fisher_sim(sr, sc, B, rng):
    """R's ``fisher_sim`` (chisqsim.c) — ``B`` log-probability statistics
    ``-sum(log(obs_ij!))`` from random tables (rcont2). Bit-exact stream."""
    sr = [int(v) for v in sr]
    sc = [int(v) for v in sc]
    n = int(sum(sr))
    fact = _mc_fact(n)
    nrow = len(sr)
    ncol = len(sc)
    out = np.empty(B, dtype=float)
    for it in range(B):
        obs = rng.rcont2(sr, sc, n, fact)
        ans = 0.0
        for j in range(ncol):  # column-major, as C
            for i in range(nrow):
                ans -= fact[obs[i][j]]
        out[it] = ans
    return out


def _fisher_test_simulate(tbl, name, B):
    """R's ``fisher.test(..., simulate.p.value=TRUE)`` for an r×c table — the
    Monte-Carlo p-value via ``Fisher_sim`` (rcont2). Drops all-zero rows/cols,
    then compares each replicate's log-prob to the observed. Bit-exact stream."""
    tbl = np.asarray(tbl, dtype=float)
    sr = tbl.sum(axis=1)
    sc = tbl.sum(axis=0)
    x2 = tbl[sr > 0][:, sc > 0]  # drop all-zero margins
    nr, nc = x2.shape
    if nr <= 1:
        raise ValueError("need 2 or more non-zero row marginals")
    if nc <= 1:
        raise ValueError("need 2 or more non-zero column marginals")
    stat = -r_sum(
        np.array([_nm._lgammafn(float(v) + 1.0) for v in x2.ravel(order="F")])
    )
    tmp = _fisher_sim(x2.sum(axis=1), x2.sum(axis=0), B, _dist._r_rng())
    almost_1 = 1.0 + 64.0 * _nm._DBL_EPSILON  # PR#10558: STATISTIC < 0
    pval = (1.0 + float(np.count_nonzero(tmp <= stat / almost_1))) / (B + 1)
    pval = max(0.0, min(1.0, pval))
    return HTest(
        method="Fisher's Exact Test for Count Data with simulated p-value"
        f"\n\t (based on {r_as_character_double(float(B))} replicates)",
        statistic={},
        parameter={},
        p_value=pval,
        alternative="two.sided",
        data_name=name,
    )


def _fisher_test_exact(tbl, name, *, workspace, hybrid, hybrid_pars, mult):
    """R's ``fisher.test`` exact/hybrid p-value for an r×c table via the ported
    FEXACT network algorithm (:func:`hea.R._fexact.fexact`). ``expect < 0`` (the
    default) is the exact p-value; ``hybrid=True`` uses the asymptotic-χ² hybrid
    with ``hybrid_pars = (expect, percent, Emin)``. Bit-exact to R."""
    tbl = np.asarray(tbl, dtype=float)
    if tbl.ndim != 2 or min(tbl.shape) < 2:
        raise ValueError("'x' must have at least 2 rows and columns")
    if np.any(tbl < 0) or not np.all(np.isfinite(tbl)):
        raise ValueError("all entries of 'x' must be nonnegative and finite")
    xi = np.rint(tbl).astype(np.int64)  # R rounds to integer storage
    if np.any(xi > _fexact._INT_MAX):
        raise ValueError("'x' has entries too large to be integer")
    nr, nc = xi.shape
    table = xi.tolist()
    if hybrid:
        expect, percnt, emin = (
            float(hybrid_pars[0]),
            float(hybrid_pars[1]),
            float(hybrid_pars[2]),
        )
        method = (
            "Fisher's Exact Test for Count Data hybrid using "
            f"asym.chisq. iff (exp={expect:g}, perc={percnt:g}, Emin={emin:g})"
        )
    else:
        expect, percnt, emin = -1.0, 100.0, 0.0
        method = "Fisher's Exact Test for Count Data"
    pval = _fexact.fexact(
        nr, nc, table, expect, percnt, emin, workspace=int(workspace), mult=int(mult)
    )
    pval = max(0.0, min(1.0, pval))
    return HTest(
        method=method,
        statistic={},
        parameter={},
        p_value=pval,
        alternative="two.sided",
        data_name=name,
    )


def fisher_test(
    x,
    y=None,
    *,
    alternative: str = "two.sided",
    or_: float = 1.0,
    conf_int: bool = True,
    conf_level: float = 0.95,
    simulate_p_value: bool = False,
    B: int = 2000,
    workspace: int = 200000,
    hybrid: bool = False,
    hybrid_pars: tuple = (5.0, 80.0, 1.0),
    mult: int = 30,
) -> HTest:
    """R's ``fisher.test`` — Fisher's exact test for contingency tables.

    Faithful port of the 2×2 branch of ``fisher.test.R``: the p-value (via the
    conditional non-central hypergeometric on the ported nmath ``dhyper`` /
    ``phyper``), the conditional-MLE odds ratio, and its confidence interval
    (inverting the non-central hypergeometric with the ported ``uniroot`` /
    Brent ``zeroin``) are all bit-exact to R. ``or_`` is R's ``or`` (the null
    odds ratio, default 1).

    ``x`` is a 2×2 array/matrix, or a 1-D vector paired with ``y``. For **r×c**
    tables the **exact** p-value is computed via the ported FEXACT network
    algorithm (R's ``src/fexact.c``; see :mod:`hea.R._fexact`) — bit-exact to
    ``fisher.test(x)``. ``hybrid=True`` selects R's hybrid asymptotic-χ²
    approximation (``hybrid_pars = (expect, percent, Emin)``); ``workspace`` and
    ``mult`` size the FEXACT hash tables exactly as R's. Alternatively
    ``simulate_p_value=True`` gives the Monte-Carlo p-value (``B`` replicates via
    ``Fisher_sim``/rcont2), bit-exact to ``set.seed(); fisher.test(...,``
    ``simulate.p.value=TRUE)`` — cheaper for large, dense tables.
    """
    name = "x"
    if isinstance(x, pl.DataFrame):
        x = x.to_numpy()
    if isinstance(x, np.ndarray) and x.ndim == 2:
        if min(x.shape) < 2:
            raise ValueError("'x' must have at least 2 rows and columns")
        if not (
            np.issubdtype(x.dtype, np.integer) or np.issubdtype(x.dtype, np.floating)
        ):
            raise ValueError("all entries of 'x' must be nonnegative and finite")
        tbl = x.astype(float)
        if np.any(tbl < 0) or np.any(np.isnan(tbl)):
            raise ValueError("all entries of 'x' must be nonnegative and finite")
        if not np.issubdtype(x.dtype, np.integer):
            xo = tbl
            tbl = np.round(tbl)
            if np.any(tbl > _fexact._INT_MAX):
                raise ValueError("'x' has entries too large to be integer")
            ax = r_all_equal_msg(xo, tbl)
            if ax is not None:
                warnings.warn(f"'x' has been rounded to integer: {ax}")
    else:
        if y is None:
            raise ValueError("if 'x' is not a matrix, 'y' must be given")
        if len(x) != len(y):
            raise ValueError("'x' and 'y' must have the same length")
        name = "x and y"
        tbl, nlx, nly = _r_xtab(x, y, keep_unused=True)
        if nlx < 2 or nly < 2:
            raise ValueError("'x' and 'y' must have at least 2 levels")
    if int(mult) < 2:
        raise ValueError("'mult' must be integer >= 2, typically = 30")
    if tbl.shape == (2, 2):
        hits = [
            a for a in ("two.sided", "less", "greater") if a.startswith(alternative)
        ]
        if not hits:
            raise ValueError("no match")
        if len(hits) != 1:
            raise ValueError('alternative must be "two.sided", "less" or "greater"')
        alternative = hits[0]
        if not (math.isfinite(conf_level) and 0 < conf_level < 1):
            raise ValueError("'conf.level' must be a single number between 0 and 1")
        if math.isnan(or_) or or_ < 0:
            raise ValueError("'or' must be a single number between 0 and Inf")
    if tbl.shape != (2, 2):
        if simulate_p_value:
            res = _fisher_test_simulate(tbl, name, int(B))
        else:
            res = _fisher_test_exact(
                tbl,
                name,
                workspace=int(workspace),
                hybrid=hybrid,
                hybrid_pars=hybrid_pars,
                mult=int(mult),
            )
        res.alternative = alternative
        return res

    if hybrid:
        warnings.warn("'hybrid' is ignored for a 2 x 2 table")
    m = tbl[0, 0] + tbl[1, 0]  # sum(x[, 1])
    n = tbl[0, 1] + tbl[1, 1]  # sum(x[, 2])
    k = tbl[0, 0] + tbl[0, 1]  # sum(x[1, ])
    xx = tbl[0, 0]
    lo = max(0.0, k - n)
    hi = min(k, m)
    support = np.arange(lo, hi + 1)
    logdc = np.array([_nm.dhyper(s, m, n, k, True) for s in support])

    def dnhyper(ncp):
        d = logdc + math.log(ncp) * support
        d = r_exp(d - np.max(d))
        return d / r_sum(d)

    def mnhyper(ncp):
        if ncp == 0:
            return lo
        if ncp == math.inf:
            return hi
        return r_sum(support * dnhyper(ncp))

    def pnhyper(q, ncp=1.0, upper_tail=False):
        if ncp == 1.0:
            if upper_tail:
                return float(_nm.phyper(xx - 1, m, n, k, False, False))
            return float(_nm.phyper(xx, m, n, k, True, False))
        if ncp == 0:
            return float(q <= lo) if upper_tail else float(q >= lo)
        if ncp == math.inf:
            return float(q <= hi) if upper_tail else float(q >= hi)
        d = dnhyper(ncp)
        mask = support >= q if upper_tail else support <= q
        return r_sum(d[mask])

    eps = _nm._DBL_EPSILON
    if alternative == "less":
        pval = pnhyper(xx, or_)
    elif alternative == "greater":
        pval = pnhyper(xx, or_, upper_tail=True)
    elif or_ == 0:
        pval = float(xx == lo)
    elif or_ == math.inf:
        pval = float(xx == hi)
    else:
        rel_err = 1 + 1e-7  # a little fuzz
        d = dnhyper(or_)
        pval = r_sum(d[d <= d[int(xx - lo)] * rel_err])

    def mle(val):
        if val == lo:
            return 0.0
        if val == hi:
            return math.inf
        mu = mnhyper(1.0)
        if mu > val:
            return _nm.uniroot(lambda t: mnhyper(t) - val, 0.0, 1.0)
        if mu < val:
            return 1.0 / _nm.uniroot(lambda t: mnhyper(1.0 / t) - val, eps, 1.0)
        return 1.0

    or_est = mle(xx)

    conf = None
    if conf_int:

        def ncp_u(val, alpha):
            if val == hi:
                return math.inf
            p = pnhyper(val, 1.0)
            if p < alpha:
                return _nm.uniroot(lambda t: pnhyper(val, t) - alpha, 0.0, 1.0)
            if p > alpha:
                return 1.0 / _nm.uniroot(
                    lambda t: pnhyper(val, 1.0 / t) - alpha, eps, 1.0
                )
            return 1.0

        def ncp_l(val, alpha):
            if val == lo:
                return 0.0
            p = pnhyper(val, 1.0, upper_tail=True)
            if p > alpha:
                return _nm.uniroot(
                    lambda t: pnhyper(val, t, upper_tail=True) - alpha, 0.0, 1.0
                )
            if p < alpha:
                return 1.0 / _nm.uniroot(
                    lambda t: pnhyper(val, 1.0 / t, upper_tail=True) - alpha, eps, 1.0
                )
            return 1.0

        if alternative == "less":
            conf = (0.0, ncp_u(xx, 1 - conf_level))
        elif alternative == "greater":
            conf = (ncp_l(xx, 1 - conf_level), math.inf)
        else:
            a = (1 - conf_level) / 2
            conf = (ncp_l(xx, a), ncp_u(xx, a))

    return HTest(
        method="Fisher's Exact Test for Count Data",
        p_value=float(pval),
        conf_int=conf,
        estimate={"odds ratio": float(or_est)},
        null_value={"odds ratio": float(or_)},
        alternative=alternative,
        conf_level=conf_level,
        data_name=name,
    )


def _deparse_values(v) -> str:
    """``deparse1`` of a double vector: the scalar as R reads it back, a
    longer vector as ``c(...)``."""
    a = np.atleast_1d(np.asarray(v, dtype=float))
    items = [r_deparse_scalar(float(t)) for t in a]
    return items[0] if a.size == 1 else "c(" + ", ".join(items) + ")"


def prop_test(
    x,
    n=None,
    *,
    p=None,
    alternative: str = "two.sided",
    conf_level: float = 0.95,
    correct: bool = True,
) -> HTest:
    """R's ``prop.test`` (stats' ``prop.test.R``): the chi-squared test that
    proportions are equal (``p=None``) or equal to ``p``.

    ``x`` is a vector of successes with ``n`` the trials, or a two-column
    matrix of successes and failures. One proportion gets Wilson's score
    interval with continuity correction, two (with ``p=None``) the
    interval for their difference; more than two, or two with ``p``, are
    tested two-sided only. ``data_name`` is ``"x out of n"`` (``"x"`` for a
    matrix) with R's ``", null probability ..."`` suffix, the value
    deparsed.
    """
    xa = np.asarray(x, dtype=float)
    if xa.ndim == 2:
        if xa.shape[1] != 2:
            raise ValueError("'x' must have 2 columns")
        dname = "x"
        ln = xa.shape[0]
        na = xa[:, 0] + xa[:, 1]
        xa = xa[:, 0].copy()
    else:
        if n is None:
            raise ValueError('argument "n" is missing, with no default')
        dname = "x out of n"
        xa = np.atleast_1d(xa)
        na = np.atleast_1d(np.asarray(n, dtype=float))
        ln = len(xa)
        if len(na) != ln:
            raise ValueError("'x' and 'n' must have the same length")
    ok = ~np.isnan(xa) & ~np.isnan(na)
    xa = xa[ok]
    na = na[ok]
    k = len(xa)
    if k < 1:
        raise ValueError("not enough data")
    if np.any(na <= 0):
        raise ValueError("elements of 'n' must be positive")
    if np.any(xa < 0):
        raise ValueError("elements of 'x' must be nonnegative")
    if np.any(xa > na):
        raise ValueError("elements of 'x' must not be greater than those of 'n'")
    if p is None and k == 1:
        p = 0.5
    if p is not None:
        dname += ", null " + ("probability " if k == 1 else "probabilities ")
        dname += _deparse_values(p)
        p = np.atleast_1d(np.asarray(p, dtype=float))
        if len(p) != ln:
            raise ValueError("'p' must have the same length as 'x' and 'n'")
        p = p[ok]
        if np.any((p <= 0) | (p >= 1)):
            raise ValueError("elements of 'p' must be in (0,1)")
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"prop_test(): unknown alternative {alternative!r}")
    if k > 2 or (k == 2 and p is not None):
        alternative = "two.sided"
    if not (0 < conf_level < 1):
        raise ValueError("'conf.level' must be a single number between 0 and 1")

    est = xa / na
    est_names = (
        ["p"] if k == 1 else [f"prop {i}" for i in range(1, ln + 1) if ok[i - 1]]
    )
    cint = None
    yates = 0.5 if (correct and k <= 2) else 0.0
    if k == 1:
        x1, n1, e1, p1 = float(xa[0]), float(na[0]), float(est[0]), float(p[0])
        z = float(
            _nm.qnorm5(
                (1 + conf_level) / 2 if alternative == "two.sided" else conf_level,
                0.0,
                1.0,
                True,
                False,
            )
        )
        yates = min(yates, abs(x1 - n1 * p1))
        z22n = z * z / (2 * n1)
        pc = e1 + yates / n1
        pu = (
            1.0
            if pc >= 1
            else (pc + z22n + z * math.sqrt(pc * (1 - pc) / n1 + z22n / (2 * n1)))
            / (1 + 2 * z22n)
        )
        pc = e1 - yates / n1
        pl = (
            0.0
            if pc <= 0
            else (pc + z22n - z * math.sqrt(pc * (1 - pc) / n1 + z22n / (2 * n1)))
            / (1 + 2 * z22n)
        )
        cint = {
            "two.sided": (max(pl, 0.0), min(pu, 1.0)),
            "greater": (max(pl, 0.0), 1.0),
            "less": (0.0, min(pu, 1.0)),
        }[alternative]
    elif k == 2 and p is None:
        delta = float(est[0] - est[1])
        s1n = r_sum(1 / na)
        yates = min(yates, abs(delta) / s1n)
        q = (1 + conf_level) / 2 if alternative == "two.sided" else conf_level
        width = (
            float(_nm.qnorm5(q, 0.0, 1.0, True, False))
            * math.sqrt(r_sum(est * (1 - est) / na))
            + yates * s1n
        )
        cint = {
            "two.sided": (max(delta - width, -1.0), min(delta + width, 1.0)),
            "greater": (max(delta - width, -1.0), 1.0),
            "less": (-1.0, min(delta + width, 1.0)),
        }[alternative]
    if k == 1:
        method = "1-sample proportions test"
    else:
        method = f"{k}-sample test for " + ("equality of" if p is None else "given")
        method += " proportions"
    method += " " + ("with" if yates else "without") + " continuity correction"
    if p is None:
        nval = None
        pp = np.full(k, r_sum(xa) / r_sum(na))
        parameter = k - 1
    else:
        nval = dict(zip(est_names, p.tolist()))
        pp = p
        parameter = k
    xm = np.column_stack([xa, na - xa])
    em = np.column_stack([na * pp, na * (1 - pp)])
    if np.any(em < 5):
        warnings.warn("Chi-squared approximation may be incorrect")
    dev = np.abs(xm - em) - yates
    stat = r_sum(dev * dev / em)
    if alternative == "two.sided":
        pval = float(_dist.pchisq(stat, parameter, lower_tail=False))
    else:
        d = float(est[0] - pp[0]) if k == 1 else delta
        z = float(np.sign(d)) * math.sqrt(stat)
        pval = float(_dist.pnorm(z, lower_tail=(alternative == "less")))
    return HTest(
        method=method,
        statistic={"X-squared": stat},
        parameter={"df": parameter},
        p_value=pval,
        conf_int=cint,
        estimate=dict(zip(est_names, est.tolist())),
        null_value=nval,
        alternative=alternative,
        conf_level=conf_level,
        data_name=dname,
    )


def binom_test(
    x,
    n=None,
    *,
    p: float = 0.5,
    alternative: str = "two.sided",
    conf_level: float = 0.95,
) -> HTest:
    """R's ``binom.test`` — exact binomial test for one proportion.

    ``x`` is the success count, or a length-2 ``(successes, failures)``
    vector. ``n`` is the total trials (omitted when ``x`` already has
    both counts).
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"binom_test(): unknown alternative {alternative!r}")
    if n is None:
        x_arr = np.asarray(x, dtype=int)
        if x_arr.shape != (2,):
            raise ValueError("binom_test(): n must be provided unless x = (succ, fail)")
        x_succ = int(x_arr[0])
        n = int(x_arr.sum())
    else:
        x_succ = int(x)
        n = int(n)
    p = float(p)

    if alternative == "less":
        pval = float(_dist.pbinom(x_succ, n, p))
    elif alternative == "greater":
        pval = float(_dist.pbinom(x_succ - 1, n, p, lower_tail=False))
    elif p == 0.0:
        pval = 1.0 if x_succ == 0 else 0.0
    elif p == 1.0:
        pval = 1.0 if x_succ == n else 0.0
    else:
        rel_err = 1.0 + 1e-7
        d = float(_dist.dbinom(x_succ, n, p))
        m = n * p
        if x_succ == m:
            pval = 1.0
        elif x_succ < m:
            i = np.arange(math.ceil(m), n + 1)
            yy = int(np.sum(np.asarray(_dist.dbinom(i, n, p)) <= d * rel_err))
            pval = float(
                _dist.pbinom(x_succ, n, p)
                + _dist.pbinom(n - yy, n, p, lower_tail=False)
            )
        else:
            i = np.arange(0, math.floor(m) + 1)
            yy = int(np.sum(np.asarray(_dist.dbinom(i, n, p)) <= d * rel_err))
            pval = float(
                _dist.pbinom(yy - 1, n, p)
                + _dist.pbinom(x_succ - 1, n, p, lower_tail=False)
            )

    def p_L(a):
        return 0.0 if x_succ == 0 else float(_dist.qbeta(a, x_succ, n - x_succ + 1))

    def p_U(a):
        return 1.0 if x_succ == n else float(_dist.qbeta(1 - a, x_succ + 1, n - x_succ))

    if alternative == "less":
        conf_int = (0.0, p_U(1 - conf_level))
    elif alternative == "greater":
        conf_int = (p_L(1 - conf_level), 1.0)
    else:
        a = (1 - conf_level) / 2
        conf_int = (p_L(a), p_U(a))

    return HTest(
        method="Exact binomial test",
        statistic={"number of successes": x_succ},
        parameter={"number of trials": n},
        p_value=float(pval),
        conf_int=conf_int,
        estimate={"probability of success": x_succ / n},
        null_value={"probability of success": p},
        alternative=alternative,
        conf_level=conf_level,
        data_name="x and n",
    )


def var_test(
    x,
    y,
    *,
    ratio: float = 1.0,
    alternative: str = "two.sided",
    conf_level: float = 0.95,
) -> HTest:
    """R's ``var.test`` (``var.test.default``): the F test that
    ``var(x) / var(y)`` equals ``ratio``, on the finite values of each
    sample, with the interval for the ratio of variances."""
    if not (math.isfinite(ratio) and ratio > 0):
        raise ValueError("'ratio' must be a single positive number")
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"var_test(): unknown alternative {alternative!r}")
    if not (math.isfinite(conf_level) and 0 < conf_level < 1):
        raise ValueError("'conf.level' must be a single number between 0 and 1")
    x = _as_array(x)
    x = x[np.isfinite(x)]
    df_x = len(x) - 1
    if df_x < 1:
        raise ValueError("not enough 'x' observations")
    y = _as_array(y)
    y = y[np.isfinite(y)]
    df_y = len(y) - 1
    if df_y < 1:
        raise ValueError("not enough 'y' observations")
    v_x = r_var(x)
    v_y = r_var(y)
    est = v_x / v_y
    stat = est / ratio
    pval = float(_dist.pf(stat, df_x, df_y))
    if alternative == "two.sided":
        pval = 2 * min(pval, 1 - pval)
        beta = (1 - conf_level) / 2
        cint = (
            est / float(_dist.qf(1 - beta, df_x, df_y)),
            est / float(_dist.qf(beta, df_x, df_y)),
        )
    elif alternative == "greater":
        pval = 1 - pval
        cint = (est / float(_dist.qf(conf_level, df_x, df_y)), math.inf)
    else:
        cint = (0.0, est / float(_dist.qf(1 - conf_level, df_x, df_y)))
    return HTest(
        method="F test to compare two variances",
        statistic={"F": stat},
        parameter={"num df": df_x, "denom df": df_y},
        p_value=pval,
        conf_int=cint,
        estimate={"ratio of variances": est},
        null_value={"ratio of variances": float(ratio)},
        alternative=alternative,
        conf_level=conf_level,
        data_name="x and y",
    )


def bartlett_test(x, g) -> HTest:
    """R's ``bartlett.test(x, g)`` — Bartlett's test for equal variances.

    ``x`` is the values vector; ``g`` is the parallel group label vector.
    Returns the K² statistic with ``k - 1`` degrees of freedom.
    """
    x_arr, gc, k = _complete_groups(x, g, "all observations are in the same group")
    groups = _split_groups(x_arr, gc, k)
    ni = np.array([len(gr) - 1 for gr in groups], dtype=float)  # n_i - 1
    if np.any(ni <= 0):
        raise ValueError("there must be at least 2 observations in each group")
    vi = np.array([r_var(gr) for gr in groups])
    n_total = r_sum(ni)
    v_total = r_sum(ni * vi) / n_total
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (n_total * float(np.log(v_total)) - r_sum(ni * np.log(vi))) / (
            1.0 + (r_sum(1.0 / ni) - 1.0 / n_total) / (3.0 * (k - 1))
        )
    return HTest(
        method="Bartlett test of homogeneity of variances",
        statistic={"Bartlett's K-squared": float(stat)},
        parameter={"df": int(k - 1)},
        p_value=float(_dist.pchisq(stat, k - 1, lower_tail=False)),
        alternative=None,
        data_name="x and g",
    )


def _swilk_poly(cc, nord: int, x: float) -> float:
    """AS 181.2 — algebraic polynomial of order ``nord-1`` (``src/swilk.c`` ``poly``).
    Zero-order coefficient is ``cc[0]``; Horner from the top down."""
    ret = cc[0]
    if nord > 1:
        p = x * cc[nord - 1]
        for j in range(nord - 2, 0, -1):
            p = (p + cc[j]) * x
        ret += p
    return ret


def _swilk(x: np.ndarray):
    """Royston (1995) AS R94 (``swilk.c``): Shapiro-Wilk W and its p-value.
    The sums ``acc += a * b`` are one fused multiply-add each where R's
    build contracts them (arm64)."""
    n = int(x.size)
    nn2 = n // 2
    a = [0.0] * (nn2 + 1)  # 1-based, as in the Fortran/C original

    small = 1e-19
    g = (-2.273, 0.459)
    c1 = (0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056)
    c2 = (0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633)
    c3 = (0.544, -0.39978, 0.025054, -6.714e-4)
    c4 = (1.3822, -0.77857, 0.062767, -0.0020322)
    c5 = (-1.5861, -0.31082, -0.083751, 0.0038915)
    c6 = (-0.4803, -0.082676, 0.0030302)

    pw = 1.0
    if n < 3:
        return 0.0, pw, 1

    an = float(n)

    if n == 3:
        a[1] = 0.70710678  # = sqrt(1/2) (the literal R uses)
    else:
        an25 = an + 0.25
        summ2 = 0.0
        for i in range(1, nn2 + 1):
            a[i] = _nm.qnorm5((i - 0.375) / an25, 0.0, 1.0, True, False)
            summ2 = _rfma(a[i], a[i], summ2)
        summ2 *= 2.0
        ssumm2 = math.sqrt(summ2)
        rsn = 1.0 / math.sqrt(an)
        a1 = _swilk_poly(c1, 6, rsn) - a[1] / ssumm2

        if n > 5:
            i1 = 3
            a2 = -a[2] / ssumm2 + _swilk_poly(c2, 6, rsn)
            fac = math.sqrt(
                (summ2 - 2.0 * (a[1] * a[1]) - 2.0 * (a[2] * a[2]))
                / (1.0 - 2.0 * (a1 * a1) - 2.0 * (a2 * a2))
            )
            a[2] = a2
        else:
            i1 = 2
            fac = math.sqrt((summ2 - 2.0 * (a[1] * a[1])) / (1.0 - 2.0 * (a1 * a1)))
        a[1] = a1
        for i in range(i1, nn2 + 1):
            a[i] /= -fac

    rng = x[n - 1] - x[0]
    if rng < small:
        return 0.0, pw, 6

    ifault = 0
    xx = x[0] / rng
    sx = xx
    sa = -a[1]
    i = 1
    j = n - 1
    while i < n:
        xi = x[i] / rng
        if xx - xi > small:
            ifault = 7
        sx += xi
        i += 1
        if i != j:
            sa += (1.0 if i > j else -1.0) * a[min(i, j)]
        xx = xi
        j -= 1
    if n > 5000:
        ifault = 2

    sa /= n
    sx /= n
    ssa = ssx = sax = 0.0
    for i in range(n):
        j = n - 1 - i
        if i != j:
            asa = (1.0 if i > j else -1.0) * a[1 + min(i, j)] - sa
        else:
            asa = -sa
        xsx = x[i] / rng - sx
        ssa = _rfma(asa, asa, ssa)
        ssx = _rfma(xsx, xsx, ssx)
        sax = _rfma(asa, xsx, sax)

    ssassx = math.sqrt(ssa * ssx)
    w1 = (ssassx - sax) * (ssassx + sax) / (ssa * ssx)
    w = 1.0 - w1

    if n == 3:  # exact P value
        pi6 = 1.90985931710274  # = 6/pi
        stqr = 1.04719755119660  # = asin(sqrt(3/4))
        pw = pi6 * (math.asin(math.sqrt(w)) - stqr)
        pw = max(pw, 0.0)
        return w, pw, ifault
    y = math.log(w1)
    xx = math.log(an)
    if n <= 11:
        gamma = _swilk_poly(g, 2, an)
        if y >= gamma:
            return w, 1e-99, ifault
        y = -math.log(gamma - y)
        m = _swilk_poly(c3, 4, an)
        s = math.exp(_swilk_poly(c4, 4, an))
    else:  # n >= 12
        m = _swilk_poly(c5, 4, xx)
        s = math.exp(_swilk_poly(c6, 3, xx))

    pw = _nm.pnorm5(y, m, s, False, False)  # upper tail
    return w, pw, ifault


def shapiro_test(x) -> HTest:
    """R's ``shapiro.test`` — Shapiro-Wilk normality test.

    Faithful port of R's Royston AS R94 kernel (``src/swilk.c``) — W and its
    p-value are bit-exact to R's ``.Call(C_SWilk)`` (normal scores + tail via the
    ported nmath ``qnorm5``/``pnorm5``). The wrapper mirrors ``shapiro.test.R``:
    drop NAs, sort, require ``3 <= n <= 5000``, and rescale by the range when it
    is below ``1e-10`` (R's single-precision ``ifault=6`` guard).
    """
    x_arr = np.sort(_as_array(x)[~np.isnan(_as_array(x))])
    n = x_arr.size
    if n < 3 or n > 5000:
        raise ValueError("sample size must be between 3 and 5000")
    rng = x_arr[n - 1] - x_arr[0]
    if rng == 0:
        raise ValueError("all 'x' values are identical")
    if rng < 1e-10:
        x_arr = x_arr / rng  # rescale to avoid ifault=6 with single version
    w, pw, _ = _swilk(x_arr)
    return HTest(
        method="Shapiro-Wilk normality test",
        statistic={"W": float(w)},
        p_value=float(pw),
        alternative=None,
        data_name="x",
    )


_KS_M_PI_2 = math.pi / 2.0
_KS_M_PI_4 = math.pi / 4.0


def _ks_K2l(x, lower, tol):
    """Two-sided asymptotic KS / Smirnov limit distribution (ks.c ``K2l``)."""
    if x <= 0.0:
        return 0.0 if lower else 1.0
    if x < 1.0:
        k_max = int(math.sqrt(2 - math.log(tol)))
        w = math.log(x)
        z = -(_KS_M_PI_2 * _KS_M_PI_4) / (x * x)
        s = 0.0
        k = 1
        while k < k_max:
            s += math.exp(k * k * z - w)
            k += 2
        p = s / _nm._M_1_SQRT_2PI
        if not lower:
            p = 1 - p
    else:
        z = -2 * x * x
        s = -1.0
        if lower:
            k = 1
            new = 1.0
        else:
            k = 2
            new = 2 * math.exp(z)
        old = 0.0
        while abs(old - new) > tol:
            old = new
            new += 2 * s * math.exp(z * k * k)
            s *= -1
            k += 1
        p = new
    return p


def _ks_m_multiply(A, B, m):
    C = [0.0] * (m * m)
    for i in range(m):
        for j in range(m):
            s = 0.0
            for k in range(m):
                s += A[i * m + k] * B[k * m + j]
            C[i * m + j] = s
    return C


def _ks_m_power(A, eA, m, n):
    """Matrix power with scaling (ks.c ``m_power``). Returns (V, eV)."""
    if n == 1:
        return list(A), eA
    V, eV = _ks_m_power(A, eA, m, n // 2)
    B = _ks_m_multiply(V, V, m)
    eB = 2 * eV
    if n % 2 == 0:
        V = B
        eV = eB
    else:
        V = _ks_m_multiply(A, B, m)
        eV = eA + eB
    if V[(m // 2) * m + (m // 2)] > 1e140:
        for i in range(m * m):
            V[i] = V[i] * 1e-140
        eV += 140
    return V, eV


def _ks_K2x(n: int, d: float) -> float:
    """One-sample two-sided exact Kolmogorov distribution (ks.c ``K2x``,
    Marsaglia-Tsang-Wang 2003 matrix method)."""
    k = int(n * d) + 1
    m = 2 * k - 1
    h = k - n * d
    H = [0.0] * (m * m)
    for i in range(m):
        for j in range(m):
            H[i * m + j] = 0.0 if (i - j + 1 < 0) else 1.0
    for i in range(m):
        H[i * m] -= _r_pow_di(h, i + 1)
        H[(m - 1) * m + i] -= _r_pow_di(h, m - i)
    H[(m - 1) * m] += _r_pow_di(2 * h - 1, m) if (2 * h - 1 > 0) else 0.0
    for i in range(m):
        for j in range(m):
            if i - j + 1 > 0:
                for g in range(1, i - j + 1 + 1):
                    H[i * m + j] /= g
    Q, eQ = _ks_m_power(H, 0, m, n)
    s = Q[(k - 1) * m + k - 1]
    for i in range(1, n + 1):
        s = s * i / n
        if s < 1e-140:
            s *= 1e140
            eQ -= 140
    s *= _r_pow_di(10.0, eQ)
    return s


def _pkolmogorov_one_exact(q, n, lower_tail=True):
    """One-sided one-sample exact Kolmogorov (Birnbaum-Tingey 1951)."""
    jmax = math.floor(n * (1 - q))
    terms = [
        r_exp(
            _nm.lchoose(n, j)
            + (n - j) * math.log(1 - q - j / n)
            + (j - 1) * math.log(q + j / n)
        )
        for j in range(jmax + 1)
    ]
    p = q * r_sum(terms)
    return (1 - p) if lower_tail else p


def _pkolmogorov(q, size, two_sided=True, exact=True, lower_tail=True):
    """R's internal ``pkolmogorov`` — P(D < q), one-sample (ks.test.R)."""
    if math.isnan(q):
        return math.nan
    if q <= 0:
        return 1 - lower_tail
    if q > 1:
        return float(lower_tail)
    if exact:
        if two_sided:
            p = _ks_K2x(int(size), q)
            return p if lower_tail else 1 - p
        return _pkolmogorov_one_exact(q, size, lower_tail)
    if two_sided:
        return _ks_K2l(math.sqrt(size) * q, lower_tail, 1e-6)
    p = r_exp((-2 * size) * (q * q))
    return (1 - p) if lower_tail else p


def _ks_test_two(q, r, s, two):
    return (abs(r - s) >= q) if two else ((r - s) >= q)


def _psmirnov_exact_uniq(q, m, n, two, lower):
    """Two-sample exact Smirnov, distinct values (ks.c uniq_lower/upper)."""
    md = float(m)
    nd = float(n)
    if lower:
        u = [0.0] * (n + 1)
        u[0] = 1.0
        for j in range(1, n + 1):
            u[j] = 0.0 if _ks_test_two(q, 0.0, j / nd, two) else u[j - 1]
        for i in range(1, m + 1):
            w = i / (i + n)
            if _ks_test_two(q, i / md, 0.0, two):
                u[0] = 0.0
            else:
                u[0] = w * u[0]
            for j in range(1, n + 1):
                if _ks_test_two(q, i / md, j / nd, two):
                    u[j] = 0.0
                else:
                    u[j] = _rfma(w, u[j], u[j - 1])
        return u[n]
    u = [0.0] * (n + 1)
    u[0] = 0.0
    for j in range(1, n + 1):
        u[j] = 1.0 if _ks_test_two(q, 0.0, j / nd, two) else u[j - 1]
    for i in range(1, m + 1):
        if _ks_test_two(q, i / md, 0.0, two):
            u[0] = 1.0
        for j in range(1, n + 1):
            if _ks_test_two(q, i / md, j / nd, two):
                u[j] = 1.0
            else:
                v = i / (i + j)
                w = j / (i + j)
                u[j] = _rfma(v, u[j], w * u[j - 1])
    return u[n]


def _psmirnov_exact_ties(q, m, n, z, two, lower):
    """Two-sample exact Smirnov with ties (ks.c ties_lower/upper); ``z`` is the
    length-(m+n+1) integer tie-boundary indicator.  ``_rfma`` for the same
    contraction reason as :func:`_psmirnov_exact_uniq`."""
    md = float(m)
    nd = float(n)
    u = [0.0] * (n + 1)
    if lower:
        u[0] = 1.0
        for j in range(1, n + 1):
            if _ks_test_two(q, 0.0, j / nd, two) and z[j]:
                u[j] = 0.0
            else:
                u[j] = u[j - 1]
        for i in range(1, m + 1):
            w = i / (i + n)
            if _ks_test_two(q, i / md, 0.0, two) and z[i]:
                u[0] = 0.0
            else:
                u[0] = w * u[0]
            for j in range(1, n + 1):
                if _ks_test_two(q, i / md, j / nd, two) and z[i + j]:
                    u[j] = 0.0
                else:
                    u[j] = _rfma(w, u[j], u[j - 1])
        return u[n]
    u[0] = 0.0
    for j in range(1, n + 1):
        if _ks_test_two(q, 0.0, j / nd, two) and z[j]:
            u[j] = 1.0
        else:
            u[j] = u[j - 1]
    for i in range(1, m + 1):
        if _ks_test_two(q, i / md, 0.0, two) and z[i]:
            u[0] = 1.0
        for j in range(1, n + 1):
            if _ks_test_two(q, i / md, j / nd, two) and z[i + j]:
                u[j] = 1.0
            else:
                v = i / (i + j)
                w = j / (i + j)
                u[j] = _rfma(v, u[j], w * u[j - 1])
    return u[n]


def _psmirnov(q, n_x, n_y, w_combined, alternative, exact, lower_tail=True):
    """R's ``psmirnov`` (ks.test.R) — two-sample Smirnov CDF P(D < q)."""
    if q <= 0:
        return 1 - lower_tail
    if q > 1:
        return float(lower_tail)
    two = alternative == "two.sided"
    n = n_x * n_y / (n_x + n_y)
    if not exact:  # asymptotic
        if two:
            return _ks_K2l(math.sqrt(n) * q, lower_tail, 1e-6)
        ret = -r_expm1((-2 * n) * (q * q))  # R: -expm1(- 2 * n * q^2)
        return ret if lower_tail else 1 - ret
    m_, nn = int(n_x), int(n_y)
    if alternative == "less":
        m_, nn = nn, m_
    qa = (0.5 + math.floor(q * m_ * nn - 1e-7)) / (m_ * nn)
    if w_combined is not None:  # ties
        sw = np.sort(w_combined)
        zdiff = (np.diff(sw) != 0).astype(int)
        if zdiff.any():
            z = [0] + list(zdiff) + [1]  # c(0L, z, 1L)
        else:
            z = None
        if z is not None:
            if lower_tail:
                return _psmirnov_exact_ties(qa, m_, nn, z, two, True)
            return _psmirnov_exact_ties(qa, m_, nn, z, two, False)
    if lower_tail:
        return _psmirnov_exact_uniq(qa, m_, nn, two, True)
    return _psmirnov_exact_uniq(qa, m_, nn, two, False)


_DBL_EPS = 2.220446049250313e-16


def _psmirnov_exact_p(q, n_x, n_y, z, alternative, lower_tail):
    """R's ``psmirnov_exact`` probability (no log) — the exact branch of
    :func:`_psmirnov`, factored for the public ``psmirnov``."""
    two = alternative == "two.sided"
    m_, nn = int(n_x), int(n_y)
    if alternative == "less":
        m_, nn = nn, m_
    qa = (0.5 + math.floor(q * m_ * nn - 1e-7)) / (m_ * nn)
    if z is not None:
        sw = np.sort(np.asarray(z, dtype=float))
        zdiff = (np.diff(sw) != 0).astype(int)
        if zdiff.any():
            zind = [0] + list(zdiff) + [1]
            return _psmirnov_exact_ties(qa, m_, nn, zind, two, lower_tail)
    return _psmirnov_exact_uniq(qa, m_, nn, two, lower_tail)


def _psmirnov_asymp_r(q, n_x, n_y, alternative, lower_tail, log_p):
    """R's ``psmirnov_asymp`` (ks.test.R) with faithful log/tail handling."""
    n = n_x * n_y / (n_x + n_y)
    if alternative == "two.sided":
        ret = _ks_K2l(math.sqrt(n) * q, lower_tail, 1e-6)
        return math.log(ret) if log_p else ret
    ret = -r_expm1((-2 * n) * (q * q))  # R: -expm1(-2 n q^2)
    if log_p:
        return math.log(ret) if lower_tail else r_log1p(-ret)
    return ret if lower_tail else 1 - ret


def _smirnov_sim(nrowt, ncolt, B, twosided, rng):
    """R's ``Smirnov_sim`` (ks.c) — ``B`` simulated Smirnov D statistics from
    random 2-way tables (rcont2) with the given margins. ``fact`` is the
    *cumulative* log-factorial (``fact[i]=fact[i-1]+log(i)``), matching the C."""
    nrow = len(nrowt)
    n = int(sum(nrowt))
    fact = [0.0] * (n + 1)
    for i in range(2, n + 1):
        fact[i] = fact[i - 1] + math.log(i)
    c0 = ncolt[0]
    c1 = ncolt[1]
    results = np.empty(B, dtype=float)
    for it in range(B):
        observed = rng.rcont2(nrowt, ncolt, n, fact)
        s = 0.0
        cs0 = 0
        cs1 = 0
        for j in range(nrow):
            cs0 += observed[j][0]
            cs1 += observed[j][1]
            diff = cs0 / c0 - cs1 / c1
            if twosided:
                diff = abs(diff)
            s = max(s, diff)
        results[it] = s
    return results


def _psmirnov_ecdf(dsim, q, lower_tail, log_p):
    """R's ``psmirnov_simul`` tail: ``ecdf(Dsim)(q - sqrt(eps))``."""
    thr = q - math.sqrt(_DBL_EPS)
    r = float(np.count_nonzero(dsim <= thr)) / dsim.size
    if log_p:
        return math.log(r) if lower_tail else r_log1p(-r)
    return r if lower_tail else 1 - r


def rsmirnov(n, sizes, z=None, alternative="two.sided"):
    """R's ``rsmirnov(n, sizes, z, alternative)`` (ks.test.R + ks.c
    ``Smirnov_sim``) — ``n`` variates from the two-sample Smirnov distribution,
    on R's MT stream (bit-exact). ``sizes = (n_x, n_y)``; ``z`` is the pooled
    sample when there are ties (else ``None``)."""
    if n is None or int(n) == 0:
        return np.array([])
    if n < 0:
        raise ValueError("invalid arguments")
    B = math.floor(n)
    n_x = math.floor(sizes[0])
    n_y = math.floor(sizes[1])
    if n_x < 1:
        raise ValueError("not enough 'x' data")
    if n_y < 1:
        raise ValueError("not enough 'y' data")
    if z is None:
        rt = [1] * (n_x + n_y)  # rep.int(1L, n_x + n_y)
    else:
        _, counts = np.unique(np.asarray(z), return_counts=True)  # table(z)
        rt = [int(v) for v in counts]
    cols = [n_y, n_x] if alternative == "less" else [n_x, n_y]
    two = alternative == "two.sided"
    return _smirnov_sim(rt, cols, B, two, _dist._r_rng())


def psmirnov(
    q,
    sizes,
    z=None,
    alternative="two.sided",
    exact=True,
    simulate=False,
    B=2000,
    lower_tail=True,
    log_p=False,
):
    """R's ``psmirnov(q, sizes, z, alternative, exact, simulate, B, lower.tail,
    log.p)`` — the two-sample Smirnov CDF ``P(D < q)`` (ks.test.R). Exact
    (Schröer-Trenkler recursion, incl. ties) and asymptotic branches are
    bit-exact; ``simulate=True`` draws ``B`` Monte-Carlo variates via
    :func:`rsmirnov` (stream bit-exact to R)."""
    qarr = np.atleast_1d(np.asarray(q, dtype=float))
    n_x = math.floor(sizes[0])
    n_y = math.floor(sizes[1])
    exact = exact and not simulate
    dsim = rsmirnov(B, sizes, z, alternative) if simulate else None
    ret = np.empty(qarr.shape, dtype=float)
    for i, qi in enumerate(qarr):
        if math.isnan(qi):
            ret[i] = math.nan
            continue
        if qi <= 0:
            p0 = 1.0 - lower_tail
        elif qi > 1:
            p0 = float(lower_tail)
        else:
            p0 = None
        if p0 is not None:
            ret[i] = (math.log(p0) if p0 > 0 else -math.inf) if log_p else p0
        elif simulate:
            ret[i] = _psmirnov_ecdf(dsim, qi, lower_tail, log_p)
        elif not exact:
            ret[i] = _psmirnov_asymp_r(qi, n_x, n_y, alternative, lower_tail, log_p)
        else:
            pp = _psmirnov_exact_p(qi, n_x, n_y, z, alternative, lower_tail)
            if not math.isfinite(pp):  # exact failed → MC fallback
                if dsim is None:
                    dsim = rsmirnov(B, sizes, z, alternative)
                ret[i] = _psmirnov_ecdf(dsim, qi, lower_tail, log_p)
            else:
                ret[i] = math.log(pp) if log_p else pp
    return float(ret[0]) if np.ndim(q) == 0 else ret


def qsmirnov(
    p, sizes, z=None, alternative="two.sided", exact=True, simulate=False, B=2000
):
    """R's ``qsmirnov(p, sizes, z, alternative, exact, simulate, B)`` — the
    Smirnov quantile: the smallest support point ``d`` with ``psmirnov(d) >= p``
    (ks.test.R). With ``p=None`` returns the ``{stat, prob}`` support table."""
    n_x = math.floor(sizes[0])
    n_y = math.floor(sizes[1])
    if n_x * n_y < 1e4:
        stat = np.unique(
            np.subtract.outer(
                np.arange(n_x + 1) / n_x, np.arange(n_y + 1) / n_y
            ).ravel()
        )
    else:
        stat = np.arange(-10000, 10001) / (1e4 + 1)
    if alternative == "two.sided":
        stat = np.abs(stat)
    prb = np.atleast_1d(
        psmirnov(
            stat,
            sizes,
            z=z,
            alternative=alternative,
            exact=exact,
            simulate=simulate,
            B=B,
            lower_tail=True,
            log_p=False,
        )
    )
    if p is None:
        return {"stat": stat, "prob": prb}
    pa = np.atleast_1d(np.asarray(p, dtype=float))
    ret = np.array(pa, dtype=float)
    bad = np.isnan(pa) | (pa < 0) | (pa > 1)
    ret[bad] = np.nan
    for i in range(pa.size):
        if bad[i]:
            continue
        cand = stat[prb >= pa[i]]
        ret[i] = float(np.min(cand)) if cand.size else math.inf
    return float(ret[0]) if np.ndim(p) == 0 else ret


_KS_CDF_NAMES = {
    "pnorm": "pnorm",
    "punif": "punif",
    "pexp": "pexp",
    "pgamma": "pgamma",
    "pbeta": "pbeta",
    "plnorm": None,
    "pchisq": "pchisq",
    "pt": "pt",
    "pf": "pf",
    "ppois": "ppois",
    "pbinom": "pbinom",
    "pcauchy": None,
    "pweibull": None,
    "plogis": None,
}


def _ks_resolve_cdf(y):
    """Resolve ``y`` (a callable or R-style ``"pnorm"`` name) to a CDF."""
    if callable(y):
        return y
    name = _KS_CDF_NAMES.get(y, None)
    if name is not None and hasattr(_dist, name):
        return getattr(_dist, name)
    raise ValueError(
        f"ks_test(): 'y' must be a second sample, a CDF callable, or a "
        f"supported distribution name; got {y!r}"
    )


def ks_test(
    x,
    y,
    *args,
    alternative: str = "two.sided",
    exact: bool | None = None,
    **kwargs,
) -> HTest:
    """R's ``ks.test`` — Kolmogorov-Smirnov test, faithful to ``ks.test.R``.

    Two-sample (``y`` a numeric sample) or one-sample goodness-of-fit (``y`` a
    CDF callable or an R-style name such as ``"pnorm"``; extra ``*args`` /
    ``**kwargs`` are passed to the CDF, as R passes ``...``). The statistic
    (``D`` / ``D^+`` / ``D^-``) and p-value are bit-exact to R: exact small-n
    distributions via the ported ``src/ks.c`` kernels (Marsaglia-Tsang-Wang
    ``K2x`` one-sample; Schröer-Trenkler / Viehmann recursion two-sample;
    Birnbaum-Tingey one-sided), asymptotic (``K2l``) otherwise. R's default
    ``exact`` selection is used unless overridden.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"ks_test(): unknown alternative {alternative!r}")
    x_arr = _as_array(x).astype(float)
    x_arr = x_arr[~np.isnan(x_arr)]
    n = len(x_arr)
    if n < 1:
        raise ValueError("not enough 'x' data")
    nm_alt = {
        "two.sided": "two-sided",
        "less": "the CDF of x lies below that of y",
        "greater": "the CDF of x lies above that of y",
    }[alternative]
    stat_name = {"two.sided": "D", "greater": "D^+", "less": "D^-"}[alternative]

    if isinstance(y, str) or callable(y):  # one-sample
        cdf = _ks_resolve_cdf(y)
        ties = len(np.unique(x_arr)) < n
        use_exact = ((n < 100) and not ties) if exact is None else exact
        method = (
            "Exact" if use_exact else "Asymptotic"
        ) + " one-sample Kolmogorov-Smirnov test"
        xs = np.asarray(cdf(np.sort(x_arr), *args, **kwargs), float) - np.arange(n) / n
        if alternative == "two.sided":
            stat = float(max(np.max(xs), np.max(1.0 / n - xs)))
        elif alternative == "greater":
            stat = float(np.max(1.0 / n - xs))
        else:
            stat = float(np.max(xs))
        pval = _pkolmogorov(
            stat,
            n,
            two_sided=(alternative == "two.sided"),
            exact=use_exact,
            lower_tail=False,
        )
        nm_alt = {
            "two.sided": "two-sided",
            "less": "the CDF of x lies below the null hypothesis",
            "greater": "the CDF of x lies above the null hypothesis",
        }[alternative]
        data_name = "x"
    else:  # two-sample (Smirnov)
        y_arr = _as_array(y).astype(float)
        y_arr = y_arr[~np.isnan(y_arr)]
        n_y = len(y_arr)
        if n_y < 1:
            raise ValueError("not enough 'y' data")
        n_x = n
        use_exact = (n_x * n_y < 10000) if exact is None else exact
        method = (
            "Exact" if use_exact else "Asymptotic"
        ) + " two-sample Kolmogorov-Smirnov test"
        w = np.concatenate([x_arr, y_arr])
        order = np.argsort(w, kind="stable")
        vals = np.where(order < n_x, 1.0 / n_x, -1.0 / n_y)
        acc = np.longdouble(0.0)
        z = np.empty(len(vals))
        for _i, _v in enumerate(vals):
            acc += _v
            z[_i] = float(acc)
        ties = len(np.unique(w)) < (n_x + n_y)
        if ties:
            keep = np.concatenate(
                [np.where(np.diff(np.sort(w)) != 0)[0], [n_x + n_y - 1]]
            )
            z = z[keep]
        if alternative == "two.sided":
            stat = float(np.max(np.abs(z)))
        elif alternative == "greater":
            stat = float(np.max(z))
        else:
            stat = float(-np.min(z))
        pval = _psmirnov(
            stat,
            n_x,
            n_y,
            w if ties else None,
            alternative,
            use_exact,
            lower_tail=False,
        )
        data_name = "x and y"

    pval = min(1.0, max(0.0, pval))
    return HTest(
        method=method,
        statistic={stat_name: stat},
        p_value=float(pval),
        alternative=nm_alt,
        data_name=data_name,
    )


def mcnemar_test(x, y=None, *, correct: bool = True) -> HTest:
    """R's ``mcnemar.test``: McNemar's chi-squared test of symmetry for a
    square table, or for the table of two vectors (``as.factor`` of each on
    their complete cases), on ``r(r - 1)/2`` df. A 2x2 table that is not
    symmetric gets the continuity correction when ``correct``."""
    if isinstance(x, pl.DataFrame):
        x = x.to_numpy()
    if isinstance(x, np.ndarray) and x.ndim == 2:
        r = x.shape[0]
        if r < 2 or x.shape[1] != r:
            raise ValueError("'x' must be square with at least two rows and columns")
        xa = x.astype(float)
        if np.any(xa < 0) or np.any(np.isnan(xa)):
            raise ValueError("all entries of 'x' must be nonnegative and finite")
        dname = "x"
    else:
        if y is None:
            raise ValueError("if 'x' is not a matrix, 'y' must be given")
        if len(x) != len(y):
            raise ValueError("'x' and 'y' must have the same length")
        dname = "x and y"
        xa, r, ry = _r_xtab(x, y, keep_unused=True)
        if r < 2 or ry != r:
            raise ValueError(
                "'x' and 'y' must have the same number of levels (minimum 2)"
            )
    parameter = r * (r - 1.0) / 2
    method = "McNemar's Chi-squared test"
    d = xa - xa.T
    if correct and r == 2 and np.any(d != 0):
        yv = np.abs(d) - 1
        method += " with continuity correction"
    else:
        yv = d
    xs = xa + xa.T
    iu = (
        np.array([i for j in range(r) for i in range(j)], dtype=np.int64),
        np.array([j for j in range(r) for _ in range(j)], dtype=np.int64),
    )
    num = yv[iu]
    with np.errstate(invalid="ignore", divide="ignore"):
        stat = r_sum(num * num / xs[iu])
    return HTest(
        method=method,
        statistic={"McNemar's chi-squared": stat},
        parameter={"df": parameter},
        p_value=float(_dist.pchisq(stat, parameter, lower_tail=False)),
        alternative=None,
        data_name=dname,
    )


def friedman_test(y, groups=None, blocks=None) -> HTest:
    """R's ``friedman.test(y, groups, blocks)`` — Friedman rank-sum test.

    ``y`` is a ``(blocks × groups)`` matrix, or a value vector with
    parallel ``groups`` and ``blocks`` labels, placed in that matrix by
    their levels. The tie-corrected Friedman statistic and its p-value
    (nmath ``pchisq``) are computed as in ``friedman.test.R``.
    """
    matrix_form = groups is None and blocks is None and np.ndim(y) == 2
    mat = _block_design(y, groups, blocks)
    n, k = mat.shape
    r = np.vstack([_avg_rank(row) for row in mat])
    # TIES <- tapply(c(r), row(r), table): each row's tied ranks, in order
    ties = np.concatenate([np.unique(row, return_counts=True)[1] for row in r]).astype(
        float
    )
    d = r_colsums(r) - n * (k + 1) / 2
    stat = (
        12
        * r_sum(d * d)
        / (n * k * (k + 1) - r_sum(_rpow_int(ties, 3) - ties) / (k - 1))
    )
    return HTest(
        method="Friedman rank sum test",
        statistic={"Friedman chi-squared": float(stat)},
        parameter={"df": int(k - 1)},
        p_value=float(_dist.pchisq(stat, k - 1, lower_tail=False)),
        alternative=None,
        data_name="y" if matrix_form else "y, groups and blocks",
    )


def _rmedian(arr) -> float:
    """R's ``median.default``: middle order statistic for odd ``n``, else the
    :func:`hea._rsum.r_mean` of the two middle values."""
    a = np.sort(np.asarray(arr, dtype=float))
    n = a.size
    half = (n + 1) // 2  # 1-based
    if n % 2 == 1:
        return float(a[half - 1])
    return r_mean([a[half - 1], a[half]])


def oneway_test(formula: str, data: pl.DataFrame, *, var_equal: bool = False) -> HTest:
    """R's ``oneway.test`` — test for equal means across groups.

    Welch's ANOVA by default (``var_equal=False``, not assuming equal
    variances); classical one-way ANOVA F-test when ``var_equal=True``.
    Faithful port of ``oneway.test.R`` — F statistic and p-value (nmath
    ``pf``) bit-exact to R.
    """
    if "~" not in formula:
        raise ValueError("formula must look like 'y ~ group'")
    lhs, rhs = (s.strip() for s in formula.split("~", 1))
    y, gc, k = _complete_groups(data[lhs], data[rhs], "not enough groups")
    groups = _split_groups(y, gc, k)
    n_i = np.array([len(gr) for gr in groups], dtype=float)
    if np.any(n_i < 2):
        raise ValueError("not enough observations")
    m_i = np.array([r_mean(gr) for gr in groups])
    v_i = np.array([r_var(gr) for gr in groups])
    w_i = n_i / v_i
    sum_w = r_sum(w_i)
    tmp = r_sum((1 - w_i / sum_w) ** 2 / (n_i - 1)) / (k * k - 1)
    if var_equal:
        n = r_sum(n_i)
        grand = r_mean(y)
        stat = (r_sum(n_i * (m_i - grand) ** 2) / (k - 1)) / (
            r_sum((n_i - 1) * v_i) / (n - k)
        )
        df1, df2 = float(k - 1), float(n - k)
        method = "One-way analysis of means"
    else:
        m = r_sum(w_i * m_i) / sum_w
        stat = r_sum(w_i * (m_i - m) ** 2) / ((k - 1) * (1 + 2 * (k - 2) * tmp))
        df1, df2 = float(k - 1), 1.0 / (3 * tmp)
        method = "One-way analysis of means (not assuming equal variances)"
    pval = float(_dist.pf(stat, df1, df2, lower_tail=False))
    return HTest(
        method=method,
        statistic={"F": float(stat)},
        parameter={"num df": df1, "denom df": df2},
        p_value=pval,
        alternative=None,
        data_name=f"{lhs} and {rhs}",
    )


def fligner_test(x, g) -> HTest:
    """R's ``fligner.test`` — Fligner-Killeen test of homogeneity of variances.

    ``x`` is the values vector, ``g`` the parallel group labels. Groups are
    median-centred, absolute-rank normal scores are formed, and the χ²
    statistic (nmath ``pchisq``) is returned. Faithful port of
    ``fligner.test.R`` — bit-exact to R.
    """
    x, gc, k = _complete_groups(x, g, "all observations are in the same group")
    n = len(x)
    if n < 2:
        raise ValueError("not enough observations")
    med = np.array([_rmedian(xg) for xg in _split_groups(x, gc, k)])
    xc = x - med[gc]
    a = _dist.qnorm((1 + _avg_rank(np.abs(xc)) / (n + 1)) / 2)
    a = a - r_mean(a)
    v = r_sum(a * a) / (n - 1)
    am = np.array([r_mean(ag) for ag in _split_groups(a, gc, k)])
    stat = r_sum(np.bincount(gc, minlength=k) * (am * am)) / v
    df = k - 1
    return HTest(
        method="Fligner-Killeen test of homogeneity of variances",
        statistic={"Fligner-Killeen:med chi-squared": float(stat)},
        parameter={"df": int(df)},
        p_value=float(_dist.pchisq(stat, df, lower_tail=False)),
        alternative=None,
        data_name="x and g",
    )


def mood_test(x, y, alternative: str = "two.sided") -> HTest:
    """R's ``mood.test`` — Mood two-sample test of scale.

    Faithful port of ``mood.test.R``: the no-ties statistic follows Conover
    (1971); with ties, the mid-rank expressions of Mielke (1967). The
    standardised statistic Z and its normal p-value are bit-exact to R.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"mood_test(): unknown alternative {alternative!r}")
    x = _as_array(x).astype(float)
    y = _as_array(y).astype(float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    m = len(x)
    n = len(y)
    N = m + n
    if N < 3:
        raise ValueError("not enough observations")
    E = m * (N**2 - 1) / 12
    v = (1 / 180) * m * n * (N + 1) * (N + 2) * (N - 2)
    z = np.concatenate([x, y])
    if len(np.unique(z)) == len(z):
        r = _avg_rank(z)
        T = r_sum((r[:m] - (N + 1) / 2) ** 2)
    else:
        u = np.unique(z)  # sort(unique(z))
        a = np.bincount(np.searchsorted(u, x), minlength=len(u)).astype(float)
        t = np.bincount(np.searchsorted(u, z), minlength=len(u)).astype(float)
        p = r_cumsum((np.arange(1, N + 1) - (N + 1) / 2) ** 2)
        ct = np.cumsum(t)
        v = v - (m * n) / (180 * N * (N - 1)) * r_sum(
            t * (t**2 - 1) * (t**2 - 4 + 15 * (N - 2 * ct + t) ** 2)
        )
        pcum = p[(ct).astype(int) - 1]
        dp = np.diff(np.concatenate([[0.0], pcum]))
        T = r_sum(a * dp / t)
    zstat = (T - E) / math.sqrt(v)
    p = float(_dist.pnorm(zstat))
    if alternative == "less":
        pval = p
    elif alternative == "greater":
        pval = 1 - p
    else:
        pval = 2 * min(p, 1 - p)
    return HTest(
        method="Mood two-sample test of scale",
        statistic={"Z": float(zstat)},
        p_value=pval,
        null_value=None,
        alternative=alternative,
        data_name="x and y",
    )


def quade_test(y, groups=None, blocks=None) -> HTest:
    """R's ``quade.test`` — Quade test for unreplicated block designs.

    Accepts either a ``(blocks × treatments)`` matrix ``y`` or parallel
    ``y``/``groups``/``blocks`` vectors (like :func:`friedman_test`).
    Faithful port of ``quade.test.R`` — the Quade F statistic and its
    p-value (nmath ``pf``) are bit-exact to R; the degenerate ``A == B``
    case returns ``NaN`` with ``PVAL = gamma(k+1)^(1-b)``.
    """
    matrix_form = groups is None and blocks is None and np.ndim(y) == 2
    dname = "y" if matrix_form else "y, groups and blocks"
    mat = _block_design(y, groups, blocks)
    b, k = mat.shape
    r = np.vstack([_avg_rank(row) for row in mat])
    ranges = np.array([row.max() - row.min() for row in mat])
    q = _avg_rank(ranges)
    s = q[:, None] * (r - (k + 1) / 2)
    A = r_sum(s * s)
    cs = r_colsums(s)
    B = r_sum(cs * cs) / b
    if A == B:
        stat = float("nan")
        df1 = df2 = float("nan")
        pval = _r_pow_scalar(float(_nm.gammafn(k + 1)), float(1 - b))
    else:
        stat = (b - 1) * B / (A - B)
        df1, df2 = float(k - 1), float((b - 1) * (k - 1))
        pval = float(_dist.pf(stat, df1, df2, lower_tail=False))
    return HTest(
        method="Quade test",
        statistic={"Quade F": float(stat)},
        parameter={"num df": df1, "denom df": df2},
        p_value=pval,
        alternative=None,
        data_name=dname,
    )


def poisson_test(
    x, T=1.0, r=1.0, alternative: str = "two.sided", conf_level: float = 0.95
) -> HTest:
    """R's ``poisson.test`` — exact test for one or two Poisson rates.

    One count (``k = 1``): exact test of the rate against ``r`` on time base
    ``T`` (two-sided uses R's opposite-tail density sum; CI via ``qgamma``).
    Two counts (``k = 2``): comparison of rates, delegated to
    :func:`binom_test` with the rate-ratio reparametrisation. Faithful port
    of ``poisson.test.R`` — bit-exact to R.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"poisson_test(): unknown alternative {alternative!r}")
    x = np.atleast_1d(np.asarray(x, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))
    lx = len(x)
    if len(T) != lx:
        if len(T) == 1:
            T = np.repeat(T, lx)
        else:
            raise ValueError("'x' and 'T' have incompatible length")
    xr = np.rint(x)
    if np.any(~np.isfinite(x) | (x < 0)) or np.max(np.abs(x - xr)) > 1e-7:
        raise ValueError("'x' must be finite, nonnegative, and integer")
    x = xr
    if np.any(np.isnan(T) | (T < 0)):
        raise ValueError("'T' must be nonnegative")
    k = lx
    if k < 1:
        raise ValueError("not enough data")
    if k > 2:
        raise ValueError("the case k > 2 is unimplemented")
    r = float(r)
    if r < 0:
        raise ValueError("'r' must be a single positive number")

    if k == 2:
        prob = r * T[0] / (r * T[0] + T[1])
        rval = binom_test(
            [int(x[0]), int(x[1])],
            p=prob,
            alternative=alternative,
            conf_level=conf_level,
        )
        pp = rval.conf_int
        ci = (pp[0] / (1 - pp[0]) * T[1] / T[0], pp[1] / (1 - pp[1]) * T[1] / T[0])
        return HTest(
            method="Comparison of Poisson rates",
            statistic={"count1": float(x[0])},
            parameter={
                "expected count1": float(x.sum() * r * T[0] / (T[0] + T[1] * r))
            },
            p_value=rval.p_value,
            conf_int=ci,
            estimate={"rate ratio": float((x[0] / T[0]) / (x[1] / T[1]))},
            null_value={"rate ratio": r},
            alternative=alternative,
            conf_level=conf_level,
            data_name="x time base: T",
        )

    xx = float(x[0])
    TT = float(T[0])
    m = r * TT
    if alternative == "less":
        pval = float(_dist.ppois(xx, m))
    elif alternative == "greater":
        pval = float(_dist.ppois(xx - 1, m, lower_tail=False))
    else:  # two.sided
        if m == 0:
            pval = float(xx == 0)
        else:
            rel_err = 1 + 1e-7
            d = float(_dist.dpois(xx, m))
            if xx == m:
                pval = 1.0
            elif xx < m:
                N = math.ceil(2 * m - xx)
                while float(_dist.dpois(N, m)) > d:
                    N = 2 * N
                i = np.arange(math.ceil(m), N + 1)
                y = int(np.sum(np.asarray(_dist.dpois(i, m)) <= d * rel_err))
                pval = float(_dist.ppois(xx, m)) + float(
                    _dist.ppois(N - y, m, lower_tail=False)
                )
            else:  # xx > m
                i = np.arange(0, math.floor(m) + 1)
                y = int(np.sum(np.asarray(_dist.dpois(i, m)) <= d * rel_err))
                pval = float(_dist.ppois(y - 1, m)) + float(
                    _dist.ppois(xx - 1, m, lower_tail=False)
                )

    def p_L(xv, alpha):
        return 0.0 if xv == 0 else float(_dist.qgamma(alpha, xv))

    def p_U(xv, alpha):
        return float(_dist.qgamma(1 - alpha, xv + 1))

    if alternative == "less":
        ci = (0.0, p_U(xx, 1 - conf_level) / TT)
    elif alternative == "greater":
        ci = (p_L(xx, 1 - conf_level) / TT, float("inf"))
    else:
        alpha = (1 - conf_level) / 2
        ci = (p_L(xx, alpha) / TT, p_U(xx, alpha) / TT)
    return HTest(
        method="Exact Poisson test",
        statistic={"number of events": xx},
        parameter={"time base": TT},
        p_value=float(pval),
        conf_int=ci,
        estimate={"event rate": xx / TT},
        null_value={"event rate": r},
        alternative=alternative,
        conf_level=conf_level,
        data_name="x time base: T",
    )


def prop_trend_test(x, n, score=None) -> HTest:
    """R's ``prop.trend.test`` — chi-squared test for trend in proportions.

    ``x`` successes out of ``n`` trials at ordinal ``score`` (default
    ``1..length(x)``), as ``prop.trend.test.R`` computes it: the statistic
    is the weighted-regression sum of squares for ``score``, ``anova(lm(freq
    ~ score, weights = n/p/(1-p)))["score", "Sum Sq"]`` through hea's
    ``lm``; the p-value is nmath ``pchisq``.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = np.asarray(n, dtype=float).ravel()
    if score is None:
        score = np.arange(1, len(x) + 1, dtype=float)
    else:
        score = np.asarray(score, dtype=float).ravel()
    p = r_sum(x) / r_sum(n)
    w = n / p / (1 - p)
    freq = x / n
    from ..models.lm import lm

    fit = lm("freq ~ score", pl.DataFrame({"freq": freq, "score": score}), weights=w)
    eff = float(np.asarray(fit.effects)[1])
    chisq = eff * eff
    score_str = " ".join(r_as_character_double(float(v)) for v in score)
    return HTest(
        method="Chi-squared Test for Trend in Proportions",
        statistic={"X-squared": chisq},
        parameter={"df": 1},
        p_value=float(_dist.pchisq(chisq, 1, lower_tail=False)),
        alternative=None,
        data_name=f"x out of n ,\n using scores: {score_str}",
    )


def _cansari(k: int, m: int, n: int, memo: dict) -> float:
    """Count of Ansari-Bradley configurations with statistic ``k`` for group
    sizes ``m``, ``n`` — memoised recursion from ``ansari.c`` ``cansari``."""
    lo = (m + 1) * (m + 1) // 4
    up = lo + m * n // 2
    if k < lo or k > up:
        return 0.0
    key = (m, n, k)
    v = memo.get(key)
    if v is not None:
        return v
    if m == 0:
        v = 1.0 if k == 0 else 0.0
    elif n == 0:
        v = 1.0 if k == lo else 0.0
    else:
        v = _cansari(k, m, n - 1, memo) + _cansari(k - (m + n + 1) // 2, m - 1, n, memo)
    memo[key] = v
    return v


def _pansari(q, m: int, n: int) -> float:
    """Exact Ansari-Bradley CDF ``P(AB <= q)`` — ``ansari.c`` ``pansari``."""
    memo: dict = {}
    lo = (m + 1) * (m + 1) // 4
    up = lo + m * n // 2
    c = _nm.choose(m + n, m)
    qq = math.floor(q + 1e-7)
    if qq < lo:
        return 0.0
    if qq > up:
        return 1.0
    p = 0.0
    for j in range(lo, qq + 1):
        p += _cansari(j, m, n, memo)
    return p / c


def _qansari(p: float, m: int, n: int) -> float:
    """Exact Ansari-Bradley quantile — ``ansari.c`` ``qansari``: the first
    ``q`` from 0 at which the running sum of ``cansari(q) / c`` reaches
    ``p``."""
    if p < 0 or p > 1:
        raise ValueError("probabilities outside [0,1] in qansari()")
    lo = (m + 1) * (m + 1) // 4
    up = lo + m * n // 2
    if p == 0:
        return float(lo)
    if p == 1:
        return float(up)
    memo: dict = {}
    c = _nm.choose(m + n, m)
    acc = 0.0
    q = 0
    while True:
        acc += _cansari(q, m, n, memo) / c
        if acc >= p:
            break
        q += 1
    return float(q)


def _ansari_normalize(s, r, ties, m, n, N):
    """ansari.test.R's ``normalize``: the AB statistic ``s`` standardized
    by Conover's no-ties mean and variance, or with ties by the mean and
    ``m n var(a) / N`` of the mid-rank scores ``a``."""
    even = (N % 2) == 0
    if not ties:
        z = s - (m * (N + 2) / 4 if even else m * (N + 1) ** 2 / (4 * N))
        sigma = (
            math.sqrt((m * n * (N + 2) * (N - 2)) / (48 * (N - 1)))
            if even
            else math.sqrt((m * n * (N + 1) * (3 + N**2)) / (48 * N**2))
        )
    else:
        a = np.minimum(r, N - r + 1)
        z = s - m * r_mean(a)
        sigma = math.sqrt(m * n * r_var(a) / N)
    return _r_div(z, sigma)


def ansari_test(
    x,
    y,
    alternative: str = "two.sided",
    exact: bool | None = None,
    conf_int: bool = False,
    conf_level: float = 0.95,
) -> HTest:
    """R's ``ansari.test`` — Ansari-Bradley two-sample test of scale.

    Port of ``ansari.test.R``. The AB statistic is the sum of the folded
    mid-ranks of ``x``. Without ties and with ``exact`` (default when both
    sizes < 50), the p-value uses the exact distribution (``ansari.c``'s
    recursion, :func:`_cansari`/:func:`_pansari`); otherwise the normal
    approximation (Conover's no-ties variance, or the mid-rank variance
    with ties).

    ``conf_int`` adds R's interval for the ratio of scales at
    ``conf_level`` and its estimate: exact, from the statistic at the
    midpoints between the sorted non-negative ratios ``x[i] / y[j]`` and
    ``qansari``; otherwise the roots of the normal approximation by
    ``uniroot``. Where R 4.6.0 stops on an undefined object (exact with
    ties: ``cint``; no non-negative ratio: ``absigma``), the result has no
    interval, or an NA one, after R's warnings.
    """
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError(f"ansari_test(): unknown alternative {alternative!r}")
    if conf_int and not (
        np.ndim(conf_level) == 0
        and math.isfinite(float(conf_level))
        and 0 < conf_level < 1
    ):
        raise ValueError("'conf.level' must be a single number between 0 and 1")
    x = _as_array(x).astype(float)
    y = _as_array(y).astype(float)
    x = x[~np.isnan(x)]  # complete.cases
    y = y[~np.isnan(y)]
    m = len(x)
    n = len(y)
    if m < 1:
        raise ValueError("not enough 'x' observations")
    if n < 1:
        raise ValueError("not enough 'y' observations")
    N = m + n
    r = _avg_rank(np.concatenate([x, y]))
    ab = np.minimum(r, N - r + 1)
    stat = r_sum(ab[:m])
    ties = len(np.unique(r)) != len(r)
    if exact is None:
        exact = (m < 50) and (n < 50)

    cint = estimate = None
    if exact and not ties:
        si = round(stat)
        if alternative == "two.sided":
            thr = (m + 1) ** 2 // 4 + ((m * n) // 2) / 2
            if si > thr:
                p = 1 - _pansari(si - 1, m, n)
            else:
                p = _pansari(si, m, n)
            pval = min(2 * p, 1.0)
        elif alternative == "less":
            pval = 1 - _pansari(si - 1, m, n)
        else:  # greater
            pval = _pansari(si, m, n)
        if conf_int:
            cint, estimate = _ansari_cint_exact(x, y, m, n, alternative, conf_level)
    else:
        p = float(_dist.pnorm(_ansari_normalize(stat, r, ties, m, n, N)))
        if alternative == "two.sided":
            pval = 2 * min(p, 1 - p)
        elif alternative == "less":
            pval = 1 - p
        else:
            pval = p
        if conf_int and not exact:
            got = _ansari_cint_asymp(x, y, m, n, alternative, conf_level)
            if got is None:
                conf_int = False
            else:
                cint, estimate = got
        if exact and ties:
            warnings.warn("cannot compute exact p-value with ties", stacklevel=2)
            if conf_int:
                warnings.warn(
                    "cannot compute exact confidence interval with ties", stacklevel=2
                )
                conf_int = False

    out = HTest(
        method="Ansari-Bradley test",
        statistic={"AB": float(stat)},
        p_value=float(pval),
        null_value={"ratio of scales": 1.0},
        alternative=alternative,
        data_name="x and y",
    )
    if conf_int:
        out.conf_int = cint
        out.conf_level = conf_level
        out.estimate = {"ratio of scales": estimate}
    return out


def _ansari_cint_exact(x, y, m, n, alternative, conf_level):
    """The exact branch's interval and estimate: the statistic ``ab`` of
    ``x / sigma`` at the midpoints between the sorted non-negative ratios
    (past the last by 1%), read against ``qansari``; the estimate is the
    mean of the ratios on either side of the median."""
    N = m + n
    alpha = 1 - conf_level
    xs = np.sort(x, kind="stable")
    ys = np.sort(y, kind="stable")

    def ab(sig):
        with np.errstate(divide="ignore", invalid="ignore"):
            rab = _avg_rank(np.concatenate([xs / sig, ys]))
        return r_sum(np.minimum(rab, N - rab + 1)[:m])

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide.outer(xs, ys)
    flat = ratio.ravel(order="F")
    sigma = np.sort(flat[flat >= 0], kind="stable")
    if sigma.size < 1:
        warnings.warn("cannot compute confidence set, returning NA", stacklevel=3)
        return (NA_REAL, NA_REAL), NA_REAL
    steps = sigma + np.append(np.diff(sigma) / 2, sigma[-1] * 1.01)
    absigma = np.array([ab(sg) for sg in steps])

    def first_min_sigma(d, pick):
        """``pick(sigma[which(d == min(d, na.rm = TRUE))])``, R's ``min``
        and ``max`` of nothing being Inf and -Inf."""
        ok = ~np.isnan(d)
        sel = sigma[d == d[ok].min()] if ok.any() else sigma[:0]
        if sel.size == 0:
            return math.inf if pick is np.min else -math.inf
        return pick(sel)

    def cci(alpha):
        u = absigma - _qansari(alpha / 2, m, n)
        lo = absigma - _qansari(1 - alpha / 2, m, n)
        if not np.any((u >= 0) | np.isnan(u)) or not np.any((lo > 0) | np.isnan(lo)):
            warnings.warn(
                "samples differ in location: cannot compute confidence set, "
                "returning NA",
                stacklevel=4,
            )
            return (NA_REAL, NA_REAL)
        u = np.where(u < 0, np.nan, u)
        uci = first_min_sigma(u, np.min)
        lo = np.where(lo <= 0, np.nan, lo)
        lci = first_min_sigma(lo, np.max)
        if uci > lci:
            lo = absigma - _qansari(alpha / 2, m, n)
            u = absigma - _qansari(1 - alpha / 2, m, n)
            u = np.where(u < 0, np.nan, u)
            uci = first_min_sigma(u, np.min)
            lo = np.where(lo <= 0, np.nan, lo)
            lci = first_min_sigma(lo, np.max)
        return (float(uci), float(lci))

    if alternative == "two.sided":
        cint = cci(alpha)
    elif alternative == "greater":
        cint = (cci(alpha * 2)[0], math.inf)
    else:
        cint = (0.0, cci(alpha * 2)[1])
    u = absigma - _qansari(0.5, m, n)
    sgr = sigma[u <= 0]
    sle = sigma[u > 0]
    sgr = r_max(sgr) if sgr.size else NA_REAL
    sle = r_min(sle) if sle.size else NA_REAL
    if math.isnan(sgr) or math.isnan(sle):
        return cint, NA_REAL
    return cint, r_mean(np.array([sle, sgr]))


def _ansari_cint_asymp(x, y, m, n, alternative, conf_level):
    """The normal branch's interval and estimate: ``uniroot`` of the
    standardized statistic of ``x / sigma`` against the quantiles, between
    the extreme ratios of the positive and of the negative values. ``None``
    where R drops the interval (an infinite ratio)."""
    N = m + n
    alpha = 1 - conf_level

    def ab2(sig, zq):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = _avg_rank(np.concatenate([x / sig, y]))
        s = r_sum(np.minimum(r, N - r + 1)[:m])
        ties = len(np.unique(r)) != len(r)
        return _ansari_normalize(s, r, ties, m, n, N) - zq

    ends = []
    xp, yp = x[x > 0], y[y > 0]
    if xp.size and yp.size:
        ends += [r_min(xp) / r_max(yp), r_max(xp) / r_min(yp)]
    xn, yn = x[x <= 0], y[y < 0]
    if xn.size and yn.size:
        ends += [r_min(xn) / r_max(yn), r_max(xn) / r_min(yn)]
    if any(math.isinf(v) for v in ends):
        warnings.warn(
            "cannot compute asymptotic confidence set or estimator", stacklevel=3
        )
        return None
    lo, hi = r_min(ends), r_max(ends)

    def qn(p, lower=True):
        return _nm.qnorm5(p, 0.0, 1.0, lower, False)

    def root(zq):
        return _nm.uniroot(
            lambda sg: ab2(sg, zq), r_min([lo, hi]), r_max([lo, hi]), tol=1e-4
        )

    def ccia(alpha):
        statu = ab2(lo, qn(alpha / 2))
        statl = ab2(hi, qn(alpha / 2, False))
        if _r_or(statu, statl, lambda v: v > 0, lambda v: v < 0):
            warnings.warn(
                "samples differ in location: cannot compute confidence set, "
                "returning NA",
                stacklevel=4,
            )
            return (NA_REAL, NA_REAL)
        u = root(qn(alpha / 2))
        lw = root(qn(alpha / 2, False))
        return (min(u, lw), max(u, lw))

    if alternative == "two.sided":
        cint = ccia(alpha)
    elif alternative == "greater":
        cint = (ccia(alpha * 2)[0], math.inf)
    else:
        cint = (0.0, ccia(alpha * 2)[1])
    statu = ab2(lo, 0.0)
    statl = ab2(hi, 0.0)
    if _r_or(statu, statl, lambda v: v > 0, lambda v: v < 0):
        warnings.warn("cannot compute estimate, returning NA", stacklevel=3)
        return cint, NA_REAL
    return cint, root(0.0)


def _d2x2xk(K: int, m, n, t):
    """Density of ``S = Σ_k x[1,1,k]`` on its support, by convolution across the
    ``K`` strata of the central product-hypergeometric — port of ``d2x2xk.c``
    ``int_d2x2xk`` (uses nmath ``dhyper``). ``m``/``n``/``t`` are the per-stratum
    column-1, column-2, and row-1 totals.
    """
    c = [[1.0]]
    length = 0
    for i in range(K):
        y = max(0, int(t[i] - n[i]))
        z = min(int(m[i]), int(t[i]))
        ci = [0.0] * (length + z - y + 1)
        prev = c[i]
        for j in range(z - y + 1):
            u = float(_nm.dhyper(j + y, m[i], n[i], t[i], False))
            for w in range(length + 1):
                ci[w + j] = _rfma(prev[w], u, ci[w + j])
        c.append(ci)
        length = length + z - y
    total = 0.0
    for j in range(length + 1):
        total += c[K][j]
    return np.array([c[K][j] / total for j in range(length + 1)])


def _mh_input(x, y, z) -> tuple[np.ndarray, str]:
    """mantelhaen.test.R's input: an array must be 3-dimensional, without
    NA, each dimension at least 2; otherwise ``y`` and ``z`` must be given,
    as long as ``x``, and the complete cases are tabulated as
    ``table(factor(x), factor(y), z)``, ``x`` and ``y`` with at least two
    levels. The table and the data name."""
    if np.ndim(x) >= 2:
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 3:
            raise ValueError("'x' must be a 3-dimensional array")
        if np.isnan(arr).any():
            raise ValueError("NAs are not allowed")
        if any(d < 2 for d in arr.shape):
            raise ValueError("each dimension in table must be >= 2")
        return arr, "x"
    if y is None:
        raise ValueError("if 'x' is not an array, 'y' must be given")
    if z is None:
        raise ValueError("if 'x' is not an array, 'z' must be given")
    sx, sy, sz = _as_series(x), _as_series(y), _as_series(z)
    if not len(sx) == len(sy) == len(sz):
        raise ValueError("'x', 'y', and 'z' must have the same length")
    ok = pl.Series(~(_is_na(sx) | _is_na(sy) | _is_na(sz)))
    cx, nx = _r_factor_codes(sx.filter(ok), keep_unused=False)
    cy, ny = _r_factor_codes(sy.filter(ok), keep_unused=False)
    if nx < 2 or ny < 2:
        raise ValueError("'x' and 'y' must have at least 2 levels")
    cz, nz = _r_factor_codes(sz.filter(ok), keep_unused=True)
    arr = np.zeros((nx, ny, nz))
    np.add.at(arr, (cx, cy, cz), 1.0)
    return arr, "x and y and z"


def _mh_stratum_sums(arr: np.ndarray) -> np.ndarray:
    """``apply(x, 3L, sum)``: each stratum's cells summed in R's
    column-major order."""
    nr, nc, ns = arr.shape
    return r_colsums(arr.reshape(nr * nc, ns, order="F"))


def _mantelhaen_exact(arr, ns, alternative, conf_level, data_name) -> HTest:
    """Exact conditional 2×2×k test (``mantelhaen.test.R`` ``exact`` branch):
    the common-odds-ratio p-value, MLE and CI from the product-hypergeometric
    density (:func:`_d2x2xk`) inverted with the ported ``uniroot`` — mirrors
    fisher_test's non-central hypergeometric machinery."""
    mn = arr.sum(axis=0)  # (2, K): column totals per stratum
    m_ = mn[0, :]
    n_ = mn[1, :]
    t_ = arr.sum(axis=1)[0, :]  # row-1 totals per stratum
    s = r_sum(arr[0, 0, :])
    lo = r_sum(np.maximum(0.0, t_ - n_))
    hi = r_sum(np.minimum(m_, t_))
    support = np.arange(lo, hi + 1)
    dc = _d2x2xk(ns, m_, n_, t_)
    logdc = np.log(dc)
    eps = _nm._DBL_EPSILON

    def dn(ncp):
        if ncp == 1.0:
            return dc
        d = logdc + math.log(ncp) * support
        d = r_exp(d - np.max(d))
        return d / r_sum(d)

    def mn_(ncp):
        if ncp == 0:
            return lo
        if ncp == math.inf:
            return hi
        return r_sum(support * dn(ncp))

    def pn(q, ncp=1.0, upper_tail=False):
        if ncp == 0:
            return float(q <= lo) if upper_tail else float(q >= lo)
        if ncp == math.inf:
            return float(q <= hi) if upper_tail else float(q >= hi)
        d = dn(ncp)
        mask = support >= q if upper_tail else support <= q
        return r_sum(d[mask])

    if alternative == "less":
        pval = pn(s, 1.0)
    elif alternative == "greater":
        pval = pn(s, 1.0, upper_tail=True)
    else:
        rel_err = 1 + 1e-7
        pval = r_sum(dc[dc <= dc[int(s - lo)] * rel_err])

    def mle(val):
        if val == lo:
            return 0.0
        if val == hi:
            return math.inf
        mu = mn_(1.0)
        if mu > val:
            return _nm.uniroot(lambda tt: mn_(tt) - val, 0.0, 1.0)
        if mu < val:
            return 1.0 / _nm.uniroot(lambda tt: mn_(1.0 / tt) - val, eps, 1.0)
        return 1.0

    estimate = mle(s)

    def ncp_u(val, alpha):
        if val == hi:
            return math.inf
        p = pn(val, 1.0)
        if p < alpha:
            return _nm.uniroot(lambda tt: pn(val, tt) - alpha, 0.0, 1.0)
        if p > alpha:
            return 1.0 / _nm.uniroot(lambda tt: pn(val, 1.0 / tt) - alpha, eps, 1.0)
        return 1.0

    def ncp_l(val, alpha):
        if val == lo:
            return 0.0
        p = pn(val, 1.0, upper_tail=True)
        if p > alpha:
            return _nm.uniroot(
                lambda tt: pn(val, tt, upper_tail=True) - alpha, 0.0, 1.0
            )
        if p < alpha:
            return 1.0 / _nm.uniroot(
                lambda tt: pn(val, 1.0 / tt, upper_tail=True) - alpha, eps, 1.0
            )
        return 1.0

    if alternative == "less":
        ci = (0.0, ncp_u(s, 1 - conf_level))
    elif alternative == "greater":
        ci = (ncp_l(s, 1 - conf_level), math.inf)
    else:
        alpha = (1 - conf_level) / 2
        ci = (ncp_l(s, alpha), ncp_u(s, alpha))
    return HTest(
        method="Exact conditional test of independence in 2 x 2 x k tables",
        statistic={"S": float(s)},
        p_value=float(pval),
        conf_int=ci,
        estimate={"common odds ratio": float(estimate)},
        null_value={"common odds ratio": 1.0},
        alternative=alternative,
        conf_level=conf_level,
        data_name=data_name,
    )


def mantelhaen_test(
    x,
    y=None,
    z=None,
    alternative: str = "two.sided",
    correct: bool = True,
    exact: bool = False,
    conf_level: float = 0.95,
) -> HTest:
    """R's ``mantelhaen.test`` — Cochran-Mantel-Haenszel test.

    ``x`` is an ``I×J×K`` array of stratified counts (or parallel factor
    vectors ``x``/``y``/``z``). For ``2×2×K`` tables the classical
    Mantel-Haenszel χ² (optional Yates correction) is returned with the
    Mantel-Haenszel common odds-ratio estimate and Robins-Breslow-Greenland
    CI; otherwise the generalized CMH statistic. Faithful port of
    ``mantelhaen.test.R`` — the ``2×2×K`` path is bit-exact; the generalized
    quadratic form inherits a ≤1-ulp residual from the linear solve.
    ``exact=True`` (``2×2×K`` only) gives the exact conditional test via the
    product-hypergeometric density (:func:`_d2x2xk`) — S, p-value, MLE odds
    ratio and CI all bit-exact.
    """
    arr, data_name = _mh_input(x, y, z)
    if np.any(_mh_stratum_sums(arr) < 2):
        raise ValueError("sample size in each stratum must be > 1")
    nr, nc, ns = arr.shape

    if nr == 2 and nc == 2:
        if alternative not in ("two.sided", "less", "greater"):
            raise ValueError(f"mantelhaen_test(): unknown alternative {alternative!r}")
        if np.ndim(conf_level) != 0 or not (
            math.isfinite(float(conf_level)) and 0 <= conf_level <= 1
        ):
            raise ValueError("'conf.level' must be a single number between 0 and 1")
        if exact:
            return _mantelhaen_exact(arr, ns, alternative, conf_level, data_name)
        s_x = arr.sum(axis=1)  # (2, K): row totals per stratum
        s_y = arr.sum(axis=0)  # (2, K): col totals per stratum
        n = _mh_stratum_sums(arr)
        DELTA = r_sum(arr[0, 0, :] - s_x[0, :] * s_y[0, :] / n)
        YATES = 0.5 if (correct and abs(DELTA) >= 0.5) else 0.0
        denom = r_sum(s_x[0, :] * s_x[1, :] * s_y[0, :] * s_y[1, :] / (n**2 * (n - 1)))
        dy = abs(DELTA) - YATES
        stat = dy * dy / denom
        if alternative == "two.sided":
            pval = float(_dist.pchisq(stat, 1, lower_tail=False))
        else:
            zv = math.copysign(math.sqrt(stat), DELTA)
            pval = float(_dist.pnorm(zv, lower_tail=(alternative == "less")))
        method = (
            "Mantel-Haenszel chi-squared test "
            + ("with" if YATES else "without")
            + " continuity correction"
        )
        x11, x12 = arr[0, 0, :], arr[0, 1, :]
        x21, x22 = arr[1, 0, :], arr[1, 1, :]
        s_diag = r_sum(x11 * x22 / n)
        s_offd = r_sum(x12 * x21 / n)
        estimate = s_diag / s_offd
        sd = math.sqrt(
            r_sum((x11 + x22) * x11 * x22 / n**2) / (2 * (s_diag * s_diag))
            + r_sum(((x11 + x22) * x12 * x21 + (x12 + x21) * x11 * x22) / n**2)
            / (2 * s_diag * s_offd)
            + r_sum((x12 + x21) * x12 * x21 / n**2) / (2 * (s_offd * s_offd))
        )
        qn = _dist.qnorm
        if alternative == "less":
            ci = (0.0, estimate * r_exp(float(qn(conf_level)) * sd))
        elif alternative == "greater":
            ci = (
                estimate * r_exp(float(qn(conf_level, lower_tail=False)) * sd),
                float("inf"),
            )
        else:
            q = float(qn((1 - conf_level) / 2))
            ci = (estimate * r_exp(q * sd), estimate * r_exp(-q * sd))
        return HTest(
            method=method,
            statistic={"Mantel-Haenszel X-squared": float(stat)},
            parameter={"df": 1},
            p_value=pval,
            conf_int=ci,
            estimate={"common odds ratio": float(estimate)},
            null_value={"common odds ratio": 1.0},
            alternative=alternative,
            conf_level=conf_level,
            data_name=data_name,
        )

    df = (nr - 1) * (nc - 1)
    nvec = np.zeros(df)
    mvec = np.zeros(df)
    V = np.zeros((df, df))
    for k in range(ns):
        f = arr[:, :, k]
        ntot = r_sum(f)
        rowsums = r_rowsums(f)[: nr - 1]
        colsums = r_colsums(f)[: nc - 1]
        nvec = nvec + f[: nr - 1, : nc - 1].flatten(order="F")
        mvec = mvec + np.outer(rowsums, colsums).flatten(order="F") / ntot
        A_J = np.diag(ntot * colsums) - np.outer(colsums, colsums)
        A_I = np.diag(ntot * rowsums) - np.outer(rowsums, rowsums)
        V = V + np.kron(A_J, A_I) / (ntot * ntot * (ntot - 1))
    nvec = nvec - mvec
    stat = float(r_crossprod(_r_vec(nvec), _r_qr_solve(V, nvec))[0, 0])
    pval = float(_dist.pchisq(stat, df, lower_tail=False))
    return HTest(
        method="Cochran-Mantel-Haenszel test",
        statistic={"Cochran-Mantel-Haenszel M^2": stat},
        parameter={"df": int(df)},
        p_value=pval,
        alternative=None,
        data_name=data_name,
    )


@dataclass
class PairwiseHTest:
    """R's ``pairwise.htest`` — a table of adjusted pairwise p-values.

    ``p_value`` is the ``(k-1)×(k-1)`` lower-triangular matrix R prints
    (upper triangle ``NaN``); ``row_names``/``col_names`` label it.
    """

    method: str
    p_value: np.ndarray
    row_names: list
    col_names: list
    p_adjust_method: str
    data_name: str = ""

    def _print_text(self, digits: int = 2) -> str:
        """``print.pairwise.htest(x, digits)``: ``format.pval`` over the
        whole matrix (``na.form = "-"``), printed unquoted and left-justified
        with R's dimnames."""
        pv = np.asarray(self.p_value, dtype=float)
        flat = r_format_pval(pv.ravel(order="F"), digits=digits, na_form="-")
        nr, nc = pv.shape
        cells = [[flat[i + j * nr] for j in range(nc)] for i in range(nr)]
        out = r_cat("\n\tPairwise comparisons using", self.method, "\n\n")
        out += r_cat("data: ", self.data_name, "\n\n")
        out += r_print_string_matrix(
            cells, [str(r) for r in self.row_names], [str(c) for c in self.col_names]
        )
        out += r_cat("\nP value adjustment method:", self.p_adjust_method, "\n")
        return out

    def print(self, digits: int = 2) -> None:
        """``print(x, digits)``."""
        sys.stdout.write(self._print_text(digits))

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def _pairwise_table(compare_levels, level_names, method):
    """R's ``pairwise.table``: fill the lower triangle (incl. diagonal) by
    ``compare_levels(row_level, col_level)`` (1-based level indices), then
    :func:`p_adjust` the flattened lower triangle jointly."""
    k = len(level_names)
    pp = np.full((k - 1, k - 1), np.nan)
    for p0 in range(k - 1):
        for q0 in range(k - 1):
            if p0 >= q0:
                pp[p0, q0] = compare_levels(p0 + 2, q0 + 1)
    idx = [(i, j) for j in range(k - 1) for i in range(k - 1) if i >= j]
    adj = p_adjust(np.array([pp[i, j] for i, j in idx]), method)
    for (i, j), v in zip(idx, adj):
        pp[i, j] = v
    return pp


def pairwise_t_test(
    x,
    g,
    p_adjust_method: str = "holm",
    pool_sd=None,
    paired: bool = False,
    alternative: str = "two.sided",
) -> PairwiseHTest:
    """R's ``pairwise.t.test`` — pairwise t-tests with p-value adjustment.

    ``pool_sd`` (default ``not paired``) uses a single pooled SD across all
    groups; otherwise each pair is a separate :func:`t_test`. Faithful port of
    ``pairwise.t.test`` — the pooled-SD p-values (nmath ``pt``) and the adjusted
    table (:func:`p_adjust`) are bit-exact to R.
    """
    if pool_sd is None:
        pool_sd = not paired
    if paired and pool_sd:
        raise ValueError("pooling of SD is incompatible with paired tests")
    x = _as_array(x).astype(float)
    gc, glabels = _r_factor(_as_series(g))
    if pool_sd:
        method_str = "t tests with pooled SD"
        xbar, s, nn = [], [], []
        for j in range(len(glabels)):
            # tapply(x, g, mean / sd, na.rm = TRUE), tapply(!is.na(x), g, sum)
            xi = x[gc == j]
            xi = xi[~np.isnan(xi)]
            xbar.append(r_mean(xi))
            s.append(math.sqrt(r_var_complete(xi)) if len(xi) > 1 else float("nan"))
            nn.append(len(xi))
        xbar = np.array(xbar)
        s = np.array(s)
        nn = np.array(nn, dtype=float)
        degf = nn - 1
        total_degf = r_sum(degf)
        # sum(ifelse(degf, s^2, 0) * degf): a group of one adds nothing
        pooled_sd = math.sqrt(
            r_sum(np.where(degf != 0, s * s, 0.0) * degf) / total_degf
        )

        def compare(i, j):
            dif = xbar[i - 1] - xbar[j - 1]
            se = pooled_sd * math.sqrt(1 / nn[i - 1] + 1 / nn[j - 1])
            tval = dif / se
            if alternative == "two.sided":
                return 2 * float(_dist.pt(-abs(tval), total_degf))
            return float(_dist.pt(tval, total_degf, lower_tail=(alternative == "less")))
    else:
        method_str = "paired t tests" if paired else "t tests with non-pooled SD"

        def compare(i, j):
            xi = x[gc == i - 1]
            xj = x[gc == j - 1]
            return t_test(xi, xj, paired=paired, alternative=alternative).p_value

    pp = _pairwise_table(compare, glabels, p_adjust_method)
    return PairwiseHTest(
        method_str,
        pp,
        list(glabels[1:]),
        list(glabels[:-1]),
        p_adjust_method,
        "x and g",
    )


def pairwise_wilcox_test(
    x, g, p_adjust_method: str = "holm", paired: bool = False, **kwargs
) -> PairwiseHTest:
    """R's ``pairwise.wilcox.test`` — pairwise Wilcoxon tests with adjustment.

    Each pair is a :func:`wilcox_test`; the p-value table is :func:`p_adjust`-ed
    jointly. ``**kwargs`` (e.g. ``exact=``, ``correct=``) pass through. Faithful
    port of ``pairwise.wilcox.test`` — bit-exact to R.
    """
    x = _as_array(x).astype(float)
    gc, glabels = _r_factor(_as_series(g))
    holder = [None]

    def compare(i, j):
        xi = x[gc == i - 1]
        xj = x[gc == j - 1]
        wt = wilcox_test(xi, xj, paired=paired, **kwargs)
        if holder[0] is None:
            holder[0] = wt.method
        return wt.p_value

    pp = _pairwise_table(compare, glabels, p_adjust_method)
    return PairwiseHTest(
        holder[0], pp, list(glabels[1:]), list(glabels[:-1]), p_adjust_method, "x and g"
    )


def pairwise_prop_test(
    x, n=None, p_adjust_method: str = "holm", **kwargs
) -> PairwiseHTest:
    """R's ``pairwise.prop.test`` — pairwise comparison of proportions.

    ``x`` is a length-``k`` success vector with trial counts ``n`` (or a
    ``k×2`` matrix of successes/failures). Each pair is a 2-sample
    :func:`prop_test`; the table is :func:`p_adjust`-ed jointly, as in
    ``pairwise.prop.test``. ``data_name`` is R's ``"x out of n"`` (``"x"``
    for a matrix).
    """
    x = np.asarray(x)
    dname = "x"
    if x.ndim == 2:
        if x.shape[1] != 2:
            raise ValueError("'x' must have 2 columns")
        n = x.sum(axis=1).astype(float)
        x = x[:, 0].astype(float)
    else:
        dname = "x out of n"
        x = x.astype(float)
        n = np.asarray(n, dtype=float)
        if len(x) != len(n):
            raise ValueError("'x' and 'n' must have the same length")
    ok = ~np.isnan(x) & ~np.isnan(n)
    x, n = x[ok], n[ok]
    if len(x) < 2:
        raise ValueError("too few groups")
    level_names = list(range(1, len(x) + 1))

    def compare(i, j):
        return prop_test([x[i - 1], x[j - 1]], [n[i - 1], n[j - 1]], **kwargs).p_value

    pp = _pairwise_table(compare, level_names, p_adjust_method)
    return PairwiseHTest(
        "Pairwise comparison of proportions",
        pp,
        level_names[1:],
        level_names[:-1],
        p_adjust_method,
        dname,
    )


def _uniroot_ext(f, lower, upper, extend_int="no", tol=None, maxiter=1000):
    """R's ``uniroot`` including ``extendInt``: :func:`hea.R.nmath.uniroot`."""
    return _nm.uniroot(f, lower, upper, tol=tol, maxiter=maxiter, extend_int=extend_int)


@dataclass
class PowerHTest:
    """R's ``power.htest`` — the result of a power calculation.

    ``params`` holds the solved parameters in R's print order (the one that
    was ``None`` on input is now filled in)."""

    method: str
    params: dict
    note: str | None = None

    def _print_text(self, digits: int = 7) -> str:
        """``print.power.htest(x, digits)``: each element formatted on its
        own, the names right-justified to 15 columns, the note last."""
        names = list(self.params)
        w = max([15, *(len(k) for k in names)])
        vals = [_format_power_value(v, digits) for v in self.params.values()]
        out = r_cat("\n    ", self.method, "\n\n")
        out += r_cat([f"{k:>{w}} = {v}" for k, v in zip(names, vals)], sep="\n")
        if self.note is not None:
            out += f"\nNOTE: {self.note}\n\n"
        else:
            out += "\n"
        return out

    def print(self, digits: int = 7) -> None:
        """``print(x, digits)``."""
        sys.stdout.write(self._print_text(digits))

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


def _format_power_value(v, digits: int) -> str:
    """``format()`` of one element of a power result (``format.default`` of
    a list: each element on its own, trimmed): a number or numeric vector at
    ``digits``, a vector's values joined by ``", "``, a string as is."""
    if isinstance(v, str):
        return v
    vals = r_format_num(
        np.atleast_1d(np.asarray(v, dtype=float)), digits=digits, trim=True
    )
    return ", ".join(vals)


def _assert_prob(x, name):
    if x is not None and (not np.isreal(x) or x < 0 or x > 1):
        raise ValueError(f"'{name}' must be numeric in [0, 1]")


def power_t_test(
    n=None,
    delta=None,
    sd=1.0,
    sig_level=0.05,
    power=None,
    type: str = "two.sample",
    alternative: str = "two.sided",
    strict: bool = False,
    tol=None,
) -> PowerHTest:
    """R's ``power.t.test`` — power of the one/two-sample/paired t-test.

    Exactly one of ``n``, ``delta``, ``sd``, ``power``, ``sig_level`` must be
    ``None`` and is solved for (via the ported ``uniroot`` with ``extendInt``);
    the rest are given. Faithful port of ``power.t.test`` using the ported
    noncentral-t ``pt``/``qt`` — bit-exact to R.
    """
    if sum(v is None for v in (n, delta, sd, power, sig_level)) != 1:
        raise ValueError(
            "exactly one of 'n', 'delta', 'sd', 'power', and 'sig_level' must be None"
        )
    _assert_prob(sig_level, "sig_level")
    _assert_prob(power, "power")
    tsample = {"one.sample": 1, "two.sample": 2, "paired": 1}[type]
    tside = {"one.sided": 1, "two.sided": 2}[alternative]
    if tside == 2 and delta is not None:
        delta = abs(delta)

    def pbody(n_, delta_, sd_, sig_):
        nu = max(1e-7, n_ - 1) * tsample
        ncp = math.sqrt(n_ / tsample) * delta_ / sd_
        qu = float(_dist.qt(sig_ / tside, nu, lower_tail=False))
        val = float(_dist.pt(qu, nu, ncp=ncp, lower_tail=False))
        if strict and tside == 2:
            val += float(_dist.pt(-qu, nu, ncp=ncp, lower_tail=True))
        return val

    if power is None:
        power = pbody(n, delta, sd, sig_level)
    elif n is None:
        n = _uniroot_ext(
            lambda v: pbody(v, delta, sd, sig_level) - power, 2, 1e7, "upX", tol
        )
    elif sd is None:
        sd = _uniroot_ext(
            lambda v: pbody(n, delta, v, sig_level) - power,
            delta * 1e-7,
            delta * 1e7,
            "downX",
            tol,
        )
    elif delta is None:
        delta = _uniroot_ext(
            lambda v: pbody(n, v, sd, sig_level) - power,
            sd * 1e-7,
            sd * 1e7,
            "upX",
            tol,
        )
    else:  # sig_level is None
        sig_level = _uniroot_ext(
            lambda v: pbody(n, delta, sd, v) - power, 1e-10, 1 - 1e-10, "yes", tol
        )
    note = {
        "paired": "n is number of *pairs*, sd is std.dev. of "
        "*differences* within pairs",
        "two.sample": "n is number in *each* group",
    }.get(type)
    method = {
        "one.sample": "One-sample",
        "two.sample": "Two-sample",
        "paired": "Paired",
    }[type] + " t test power calculation"
    return PowerHTest(
        method,
        {
            "n": n,
            "delta": delta,
            "sd": sd,
            "sig.level": sig_level,
            "power": power,
            "alternative": alternative,
        },
        note,
    )


def power_prop_test(
    n=None,
    p1=None,
    p2=None,
    sig_level=0.05,
    power=None,
    alternative: str = "two.sided",
    strict: bool = False,
    tol=None,
) -> PowerHTest:
    """R's ``power.prop.test`` — power of the two-sample proportion test.

    Exactly one of ``n``, ``p1``, ``p2``, ``power``, ``sig_level`` must be
    ``None`` and is solved for. Faithful port of ``power.prop.test`` using the
    ported ``pnorm``/``qnorm`` — bit-exact to R.
    """
    if sum(v is None for v in (n, p1, p2, power, sig_level)) != 1:
        raise ValueError(
            "exactly one of 'n', 'p1', 'p2', 'power', and 'sig_level' must be None"
        )
    _assert_prob(sig_level, "sig_level")
    _assert_prob(power, "power")
    tside = {"one.sided": 1, "two.sided": 2}[alternative]

    def pbody(n_, p1_, p2_, sig_):
        qu = float(_dist.qnorm(sig_ / tside, lower_tail=False))
        d = abs(p1_ - p2_)
        if strict and tside == 2:
            pbar = (p1_ + p2_) / 2
            vbar = pbar * (1 - pbar)
            v1 = p1_ * (1 - p1_)
            v2 = p2_ * (1 - p2_)
            denom = math.sqrt(v1 + v2)
            return float(
                _dist.pnorm((math.sqrt(n_) * d - qu * math.sqrt(2 * vbar)) / denom)
            ) + float(
                _dist.pnorm(
                    (math.sqrt(n_) * d + qu * math.sqrt(2 * vbar)) / denom,
                    lower_tail=False,
                )
            )
        return float(
            _dist.pnorm(
                (
                    math.sqrt(n_) * d
                    - qu * math.sqrt((p1_ + p2_) * (1 - (p1_ + p2_) / 2))
                )
                / math.sqrt(p1_ * (1 - p1_) + p2_ * (1 - p2_))
            )
        )

    if power is None:
        power = pbody(n, p1, p2, sig_level)
    elif n is None:
        n = _uniroot_ext(
            lambda v: pbody(v, p1, p2, sig_level) - power, 1, 1e7, "upX", tol
        )
    elif p1 is None:
        p1 = _uniroot_ext(
            lambda v: pbody(n, v, p2, sig_level) - power, 0, p2, "yes", tol
        )
    elif p2 is None:
        p2 = _uniroot_ext(
            lambda v: pbody(n, p1, v, sig_level) - power, p1, 1, "yes", tol
        )
    else:  # sig_level is None
        sig_level = _uniroot_ext(
            lambda v: pbody(n, p1, p2, v) - power, 1e-10, 1 - 1e-10, "upX", tol
        )
    return PowerHTest(
        "Two-sample comparison of proportions power calculation",
        {
            "n": n,
            "p1": p1,
            "p2": p2,
            "sig.level": sig_level,
            "power": power,
            "alternative": alternative,
        },
        "n is number in *each* group",
    )


def power_anova_test(
    groups=None, n=None, between_var=None, within_var=None, sig_level=0.05, power=None
) -> PowerHTest:
    """R's ``power.anova.test`` — power of the balanced one-way ANOVA F-test.

    Exactly one of ``groups``, ``n``, ``between_var``, ``within_var``,
    ``power``, ``sig_level`` must be ``None`` and is solved for. Faithful port
    of ``power.anova.test`` using the ported noncentral-F ``pf``/``qf`` —
    bit-exact to R.
    """
    if (
        sum(v is None for v in (groups, n, between_var, within_var, power, sig_level))
        != 1
    ):
        raise ValueError(
            "exactly one of 'groups', 'n', 'between_var', "
            "'within_var', 'power', and 'sig_level' must be None"
        )
    if groups is not None and groups < 2:
        raise ValueError("number of groups must be at least 2")
    if n is not None and n < 2:
        raise ValueError("number of observations in each group must be >= 2")
    _assert_prob(sig_level, "sig_level")
    _assert_prob(power, "power")

    def pbody(groups_, n_, bv, wv, sig_):
        lam = (groups_ - 1) * n_ * (bv / wv)
        qf_ = float(_dist.qf(sig_, groups_ - 1, (n_ - 1) * groups_, lower_tail=False))
        return float(
            _dist.pf(qf_, groups_ - 1, (n_ - 1) * groups_, ncp=lam, lower_tail=False)
        )

    if power is None:
        power = pbody(groups, n, between_var, within_var, sig_level)
    elif groups is None:
        groups = _uniroot_ext(
            lambda v: pbody(v, n, between_var, within_var, sig_level) - power, 2, 1e2
        )
    elif n is None:
        n = _uniroot_ext(
            lambda v: pbody(groups, v, between_var, within_var, sig_level) - power,
            2,
            1e5,
        )
    elif within_var is None:
        within_var = _uniroot_ext(
            lambda v: pbody(groups, n, between_var, v, sig_level) - power,
            between_var * 1e-7,
            between_var * 1e7,
        )
    elif between_var is None:
        between_var = _uniroot_ext(
            lambda v: pbody(groups, n, v, within_var, sig_level) - power,
            within_var * 1e-7,
            within_var * 1e7,
        )
    else:  # sig_level is None
        sig_level = _uniroot_ext(
            lambda v: pbody(groups, n, between_var, within_var, v) - power,
            1e-10,
            1 - 1e-10,
        )
    return PowerHTest(
        "Balanced one-way analysis of variance power calculation",
        {
            "groups": groups,
            "n": n,
            "between.var": between_var,
            "within.var": within_var,
            "sig.level": sig_level,
            "power": power,
        },
        "n is number in each group",
    )


def aov(
    formula: str,
    data: pl.DataFrame,
    *,
    type: str | int = "II",
    singular_ok: bool | None = None,
) -> AnovaTable:
    """``car::Anova(lm(formula, data), type, singular.ok)``: Type II (or
    III) tests of each term of the linear model, as car 3.1-5's
    ``Anova.lm`` computes and prints them (:func:`hea.R.car.anova_lm`)."""
    from ..models.lm import lm

    return anova_lm(lm(formula, data), type=type, singular_ok=singular_ok)

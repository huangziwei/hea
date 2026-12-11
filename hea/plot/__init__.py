"""Polars/matplotlib port of R's base-graphics plotting calls used in
Faraway's ``Linear Models with R``.

Spec
----
- ``plot()`` is a single dispatch entry that mirrors R's S3 ``plot.*``
  family. It returns a matplotlib ``Axes`` (or array of ``Axes`` for
  multi-panel diagnostic) so callers chain annotations explicitly via
  ``ax=``. Statefulness via ``plt.gca()`` is intentionally avoided.
- Multi-panel layouts: either pre-allocate with
  ``fig, axes = plt.subplots(...)`` and pass ``axes[i, j]`` to each
  call, or use the scoped ``with par(mfrow=(r, c)):`` context manager
  (R's ``par()`` idiom, but bounded by ``with`` so state can't leak).
- ``col=`` reads a polars Enum (a factor) by its level numbers, as R
  indexes ``palette()`` with a factor's codes; ``pch=`` takes numbers,
  characters or NA, a factor being an error as in R.
- Formula evaluation routes through ``hea.formula.parse``. Both LHS
  and RHS may be expressions (``residuals(m) ~ fitted(m)``,
  ``log(NOx) ~ E``, ``tail(r,n-1) ~ head(r,n-1)``). The evaluator pulls
  column names from ``data=`` and free variables (model objects, etc.)
  from the caller's frame plus a default math/model env.
- Math axis labels: pass LaTeX strings directly
  (``xlab=r"$\\hat{\\epsilon}_i$"``); an ``r_expr()`` translator for R's
  ``expression()`` mini-language is not implemented.

Dispatch table
--------------
``plot(formula_str, data=df)``  : route on RHS dtype
    num ~ num, with multi-RHS                          → scatter (one panel per RHS term)
    num ~ factor                                       → boxplot grouped by factor
    factor ~ num                                       → spineplot (unimplemented)
    factor ~ factor                                    → mosaic (unimplemented)
``plot(x, y)``                  : two numeric vectors  → scatter
``plot(vec)``                   : single vector        → vec vs its index 1..n
``plot(lm_or_glm)``             : 4-panel diagnostic   → resid-fit / QQ / scale-loc / leverage

Not ported: ``matplot``, ``stripchart`` and ``image`` (no-op stubs, with
``pdf``/``dev_off``), ``spineplot``, ``mosaicplot`` and ``r_expr``.
"""

from .._rcolor import gray
from .annotate import abline, legend, lines, points, qqline, rug, segments
from .barplot import barplot
from .boxplot import boxplot
from .curve import curve
from .density import density
from .dispatch import plot
from .helpers import halfnorm, interaction_plot, pairs, qqnorm, termplot
from .hist import hist
from .par import par
from .stubs import dev_off, image, pdf, stripchart

__all__ = [
    "abline",
    "barplot",
    "boxplot",
    "curve",
    "density",
    "dev_off",
    "gray",
    "halfnorm",
    "hist",
    "image",
    "interaction_plot",
    "legend",
    "lines",
    "pairs",
    "par",
    "pdf",
    "plot",
    "points",
    "qqline",
    "qqnorm",
    "rug",
    "segments",
    "stripchart",
    "termplot",
]

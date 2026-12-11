"""Faraway-favorite single-purpose plotters: ``qqnorm``, ``halfnorm``,
``termplot``, ``pairs``, ``interaction_plot``.

Unlike the ``plot()`` dispatch, these are direct entry points (R doesn't
S3-dispatch through them either, except ``pairs`` which is reached as
``plot.data.frame``). They return an ``Axes`` (or array, for multi-term
``termplot`` and ``pairs``) so callers can chain ``qqline``/``points`` etc.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .._polars_compat import cat_pool
from ..R import nmath as _nmath
from ._util import draw_points, resolve_ax, to_value_series


def qqnorm(
    y,
    *,
    ylim=None,
    main: str = "Normal Q-Q Plot",
    xlab: str = "Theoretical Quantiles",
    ylab: str = "Sample Quantiles",
    plot_it: bool = True,
    datax: bool = False,
    ax=None,
    **kwargs,
):
    """stats' ``qqnorm.default``: ``qnorm(ppoints(n))`` of the ``n`` values
    of ``y`` that are not NA, each at its value's rank (``order(order(y))``),
    NA where ``y`` is; drawn by ``plot`` (``plot.default``, with the other
    arguments) against ``y`` over ``ylim`` (the range of ``y``), or with
    ``datax`` ``y`` on the x axis. Returns the axes, or without
    ``plot_it`` the coordinates ``{"x": ..., "y": ...}``."""
    from ..R.stats_summary import ppoints
    from .scatter import scatter

    yv = to_value_series(y, "qqnorm").cast(pl.Float64).fill_null(np.nan).to_numpy()
    ina = np.isnan(yv)
    obs = yv[~ina]
    n = len(obs)
    if n == 0:
        raise ValueError("y is empty or has only NAs")
    if plot_it and ylim is None:
        ylim = (float(np.min(obs)), float(np.max(obs)))
    rank = np.argsort(np.argsort(obs, kind="stable"), kind="stable")
    x = np.full(len(yv), np.nan)
    x[~ina] = _nmath.qnorm5_vec(ppoints(n))[rank]
    if not plot_it:
        return {"x": yv, "y": x} if datax else {"x": x, "y": yv}
    if datax:
        return scatter(
            yv, x, main=main, xlab=ylab, ylab=xlab, xlim=ylim, ax=ax, **kwargs
        )
    return scatter(x, yv, main=main, xlab=xlab, ylab=ylab, ylim=ylim, ax=ax, **kwargs)


def halfnorm(
    x,
    nlab: int = 2,
    labs=None,
    *,
    ax=None,
    ylab: str = "Sorted Data",
):
    """Half-normal Q-Q — port of ``faraway::halfnorm``.

    Plots ``sort(|x|)`` against the half-normal theoretical quantiles
    ``qnorm((n + 1:n) / (2n + 1))``. The ``nlab`` largest values are
    labeled with strings from ``labs`` (defaults to 0-based integer index,
    Python convention; R's ``halfnorm`` is 1-based). Used in the book to
    flag high-leverage points, large Cook's distances, or top absolute
    coefficients.

    The ``nlab`` parameter is positional (matches Faraway: ``halfnorm(cook, 3, labs=...)``).
    """
    ax = resolve_ax(ax)

    s = to_value_series(x, "halfnorm")
    abs_x = np.abs(s.cast(pl.Float64).to_numpy())
    n = len(abs_x)
    if labs is None:
        labels = [str(i) for i in range(n)]
    else:
        labels = [str(s) for s in labs]
    if len(labels) != n:
        raise ValueError(f"halfnorm(): labs has {len(labels)} entries but x has {n}")

    sort_idx = np.argsort(abs_x)
    sorted_vals = abs_x[sort_idx]
    sorted_labs = [labels[i] for i in sort_idx]
    ui = _nmath.qnorm5_vec((n + np.arange(1, n + 1)) / (2 * n + 1))

    nlab_eff = max(0, min(int(nlab), n))
    if nlab_eff < n:
        draw_points(ax, ui[: n - nlab_eff], sorted_vals[: n - nlab_eff])
    for i in range(n - nlab_eff, n):
        ax.annotate(
            sorted_labs[i],
            (ui[i], sorted_vals[i]),
            fontsize=8,
            color="black",
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.set_xlabel("Half-normal quantiles")
    ax.set_ylabel(ylab)
    if abs_x.size:
        ax.set_ylim(0, max(abs_x) * 1.05)
    return ax


def termplot(lmod, *, partial_resid: bool = False, terms=None, ax=None):
    """Per-term effect plot for a fitted ``lm``/``glm``.

    Each term is shown as ``b_j * (x_j - mean(x_j))`` — the centered
    contribution, matching R's ``predict(model, type="terms")`` convention.
    With ``partial_resid=True``, scatter overlays partial residuals
    ``e + b_j * (x_j - mean(x_j))``.

    ``terms`` selects a single term by 0-based int (Python convention;
    R's ``termplot`` is 1-based) or by name, or a list of either.
    ``None`` plots every numeric main-effect term.

    v1: numeric main-effect terms only — factor dummies (0/1 columns)
    error out, since they collapse a categorical to a single level
    indicator and need a different presentation.
    """
    if not (hasattr(lmod, "_bhat_arr") and hasattr(lmod, "feature_names")):
        raise TypeError("termplot(): expected an lm/glm fit object")

    feats = list(lmod.feature_names)
    if terms is None:
        idx_list = list(range(len(feats)))
    else:
        as_list = terms if isinstance(terms, (list, tuple)) else [terms]
        idx_list = []
        for t in as_list:
            if isinstance(t, (int, np.integer)):
                idx_list.append(int(t))
            elif isinstance(t, str):
                if t not in feats:
                    raise ValueError(f"termplot(): term {t!r} not in {feats}")
                idx_list.append(feats.index(t))
            else:
                raise TypeError(f"termplot(terms=): unexpected entry {t!r}")

    n_terms = len(idx_list)
    if n_terms == 0:
        raise ValueError("termplot(): no terms selected")

    if ax is None:
        if n_terms == 1:
            _, only = plt.subplots(figsize=(5, 4))
            axes = [only]
        else:
            fig, ax_arr = plt.subplots(1, n_terms, figsize=(4 * n_terms, 3))
            axes = list(np.atleast_1d(ax_arr).flatten())
            fig.tight_layout()
    else:
        if n_terms > 1:
            raise ValueError(
                "termplot(ax=): pass a single ax only when selecting one term"
            )
        axes = [ax]

    bhat = np.asarray(lmod._bhat_arr).ravel()
    column_names = list(lmod.column_names)
    residuals = np.asarray(lmod._residuals_arr).ravel()

    for k, idx in enumerate(idx_list):
        feature = feats[idx]
        col_idx = column_names.index(feature)
        b = float(bhat[col_idx])
        x_vals = lmod.X[feature].to_numpy().astype(float)

        uniq = np.unique(x_vals)
        if set(uniq.tolist()).issubset({0.0, 1.0}):
            raise ValueError(
                f"termplot(): term {feature!r} looks like a factor dummy "
                f"(values {uniq.tolist()}); v1 supports continuous terms only"
            )

        x_centered = x_vals - x_vals.mean()
        line_y = b * x_centered
        order = np.argsort(x_vals)
        a = axes[k]
        if partial_resid:
            draw_points(a, x_vals, residuals + b * x_centered)
        a.plot(x_vals[order], line_y[order], color="black")
        a.set_xlabel(feature)
        a.set_ylabel(f"Partial for {feature}")

    return axes[0] if n_terms == 1 else axes


def pairs(
    data,
    *,
    cols=None,
    diag: str = "label",
    labels=None,
    pch=None,
    cex: float | None = None,
    col=None,
    main: str | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Scatterplot matrix — port of R's ``graphics::pairs.data.frame``.

    All pairs of selected columns are plotted in an n×n grid. Cell at
    row i / column j shows ``cols[i]`` on the y-axis vs ``cols[j]`` on
    the x-axis (R's convention). The diagonal shows column names by
    default; ``diag="hist"`` draws each column's histogram on the breaks
    and counts of R's ``hist(x, plot = FALSE)`` (the ``panel.hist`` of
    R's ``?pairs``), ``diag="none"`` leaves the diagonal blank.

    Tick labels alternate around the perimeter — top row at odd-index
    columns, bottom row at even-index columns, left column at odd-index
    rows, right column at even-index rows (0-indexed). This is R's
    ``pairs.default`` behavior: every variable's scale appears exactly
    once, on whichever side keeps the matrix readable, and inner cells
    stay clean.

    Parameters
    ----------
    data : pl.DataFrame
    cols : list[str] | None
        Columns to include. Defaults to every numeric column in ``data``.
    diag : {"label", "hist", "none"}
    labels : list[str] | None
        Override displayed names on the diagonal — must match ``len(cols)``.
        Useful when the raw column name is too long or contains LaTeX.
    pch, cex, col
        Per-cell point styling, forwarded to ``draw_points``.
    main : str | None
        Figure-level title.
    figsize : (w, h) | None
        Matplotlib figure size in inches. Defaults to ``(2*n, 2*n)`` —
        scales with the number of columns so cells stay roughly square.

    Returns
    -------
    np.ndarray
        The 2-D grid of matplotlib ``Axes``.
    """
    if not isinstance(data, pl.DataFrame):
        raise TypeError(
            f"pairs(): expected a polars DataFrame, got {type(data).__name__}"
        )
    if diag not in ("label", "hist", "none"):
        raise ValueError(
            f"pairs(): diag= must be 'label', 'hist', or 'none', got {diag!r}"
        )

    if cols is None:
        cols = [c for c in data.columns if data[c].dtype.is_numeric()]
    else:
        cols = list(cols)

    n = len(cols)
    if n < 2:
        raise ValueError(f"pairs(): need at least 2 columns, got {n}")

    if labels is None:
        labels = list(cols)
    elif len(labels) != n:
        raise ValueError(
            f"pairs(): labels has {len(labels)} entries but {n} columns selected"
        )

    fig, axes = plt.subplots(n, n, figsize=figsize or (2 * n, 2 * n), squeeze=False)
    arrs = {c: data[c].cast(pl.Float64).to_numpy() for c in cols}

    def _padded(a, frac=0.04):
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
            return (lo - 1.0, hi + 1.0) if np.isfinite(lo) else (-1.0, 1.0)
        pad = frac * (hi - lo)
        return lo - pad, hi + pad

    ranges = {c: _padded(arrs[c]) for c in cols}

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            x_arr = arrs[cols[j]]
            y_arr = arrs[cols[i]]
            if i == j:
                if diag == "hist":
                    from .hist import hist_default

                    h, _ = hist_default(x_arr)
                    ax.bar(
                        h.breaks[:-1],
                        h.counts,
                        width=np.diff(h.breaks),
                        align="edge",
                        color="lightgray",
                        edgecolor="black",
                    )
                elif diag == "label":
                    ax.text(
                        0.5,
                        0.5,
                        labels[i],
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=12,
                    )
            else:
                draw_points(ax, x_arr, y_arr, pch=pch, cex=cex, col=col)

            ax.set_xlim(*ranges[cols[j]])
            if not (i == j and diag == "hist"):
                ax.set_ylim(*ranges[cols[i]])

            top_lab = i == 0 and j % 2 == 1
            bot_lab = i == n - 1 and j % 2 == 0
            left_lab = j == 0 and i % 2 == 1
            right_lab = j == n - 1 and i % 2 == 0
            if i == j and diag == "hist":
                left_lab = right_lab = False

            ax.tick_params(
                top=top_lab,
                bottom=bot_lab,
                left=left_lab,
                right=right_lab,
                labeltop=top_lab,
                labelbottom=bot_lab,
                labelleft=left_lab,
                labelright=right_lab,
            )

    if main is not None:
        fig.suptitle(main)
    fig.tight_layout()
    return axes


def _resolve_arg(arg, data, role: str) -> tuple[pl.Series, str]:
    """Accept a Series, ndarray, list, or column-name string + ``data=``."""
    if isinstance(arg, str):
        if data is None:
            raise ValueError(
                f"interaction_plot: {role}={arg!r} is a string but data= "
                "is None — pass either polars Series for each arg or strings "
                "with data=DataFrame"
            )
        return data[arg], arg
    if isinstance(arg, pl.Series):
        return arg, arg.name or role
    return pl.Series(role, arg), role


def _level_order(s: pl.Series) -> list:
    """Level order for grouping: Enum/Categorical use their cat order;
    everything else uses sorted unique."""
    if s.dtype in (pl.Enum, pl.Categorical):
        return list(cat_pool(s))
    return s.drop_nulls().unique().sort().to_list()


def interaction_plot(
    x_factor,
    trace_factor,
    response,
    *,
    data: pl.DataFrame | None = None,
    fun=None,
    type: str = "l",
    legend: bool = True,
    trace_label: str | None = None,
    fixed: bool = False,
    xlab: str | None = None,
    ylab: str | None = None,
    ylim=None,
    lty=None,
    col=1,
    pch=None,
    xtick: bool = False,
    main: str | None = None,
    ax=None,
    figsize: tuple[float, float] | None = None,
):
    """``interaction.plot`` (stats): ``fun`` (``mean``) of ``response`` in
    each (``x_factor`` level, ``trace_factor`` level) cell, as ``tapply``
    gives it, one ``matplot`` trace per ``trace_factor`` level against
    ``1:nr`` (an ordered ``x_factor``'s levels when all are numbers), in
    ``lty`` (``nc:1``), ``col`` (1) and ``pch`` (``c(1:9, 0, letters)``,
    characters) recycled over the traces.

    The x range is ``range(xvals)`` widened by ``0.2/nr`` of it on the left
    and on the right by ``0.2 + 0.02 nch`` (``nch`` the longest trace
    level) when there is a legend, else ``0.2/nr``; the x axis is labelled
    with the levels, ticks only with ``xtick``; ``ylim`` defaults to the
    cells' range. The legend's top-left corner is ``0.05`` of the x range
    right of the last level and ``0.1`` of the y range below the top, the
    trace label above it, its keys sorted by the last level's cells
    (decreasing) unless ``fixed``; it shows ``pch`` for ``type`` ``"p"``
    and ``"b"`` and ``lty`` for ``"l"`` and ``"b"``.

    Each of ``x_factor`` / ``trace_factor`` / ``response`` accepts a polars
    ``Series`` directly, or a string column name when ``data=`` is
    supplied.
    """
    from .._rsum import r_mean
    from ..R.formula_helpers import _series_is_ordered
    from ._util import plot_window, plot_xy
    from .annotate import legend as add_legend

    if type not in ("l", "p", "b", "o", "c"):
        raise ValueError("'arg' should be one of “l”, “p”, “b”, “o”, “c”")
    x_s, x_name = _resolve_arg(x_factor, data, "x_factor")
    t_s, t_name = _resolve_arg(trace_factor, data, "trace_factor")
    y_s, y_name = _resolve_arg(response, data, "response")
    fun_name = "mean" if fun is None else getattr(fun, "__name__", "fun")
    if fun is None:
        fun = r_mean

    x_levels = _level_order(x_s)
    t_levels = _level_order(t_s)
    nr, nc = len(x_levels), len(t_levels)
    xi = {v: i for i, v in enumerate(x_levels)}
    ti = {v: j for j, v in enumerate(t_levels)}
    groups: dict = {}
    for xv, tv, yv in zip(x_s.to_list(), t_s.to_list(), y_s.to_list()):
        if xv is None or tv is None:
            continue
        groups.setdefault((xi[xv], ti[tv]), []).append(np.nan if yv is None else yv)
    cells = np.full((nr, nc), np.nan)
    for (i, j), ys in groups.items():
        cells[i, j] = float(fun(np.asarray(ys, dtype=float)))

    xvals = np.arange(1.0, nr + 1.0)
    if _series_is_ordered(x_s):
        try:
            xnm = np.array([float(v) for v in x_levels])
        except ValueError:
            xnm = None
        if xnm is not None and not np.isnan(xnm).any():
            xvals = xnm
    xlabs = [str(v) for v in x_levels]
    ylabs = [str(v) for v in t_levels]
    nch = max((len(v) for v in ylabs), default=0)
    lo, hi = float(xvals.min()), float(xvals.max())
    d = hi - lo
    xleg = hi + 0.05 * d
    right = 0.2 + 0.02 * nch if legend else 0.2 / nr
    xlim = (lo + (-0.2 / nr) * d, hi + right * d)
    if ylim is None:
        fin = cells[np.isfinite(cells)]
        ylim = (float(fin.min()), float(fin.max()))
    ylim = tuple(float(v) for v in ylim)

    def as_list(v) -> list:
        return list(v) if isinstance(v, (list, tuple, np.ndarray, pl.Series)) else [v]

    ltys = list(range(nc, 0, -1)) if lty is None else as_list(lty)
    cols = as_list(col)
    if pch is None:
        pchs = [*"123456789", "0", *"abcdefghijklmnopqrstuvwxyz"]
    else:
        pchs = as_list(pch)

    ax = resolve_ax(ax, figsize=figsize)
    plot_window(ax, xlim, ylim)
    for j in range(nc):
        plot_xy(
            ax,
            xvals,
            cells[:, j],
            type=type,
            lty=ltys[j % len(ltys)],
            col=cols[j % len(cols)],
            pch=pchs[j % len(pchs)],
        )
    ax.set_xticks(xvals, labels=xlabs)
    if not xtick:
        ax.tick_params(axis="x", length=0)
    ax.set_xlabel(xlab if xlab is not None else x_name)
    ax.set_ylabel(ylab if ylab is not None else f"{fun_name} of  {y_name}")
    if main is not None:
        ax.set_title(main)
    if legend:
        yrng = ylim[1] - ylim[0]
        label = trace_label if trace_label is not None else t_name
        ax.text(xleg, ylim[1] - 0.05 * yrng, f"   {label}", ha="left", va="center")
        order = list(range(nc))
        if not fixed:
            last = cells[nr - 1]
            order = sorted(order, key=lambda j: (np.isnan(last[j]), -last[j]))
        add_legend(
            xleg,
            ylim[1] - 0.1 * yrng,
            legend=[ylabs[j] for j in order],
            col=[cols[j % len(cols)] for j in order],
            pch=[pchs[j] if j < len(pchs) else None for j in order]
            if type in ("p", "b")
            else None,
            lty=[ltys[j % len(ltys)] for j in order] if type in ("l", "b") else None,
            ax=ax,
            frameon=False,
        )
    return ax

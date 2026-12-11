"""``stat_density_ridges()`` — ggridges' ``StatDensityRidges`` (stats.R):
each group's ``density()`` over a grid shared by its panel.

Per panel (``setup_params``), unless given: the bandwidth, the mean of the
``bw.nrd0`` of every group with more than one value (with ggridges'
"Picking joint bandwidth" message), and the grid from 3 bandwidths below
the panel's smallest x to 3 above its largest. Each group of 3 or more
values (``compute_group``) gives the density's rows (``datatype``
``"ridgeline"``) with ``density`` and ``ndensity`` (over the group's
largest), then, as requested, a ``"vline"`` row at each quantile and a
``"point"`` row at each value, those at the density's height there; with
``calc_ecdf`` (or ``quantile_lines``) every row also carries the density's
integral up to its x (``ecdf``) and the quantile interval it falls in
(``quantile``, a factor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import polars as pl

from ..._rformat import r_as_character_double
from ..._rmessage import message
from ..._rquantile import r_quantile
from ..._rsum import r_cumsum, r_mean, r_sum
from ...R.kernel_density import bw_nrd0, density
from ...R.nmath import fprec
from ...R.vector import _seq_default_length_out, approxfun, findInterval
from .stat import Stat


@dataclass
class StatDensityRidges(Stat):
    required_aes: ClassVar[tuple[str, ...]] = ("x",)
    default_aes_after_stat: ClassVar[dict[str, str]] = {"height": "density"}
    dropped_aes: ClassVar[tuple[str, ...]] = ("weight",)
    bandwidth: float | None = None
    from_: float | None = None
    to: float | None = None
    jittered_points: bool = False
    quantile_lines: bool = False
    calc_ecdf: bool = False
    quantiles: Any = 4
    quantile_fun: Any = None
    n: int = 512

    def setup_params(self, data: pl.DataFrame, params: dict, panel_vars=()) -> dict:
        """``StatDensityRidges$setup_params``: each panel's bandwidth and
        grid ends (``calc_panel_params``), and the check that a vector of
        ``quantiles`` lies in [0, 1]."""
        params = dict(params)
        if "PANEL" in data.columns:
            panels = [
                (pid, sub)
                for (pid,), sub in data.sort("PANEL", maintain_order=True).group_by(
                    "PANEL", maintain_order=True
                )
            ]
        else:
            panels = [(None, data)]
        params["panel_params"] = {pid: self._panel_params(sub) for pid, sub in panels}
        q = np.atleast_1d(np.asarray(self.quantiles, dtype=float))
        if q.size > 1 and (np.nanmax(q) > 1 or np.nanmin(q) < 0):
            shown = ",".join(r_as_character_double(v) for v in q)
            raise ValueError(
                f"invalid quantiles used: c({shown}) must be within [0, 1] range"
            )
        return params

    def _panel_params(self, data: pl.DataFrame) -> tuple[float, float, float]:
        """``calc_panel_params``: ``(bandwidth, from, to)`` of one panel."""
        x = data["x"].cast(pl.Float64).to_numpy()
        bw = self.bandwidth
        if bw is None:
            if "group" in data.columns:
                g = data["group"].to_numpy()
                keep = ~np.isnan(x) & data["group"].is_not_null().to_numpy()
                xs = [x[keep][g[keep] == v] for v in np.unique(g[keep])]
            else:
                xs = [x[~np.isnan(x)]]
            bws = np.array([bw_nrd0(v) for v in xs if v.size > 1])
            bws = bws[~np.isnan(bws)]
            bw = r_mean(bws) if bws.size else math.nan
            message(f"Picking joint bandwidth of {r_as_character_double(fprec(bw, 3))}")
        fin = x[~np.isnan(x)]
        lo = self.from_ if self.from_ is not None else float(fin.min()) - 3 * bw
        hi = self.to if self.to is not None else float(fin.max()) + 3 * bw
        return float(bw), float(lo), float(hi)

    def compute_group(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        if len(data) < 3:
            return pl.DataFrame()
        calc_ecdf = bool(self.calc_ecdf) or bool(self.quantile_lines)
        panel = params.get("panel_params") or {
            None: self._panel_params(data),
        }
        bw, lo, hi = panel.get(params.get("PANEL"), next(iter(panel.values())))
        x = data["x"].cast(pl.Float64).to_numpy()
        weights = None
        if "weight" in data.columns:
            w = data["weight"].cast(pl.Float64).to_numpy()
            weights = w / r_sum(w)
        d = density(x, weights=weights, bw=bw, from_=lo, to=hi, na_rm=True, n=self.n)
        dx, dy = np.asarray(d.x, dtype=float), np.asarray(d.y, dtype=float)
        maxdens = float(np.nanmax(dy))
        densf = approxfun(dx, dy, rule=2)

        point_cols = [c for c in data.columns if "point_" in c]
        dummy: dict = {}
        jittered = None
        if self.jittered_points:
            at = densf(x)
            jittered = pl.DataFrame(
                {
                    "x": x,
                    "density": at,
                    "ndensity": at / maxdens,
                    "datatype": ["point"] * len(x),
                }
            )
            if point_cols:
                jittered = pl.concat(
                    [jittered, data.select(point_cols)], how="horizontal"
                )
                complete = data.select(point_cols).drop_nulls()
                dummy = (
                    complete.head(1).to_dicts()[0]
                    if len(complete)
                    else dict.fromkeys(point_cols)
                )

        qx = self._quantiles(x)
        quantile_rows = None
        if self.quantile_lines and qx.size > 0:
            qy = densf(qx)
            quantile_rows = pl.DataFrame(
                {
                    "x": qx,
                    "density": qy,
                    "ndensity": qy / maxdens,
                    "datatype": ["vline"] * qx.size,
                }
            )
            quantile_rows = _with_dummy(quantile_rows, dummy, point_cols, data)
        nondens = [f for f in (quantile_rows, jittered) if f is not None]
        nondens_df = pl.concat(nondens, how="vertical_relaxed") if nondens else None

        dens = pl.DataFrame({"x": dx, "density": dy, "ndensity": dy / maxdens})
        if calc_ecdf:
            m = dx.size
            ecdf = np.concatenate(
                [[0.0], r_cumsum(dy[: m - 1] * (dx[1:] - dx[: m - 1]))]
            )
            ecdf_fun = approxfun(dx, ecdf, rule=2)
            dens = dens.with_columns(ecdf=pl.Series(ecdf), quantile=_interval(dx, qx))
            if nondens_df is not None:
                nx = nondens_df["x"].to_numpy()
                nondens_df = nondens_df.with_columns(
                    ecdf=pl.Series(ecdf_fun(nx)), quantile=_interval(nx, qx)
                )
        dens = dens.with_columns(datatype=pl.lit("ridgeline"))
        if calc_ecdf:
            dens = dens.select(
                ["x", "density", "ndensity", "ecdf", "quantile", "datatype"]
            )
        dens = _with_dummy(dens, dummy, point_cols, data)
        out = (
            dens
            if nondens_df is None
            else pl.concat(
                [dens, nondens_df.select(dens.columns)], how="vertical_relaxed"
            )
        )
        if "quantile" in out.columns:
            q = out["quantile"]
            levels = [str(v) for v in sorted(q.drop_nulls().unique().to_list())]
            out = out.with_columns(quantile=q.cast(pl.Utf8).cast(pl.Enum(levels)))
        return out

    def _quantiles(self, x: np.ndarray) -> np.ndarray:
        """The quantiles at ``quantiles`` (a count ``k > 1``: the ``k - 1``
        inner ones of ``seq(0, 1, length.out = k + 1)``; 1: none; a vector
        of probabilities, those outside [0, 1] dropped), missing ones
        dropped (``na.omit``)."""
        q = np.atleast_1d(np.asarray(self.quantiles, dtype=float))
        if q.size == 1 and q[0] >= 1:
            if q[0] > 1:
                k = int(q[0])
                probs = _seq_default_length_out(0.0, 1.0, k + 1)[1:k]
            else:
                probs = np.array([np.nan])
        else:
            probs = np.where((q < 0) | (q > 1), np.nan, q)
        if self.quantile_fun is None:
            ok = ~np.isnan(probs)
            qx = np.full(probs.size, np.nan)
            qx[ok] = r_quantile(x, probs[ok], type=7)
        else:
            qx = np.asarray(self.quantile_fun(x, probs=probs), dtype=float)
        return qx[~np.isnan(qx)]


def _interval(v: np.ndarray, qx: np.ndarray) -> pl.Series:
    """``findInterval(v, qx, left.open = TRUE) + 1``."""
    idx = np.asarray(findInterval(v, qx, left_open=True), dtype=float) + 1
    return pl.Series(idx).fill_nan(None).cast(pl.Int64)


def _with_dummy(
    frame: pl.DataFrame, dummy: dict, cols: list[str], data
) -> pl.DataFrame:
    """``data.frame(frame, as.list(df_points_dummy))``: the first complete
    row of the ``point_`` columns on every row."""
    if not dummy:
        return frame
    return frame.with_columns(
        pl.lit(dummy[c], dtype=data[c].dtype).alias(c) for c in cols
    )


def stat_density_ridges(
    mapping=None,
    data=None,
    *,
    geom="density_ridges",
    position="identity",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    bandwidth=None,
    from_=None,
    to=None,
    jittered_points=False,
    quantile_lines=False,
    calc_ecdf=False,
    quantiles=4,
    quantile_fun=None,
    n=512,
    **kwargs,
):
    """ggridges' ``stat_density_ridges``: the layer of
    :class:`StatDensityRidges` with ``geom`` (``geom_density_ridges``'s by
    default). ``quantile_fun`` is called as ``quantile_fun(x, probs=...)``;
    ``None`` is R's ``quantile`` (type 7)."""
    from ..geoms.density_ridges import ridges_layer

    params = {
        "bandwidth": bandwidth,
        "from_": from_,
        "to": to,
        "calc_ecdf": calc_ecdf,
        "quantiles": quantiles,
        "jittered_points": jittered_points,
        "quantile_lines": quantile_lines,
        "quantile_fun": quantile_fun,
        "n": n,
        **kwargs,
    }
    return ridges_layer(
        geom,
        StatDensityRidges(),
        position,
        mapping=mapping,
        data=data,
        na_rm=na_rm,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        kwargs=params,
    )

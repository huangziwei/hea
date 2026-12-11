"""``annotate(geom, ...)`` — one-shot layer with constant aesthetics.

ggplot2's ``annotate`` produces a layer whose data is built from the
keyword arguments rather than from the plot's main data. Common cases:

::

    annotate("text", x=3, y=20, label="Outlier")
    annotate("rect", xmin=0, xmax=5, ymin=0, ymax=10, fill="red", alpha=0.2)
    annotate("segment", x=0, y=0, xend=10, yend=10)

Scalars are broadcast to a common length when an iterable is mixed in.
``inherit_aes`` is forced off (the layer doesn't pull from the plot
mapping); having none of the facet variables, the layer's data appears in
every facet panel (``map_facet_data``).
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl

from .aes import Aes
from .layer import Layer, validate_subclass
from .stats.identity import StatIdentity


def annotate(
    geom,
    x=None,
    y=None,
    xmin=None,
    xmax=None,
    ymin=None,
    ymax=None,
    xend=None,
    yend=None,
    *,
    na_rm=False,
    **kwargs,
):
    """ggplot2's ``annotate``: a layer of ``geom`` whose data are the given
    positions, recycled to the one length of all the given aesthetics, and
    whose other arguments (``label``, ``colour``, ...) are its parameters,
    set rather than mapped; without the plot's mapping, legend, stat or
    position adjustment."""
    import dataclasses
    import warnings

    from ._util import aes_size, to_series

    if isinstance(geom, str) and geom in ("abline", "hline", "vline"):
        warnings.warn(
            f'`geom` must not be "{geom}".\n'
            f"ℹ Please use `geom_{geom}()` directly instead.",
            UserWarning,
            stacklevel=2,
        )
    position = {
        k: v
        for k, v in (
            ("x", x),
            ("xmin", xmin),
            ("xmax", xmax),
            ("xend", xend),
            ("y", y),
            ("ymin", ymin),
            ("ymax", ymax),
            ("yend", yend),
        )
        if v is not None
    }
    lengths = {k: aes_size(v) for k, v in {**position, **kwargs}.items()}
    ns = list(dict.fromkeys(lengths.values()))
    if len(ns) > 1:
        ns = [n for n in ns if n != 1]
    if len(ns) > 1:
        bad = [f"{k} ({n})" for k, n in lengths.items() if n != 1]
        details = (
            " and ".join(bad)
            if len(bad) == 2
            else ", ".join(bad[:-1]) + f", and {bad[-1]}"
        )
        raise ValueError(f"Unequal parameter lengths: {details}")
    if not ns:
        raise ValueError(
            "`.size` must be a single number, not an empty integer vector."
        )
    n = ns[0]
    data = pl.DataFrame(
        {k: to_series(_recycled(v, n), n, name=k) for k, v in position.items()}
    )

    reject = [k for k in ("position", "stat") if k in kwargs]
    if reject:
        names = " or ".join(f"`{k}`" for k in reject)
        plural = "s" if len(reject) > 1 else ""
        warnings.warn(
            f"`annotate()` can't accept {names} argument{plural}.",
            UserWarning,
            stacklevel=2,
        )
        kwargs = {k: v for k, v in kwargs.items() if k not in reject}

    geom = validate_subclass(geom, "Geom")
    fields = (
        {f.name for f in dataclasses.fields(geom) if f.init}
        if dataclasses.is_dataclass(geom)
        else set()
    ) - {"default_aes", "required_aes"}
    ctor = {k: v for k, v in kwargs.items() if k in fields}
    params = {k: v for k, v in kwargs.items() if k not in fields}
    return Layer(
        geom=dataclasses.replace(geom, **ctor) if ctor else geom,
        stat=StatIdentity(),
        position=validate_subclass("identity", "Position"),
        mapping=Aes(**{k: k for k in data.columns}),
        data=data,
        geom_params=params,
        inherit_aes=False,
        show_legend=False,
        na_rm=na_rm,
        map_string_params=False,
    )


def _recycled(v, n: int) -> list:
    """An argument's values as a list of ``n``, a single value repeated."""
    values = [v] if isinstance(v, str) or not isinstance(v, Iterable) else list(v)
    return values * n if len(values) == 1 else values


from .geoms.geom import Geom


def ranges_annotation(ax, xmin, xmax, ymin, ymax, fun: str) -> dict:
    """ggplot2's ``ranges_annotation``: the bounds through the panel's
    scale transforms and the coord's transform (``squish_infinite`` at the
    panel's range; x and y swapped under coord_flip), each axis's
    ``range(na.rm = TRUE)``; only a Cartesian coord takes them."""
    import math

    import numpy as np

    if getattr(ax, "name", None) == "polar" or not getattr(
        ax, "_hea_coord_linear", True
    ):
        raise ValueError(f"`{fun}()` only works with `coord_cartesian()`.")
    scales = getattr(ax, "_hea_panel_scales", None) or {}
    ranges = getattr(ax, "_hea_panel_ranges", None) or {}
    out = {}
    for axis, pair in (("x", (xmin, xmax)), ("y", (ymin, ymax))):
        v = np.array([math.nan if b is None else float(b) for b in pair])
        sc = scales.get(axis)
        if sc is not None and hasattr(sc, "transform"):
            with np.errstate(all="ignore"):
                v = np.asarray(sc.transform.transform(v), dtype=float)
        lo, hi = ranges.get(axis, (-math.inf, math.inf))
        v = np.where(v == -math.inf, lo, np.where(v == math.inf, hi, v))
        out[axis] = (float(np.nanmin(v)), float(np.nanmax(v)))
    if getattr(ax, "_hea_coord_flipped", False):
        out = {"x": out["y"], "y": out["x"]}
    return out


class GeomCustomAnn(Geom):
    """ggplot2's ``GeomCustomAnn``: the user's matplotlib Artist (the grob)
    placed over the bounds' ``ranges_annotation`` in each panel, a copy
    per panel (matplotlib draws an Artist on one axes only); the data's
    missing values are kept (``handle_na``)."""

    def __init__(self, artist, xmin, xmax, ymin, ymax):
        super().__init__()
        self.artist = artist
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax

    def handle_na(self, data, na_rm):
        return data

    def draw_panel(self, data, ax) -> None:
        import copy as _copy

        r = ranges_annotation(
            ax, self.xmin, self.xmax, self.ymin, self.ymax, "annotation_custom"
        )
        (x0, x1), (y0, y1) = r["x"], r["y"]
        artist = _copy.copy(self.artist)
        if hasattr(artist, "set_extent"):
            artist.set_extent((x0, x1, y0, y1))
        elif hasattr(artist, "set_bounds"):
            artist.set_bounds(x0, y0, x1 - x0, y1 - y0)
        ax.add_artist(artist)


def dummy_data() -> pl.DataFrame:
    """ggplot2's ``dummy_data`` (utilities.R): one row, ``x`` missing."""
    return pl.DataFrame({"x": pl.Series([None], dtype=pl.Boolean)})


def annotation_custom(
    grob,
    *,
    xmin=-float("inf"),
    xmax=float("inf"),
    ymin=-float("inf"),
    ymax=float("inf"),
):
    """ggplot2's ``annotation_custom``: a matplotlib
    :class:`~matplotlib.artist.Artist` (often an
    :class:`~matplotlib.image.AxesImage` or a
    :class:`~matplotlib.patches.Patch`) over ``[xmin, xmax] × [ymin,
    ymax]`` in data coordinates, the whole panel by default; an infinite
    bound is the panel's edge."""
    geom = GeomCustomAnn(grob, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    return Layer(
        geom=geom,
        stat=StatIdentity(),
        position=validate_subclass("identity", "Position"),
        mapping=Aes(),
        data=dummy_data(),
        aes_params={},
        inherit_aes=False,
    )

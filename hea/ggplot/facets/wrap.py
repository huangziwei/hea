"""``facet_wrap()`` (facet-wrap.R): panels by one or more facets, wrapped
into a table.

The facets are a formula (``"~ cyl"``, ``"~ cyl + vs"``), an expression
(``"cyl"``, ``"cut(x, 3)"``) or a list of them (``["cyl", "vs"]``), each
named as R names it. ``scales`` frees the x and/or y scales of the panels;
``dir`` places the panels (``"h"``, ``"v"``, or a start corner and
direction such as ``"lt"``: left to right from the top).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from math import ceil, sqrt

import numpy as np
import polars as pl

from .._util import DEPRECATED, arg_match0, check_number_whole, user_stacklevel
from .facet import (
    Facet,
    check_facet_vars,
    combine_vars,
    compact_facets,
    layout_null,
    map_facet_data,
    plyr_id,
)
from .labeller import Labels, label_value, validate_labeller


def n2mfrow(n: int, asp: float = 1.0) -> tuple[int, int]:
    """grDevices' ``n2mfrow``: rows and columns for ``n`` plots."""
    n = int(n)
    if asp == 1 and n <= 12:
        if n <= 3:
            return (n, 1)
        if n <= 6:
            return ((n + 1) // 2, 2)
        return ((n + 2) // 3, 3)
    nrow = ceil(sqrt(n / asp))
    rc = (nrow, ceil(n / nrow))
    do = True
    while do and rc[0] * rc[1] > n:
        cand = (rc[0], rc[1] - 1)
        do = cand[0] * cand[1] >= n
        if do:
            rc = cand
        else:
            cand = (rc[0] - 1, rc[1])
            do = cand[0] * cand[1] >= n
            if do:
                rc = cand
    return rc


def wrap_dims(n: int, nrow=None, ncol=None) -> tuple[int, int]:
    """ggplot2's ``wrap_dims``: the table for ``n`` panels, ``n2mfrow``'s
    transposed when neither is given."""
    if ncol is None and nrow is None:
        rc = n2mfrow(n)
        nrow, ncol = rc[1], rc[0]
    elif ncol is None:
        ncol = ceil(n / nrow)
    elif nrow is None:
        nrow = ceil(n / ncol)
    if nrow * ncol < n:
        raise ValueError(
            f"Need {n} panel{'' if n == 1 else 's'}, but together `nrow` and "
            f"`ncol` only provide {nrow * ncol}.\n"
            "ℹ Please increase `ncol` and/or `nrow`."
        )
    return (int(nrow), int(ncol))


def wrap_layout(id_: np.ndarray, dims: tuple[int, int], dir: str) -> pl.DataFrame:
    """ggplot2's ``wrap_layout``: each panel's row and column from its
    number, filling from the corner ``dir`` names (``l``/``r`` and
    ``t``/``b``) along its first letter's direction."""
    dir = arg_match0(dir, ("lt", "tl", "lb", "bl", "rt", "tr", "rb", "br"), "dir")
    i = np.asarray(id_, dtype=np.int64) - 1
    nr, nc = dims
    row = {
        "lt": i // nc + 1,
        "rt": i // nc + 1,
        "tl": i % nr + 1,
        "tr": i % nr + 1,
        "lb": nr - i // nc,
        "rb": nr - i // nc,
        "bl": nr - i % nr,
        "br": nr - i % nr,
    }[dir]
    col = {
        "lt": i % nc + 1,
        "lb": i % nc + 1,
        "tl": i // nr + 1,
        "bl": i // nr + 1,
        "rt": nc - i % nc,
        "rb": nc - i % nc,
        "tr": nc - i // nr,
        "br": nc - i // nr,
    }[dir]
    return pl.DataFrame(
        {
            "PANEL": pl.Series(i + 1, dtype=pl.Int64),
            "ROW": pl.Series(row, dtype=pl.Int64),
            "COL": pl.Series(col, dtype=pl.Int64),
        }
    )


@dataclass
class FacetWrap(Facet):
    shrink: bool = True
    facets: dict = field(default_factory=dict)
    ncol: int | None = None
    nrow: int | None = None
    free: dict = field(default_factory=lambda: {"x": False, "y": False})
    space_free: dict = field(default_factory=lambda: {"x": False, "y": False})
    strip_position: str = "top"
    drop: bool = True
    labeller: object = label_value
    dir: str = "lt"
    draw_axes: dict = field(default_factory=lambda: {"x": False, "y": False})
    axis_labels: dict = field(default_factory=lambda: {"x": True, "y": True})

    def facet_vars(self) -> list[str]:
        return list(self.facets)

    def compute_layout(self, data: list, params: dict) -> pl.DataFrame:
        vars_ = self.facets
        if not vars_:
            return layout_null()
        check_facet_vars(*vars_)
        base = combine_vars(data, params.get("plot_env"), vars_, drop=self.drop)
        id_ = plyr_id(base)
        n = int(id_.max())
        dims = wrap_dims(n, self.nrow, self.ncol)
        layout = wrap_layout(id_, dims, self.dir)
        panels = pl.concat([layout, base], how="horizontal").sort("PANEL")
        return panels.with_columns(
            SCALE_X=pl.Series(
                np.arange(1, n + 1) if self.free["x"] else np.ones(n, int),
                dtype=pl.Int64,
            ),
            SCALE_Y=pl.Series(
                np.arange(1, n + 1) if self.free["y"] else np.ones(n, int),
                dtype=pl.Int64,
            ),
        )

    def map_data(
        self, data: pl.DataFrame, layout: pl.DataFrame, params: dict
    ) -> pl.DataFrame:
        return map_facet_data(data, layout, self.facets, params)

    def panel_labels(self, panel_row: dict, layout: pl.DataFrame) -> dict:
        """The panel's strips on ``strip.position``: the labeller's lines
        of the panel's facet values."""
        if not self.facets:
            return {}
        values = pl.DataFrame({v: layout[v] for v in self.facets})
        lines = self.labeller(Labels(values, facet="wrap", type="rows"))
        i = layout["PANEL"].to_list().index(panel_row["PANEL"])
        return {self.strip_position: [_shown(line[i]) for line in lines]}


def _shown(label) -> str:
    return "NA" if label is None else str(label)


def facet_wrap(
    facets,
    *,
    nrow=None,
    ncol=None,
    scales="fixed",
    space="fixed",
    shrink=True,
    labeller="label_value",
    as_table=True,
    switch=DEPRECATED,
    drop=True,
    dir="h",
    strip_position="top",
    axes="margins",
    axis_labels="all",
):
    """ggplot2's ``facet_wrap``: a panel per combination of ``facets``,
    wrapped into ``nrow`` × ``ncol``.

    ``facets`` is a formula (``"~ cyl + vs"``), an expression (``"cyl"``,
    ``"cut(x, 3)"``) or a list of them. ``scales``: ``"fixed"``,
    ``"free_x"``, ``"free_y"`` or ``"free"``. ``space``: ``"free_x"`` (one
    row) or ``"free_y"`` (one column) sizes the panels by their scales.
    ``labeller``: a labeller or its name (``"label_value"``,
    ``"label_both"``, ``"label_context"``). ``dir``: ``"h"``, ``"v"`` (by
    ``as_table``, from the top or the bottom), or two letters for the
    start corner and direction. ``strip_position``: ``"top"``,
    ``"bottom"``, ``"left"`` or ``"right"``. ``axes``/``axis_labels``:
    ``"margins"``, ``"all_x"``, ``"all_y"`` or ``"all"``, the interior
    axes and their labels drawn. ``shrink``: the position scales fit what
    the stats return (``True``) or keep the range of the data before them
    too. ``drop``: only the combinations the data has (``True``) or every
    combination of the facets' levels.
    """
    scales = arg_match0(
        "fixed" if scales is None else scales,
        ("fixed", "free_x", "free_y", "free"),
        'scales %||% "fixed"',
    )
    dir = arg_match0(
        dir, ("h", "v", "lt", "tl", "lb", "bl", "rt", "tr", "rb", "br"), "dir"
    )
    if len(dir) == 1:
        dir = {"h": "lt" if as_table else "lb", "v": "tl" if as_table else "tr"}[dir]
    free = {"x": scales in ("free_x", "free"), "y": scales in ("free_y", "free")}

    space = arg_match0(space, ("free_x", "free_y", "fixed"), "space")
    space_free = {"x": space == "free_x", "y": space == "free_y"}
    if space_free["x"]:
        if (1 if nrow is None else nrow) != 1 or ncol is not None:
            warnings.warn(
                'Cannot use `space = "free_x"` with custom `nrow` or `ncol`.',
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        ncol, nrow = None, 1
    if space_free["y"]:
        if (1 if ncol is None else ncol) != 1 or nrow is not None:
            warnings.warn(
                'Cannot use `space= "free_y"` with custom `nrow` or `ncol`.',
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        ncol, nrow = 1, None

    draw = arg_match0(axes, ("margins", "all_x", "all_y", "all"), "axes")
    draw_axes = {
        "x": free["x"] or draw in ("all_x", "all"),
        "y": free["y"] or draw in ("all_y", "all"),
    }
    lab = arg_match0(axis_labels, ("margins", "all_x", "all_y", "all"), "axis.labels")
    axis_labels = {
        "x": free["x"] or not draw_axes["x"] or lab in ("all_x", "all"),
        "y": free["y"] or not draw_axes["y"] or lab in ("all_y", "all"),
    }

    labeller = validate_labeller(labeller)
    facets = compact_facets(facets)

    if switch is not DEPRECATED and switch is not None:
        raise RuntimeError(
            "The `switch` argument of `facet_wrap()` was deprecated in ggplot2 "
            "2.2.0 and is now defunct.\nℹ Please use the `strip.position` "
            "argument instead."
        )
    strip_position = arg_match0(
        strip_position, ("top", "bottom", "left", "right"), "strip.position"
    )
    check_number_whole(ncol, "ncol", allow_null=True, min=1)
    check_number_whole(nrow, "nrow", allow_null=True, min=1)

    return FacetWrap(
        facets=facets,
        ncol=None if ncol is None else int(ncol),
        nrow=None if nrow is None else int(nrow),
        scales=scales,
        shrink=shrink,
        free=free,
        space_free=space_free,
        strip_position=strip_position,
        drop=drop,
        labeller=labeller,
        dir=dir,
        draw_axes=draw_axes,
        axis_labels=axis_labels,
    )

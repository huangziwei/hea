"""``facet_grid()`` (facet-grid-.R): a table of panels, the rows by some
facets and the columns by others.

The panels are every combination of the row facets' values with the column
facets' values; each row of the table shares the strip of its row values
(on the right, or the left with ``switch``) and each column that of its
column values (on top, or below). ``scales = "free_x"`` frees the x scale
per column, ``"free_y"`` the y scale per row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from .._util import DEPRECATED, arg_match0
from .facet import (
    Facet,
    _vars_spec,
    as_facets_list,
    check_facet_vars,
    combine_vars,
    compact_facets,
    df_grid,
    layout_null,
    map_facet_data,
    plyr_id,
    reshape_add_margins,
    ulevels,
)
from .labeller import Labels, label_value, validate_labeller


@dataclass
class FacetGrid(Facet):
    shrink: bool = True
    rows: dict = field(default_factory=dict)
    cols: dict = field(default_factory=dict)
    margins: object = False
    free: dict = field(default_factory=lambda: {"x": False, "y": False})
    space_free: dict = field(default_factory=lambda: {"x": False, "y": False})
    labeller: object = label_value
    as_table: bool = True
    switch: str | None = None
    drop: bool = True
    draw_axes: dict = field(default_factory=lambda: {"x": False, "y": False})
    axis_labels: dict = field(default_factory=lambda: {"x": True, "y": True})

    def facet_vars(self) -> list[str]:
        return list(self.rows) + list(self.cols)

    def share_axes(self) -> tuple:
        sharex = {"fixed": True, "free_y": True, "free_x": "col", "free": "col"}[
            self.scales
        ]
        sharey = {"fixed": True, "free_x": True, "free_y": "row", "free": "row"}[
            self.scales
        ]
        return (sharex, sharey)

    def compute_layout(self, data: list, params: dict) -> pl.DataFrame:
        rows, cols = self.rows, self.cols
        check_facet_vars(*rows, *cols)
        dups = [v for v in rows if v in cols]
        if dups:
            raise ValueError(
                "Faceting variables can only appear in `rows` or `cols`, not both.\n"
                "ℹ Duplicated variables: " + ", ".join(f'"{d}"' for d in dups)
            )
        env = params.get("plot_env")
        base_rows = combine_vars(data, env, rows, drop=self.drop)
        if not self.as_table:
            base_rows = base_rows.with_columns(
                [_rev_order(base_rows[c]) for c in base_rows.columns]
            )
        base_cols = combine_vars(data, env, cols, drop=self.drop)
        base = df_grid(base_rows, base_cols)
        if base is None or len(base) == 0:
            return layout_null()

        base = reshape_add_margins(base, [list(rows), list(cols)], self.margins)
        base = base.unique(maintain_order=True)

        panel = plyr_id(base)
        n = len(panel)
        row_ids = plyr_id(base.select(list(rows))) if rows else [1] * n
        col_ids = plyr_id(base.select(list(cols))) if cols else [1] * n
        panels = pl.concat(
            [
                pl.DataFrame(
                    {
                        "PANEL": pl.Series(panel, dtype=pl.Int64),
                        "ROW": pl.Series(row_ids, dtype=pl.Int64),
                        "COL": pl.Series(col_ids, dtype=pl.Int64),
                    }
                ),
                base,
            ],
            how="horizontal",
        ).sort("PANEL")
        return panels.with_columns(
            SCALE_X=pl.col("COL") if self.free["x"] else pl.lit(1, dtype=pl.Int64),
            SCALE_Y=pl.col("ROW") if self.free["y"] else pl.lit(1, dtype=pl.Int64),
        )

    def map_data(
        self, data: pl.DataFrame, layout: pl.DataFrame, params: dict
    ) -> pl.DataFrame:
        vars_ = {**self.rows, **self.cols}
        params = {
            **params,
            "rows": list(self.rows),
            "cols": list(self.cols),
            "margins": self.margins,
        }
        return map_facet_data(data, layout, vars_, params)

    def panel_labels(self, panel_row: dict, layout: pl.DataFrame) -> dict:
        """The panel's strips: its column values on the first row's panels
        (the last row's with ``switch`` ``"x"``/``"both"``), its row values
        on the last column's (the first's with ``"y"``/``"both"``)."""
        out: dict = {}
        switch_x = self.switch in ("both", "x")
        switch_y = self.switch in ("both", "y")
        n_row = int(layout["ROW"].max())
        n_col = int(layout["COL"].max())
        cols = [c for c in self.cols if c in layout.columns]
        if cols and panel_row["ROW"] == (n_row if switch_x else 1):
            out["bottom" if switch_x else "top"] = self._strip(
                layout, cols, "cols", "COL", panel_row["COL"]
            )
        rows = [r for r in self.rows if r in layout.columns]
        if rows and panel_row["COL"] == (1 if switch_y else n_col):
            out["left" if switch_y else "right"] = self._strip(
                layout, rows, "rows", "ROW", panel_row["ROW"]
            )
        return out

    def _strip(self, layout, names, kind, index, at) -> list[str]:
        """``format_strip_labels``: the labeller's lines of the unique
        values of ``names``, the one at ``index`` ``at``."""
        unique = layout.select([index, *names]).unique(
            subset=names, maintain_order=True
        )
        lines = self.labeller(Labels(unique.select(names), facet="grid", type=kind))
        i = unique[index].to_list().index(at)
        return ["NA" if line[i] is None else str(line[i]) for line in lines]


def _rev_order(s: pl.Series) -> pl.Series:
    """``factor(x, levels = rev(ulevels(x)))``."""
    levels = ulevels(s)
    labels = [_label(v) for v in levels.to_list() if v is not None][::-1]
    values = [None if v is None else _label(v) for v in s.to_list()]
    return pl.Series(s.name, values, dtype=pl.Enum(labels))


def _label(v) -> str:
    from ..._rformat import r_as_character_double

    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        return r_as_character_double(v)
    return str(v)


def grid_as_facets_list(rows, cols) -> dict:
    """ggplot2's ``grid_as_facets_list``: a formula's sides, or a list of up
    to two sets, as the rows and the columns; ``rows``/``cols`` given as
    ``vars()`` lists as they are."""
    is_rows_vars = rows is None or isinstance(rows, dict)
    if not is_rows_vars:
        if cols is not None:
            raise ValueError(
                "`rows` must be `NULL` or a `vars()` list if `cols` is a `vars()` list."
            )
        facets_list = as_facets_list(rows)
        if len(facets_list) > 2:
            raise ValueError(
                "A grid facet specification can't have more than two dimensions."
            )
        facets = [{}, {}]
        facets[: len(facets_list)] = facets_list
        return {"rows": facets[0], "cols": facets[1]}
    return {"rows": compact_facets(rows), "cols": compact_facets(cols)}


def facet_grid(
    formula=None,
    *,
    rows=None,
    cols=None,
    scales="fixed",
    space="fixed",
    shrink=True,
    labeller="label_value",
    as_table=True,
    switch=None,
    drop=True,
    margins=False,
    axes="margins",
    axis_labels="all",
    facets=DEPRECATED,
):
    """ggplot2's ``facet_grid``: a table of panels, rows by some facets and
    columns by others.

    ``formula`` (R's positional ``rows``): ``"rows ~ cols"`` (``.`` or
    nothing for a side without facets, ``+`` between facets), or a list of
    one or two facet expressions. ``rows``/``cols``: R's ``vars()``, a
    string of ``+``-separated facets or a list of expressions.
    ``scales``/``space``: ``"fixed"``, ``"free_x"``, ``"free_y"`` or
    ``"free"`` (``space`` sizes the panels by their scales). ``labeller``:
    a labeller or its name. ``as_table``: the row values' first at the top
    (``True``) or the bottom. ``switch``: ``"x"``, ``"y"`` or ``"both"``,
    the strips moved to the bottom and/or the left. ``margins``: ``True``
    or the facets to add ``"(all)"`` panels for. ``axes``/``axis_labels``:
    ``"margins"``, ``"all_x"``, ``"all_y"`` or ``"all"``. ``shrink``,
    ``drop``: as :func:`facet_wrap`.
    """
    if facets is not DEPRECATED:
        raise RuntimeError(
            "The `facets` argument of `facet_grid()` was deprecated in ggplot2 "
            "2.2.0 and is now defunct.\nℹ Please use the `rows` argument instead."
        )
    if formula is not None and rows is not None:
        raise TypeError("facet_grid() got multiple values for argument 'rows'")
    if formula is not None:
        rows = formula
    else:
        rows = None if rows is None else _vars_spec(rows)
    if isinstance(cols, bool):
        margins, cols = cols, None
    cols = None if cols is None else _vars_spec(cols)

    scales = arg_match0(
        "fixed" if scales is None else scales,
        ("fixed", "free_x", "free_y", "free"),
        'scales %||% "fixed"',
    )
    free = {"x": scales in ("free_x", "free"), "y": scales in ("free_y", "free")}
    space = arg_match0(
        "fixed" if space is None else space,
        ("fixed", "free_x", "free_y", "free"),
        'space %||% "fixed"',
    )
    space_free = {"x": space in ("free_x", "free"), "y": space in ("free_y", "free")}

    draw = arg_match0(axes, ("margins", "all_x", "all_y", "all"), "axes")
    draw_axes = {"x": draw in ("all_x", "all"), "y": draw in ("all_y", "all")}
    lab = arg_match0(axis_labels, ("margins", "all_x", "all_y", "all"), "axis.labels")
    axis_labels = {
        "x": not draw_axes["x"] or lab in ("all_x", "all"),
        "y": not draw_axes["y"] or lab in ("all_y", "all"),
    }
    if switch is not None:
        arg_match0(switch, ("both", "x", "y"), "switch")

    facets_list = grid_as_facets_list(rows, cols)
    labeller = validate_labeller(labeller)

    return FacetGrid(
        rows=facets_list["rows"],
        cols=facets_list["cols"],
        scales=scales,
        shrink=shrink,
        margins=margins,
        free=free,
        space_free=space_free,
        labeller=labeller,
        as_table=as_table,
        switch=switch,
        drop=drop,
        draw_axes=draw_axes,
        axis_labels=axis_labels,
    )

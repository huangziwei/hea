"""hea.tidy and hea.io: the DataFrame, its verbs and joins, its polars
surface, and the dataset loader."""

from __future__ import annotations

import datetime as _dt
from unittest import mock

import numpy as np
import polars as pl
import pytest

import hea
from hea import data
from hea.io import _dataset_index
from hea.R import factor
from hea.tidy import (
    DataFrame,
    GroupBy,
    LazyFrame,
    Series,
    between,
    closest,
    col,
    desc,
    drop,
    join_by,
    overlaps,
    tbl,
    within,
)

# ---------------------------------------------------------------------------
# Tests for ``hea.dataframe`` — the chapter-3 tidyverse verbs.
#
# Examples mirror ``dev/r4ds/data-transform.qmd`` so the test names tie
# back to the source they implement.


@pytest.fixture
def df():
    """Small frame with two groups, used in most tests."""
    return DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b"],
            "x": [1, 2, 3, 4, 5, 6],
            "y": [10, 20, 30, 40, 50, 60],
        }
    )


@pytest.fixture
def tied():
    """Frame with ties in ``x`` for slice_min/max with_ties tests."""
    return DataFrame({"g": ["a", "a", "a", "b"], "x": [1, 1, 2, 5]})


def test_is_pl_dataframe_subclass(df):
    """The whole point of subclassing: hea functions accepting ``pl.DataFrame``
    must accept our subclass without conversion."""
    assert isinstance(df, pl.DataFrame)
    assert isinstance(df, DataFrame)


def test_helpers_live_under_sub_namespaces():
    """hea has no polars/tidyverse names at top level — everything lives in
    a sub-module. Detailed namespace contract is in the polars-surface tests below;
    this is the smoke check that the imports we already made above resolve
    to the same objects."""
    assert hea.tidy.desc is desc
    assert hea.tidy.tbl is tbl
    assert hea.R.factor is factor


def test_data_returns_subclass():
    gala = hea.data("gala", package="faraway")
    assert isinstance(gala, DataFrame)
    assert isinstance(gala, pl.DataFrame)


def test_tbl_rewraps_plain_dataframe(df):
    plain = pl.DataFrame.with_columns(df, q=pl.col("x") + 100)
    rewrapped = tbl(plain)
    assert isinstance(rewrapped, DataFrame)
    assert tbl(rewrapped) is rewrapped


def test_methods_preserve_subclass(df):
    """Every tidyverse method must return our subclass so chains stay typed."""
    out = (
        df.filter(pl.col("x") > 1)
        .arrange("x")
        .distinct()
        .mutate(z=pl.col("x") * 2)
        .select("g", "z")
        .rename(group="g")
        .relocate("z")
    )
    assert isinstance(out, DataFrame)


def test_filter_passthrough(df):
    out = df.filter(pl.col("x") > 3)
    assert out["x"].to_list() == [4, 5, 6]


def test_arrange_ascending(df):
    out = df.arrange("y")
    assert out["y"].to_list() == [10, 20, 30, 40, 50, 60]


def test_arrange_desc(df):
    out = df.arrange(desc("x"))
    assert out["x"].to_list() == [6, 5, 4, 3, 2, 1]


def test_desc_negates_list():
    """``desc()`` on values mirrors dplyr's ``-xtfrm(x)`` — used in
    composable forms like ``min_rank(desc(x))``."""
    import numpy as np

    from hea.tidy import min_rank

    out = desc([1, 5, 5, 17, 22, None])
    assert isinstance(out, np.ndarray)
    assert np.array_equal(out[:5], np.array([-1.0, -5.0, -5.0, -17.0, -22.0]))
    assert np.isnan(out[5])
    ranks = min_rank(desc([1, 5, 5, 17, 22, None]))
    assert ranks[:5].tolist() == [4.0, 2.0, 2.0, 1.0, 0.0]
    assert np.isnan(ranks[5])


def test_desc_negates_series_and_expr():
    s = pl.Series([1, 5, 17, None])
    assert desc(s).to_list() == [-1, -5, -17, None]
    df = pl.DataFrame({"x": [1, 5, 17, None]})
    assert df.select(desc(pl.col("x")))["x"].to_list() == [-1, -5, -17, None]


def test_arrange_multi_with_desc(df):
    """Mix ascending and descending within one call."""
    out = df.arrange("g", desc("x"))
    assert out["g"].to_list() == ["a", "a", "a", "b", "b", "b"]
    assert out["x"].to_list() == [3, 2, 1, 6, 5, 4]


def test_arrange_puts_nulls_last():
    """dplyr semantics: NAs sort to the end regardless of direction."""
    df = DataFrame({"x": [3, None, 1, 2, None]})
    asc = df.arrange("x")
    assert asc["x"].to_list() == [1, 2, 3, None, None]
    dsc = df.arrange(desc("x"))
    assert dsc["x"].to_list() == [3, 2, 1, None, None]


def test_distinct_no_args_dedupes_full_row():
    df = DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    out = df.distinct()
    assert out.height == 2


def test_distinct_subset_drops_other_columns_by_default(df):
    """dplyr default: ``distinct(cols)`` returns just those columns."""
    out = df.distinct("g")
    assert out.columns == ["g"]
    assert out.height == 2


def test_distinct_subset_keep_all_true(df):
    """``keep_all=True`` mirrors dplyr's ``.keep_all = TRUE``."""
    out = df.distinct("g", keep_all=True)
    assert out.height == 2
    assert set(out.columns) == {"g", "x", "y"}


def test_mutate_kwargs_auto_alias(df):
    """The motivating ergonomics fix: kwarg name becomes the column name."""
    out = df.mutate(z=pl.col("x") + pl.col("y"))
    assert "z" in out.columns
    assert out["z"].to_list() == [11, 22, 33, 44, 55, 66]


def test_mutate_positional_passthrough(df):
    out = df.mutate(pl.col("x").alias("xx"))
    assert "xx" in out.columns


def test_mutate_before_after_mutually_exclusive(df):
    with pytest.raises(ValueError, match="_before= or _after="):
        df.mutate(z=pl.col("x"), _before="g", _after="x")


def test_mutate_before_places_new_column(df):
    out = df.mutate(z=pl.col("x") + 1, _before="g")
    assert out.columns == ["z", "g", "x", "y"]


def test_mutate_after_places_new_column(df):
    out = df.mutate(z=pl.col("x") + 1, _after="g")
    assert out.columns == ["g", "z", "x", "y"]


def test_mutate_before_position_int(df):
    """``_before=1`` matches dplyr's ``.before = 1`` (before the first column)."""
    out = df.mutate(z=pl.col("x") + 1, _before=1)
    assert out.columns == ["z", "g", "x", "y"]


def test_mutate_after_position_int(df):
    out = df.mutate(z=pl.col("x") + 1, _after=2)
    assert out.columns == ["g", "x", "z", "y"]


def test_mutate_position_out_of_range(df):
    with pytest.raises(ValueError, match="out of range"):
        df.mutate(z=pl.col("x"), _before=99)
    with pytest.raises(ValueError, match="out of range"):
        df.mutate(z=pl.col("x"), _before=0)  # dplyr is 1-indexed; 0 is invalid


def test_mutate_keep_none_drops_existing(df):
    out = df.mutate(z=pl.col("x") + 1, _keep="none")
    assert out.columns == ["z"]


def test_mutate_keep_used_keeps_referenced_only():
    """The r4ds example: keep originals referenced by new expressions
    plus the new columns. Self-references (gain_per_hour → gain) don't
    cause `gain` to be doubled — it's already a new column."""
    df = DataFrame(
        {
            "dep_delay": [1.0],
            "arr_delay": [2.0],
            "air_time": [60.0],
            "extra": [99],  # NOT referenced — should be dropped
        }
    )
    out = df.mutate(
        gain=pl.col("dep_delay") - pl.col("arr_delay"),
        hours=pl.col("air_time") / 60,
        gain_per_hour=pl.col("gain") / pl.col("hours"),
        _keep="used",
    )
    assert out.columns == [
        "dep_delay",
        "arr_delay",
        "air_time",  # referenced originals
        "gain",
        "hours",
        "gain_per_hour",  # new
    ]


def test_mutate_is_sequential():
    """Later expressions can refer to columns created earlier in the same call.
    Polars' ``with_columns`` is parallel; we chain so dplyr semantics hold."""
    df = DataFrame({"x": [1, 2, 3]})
    out = df.mutate(
        y=pl.col("x") * 2,
        z=pl.col("y") + 1,
    )
    assert out["z"].to_list() == [3, 5, 7]


def test_mutate_keep_unused_drops_referenced():
    """Inverse of `used`: drop the originals referenced; keep the rest."""
    df = DataFrame(
        {
            "dep_delay": [1.0],
            "arr_delay": [2.0],
            "air_time": [60.0],
            "extra": [99],
        }
    )
    out = df.mutate(
        gain=pl.col("dep_delay") - pl.col("arr_delay"),
        _keep="unused",
    )
    assert out.columns == ["air_time", "extra", "gain"]


def test_mutate_by_is_windowed(df):
    """``_by`` makes each expression compute within groups; row count preserved."""
    out = df.mutate(x_mean=pl.col("x").mean(), _by="g")
    assert out.height == df.height
    assert out.filter(pl.col("g") == "a")["x_mean"].unique().to_list() == [2.0]
    assert out.filter(pl.col("g") == "b")["x_mean"].unique().to_list() == [5.0]


def test_cols_between():
    """dplyr's ``year:day`` slice syntax via list helper."""
    d = DataFrame({"a": [1], "b": [2], "c": [3], "d": [4]})
    assert d.cols_between("a", "c") == ["a", "b", "c"]
    assert d.cols_between("c", "a") == ["a", "b", "c"]
    assert d.select(d.cols_between("a", "c")).columns == ["a", "b", "c"]
    assert d.select(pl.exclude(d.cols_between("a", "c"))).columns == ["d"]


def test_cols_between_missing_column():
    d = DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError, match="not in frame"):
        d.cols_between("a", "z")


def test_select_with_kwargs_renames(df):
    out = df.select("g", x_plus_one=pl.col("x") + 1)
    assert out.columns == ["g", "x_plus_one"]
    assert out["x_plus_one"].to_list() == [2, 3, 4, 5, 6, 7]


def test_select_kwarg_string_is_column_ref(df):
    """dplyr's ``select(tail_num = tailnum)``: bare-string RHS is a column ref."""
    out = df.select(group="g", val="x")
    assert out.columns == ["group", "val"]
    assert out["group"].to_list() == ["a", "a", "a", "b", "b", "b"]
    assert out["val"].to_list() == [1, 2, 3, 4, 5, 6]


def test_rename_kwargs_new_equals_old(df):
    out = df.rename(group="g")
    assert "group" in out.columns and "g" not in out.columns


def test_rename_dict_polars_style(df):
    out = df.rename({"g": "group"})
    assert "group" in out.columns and "g" not in out.columns


def test_rename_rejects_both_forms(df):
    with pytest.raises(ValueError, match="dict or kwargs"):
        df.rename({"g": "group"}, x="xx")


def test_relocate_default_moves_to_front(df):
    out = df.relocate("y")
    assert out.columns == ["y", "g", "x"]


def test_relocate_before(df):
    out = df.relocate("y", _before="x")
    assert out.columns == ["g", "y", "x"]


def test_relocate_after(df):
    out = df.relocate("y", _after="g")
    assert out.columns == ["g", "y", "x"]


def test_relocate_position_int(df):
    """Positional anchors apply to the columns *after* the moves are removed."""
    out = df.relocate("y", _before=1)
    assert out.columns == ["y", "g", "x"]
    out2 = df.relocate("y", _after=2)
    assert out2.columns == ["g", "x", "y"]


def test_relocate_accepts_list_from_cols_between():
    """``cols_between`` output is a list — relocate flattens it."""
    d = DataFrame({"a": [1], "b": [2], "c": [3], "d": [4]})
    out = d.relocate(d.cols_between("a", "b"), _after="d")
    assert out.columns == ["c", "d", "a", "b"]


def test_relocate_accepts_selector():
    """Polars selectors expand against the frame schema."""
    import polars.selectors as cs

    d = DataFrame({"arr_a": [1], "arr_b": [2], "dep_a": [3], "x": [4]})
    out = d.relocate(cs.starts_with("arr"), _before="x")
    assert out.columns == ["dep_a", "arr_a", "arr_b", "x"]


def test_relocate_preserves_frame_order_of_movers():
    """dplyr behavior: movers retain their original relative order."""
    d = DataFrame({"a": [1], "b": [2], "c": [3], "d": [4]})
    out = d.relocate("b", "a")
    assert out.columns == ["a", "b", "c", "d"]


def test_relocate_anchor_must_exist(df):
    with pytest.raises(ValueError):
        df.relocate("y", _before="nope")


def test_relocate_anchor_cannot_be_moving(df):
    with pytest.raises(ValueError):
        df.relocate("y", _before="y")


def test_group_by_returns_groupby(df):
    g = df.group_by("g")
    assert isinstance(g, GroupBy)
    assert g.groups == ["g"]


def test_group_by_summarize_named(df):
    """Reproduces the user's motivating example."""
    out = df.group_by("g").summarize(travel=pl.col("x").mean())
    assert out["g"].to_list() == ["a", "b"]
    assert out["travel"].to_list() == [2.0, 5.0]


def test_group_by_maintain_order_default():
    """tibble convention: group_by preserves first-seen order, not lex sort."""
    df = DataFrame({"g": ["b", "a", "b", "a"], "x": [1, 2, 3, 4]})
    out = df.group_by("g").summarize(n=pl.len())
    assert out["g"].to_list() == ["b", "a"]


def test_group_by_derived_kwarg_column():
    """dplyr's ``group_by(name = expr)`` — kwarg defines a new column to group on."""
    df = DataFrame({"sched_dep_time": [515, 540, 600, 700, 715, 800]})
    out = (
        df.group_by(hour=pl.col("sched_dep_time") // 100)
        .summarize(n=pl.len())
        .arrange("hour")
    )
    assert out["hour"].to_list() == [5, 6, 7, 8]
    assert out["n"].to_list() == [2, 1, 2, 1]


def test_group_by_mixed_positional_and_derived():
    """Positional col plus kwarg-derived col are both grouping keys."""
    df = DataFrame(
        {
            "g": ["a", "a", "a", "b"],
            "x": [10, 12, 25, 11],
        }
    )
    out = (
        df.group_by("g", bucket=pl.col("x") // 10)
        .summarize(n=pl.len())
        .arrange("g", "bucket")
    )
    assert out["g"].to_list() == ["a", "a", "b"]
    assert out["bucket"].to_list() == [1, 2, 1]
    assert out["n"].to_list() == [2, 1, 1]


def test_group_by_maintain_order_option_still_works():
    """Backwards compat: bare ``maintain_order=`` is treated as a polars option,
    not a derived column."""
    df = DataFrame({"g": ["b", "a", "b", "a"], "x": [1, 2, 3, 4]})
    out = df.group_by("g", maintain_order=False).summarize(n=pl.len())
    assert set(out.columns) == {"g", "n"}
    assert sorted(out["g"].to_list()) == ["a", "b"]


def test_group_by_underscore_maintain_order_escape_hatch():
    """``_maintain_order=`` frees the ``maintain_order`` name for a derived col."""
    df = DataFrame({"x": [1, 2, 3, 4]})
    out = (
        df.group_by(maintain_order=pl.col("x") % 2, _maintain_order=True)
        .summarize(n=pl.len())
        .arrange("maintain_order")
    )
    assert out.columns == ["maintain_order", "n"]
    assert out["maintain_order"].to_list() == [0, 1]
    assert out["n"].to_list() == [2, 2]


def test_group_by_no_args_raises():
    df = DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError, match="at least one column"):
        df.group_by()


def test_summarize_no_group_collapses_to_one_row(df):
    out = df.summarize(total=pl.col("x").sum())
    assert out.height == 1
    assert out["total"].item() == 21


def test_summarize_by_kwarg(df):
    """The dplyr 1.1 ``.by =`` per-call grouping form."""
    out = df.summarize(mean_x=pl.col("x").mean(), _by="g")
    assert sorted(out["g"].to_list()) == ["a", "b"]


def test_summarise_british_alias(df):
    out = df.summarise(s=pl.col("x").sum())
    assert out["s"].item() == 21


def test_summarize_groups_drop_returns_dataframe(df):
    """``_groups="drop"`` (the default) returns an ungrouped DataFrame.
    Also guards the regression where _groups='drop' silently became a
    literal column via the bare-scalar branch of _kwargs_to_exprs."""
    out = df.group_by("g").summarize(m=pl.col("x").mean(), _groups="drop")
    assert isinstance(out, DataFrame) and not isinstance(out, GroupBy)
    assert "_groups" not in out.columns
    assert set(out.columns) == {"g", "m"}


def test_summarize_groups_keep_returns_grouped_for_chaining():
    """``_groups="keep"`` returns a GroupBy on all original group vars so
    downstream verbs see the same grouping. Verified by computing a
    per-group derived column after summarize."""
    d = DataFrame(
        {"g": ["a", "a", "b", "b", "c"], "h": [1, 2, 1, 2, 1], "x": [1, 2, 3, 4, 5]}
    )
    out = d.group_by("g", "h").summarize(m=pl.col("x").mean(), _groups="keep")
    assert isinstance(out, GroupBy)
    assert out._by == ["g", "h"]


def test_summarize_groups_drop_last_drops_one_level():
    """``_groups="drop_last"`` keeps n-1 group vars. With a single group
    var, collapses to ungrouped (matches dplyr)."""
    d = DataFrame(
        {"g": ["a", "a", "b", "b", "c"], "h": [1, 2, 1, 2, 1], "x": [1, 2, 3, 4, 5]}
    )
    out = d.group_by("g", "h").summarize(m=pl.col("x").mean(), _groups="drop_last")
    assert isinstance(out, GroupBy)
    assert out._by == ["g"]
    follow = out.mutate(g_sum=pl.col("m").sum()).sort("g", "h")
    assert follow["g_sum"].to_list() == [3.0, 3.0, 7.0, 7.0, 5.0]
    out1 = d.group_by("g").summarize(m=pl.col("x").mean(), _groups="drop_last")
    assert isinstance(out1, DataFrame) and not isinstance(out1, GroupBy)


def test_summarize_groups_rowwise_groups_each_row():
    """``_groups="rowwise"`` produces a GroupBy where each output row is
    its own group (operationally equivalent to grouping by all original
    by-cols after summarize, since each row is already unique in those)."""
    d = DataFrame(
        {"g": ["a", "a", "b", "b", "c"], "h": [1, 2, 1, 2, 1], "x": [1, 2, 3, 4, 5]}
    )
    out = d.group_by("g", "h").summarize(m=pl.col("x").mean(), _groups="rowwise")
    assert isinstance(out, GroupBy)
    assert out._by == ["g", "h"]


def test_summarize_groups_invalid_raises(df):
    """Typo or unknown value → ValueError listing the valid options."""
    with pytest.raises(ValueError, match="expected one of"):
        df.group_by("g").summarize(m=pl.col("x").mean(), _groups="nope")


def test_summarize_groups_without_groups_only_drop_allowed(df):
    """``DataFrame.summarize`` with no _by and no prior group_by has no
    groups to preserve — only 'drop' (and 'drop_last' which collapses)
    are sensible."""
    with pytest.raises(ValueError, match="no groups to preserve"):
        df.summarize(m=pl.col("x").mean(), _groups="keep")
    with pytest.raises(ValueError, match="no groups to preserve"):
        df.summarize(m=pl.col("x").mean(), _groups="rowwise")
    out = df.summarize(m=pl.col("x").mean(), _by="g", _groups="keep")
    assert isinstance(out, GroupBy) and out._by == ["g"]


def test_count_with_columns(df):
    out = df.count("g")
    assert out["g"].to_list() == ["a", "b"]
    assert out["n"].to_list() == [3, 3]


def test_count_no_columns_returns_total(df):
    out = df.count()
    assert out.height == 1 and out["n"].item() == 6


def test_count_sort_descending():
    df = DataFrame({"g": ["a", "b", "b", "b", "c", "c"]})
    out = df.count("g", sort=True)
    assert out["g"].to_list() == ["b", "c", "a"]


def test_count_custom_name(df):
    out = df.count("g", name="freq")
    assert "freq" in out.columns


def test_groupby_count(df):
    out = df.group_by("g").count()
    assert out["n"].to_list() == [3, 3]


def test_groupby_mutate_is_windowed(df):
    """Exercise 6f: ``group_by(g) |> mutate(...)`` is windowed, not collapsing."""
    out = df.group_by("g").mutate(mean_x=pl.col("x").mean())
    assert out.height == df.height
    assert out.filter(pl.col("g") == "a")["mean_x"].unique().to_list() == [2.0]


def test_ungroup_returns_underlying(df):
    g = df.group_by("g")
    assert g.ungroup() is df


def test_ungroup_on_dataframe_is_noop(df):
    """Symmetric API: ungroup on a flat frame is a no-op."""
    assert df.ungroup() is df


def test_slice_head(df):
    out = df.slice_head(2)
    assert out.height == 2


def test_slice_tail(df):
    out = df.slice_tail(1)
    assert out["x"].to_list() == [6]


def test_slice_min_with_ties_keeps_all(tied):
    out = tied.slice_min("x", n=1)
    assert out.height == 2


def test_slice_min_no_ties(tied):
    out = tied.slice_min("x", n=1, with_ties=False)
    assert out.height == 1


def test_slice_max_with_ties(df):
    out = df.slice_max("y", n=1)
    assert out["y"].to_list() == [60]


def test_groupby_slice_min(df):
    out = df.group_by("g").slice_min("x", n=1)
    assert sorted(zip(out["g"].to_list(), out["x"].to_list())) == [("a", 1), ("b", 4)]


def test_groupby_slice_max(df):
    out = df.group_by("g").slice_max("y", n=1)
    assert sorted(zip(out["g"].to_list(), out["y"].to_list())) == [("a", 30), ("b", 60)]


def test_groupby_slice_max_keeps_all_null_group():
    """dplyr parity: a group with only null values still yields ``n`` rows."""
    df = DataFrame(
        {
            "g": ["a", "a", "a", "b"],
            "x": [3, 1, 2, None],  # b has only a null
        }
    )
    out = df.group_by("g").slice_max("x", n=1)
    assert out.height == 2
    b_row = out.filter(pl.col("g") == "b")
    assert b_row.height == 1
    assert b_row["x"].item() is None


def test_slice_max_keeps_all_null_when_only_rows():
    """Same fix applies to the ungrouped slice_max."""
    df = DataFrame({"x": [None, None]})
    assert df.slice_max("x", n=1).height == 2  # both NAs tied at the cutoff
    assert df.slice_max("x", n=1, with_ties=False).height == 1


def test_groupby_slice_max_n_gt_1(df):
    out = df.group_by("g").slice_max("y", n=2)
    assert out.height == 4


def test_slice_polars_contiguous_preserved(df):
    """Scalar args keep polars' ``slice(offset, length)`` — superset holds."""
    assert df.slice(0, 2)["x"].to_list() == [1, 2]
    assert df.slice(2)["x"].to_list() == [3, 4, 5, 6]  # offset → end
    assert df.slice(-2)["x"].to_list() == [5, 6]  # negative offset = last 2
    assert isinstance(df.slice(0, 2), DataFrame)


def test_slice_positional_select(df):
    """List arg = dplyr positional slice, 0-based. ``[0, 2, 4]`` picks the
    rows R's 1-based ``slice(c(1, 3, 5))`` would (x = 1, 3, 5)."""
    assert df.slice([0, 2, 4])["x"].to_list() == [1, 3, 5]
    assert isinstance(df.slice([0, 2, 4]), DataFrame)


def test_slice_positional_from_end(df):
    assert df.slice([-1])["x"].to_list() == [6]
    assert df.slice([-1, -2])["x"].to_list() == [6, 5]


def test_slice_positional_oob_dropped(df):
    """Out-of-range positions are silently skipped (dplyr-faithful)."""
    assert df.slice([100, 0])["x"].to_list() == [1]
    assert df.slice([100, -100]).height == 0  # all OOB → empty
    assert df.slice([]).height == 0


def test_slice_positional_keeps_dups_and_order(df):
    assert df.slice([2, 2, 0])["x"].to_list() == [3, 3, 1]


def test_slice_positional_accepts_range_and_series(df):
    assert df.slice(range(2))["x"].to_list() == [1, 2]
    assert df.slice(pl.Series([1, 3]))["x"].to_list() == [2, 4]
    assert df.slice(np.array([0, 4]))["x"].to_list() == [1, 5]


def test_slice_positional_rejects_length(df):
    with pytest.raises(TypeError):
        df.slice([1, 3], 2)


def test_groupby_slice_positional(df):
    """Per-group positional slice. Group a = x[1,2,3], group b = x[4,5,6]."""
    assert sorted(df.group_by("g").slice([0]).ungroup()["x"].to_list()) == [1, 4]
    assert sorted(df.group_by("g").slice(0).ungroup()["x"].to_list()) == [1, 4]
    assert sorted(df.group_by("g").slice([1]).ungroup()["x"].to_list()) == [2, 5]
    assert sorted(df.group_by("g").slice([0, -1]).ungroup()["x"].to_list()) == [
        1,
        3,
        4,
        6,
    ]
    assert df.group_by("g").slice([5]).ungroup().height == 0


def test_groupby_slice_preserves_grouping(df):
    """Grouped slice returns a GroupBy that still carries its keys."""
    g = df.group_by("g").slice([0, 1])
    assert isinstance(g, GroupBy)
    assert g._by == ["g"]
    assert g.slice([0]).ungroup().sort("g")["x"].to_list() == [1, 4]


def test_slice_drop_marker(df):
    """drop([...]) keeps the complement — hea's spelling of slice(df, -c(1,2))."""
    assert df.slice(drop([0, 1]))["x"].to_list() == [3, 4, 5, 6]
    assert df.slice(drop(0))["x"].to_list() == [2, 3, 4, 5, 6]  # scalar position
    assert isinstance(df.slice(drop([0, 1])), DataFrame)


def test_slice_drop_from_end_and_oob(df):
    assert df.slice(drop([-1]))["x"].to_list() == [1, 2, 3, 4, 5]  # drop last row
    assert df.slice(drop([100])).height == 6  # OOB → no-op
    assert df.slice(drop([])).height == 6


def test_slice_drop_rejects_length(df):
    with pytest.raises(TypeError):
        df.slice(drop([0]), 2)


def test_slice_keep_drop_are_complementary(df):
    """slice([P]) keeps and slice(drop([P])) drops the same positions."""
    kept = df.slice([0, 2, 4])["x"].to_list()
    dropped = df.slice(drop([0, 2, 4]))["x"].to_list()
    assert kept == [1, 3, 5]
    assert dropped == [2, 4, 6]
    assert sorted(kept + dropped) == df["x"].to_list()


def test_groupby_slice_drop(df):
    """Per-group drop. Group a = x[1,2,3], group b = x[4,5,6]."""
    assert sorted(df.group_by("g").slice(drop([0])).ungroup()["x"].to_list()) == [
        2,
        3,
        5,
        6,
    ]
    assert sorted(df.group_by("g").slice(drop([-1])).ungroup()["x"].to_list()) == [
        1,
        2,
        4,
        5,
    ]


def test_groupby_slice_head_per_group(df):
    out = df.group_by("g").slice_head(1)
    assert out["g"].to_list() == ["a", "b"]


def test_slice_sample_n(df):
    out = df.slice_sample(n=3, seed=0)
    assert out.height == 3


def test_slice_sample_prop(df):
    out = df.slice_sample(prop=0.5, seed=0)
    assert out.height == 3


def test_slice_sample_requires_one_of_n_prop(df):
    with pytest.raises(ValueError):
        df.slice_sample()
    with pytest.raises(ValueError):
        df.slice_sample(n=1, prop=0.1)


def test_groupby_slice_sample(df):
    out = df.group_by("g").slice_sample(n=2, seed=0)
    assert out.height == 4
    assert sorted(out["g"].unique().to_list()) == ["a", "b"]


def test_pivot_longer_basic():
    """Smallest example from the chapter: bp1/bp2 columns → long."""
    d = DataFrame(
        {"id": ["A", "B", "C"], "bp1": [100, 140, 120], "bp2": [120, 115, 125]}
    )
    out = d.pivot_longer(
        ["bp1", "bp2"],
        names_to="measurement",
        values_to="value",
    )
    assert out.shape == (6, 3)
    assert out.columns == ["id", "measurement", "value"]
    assert out["id"].to_list() == ["A", "A", "B", "B", "C", "C"]
    assert out["measurement"].to_list() == ["bp1", "bp2", "bp1", "bp2", "bp1", "bp2"]


def test_pivot_longer_billboard_row_order():
    """dplyr orders pivoted rows so all weeks for one song come first."""
    billboard = hea.data("billboard", package="tidyr")
    out = (
        billboard.pivot_longer(
            pl.selectors.starts_with("wk"),
            names_to="week",
            values_to="rank",
        ).slice_head(76)  # all weeks of the first song
    )
    assert out["artist"].n_unique() == 1
    assert out["week"].to_list()[:3] == ["wk1", "wk2", "wk3"]


def test_pivot_longer_billboard():
    """The chapter's billboard example end-to-end."""
    billboard = hea.data("billboard", package="tidyr")
    long = billboard.pivot_longer(
        pl.selectors.starts_with("wk"),
        names_to="week",
        values_to="rank",
        values_drop_na=True,
    )
    assert "week" in long.columns and "rank" in long.columns
    assert long["rank"].null_count() == 0
    assert long.height < 24092
    assert long.height > 1000


def test_pivot_longer_names_prefix():
    """``names_prefix`` strips a regex prefix from each name before assignment."""
    d = DataFrame({"id": [1], "wk1": [10], "wk2": [20], "wk3": [30]})
    out = d.pivot_longer(
        pl.selectors.starts_with("wk"),
        names_to="week",
        values_to="rank",
        names_prefix="wk",
    )
    assert out["week"].to_list() == ["1", "2", "3"]


def test_pivot_longer_names_sep_multi():
    """The who2 case: multi-piece name split into multiple new columns."""
    d = DataFrame(
        {
            "country": ["X", "X"],
            "year": [2000, 2001],
            "sp_m_014": [1, 5],
            "sp_f_014": [2, 6],
            "ep_m_014": [3, 7],
            "ep_f_014": [4, 8],
        }
    )
    out = d.pivot_longer(
        pl.exclude(["country", "year"]),
        names_to=["diagnosis", "gender", "age"],
        names_sep="_",
        values_to="count",
    )
    assert out.height == 8
    assert {"diagnosis", "gender", "age", "count"}.issubset(out.columns)
    assert sorted(out["diagnosis"].unique().to_list()) == ["ep", "sp"]
    assert sorted(out["gender"].unique().to_list()) == ["f", "m"]


def test_pivot_longer_names_pattern():
    """``names_pattern`` regex extracts groups into the listed names."""
    d = DataFrame({"id": [1, 2], "a_2020": [10, 30], "a_2021": [20, 40]})
    out = d.pivot_longer(
        pl.exclude("id"),
        names_to=["letter", "year"],
        names_pattern=r"([a-z]+)_(\d+)",
        values_to="value",
    )
    assert out.height == 4
    assert sorted(out["year"].unique().to_list()) == ["2020", "2021"]
    assert out["letter"].unique().to_list() == ["a"]


def test_pivot_longer_dot_value_sentinel():
    """The household example: ``.value`` makes name-pieces into output columns."""
    d = DataFrame(
        {
            "family": [1, 2],
            "name_child1": ["A", "C"],
            "name_child2": ["B", None],
            "dob_child1": ["2000", "2001"],
            "dob_child2": ["2010", None],
        }
    )
    out = d.pivot_longer(
        pl.exclude("family"),
        names_to=[".value", "child"],
        names_sep="_",
        values_drop_na=True,
    )
    assert set(out.columns) == {"family", "child", "name", "dob"}
    fam2 = out.filter(pl.col("family") == 2)
    assert fam2.height == 1
    assert fam2["child"].item() == "child1"


def test_pivot_longer_rejects_both_sep_and_pattern():
    d = DataFrame({"id": [1], "a_1": [10]})
    with pytest.raises(ValueError, match="names_sep or names_pattern"):
        d.pivot_longer(
            ["a_1"],
            names_to=["x", "y"],
            names_sep="_",
            names_pattern=r"(\w+)_(\d+)",
        )


def test_pivot_longer_requires_split_when_multi():
    d = DataFrame({"id": [1], "a_1": [10]})
    with pytest.raises(ValueError, match="names_sep= or names_pattern="):
        d.pivot_longer(["a_1"], names_to=["x", "y"])


def test_pivot_wider_basic():
    """Inverse of pivot_longer for the same bp dataset."""
    long = DataFrame(
        {
            "id": ["A", "B", "B", "A", "A"],
            "measurement": ["bp1", "bp1", "bp2", "bp2", "bp3"],
            "value": [100, 140, 115, 120, 105],
        }
    )
    wide = long.pivot_wider(names_from="measurement", values_from="value")
    assert wide.height == 2
    assert {"id", "bp1", "bp2", "bp3"}.issubset(wide.columns)


def test_pivot_wider_id_cols_selector():
    """``id_cols`` accepts a selector — the cms example pattern."""
    d = DataFrame(
        {
            "org_id": [1, 1, 2, 2],
            "org_name": ["a", "a", "b", "b"],
            "metric": ["x", "y", "x", "y"],
            "score": [10, 20, 30, 40],
        }
    )
    out = d.pivot_wider(
        id_cols=pl.selectors.starts_with("org"),
        names_from="metric",
        values_from="score",
    )
    assert out.height == 2
    assert set(out.columns) == {"org_id", "org_name", "x", "y"}


def test_pivot_wider_values_fill():
    long = DataFrame({"id": [1, 1, 2], "k": ["a", "b", "a"], "v": [10, 20, 30]})
    out = long.pivot_wider(names_from="k", values_from="v", values_fill=0)
    assert out.filter(pl.col("id") == 2)["b"].item() == 0


def test_pivot_wider_names_prefix():
    long = DataFrame({"id": [1, 2], "k": ["a", "b"], "v": [10, 20]})
    out = long.pivot_wider(names_from="k", values_from="v", names_prefix="m_")
    assert "m_a" in out.columns and "m_b" in out.columns


def test_pivot_round_trip():
    """longer → wider returns the original frame (modulo column order)."""
    wide = DataFrame({"id": [1, 2, 3], "x": [10, 20, 30], "y": [100, 200, 300]})
    long = wide.pivot_longer(["x", "y"], names_to="k", values_to="v")
    back = long.pivot_wider(names_from="k", values_from="v")
    assert (
        back.sort("id")
        .select(["id", "x", "y"])
        .equals(wide.sort("id").select(["id", "x", "y"]))
    )


def test_pull_by_name(df):
    s = df.pull("x")
    assert isinstance(s, pl.Series)
    assert s.to_list() == [1, 2, 3, 4, 5, 6]


def test_pull_default_last_column(df):
    """No arg: dplyr default returns the last column."""
    s = df.pull()
    assert s.name == "y"


def test_pull_int_position(df):
    """1-indexed position; negative counts from the right."""
    assert df.pull(1).name == "g"
    assert df.pull(-1).name == "y"


def test_chain_then_lm():
    """A full tidyverse chain still produces something hea.lm accepts."""
    gala = hea.data("gala", package="faraway")
    sub = (
        gala.filter(pl.col("Area") > 0)
        .mutate(log_area=pl.col("Area").log())
        .select("Species", "log_area", "Elevation")
    )
    m = hea.models.lm("Species ~ log_area + Elevation", sub)
    assert m is not None


def _entries(summary, col):
    for b in summary.blocks:
        if b.name == col:
            return b.entries
    raise KeyError(col)


def test_summary_numeric_six_stats():
    """Numeric columns get Min / 1st Qu / Median / Mean / 3rd Qu / Max
    using R's ``quantile`` type 7 (linear interpolation)."""
    df = DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    e = _entries(df.summary(width=80), "x")
    assert [lbl for lbl, _ in e] == [
        "Min.",
        "1st Qu.",
        "Median",
        "Mean",
        "3rd Qu.",
        "Max.",
    ]
    by_label = dict(e)
    assert by_label["Min."] == "1"
    assert by_label["Max."] == "5"
    assert by_label["Median"] == "3"
    assert by_label["1st Qu."] == "2"
    assert by_label["3rd Qu."] == "4"


def test_summary_numbers_share_one_format():
    """``format.summaryDefault``: the six numbers formatted together at 4
    significant digits, right-justified to the widest."""
    g = hea.data("gavote", package="faraway")
    e = dict(_entries(g.summary(width=120), "votes"))
    assert e["Mean"] == " 16331"
    assert e["Max."] == "263211"
    e = dict(_entries(g.summary(width=120), "other"))
    assert (e["Min."], e["Mean"], e["Max."]) == ("   5.0", " 381.7", "7920.0")


def test_summary_factor_levels_in_category_order():
    """``summary.factor``: every level's count in level order, the counts
    formatted to a common width."""
    g = hea.data("gavote", package="faraway")
    e = _entries(g.summary(), "equip")
    assert e == [
        ("LEVER", "74"),
        ("OS-CC", "44"),
        ("OS-PC", "22"),
        ("PAPER", " 2"),
        ("PUNCH", "17"),
    ]


def test_summary_factor_other_collapse():
    """When more levels than ``maxsum`` exist, the (maxsum-1) most
    populous are kept and the rest pool into ``(Other)``."""
    levels = list("abcdefghij")  # 10 levels
    counts = [50, 30, 20, 10, 8, 6, 4, 3, 2, 1]
    data = [lvl for lvl, n in zip(levels, counts) for _ in range(n)]
    df = DataFrame({"f": pl.Series(data, dtype=pl.Enum(levels))})
    e = _entries(df.summary(maxsum=7), "f")
    labels = [lbl for lbl, _ in e]
    assert labels == ["a", "b", "c", "d", "e", "f", "(Other)"]
    counts_out = dict(e)
    assert counts_out["a"] == "50"
    assert counts_out["(Other)"] == "10"


def test_summary_factor_keeps_the_largest_levels_in_count_order():
    """``summary.factor`` keeps the ``maxsum - 1`` largest levels in
    decreasing order of count, ties in level order."""
    data = [lvl for lvl, n in zip("abcd", [1, 5, 3, 5]) for _ in range(n)]
    df = DataFrame({"f": pl.Series(data, dtype=pl.Enum(list("abcd")))})
    assert _entries(df.summary(maxsum=3), "f") == [
        ("b", "5"),
        ("d", "5"),
        ("(Other)", "4"),
    ]


def test_summary_factor_of_a_categorical_counts_its_own_levels():
    """A Categorical's category pool is shared by every Categorical in the
    process; its summary lists only the categories its values use."""
    pl.Series(["zz_elsewhere"], dtype=pl.Categorical)
    df = DataFrame({"f": pl.Series(["q", "p", "q", None], dtype=pl.Categorical)})
    assert _entries(df.summary(), "f") == [("q", "2"), ("p", "1"), ("NAs", "1")]


def test_summary_string_counts():
    """R 4.6's character summary: the length, the distinct and the blank
    values, and the shortest and longest ``nchar``."""
    df = DataFrame({"s": ["foo", "bar", "baz", "foo"]})
    e = _entries(df.summary(), "s")
    assert e == [
        ("Length", "4"),
        ("N.unique", "3"),
        ("N.blank", "0"),
        ("Min.nchar", "3"),
        ("Max.nchar", "3"),
    ]


def test_summary_boolean():
    """Boolean columns: ``Mode`` ``logical`` and the counts, formatted
    together as one character vector."""
    df = DataFrame({"b": [True, False, True, True, False]})
    e = _entries(df.summary(), "b")
    assert e == [
        ("Mode", "logical"),
        ("FALSE", "2      "),
        ("TRUE", "3      "),
    ]


def test_summary_appends_nas_when_present():
    """An ``NAs`` row appears for any column with missing values; absent
    otherwise."""
    df_with = DataFrame({"x": [1.0, 2.0, None, 4.0]})
    e_with = _entries(df_with.summary(), "x")
    assert ("NAs", "1") in e_with

    df_clean = DataFrame({"x": [1.0, 2.0, 3.0]})
    e_clean = _entries(df_clean.summary(), "x")
    assert all(lbl != "NAs" for lbl, _ in e_clean)


def test_summary_factor_reserves_slot_for_nas():
    """When a factor has nulls, the maxsum budget is reduced by 1 so
    the NAs row fits — matches R's summary.factor."""
    levels = list("abcdef")
    data = [lvl for lvl, n in zip(levels, [10, 8, 6, 4, 3, 2]) for _ in range(n)]
    data += [None, None]  # 2 nulls
    df = DataFrame({"f": pl.Series(data, dtype=pl.Enum(levels))})
    e = _entries(df.summary(maxsum=5), "f")
    labels = [lbl for lbl, _ in e]
    assert labels == ["a", "b", "c", "(Other)", "NAs"]


def test_summary_repr_wraps_columns_at_width():
    """``print.table``: the columns that fit ``width`` side by side, the
    rest in further blocks, each starting with its header line."""
    df = DataFrame({"x": [1, 2, 3], "y": [10, 20, 30], "z": [100, 200, 300]})
    s = repr(df.summary(width=200))
    assert s.split("\n")[0] == "       x             y            z      "
    lines = repr(df.summary(width=30)).split("\n")
    assert len(lines) == 14
    assert lines[7] == "       z      "


def test_summary_repr_preserves_block_alignment():
    """The R-style 'label:value' alignment within each block: labels
    left-aligned, values right-aligned, both padded to the block max."""
    df = DataFrame({"x": [1, 2, 3, 4, 5]})
    s = repr(df.summary(width=80))
    lines = s.split("\n")
    body = [ln for ln in lines if ":" in ln]
    colon_positions = {ln.index(":") for ln in body}
    assert len(colon_positions) == 1


def test_summary_empty_dataframe():
    """No columns: ``print.table``'s note for an empty table."""
    df = DataFrame({})
    assert repr(df.summary()) == "< table of extent 0 x 0 >"


def test_summary_all_null_numeric():
    """All-null numeric column: the quantiles are NA, the mean of nothing
    NaN, then the NAs count."""
    df = DataFrame({"x": pl.Series([None, None, None], dtype=pl.Float64)})
    e = _entries(df.summary(), "x")
    by_label = dict(e)
    assert by_label["Min."] == " NA"
    assert by_label["Mean"] == "NaN"
    assert by_label["NAs"] == "3"


def test_summary_dates_stay_as_dates():
    """``summary.Date``: each statistic formatted as a date."""
    import datetime as dt

    df = DataFrame(
        {
            "d": [dt.date(2020, 1, 1), dt.date(2020, 6, 1), dt.date(2020, 12, 31)],
        }
    )
    e = dict(_entries(df.summary(), "d"))
    assert e == {
        "Min.": "2020-01-01",
        "1st Qu.": "2020-03-17",
        "Median": "2020-06-01",
        "Mean": "2020-06-21",
        "3rd Qu.": "2020-09-15",
        "Max.": "2020-12-31",
    }


def test_if_else_chains_with_parse_number():
    """``parse_number(if_else(age == "five", "5", age))`` — the canonical
    tidyverse one-liner, end-to-end."""
    df = DataFrame({"age": ["25", "five", "30 yo", "$1,234.56", "12.5", None]})
    out = df.mutate(
        age_num=hea.tidy.parse_number(
            hea.tidy.if_else(pl.col("age") == "five", "5", pl.col("age"))
        )
    )
    assert out["age_num"].to_list() == [25.0, 5.0, 30.0, 1234.56, 12.5, None]


def test_if_else_null_cond_yields_null_by_default():
    """dplyr semantics: ``NA in condition → NA out`` (polars' raw when/then
    instead routes null through ``otherwise``)."""
    df = DataFrame({"cond": [True, None, False], "x": [1, 2, 3], "y": [10, 20, 30]})
    out = df.mutate(z=hea.tidy.if_else(pl.col("cond"), pl.col("x"), pl.col("y")))
    assert out["z"].to_list() == [1, None, 30]


def test_if_else_missing_override():
    """``missing=`` overrides the null-out value."""
    df = DataFrame({"cond": [True, None, False], "x": [1, 2, 3], "y": [10, 20, 30]})
    out = df.mutate(
        z=hea.tidy.if_else(pl.col("cond"), pl.col("x"), pl.col("y"), missing=-1)
    )
    assert out["z"].to_list() == [1, -1, 30]


def test_if_else_bare_strings_are_lifted_to_lit():
    """``then("YES")`` must produce the literal "YES", not a column ref —
    polars' raw ``when/then("x")`` would try to resolve "x" as a column."""
    df = DataFrame({"g": ["a", "b", "c"]})
    out = df.mutate(label=hea.tidy.if_else(pl.col("g") == "a", "YES", "NO"))
    assert out["label"].to_list() == ["YES", "NO", "NO"]


def test_case_when_drive_type():
    """Canonical R-for-Data-Science example: drv code → full label."""
    df = DataFrame({"drv": ["f", "r", "4", "f", "r"]})
    out = df.mutate(
        drive_type=hea.tidy.case_when(
            (pl.col("drv") == "f", "front-wheel drive"),
            (pl.col("drv") == "r", "rear-wheel drive"),
            (pl.col("drv") == "4", "4-wheel drive"),
        )
    )
    assert out["drive_type"].to_list() == [
        "front-wheel drive",
        "rear-wheel drive",
        "4-wheel drive",
        "front-wheel drive",
        "rear-wheel drive",
    ]


def test_case_when_unmatched_default_null():
    """No matching branch + no ``default`` → null (dplyr's ``.default = NA``)."""
    df = DataFrame({"x": [1, 2, 3, 4]})
    out = df.mutate(
        g=hea.tidy.case_when(
            (pl.col("x") < 2, "low"),
            (pl.col("x") > 3, "high"),
        )
    )
    assert out["g"].to_list() == ["low", None, None, "high"]


def test_case_when_default_fills_unmatched():
    df = DataFrame({"x": [1, 2, 3, 4]})
    out = df.mutate(
        g=hea.tidy.case_when(
            (pl.col("x") < 2, "low"),
            (pl.col("x") > 3, "high"),
            default="mid",
        )
    )
    assert out["g"].to_list() == ["low", "mid", "mid", "high"]


def test_case_when_null_condition_falls_through_to_default():
    """Null condition (NA == anything → NA) falls through to ``default`` —
    matches dplyr 1.1+ semantics. Use ``if_else`` for null-in → null-out."""
    df = DataFrame({"x": [1, None, 4]})
    out = df.mutate(
        g=hea.tidy.case_when(
            (pl.col("x") < 2, "low"),
            (pl.col("x") > 3, "high"),
            default="mid",
        )
    )
    assert out["g"].to_list() == ["low", "mid", "high"]


def test_case_when_bare_strings_lifted():
    df = DataFrame({"label": ["x", "y", "z"]})
    out = df.mutate(
        g=hea.tidy.case_when(
            (pl.col("label") == "x", "first"),
            default="other",
        )
    )
    assert out["g"].to_list() == ["first", "other", "other"]


def test_case_when_usage_errors():
    with pytest.raises(TypeError, match="at least one"):
        hea.tidy.case_when(default="x")
    with pytest.raises(TypeError, match="must be a .* tuple"):
        hea.tidy.case_when(pl.col("x") < 2)


def test_parse_double_strict_list():
    """Whole string must be a valid double; otherwise null."""
    assert hea.tidy.parse_double(["1.2", "5.6", "1e3", "-0.5"]) == [
        1.2,
        5.6,
        1000.0,
        -0.5,
    ]
    assert hea.tidy.parse_double(["$1.99", "1,234", "abc", ""]) == [
        None,
        None,
        None,
        None,
    ]


def test_parse_double_tuple_returns_list():
    assert hea.tidy.parse_double(("1.2", "5.6")) == [1.2, 5.6]


def test_parse_double_series_in_series_out():
    out = hea.tidy.parse_double(pl.Series(["1.2", "abc"]))
    assert isinstance(out, pl.Series)
    assert out.dtype == pl.Float64
    assert out.to_list() == [1.2, None]


def test_parse_double_expr_in_expr_out():
    df = pl.DataFrame({"x": ["1.2", "5.6", "abc"]})
    out = df.select(hea.tidy.parse_double(pl.col("x")).alias("v"))["v"]
    assert out.to_list() == [1.2, 5.6, None]


def test_parse_number_list_returns_list():
    """Regression: list input must not hit ``.cast`` AttributeError."""
    assert hea.tidy.parse_number(["$1,234.56", "30 yo", "five", "5"]) == [
        1234.56,
        30.0,
        None,
        5.0,
    ]


def test_parse_number_series_in_series_out():
    out = hea.tidy.parse_number(pl.Series(["$1.99", "abc"]))
    assert isinstance(out, pl.Series)
    assert out.to_list() == [1.99, None]


def test_parse_number_inside_mutate():
    """parse_number alone: handles currency, units, unparseable → null."""
    df = DataFrame({"age": ["25", "five", "30 yo", "$1,234.56", "12.5", None]})
    out = df.mutate(age_num=hea.tidy.parse_number(pl.col("age")))
    assert out["age_num"].to_list() == [25.0, None, 30.0, 1234.56, 12.5, None]


def test_str_wrap_single_string():
    out = hea.tidy.str_wrap("hello world this is a long string", width=15)
    assert out == "hello world\nthis is a long\nstring"


def test_str_wrap_list_passthrough():
    out = hea.tidy.str_wrap(["short", "much longer line here"], width=10)
    assert out == ["short", "much\nlonger\nline here"]


def test_glimpse_dispatches_on_dataframe():
    """polars / hea DataFrame has .glimpse() — just confirm we don't error."""
    df = DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    hea.tidy.glimpse(df)


_RANK_X = [1, 5, 5, 17, 22, None]


def test_min_rank_eager_list():
    """List input returns a polars Series with null preserved (not NaN), so
    the result composes cleanly with ``mutate`` (no NaN→null mismatch).
    Ranks are 0-based (hea convention)."""
    out = hea.tidy.min_rank(_RANK_X)
    assert isinstance(out, pl.Series)
    assert out.to_list() == [0.0, 1.0, 1.0, 3.0, 4.0, None]


def test_dense_rank_eager_list():
    assert hea.tidy.dense_rank(_RANK_X).to_list() == [0.0, 1.0, 1.0, 2.0, 3.0, None]


def test_percent_rank_eager_list():
    assert hea.tidy.percent_rank(_RANK_X).to_list() == [
        0.0,
        0.25,
        0.25,
        0.75,
        1.0,
        None,
    ]


def test_cume_dist_eager_list():
    assert hea.tidy.cume_dist(_RANK_X).to_list() == [0.2, 0.6, 0.6, 0.8, 1.0, None]


def test_ntile_eager_list():
    assert hea.tidy.ntile(_RANK_X, 3).to_list() == [0.0, 0.0, 1.0, 1.0, 2.0, None]


def test_ntile_eager_size_imbalance():
    """``ntile(0..10, 3)`` puts the extras in the earlier buckets.
    Bucket labels are 0-based."""
    assert hea.tidy.ntile(list(range(1, 11)), 3).to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        2.0,
        2.0,
        2.0,
    ]
    assert hea.tidy.ntile(list(range(1, 11)), 4).to_list() == [
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        2.0,
        2.0,
        3.0,
        3.0,
    ]


def test_eager_rank_into_mutate_produces_null_not_nan():
    """Regression: a list-input rank result must surface as polars null
    (matching R's uniform NA), not as a literal NaN value in the column."""
    df = pl.DataFrame({"x": _RANK_X})
    out = df.with_columns(
        rn=hea.tidy.row_number(_RANK_X),
        mr=hea.tidy.min_rank(_RANK_X),
        dr=hea.tidy.dense_rank(_RANK_X),
        pr=hea.tidy.percent_rank(_RANK_X),
        cd=hea.tidy.cume_dist(_RANK_X),
        nt=hea.tidy.ntile(_RANK_X, 3),
    )
    for name in ("rn", "mr", "dr", "pr", "cd", "nt"):
        assert out[name].null_count() == 1, f"{name} should have null, not NaN"
        assert out[name][-1] is None


def test_rank_verbs_series_in_series_out():
    s = pl.Series(_RANK_X)
    for fn in (
        hea.tidy.min_rank,
        hea.tidy.dense_rank,
        hea.tidy.percent_rank,
        hea.tidy.cume_dist,
    ):
        out = fn(s)
        assert isinstance(out, pl.Series), f"{fn.__name__} did not return Series"
    assert isinstance(hea.tidy.ntile(s, 3), pl.Series)


def test_rank_verbs_expr_in_mutate():
    """Composes inside ``mutate()`` — the canonical dplyr use case."""
    df = pl.DataFrame({"x": _RANK_X})
    out = df.select(
        mr=hea.tidy.min_rank(pl.col("x")),
        dr=hea.tidy.dense_rank(pl.col("x")),
        pr=hea.tidy.percent_rank(pl.col("x")),
        cd=hea.tidy.cume_dist(pl.col("x")),
        nt=hea.tidy.ntile(pl.col("x"), 3),
    )
    assert out["mr"].to_list() == [0, 1, 1, 3, 4, None]
    assert out["dr"].to_list() == [0, 1, 1, 2, 3, None]
    assert out["pr"].to_list() == pytest.approx(
        [0.0, 0.25, 0.25, 0.75, 1.0, None], nan_ok=True
    )
    assert out["cd"].to_list() == pytest.approx(
        [0.2, 0.6, 0.6, 0.8, 1.0, None], nan_ok=True
    )
    assert out["nt"].to_list() == [0, 0, 1, 1, 2, None]


def test_row_number_no_arg_is_position_expr():
    """``row_number()`` (no args) returns the 0-based position expression."""
    df = pl.DataFrame({"v": [10, 20, 30, None]})
    out = df.select(rn=hea.tidy.row_number())["rn"].to_list()
    assert out == [0, 1, 2, 3]


def test_row_number_eager_list_is_ordinal_rank():
    """``row_number(x)`` is ``rank(x, "ordinal") - 1`` — 0-based ranks,
    ties broken by first appearance."""
    assert hea.tidy.row_number([3, 1, 1, 2]).to_list() == [3.0, 0.0, 1.0, 2.0]
    assert hea.tidy.row_number(_RANK_X).to_list() == [0.0, 1.0, 2.0, 3.0, 4.0, None]


def test_row_number_expr_form():
    """Inside ``select`` / ``mutate`` with a column ref."""
    df = pl.DataFrame({"x": _RANK_X})
    out = df.select(rn=hea.tidy.row_number(pl.col("x")))["rn"].to_list()
    assert out == [0, 1, 2, 3, 4, None]


_LAG_X = [2, 5, 11, 11, 19, 35]


def test_lag_default_n1_fills_null():
    assert hea.tidy.lag(_LAG_X).to_list() == [None, 2, 5, 11, 11, 19]


def test_lag_with_n_and_default():
    assert hea.tidy.lag(_LAG_X, n=2, default=0).to_list() == [0, 0, 2, 5, 11, 11]


def test_lead_default_n1_fills_null():
    assert hea.tidy.lead(_LAG_X).to_list() == [5, 11, 11, 19, 35, None]


def test_lead_with_n_and_default():
    assert hea.tidy.lead(_LAG_X, n=2, default=-1).to_list() == [11, 11, 19, 35, -1, -1]


def test_lag_inside_mutate_per_group():
    """``mutate`` handles the grouping; lag operates per-group automatically."""
    df = DataFrame({"g": ["a", "a", "b", "b", "b"], "x": [1, 2, 3, 4, 5]})
    out = df.group_by("g").mutate(lx=hea.tidy.lag(pl.col("x"))).sort("g", "x")
    assert out["lx"].to_list() == [None, 1, None, 3, 4]


def test_lag_with_order_by_string_column():
    """``order_by`` reorders, computes lag, restores. R reference (verified):
    tibble(t=c(3,1,2), x=c("c","a","b")) %>% mutate(prev=lag(x, order_by=t))
    -> c("b", NA, "a")  # row at t=3 gets the row at t=2; t=1 has no predecessor
    """
    df = DataFrame({"t": [3, 1, 2], "x": ["c", "a", "b"]})
    out = df.mutate(prev=hea.tidy.lag(pl.col("x"), order_by="t"))
    assert out["prev"].to_list() == ["b", None, "a"]


def test_lag_lead_dispatch_ndarray():
    """ndarray input returns ndarray (matches min_rank etc.)."""
    arr = np.array([1.0, 2.0, 3.0, 4.0])
    out = hea.tidy.lag(arr)
    assert isinstance(out, np.ndarray)
    assert np.isnan(out[0]) and out[1:].tolist() == [1.0, 2.0, 3.0]


def test_between_eager_list():
    """``between([1,5,10,15,20], 5, 15)`` -> [F, T, T, T, F] (R dplyr)."""
    out = hea.tidy.between([1, 5, 10, 15, 20], 5, 15)
    assert out.to_list() == [False, True, True, True, False]


def test_between_propagates_null():
    """NA in input propagates (matches R)."""
    out = hea.tidy.between([None, 5, 10], 5, 10)
    assert out.to_list() == [None, True, True]


def test_between_expr_inside_mutate():
    df = DataFrame({"x": [1, 5, 10, 15, 20]})
    out = df.mutate(in_range=hea.tidy.between(pl.col("x"), 5, 15))
    assert out["in_range"].to_list() == [False, True, True, True, False]


def test_na_if_replaces_value_with_null():
    assert hea.tidy.na_if([1, 0, 3, 0], 0).to_list() == [1, None, 3, None]
    assert hea.tidy.na_if(["a", "", "b"], "").to_list() == ["a", None, "b"]


def test_na_if_expr_inside_mutate():
    df = DataFrame({"y": [1, 0, 3, 0]})
    out = df.mutate(y2=hea.tidy.na_if(pl.col("y"), 0))
    assert out["y2"].to_list() == [1, None, 3, None]


def test_near_scalar_within_default_tol():
    """Default ``tol`` ≈ 1.49e-8 (sqrt(.Machine$double.eps))."""
    assert hea.tidy.near(1.0, 1 + 1e-10) is True
    assert hea.tidy.near(1.0, 1 + 1e-6) is False


def test_near_vector_with_custom_tol():
    out = hea.tidy.near([1, 2, 3], [1, 2.001, 3], tol=0.01)
    assert out.to_list() == [True, True, True]


def test_near_expr_inside_mutate():
    df = DataFrame({"a": [1.0, 1.00000001, 2.0], "b": [1.0, 1.0, 2.0]})
    out = df.mutate(close=hea.tidy.near(pl.col("a"), pl.col("b")))
    assert out["close"].to_list() == [True, True, True]


def test_cummean_eager():
    """``cummean([1..5])`` -> [1, 1.5, 2, 2.5, 3] (R)."""
    out = hea.tidy.cummean([1, 2, 3, 4, 5])
    assert out.to_list() == [1.0, 1.5, 2.0, 2.5, 3.0]


def test_cummean_propagates_null():
    """NA propagates from the first missing value (matches cumsum/seq_along)."""
    out = hea.tidy.cummean([1, None, 3])
    assert out.to_list() == [1.0, None, None]


def test_cummean_expr_inside_mutate():
    df = DataFrame({"x": [1, 2, 3, 4, 5]})
    out = df.mutate(cm=hea.tidy.cummean(pl.col("x")))
    assert out["cm"].to_list() == [1.0, 1.5, 2.0, 2.5, 3.0]


def test_cumall_absorbs_false_after_seen():
    """``cumall([T,T,F,T])`` -> [T,T,F,F] (R)."""
    out = hea.tidy.cumall([True, True, False, True])
    assert out.to_list() == [True, True, False, False]


def test_cumall_na_propagates_until_false_seen():
    """``cumall([T,NA,T])`` -> [T,NA,NA]; ``cumall([F,NA])`` -> [F,F]."""
    assert hea.tidy.cumall([True, None, True]).to_list() == [True, None, None]
    assert hea.tidy.cumall([False, None]).to_list() == [False, False]


def test_cumall_expr_inside_mutate():
    df = DataFrame({"b": [True, True, False, None, True]})
    out = df.mutate(c=hea.tidy.cumall(pl.col("b")))
    assert out["c"].to_list() == [True, True, False, False, False]


def test_cumany_absorbs_true_after_seen():
    """``cumany([F,F,T,F])`` -> [F,F,T,T] (R)."""
    out = hea.tidy.cumany([False, False, True, False])
    assert out.to_list() == [False, False, True, True]


def test_cumany_na_propagates_until_true_seen():
    """``cumany([F,NA,F])`` -> [F,NA,NA]; ``cumany([T,NA])`` -> [T,T]."""
    assert hea.tidy.cumany([False, None, False]).to_list() == [False, None, None]
    assert hea.tidy.cumany([True, None]).to_list() == [True, True]


def test_cumany_expr_inside_mutate():
    df = DataFrame({"b": [False, False, True, None, False]})
    out = df.mutate(c=hea.tidy.cumany(pl.col("b")))
    assert out["c"].to_list() == [False, False, True, True, True]


def test_consecutive_id_single_input():
    """``consecutive_id([1,1,2,2,2,1,1])`` -> [0,0,1,1,1,2,2] (0-based;
    R / dplyr produces [1,1,2,2,2,3,3])."""
    out = hea.tidy.consecutive_id([1, 1, 2, 2, 2, 1, 1])
    assert out.to_list() == [0, 0, 1, 1, 1, 2, 2]


def test_consecutive_id_multi_input():
    """Increments when *any* input changes."""
    df = DataFrame({"a": ["a", "a", "b", "a"], "b": [1, 1, 1, 1]})
    out = df.mutate(g=hea.tidy.consecutive_id("a", "b"))
    assert out["g"].to_list() == [0, 0, 1, 2]


def test_consecutive_id_expr_inside_mutate():
    df = DataFrame({"x": [1, 1, 2, 2, 2, 1, 1]})
    out = df.mutate(g=hea.tidy.consecutive_id(pl.col("x")))
    assert out["g"].to_list() == [0, 0, 1, 1, 1, 2, 2]


def test_consecutive_id_empty_args_raises():
    with pytest.raises(TypeError, match="at least one"):
        hea.tidy.consecutive_id()


_NTH_X = [2, 5, None, 11, 19, 35]


def test_first_eager_returns_scalar():
    """dplyr returns a length-1 vector; in Python we return a scalar."""
    assert hea.tidy.first(_NTH_X) == 2
    assert hea.tidy.first(pl.Series(_NTH_X)) == 2
    assert hea.tidy.first([10, 20, 30]) == 10


def test_first_default_fires_on_empty_input():
    assert hea.tidy.first([], default=-1) == -1
    assert hea.tidy.first([]) is None


def test_first_na_rm_skips_leading_nulls():
    assert hea.tidy.first([None, 5, 10], na_rm=True) == 5
    assert hea.tidy.first([None, None], na_rm=True, default=-1) == -1


def test_last_eager():
    assert hea.tidy.last(_NTH_X) == 35
    assert hea.tidy.last([5, None], na_rm=True) == 5


def test_nth_eager_positive_and_negative():
    """Negative ``n`` counts from the end (-1 = last, -2 = second-to-last)."""
    assert hea.tidy.nth(_NTH_X, 1) == 5
    assert hea.tidy.nth(_NTH_X, -1) == 35
    assert hea.tidy.nth(_NTH_X, -2) == 19


def test_nth_default_fires_on_oob():
    """``default`` returns when index is out of range."""
    assert hea.tidy.nth(_NTH_X, 100, default=-1) == -1
    assert hea.tidy.nth(_NTH_X, -100, default=-1) == -1


def test_nth_n_zero_is_first():
    """``nth(x, 0)`` returns the first element under 0-based indexing
    (R / dplyr's ``nth(x, 0)`` is OOB — different convention)."""
    assert hea.tidy.nth(_NTH_X, 0) == 2
    assert hea.tidy.nth(_NTH_X, 0, default=-1) == 2


def test_nth_null_at_index_returned_as_is_with_na_rm_false():
    """With ``na_rm=False``, a ``None`` *value* at index ``n`` is returned
    as-is (not replaced by default — default only fires on OOB)."""
    assert hea.tidy.nth([1, None, 3], 1, na_rm=False) is None
    assert hea.tidy.nth([1, None, 3], 1, default=-1, na_rm=False) is None


def test_nth_default_na_rm_true_skips_nulls_before_counting():
    """With hea's default ``na_rm=True``, null entries don't consume an
    index slot — so the 3rd non-null element (0-based ``n=2``) of
    [2, 5, NaN, 11, 19, 35] is 11."""
    assert hea.tidy.nth(_NTH_X, 2) == 11  # default na_rm=True
    assert hea.tidy.nth(_NTH_X, 2, na_rm=True) == 11  # explicit, same result


def test_first_order_by_reorders_then_picks():
    """``first(x, order_by=t)`` returns the value of x when sorted by t."""
    assert hea.tidy.first(["a", "b", "c"], order_by=[3, 1, 2]) == "b"
    assert hea.tidy.last(["a", "b", "c"], order_by=[3, 1, 2]) == "a"
    assert hea.tidy.nth(["a", "b", "c"], 0, order_by=[3, 1, 2]) == "b"


def test_first_expr_inside_mutate_broadcasts():
    """In an Expr context, ``first(col)`` is a scalar that broadcasts."""
    df = DataFrame({"x": [10, 20, 30, 40]})
    out = df.mutate(
        fst=hea.tidy.first(pl.col("x")),
        lst=hea.tidy.last(pl.col("x")),
        sec=hea.tidy.nth(pl.col("x"), 1),
    )
    assert out["fst"].to_list() == [10, 10, 10, 10]
    assert out["lst"].to_list() == [40, 40, 40, 40]
    assert out["sec"].to_list() == [20, 20, 20, 20]


def test_nth_expr_oob_uses_default():
    """The OOB-default path in Expr context (when/otherwise machinery)."""
    df = DataFrame({"x": [10, 20, 30, 40]})
    out = df.mutate(oob=hea.tidy.nth(pl.col("x"), 10, default=-1))
    assert out["oob"].to_list() == [-1, -1, -1, -1]


def test_lag_with_first_default_canonical_pattern():
    """The motivating use case from R::

        mutate(diff = time - lag(time, default = first(time)))

    The first row gets diff = 0 (lag uses first(time)); later rows are the
    real differences, as in R's output.
    """
    events = DataFrame({"time": [1, 3, 8, 15, 20]})
    out = events.mutate(
        diff=pl.col("time")
        - hea.tidy.lag(pl.col("time"), default=hea.tidy.first(pl.col("time"))),
        has_gap=pl.col("diff") >= 5,
    )
    assert out["diff"].to_list() == [0, 2, 5, 7, 5]
    assert out["has_gap"].to_list() == [False, False, True, True, True]


def test_first_last_nth_live_under_tidy():
    """``hea.tidy.first`` / ``last`` / ``nth`` are dplyr's element pickers,
    distinct from polars' top-level column selectors (``pl.first`` etc.).
    Polars' versions are NOT re-exported under hea.tidy — users who want
    the column selector go through ``polars`` directly."""
    assert hea.tidy.first is not pl.first
    assert hea.tidy.last is not pl.last
    assert hea.tidy.nth is not pl.nth


def test_cumsum_dispatches_on_expr_inside_mutate():
    """Canonical use: ``mutate(group = cumsum(col(has_gap)))`` — Expr in,
    Expr out, evaluated per-row by polars."""
    df = DataFrame({"has_gap": [False, False, True, False, True, False]})
    out = df.mutate(group=hea.R.cumsum(pl.col("has_gap")))
    assert out["group"].to_list() == [0, 0, 1, 1, 2, 2]


def test_cumsum_cumprod_cummax_cummin_eager_unchanged():
    """Eager (list / ndarray) paths return ndarray, matching R's vector-out
    contract. Existing call sites in the tests-as-lm notebook keep working."""
    assert hea.R.cumsum([1, 2, 3, 4]).tolist() == [1, 3, 6, 10]
    assert hea.R.cumprod([1, 2, 3, 4]).tolist() == [1, 2, 6, 24]
    assert hea.R.cummax([3, 1, 4, 1, 5]).tolist() == [3, 3, 4, 4, 5]
    assert hea.R.cummin([3, 1, 4, 1, 5]).tolist() == [3, 1, 1, 1, 1]


def test_cumulative_series_in_series_out():
    s = pl.Series([1, 2, 3, 4])
    for fn, expected in [
        (hea.R.cumsum, [1, 3, 6, 10]),
        (hea.R.cumprod, [1, 2, 6, 24]),
        (hea.R.cummax, [1, 2, 3, 4]),
        (hea.R.cummin, [1, 1, 1, 1]),
    ]:
        out = fn(s)
        assert isinstance(out, pl.Series), f"{fn.__name__} did not return Series"
        assert out.to_list() == expected


def test_groupby_mutate_returns_groupby():
    """dplyr keeps grouping through mutate, and so does hea:
    ``df.group_by(g).mutate(...)`` returns a GroupBy so downstream
    ``filter`` / ``arrange`` / etc. operate per-group automatically."""
    df = DataFrame({"g": ["a", "a", "b", "b"], "x": [1, 2, 3, 4]})
    out = df.group_by("g").mutate(y=pl.col("x") * 2)
    assert isinstance(out, GroupBy)
    assert out.groups == ["g"]
    assert out["y"].to_list() == [2, 4, 6, 8]


def test_groupby_filter_reductions_are_per_group():
    """The motivating user pattern, written as in dplyr::

        flights |> group_by(year, month, day) |>
          mutate(r = min_rank(sched_dep_time)) |>
          filter(r %in% c(1, max(r)))

    Two things make this work: ``GroupBy.filter`` wraps the predicate in
    ``.over(by_cols)`` so ``col("r").max()`` is per group, and hea's
    ``is_in`` (see ``test_is_in_accepts_mixed_literal_expr_list``) accepts a
    Python list mixing literals and Exprs, so ``[1, col("r").max()]`` reads
    like R's ``c(1, max(r))``.
    """
    flights = DataFrame(
        {
            "year": [2013] * 8,
            "month": [1] * 8,
            "day": [1, 1, 1, 1, 1, 2, 2, 2],
            "sched_dep_time": [515, 540, 600, 700, 2359, 500, 800, 2300],
        }
    )
    out = (
        flights.group_by("year", "month", "day")
        .mutate(r=hea.tidy.min_rank(pl.col("sched_dep_time")))
        .filter(pl.col("r").is_in([0, pl.col("r").max()]))
    )
    assert isinstance(out, GroupBy)
    flat = out.ungroup().sort("year", "month", "day", "sched_dep_time")
    assert flat["sched_dep_time"].to_list() == [515, 2359, 500, 2300]


def test_is_in_accepts_mixed_literal_expr_list():
    """polars' built-in ``is_in`` rejects mixed lists with
    ``failed to determine supertype of i64 and object``. hea patches it
    so ``col("x").is_in([1, col("x").max()])`` expands to an OR-chain
    of ``self == v`` comparisons — matches R's ``x %in% c(1, max(x))``.
    """
    df = DataFrame({"x": [1, 2, 3, 4, 5]})
    out = df.with_columns(in_mixed=pl.col("x").is_in([1, pl.col("x").max()]))
    assert out["in_mixed"].to_list() == [True, False, False, False, True]


def test_is_in_all_literal_path_unchanged():
    """Pure-literal lists must still go through polars' original path
    (no OR expansion — single Series-based membership test)."""
    df = DataFrame({"x": [1, 2, 3, 4, 5]})
    out = df.filter(pl.col("x").is_in([1, 3, 5]))
    assert out["x"].to_list() == [1, 3, 5]


def test_is_in_mixed_list_with_nulls_equal_uses_eq_missing():
    """``nulls_equal=True`` propagates into the OR-chain via ``eq_missing``."""
    df = DataFrame({"x": [1, None, 3]})
    out = df.with_columns(m=pl.col("x").is_in([1, pl.col("x").max()], nulls_equal=True))
    assert out["m"].to_list() == [True, False, True]


def test_is_in_patch_only_affects_expr_not_series():
    """The patch is Expr-only by design — eager ``Series.is_in`` doesn't
    have a column to bind an Expr against, so the original error is the
    right answer there. (Also avoids triggering the Series-coverage test.)
    """
    s = pl.Series([1, 2, 3, 4])
    assert s.is_in([1, 3]).to_list() == [True, False, True, False]


def test_groupby_repr_shows_data_and_groups_banner():
    """dplyr's grouped tibble prints as the tibble with a ``# Groups:``
    header. hea matches — the data is visible, grouping is just metadata."""
    df = DataFrame({"g": ["a", "a", "b", "b", "c"], "x": [1, 2, 3, 4, 5]})
    out = df.group_by("g").mutate(y=pl.col("x") * 2)
    rendered = repr(out)
    assert rendered.startswith("# Groups: g [3]\n")
    assert "shape:" in rendered
    assert "1" in rendered and "10" in rendered  # data values present


def test_groupby_repr_html_includes_groups_banner():
    df = DataFrame({"g": ["a", "a", "b"], "x": [1, 2, 3]})
    out = df.group_by("g")
    html = out._repr_html_()
    assert "<small>Groups: g [2]</small>" in html
    assert "<table" in html


def test_groupby_filter_with_multiple_predicates_anded():
    """Multiple positional predicates are AND-ed (matches dplyr/polars)."""
    df = DataFrame({"g": ["a", "a", "b", "b", "b"], "x": [1, 5, 2, 6, 3]})
    out = df.group_by("g").filter(
        pl.col("x") > pl.col("x").min(),  # not the per-group min
        pl.col("x") < pl.col("x").max(),  # not the per-group max
    )
    assert out.ungroup().sort("g", "x")["x"].to_list() == [3]


def test_groupby_arrange_preserves_grouping():
    df = DataFrame({"g": ["b", "a", "b", "a"], "x": [10, 20, 30, 40]})
    out = df.group_by("g").arrange("x")
    assert isinstance(out, GroupBy)
    assert out["x"].to_list() == [10, 20, 30, 40]
    assert out.groups == ["g"]


def test_groupby_select_auto_keeps_group_cols():
    """dplyr: grouping variables are retained on select even if not listed."""
    df = DataFrame({"g": ["a", "b"], "x": [1, 2], "y": [10, 20]})
    out = df.group_by("g").select("x")
    assert set(out.columns) == {"g", "x"}
    assert isinstance(out, GroupBy)


def test_groupby_transmute_keeps_group_cols_drops_others():
    df = DataFrame({"g": ["a", "a", "b"], "x": [1, 2, 3], "y": [10, 20, 30]})
    out = df.group_by("g").transmute(z=pl.col("x") * 2)
    assert set(out.columns) == {"g", "z"}
    assert out["z"].to_list() == [2, 4, 6]


def test_groupby_distinct_includes_group_cols_in_key():
    """``df.group_by(g).distinct(x)`` is distinct on ``(g, x)``."""
    df = DataFrame({"g": ["a", "a", "a", "b"], "x": [1, 1, 2, 1]})
    out = df.group_by("g").distinct("x").ungroup().sort("g", "x")
    assert out.shape == (3, 2)


def test_groupby_rename_remaps_group_vars():
    """If a grouping column is renamed, ``GroupBy._by`` follows."""
    df = DataFrame({"g": ["a", "b"], "x": [1, 2]})
    out = df.group_by("g").rename(group="g")  # new=old
    assert out.groups == ["group"]
    assert "g" not in out.columns and "group" in out.columns


def test_groupby_drop_refuses_group_cols():
    df = DataFrame({"g": ["a", "b"], "x": [1, 2]})
    with pytest.raises(ValueError, match="grouping variable"):
        df.group_by("g").drop("g")


def test_IQR_in_grouped_summarize():
    """IQR inside summarize, including the string-as-column shorthand
    that matches polars' ``pl.quantile("col", p)`` ergonomic."""
    flights = DataFrame(
        {
            "origin": ["A", "A", "A", "B", "B", "B", "C", "C"],
            "dest": ["X", "X", "Y", "X", "X", "X", "Y", "Y"],
            "distance": [100, 150, 100, 50, 50, 50, 200, 200],
        }
    )
    out = (
        flights.group_by("origin", "dest")
        .summarize(
            distance_iqr=hea.R.IQR("distance"),  # string shorthand
            iqr_expr=hea.R.IQR(pl.col("distance")),
            n=hea.tidy.n(),
            _groups="drop",
        )
        .filter(pl.col("distance_iqr") > 0)
    )
    assert out["origin"].to_list() == ["A"]
    assert out["dest"].to_list() == ["X"]
    assert out["distance_iqr"].to_list() == [25.0]
    assert out["iqr_expr"].to_list() == [25.0]
    assert out["n"].to_list() == [2]


def test_lag_then_cumsum_group_pattern():
    """End-to-end translation of dplyr's canonical event-grouping idiom::

        events |> mutate(
            diff    = time - lag(time, default = first(time)),
            has_gap = diff >= 5,
            group   = cumsum(has_gap),
        )

    checked against the R output shown in the dplyr docs.
    """
    events = DataFrame(
        {
            "time": [0, 1, 2, 3, 5, 10, 11, 12, 14, 15, 20, 21, 24, 25],
        }
    )
    out = events.mutate(
        diff=pl.col("time")
        - hea.tidy.lag(pl.col("time"), default=hea.tidy.first(pl.col("time"))),
        has_gap=pl.col("diff") >= 5,
        group=hea.R.cumsum(pl.col("has_gap")),
    )
    assert out["group"].to_list() == [
        0,
        0,
        0,
        0,
        0,  # 0..5
        1,
        1,
        1,
        1,
        1,  # 10..15
        2,
        2,
        2,
        2,  # 20..25
    ]


# ---------------------------------------------------------------------------
# Regression test: hea.tidy.DataFrame / hea.tidy.LazyFrame subclass coverage.
#
# Polars operations should preserve the hea subclass identity so users don't
# need ``tbl(...)`` to re-wrap. Two layers:
#
# 1. **Curated map** (``DF_METHODS`` / ``LF_METHODS``) — methods we know return
#    a DataFrame/LazyFrame, paired with a callable that exercises them. We
#    assert ``isinstance(result, hea.tidy.DataFrame)`` (or ``hea.tidy.LazyFrame``).
# 2. **Coverage check** — every public method on ``pl.DataFrame`` / ``pl.LazyFrame``
#    must be in exactly one of: the curated map, ``DF_NON_DF`` (returns
#    something else), or ``DF_ALLOWLIST`` (an accepted leak). When polars
#    adds a new public method, this fails until categorized.
#
# Polars is pinned (see ``pyproject.toml``), so the categorization is stable
# within a pinned release. The version-bump cadence runs this test.


@pytest.fixture
def sub_df() -> DataFrame:
    return tbl(
        pl.DataFrame(
            {
                "x": [1, 2, 3, 4],
                "y": [4.0, 5.0, 6.0, 7.0],
                "g": ["a", "a", "b", "b"],
            }
        )
    )


@pytest.fixture
def df_num() -> DataFrame:
    """Numeric-only frame for methods that reject mixed dtypes (e.g. _horizontal)."""
    return tbl(pl.DataFrame({"x": [1, 2, 3, 4], "y": [4.0, 5.0, 6.0, 7.0]}))


@pytest.fixture
def lf(sub_df: DataFrame) -> LazyFrame:
    return sub_df.lazy()


@pytest.fixture
def s() -> Series:
    return Series("x", [1, 2, 2, 3, 4, None])


DF_ALLOWLIST: set[str] = set()

LF_ALLOWLIST: set[str] = {
    "from_lazyframe_resolver",
    "pivot",
}


DF_NON_DF: set[str] = {
    "lazy",
    "drop_in_place",
    "fold",
    "get_column",
    "hash_rows",
    "is_duplicated",
    "is_unique",
    "max_horizontal",
    "mean_horizontal",
    "min_horizontal",
    "sum_horizontal",
    "to_series",
    "to_struct",
    "equals",
    "estimated_size",
    "get_column_index",
    "glimpse",
    "is_empty",
    "is_sorted",
    "item",
    "iter_columns",
    "iter_rows",
    "iter_slices",
    "n_chunks",
    "n_unique",
    "row",
    "rows",
    "rows_by_key",
    "to_arrow",
    "to_dict",
    "to_dicts",
    "to_init_repr",
    "to_jax",
    "to_numpy",
    "to_pandas",
    "to_torch",
    "collect_schema",
    "get_columns",
    "group_by",
    "group_by_dynamic",
    "partition_by",
    "rolling",
    "deserialize",
    "serialize",
    "show",
    "write_avro",
    "write_clipboard",
    "write_csv",
    "write_database",
    "write_delta",
    "write_excel",
    "write_iceberg",
    "write_ipc",
    "write_ipc_stream",
    "write_json",
    "write_ndjson",
    "write_parquet",
}

LF_NON_DF: set[str] = {
    "collect",
    "describe",
    "collect_async",
    "collect_batches",
    "execute",
    "sink_batches",
    "sink_csv",
    "sink_delta",
    "sink_iceberg",
    "sink_ipc",
    "sink_ndjson",
    "sink_parquet",
    "collect_schema",
    "explain",
    "group_by",
    "group_by_dynamic",
    "remote",
    "rolling",
    "show",
    "show_graph",
    "deserialize",
    "serialize",
}


DF_METHODS = {
    "filter": lambda d: d.filter(pl.col("x") > 1),
    "remove": lambda d: d.remove(pl.col("x") > 100),
    "sort": lambda d: d.sort("x"),
    "head": lambda d: d.head(2),
    "tail": lambda d: d.tail(2),
    "limit": lambda d: d.limit(2),
    "slice": lambda d: d.slice(0, 2),
    "sample": lambda d: d.sample(n=2, seed=0),
    "gather": lambda d: d.gather([0, 2]),
    "gather_every": lambda d: d.gather_every(2),
    "reverse": lambda d: d.reverse(),
    "unique": lambda d: d.unique(),
    "shift": lambda d: d.shift(1),
    "set_sorted": lambda d: d.set_sorted("x"),
    "top_k": lambda d: d.top_k(2, by="x"),
    "bottom_k": lambda d: d.bottom_k(2, by="x"),
    "with_columns": lambda d: d.with_columns(z=pl.col("x") * 2),
    "with_columns_seq": lambda d: d.with_columns_seq(z=pl.col("x") * 2),
    "with_row_index": lambda d: d.with_row_index(),
    "select": lambda d: d.select("x"),
    "select_seq": lambda d: d.select_seq("x"),
    "drop": lambda d: d.drop("y"),
    "rename": lambda d: d.rename({"x": "X"}),
    "cast": lambda d: d.cast({pl.Int64: pl.Float64}),
    "to_dummies": lambda d: d.to_dummies(),
    "transpose": lambda d: d.transpose(),
    "drop_nulls": lambda d: d.drop_nulls(),
    "drop_nans": lambda d: d.drop_nans(),
    "fill_null": lambda d: d.fill_null(0),
    "fill_nan": lambda d: d.fill_nan(0),
    "interpolate": lambda d: d.interpolate(),
    "join": lambda d: d.join(d, on="x"),
    "join_asof": lambda d: d.sort("x").join_asof(d.sort("x"), on="x"),
    "join_where": lambda d: d.join_where(d, pl.col("x") < pl.col("x_right")),
    "merge_sorted": lambda d: d.sort("x").merge_sorted(d.sort("x"), key="x"),
    "vstack": lambda d: d.vstack(d),
    "hstack": lambda d: d.hstack([pl.Series("z", [10, 20, 30, 40])]),
    "extend": lambda d: d.clone().extend(d),
    "update": lambda d: d.update(d, on="x"),
    "insert_column": lambda d: d.clone().insert_column(
        0, pl.Series("z", [10, 20, 30, 40])
    ),
    "replace_column": lambda d: d.clone().replace_column(
        0, pl.Series("x", [10, 20, 30, 40])
    ),
    "count": lambda d: d.count(),
    "max": lambda d: d.max(),
    "mean": lambda d: d.mean(),
    "median": lambda d: d.median(),
    "min": lambda d: d.min(),
    "null_count": lambda d: d.null_count(),
    "product": lambda d: d.product(),
    "quantile": lambda d: d.quantile(0.5),
    "std": lambda d: d.std(),
    "sum": lambda d: d.sum(),
    "var": lambda d: d.var(),
    "clone": lambda d: d.clone(),
    "clear": lambda d: d.clear(),
    "rechunk": lambda d: d.rechunk(),
    "shrink_to_fit": lambda d: d.shrink_to_fit(),
    "explode": lambda d: tbl(pl.DataFrame({"a": [[1, 2]]})).explode("a"),
    "pivot": lambda d: d.pivot(on="g", values="y", aggregate_function="first"),
    "unpivot": lambda d: d.unpivot(on=["x", "y"], index="g"),
    "unstack": lambda d: d.unstack(step=2),
    "describe": lambda d: d.describe(),
    "corr": lambda d: d.select("x", "y").corr(),
    "sql": lambda d: d.sql("SELECT * FROM self"),
    "match_to_schema": lambda d: d.match_to_schema(d.collect_schema()),
    "pipe": lambda d: d.pipe(lambda x: x.head(1)),
    "map_rows": lambda d: d.map_rows(lambda r: (r[0] * 2,)),
    "map_columns": lambda d: d.map_columns("x", lambda s: s * 2),
}


LF_METHODS = {
    "filter": lambda lf: lf.filter(pl.col("x") > 1),
    "remove": lambda lf: lf.remove(pl.col("x") > 100),
    "sort": lambda lf: lf.sort("x"),
    "head": lambda lf: lf.head(2),
    "tail": lambda lf: lf.tail(2),
    "first": lambda lf: lf.first(),
    "last": lambda lf: lf.last(),
    "limit": lambda lf: lf.limit(2),
    "slice": lambda lf: lf.slice(0, 2),
    "gather": lambda lf: lf.gather([0, 2]),
    "gather_every": lambda lf: lf.gather_every(2),
    "reverse": lambda lf: lf.reverse(),
    "unique": lambda lf: lf.unique(),
    "shift": lambda lf: lf.shift(1),
    "set_sorted": lambda lf: lf.set_sorted("x"),
    "top_k": lambda lf: lf.top_k(2, by="x"),
    "bottom_k": lambda lf: lf.bottom_k(2, by="x"),
    "with_columns": lambda lf: lf.with_columns(z=pl.col("x") * 2),
    "with_columns_seq": lambda lf: lf.with_columns_seq(z=pl.col("x") * 2),
    "with_row_index": lambda lf: lf.with_row_index(),
    "select": lambda lf: lf.select("x"),
    "select_seq": lambda lf: lf.select_seq("x"),
    "drop": lambda lf: lf.drop("y"),
    "rename": lambda lf: lf.rename({"x": "X"}),
    "cast": lambda lf: lf.cast({pl.Int64: pl.Float64}),
    "drop_nulls": lambda lf: lf.drop_nulls(),
    "drop_nans": lambda lf: lf.drop_nans(),
    "fill_null": lambda lf: lf.fill_null(0),
    "fill_nan": lambda lf: lf.fill_nan(0),
    "interpolate": lambda lf: lf.interpolate(),
    "join": lambda lf: lf.join(lf, on="x"),
    "join_asof": lambda lf: lf.sort("x").join_asof(lf.sort("x"), on="x"),
    "join_where": lambda lf: lf.join_where(lf, pl.col("x") < pl.col("x_right")),
    "merge_sorted": lambda lf: lf.sort("x").merge_sorted(lf.sort("x"), key="x"),
    "update": lambda lf: lf.update(lf, on="x"),
    "count": lambda lf: lf.count(),
    "max": lambda lf: lf.max(),
    "mean": lambda lf: lf.mean(),
    "median": lambda lf: lf.median(),
    "min": lambda lf: lf.min(),
    "null_count": lambda lf: lf.null_count(),
    "quantile": lambda lf: lf.quantile(0.5),
    "std": lambda lf: lf.std(),
    "sum": lambda lf: lf.sum(),
    "var": lambda lf: lf.var(),
    "cache": lambda lf: lf.cache(),
    "lazy": lambda lf: lf.lazy(),
    "inspect": lambda lf: lf.inspect(),
    "clone": lambda lf: lf.clone(),
    "clear": lambda lf: lf.clear(),
    "explode": lambda lf: tbl(pl.DataFrame({"a": [[1, 2]]})).lazy().explode("a"),
    "unpivot": lambda lf: lf.unpivot(on=["x", "y"], index="g"),
    "unnest": lambda lf: lf.with_columns(s=pl.struct("x", "y")).select("s").unnest("s"),
    "match_to_schema": lambda lf: lf.match_to_schema(lf.collect_schema()),
    "sql": lambda lf: lf.sql("SELECT * FROM self"),
    "pipe": lambda lf: lf.pipe(lambda x: x.head(1)),
    "pipe_with_schema": lambda lf: lf.pipe_with_schema(lambda x, schema: x.head(1)),
    "map_batches": lambda lf: lf.map_batches(lambda x: x.head(1)),
}


DF_METHODS["unnest"] = lambda d: (
    d.with_columns(s=pl.struct("x", "y")).select("s").unnest("s")
)

DF_METHODS["upsample"] = lambda d: tbl(
    pl.DataFrame(
        {
            "t": pl.datetime_range(
                pl.datetime(2024, 1, 1),
                pl.datetime(2024, 1, 4),
                interval="1d",
                eager=True,
            ),
            "v": [1, 2, 3, 4],
        }
    )
).upsample("t", every="1d")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_curated_df_methods_preserve_subclass(sub_df: DataFrame):
    failures: list[str] = []
    for name, fn in sorted(DF_METHODS.items()):
        try:
            result = fn(sub_df)
        except Exception as e:  # noqa: BLE001
            failures.append(f"  {name}: call failed ({type(e).__name__}: {e})")
            continue
        if not isinstance(result, DataFrame):
            failures.append(
                f"  {name}: returned {type(result).__module__}.{type(result).__name__}"
            )
    assert not failures, "DataFrame methods leaked subclass:\n" + "\n".join(failures)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_curated_lf_methods_preserve_subclass(lf: LazyFrame):
    failures: list[str] = []
    for name, fn in sorted(LF_METHODS.items()):
        try:
            result = fn(lf)
        except Exception as e:  # noqa: BLE001
            failures.append(f"  {name}: call failed ({type(e).__name__}: {e})")
            continue
        if not isinstance(result, LazyFrame):
            failures.append(
                f"  {name}: returned {type(result).__module__}.{type(result).__name__}"
            )
    assert not failures, "LazyFrame methods leaked subclass:\n" + "\n".join(failures)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_lf_materializing_methods_return_hea_dataframe(lf: LazyFrame):
    """LazyFrame methods that materialize must return ``hea.tidy.DataFrame``.
    (`polars/lazyframe/frame.py:2510`). ``describe`` materializes too:
    despite living on LazyFrame it returns a DataFrame.
    """
    out = lf.collect()
    assert isinstance(out, DataFrame), (
        f"lf.collect() returned {type(out).__module__}.{type(out).__name__}"
    )

    out2 = (
        lf.filter(pl.col("x") > 0).with_columns(z=pl.col("x") + pl.col("y")).collect()
    )
    assert isinstance(out2, DataFrame)

    out3 = lf.describe()
    assert isinstance(out3, DataFrame)


def _public_callables(cls) -> set[str]:
    return {
        name
        for name in dir(cls)
        if not name.startswith("_") and callable(getattr(cls, name, None))
    }


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_df_method_coverage():
    """Every public ``pl.DataFrame`` method must be categorized."""
    public = _public_callables(pl.DataFrame)
    categorized = set(DF_METHODS) | DF_NON_DF | DF_ALLOWLIST
    uncategorized = public - categorized
    stale = categorized - public  # entries we list but polars no longer has
    msgs = []
    if uncategorized:
        msgs.append(
            "polars added new pl.DataFrame methods that aren't categorized:\n"
            f"  {sorted(uncategorized)}\n"
            "Add to DF_METHODS (returns DataFrame), DF_NON_DF (doesn't), or DF_ALLOWLIST."
        )
    if stale:
        msgs.append(
            f"Categorized methods that no longer exist on pl.DataFrame: {sorted(stale)}"
        )
    assert not msgs, "\n".join(msgs)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_lf_method_coverage():
    public = _public_callables(pl.LazyFrame)
    categorized = set(LF_METHODS) | LF_NON_DF | LF_ALLOWLIST
    uncategorized = public - categorized
    stale = categorized - public
    msgs = []
    if uncategorized:
        msgs.append(
            "polars added new pl.LazyFrame methods that aren't categorized:\n"
            f"  {sorted(uncategorized)}\n"
            "Add to LF_METHODS (returns LazyFrame), LF_NON_DF (doesn't), or LF_ALLOWLIST."
        )
    if stale:
        msgs.append(
            f"Categorized methods that no longer exist on pl.LazyFrame: {sorted(stale)}"
        )
    assert not msgs, "\n".join(msgs)


SERIES_METHODS = {
    "head": lambda s: s.head(2),
    "tail": lambda s: s.tail(2),
    "limit": lambda s: s.limit(2),
    "slice": lambda s: s.slice(0, 2),
    "filter": lambda s: s.filter(s > 1),
    "sort": lambda s: s.sort(),
    "cast": lambda s: s.cast(pl.Float64),
    "clear": lambda s: s.clear(),
    "clone": lambda s: s.clone(),
    "rechunk": lambda s: s.rechunk(),
    "shrink_to_fit": lambda s: s.shrink_to_fit(),
    "extend": lambda s: s.clone().extend(s),
    "append": lambda s: s.clone().append(s),
    "unique": lambda s: s.unique(),
    "reverse": lambda s: s.reverse(),
    "drop_nulls": lambda s: s.drop_nulls(),
    "fill_null": lambda s: s.fill_null(0),
    "shift": lambda s: s.shift(1),
    "top_k": lambda s: s.top_k(2),
    "bottom_k": lambda s: s.bottom_k(2),
    "sample": lambda s: s.sample(n=2, seed=0),
    "gather_every": lambda s: s.gather_every(2),
    "abs": lambda s: s.abs(),
    "sin": lambda s: s.cast(pl.Float64).sin(),
    "cum_sum": lambda s: s.cum_sum(),
    "rolling_mean": lambda s: s.rolling_mean(2),
    "diff": lambda s: s.diff(),
    "round": lambda s: s.cast(pl.Float64).round(),
    "is_null": lambda s: s.is_null(),
    "is_unique": lambda s: s.is_unique(),
    "rank": lambda s: s.rank(),
    "set": lambda s: s.set(pl.Series([True] + [False] * 5), 99),
    "shrink_dtype": lambda s: s.shrink_dtype(),
    "not_": lambda s: Series("b", [True, False, True]).not_(),
    "eq": lambda s: s.eq(s),
    "eq_missing": lambda s: s.eq_missing(s),
    "ne": lambda s: s.ne(s),
    "ne_missing": lambda s: s.ne_missing(s),
    "ge": lambda s: s.ge(2),
    "gt": lambda s: s.gt(2),
    "le": lambda s: s.le(2),
    "lt": lambda s: s.lt(2),
    "is_close": lambda s: s.cast(pl.Float64).is_close(2.0),
    "arg_true": lambda s: Series("b", [True, False, True]).arg_true(),
    "pow": lambda s: s.pow(2),
    "backward_fill": lambda s: Series("x", [1, None, 3]).backward_fill(),
    "forward_fill": lambda s: Series("x", [1, None, 3]).forward_fill(),
    "set_sorted": lambda s: s.set_sorted(),
}

SERIES_DF_METHODS = {
    "to_frame": lambda s: s.to_frame(),
    "to_dummies": lambda s: s.to_dummies(),
    "value_counts": lambda s: s.value_counts(),
    "hist": lambda s: s.cast(pl.Float64).hist(),
    "describe": lambda s: s.describe(),
}


SERIES_NON_S: set[str] = {
    "all",
    "any",
    "approx_n_unique",
    "approx_quantile",
    "arg_max",
    "arg_min",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "count",
    "dot",
    "entropy",
    "estimated_size",
    "first",
    "has_nulls",
    "index_of",
    "is_empty",
    "is_sorted",
    "item",
    "kurtosis",
    "last",
    "len",
    "max",
    "mean",
    "median",
    "min",
    "n_chunks",
    "n_unique",
    "nan_max",
    "nan_min",
    "null_count",
    "product",
    "quantile",
    "search_sorted",
    "skew",
    "std",
    "sum",
    "var",
    "chunk_lengths",
    "equals",
    "get_chunks",
    "to_arrow",
    "to_init_repr",
    "to_jax",
    "to_list",
    "to_numpy",
    "to_pandas",
    "to_torch",
    "alias",
    "rename",
    "map_elements",
    "scatter",
    "is_between",
    "new_from_index",
    "reshape",
    "zip_with",
    "rolling_map",
    "cumulative_eval",
    "sql",
    "implode",
    "max_by",
    "min_by",
}


def _series_auto_wrapped_methods() -> set[str]:
    """Names of pl.Series methods that are auto-wrapped at hea import time."""
    from polars.series.utils import _is_empty_method, _undecorated

    out: set[str] = set()
    for name in dir(pl.Series):
        if name.startswith("_"):
            continue
        attr = pl.Series.__dict__.get(name)
        if (
            attr
            and hasattr(attr, "__wrapped__")
            and _is_empty_method(_undecorated(attr))
        ):
            out.add(name)
    out |= {"set", "shrink_dtype"}  # explicit wrap_s sites
    return out


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_curated_series_methods_preserve_subclass(s: Series):
    failures: list[str] = []
    for name, fn in sorted(SERIES_METHODS.items()):
        try:
            result = fn(s)
        except Exception as e:  # noqa: BLE001
            failures.append(f"  {name}: call failed ({type(e).__name__}: {e})")
            continue
        if not isinstance(result, Series):
            failures.append(
                f"  {name}: returned {type(result).__module__}.{type(result).__name__}"
            )
    assert not failures, "Series methods leaked subclass:\n" + "\n".join(failures)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_series_methods_returning_dataframe(s: Series):
    """Series methods like ``to_frame`` / ``to_dummies`` / ``value_counts`` /
    ``hist`` / ``describe`` materialize to DataFrame — must return ``hea.tidy.DataFrame``."""
    failures: list[str] = []
    for name, fn in sorted(SERIES_DF_METHODS.items()):
        try:
            result = fn(s)
        except Exception as e:  # noqa: BLE001
            failures.append(f"  {name}: call failed ({type(e).__name__}: {e})")
            continue
        if not isinstance(result, DataFrame):
            failures.append(
                f"  {name}: returned {type(result).__module__}.{type(result).__name__}"
            )
    assert not failures, "Series→DataFrame methods leaked:\n" + "\n".join(failures)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_df_series_returning_methods_return_hea_series(sub_df: DataFrame):
    """``df.get_column(...)``, ``df["x"]``, ``df.to_series(...)``, the
    ``*_horizontal`` family, ``fold``, ``hash_rows``, ``is_duplicated``,
    ``is_unique``, ``drop_in_place``, ``to_struct`` must return ``hea.tidy.Series``."""
    df_num = sub_df.select("x", "y").cast({pl.Int64: pl.Float64})
    cases = [
        ("get_column", lambda: sub_df.get_column("x")),
        ("to_series", lambda: sub_df.to_series(0)),
        ("__getitem__", lambda: sub_df["x"]),
        ("min_horizontal", lambda: df_num.min_horizontal()),
        ("max_horizontal", lambda: df_num.max_horizontal()),
        ("mean_horizontal", lambda: df_num.mean_horizontal()),
        ("sum_horizontal", lambda: df_num.sum_horizontal()),
        ("fold", lambda: df_num.fold(lambda a, b: a + b)),
        ("hash_rows", lambda: sub_df.hash_rows()),
        ("is_duplicated", lambda: sub_df.is_duplicated()),
        ("is_unique", lambda: sub_df.is_unique()),
        ("drop_in_place", lambda: sub_df.clone().drop_in_place("y")),
        ("to_struct", lambda: sub_df.to_struct()),
    ]
    failures: list[str] = []
    for name, fn in cases:
        try:
            result = fn()
        except Exception as e:  # noqa: BLE001
            failures.append(f"  {name}: call failed ({type(e).__name__}: {e})")
            continue
        if not isinstance(result, Series):
            failures.append(
                f"  {name}: returned {type(result).__module__}.{type(result).__name__}"
            )
    assert not failures, "DataFrame Series-returning methods leaked:\n" + "\n".join(
        failures
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_series_chain_round_trip(s: Series):
    """End-to-end: hea.tidy.Series → hea.tidy.Series → hea.tidy.DataFrame stays in hea-land."""
    out = s.filter(s > 1).unique().to_frame()
    assert isinstance(out, DataFrame)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_series_method_coverage():
    """Every public ``pl.Series`` method must be categorized."""
    public = _public_callables(pl.Series)
    auto_wrapped = _series_auto_wrapped_methods()
    categorized = (
        set(SERIES_METHODS) | auto_wrapped | set(SERIES_DF_METHODS) | SERIES_NON_S
    )
    uncategorized = public - categorized
    stale = (
        categorized - public - auto_wrapped
    )  # auto_wrapped may include names not in public if polars hides them
    stale -= (
        set(SERIES_METHODS) & auto_wrapped
    )  # SERIES_METHODS overlaps with auto_wrapped intentionally
    msgs = []
    if uncategorized:
        msgs.append(
            "Uncategorized pl.Series public methods:\n"
            f"  {sorted(uncategorized)}\n"
            "Add to SERIES_METHODS (returns Series), SERIES_DF_METHODS "
            "(returns DataFrame), or SERIES_NON_S (returns something else)."
        )
    if stale:
        msgs.append(f"Stale entries (no longer on pl.Series): {sorted(stale)}")
    assert not msgs, "\n".join(msgs)


# ---------------------------------------------------------------------------
# Tests for ``hea.dataframe`` two-table verbs (r4ds chapter 19).
#
# Mirrors the joins chapter in *R for Data Science* (2e): mutating joins,
# filtering joins, cross joins, and non-equi / rolling / overlap joins.


@pytest.fixture
def flights2():
    """Minimal stand-in for ``flights2`` from r4ds ch19."""
    return DataFrame(
        {
            "year": [2013, 2013, 2013, 2013, 2013],
            "origin": ["EWR", "LGA", "JFK", "JFK", "LGA"],
            "dest": ["IAH", "IAH", "MIA", "BQN", "ATL"],
            "tailnum": ["N14228", "N24211", "N619AA", "N804JB", "N668DN"],
            "carrier": ["UA", "UA", "AA", "B6", "DL"],
        }
    )


@pytest.fixture
def airlines():
    return DataFrame(
        {
            "carrier": ["UA", "AA", "B6", "DL", "WN"],
            "name": [
                "United Air Lines Inc.",
                "American Airlines Inc.",
                "JetBlue Airways",
                "Delta Air Lines Inc.",
                "Southwest Airlines Co.",
            ],
        }
    )


@pytest.fixture
def airports():
    return DataFrame(
        {
            "faa": ["EWR", "JFK", "LGA", "IAH", "ATL"],
            "name_airport": [
                "Newark Liberty Intl",
                "John F Kennedy Intl",
                "La Guardia",
                "George Bush Intl",
                "Hartsfield Jackson",
            ],
        }
    )


@pytest.fixture
def planes():
    """Has a ``year`` column that collides with flights2."""
    return DataFrame(
        {
            "tailnum": ["N14228", "N24211", "N619AA", "N804JB", "N668DN"],
            "year": [1999, 1998, 1990, 2012, 1991],
            "type": ["Fixed wing"] * 5,
        }
    )


@pytest.fixture
def parties():
    """4 quarterly parties with dates + the surrounding date window."""
    return DataFrame(
        {
            "q": [1, 2, 3, 4],
            "party": [
                _dt.date(2022, 1, 10),
                _dt.date(2022, 4, 4),
                _dt.date(2022, 7, 11),
                _dt.date(2022, 10, 3),
            ],
            "start": [
                _dt.date(2022, 1, 1),
                _dt.date(2022, 4, 4),
                _dt.date(2022, 7, 11),
                _dt.date(2022, 10, 3),
            ],
            "end": [
                _dt.date(2022, 4, 3),
                _dt.date(2022, 7, 10),
                _dt.date(2022, 10, 2),
                _dt.date(2022, 12, 31),
            ],
        }
    )


@pytest.fixture
def employees():
    return DataFrame(
        {
            "name": ["Alice", "Bob", "Carl", "Dora"],
            "birthday": [
                _dt.date(2022, 2, 15),
                _dt.date(2022, 4, 3),
                _dt.date(2022, 8, 1),
                _dt.date(2022, 11, 5),
            ],
        }
    )


def test_left_join_natural_uses_shared_columns(flights2, airlines):
    """``left_join(other)`` joins on every shared column name (here: ``carrier``)."""
    out = flights2.left_join(airlines)
    assert isinstance(out, DataFrame)
    assert "name" in out.columns
    assert out.height == flights2.height
    assert out["name"].to_list() == [
        "United Air Lines Inc.",
        "United Air Lines Inc.",
        "American Airlines Inc.",
        "JetBlue Airways",
        "Delta Air Lines Inc.",
    ]


def test_natural_join_with_no_shared_cols_raises(flights2):
    other = DataFrame({"zzz": [1, 2, 3]})
    with pytest.raises(ValueError, match="No shared column names"):
        flights2.left_join(other)


def test_natural_join_emits_dplyr_info_message(flights2, airlines, capsys):
    """Natural join prints ``Joining with `by = join_by(...)``` to stderr,
    mirroring dplyr's diagnostic — so over-joining on extra shared
    columns (e.g. ``year`` in flights/planes) is visible."""
    flights2.left_join(airlines)
    msg = capsys.readouterr().err
    assert "Joining with `by = join_by(" in msg
    assert "'carrier'" in msg


def test_explicit_by_does_not_emit_message(flights2, airlines, capsys):
    """When the user passes ``by=`` (or ``join_by(...)``) explicitly, no
    info message — they already know what they're joining on."""
    flights2.left_join(airlines, "carrier")
    assert capsys.readouterr().err == ""


def test_natural_join_auto_casts_numeric_keys(capsys):
    """i64 + f64 on the same key name → both cast to f64 (matches
    dplyr's implicit numeric coercion; polars alone would SchemaError)."""
    left = DataFrame({"k": pl.Series([1, 2, 3], dtype=pl.Int64), "x": ["a", "b", "c"]})
    right = DataFrame(
        {"k": pl.Series([1.0, 2.0, 4.0], dtype=pl.Float64), "y": ["p", "q", "r"]}
    )
    out = left.left_join(right)
    assert out["x"].to_list() == ["a", "b", "c"]
    assert out["y"].to_list() == ["p", "q", None]
    assert out.schema["k"] == pl.Float64


def test_explicit_by_also_auto_casts_numeric_keys():
    """Auto-cast applies to explicit ``by=`` too — the user named the
    keys, they expect the join to work even if dtypes differ."""
    left = DataFrame({"k": pl.Series([1, 2, 3], dtype=pl.Int32)})
    right = DataFrame({"k": pl.Series([1, 2], dtype=pl.Int64), "y": ["p", "q"]})
    out = left.left_join(right, "k")
    assert out["y"].to_list() == ["p", "q", None]


def test_non_numeric_mismatch_still_errors():
    """Non-numeric type mismatches (e.g. string vs int) aren't coerced
    — let polars surface the SchemaError."""
    left = DataFrame({"k": ["1", "2", "3"]})
    right = DataFrame({"k": [1, 2], "y": ["p", "q"]})
    with pytest.raises(Exception, match="(?i)schema|type|cast"):
        left.left_join(right, "k")


def test_left_join_by_string(flights2, planes):
    """``by="tailnum"`` — explicit single-column equi join."""
    out = flights2.left_join(planes, "tailnum")
    assert "tailnum" in out.columns
    assert "year.x" in out.columns
    assert "year.y" in out.columns
    assert "year" not in out.columns


def test_left_join_by_list(flights2):
    """``by=[...]`` — explicit multi-column equi join."""
    other = DataFrame(
        {
            "origin": ["EWR", "JFK"],
            "dest": ["IAH", "MIA"],
            "miles": [1400, 1090],
        }
    )
    out = flights2.left_join(other, ["origin", "dest"])
    assert out["miles"].to_list() == [1400, None, 1090, None, None]


def test_left_join_by_dict_renames(flights2, airports):
    """``by={left: right}`` — dict form maps unequal column names."""
    out = flights2.left_join(airports, {"dest": "faa"})
    assert "name_airport" in out.columns
    assert "faa" not in out.columns


def test_left_join_join_by_string_arg(flights2, planes):
    """``join_by("tailnum")`` — same as by= but routed via join_by()."""
    out = flights2.left_join(planes, join_by("tailnum"))
    assert "year.x" in out.columns and "year.y" in out.columns


def test_left_join_join_by_eq_rename(flights2, airports):
    """``join_by(col("dest") == col("faa"))`` — equality with rename."""
    out = flights2.left_join(airports, join_by(col("dest") == col("faa")))
    assert "name_airport" in out.columns
    assert "faa" not in out.columns
    assert out.height == flights2.height


def test_keep_false_drops_right_key(flights2, airports):
    out = flights2.left_join(airports, {"dest": "faa"}, keep=False)
    assert "faa" not in out.columns
    assert "dest" in out.columns


def test_keep_true_keeps_both_keys(flights2, airports):
    out = flights2.left_join(airports, {"dest": "faa"}, keep=True)
    assert "faa" in out.columns
    assert "dest" in out.columns


def test_suffix_default_is_dplyr_two_sided(flights2, planes):
    out = flights2.left_join(planes, "tailnum")
    assert "year.x" in out.columns
    assert "year.y" in out.columns


def test_suffix_custom(flights2, planes):
    out = flights2.left_join(planes, "tailnum", suffix=("_l", "_r"))
    assert "year_l" in out.columns
    assert "year_r" in out.columns


def test_inner_join_drops_unmatched():
    a = DataFrame({"k": [1, 2, 3], "x": ["a", "b", "c"]})
    b = DataFrame({"k": [1, 2, 4], "y": ["p", "q", "r"]})
    out = a.inner_join(b, "k")
    assert out["k"].to_list() == [1, 2]


def test_right_join_keeps_right_unmatched():
    a = DataFrame({"k": [1, 2, 3], "x": ["a", "b", "c"]})
    b = DataFrame({"k": [1, 2, 4], "y": ["p", "q", "r"]})
    out = a.right_join(b, "k")
    assert sorted(out["k"].to_list()) == [1, 2, 4]
    assert out.height == 3


def test_full_join_keeps_all_unmatched():
    a = DataFrame({"k": [1, 2, 3], "x": ["a", "b", "c"]})
    b = DataFrame({"k": [1, 2, 4], "y": ["p", "q", "r"]})
    out = a.full_join(b, "k")
    assert sorted(out["k"].to_list()) == [1, 2, 3, 4]


def test_semi_join_keeps_left_columns_only(airports, flights2):
    """``semi_join`` filters left to rows matching right, no right cols added."""
    out = airports.semi_join(flights2, join_by(col("faa") == col("origin")))
    assert set(out.columns) == set(airports.columns)
    assert sorted(out["faa"].to_list()) == ["EWR", "JFK", "LGA"]


def test_anti_join_returns_left_with_no_match(flights2, airports):
    out = flights2.anti_join(airports, join_by(col("dest") == col("faa")))
    assert set(out["dest"].to_list()) == {"MIA", "BQN"}


def test_cross_join_yields_cartesian_product():
    df = DataFrame({"name": ["John", "Simon", "Tracy", "Max"]})
    out = df.cross_join(df)
    assert out.height == 16
    assert "name.x" in out.columns and "name.y" in out.columns


def test_non_equi_self_join_inequality():
    df = DataFrame({"id": [1, 2, 3, 4], "name": ["John", "Simon", "Tracy", "Max"]})
    out = df.inner_join(df, join_by(col("id") < col("id")))
    assert out.height == 6
    assert "id.x" in out.columns and "id.y" in out.columns
    pairs = list(zip(out["id.x"].to_list(), out["id.y"].to_list()))
    assert all(a < b for a, b in pairs)


def test_non_equi_left_join_not_implemented():
    df = DataFrame({"id": [1, 2, 3]})
    with pytest.raises(NotImplementedError, match="non-equi"):
        df.left_join(df, join_by(col("id") < col("id")))


def test_closest_backward_rolling_join(employees, parties):
    """``closest(birthday >= party)`` → largest party date ≤ birthday."""
    out = employees.left_join(
        parties.select("q", "party"),
        join_by(closest(col("birthday") >= col("party"))),
    )
    result = {name: q for name, q in zip(out["name"].to_list(), out["q"].to_list())}
    assert result == {"Alice": 1, "Bob": 1, "Carl": 3, "Dora": 4}


def test_closest_forward_rolling_join():
    """``closest(x <= y)`` → smallest right value ≥ left."""
    left = DataFrame({"t": [1, 3, 5, 7]})
    right = DataFrame({"u": [2, 4, 8], "label": ["a", "b", "c"]})
    out = left.left_join(right, join_by(closest(col("t") <= col("u"))))
    assert out["u"].to_list() == [2, 4, 8, 8]
    assert out["label"].to_list() == ["a", "b", "c", "c"]


def test_closest_with_equi_grouping():
    """closest() + equi key partitions the asof per group."""
    left = DataFrame({"g": ["a", "a", "b"], "t": [1, 4, 1]})
    right = DataFrame({"g": ["a", "a", "b"], "u": [0, 3, 2], "lab": ["x", "y", "z"]})
    out = left.left_join(right, join_by("g", closest(col("t") >= col("u"))))
    assert out["lab"].to_list() == ["x", "y", None]


def test_closest_rejects_non_inequality():
    with pytest.raises(ValueError, match="binary inequality"):
        closest(pl.lit(True))


def test_between_overlap_join(employees, parties):
    out = employees.inner_join(
        parties,
        join_by(between(col("birthday"), col("start"), col("end"))),
    )
    assert out.height == 4
    result = {name: q for name, q in zip(out["name"].to_list(), out["q"].to_list())}
    assert result == {"Alice": 1, "Bob": 1, "Carl": 3, "Dora": 4}


def test_overlaps_helper_finds_overlapping_intervals():
    left = DataFrame(
        {
            "a": ["A", "B"],
            "a_lo": [_dt.date(2022, 1, 1), _dt.date(2022, 5, 1)],
            "a_hi": [_dt.date(2022, 3, 15), _dt.date(2022, 8, 15)],
        }
    )
    right = DataFrame(
        {
            "b": ["x", "y"],
            "b_lo": [_dt.date(2022, 3, 1), _dt.date(2022, 7, 1)],
            "b_hi": [_dt.date(2022, 4, 30), _dt.date(2022, 12, 31)],
        }
    )
    out = left.inner_join(right, join_by(overlaps("a_lo", "a_hi", "b_lo", "b_hi")))
    assert sorted(zip(out["a"].to_list(), out["b"].to_list())) == [
        ("A", "x"),
        ("B", "y"),
    ]


def test_within_helper_finds_contained_intervals():
    left = DataFrame({"a": ["A", "B"], "a_lo": [10, 20], "a_hi": [12, 50]})
    right = DataFrame({"b": ["x", "y"], "b_lo": [0, 0], "b_hi": [15, 100]})
    out = left.inner_join(right, join_by(within("a_lo", "a_hi", "b_lo", "b_hi")))
    assert sorted(zip(out["a"].to_list(), out["b"].to_list())) == [
        ("A", "x"),
        ("A", "y"),
        ("B", "y"),
    ]


def test_join_preserves_subclass(flights2, airlines):
    out = flights2.left_join(airlines)
    assert type(out) is DataFrame
    assert isinstance(out, pl.DataFrame)


def test_join_by_rejects_unsupported_arg():
    with pytest.raises(TypeError, match="unsupported arg type"):
        join_by(123)


def test_join_by_two_closests_disallowed():
    with pytest.raises(ValueError, match="only one closest"):
        join_by(
            closest(col("x") >= col("y")),
            closest(col("a") >= col("b")),
        )


def test_na_matches_invalid_value(flights2, airlines):
    with pytest.raises(ValueError, match="na_matches"):
        flights2.left_join(airlines, na_matches="bogus")


def test_suffix_must_be_two_tuple(flights2, airlines):
    with pytest.raises(TypeError, match="suffix"):
        flights2.left_join(airlines, suffix=".x")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ``hea`` carries ``DataFrame`` / ``LazyFrame`` / ``Series`` and four ``pl``
# sub-namespaces; ``hea.tidy`` carries the expression builders and constructors,
# ``hea.dtypes`` the datatypes, ``hea.io`` the readers and scanners.


def test_top_level_carries_no_polars_names():
    """No ``pl.__all__`` name outside the two allowlists resolves on ``hea``."""
    type_allowlist = {"DataFrame", "LazyFrame", "Series"}
    sub_namespace_allowlist = {"api", "exceptions", "plugins", "selectors"}
    for name in pl.__all__:
        if name in sub_namespace_allowlist | type_allowlist:
            continue
        assert not hasattr(hea, name), (
            f"hea.{name} leaked at top level — polars names should live "
            "in hea.tidy / hea.dtypes / hea.io instead"
        )


def test_top_level_data_classes_are_hea_subclasses():
    """``hea.DataFrame`` / ``hea.LazyFrame`` / ``hea.Series`` are the ``hea.tidy``
    subclasses of the ``pl`` classes."""
    assert hea.DataFrame is hea.tidy.DataFrame
    assert hea.LazyFrame is hea.tidy.LazyFrame
    assert hea.Series is hea.tidy.Series
    assert hea.DataFrame is not pl.DataFrame
    assert hea.LazyFrame is not pl.LazyFrame
    assert hea.Series is not pl.Series
    assert issubclass(hea.DataFrame, pl.DataFrame)
    assert issubclass(hea.LazyFrame, pl.LazyFrame)
    assert issubclass(hea.Series, pl.Series)


def test_polars_sub_namespaces_are_re_exported():
    assert hea.selectors is pl.selectors
    assert hea.api is pl.api
    assert hea.exceptions is pl.exceptions
    assert hea.plugins is pl.plugins


@pytest.mark.parametrize(
    "name",
    [
        "col",
        "lit",
        "when",
        "coalesce",
        "concat_str",
        "concat_list",
        "all_horizontal",
        "any_horizontal",
        "min_horizontal",
        "max_horizontal",
        "mean_horizontal",
        "sum_horizontal",
        "Expr",
        "Schema",
    ],
)
def test_tidy_re_exports_polars_expr(name):
    """``hea.tidy`` re-exports each ``name`` unwrapped."""
    assert getattr(hea.tidy, name) is getattr(pl, name)


def test_tidy_dataframe_is_hea_subclass():
    assert hea.tidy.DataFrame is not pl.DataFrame
    assert issubclass(hea.tidy.DataFrame, pl.DataFrame)


def test_tidy_lazyframe_is_hea_subclass():
    assert hea.tidy.LazyFrame is not pl.LazyFrame
    assert issubclass(hea.tidy.LazyFrame, pl.LazyFrame)


def test_tidy_series_is_hea_subclass():
    assert hea.tidy.Series is not pl.Series
    assert issubclass(hea.tidy.Series, pl.Series)


def test_tidy_exclude_extends_polars_exclude():
    """``hea.tidy.exclude`` matches ``pl.exclude`` on a name and takes a
    ``hea.tidy.DataFrame`` column slice."""
    df = hea.tidy.DataFrame({"a": [1], "b": [2], "c": [3]})
    assert (
        df.select(hea.tidy.exclude("a")).columns == df.select(pl.exclude("a")).columns
    )
    assert df.select(hea.tidy.exclude(df["a":"b"])).columns == ["c"]


def test_tidy_n_and_n_distinct_alias_polars():
    """``hea.tidy.n`` is ``pl.len`` and ``hea.tidy.n_distinct`` is ``pl.n_unique``."""
    assert hea.tidy.n is pl.len
    assert hea.tidy.n_distinct is pl.n_unique
    df = hea.tidy.DataFrame(
        {
            "dest": ["A", "A", "B", "B", "B"],
            "carrier": ["UA", "DL", "UA", "UA", "AA"],
        }
    )
    out = (
        df.group_by("dest")
        .summarize(rows=hea.tidy.n(), carriers=hea.tidy.n_distinct("carrier"))
        .arrange("dest")
    )
    assert out["rows"].to_list() == [2, 3]
    assert out["carriers"].to_list() == [2, 2]


@pytest.mark.parametrize(
    "name",
    [
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "Float32",
        "Float64",
        "Boolean",
        "String",
        "Utf8",
        "Date",
        "Datetime",
        "Duration",
        "Time",
        "Categorical",
        "Enum",
        "List",
        "Array",
        "Struct",
        "Object",
        "Null",
        "Decimal",
        "DataType",
    ],
)
def test_dtype_is_polars_dtype(name):
    assert getattr(hea.dtypes, name) is getattr(pl, name)


def test_dtypes_cover_every_polars_dtype():
    """``hea.dtypes`` re-exports every ``pl.DataType`` subclass in ``pl.__all__``."""
    names = [
        n
        for n in pl.__all__
        if isinstance(getattr(pl, n), type) and issubclass(getattr(pl, n), pl.DataType)
    ]
    missing = [n for n in names if getattr(hea.dtypes, n, None) is not getattr(pl, n)]
    assert not missing, f"hea.dtypes lacks polars dtypes: {missing}"


def test_constructors_return_hea_dataframe():
    cases = [
        ("from_dict", lambda: hea.tidy.from_dict({"x": [1, 2, 3]})),
        ("from_dicts", lambda: hea.tidy.from_dicts([{"x": 1}, {"x": 2}])),
        (
            "from_records",
            lambda: hea.tidy.from_records([(1, 2), (3, 4)], schema=["a", "b"]),
        ),
        (
            "concat",
            lambda: hea.tidy.concat(
                [
                    hea.tidy.from_dict({"x": [1]}),
                    hea.tidy.from_dict({"x": [2]}),
                ]
            ),
        ),
    ]
    for name, fn in cases:
        result = fn()
        assert isinstance(result, hea.tidy.DataFrame), (
            f"hea.tidy.{name}(...) returned {type(result).__module__}.{type(result).__name__}"
        )


def test_concat_polymorphic_lazyframe():
    lf = hea.tidy.from_dict({"x": [1, 2]}).lazy()
    out = hea.tidy.concat([lf, lf])
    assert isinstance(out, hea.tidy.LazyFrame)


def test_read_csv_returns_hea_dataframe(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,2\n3,4\n")
    df = hea.io.read_csv(str(p))
    assert isinstance(df, hea.tidy.DataFrame)


def test_scan_csv_returns_hea_lazyframe(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,2\n3,4\n")
    lf = hea.io.scan_csv(str(p))
    assert isinstance(lf, hea.tidy.LazyFrame)
    assert isinstance(lf.collect(), hea.tidy.DataFrame)


def test_read_parquet_returns_hea_dataframe(tmp_path):
    p = str(tmp_path / "x.parquet")
    hea.tidy.from_dict({"x": [1, 2, 3]}).write_parquet(p)
    df = hea.io.read_parquet(p)
    assert isinstance(df, hea.tidy.DataFrame)


def test_scan_parquet_returns_hea_lazyframe(tmp_path):
    p = str(tmp_path / "x.parquet")
    hea.tidy.from_dict({"x": [1, 2, 3]}).write_parquet(p)
    lf = hea.io.scan_parquet(p)
    assert isinstance(lf, hea.tidy.LazyFrame)


def test_io_covers_every_polars_reader_and_scanner():
    """``hea.io.__all__`` holds each ``read_*`` / ``scan_*`` name of ``pl.__all__``."""
    polars_io = {n for n in pl.__all__ if n.startswith(("read_", "scan_"))}
    missing = sorted(polars_io - set(hea.io.__all__))
    assert not missing, f"hea.io lacks polars readers/scanners: {missing}"


def test_merge_sorted_polymorphic():
    df = hea.tidy.from_dict({"x": [1, 3]}).sort("x")
    out = hea.tidy.merge_sorted([df, df], key="x")
    assert isinstance(out, hea.tidy.DataFrame)


def test_end_to_end_chain_stays_in_hea():
    """``collect()`` on a ``lazy()`` chain returns a ``hea.tidy.DataFrame``."""
    df = hea.tidy.from_dict({"g": ["a", "b", "a", "b"], "x": [1, 2, 3, 4]})
    out = (
        df.lazy()
        .filter(hea.tidy.col("x") > 1)
        .with_columns(z=hea.tidy.col("x") * 2)
        .group_by("g")
        .agg(hea.tidy.col("z").sum())
        .collect()
    )
    assert isinstance(out, hea.tidy.DataFrame)


def test_headerless_read_csv_uses_readr_names(tmp_path):
    """``hea.io.read_csv`` with ``col_names=False`` names the columns ``X1``…``Xn``."""
    p = tmp_path / "x.csv"
    p.write_text("a,b,c\n1,2,3\n")
    assert hea.io.read_csv(str(p), col_names=False).columns == ["X1", "X2", "X3"]
    assert hea.io.read_csv(str(p)).columns == ["a", "b", "c"]
    assert hea.io.read_csv(str(p), col_names=["p", "q", "r"]).columns == ["p", "q", "r"]


def test_read_csv_parses_doubles_as_readr(tmp_path):
    """A double column reads as vroom's ``bsd_strtod`` reads it: 18
    significant digits, the exponent clamped to 307, nulls kept; the same
    from a path, from text and with a decimal comma."""
    text = "x,y\n1.5e400,1\n5e-324,\n0.1234567890123456789,3\n"
    p = tmp_path / "x.csv"
    p.write_text(text)
    want = [1.5e308, 5e-307, 0.12345678901234568]
    for df in (hea.io.read_csv(str(p)), hea.io.read_csv(text)):
        assert df["x"].to_list() == want
        assert df["y"].to_list() == [1, None, 3]
    q = tmp_path / "c.csv"
    q.write_text("x;y\n1,5e2;a\n2,25;b\n")
    d = hea.io.read_csv(str(q), separator=";", decimal_comma=True)
    assert d["x"].to_list() == [150.0, 2.25]
    with pytest.warns(UserWarning, match="1 field"):
        d = hea.io.read_csv("x\n1.5\nInfinity\n", schema_overrides={"x": pl.Float64})
    assert d["x"].to_list() == [1.5, None]


def test_readr_readers_keep_readrs_defaults(tmp_path):
    """readr's defaults over polars: ``""`` and ``"NA"`` missing, fields
    trimmed outside and inside quotes, whitespace lines and comments
    dropped; ``read_tsv`` splits at tabs, ``read_delim`` keeps padding and
    guesses the delimiter, the same from a path as from text."""
    text = 'x, y\n1.5, "NA"\n  \nNA, " b "\n# c\n2,c # tail\n'
    p = tmp_path / "x.csv"
    p.write_text(text)
    for d in (hea.io.read_csv(text, comment="#"), hea.io.read_csv(str(p), comment="#")):
        assert d.columns == ["x", "y"]
        assert d["x"].to_list() == [1.5, None, 2.0]
        assert d["y"].to_list() == [None, "b", "c"]
    assert hea.io.read_csv("x\n1\n\n2\n\n")["x"].to_list() == [1, 2]
    assert hea.io.read_csv("x, y\n1, a \n", trim_ws=False).columns == ["x", " y"]
    assert hea.io.read_tsv("a\tb\n1\t x \n").row(0) == (1, "x")
    assert hea.io.read_delim("a|b\n1| x \n", "|").row(0) == (1, " x ")
    assert hea.io.read_delim("a;b\n1;x\n2;y\n").columns == ["a", "b"]


def test_lazy_group_by_order_matches_eager():
    """``lazy().group_by`` defaults ``maintain_order=True``."""
    df = hea.tidy.DataFrame({"g": ["b", "a", "c", "a"], "x": [1, 2, 3, 4]})
    eager = df.group_by("g").summarize(n=hea.tidy.n())["g"].to_list()
    runs = {
        tuple(df.lazy().group_by("g").agg(pl.len()).collect()["g"].to_list())
        for _ in range(8)
    }
    assert runs == {tuple(eager)}
    out = df.lazy().group_by("g", maintain_order=False).agg(pl.len()).collect()
    assert sorted(out["g"].to_list()) == ["a", "b", "c"]


def test_collect_batches_yields_hea_dataframes(tmp_path):
    """``collect_batches`` yields ``hea.tidy.DataFrame`` chunks."""
    p = tmp_path / "b.csv"
    p.write_text("a,b\n1,2\n3,4\n5,6\n")
    batches = list(hea.io.scan_csv(str(p)).collect_batches(chunk_size=1))
    assert batches, "collect_batches yielded nothing"
    for b in batches:
        assert isinstance(b, hea.tidy.DataFrame)
    assert batches[0].mutate(c=hea.tidy.col("a") * 2)["c"].to_list() == [
        batches[0]["a"][0] * 2
    ]


# ---------------------------------------------------------------------------
# Tests for ``hea.data`` — dataset loader and resolution logic.
#
# The dataset name → package resolution is the main thing to lock down:
#
# * If ``package=`` is omitted, hea searches the merged rdatasets +
#   bundled-``datasets/`` index. Unique name → loads it. Ambiguous →
#   raises with all candidates so the user can disambiguate. Missing →
#   raises with a clear "not found" before any doomed network call.
# * If ``package=`` is given but the index already shows the dataset
#   lives under different packages, raise immediately rather than
#   attempting a 404-bound GitHub download.


def test_data_unique_name_resolves_without_package():
    """Names that exist in exactly one package across rdatasets +
    bundled ``datasets/`` resolve without ``package=``.
    ``PlantGrowth`` is unique (R/datasets only), so this should just
    work."""
    pg = data("PlantGrowth")
    assert pg.height == 30
    assert "weight" in pg.columns and "group" in pg.columns


def test_data_ambiguous_name_raises_with_candidates():
    """When a name shows up in multiple packages, the error must list
    every candidate so the user can pick. ``CO2`` is in both R's
    built-in datasets and Stat2Data."""
    with pytest.raises(ValueError) as exc:
        data("CO2")
    msg = str(exc.value)
    assert "ambiguous" in msg
    assert "'R'" in msg
    assert "'Stat2Data'" in msg
    assert "package=" in msg


def test_data_missing_name_raises_clearly():
    """A name that exists nowhere should raise immediately with a
    helpful message — no network round-trip, no doomed download."""
    with pytest.raises(ValueError, match="not found"):
        data("xyz_definitely_not_a_real_dataset_42")


def test_data_explicit_package_mismatch_raises_before_download():
    """When the user passes a ``package=`` but the local index shows
    the dataset is in *different* package(s), we must raise before
    attempting a GitHub round-trip. Pre-fix this 404'd silently with
    a confusing urllib stack trace.
    """
    with pytest.raises(ValueError) as exc:
        data("iris", package="faraway")
    msg = str(exc.value)
    assert "not in package 'faraway'" in msg
    assert "'R'" in msg


def test_data_explicit_package_match_still_works():
    """Passing ``package=`` for a real (name, package) pair loads the
    dataset — auto-resolution does not shadow an explicit lookup."""
    gala = data("gala", package="faraway")
    assert gala.height == 30
    assert "Species" in gala.columns


def test_dataset_index_merges_rdatasets_and_bundled():
    """The index should include datasets from both sources. Spot-check:
    ``faraway`` is only in our bundled tree (faraway isn't in
    rdatasets), and ``MASS`` items are in rdatasets."""
    idx = _dataset_index()
    assert "gavote" in idx
    assert "faraway" in idx["gavote"]
    assert "Boston" in idx
    assert "MASS" in idx["Boston"]


def test_dataset_index_aliases_datasets_to_R():
    """rdatasets calls R's built-in package ``datasets``; hea calls it
    ``R`` everywhere (matches our ``datasets/R/`` directory). The
    index must use the ``R`` alias, not the raw ``datasets`` label.
    """
    idx = _dataset_index()
    pkgs = idx.get("iris", [])
    assert "R" in pkgs
    assert "datasets" not in pkgs


def test_missing_data_extra_says_what_to_install():
    """``rdatasets``/``pyarrow`` live behind ``hea[data]``, so every failure that
    a missing extra can cause has to name the extra.
    """
    from hea import io

    assert "hea[data]" in io._DATA_EXTRA_HINT

    with mock.patch.object(io, "_have_rdatasets", return_value=False):
        with pytest.raises(ValueError, match=r"hea\[data\]"):
            io.data("definitely-not-a-dataset-name")
        with pytest.raises(ValueError, match=r"hea\[data\]"):
            io.data("iris", package="not-a-package-either")

    with mock.patch.object(io, "_have_rdatasets", return_value=True):
        with pytest.raises(ValueError) as ei:
            io.data("definitely-not-a-dataset-name")
        assert "hea[data]" not in str(ei.value)


def test_from_pandas_translates_the_pyarrow_error():
    """polars' "pyarrow is required" is accurate but says nothing about hea."""
    from hea import io

    class _Boom:
        pass

    with mock.patch.object(
        io.pl, "from_pandas", side_effect=ImportError("pyarrow is required for ...")
    ):
        with pytest.raises(ImportError, match=r"hea\[data\]") as ei:
            io._from_pandas(_Boom())
        assert "pyarrow is required" in str(ei.value)  # upstream's text is kept

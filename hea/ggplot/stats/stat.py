"""Base :class:`Stat` — transforms layer data before geoms see it.

ggplot2's flow (``Layer$compute_statistic``): ``setup_params`` and
``setup_data`` once over the layer's data, then ``compute_layer`` drops the
missing values and runs ``compute_panel`` on each panel, which splits on
``group`` and dispatches each group to ``compute_group``. Subclasses
typically override only ``compute_group``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import polars as pl

from .._util import cli_collapse, remove_missing, snakeize, vec_rbind0, with_parent


@dataclass
class Stat:
    # ggplot2's declarations: the aesthetics the stat needs (``"x|y"`` for
    # either), the ones whose missing values it also drops, and its
    # ``default_aes`` computed ``after_stat()`` (aesthetic to expression),
    # which ``Layer$map_statistic`` evaluates and, unless ``retransform`` is
    # false, transforms.
    required_aes: ClassVar[tuple[str, ...]] = ()
    non_missing_aes: ClassVar[tuple[str, ...]] = ()
    # the columns ``compute_group`` is expected to drop, so that their
    # varying within a group is no cause for compute_panel's warning
    dropped_aes: ClassVar[tuple[str, ...]] = ()
    default_aes_after_stat: ClassVar[dict[str, str]] = {}
    # the names of ``default_aes`` entries that are constants (``NULL``,
    # ``NA``, ``1``), and the ``after_scale()`` ones (aesthetic to
    # expression), which ``map_statistic`` passes over but
    # ``aesthetics()`` counts as known and ``setup_plot_labels`` labels
    default_aes_constant: ClassVar[tuple[str, ...]] = ()
    default_aes_after_scale: ClassVar[dict[str, str]] = {}
    # computed variables that are R ordered factors (Enum columns), for
    # scale_type's "ordinal" when an after_stat() aesthetic is one of them
    ordered_vars: ClassVar[tuple[str, ...]] = ()
    retransform: ClassVar[bool] = True

    def snake_class(self) -> str:
        return snakeize(type(self).__name__)

    def aesthetics(self) -> list[str]:
        """``Stat$aesthetics``: the required aesthetics (each side of an
        ``"x|y"``), the defaults, the optional ones and ``group``."""
        out: list[str] = []
        for a in self.required_aes:
            for part in a.split("|"):
                if part not in out:
                    out.append(part)
        for a in (
            *self.default_aes_constant,
            *self.default_aes_after_stat,
            *self.default_aes_after_scale,
        ):
            if a not in out:
                out.append(a)
        out.extend(getattr(self, "optional_aes", ()))
        out.append("group")
        return out

    def layer_parameters(self) -> tuple[str, ...]:
        """``Stat$parameters(TRUE)``: ggplot2's list for the nearest class
        of the stat's that R has."""
        from .._parameters import PARAMETERS

        for cls in type(self).__mro__:
            if cls.__name__ in PARAMETERS:
                return PARAMETERS[cls.__name__]
        return ()

    def remove_missing(self, data: pl.DataFrame, na_rm: bool) -> pl.DataFrame:
        """The ``remove_missing(finite = TRUE)`` that opens ggplot2's
        ``Stat$compute_layer`` (stat-.R:188-206), once per layer: rows with
        a non-finite value in a required aesthetic the data has (each of
        ``"x|y"``) or in a non-missing one."""
        alts = {a for r in self.required_aes for a in r.split("|")}
        required = [c for c in data.columns if c in alts]
        return remove_missing(
            data,
            na_rm,
            [*required, *self.non_missing_aes],
            self.snake_class(),
            finite=True,
        )

    def setup_params(self, data: pl.DataFrame, params: dict, panel_vars=()) -> dict:
        """ggplot2's ``Stat$setup_params``: once per layer, over the data of
        every panel (``panel_vars`` names the panel column), before
        ``compute_layer`` runs on each panel. Default: pass-through."""
        return params

    def setup_data(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        """ggplot2's ``Stat$setup_data``: once per layer, after
        ``setup_params``. Default: pass-through."""
        return data

    def compute_layer(self, data: pl.DataFrame, params: dict, dapply) -> pl.DataFrame:
        """``Stat$compute_layer`` past its checks and ``remove_missing``
        (which the build runs first): ``dapply(data, params, fn)`` runs
        ``fn`` on each panel's data (``PANEL`` included) with that panel's
        scales in ``params["scales"]`` and binds the results, as ggplot2's
        ``dapply(data, "PANEL", ...)``; here ``fn`` is :meth:`compute_panel`
        inside :meth:`try_fetch`."""
        return dapply(data, params, self.try_fetch(self.compute_panel))

    def try_fetch(self, fn):
        """``Stat$compute_layer``'s ``try_fetch`` around ``fn``: an error
        is the warning "Computation failed in `stat_x()`." (this stat's
        name) with the error as its cause, and no data. A
        ``NotImplementedError`` marks a path hea has not ported, where R
        computes, so it propagates."""

        def caught(data: pl.DataFrame, params: dict) -> pl.DataFrame:
            try:
                return fn(data, params)
            except NotImplementedError:
                raise
            except Exception as e:  # noqa: BLE001 (R catches every error)
                warnings.warn(
                    with_parent(f"Computation failed in `{self.snake_class()}()`.", e),
                    UserWarning,
                    stacklevel=4,
                )
                return pl.DataFrame()

        return caught

    def finish_layer(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        """ggplot2's ``Stat$finish_layer``: the stat's last change to the
        layer's data, after the scales are mapped and the geom's defaults
        filled in, with the parameters ``setup_params`` returned. Default:
        pass-through."""
        return data

    def compute_panel(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        """ggplot2's ``Stat$compute_panel`` (stat-.R): ``compute_group`` on
        each group in sorted ``group`` order (``split``); each result takes
        the group's other columns from its first row, and a column that
        varies within any group is dropped from the whole result, with a
        warning unless it is one of the stat's ``dropped_aes``."""
        if len(data) == 0 or len(data.columns) == 0:
            return pl.DataFrame()
        if "group" in data.columns:
            groups = [
                sub
                for _, sub in data.with_row_index("__row")
                .filter(pl.col("group").is_not_null())
                .sort(["group", "__row"])
                .drop("__row")
                .group_by("group", maintain_order=True)
            ]
        else:
            groups = [data]

        non_constant: list[str] = []
        stats = []
        for group in groups:
            new = self.compute_group(group, params)
            if new is None or len(new) == 0 or len(new.columns) == 0:
                continue
            old = group.select([c for c in group.columns if c not in new.columns])
            for c in old.columns:
                if old[c].n_unique() > 1 and c not in non_constant:
                    non_constant.append(c)
            if old.width:
                carried = old.head(1).select(
                    pl.all().gather(pl.repeat(0, len(new), dtype=pl.UInt32))
                )
                new = pl.concat([new, carried], how="horizontal")
            stats.append(new)

        dropped = [c for c in non_constant if c not in self.dropped_aes]
        if dropped:
            warnings.warn(
                "The following aesthetics were dropped during statistical "
                f"transformation: {cli_collapse(dropped)}.\n"
                "ℹ This can happen when ggplot fails to infer the correct "
                "grouping structure in the data.\n"
                "ℹ Did you forget to specify a `group` aesthetic or to convert "
                "a numerical variable into a factor?",
                UserWarning,
                stacklevel=2,
            )
        if not stats:
            return pl.DataFrame()
        out = vec_rbind0(stats)
        return out.select([c for c in out.columns if c not in non_constant])

    def compute_group(self, data: pl.DataFrame, params: dict) -> pl.DataFrame:
        return data

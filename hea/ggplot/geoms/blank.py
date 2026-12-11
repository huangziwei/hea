"""``geom_blank()`` — draws nothing. Used to extend scales without painting."""

from __future__ import annotations

from typing import ClassVar

from .geom import Geom


class GeomBlank(Geom):
    check_constant_aes: ClassVar[bool] = False

    def handle_na(self, data, na_rm):
        """ggplot2's ``GeomBlank$handle_na`` keeps every row."""
        return data

    def draw_panel(self, data, ax) -> None:
        return  # intentional: blank layer extends scale ranges only


def geom_blank(
    mapping=None,
    data=None,
    *,
    stat="identity",
    position="identity",
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_blank``: a layer that draws nothing but trains the
    scales on its aesthetics; ``kwargs`` are its parameters, and an
    aesthetic it does not know is not an error (``check.aes = FALSE``)."""
    from ..layer import layer

    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomBlank(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=kwargs,
        check_aes=False,
    )

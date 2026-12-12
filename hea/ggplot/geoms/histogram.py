"""``geom_histogram()`` — :class:`GeomBar` + :class:`StatBin`.

``geom_freqpoly()`` lives here too since it shares the same stat — the
only difference is the geom (line through bin midpoints instead of bars).
"""

from __future__ import annotations

from .bar import GeomBar
from .path import GeomPath


def geom_histogram(
    mapping=None,
    data=None,
    *,
    stat="bin",
    position="stack",
    binwidth=None,
    bins=None,
    orientation=None,
    lineend="butt",
    linejoin="mitre",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_histogram``: bars as high as the count in each bin
    (``stat_bin``), stacked."""
    from ..layer import layer

    return layer(
        mapping=mapping,
        data=data,
        geom=GeomBar(),
        stat=stat,
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params={
            "na_rm": na_rm,
            "binwidth": binwidth,
            "bins": bins,
            "orientation": orientation,
            "lineend": lineend,
            "linejoin": linejoin,
            **kwargs,
        },
    )


def geom_freqpoly(
    mapping=None,
    data=None,
    *,
    stat="bin",
    position="identity",
    na_rm=False,
    show_legend=None,
    inherit_aes=True,
    **kwargs,
):
    """ggplot2's ``geom_freqpoly``: the counts in each bin (``stat_bin``)
    joined by a line, padded with an empty bin at either end when the stat
    is ``"bin"`` and no ``pad`` is given."""
    from ..layer import layer

    params = {"na_rm": na_rm, **kwargs}
    if isinstance(stat, str) and stat == "bin":
        params.setdefault("pad", True)
    return layer(
        data=data,
        mapping=mapping,
        stat=stat,
        geom=GeomPath(),
        position=position,
        show_legend=show_legend,
        inherit_aes=inherit_aes,
        params=params,
    )

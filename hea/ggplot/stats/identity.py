"""``stat_identity()``: the data drawn as they are."""

from __future__ import annotations

from .stat import Stat


class StatIdentity(Stat):
    """ggplot2's ``StatIdentity``, whose ``compute_layer`` returns the data
    as it is, missing values included."""

    def remove_missing(self, data, na_rm):
        return data


def stat_identity(
    mapping=None, data=None, *, geom="point", position="identity", **kwargs
):
    """ggplot2's ``stat_identity``: a layer of ``geom`` (a geom or a geom's
    name) drawing the data as they are."""
    from ..aes import split_layer_kwargs
    from ..layer import Layer

    aes_params, geom_params = split_layer_kwargs(kwargs)
    return Layer(
        geom=geom,
        stat=StatIdentity(),
        position=position,
        mapping=mapping,
        data=data,
        aes_params=aes_params,
        geom_params=geom_params,
    )

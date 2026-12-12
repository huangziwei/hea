"""``Layer`` — geom + stat + position + mapping + data, plus aes/geom/stat
parameter dicts. Each ``geom_*()`` constructor returns one of these."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

from ._util import deprecate_warn
from .aes import Aes
from .geoms.geom import Geom
from .positions.position import Position
from .stats.stat import Stat


def deprecate_size_for_lines() -> None:
    """lifecycle's ``deprecate_warn`` for ``size`` on a line geom."""
    deprecate_warn(
        "Using `size` aesthetic for lines was deprecated in ggplot2 3.4.0.\n"
        "ℹ Please use `linewidth` instead.",
        stacklevel=4,
    )


_SUBCLASSES = {"Geom": Geom, "Stat": Stat, "Position": Position}


def validate_subclass(x, subclass: str, argname: str | None = None, x_arg=None):
    """ggplot2's ``validate_subclass``: ``x`` if it is a ``subclass``
    (``"Geom"``, ``"Stat"`` or ``"Position"``) object; for a string, the
    class ``subclass`` plus the string camel-cased (``"qq_line"`` is
    ``StatQqLine``), made, or else what the constructor of that name
    (``stat_qq_line``) gives, the geom or stat of a layer."""
    from ._util import (
        _r_vector,
        camelize,
        find_global,
        snakeize,
        stop_input_type,
        to_lower_ascii,
    )

    base = _SUBCLASSES[subclass]
    argname = to_lower_ascii(subclass) if argname is None else argname
    x_arg = argname if x_arg is None else x_arg
    if isinstance(x, base):
        return x
    kind, items, n_dim = _r_vector(x)
    if kind != "character" or len(items) != 1 or n_dim:
        stop_input_type(x, f"either a string or a <{subclass}> object", x_arg)
    x = items[0]
    name = subclass + camelize(x, first=True)
    obj = find_global(name)
    if isinstance(obj, type) and issubclass(obj, base):
        return obj()
    if isinstance(obj, base):
        return obj
    name = snakeize(name)
    obj = find_global(name, mode="function")
    if obj is not None:
        try:
            obj = obj()
        except Exception as e:
            raise ValueError(
                f"Failed to retrieve a <{subclass}> object from `{name}()`."
            ) from e
    if isinstance(obj, base):
        return obj
    if isinstance(obj, Layer):
        obj = {"Geom": obj.geom, "Stat": obj.stat}.get(subclass)
    if isinstance(obj, base):
        return obj
    raise ValueError(f'Can\'t find {argname} called "{x}".')


@dataclass
class Layer:
    geom: Geom
    stat: Stat
    position: Position
    mapping: Aes | None = None
    data: pl.DataFrame | None = None
    aes_params: dict = field(default_factory=dict)
    geom_params: dict = field(default_factory=dict)
    stat_params: dict = field(default_factory=dict)
    inherit_aes: bool = True
    show_legend: Any = None
    na_rm: bool = False
    # hea's extension: an aesthetic parameter naming a column of the
    # layer's data maps it; ``annotate`` sets its parameters as given
    map_string_params: bool = True
    # ``layer()``'s ``check.aes`` and ``check.param``: whether an unknown
    # aesthetic or parameter is dropped with a warning or silently
    check_aes: bool = field(default=True, repr=False)
    check_param: bool = field(default=True, repr=False)

    def __post_init__(self):
        from ._util import fortify

        self.data = fortify(self.data)
        self.geom = validate_subclass(self.geom, "Geom")
        self.stat = validate_subclass(self.stat, "Stat")
        self.position = validate_subclass(self.position, "Position")
        given = self._rename_params()
        self._move_geom_params()
        self._check_params(given)
        self._set_draw_key()
        self._set_geom_fields()
        self._set_stat_fields()

    def _set_draw_key(self):
        """``set_draw_key``: a ``key_glyph`` is a function or names one of
        the ``draw_key_*`` functions (``"rect"`` is ``draw_key_rect``),
        which ``match.fun`` must find."""
        glyph = self.geom_params.get("key_glyph")
        if glyph is None or callable(glyph):
            return
        from ._guide_legend import DRAW_KEYS

        if str(glyph) not in DRAW_KEYS:
            raise ValueError(
                f"object 'draw_key_{glyph}' of mode 'function' was not found"
            )

    def _set_geom_fields(self):
        """ggplot2 gives every layer parameter to the geom's
        ``draw_panel``; hea's geoms keep those they draw with (``arrow``,
        ``lineend`` ...) as fields, which a parameter of the same name
        sets on the layer's copy of the geom."""
        import dataclasses

        if not self.geom_params or not dataclasses.is_dataclass(self.geom):
            return
        fields = {f.name for f in dataclasses.fields(self.geom) if f.init} - {
            "default_aes",
            "required_aes",
        }
        given = {k: v for k, v in self.geom_params.items() if k in fields}
        if given:
            self.geom = dataclasses.replace(self.geom, **given)

    def _set_stat_fields(self):
        """ggplot2's ``stat_params``, the layer parameters the stat takes
        (``Stat$parameters(TRUE)``, given as aesthetics or not), which
        hea's stats keep as fields: a parameter of the same name sets the
        field on the layer's copy of the stat."""
        import dataclasses

        if not dataclasses.is_dataclass(self.stat):
            return
        fields = {f.name for f in dataclasses.fields(self.stat) if f.init}
        takes = set(self.stat.layer_parameters()) & fields
        given = {
            k: v
            for k, v in {**self.aes_params, **self.geom_params}.items()
            if k in takes
        }
        if given:
            self.stat = dataclasses.replace(self.stat, **given)

    def _rename_params(self) -> list[str]:
        """``rename_aes(params)``: every parameter's name standardised
        (``color`` is ``colour``, ``lwd`` ``linewidth`` ...), "Duplicated
        aesthetics after name standardisation" for a name given twice,
        whose first value is kept. Returns the names in the order given
        (R's ``names(params)``)."""
        import warnings

        from ._util import cli_collapse, user_stacklevel
        from .aes import _canon

        names = [_canon(k) for k in (*self.aes_params, *self.geom_params)]
        duplicated = list(
            dict.fromkeys(n for i, n in enumerate(names) if n in names[:i])
        )
        if duplicated:
            warnings.warn(
                "Duplicated aesthetics after name standardisation: "
                + cli_collapse(duplicated),
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        seen: set[str] = set()
        renamed = []
        for params in (self.aes_params, self.geom_params):
            out = {}
            for k, v in params.items():
                k = _canon(k)
                if k not in seen:
                    seen.add(k)
                    out[k] = v
            renamed.append(out)
        self.aes_params, self.geom_params = renamed
        return names

    def _check_params(self, given: list[str]):
        """ggplot2's ``layer()`` checks over ``given``, the parameters in the
        order the constructor gave them: a parameter that is none of the
        geom's and stat's parameters (``parameters(TRUE)``), the geom's and
        position's aesthetics, ``key_glyph``, ``name`` or ``layout`` is
        dropped, with "Ignoring unknown parameters" when ``check_param``;
        a mapped aesthetic that neither the geom, the stat nor the position
        has gives "Ignoring unknown aesthetics" when ``check_aes``. A line
        geom keeps a ``size`` given or mapped, deprecated, when no
        ``linewidth`` is mapped (``use_defaults`` takes it as the
        linewidth). The aesthetic parameters are those named like an
        aesthetic of the geom or the position; any other is a parameter."""
        import warnings

        from ._util import cli_collapse, user_stacklevel

        known = set(self.geom.aesthetics())
        position_aes = getattr(self.position, "aesthetics", None)
        if callable(position_aes):
            known |= set(position_aes())
        mapped = [k for k, v in (self.mapping or {}).items() if v is not None]
        allowed = {
            *self.geom.layer_parameters(),
            *self.stat.layer_parameters(),
            *known,
            "key_glyph",
            "name",
            "layout",
            "show_legend",
            "inherit_aes",
        }
        extra = list(dict.fromkeys(k for k in given if k not in allowed))
        rename = self.geom.rename_size and "linewidth" not in mapped
        if rename and "size" in extra:
            extra.remove("size")
            deprecate_size_for_lines()
        if extra:
            self.aes_params = {
                k: v for k, v in self.aes_params.items() if k not in extra
            }
            self.geom_params = {
                k: v for k, v in self.geom_params.items() if k not in extra
            }
            if self.check_param:
                names = cli_collapse(f"`{k}`" for k in extra)
                warnings.warn(
                    f"Ignoring unknown parameters: {names}",
                    UserWarning,
                    stacklevel=user_stacklevel(),
                )
        extra_aes = list(
            dict.fromkeys(
                k for k in mapped if k not in known | set(self.stat.aesthetics())
            )
        )
        if rename and "size" in extra_aes:
            extra_aes.remove("size")
            deprecate_size_for_lines()
        if extra_aes and self.check_aes:
            warnings.warn(
                f"Ignoring unknown aesthetics: {cli_collapse(extra_aes)}",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        moved = [
            k
            for k in self.aes_params
            if k not in known and not (rename and k == "size")
        ]
        if moved:
            self.geom_params = {
                **self.geom_params,
                **{k: self.aes_params.pop(k) for k in moved},
            }

    def _move_geom_params(self):
        """ggplot2's ``layer()`` split: a parameter named like one of the
        geom's or the position's aesthetics (or any aesthetic, which
        ``_check_params`` then drops with ggplot2's warning) is an
        aesthetic parameter."""
        if not self.geom_params:
            return
        from .aes import _ALL_AES_NAMES, _canon

        known = set(self.geom.aesthetics())
        position_aes = getattr(self.position, "aesthetics", None)
        if callable(position_aes):
            known |= set(position_aes())
        moved = {}
        keep = {}
        for k, v in self.geom_params.items():
            if k == "show_legend":
                self.show_legend = v
            elif k == "na_rm":
                self.na_rm = v
            elif k == "inherit_aes":
                self.inherit_aes = v
            elif k in _ALL_AES_NAMES or _canon(k) in known:
                moved[k] = v
            else:
                keep[k] = v
        self.geom_params = keep
        if moved:
            self.aes_params = {**self.aes_params, **moved}


def layer(
    geom=None,
    stat=None,
    data=None,
    mapping=None,
    position=None,
    params=None,
    inherit_aes=True,
    check_aes=True,
    check_param=True,
    show_legend=None,
    key_glyph=None,
    layout=None,
):
    """ggplot2's ``layer()``, which every layer constructor calls: the
    layer of ``geom``, ``stat`` and ``position`` (objects or names) whose
    ``params`` are split between the aesthetics set to a value and the
    geom's and the stat's parameters. A parameter none of them takes is
    dropped with "Ignoring unknown parameters" (unless ``check_param`` is
    false), and an aesthetic mapped that none of them has gives "Ignoring
    unknown aesthetics" (unless ``check_aes`` is false)."""
    params = dict(params or {})
    if key_glyph is not None:
        params["key_glyph"] = key_glyph
    if layout is not None:
        params["layout"] = layout
    return Layer(
        geom=geom,
        stat=stat,
        position=position,
        mapping=mapping,
        data=data,
        geom_params=params,
        inherit_aes=inherit_aes,
        show_legend=show_legend,
        na_rm=bool(params.get("na_rm", False)),
        check_aes=check_aes,
        check_param=check_param,
    )

"""grid's ``unit()``: lengths with units, resolved to inches as grid's
unit.c ``transform`` does for the units that need no font or grob: the
absolute ones and those relative to the viewport (``npc``, ``snpc``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# unit.c's ``UnitTable``: grid's unit names, and its pseudonyms
_UNITS = (
    "npc",
    "cm",
    "inches",
    "lines",
    "native",
    "null",
    "snpc",
    "mm",
    "points",
    "picas",
    "bigpts",
    "dida",
    "cicero",
    "scaledpts",
    "strwidth",
    "strheight",
    "strascent",
    "strdescent",
    "char",
    "grobx",
    "groby",
    "grobwidth",
    "grobheight",
    "grobascent",
    "grobdescent",
    "mylines",
    "mychar",
    "mystrwidth",
    "mystrheight",
    "sum",
    "min",
    "max",
)
_PSEUDONYMS = {
    "centimetre": "cm",
    "centimetres": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "in": "inches",
    "inch": "inches",
    "line": "lines",
    "millimetre": "mm",
    "millimetres": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "point": "points",
    "pt": "points",
}


def _absolute_inches(value: float, unit: str) -> float | None:
    """unit.c ``transform`` of an absolute unit to inches (GSS_SCALE 1)."""
    if unit == "cm":
        return value / 2.54
    if unit == "inches":
        return value
    if unit == "mm":
        return (value / 10) / 2.54
    if unit == "points":
        return value / 72.27
    if unit == "picas":
        return (value * 12) / 72.27
    if unit == "bigpts":
        return value / 72
    if unit == "dida":
        return value / 1157 * 1238 / 72.27
    if unit == "cicero":
        return value * 12 / 1157 * 1238 / 72.27
    if unit == "scaledpts":
        return value / 65536 / 72.27
    return None


@dataclass(frozen=True)
class Unit:
    """A vector of lengths, each with its unit (grid's canonical names)."""

    values: tuple[float, ...]
    units: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, i: int) -> Unit:
        return Unit((self.values[i],), (self.units[i],))

    def inches(
        self,
        i: int,
        this_cm: float = 0.0,
        other_cm: float = 0.0,
        *,
        ps: float = 12.0,
        cex: float = 1.0,
        lineheight: float = 1.2,
    ) -> float:
        """Element ``i`` (recycled) in inches (unit.c's ``transform``): a
        viewport-relative unit by the viewport's extent in cm along the
        length (``this_cm``) and across it (``other_cm``), ``char`` and
        ``lines`` by the graphics context's font size ``ps``, ``cex`` and
        ``lineheight`` (the top level's ``gpar()`` by default)."""
        value = self.values[i % len(self.values)]
        unit = self.units[i % len(self.units)]
        if unit == "npc":
            return (value * this_cm) / 2.54
        if unit == "snpc":
            return (value * min(this_cm, other_cm)) / 2.54
        if unit == "char":
            return (value * ps * cex) / 72
        if unit == "lines":
            return (value * ps * cex * lineheight) / 72
        out = _absolute_inches(value, unit)
        if out is None:
            raise NotImplementedError(
                f"a length in {unit!r} units needs grid's font or grob metrics"
            )
        return out

    def __repr__(self) -> str:
        """grid's ``as.character.unit``: each amount as R's
        ``as.character`` writes it, then its unit."""
        from .._rformat import r_as_character_double, r_isna

        return ", ".join(
            ("NA" if r_isna(v) else r_as_character_double(v)) + u
            for v, u in zip(self.values, self.units)
        )


def unit(x, units) -> Unit:
    """grid's ``unit(x, units)``: the values of ``x`` with ``units``, both
    recycled to the longer; a name is grid's or one of its pseudonyms
    (``"in"``, ``"pt"``, ``"centimetre"`` ...)."""
    from ..R.coerce import as_numeric

    if isinstance(x, Unit):
        return x
    values = as_numeric(np.atleast_1d(np.asarray(x, dtype=object))).tolist()
    names = [units] if isinstance(units, str) else [str(u) for u in units]
    if not values or not names:
        raise ValueError("'x' and 'units' must have length > 0")
    resolved = []
    for name in names:
        name = _PSEUDONYMS.get(name, name)
        if name not in _UNITS:
            raise ValueError("Invalid unit")
        resolved.append(name)
    n = max(len(values), len(resolved))
    return Unit(
        tuple(values[i % len(values)] for i in range(n)),
        tuple(resolved[i % len(resolved)] for i in range(n)),
    )


def is_unit(x) -> bool:
    """grid's ``is.unit``."""
    return isinstance(x, Unit)

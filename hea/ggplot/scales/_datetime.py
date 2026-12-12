"""Calendar arithmetic of R's date-times for the temporal scales: base R's
``seq.POSIXt``, ``seq.Date``, ``trunc.POSIXt``, ``round.POSIXt``,
``cut.POSIXt``/``cut.Date``'s first break and ``format.POSIXlt``;
grDevices' ``prettyDate`` (``pretty.Date``, ``pretty.POSIXt``) with its
``seqDtime`` and ``trunc_POSIXt``; scales' ``fullseq.Date``,
``fullseq.POSIXt`` and their ``floor_date``/``ceiling_date``/
``floor_time``/``ceiling_time``; hms' ``format_hms``.

A ``Date`` is its number of days since 1970-01-01 and a ``POSIXct`` its
seconds since 1970-01-01 UTC, both doubles, as in R. A ``POSIXlt`` is the
dict of its fields in a time zone (``year`` the full year, ``mon`` from
0, ``mday``, ``hour``, ``min``, ``sec``, ``wday`` from Sunday = 0); turned
back into a ``POSIXct`` its fields may be out of range, and are
normalised as ``mktime`` does. A time zone of None or "" is UTC (R's
session time zone, which hea takes to be UTC)."""

from __future__ import annotations

import datetime as _dt
import math
from zoneinfo import ZoneInfo

import numpy as np

_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.UTC)
_UTC_NAMES = frozenset(
    {"", "UTC", "GMT", "Etc/UTC", "Etc/GMT", "UTC0", "GMT0", "UTC+0", "GMT+0"}
)
_MIN = 60.0
_HOUR = _MIN * 60
_DAY = _HOUR * 24
_YEAR = _DAY * 365.25
_MONTH = _YEAR / 12


def _zone(tz):
    if tz is None or tz in _UTC_NAMES:
        return _dt.UTC
    return ZoneInfo(tz)


def as_lt(secs: float, tz=None) -> dict:
    """``as.POSIXlt`` of one ``POSIXct``: its fields in ``tz``."""
    whole = math.floor(secs)
    stamp = (_EPOCH + _dt.timedelta(seconds=whole)).astimezone(_zone(tz))
    return {
        "year": stamp.year,
        "mon": stamp.month - 1,
        "mday": stamp.day,
        "hour": stamp.hour,
        "min": stamp.minute,
        "sec": stamp.second + (secs - whole),
        "wday": (stamp.weekday() + 1) % 7,
    }


def as_ct(lt: dict, tz=None) -> float:
    """``as.POSIXct`` of a ``POSIXlt`` whose fields may be out of range
    (``isdst = -1``: the zone's offset at that wall time)."""
    year = int(lt["year"]) + int(lt["mon"]) // 12
    mon = int(lt["mon"]) % 12
    sec = float(lt["sec"])
    whole = math.floor(sec)
    wall = _dt.datetime(year, mon + 1, 1) + _dt.timedelta(
        days=int(lt["mday"]) - 1,
        hours=int(lt["hour"]),
        minutes=int(lt["min"]),
        seconds=whole,
    )
    stamp = wall.replace(tzinfo=_zone(tz))
    return (stamp - _EPOCH).total_seconds() + (sec - whole)


def date_to_ct(days: float) -> float:
    """``as.POSIXct.Date``: the day's midnight UTC."""
    return float(days) * 86400.0


def ct_to_date(secs: float, tz=None) -> float:
    """``as.Date.POSIXct``: the day it falls on in ``tz`` (UTC by
    default)."""
    if tz is None or tz in _UTC_NAMES:
        return float(math.floor(secs / 86400.0))
    lt = as_lt(secs, tz)
    return float(
        (_dt.date(lt["year"], lt["mon"] + 1, lt["mday"]) - _dt.date(1970, 1, 1)).days
    )


def trunc_posixt(secs: float, units: str, tz=None) -> float:
    """``trunc.POSIXt``: the time with the fields below ``units`` zeroed,
    as a ``POSIXct``."""
    lt = as_lt(secs, tz)
    if units == "secs":
        lt["sec"] = float(math.trunc(lt["sec"]))
        return as_ct(lt, tz)
    lt["sec"] = 0.0
    if units in ("hours", "days", "months", "years"):
        lt["min"] = 0
    if units in ("days", "months", "years"):
        lt["hour"] = 0
    if units in ("months", "years"):
        lt["mday"] = 1
    if units == "years":
        lt["mon"] = 0
    return as_ct(lt, tz)


def round_posixt(secs: float, units: str, tz=None) -> float:
    """``round.POSIXt`` for the fixed units: half a unit added, then
    truncated."""
    half = {"secs": 0.5, "mins": 30.0, "hours": 1800.0, "days": 43200.0}[units]
    return trunc_posixt(secs + half, units, tz)


def trunc_posixt_pretty(secs: float, units: str, tz=None) -> float:
    """grDevices' ``trunc_POSIXt``: ``trunc.POSIXt``, and for ``weeks``
    (the Monday on or before), ``months``, ``years``, ``decades`` and
    ``centuries`` the day truncated to the start of those."""
    if units in ("secs", "mins", "hours", "days"):
        return trunc_posixt(secs, units, tz)
    lt = as_lt(trunc_posixt(secs, "days", tz), tz)
    if units == "weeks":
        lt["mday"] = lt["mday"] - lt["wday"]
        lt["mday"] += 1 if lt["wday"] > 0 else -6
    elif units == "months":
        lt["mday"] = 1
    elif units == "years":
        lt["mday"], lt["mon"] = 1, 0
    elif units == "decades":
        lt["mday"], lt["mon"] = 1, 0
        lt["year"] = 1900 + ((lt["year"] - 1900) // 10) * 10
    elif units == "centuries":
        lt["mday"], lt["mon"] = 1, 0
        lt["year"] = 1900 + ((lt["year"] - 1900) // 100) * 100
    return as_ct(lt, tz)


_BY_UNITS = (
    "secs",
    "mins",
    "hours",
    "days",
    "weeks",
    "months",
    "years",
    "DSTdays",
    "quarters",
)


def _pmatch(word: str, table) -> int | None:
    """R's ``pmatch`` of one word: its exact match, else its one partial
    match (1-based), else None."""
    if word in table:
        return table.index(word) + 1
    hits = [i for i, t in enumerate(table) if t.startswith(word)]
    return hits[0] + 1 if len(hits) == 1 else None


def _seq_int(frm, to=None, by=1.0, length_out=None) -> list[float]:
    """``seq.int`` from ``frm`` by ``by``: to ``to``, or ``length_out``
    terms."""
    from ...R.vector import _seq_by

    if length_out is not None:
        return [frm + i * by for i in range(int(length_out))]
    return [float(v) for v in _seq_by(frm, to, by)]


def _parse_by(by: str) -> tuple[int, float]:
    """``seq.POSIXt``'s ``by`` string: the unit's index in its table and
    the step (seconds for the fixed units, a count otherwise)."""
    parts = by.split(" ")
    if not 1 <= len(parts) <= 2:
        raise ValueError("invalid 'by' string")
    valid = _pmatch(parts[-1], _BY_UNITS)
    if valid is None:
        raise ValueError("invalid string for 'by'")
    if valid <= 5:
        step = (1.0, 60.0, 3600.0, 86400.0, 7 * 86400.0)[valid - 1]
        if len(parts) == 2:
            step *= int(parts[0])
        return valid, step
    return valid, float(int(parts[0]) if len(parts) == 2 else 1)


def seq_posixt(frm: float, to=None, by: str = "1 day", length_out=None, tz=None):
    """``seq.POSIXt(from, to, by)`` or ``seq.POSIXt(from, by =,
    length.out =)`` with ``by`` a string: fixed steps in seconds, or the
    month, year or DST-day field stepped and normalised."""
    valid, step = _parse_by(by)
    if valid <= 5:
        return _seq_int(frm, to, step, length_out)
    lt = as_lt(frm, tz)
    if valid == 7:
        if length_out is None:
            years = _seq_int(lt["year"], as_lt(to, tz)["year"], step)
        else:
            years = _seq_int(lt["year"], by=step, length_out=length_out)
        out = [as_ct({**lt, "year": y}, tz) for y in years]
    elif valid in (6, 9):
        if valid == 9:
            step *= 3
        if length_out is None:
            lto = as_lt(to, tz)
            last = 12 * (lto["year"] - lt["year"]) + lto["mon"]
            mons = _seq_int(lt["mon"], last, step)
        else:
            mons = _seq_int(lt["mon"], by=step, length_out=length_out)
        out = [as_ct({**lt, "mon": m}, tz) for m in mons]
    else:
        n = (
            length_out
            if length_out is not None
            else 2 + math.floor((to - frm) / (step * 86400))
        )
        days = _seq_int(lt["mday"], by=step, length_out=n)
        out = [as_ct({**lt, "mday": d}, tz) for d in days]
    if length_out is None:
        out = [v for v in out if (v <= to if step > 0 else v >= to)]
    return out


def seq_dtime(beg: float, end=None, by: str = "1 day", length=None, tz=None):
    """grDevices' ``seqDtime``: ``seq.POSIXt``, or for ``"halfmonth"``
    the months from ``beg`` interleaved with the 15th (or the 1st of the
    next month)."""
    if by != "halfmonth":
        return seq_posixt(beg, end, by, length, tz)
    l2 = None if length is None else math.ceil(length / 2)
    at = seq_posixt(beg, end, "months", l2, tz)
    lts = [as_lt(v, tz) for v in at]
    mdays = {lt["mday"] for lt in lts}
    if len(mdays) != 1:
        raise ValueError("length(md <- unique(at2$mday)) == 1 is not TRUE")
    (md,) = mdays
    at2 = []
    for lt in lts:
        if md == 1:
            lt = {**lt, "mday": 15}
        elif md >= 15:
            lt = {**lt, "mday": 1, "mon": lt["mon"] + 1}
        else:
            lt = {**lt, "mday": md + 14}
        at2.append(as_ct(lt, tz))
    both = [v for pair in zip(at, at2, strict=True) for v in pair]
    return both if length is None else both[:length]


def strftime(secs: float, fmt: str, tz=None) -> str:
    """``format.POSIXlt`` of one time with ``fmt`` (the C library's
    ``strftime`` in the C locale)."""
    whole = math.floor(secs)
    stamp = (_EPOCH + _dt.timedelta(seconds=whole)).astimezone(_zone(tz))
    return stamp.strftime(fmt)


def format_posixct(values, tz=None) -> list[str]:
    """``format.POSIXct`` with no format: ``"%Y-%m-%d"`` when every time
    is a midnight, else ``"%Y-%m-%d %H:%M:%S"``."""
    lts = [as_lt(v, tz) for v in values if math.isfinite(v)]
    midnight = all(lt["sec"] == 0 and lt["min"] == 0 and lt["hour"] == 0 for lt in lts)
    fmt = "%Y-%m-%d" if midnight else "%Y-%m-%d %H:%M:%S"
    return [strftime(v, fmt, tz) if math.isfinite(v) else "NA" for v in values]


def format_date(values, fmt: str = "%Y-%m-%d") -> list[str]:
    """``format.Date``."""
    return [strftime(date_to_ct(v), fmt) if math.isfinite(v) else "NA" for v in values]


def pretty_date(x, n: int = 5, min_n=None, sep: str = " ", *, is_date, tz=None):
    """grDevices' ``prettyDate`` (``pretty.Date``, ``pretty.POSIXt``):
    about ``n + 1`` round times covering ``x`` (days for a ``Date``,
    seconds otherwise) from the table of time steps, and their labels in
    the step's format. Returns the values (days for a ``Date``) and the
    labels."""
    from ...R.nmath import fround

    if min_n is None:
        min_n = n // 2
    if min_n > n:
        raise ValueError("min.n <= n is not TRUE")
    vals = np.asarray(x, dtype=float)
    vals = vals[~np.isnan(vals)]
    if is_date:
        vals = vals * 86400.0
        tz = "GMT"
    zz = [float(vals.min()), float(vals.max())]
    rx = list(zz)
    nzz = list(zz)
    span = zz[1] - zz[0]

    def make_output(at, fmt, *, round_=True, dates=False):
        if dates:
            return [float(v) for v in at], format_date(at, fmt)
        labels = [strftime(v, fmt, tz) for v in at]
        if is_date and round_:
            return [ct_to_date(round_posixt(v, "days", tz)) for v in at], labels
        return [float(v) for v in at], labels

    if is_date and span <= n * _DAY:
        lo, hi = ct_to_date(zz[0]), ct_to_date(zz[1])
        r = fround(n - span / _DAY, 0)
        m = max(0, int(r // 2))
        m2 = m + int(r % 2)
        while True:
            dd = [float(v) for v in np.arange(lo - m, hi + m2 + 1)]
            if len(dd) >= min_n + 1:
                break
            if m < m2:
                m += 1
            else:
                m2 += 1
        return make_output(dd, "%b" + sep + "%d", dates=True)
    if span < 1:
        m = min(30.0, max(float(span == 0), n / 2))
        zz = [float(math.floor(nzz[0] - m)), float(math.ceil(nzz[1] + m))]
    xspan = zz[1] - zz[0]
    steps = _pretty_steps(xspan, sep)
    nsteps = [xspan / s["secs"] for s in steps]
    init_i = init_i0 = int(np.argmin([abs(v - n) for v in nsteps]))

    def calc_steps(s, lim=(zz[0], zz[1])):
        start = trunc_posixt_pretty(lim[0], s["start"], tz)
        at = [
            v for v in seq_dtime(start, lim[1], s["spec"], tz=tz) if not math.isnan(v)
        ]
        if not at:
            return at
        r1 = sum(v <= lim[0] for v in at)
        r2 = len(at) + 1 - sum(v >= lim[1] for v in at)
        if r2 == len(at) + 1:
            nat = seq_dtime(at[-1], by=s["spec"], length=2, tz=tz)[1]
            if math.isnan(nat) or not nat > at[-1]:
                r2 = len(at)
            else:
                at.append(nat)
        return at[r1 - 1 : r2]

    st = steps[init_i]
    init_at = calc_steps(st)
    right = True
    l_fail = r_fail = False
    while (init_n := len(init_at) - 1) < min_n:
        if init_i == 0:
            if right:
                nat = seq_dtime(init_at[-1], by=st["spec"], length=2, tz=tz)[1]
                r_fail = math.isnan(nat) or not nat > init_at[-1]
                if not r_fail:
                    init_at.append(nat)
            else:
                nat = seq_dtime(init_at[0], by="-" + st["spec"], length=2, tz=tz)[1]
                l_fail = math.isnan(nat) or not nat < init_at[0]
                if not l_fail:
                    init_at.insert(0, nat)
            if r_fail and l_fail:
                raise ValueError("failed to add more ticks; 'min.n' too large?")
            right = not right
        else:
            init_i -= 1
            st = steps[init_i]
            init_at = calc_steps(st)
    if init_n == n:
        return make_output(init_at, st["format"])
    dn = init_n - n
    if dn > 0:
        nl = sum(v <= rx[0] for v in init_at) - 1
        nr = sum(v >= rx[1] for v in init_at) - 1
        if nl > 0 or nr > 0:
            n_c = nl + nr
            if dn < n_c:
                nl = int(fround(dn * nl / n_c, 0))
                nr = dn - nl
            if nl < 0 or nr < 0:
                raise ValueError("argument of length 0")
            init_at = init_at[nl : len(init_at) - nr]
    dn = len(init_at) - 1 - n
    if dn == 0 or (dn > 0 and init_i < init_i0) or (dn < 0 and init_i == 0):
        return make_output(init_at, st["format"])
    new_i = min(init_i + 1, len(steps) - 1) if dn > 0 else init_i - 1
    new_at = calc_steps(steps[new_i])
    new_n = len(new_at) - 1
    if new_n < min_n:
        new_n = -math.inf
    if abs(new_n - n) < abs(dn):
        return make_output(new_at, steps[new_i]["format"])
    return make_output(init_at, st["format"])


def _pretty_steps(xspan: float, sep: str) -> list[dict]:
    """``prettyDate``'s table of time steps, each with its length in
    seconds, its label format and the unit its ticks start from, carried
    forward from the step before when unset."""
    table = [
        ("1 sec", 1, "%S", "mins"),
        ("2 secs", 2, None, None),
        ("5 secs", 5, None, None),
        ("10 secs", 10, None, None),
        ("15 secs", 15, None, None),
        ("30 secs", 30, "%H:%M:%S", None),
        ("1 min", 1 * _MIN, "%H:%M", None),
        ("2 mins", 2 * _MIN, None, "hours"),
        ("5 mins", 5 * _MIN, None, None),
        ("10 mins", 10 * _MIN, None, None),
        ("15 mins", 15 * _MIN, None, None),
        ("30 mins", 30 * _MIN, None, None),
        (
            "1 hour",
            1 * _HOUR,
            "%H:%M" if xspan <= _DAY else "%b %d" + sep + "%H:%M",
            None,
        ),
        ("3 hours", 3 * _HOUR, None, "days"),
        ("6 hours", 6 * _HOUR, "%b %d" + sep + "%H:%M", None),
        ("12 hours", 12 * _HOUR, None, None),
        ("1 DSTday", 1 * _DAY, "%b" + sep + "%d", None),
        ("2 DSTdays", 2 * _DAY, None, None),
        ("1 week", 7 * _DAY, None, "weeks"),
        ("halfmonth", _MONTH / 2, None, "months"),
        ("1 month", 1 * _MONTH, "%b" if xspan < _YEAR else "%b" + sep + "%Y", None),
        ("3 months", 3 * _MONTH, None, "years"),
        ("6 months", 6 * _MONTH, "%Y-%m", None),
        ("1 year", 1 * _YEAR, "%Y", None),
        ("2 years", 2 * _YEAR, None, "decades"),
        ("5 years", 5 * _YEAR, None, None),
        ("10 years", 10 * _YEAR, None, None),
        ("20 years", 20 * _YEAR, None, "centuries"),
        ("50 years", 50 * _YEAR, None, None),
        ("100 years", 100 * _YEAR, None, None),
        ("200 years", 200 * _YEAR, None, None),
        ("500 years", 500 * _YEAR, None, None),
        ("1000 years", 1000 * _YEAR, None, None),
    ]
    steps: list[dict] = []
    for spec, secs, fmt, start in table:
        prev = steps[-1] if steps else {}
        steps.append(
            {
                "spec": spec,
                "secs": float(secs),
                "format": fmt if fmt is not None else prev["format"],
                "start": start if start is not None else prev["start"],
            }
        )
    return steps


def parse_unit_spec(unitspec: str) -> tuple[str, float]:
    """scales' ``parse_unit_spec``: the unit (its plural ``s`` dropped)
    and the multiple of ``"<mult> <unit>"``."""
    parts = unitspec.split(" ")
    if len(parts) == 1:
        mult, unit = 1.0, unitspec
    else:
        mult, unit = float(parts[0]), parts[1]
    unit = unit.removesuffix("s")
    return unit, mult


def unit_seconds(unitspec: str) -> float:
    """scales' ``unit_seconds``: the length of ``"<mult> <unit>"`` in
    seconds, a month 31 days and a year 365."""
    unit, mult = parse_unit_spec(unitspec)
    per = {
        "sec": 1.0,
        "min": 60.0,
        "hour": 3600.0,
        "day": 86400.0,
        "week": 7 * 86400.0,
        "month": 31 * 86400.0,
        "year": 365 * 86400.0,
    }
    return mult * per[unit]


def _cut_start(secs: float, breaks: str, tz=None) -> float:
    """The first break ``cut.POSIXt`` makes for one time with a ``breaks``
    string: the time truncated to the unit, a week to its Monday, a month
    to its 1st, a quarter to its first month, a year to 1 January; the
    interval the time falls in under ``right = TRUE, include.lowest =
    TRUE``."""
    parts = breaks.split(" ")
    valid = _pmatch(parts[-1], _BY_UNITS)
    if valid is None:
        raise ValueError("invalid specification of 'breaks'")
    lt = as_lt(secs, tz)
    if valid > 1:
        lt["sec"] = 0.0
    if valid > 2:
        lt["min"] = 0
    if valid > 3:
        lt["hour"] = 0
    if valid == 5:
        lt["mday"] = lt["mday"] - lt["wday"] + (1 if lt["wday"] > 0 else -6)
    elif valid == 6:
        lt["mday"] = 1
    elif valid == 7:
        lt["mon"], lt["mday"] = 0, 1
    elif valid == 9:
        lt["mon"], lt["mday"] = (lt["mon"] // 3) * 3, 1
    return as_ct(lt, tz)


def floor_date(days: float, size: str) -> float:
    """scales' ``floor_date``: a multiple of the days for a ``day`` unit
    (``round_any``), otherwise the first day of the date's interval in
    ``cut.Date``."""
    from .breaks import round_any

    unit, mult = parse_unit_spec(size)
    if unit == "day":
        return float(round_any(float(days), mult))
    return ct_to_date(_cut_start(date_to_ct(days), size, "GMT"))


def ceiling_date(days: float, size: str) -> float:
    """scales' ``ceiling_date``: the floor of the date a unit (a month 31
    days, a year 365) later."""
    unit, mult = parse_unit_spec(size)
    up = {"day": 1, "week": 7, "month": 31, "year": 365}
    return floor_date(float(days) + mult * up[unit], size)


def floor_time(secs: float, size: str, tz=None) -> float:
    """scales' ``floor_time``: a multiple of the seconds (rounded, by
    ``round_any``) for ``sec`` and ``min`` units, otherwise the start of
    the time's interval in ``cut.POSIXt``."""
    from .breaks import round_any

    unit, mult = parse_unit_spec(size)
    if unit == "sec":
        return float(round_any(float(secs), mult))
    if unit == "min":
        return float(round_any(float(secs), mult * 60))
    return _cut_start(secs, size, tz)


def ceiling_time(secs: float, size: str, tz=None) -> float:
    """scales' ``ceiling_time``: the floor of the time a unit later."""
    return floor_time(float(secs) + unit_seconds(size), size, tz)


def fullseq_date(rng, size: str) -> list[float]:
    """scales' ``fullseq.Date``: every ``size`` from the floor of the
    first date to the ceiling of the last."""
    lo, hi = sorted(float(v) for v in rng)
    start, end = floor_date(lo, size), ceiling_date(hi, size)
    return seq_date(start, end, size)


def seq_date(frm: float, to=None, by: str = "day", length_out=None) -> list[float]:
    """``seq.Date(from, to, by)`` or ``seq.Date(from, by =, length.out =)``
    with a ``by`` string: days or weeks by arithmetic, months, quarters
    and years through ``seq.POSIXt``."""
    parts = by.split(" ")
    if not 1 <= len(parts) <= 2:
        raise ValueError("invalid 'by' string")
    bys = ("days", "weeks", "months", "quarters", "years")
    valid = _pmatch(parts[-1], bys)
    if valid is None:
        raise ValueError("invalid string for 'by'")
    if valid > 2:
        spec = bys[valid - 1] if len(parts) == 1 else f"{parts[0]} {bys[valid - 1]}"
        end = None if to is None else date_to_ct(to)
        out = seq_posixt(date_to_ct(frm), end, spec, length_out, tz="GMT")
        return [ct_to_date(v) for v in out]
    step = (1, 7)[valid - 1] * (int(parts[0]) if len(parts) == 2 else 1)
    return _seq_int(frm, to, float(step), length_out)


def fullseq_posixt(rng, size: str, tz=None) -> list[float]:
    """scales' ``fullseq.POSIXt``: every ``size`` from the floor of the
    first time to the ceiling of the last (by seconds for a ``sec``
    unit)."""
    lo, hi = sorted(float(v) for v in rng)
    start, end = floor_time(lo, size, tz), ceiling_time(hi, size, tz)
    unit, mult = parse_unit_spec(size)
    if unit == "sec":
        return _seq_int(start, end, mult)
    return seq_posixt(start, end, size, tz=tz)


def format_hms(values) -> list[str]:
    """hms' ``format.hms``: each time as ``[-]HH:MM:SS`` and its split
    seconds (as many digits as the times need, up to 6), right
    justified."""
    from ..._rformat import r_format_num
    from ...R.nmath import fround

    tics = np.asarray(values, dtype=float) * 1e6
    out = []
    parts = []
    for x in tics.tolist():
        if math.isnan(x):
            parts.append(None)
            continue
        xr = fround(x, 0)
        tic = abs(xr - math.trunc(xr / 1e6) * 1e6)
        if tic == 0 and xr != x:
            tic = 0.25
        parts.append(
            (
                xr < 0,
                abs(math.trunc(xr / 3.6e9)),
                abs(math.trunc(xr / 6e7) - math.trunc(xr / 3.6e9) * 60),
                abs(math.trunc(xr / 1e6) - math.trunc(xr / 6e7) * 60),
                tic,
            )
        )
    live = [p for p in parts if p is not None]
    tic_strs: list[str] = []
    if live:
        secs = np.array([p[4] for p in live]) / 1e6
        # ``format(x, scientific = FALSE, digits = 7)``
        shown = r_format_num(secs, digits=7, scipen=100)
        digits = max(min(max(len(s) for s in shown) - 2, 6), 0)
        tic_strs = [_strip_zero(f"{v:.{digits}f}") for v in secs.tolist()]
    width = max((len(f"{p[1]:02.0f}") for p in live), default=2)
    k = 0
    for p in parts:
        if p is None:
            out.append("NA")
            continue
        sign, hours, mins, secs_, _ = p
        out.append(
            ("-" if sign else "")
            + f"{hours:02.0f}".rjust(width)
            + f":{mins:02.0f}:{secs_:02.0f}"
            + tic_strs[k]
        )
        k += 1
    full = max((len(s) for s in out), default=0)
    return [s.rjust(full) for s in out]


def _strip_zero(s: str) -> str:
    """``gsub("^0", "", s)``."""
    return s.removeprefix("0")

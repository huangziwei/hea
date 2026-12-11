"""Temporal position scales: ggplot2's ``scale_x/y_date``,
``scale_x/y_datetime`` and ``scale_x/y_time`` (scale-date.R) over
scales' ``transform_date``, ``transform_time`` and ``transform_hms``
(transform-date.R).

As in R, a scale holds its values as numbers: a date as its days since
1970-01-01, a date-time as its seconds since 1970-01-01 UTC, a time of
day as its seconds since midnight (an ``hms``). The scale's ``transform``
turns a polars ``Date``, ``Datetime`` or ``Time`` column (or dates,
date-times and times given as breaks or limits) into those. The default
breaks are ``pretty()``'s (``prettyDate``), labelled in the format of the
time step they were chosen at; ``date_breaks`` is ``breaks_width``,
``date_labels`` a ``label_date`` format."""

from __future__ import annotations

import datetime as _dt
import math
import warnings
from dataclasses import dataclass

import numpy as np

from .._util import _WAIVER, is_waiver
from ._datetime import (
    _seq_int,
    _zone,
    format_date,
    format_hms,
    format_posixct,
    fullseq_date,
    fullseq_posixt,
    parse_unit_spec,
    pretty_date,
    seq_date,
    seq_posixt,
    strftime,
    unit_seconds,
)
from .breaks import breaks_width, names_of, with_names
from .continuous import ScaleContinuous, _zero_range
from .oob import oob_censor
from .transformed import Trans

_EPOCH_DATE = _dt.date(1970, 1, 1)
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.UTC)


class RDate(_dt.date):
    """A date holding R's exact number of days, ``r_value``: a ``Date`` is
    a double, which a scale's expanded limits leave fractional, and a
    ``datetime.date`` keeps whole days only. Arithmetic gives one without
    it, which is its calendar day."""

    r_value: float | None = None


class RDatetime(_dt.datetime):
    """A date-time holding R's exact seconds since the epoch, ``r_value``
    (a ``datetime`` keeps microseconds only); arithmetic gives one without
    it."""

    r_value: float | None = None


class RTimedelta(_dt.timedelta):
    """A time span holding R's exact seconds, ``r_value``."""

    r_value: float | None = None


def date_of(days: float):
    """The date of a number of days, holding it exactly; None for a
    missing, infinite or out-of-range one."""
    if not math.isfinite(days):
        return None
    try:
        d = _EPOCH_DATE + _dt.timedelta(days=math.floor(days))
    except OverflowError:
        return None
    out = RDate(d.year, d.month, d.day)
    out.r_value = float(days)
    return out


def datetime_of(secs: float, tz=None):
    """The date-time of seconds since the epoch in ``tz`` (naive for none,
    which is UTC), holding them exactly; None for a missing, infinite or
    out-of-range one."""
    if not math.isfinite(secs):
        return None
    try:
        stamp = _EPOCH + _dt.timedelta(seconds=secs)
    except OverflowError:
        return None
    if tz is not None:
        stamp = stamp.astimezone(_zone(tz))
    out = RDatetime(
        stamp.year,
        stamp.month,
        stamp.day,
        stamp.hour,
        stamp.minute,
        stamp.second,
        stamp.microsecond,
        tzinfo=None if tz is None else stamp.tzinfo,
        fold=stamp.fold,
    )
    out.r_value = float(secs)
    return out


def timedelta_of(secs: float):
    """The time span of a number of seconds, holding it exactly; None for
    a missing, infinite or out-of-range one."""
    if not math.isfinite(secs):
        return None
    try:
        out = RTimedelta(seconds=secs)
    except OverflowError:
        return None
    out.r_value = float(secs)
    return out


def _values(x) -> list:
    """The elements of a polars Series, numpy array or sequence."""
    if hasattr(x, "to_list"):
        return x.to_list()
    if isinstance(x, np.ndarray):
        return x.tolist() if x.dtype.kind != "M" else list(x)
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def as_days(x) -> np.ndarray:
    """A ``Date``'s number: days since 1970-01-01 of each date (date-times
    their UTC day, ``as.Date``), numbers kept."""
    if hasattr(x, "dtype") and str(getattr(x, "dtype", "")) == "Date":
        return np.asarray(x.cast(_polars().Int32).to_numpy(), dtype=float)
    out = []
    for v in _values(x):
        if v is None:
            out.append(math.nan)
        elif isinstance(v, np.datetime64):
            out.append(float(v.astype("datetime64[D]").astype(np.int64)))
        elif isinstance(v, _dt.datetime):
            out.append(math.floor(_seconds_of(v) / 86400.0))
        elif isinstance(v, RDate) and v.r_value is not None:
            out.append(v.r_value)
        elif isinstance(v, _dt.date):
            out.append(float((v - _EPOCH_DATE).days))
        else:
            out.append(float(v))
    return np.asarray(out, dtype=float)


def _seconds_of(v: _dt.datetime) -> float:
    """The POSIXct of a date-time: a naive one taken as UTC."""
    if isinstance(v, RDatetime) and v.r_value is not None:
        return v.r_value
    if v.tzinfo is None:
        v = v.replace(tzinfo=_dt.UTC)
    return (v - _EPOCH).total_seconds()


def as_seconds(x) -> np.ndarray:
    """A ``POSIXct``'s number: seconds since 1970-01-01 UTC of each
    date-time (a date its midnight UTC, ``as.POSIXct``), numbers kept."""
    pl = _polars()
    if isinstance(x, pl.Series):
        if isinstance(x.dtype, pl.Datetime):
            return np.asarray(x.dt.epoch("us").to_numpy(), dtype=float) / 1e6
        if x.dtype == pl.Date:
            return as_days(x) * 86400.0
    out = []
    for v in _values(x):
        if v is None:
            out.append(math.nan)
        elif isinstance(v, np.datetime64):
            out.append(float(v.astype("datetime64[us]").astype(np.int64)) / 1e6)
        elif isinstance(v, _dt.datetime):
            out.append(_seconds_of(v))
        elif isinstance(v, RDate) and v.r_value is not None:
            out.append(v.r_value * 86400.0)
        elif isinstance(v, _dt.date):
            out.append(float((v - _EPOCH_DATE).days) * 86400.0)
        else:
            out.append(float(v))
    return np.asarray(out, dtype=float)


def as_hms(x) -> np.ndarray:
    """An ``hms``'s number: seconds since midnight of each time of day,
    numbers kept."""
    pl = _polars()
    if isinstance(x, pl.Series) and x.dtype == pl.Time:
        return np.asarray(x.cast(pl.Int64).to_numpy(), dtype=float) / 1e9
    out = []
    for v in _values(x):
        if v is None:
            out.append(math.nan)
        elif isinstance(v, _dt.time):
            out.append(
                v.hour * 3600.0 + v.minute * 60.0 + v.second + v.microsecond / 1e6
            )
        elif isinstance(v, RTimedelta) and v.r_value is not None:
            out.append(v.r_value)
        elif isinstance(v, _dt.timedelta):
            out.append(v.total_seconds())
        else:
            out.append(float(v))
    return np.asarray(out, dtype=float)


def _polars():
    import polars as pl

    return pl


def _time_zone(series) -> str | None:
    """The time zone of a polars ``Datetime`` column (R's ``tzone``)."""
    dtype = getattr(series, "dtype", None)
    return getattr(dtype, "time_zone", None)


def _pretty(x, n: int, *, is_date: bool, tz=None):
    """scales' ``breaks_pretty()`` of dates or date-times: the first
    value alone at a zero range, else ``pretty()``'s, named by their
    labels."""
    vals = np.asarray(x, dtype=float)
    ok = vals[~np.isnan(vals)]
    if vals.size and ok.size and _zero_range(float(ok.min()), float(ok.max())):
        return vals[:1]
    values, labels = pretty_date(vals, n, is_date=is_date, tz=tz)
    return with_names(values, labels)


class DateTrans(Trans):
    """scales' ``transform_date``: a date as its number of days
    (``from_date``), the breaks ``pretty()``'s, the labels their names or
    ``format.Date``."""

    def __init__(self):
        super().__init__(name="date")

    def transform(self, x):
        return as_days(x)

    def coerce(self, x):
        return as_days(x)

    def data(self, x):
        """The days as dates, each holding its exact number."""
        return [date_of(v) for v in np.asarray(x, dtype=float).tolist()]

    def inverse(self, x):
        return np.asarray(x, dtype=float)

    def breaks(self, x, n=5):
        return _pretty(as_days(x), n, is_date=True)

    def format(self, x) -> list:
        names = names_of(x)
        if names is not None:
            return list(names)
        vals = np.asarray(x, dtype=float).tolist()
        labels = format_date(vals)
        return [None if math.isnan(v) else s for v, s in zip(vals, labels, strict=True)]


class TimeTrans(Trans):
    """scales' ``transform_time(tz)``: a date-time as its seconds since
    the epoch (``from_time``), the breaks ``pretty()``'s in ``tz``, the
    labels their names or ``format.POSIXct``."""

    def __init__(self, tz=None):
        super().__init__(name="time")
        self.tz = tz

    def transform(self, x):
        """``from_time``: the seconds, the transform taking the time zone
        of the first date-times it is given when it has none."""
        if self.tz is None:
            self.tz = _tz_of(x)
        return as_seconds(x)

    def coerce(self, x):
        return as_seconds(x)

    def data(self, x):
        """The seconds as date-times in the time zone (naive ones for
        none), each holding its exact number."""
        return [datetime_of(v, self.tz) for v in np.asarray(x, dtype=float).tolist()]

    def inverse(self, x):
        return np.asarray(x, dtype=float)

    def breaks(self, x, n=5):
        return _pretty(as_seconds(x), n, is_date=False, tz=self.tz)

    def format(self, x) -> list:
        names = names_of(x)
        if names is not None:
            return list(names)
        vals = np.asarray(x, dtype=float).tolist()
        labels = format_posixct(vals, self.tz)
        return [None if math.isnan(v) else s for v, s in zip(vals, labels, strict=True)]


class HmsTrans(Trans):
    """scales' ``transform_hms``: a time of day as its seconds, the
    breaks ``breaks_hms()``'s, the labels ``format.hms``."""

    def __init__(self):
        super().__init__(name="hms")

    def transform(self, x):
        return as_hms(x)

    def coerce(self, x):
        return as_hms(x)

    def data(self, x):
        """The seconds as time spans, each holding its exact number."""
        return [timedelta_of(v) for v in np.asarray(x, dtype=float).tolist()]

    def inverse(self, x):
        return np.asarray(x, dtype=float)

    def breaks(self, x, n=5):
        return breaks_timespan("secs", n)(as_hms(x))

    def format(self, x) -> list:
        names = names_of(x)
        if names is not None:
            return list(names)
        vals = np.asarray(x, dtype=float).tolist()
        labels = format_hms(vals)
        return [None if math.isnan(v) else s for v, s in zip(vals, labels, strict=True)]


def breaks_timespan(unit: str = "secs", n: int = 5):
    """scales' ``breaks_timespan``: ``labeling::extended`` over the range
    in seconds, minutes, hours, days or weeks, whichever keeps it within
    two of them, with the steps ``Q = c(1, 2, 1.5, 4, 3)``."""
    from ._breaks import extended_breaks as _labeling_extended

    per = {"secs": 1.0, "mins": 60.0, "hours": 3600.0, "days": 86400.0}
    per["weeks"] = 7 * per["days"]
    if unit not in per:
        raise ValueError(f"`unit` must be one of {', '.join(per)}")

    def breaks(x):
        secs = np.asarray(x, dtype=float) * per[unit]
        lo, hi = float(np.nanmin(secs)), float(np.nanmax(secs))
        diff = hi - lo
        if diff <= 2 * 60:
            scale = 1.0
        elif diff <= 2 * 3600:
            scale = 60.0
        elif diff <= 2 * 86400:
            scale = 3600.0
        elif diff <= 2 * 604800:
            scale = 86400.0
        else:
            scale = 604800.0
        out = _labeling_extended(
            lo / scale,
            hi / scale,
            n,
            Q=(1, 2, 1.5, 4, 3),
            only_loose=False,
        )
        return np.asarray(out, dtype=float) * scale

    return breaks


def label_date(format: str = "%Y-%m-%d", tz: str = "UTC"):
    """scales' ``label_date``: R's ``format(x, format, tz = tz)`` of each
    value: a date by ``format.Date``, a date-time in ``tz`` (a naive one
    is UTC) by ``format.POSIXct``; numbers ignore the format
    (``format.default``)."""

    def labels(x):
        values = _values(x)
        if temporal_kind(values) is None:
            from .scale import format_breaks

            return format_breaks(np.asarray(values, dtype=float))
        out = []
        for v in values:
            if v is None:
                out.append(None)
            elif isinstance(v, _dt.datetime):
                out.append(strftime(_seconds_of(v), format, tz))
            elif isinstance(v, _dt.date):
                out.append(v.strftime(format))
            else:
                out.append(strftime(float(as_seconds([v])[0]), format, tz))
        return out

    return labels


def label_time(format: str = "%H:%M:%S", tz: str = "UTC"):
    """scales' ``label_time``: each date-time formatted with ``format`` in
    ``tz``, each time span as that time after 1970-01-01 00:00 UTC
    (``as.POSIXct`` of an ``hms``); anything else is an error."""

    def labels(x):
        values = _values(x)
        kind = temporal_kind(values)
        if kind == "POSIXt":
            secs = as_seconds(values).tolist()
        elif kind == "difftime":
            secs = as_hms(values).tolist()
        else:
            raise TypeError(
                "`label_time()` must be used with a <POSIXt> or <difftime> object."
            )
        return [
            None if v is None or math.isnan(t) else strftime(t, format, tz)
            for v, t in zip(values, secs, strict=True)
        ]

    return labels


def temporal_kind(x) -> str | None:
    """The class scales' generics dispatch ``x`` on: ``"Date"``,
    ``"POSIXt"`` (date-times) or ``"difftime"`` (time spans and times of
    day); None for anything else."""
    pl = _polars()
    if isinstance(x, pl.Series):
        if x.dtype == pl.Date:
            return "Date"
        if isinstance(x.dtype, pl.Datetime):
            return "POSIXt"
        if x.dtype == pl.Time or isinstance(x.dtype, pl.Duration):
            return "difftime"
        return None
    v = next((v for v in _values(x) if v is not None), None)
    if isinstance(v, (_dt.datetime, np.datetime64)):
        return "POSIXt"
    if isinstance(v, _dt.date):
        return "Date"
    if isinstance(v, (_dt.timedelta, _dt.time)):
        return "difftime"
    return None


def _tz_of(x):
    """``attr(x, "tzone")`` of date-times: their time zone's name, None
    for naive ones."""
    pl = _polars()
    if isinstance(x, pl.Series):
        return _time_zone(x)
    v = next((v for v in _values(x) if v is not None), None)
    tzinfo = getattr(v, "tzinfo", None)
    if tzinfo is None:
        return None
    return getattr(tzinfo, "key", None) or tzinfo.tzname(v)


def _as_kind(values, kind: str, tz=None) -> list:
    """Numbers (days, seconds) as dates, date-times in ``tz`` or time
    spans."""
    if kind == "Date":
        return [date_of(v) for v in values]
    if kind == "POSIXt":
        return [datetime_of(v, tz) for v in values]
    return [timedelta_of(v) for v in values]


def _size_seconds(size) -> float:
    """``fullseq.difftime``'s and ``offset_by.difftime``'s step: a number
    of seconds as it is, a unit string as ``unit_seconds``."""
    if isinstance(size, str):
        return unit_seconds(size)
    return float(size)


def fullseq_temporal(rng, size):
    """scales' ``fullseq`` of dates (``fullseq.Date``), date-times
    (``fullseq.POSIXt``, in their time zone) or time spans
    (``fullseq.difftime``): every ``size`` from the floor of the first of
    the sorted range to the ceiling of the second."""
    from .breaks import round_any

    kind = temporal_kind(rng)
    if kind == "Date":
        return _as_kind(fullseq_date(as_days(rng), size), kind)
    if kind == "POSIXt":
        tz = _tz_of(rng)
        return _as_kind(fullseq_posixt(as_seconds(rng), size, tz), kind, tz)
    secs = sorted(as_hms(rng).tolist())
    step = _size_seconds(size)
    lo = round_any(secs[0], step, math.floor)
    hi = round_any(secs[1], step, math.ceil)
    return _as_kind(_seq_int(lo, hi, step), kind)


def offset_by_temporal(x, size):
    """scales' ``offset_by`` of dates (``offset_by.Date``), date-times
    (``offset_by.POSIXt``) or time spans (``offset_by.difftime``): each
    moved one ``size`` on, a ``"N unit"`` string stepped as ``seq`` does
    (a calendar month a month), a number as days or seconds."""
    kind = temporal_kind(x)
    if kind == "difftime":
        step = _size_seconds(size)
        return _as_kind([v + step for v in as_hms(x).tolist()], kind)
    if kind == "Date":
        out = []
        for v in as_days(x).tolist():
            if isinstance(size, str):
                out.append(seq_date(v, None, size, length_out=2)[1])
            else:
                out.append(v + float(size))
        return _as_kind(out, kind)
    tz = _tz_of(x)
    out = []
    for v in as_seconds(x).tolist():
        if isinstance(size, str):
            unit, mult = parse_unit_spec(size)
            if unit == "sec":
                out.append(v + mult)
            else:
                out.append(seq_posixt(v, None, size, length_out=2, tz=tz)[1])
        else:
            out.append(v + float(size))
    return _as_kind(out, kind, tz)


@dataclass
class ScaleDate(ScaleContinuous):
    """ggplot2's ``ScaleContinuousDate``: the breaks floored to whole
    days; ``date_labels``, when given, labels them by ``label_date``."""

    date_labels: str | None = None
    timezone: str | None = None

    def __post_init__(self):
        if not isinstance(self.transform, DateTrans):
            self.transform = DateTrans()

    def scale_transform(self, x):
        """``ScaleContinuousDate$transform``: a date-time as its date, a
        number warned about and kept as a date's."""
        _warn_numeric(x, "Date", "a <Date> object")
        return self.transform.transform(x)

    def _compute_breaks(self, lim):
        breaks = super()._compute_breaks(lim)
        if breaks is None:
            return None
        return with_names(np.floor(np.asarray(breaks, dtype=float)), names_of(breaks))

    def secondary_date_labels(self):
        """The ``labels`` ``date_labels`` makes, a method of this scale (as
        a secondary axis takes it): ``label_date`` in the scale's time
        zone when called."""
        return lambda x: label_date(self.date_labels, self.timezone or "UTC")(x)

    def _compute_labels(self, breaks):
        if breaks is None or self.date_labels is None:
            return super()._compute_labels(breaks)
        values = self.transform.data(self.transform.inverse(breaks))
        return label_date(self.date_labels, self.timezone or "UTC")(values)


@dataclass
class ScaleDatetime(ScaleContinuous):
    """ggplot2's ``ScaleContinuousDatetime``: a time zone taken from the
    data when the scale has none; ``date_labels``, when given, labels the
    breaks by ``label_date`` in it."""

    date_labels: str | None = None
    timezone: str | None = None

    def __post_init__(self):
        if not isinstance(self.transform, TimeTrans):
            self.transform = TimeTrans(self.timezone)

    def scale_transform(self, x):
        """``ScaleContinuousDatetime$transform``: the data's time zone
        adopted when the scale has none, a number warned about and kept
        as a date-time's, a date as its midnight."""
        tz = _time_zone(x)
        if self.timezone is None and tz is not None:
            self.timezone = tz
            self.transform = TimeTrans(tz)
        _warn_numeric(x, "Datetime", "a <POSIXct> object")
        return self.transform.transform(x)

    def _compute_labels(self, breaks):
        if breaks is None or self.date_labels is None:
            return super()._compute_labels(breaks)
        values = self.transform.data(self.transform.inverse(breaks))
        return label_date(self.date_labels, self.timezone or "UTC")(values)

    def secondary_date_labels(self):
        """The ``labels`` ``date_labels`` makes, a method of this scale (as
        a secondary axis takes it): ``label_date`` in the scale's time
        zone when called."""
        return lambda x: label_date(self.date_labels, self.timezone or "UTC")(x)


@dataclass
class ScaleTime(ScaleContinuous):
    """``datetime_scale(transform = "hms")``'s ``ScaleContinuousPosition``
    over times of day; ``date_labels``, when given, labels the breaks by
    ``label_time``."""

    date_labels: str | None = None
    timezone: str | None = None

    def __post_init__(self):
        if not isinstance(self.transform, HmsTrans):
            self.transform = HmsTrans()

    def scale_transform(self, x):
        return self.transform.transform(x)

    def _compute_labels(self, breaks):
        if breaks is None or self.date_labels is None:
            return super()._compute_labels(breaks)
        values = self.transform.data(self.transform.inverse(breaks))
        return label_time(self.date_labels)(values)

    def secondary_date_labels(self):
        """The ``labels`` ``date_labels`` makes: ``label_time``."""
        return label_time(self.date_labels)


def _warn_numeric(x, cls: str, converted: str) -> None:
    """The warning ``ScaleContinuousDate$transform`` and
    ``ScaleContinuousDatetime$transform`` give for plain numbers."""
    pl = _polars()
    numeric = (
        x.dtype.is_numeric()
        if isinstance(x, pl.Series)
        else np.asarray(x).dtype.kind in "fiu"
    )
    if numeric:
        from .._util import user_stacklevel

        warnings.warn(
            f"A <numeric> value was passed to a {cls} scale.\n"
            f"ℹ The value was converted to {converted}.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


_KINDS = {
    "date": (ScaleDate, as_days),
    "time": (ScaleDatetime, as_seconds),
    "hms": (ScaleTime, as_hms),
}


def _as_numbers(values, convert):
    """Dates, date-times or times given to a scale (breaks, minor breaks)
    as its numbers; None, waivers, functions and formulas kept."""
    if values is None or is_waiver(values) or callable(values):
        return values
    if isinstance(values, str):
        return values
    return convert(values)


def datetime_scale(
    aesthetics,
    transform: str,
    *,
    name=_WAIVER,
    breaks=_WAIVER,
    minor_breaks=_WAIVER,
    labels=_WAIVER,
    date_breaks=_WAIVER,
    date_labels=_WAIVER,
    date_minor_breaks=_WAIVER,
    timezone=None,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    na_value=math.nan,
    guide=None,
    position="left",
    palette=None,
    fallback_palette=None,
):
    """ggplot2's ``datetime_scale``: a string ``breaks``, ``minor_breaks``,
    ``date_breaks`` or ``date_minor_breaks`` as ``breaks_width``,
    ``date_labels`` in place of ``labels`` as ``label_date`` (``label_time``
    for times), then ``continuous_scale`` with the transform of
    ``transform`` (``"date"``, ``"time"`` or ``"hms"``): for the position
    aesthetics a date, date-time or time scale, for any other a
    continuous one mapping through ``palette`` (``fallback_palette``
    without one). Given dates, date-times or times are held as the
    scale's numbers."""
    from .._util import X_AES, Y_AES
    from .continuous import continuous_scale

    cls, convert = _KINDS[transform]
    aesthetics = (aesthetics,) if isinstance(aesthetics, str) else tuple(aesthetics)
    positional = all(a in X_AES or a in Y_AES for a in aesthetics)
    if isinstance(breaks, str) and "~" not in breaks:
        breaks = breaks_width(breaks)
    if isinstance(minor_breaks, str) and "~" not in minor_breaks:
        minor_breaks = breaks_width(minor_breaks)
    if not is_waiver(date_breaks):
        _check_string(date_breaks, "date_breaks")
        breaks = breaks_width(date_breaks)
    if not is_waiver(date_minor_breaks):
        _check_string(date_minor_breaks, "date_minor_breaks")
        minor_breaks = breaks_width(date_minor_breaks)
    fmt = None
    if not is_waiver(date_labels):
        _check_string(date_labels, "date_labels")
        fmt, labels = date_labels, _WAIVER
    trans = {"date": DateTrans, "time": lambda: TimeTrans(timezone), "hms": HmsTrans}
    if not positional:
        from .color_continuous import ScaleContinuousColor

        if fmt is not None:
            labels = (
                label_time(fmt)
                if transform == "hms"
                else label_date(fmt, timezone or "UTC")
            )
        return ScaleContinuousColor(
            aesthetics=aesthetics,
            name=name,
            breaks=_as_numbers(breaks, convert),
            labels=labels,
            limits=_limits(limits, convert),
            palette=palette if palette is not None else fallback_palette,
            na_value=None
            if isinstance(na_value, float) and math.isnan(na_value)
            else na_value,
            guide=guide,
            transform=trans[transform](),
        )
    sc = continuous_scale(
        aesthetics,
        name=name,
        breaks=_as_numbers(breaks, convert),
        minor_breaks=_as_numbers(minor_breaks, convert),
        labels=labels,
        limits=_limits(limits, convert),
        expand=expand,
        oob=oob,
        na_value=na_value,
        transform=trans[transform](),
        guide=guide,
        position=position,
        super=cls,
    )
    sc.date_labels = fmt
    sc.timezone = timezone
    return sc


def _check_string(x, arg: str) -> None:
    """rlang's ``check_string``."""
    if not isinstance(x, str):
        raise TypeError(f"`{arg}` must be a single string, not {type(x).__name__}.")


def _limits(limits, convert):
    """Given limits as numbers, a missing end (None or NA) kept missing."""
    if limits is None or callable(limits) or isinstance(limits, str):
        return limits
    out = []
    for v in limits:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(None)
        else:
            out.append(float(convert([v])[0]))
    return out


def scale_x_date(
    name=_WAIVER,
    breaks=_WAIVER,
    date_breaks=_WAIVER,
    labels=_WAIVER,
    date_labels=_WAIVER,
    minor_breaks=_WAIVER,
    date_minor_breaks=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    guide=None,
    position="bottom",
    sec_axis=None,
):
    """ggplot2's ``scale_x_date``."""
    from .axis_secondary import set_sec_axis

    sc = datetime_scale(
        ("x",),
        "date",
        name=name,
        breaks=breaks,
        date_breaks=date_breaks,
        labels=labels,
        date_labels=date_labels,
        minor_breaks=minor_breaks,
        date_minor_breaks=date_minor_breaks,
        guide=guide,
        limits=limits,
        expand=expand,
        oob=oob,
        position=position,
    )
    return set_sec_axis(sec_axis, sc)


def scale_y_date(
    name=_WAIVER,
    breaks=_WAIVER,
    date_breaks=_WAIVER,
    labels=_WAIVER,
    date_labels=_WAIVER,
    minor_breaks=_WAIVER,
    date_minor_breaks=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    guide=None,
    position="left",
    sec_axis=None,
):
    """ggplot2's ``scale_y_date``."""
    from .axis_secondary import set_sec_axis

    sc = datetime_scale(
        ("y",),
        "date",
        name=name,
        breaks=breaks,
        date_breaks=date_breaks,
        labels=labels,
        date_labels=date_labels,
        minor_breaks=minor_breaks,
        date_minor_breaks=date_minor_breaks,
        guide=guide,
        limits=limits,
        expand=expand,
        oob=oob,
        position=position,
    )
    return set_sec_axis(sec_axis, sc)


def scale_x_datetime(
    name=_WAIVER,
    breaks=_WAIVER,
    date_breaks=_WAIVER,
    labels=_WAIVER,
    date_labels=_WAIVER,
    minor_breaks=_WAIVER,
    date_minor_breaks=_WAIVER,
    timezone=None,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    guide=None,
    position="bottom",
    sec_axis=None,
):
    """ggplot2's ``scale_x_datetime``."""
    from .axis_secondary import set_sec_axis

    sc = datetime_scale(
        ("x",),
        "time",
        name=name,
        breaks=breaks,
        date_breaks=date_breaks,
        labels=labels,
        date_labels=date_labels,
        minor_breaks=minor_breaks,
        date_minor_breaks=date_minor_breaks,
        timezone=timezone,
        guide=guide,
        limits=limits,
        expand=expand,
        oob=oob,
        position=position,
    )
    return set_sec_axis(sec_axis, sc)


def scale_y_datetime(
    name=_WAIVER,
    breaks=_WAIVER,
    date_breaks=_WAIVER,
    labels=_WAIVER,
    date_labels=_WAIVER,
    minor_breaks=_WAIVER,
    date_minor_breaks=_WAIVER,
    timezone=None,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    guide=None,
    position="left",
    sec_axis=None,
):
    """ggplot2's ``scale_y_datetime``."""
    from .axis_secondary import set_sec_axis

    sc = datetime_scale(
        ("y",),
        "time",
        name=name,
        breaks=breaks,
        date_breaks=date_breaks,
        labels=labels,
        date_labels=date_labels,
        minor_breaks=minor_breaks,
        date_minor_breaks=date_minor_breaks,
        timezone=timezone,
        guide=guide,
        limits=limits,
        expand=expand,
        oob=oob,
        position=position,
    )
    return set_sec_axis(sec_axis, sc)


def scale_x_time(
    name=_WAIVER,
    breaks=_WAIVER,
    date_breaks=_WAIVER,
    minor_breaks=_WAIVER,
    date_minor_breaks=_WAIVER,
    labels=_WAIVER,
    date_labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    na_value=math.nan,
    guide=None,
    position="bottom",
    sec_axis=None,
):
    """ggplot2's ``scale_x_time``."""
    from .axis_secondary import set_sec_axis

    sc = datetime_scale(
        ("x",),
        "hms",
        name=name,
        breaks=breaks,
        date_breaks=date_breaks,
        labels=labels,
        date_labels=date_labels,
        minor_breaks=minor_breaks,
        date_minor_breaks=date_minor_breaks,
        guide=guide,
        limits=limits,
        expand=expand,
        oob=oob,
        na_value=na_value,
        position=position,
    )
    return set_sec_axis(sec_axis, sc)


def scale_y_time(
    name=_WAIVER,
    breaks=_WAIVER,
    date_breaks=_WAIVER,
    minor_breaks=_WAIVER,
    date_minor_breaks=_WAIVER,
    labels=_WAIVER,
    date_labels=_WAIVER,
    limits=None,
    expand=_WAIVER,
    oob=oob_censor,
    na_value=math.nan,
    guide=None,
    position="left",
    sec_axis=None,
):
    """ggplot2's ``scale_y_time``."""
    from .axis_secondary import set_sec_axis

    sc = datetime_scale(
        ("y",),
        "hms",
        name=name,
        breaks=breaks,
        date_breaks=date_breaks,
        labels=labels,
        date_labels=date_labels,
        minor_breaks=minor_breaks,
        date_minor_breaks=date_minor_breaks,
        guide=guide,
        limits=limits,
        expand=expand,
        oob=oob,
        na_value=na_value,
        position=position,
    )
    return set_sec_axis(sec_axis, sc)


def _colour_scale(aesthetics, transform, name, low, high, na_value, guide, kwargs):
    from ._palettes import pal_seq_gradient

    return datetime_scale(
        aesthetics,
        transform,
        name=name,
        palette=pal_seq_gradient(low, high),
        na_value=na_value,
        guide=guide,
        **kwargs,
    )


def scale_colour_date(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    na_value="grey50",
    guide=None,
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_date``: ``scale_colour_gradient`` over
    dates."""
    return _colour_scale(aesthetics, "date", name, low, high, na_value, guide, kwargs)


def scale_colour_datetime(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    na_value="grey50",
    guide=None,
    aesthetics="colour",
    **kwargs,
):
    """ggplot2's ``scale_colour_datetime``: ``scale_colour_gradient`` over
    date-times."""
    return _colour_scale(aesthetics, "time", name, low, high, na_value, guide, kwargs)


def scale_fill_date(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    na_value="grey50",
    guide=None,
    aesthetics="fill",
    **kwargs,
):
    """ggplot2's ``scale_fill_date``: ``scale_fill_gradient`` over dates."""
    return _colour_scale(aesthetics, "date", name, low, high, na_value, guide, kwargs)


def scale_fill_datetime(
    name=_WAIVER,
    *,
    low="#132B43",
    high="#56B1F7",
    na_value="grey50",
    guide=None,
    aesthetics="fill",
    **kwargs,
):
    """ggplot2's ``scale_fill_datetime``: ``scale_fill_gradient`` over
    date-times."""
    return _colour_scale(aesthetics, "time", name, low, high, na_value, guide, kwargs)


scale_color_date = scale_colour_date
scale_color_datetime = scale_colour_datetime


def _range_scale(aesthetics, transform, name, palette, fallback, kwargs):
    return datetime_scale(
        aesthetics,
        transform,
        name=name,
        palette=palette,
        fallback_palette=fallback,
        **kwargs,
    )


def scale_alpha_date(name=_WAIVER, *, range=None, aesthetics="alpha", **kwargs):
    """ggplot2's ``scale_alpha_date``: alpha ``pal_rescale(range)`` over
    dates, 0.1 to 1 by default."""
    from ._palettes import rescale_pal

    palette = None if range is None else rescale_pal(tuple(range))
    fallback = rescale_pal((0.1, 1.0))
    return _range_scale(aesthetics, "date", name, palette, fallback, kwargs)


def scale_alpha_datetime(name=_WAIVER, *, range=None, aesthetics="alpha", **kwargs):
    """ggplot2's ``scale_alpha_datetime``: alpha ``pal_rescale(range)``
    over date-times, 0.1 to 1 by default."""
    from ._palettes import rescale_pal

    palette = None if range is None else rescale_pal(tuple(range))
    fallback = rescale_pal((0.1, 1.0))
    return _range_scale(aesthetics, "time", name, palette, fallback, kwargs)


def scale_size_date(name=_WAIVER, *, range=None, aesthetics="size", **kwargs):
    """ggplot2's ``scale_size_date``: sizes ``pal_area(range)`` over
    dates, 1 to 6 mm by default."""
    from ._palettes import area_pal

    palette = None if range is None else area_pal(tuple(range))
    return _range_scale(aesthetics, "date", name, palette, area_pal(), kwargs)


def scale_size_datetime(name=_WAIVER, *, range=None, aesthetics="size", **kwargs):
    """ggplot2's ``scale_size_datetime``: sizes ``pal_area(range)`` over
    date-times, 1 to 6 mm by default."""
    from ._palettes import area_pal

    palette = None if range is None else area_pal(tuple(range))
    return _range_scale(aesthetics, "time", name, palette, area_pal(), kwargs)


def scale_linewidth_date(name=_WAIVER, *, range=None, aesthetics="linewidth", **kwargs):
    """ggplot2's ``scale_linewidth_date``: widths ``pal_rescale(range)``
    over dates, 1 to 6 mm by default."""
    from ._palettes import rescale_pal

    palette = None if range is None else rescale_pal(tuple(range))
    fallback = rescale_pal((1.0, 6.0))
    return _range_scale(aesthetics, "date", name, palette, fallback, kwargs)


def scale_linewidth_datetime(
    name=_WAIVER, *, range=None, aesthetics="linewidth", **kwargs
):
    """ggplot2's ``scale_linewidth_datetime``: widths ``pal_rescale(range)``
    over date-times, 1 to 6 mm by default."""
    from ._palettes import rescale_pal

    palette = None if range is None else rescale_pal(tuple(range))
    fallback = rescale_pal((1.0, 6.0))
    return _range_scale(aesthetics, "time", name, palette, fallback, kwargs)


def transform_date() -> DateTrans:
    """scales' ``transform_date``."""
    return DateTrans()


def transform_time(tz=None) -> TimeTrans:
    """scales' ``transform_time``."""
    return TimeTrans(tz)


def transform_hms() -> HmsTrans:
    """scales' ``transform_hms``."""
    return HmsTrans()


date_format = label_date
time_format = label_time

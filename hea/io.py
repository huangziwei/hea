"""I/O — readers, scanners, and dataset loaders.

* polars top-level *readers* (``read_csv``, ``read_parquet``, …) and
  *scanners* (``scan_csv``, ``scan_parquet``, …), re-exported and
  wrapped so the result is the hea subclass instead of bare polars.
  Plus readr's :func:`read_csv`, :func:`read_tsv` and :func:`read_delim`
  over polars ``read_csv``: readr's argument names and defaults, vroom's
  field rules and readr's double parser.
* :func:`data` — fetch a named dataset. Pulls from the bundled
  ``rdatasets`` Python package when the ``(package, name)`` pair is
  covered there (``R``/``datasets``, ``MASS``, ``lme4``, ``nlme``);
  otherwise reads a CSV from this repo's ``datasets/`` tree
  (downloading on first access). R's factor type is restored from a
  JSON schema sidecar next to the corresponding CSV path.
* :func:`map_data` — fetch one of the polygon datasets bundled under
  ``datasets/maps/``, mirroring ``ggplot2::map_data()``.

DataFrame constructors (``from_dict`` / ``from_pandas`` / …) and
multi-frame combinators (``concat`` / ``align_frames`` / …) live in
:mod:`hea.tidy` — that's the frame namespace, period.

Usage:

>>> from hea.io import read_csv, scan_parquet
>>> from hea import data
>>> df = read_csv("flights.csv", na=["NA", "N/A"])
>>> iris = data("iris")
"""

from __future__ import annotations

import contextlib
import functools
import functools as _functools
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import polars as _pl
import polars as pl  # alias used by the dataset loaders below
from polars import (
    read_ipc_schema,
    read_parquet_metadata,
    read_parquet_schema,
)

from .formula import set_ordered_cols
from .tidy import DataFrame, _rewrap


def _wrap_factory(name: str):
    pl_func = getattr(_pl, name)

    @_functools.wraps(pl_func)
    def wrapper(*args, **kwargs):
        return _rewrap(pl_func(*args, **kwargs))

    return wrapper


_READERS = (
    "read_avro",
    "read_clipboard",
    "read_csv",
    "read_database",
    "read_database_uri",
    "read_delta",
    "read_excel",
    "read_ipc",
    "read_ipc_stream",
    "read_json",
    "read_lines",
    "read_ndjson",
    "read_ods",
    "read_parquet",
)

_SCANNERS = (
    "scan_arrow_c_stream",
    "scan_csv",
    "scan_delta",
    "scan_external_reader",
    "scan_iceberg",
    "scan_ipc",
    "scan_lance",
    "scan_lines",
    "scan_ndjson",
    "scan_parquet",
    "scan_pyarrow_dataset",
)

for _name in (*_READERS, *_SCANNERS):
    if hasattr(_pl, _name):
        globals()[_name] = _wrap_factory(_name)


_polars_read_csv = globals()["read_csv"]

# polars arguments that set column types: the text re-read drops them and
# reads every column as a string
_SCHEMA_KWARGS = (
    "schema",
    "schema_overrides",
    "dtypes",
    "infer_schema",
    "infer_schema_length",
    "try_parse_dates",
)


def _readr_doubles(out, source, args, kwargs):
    """``out`` with each Float64 column parsed from its text as readr parses
    a double column (vroom's ``bsd_strtod``, :mod:`hea._vroom`), where polars
    rounds correctly. A field ``bsd_strtod`` cannot read becomes null, with
    readr's warning."""
    import warnings

    import numpy as np

    from ._vroom import parse_column

    cols = [c for c, t in out.schema.items() if t == _pl.Float64]
    if not cols:
        return out
    kw = {k: v for k, v in kwargs.items() if k not in _SCHEMA_KWARGS}
    raw = _polars_read_csv(source, *args, infer_schema=False, **kw)
    mark = ord(",") if kwargs.get("decimal_comma") else ord(".")
    bad = 0
    new = []
    for c in cols:
        vals, ok, nbad = parse_column(raw[c], mark)
        bad += nbad
        miss = np.flatnonzero(~ok)
        col = _pl.Series(c, vals, dtype=_pl.Float64)
        new.append(col.scatter(miss, None) if miss.size else col)
    if bad:
        warnings.warn(
            f"One or more parsing issues: {bad} field(s) of a double column read as NA",
            stacklevel=3,
        )
    return out.with_columns(new)


# readr's renamings of polars arguments, and read_delim.R's `na` default
_READR_ALIASES = (
    ("na", "null_values"),
    ("skip", "skip_rows"),
    ("comment", "comment_prefix"),
    ("n_max", "n_rows"),
    ("guess_max", "infer_schema_length"),
    ("quote", "quote_char"),
)
_READR_NA = ("", "NA")
# the leading bytes of the gzip, zstd and zlib streams polars decompresses
_COMPRESSED = (
    b"\x1f\x8b",
    b"\x28\xb5\x2f\xfd",
    b"\x78\x01",
    b"\x78\x5e",
    b"\x78\x9c",
    b"\x78\xda",
)


@contextlib.contextmanager
def _text_buffer(src):
    """The bytes of ``src`` when it is text in memory or a local file (mapped,
    not read), else ``None``."""
    import io as _io
    import mmap

    if isinstance(src, (bytes, bytearray, memoryview)):
        yield src
    elif isinstance(src, _io.BytesIO):
        with src.getbuffer() as mv:
            yield mv
    elif isinstance(src, (str, os.PathLike)) and os.path.isfile(src):
        with open(src, "rb") as f:
            if os.fstat(f.fileno()).st_size == 0:
                yield None
                return
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                yield mm
    else:
        yield None


def _readr_fields(src, kwargs, trim_ws, skip_empty_rows):
    """``src`` and the polars arguments to read it with, as vroom splits and
    trims its fields (:func:`hea._vroom.fields_pass`): a rewritten text, read
    with no rows or comments left to skip, where vroom's rules change what
    polars would read; ``src`` itself otherwise, and for anything other than
    a local uncompressed file or text in memory."""
    import io as _io

    from ._vroom import fields_pass

    sep = kwargs.get("separator", ",")
    quote = kwargs.get("quote_char", '"')
    comment = kwargs.get("comment_prefix") or ""
    if (
        kwargs.get("eol_char", "\n") != "\n"
        or len(sep.encode()) != 1
        or (quote is not None and len(quote.encode()) != 1)
    ):
        return src, kwargs
    with _text_buffer(src) as buf:
        if buf is None or bytes(buf[:4]).startswith(_COMPRESSED):
            return src, kwargs
        text = fields_pass(
            buf,
            ord(sep),
            ord(quote) if quote else 0,
            comment.encode(),
            int(kwargs.get("skip_lines", 0)),
            int(kwargs.get("skip_rows", 0)),
            trim_ws,
            skip_empty_rows,
        )
    if text is None:
        return src, kwargs
    drop = ("skip_rows", "skip_lines", "comment_prefix")
    return _io.BytesIO(text), {k: v for k, v in kwargs.items() if k not in drop}


def _read_delimited(source, args, kwargs, trim_ws):
    """readr's ``read_delim`` family over polars ``read_csv``: readr's
    argument names and defaults, vroom's field rules, readr's doubles."""
    import io as _io
    import math

    readr_names = kwargs.get("col_names") is False and "new_columns" not in kwargs
    trim_ws = bool(kwargs.pop("trim_ws", trim_ws))
    skip_empty_rows = bool(kwargs.pop("skip_empty_rows", True))
    for r, p in _READR_ALIASES:
        if r in kwargs:
            kwargs[p] = kwargs.pop(r)
    if kwargs.get("comment_prefix") == "":
        del kwargs["comment_prefix"]
    if kwargs.get("quote_char") == "":
        kwargs["quote_char"] = None
    if isinstance(kwargs.get("n_rows"), float) and math.isinf(kwargs["n_rows"]):
        del kwargs["n_rows"]
    kwargs.setdefault("null_values", list(_READR_NA))
    if "col_names" in kwargs:
        col_names = kwargs.pop("col_names")
        if col_names is False:
            kwargs["has_header"] = False
        elif isinstance(col_names, (list, tuple)):
            kwargs["has_header"] = False
            kwargs["new_columns"] = list(col_names)

    if isinstance(source, str) and "\n" in source:
        source = _io.BytesIO(source.encode())
    elif hasattr(source, "read"):
        data = source.read()
        source = _io.BytesIO(data.encode() if isinstance(data, str) else data)

    def one(src):
        src, kw = _readr_fields(src, kwargs, trim_ws, skip_empty_rows)
        out = _polars_read_csv(src, *args, **kw)
        if isinstance(src, _io.BytesIO):
            src.seek(0)
        return _readr_doubles(out, src, args, kw)

    if isinstance(source, (list, tuple)):
        out = _pl.concat([one(p) for p in source], how="vertical_relaxed")
    else:
        out = one(source)
    if readr_names:
        out.columns = [f"X{i}" for i in range(1, out.width + 1)]
    return out


def read_csv(source, *args, **kwargs):
    """``readr::read_csv`` over polars ``read_csv``.

    readr's argument names are taken for polars' (``na=`` for
    ``null_values=``, ``skip=`` for ``skip_rows=``, ``comment=`` for
    ``comment_prefix=``, ``n_max=`` for ``n_rows=``, ``guess_max=`` for
    ``infer_schema_length=``, ``quote=`` for ``quote_char=``), and
    ``col_names=False`` reads no header and names the columns ``X1``…``Xn``
    as readr does, ``col_names=[...]`` names them; any other argument is
    polars'. readr's defaults hold: ``""`` and ``"NA"`` are missing, quoted
    or not (``na``); fields are trimmed of spaces and tabs (``trim_ws=True``);
    lines of only whitespace are dropped (``skip_empty_rows=True``); and, with
    ``comment=``, so is the rest of a line from the comment on, as vroom reads
    each field (:func:`hea._vroom.fields_pass`). Translated R scripts drop
    readr's ``col_types=`` and ``id=``.

    Column types are polars' guesses. The values of a double column are
    readr's: vroom's ``bsd_strtod``, which keeps 18 significant digits and
    clamps the exponent to 307 (``hea._vroom``), so the same file gives the
    same numbers in R and hea, where polars' correctly rounded parse differs
    from readr's in the last bit for about one value in six.

    A compressed file, a URL or a glob goes to polars as it is, without
    vroom's field rules.
    """
    return _read_delimited(source, args, kwargs, True)


def read_tsv(source, *args, **kwargs):
    """``readr::read_tsv``: :func:`read_csv` on tab-separated text."""
    kwargs["separator"] = "\t"
    return _read_delimited(source, args, kwargs, True)


def read_delim(source, delim=None, *args, **kwargs):
    """``readr::read_delim``: :func:`read_csv` with the separator ``delim``,
    fields untrimmed unless ``trim_ws=True``. Without ``delim``, vroom's
    guess (:func:`hea._vroom.guess_delim`) over the first 20 lines."""
    import io as _io

    from ._vroom import guess_delim

    if delim is not None and not delim:
        raise ValueError(
            "`delim` must be at least one character, use `read_table()` for "
            "whitespace delimited input."
        )
    if delim is None:
        src = source
        if isinstance(src, str) and "\n" in src:
            src = source = _io.BytesIO(src.encode())
        elif hasattr(src, "read") and not isinstance(src, _io.BytesIO):
            data = src.read()
            src = source = _io.BytesIO(data.encode() if isinstance(data, str) else data)
        quote = kwargs.get("quote", kwargs.get("quote_char", '"'))
        with _text_buffer(src) as buf:
            if buf is None:
                raise ValueError(
                    "`delim` is needed for a source that is not local text"
                )
            delim = guess_delim(
                buf,
                int(kwargs.get("skip", kwargs.get("skip_rows", 0))),
                (kwargs.get("comment", kwargs.get("comment_prefix")) or "").encode(),
                ord(quote) if quote else 0,
                bool(kwargs.get("skip_empty_rows", True)),
            )
    kwargs["separator"] = delim
    return _read_delimited(source, args, kwargs, False)


__all__ = [  # noqa: PLE0604 - _READERS/_SCANNERS are the source of truth
    *_READERS,
    *_SCANNERS,
    "read_ipc_schema",
    "read_parquet_metadata",
    "read_parquet_schema",
    "read_tsv",
    "read_delim",
    "data",
    "map_data",
]

del _name


_RDATASETS_PKG_ALIAS = {"R": "datasets"}


_KNOWN_TS_DATASETS: dict[tuple[str, str], float] = {
    ("datasets", "AirPassengers"): 12.0,  # monthly
    ("datasets", "BJsales"): 1.0,
    ("datasets", "BJsales.lead"): 1.0,
    ("datasets", "JohnsonJohnson"): 4.0,  # quarterly
    ("datasets", "LakeHuron"): 1.0,
    ("datasets", "Nile"): 1.0,
    ("datasets", "UKDriverDeaths"): 12.0,
    ("datasets", "UKgas"): 4.0,
    ("datasets", "USAccDeaths"): 12.0,
    ("datasets", "WWWusage"): 1.0,
    ("datasets", "airmiles"): 1.0,
    ("datasets", "austres"): 4.0,
    ("datasets", "co2"): 12.0,
    ("datasets", "discoveries"): 1.0,
    ("datasets", "fdeaths"): 12.0,
    ("datasets", "freeny.y"): 4.0,
    ("datasets", "ldeaths"): 12.0,
    ("datasets", "lh"): 1.0,
    ("datasets", "lynx"): 1.0,
    ("datasets", "mdeaths"): 12.0,
    ("datasets", "nhtemp"): 1.0,
    ("datasets", "nottem"): 12.0,
    ("datasets", "presidents"): 4.0,
    ("datasets", "sunspot.month"): 12.0,
    ("datasets", "sunspot.year"): 1.0,
    ("datasets", "sunspots"): 12.0,
    ("datasets", "treering"): 1.0,
    ("datasets", "uspop"): 0.1,
}


def _apply_ts_metadata(df: DataFrame, package: str, name: str) -> DataFrame:
    """Stamp ``_ts_meta`` on ``df`` if ``(package, name)`` is in the known
    R ts table. Otherwise return the frame unchanged.
    """
    canon_pkg = _RDATASETS_PKG_ALIAS.get(package, package)
    freq = _KNOWN_TS_DATASETS.get((canon_pkg, name))
    if freq is None:
        return df
    if list(df.columns) != ["time", "value"]:
        return df  # CSV shape unexpectedly diverged; skip silently.
    from .tidy.dataframe import TsMeta

    start = float(df["time"][0])
    end = float(df["time"][-1])
    df._ts_meta = TsMeta(start=start, end=end, frequency=freq)
    return df


# The source tree's ``datasets/``, beside the ``hea`` package in a checkout
# or an editable install (a wheel does not carry it).
_SOURCE_DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def _datasets_roots() -> list[Path]:
    """The ``datasets/`` directories walked up from CWD, then the source
    tree's, each once."""
    roots: list[Path] = []
    seen: set[Path] = set()
    cwd = Path.cwd()
    for root in (*(a / "datasets" for a in (cwd, *cwd.parents)), _SOURCE_DATASETS):
        if not root.is_dir():
            continue
        try:
            real = root.resolve()
        except OSError:
            real = root
        if real not in seen:
            seen.add(real)
            roots.append(root)
    return roots


def _find_datasets_file(*parts: str) -> Path | None:
    """The first ``datasets/<parts>`` among :func:`_datasets_roots`."""
    for root in _datasets_roots():
        candidate = root.joinpath(*parts)
        if candidate.is_file():
            return candidate
    return None


def _find_bundled_dataset(package: str, name: str) -> Path | None:
    """A bundled ``datasets/{package}/{name}.csv`` (:func:`_find_datasets_file`)."""
    return _find_datasets_file(package, f"{name}.csv")


def _find_schema(package: str, name: str) -> Path | None:
    """``datasets/{package}/{name}.schema.json`` (:func:`_find_datasets_file`)."""
    return _find_datasets_file(package, f"{name}.schema.json")


def _normalize_rownames(df: pl.DataFrame) -> pl.DataFrame:
    """Standardize the row-id column rdatasets injects."""
    if "rownames" not in df.columns:
        return df
    rn = df["rownames"]
    if rn.dtype.is_integer() and rn.to_list() == list(range(1, df.height + 1)):
        return df.drop("rownames")
    return df.rename({"rownames": "rowname"})


_DATA_EXTRA_HINT = (
    'the rdatasets corpus needs hea\'s "data" extra: '
    'pip install "hea[data]"  (or: uv add "hea[data]")'
)


def _have_rdatasets() -> bool:
    """Whether the ``data`` extra is installed."""
    from importlib.util import find_spec

    return find_spec("rdatasets") is not None


def _from_pandas(df):
    """``pl.from_pandas``, with the missing-``pyarrow`` error made actionable."""
    try:
        return pl.from_pandas(df)
    except ImportError as e:  # polars: "pyarrow is required for converting ..."
        raise ImportError(f"{e}\n\n{_DATA_EXTRA_HINT}") from e


def _try_load_rdatasets(package: str, name: str) -> pl.DataFrame | None:
    """Load ``(package, name)`` from the ``rdatasets`` package, or None if missing."""
    try:
        import rdatasets
    except ImportError:
        return None
    rd_pkg = _RDATASETS_PKG_ALIAS.get(package, package)
    if rd_pkg not in rdatasets.packages():
        return None
    items = {it.removesuffix(".pkl") for it in rdatasets.items(rd_pkg)}
    if name not in items:
        return None
    df = _from_pandas(rdatasets.data(rd_pkg, name))
    return _normalize_rownames(df)


_data_ordered_cols: set[str] = set()


def _schema_prefers_bundled(package: str, name: str) -> bool:
    """Whether the dataset's schema sidecar puts its bundled CSV ahead of
    rdatasets (``"bundled": true``)."""
    path = _find_schema(package, name)
    if path is None:
        return False
    try:
        return bool(json.loads(path.read_text()).get("bundled"))
    except (OSError, json.JSONDecodeError):
        return False


_STORAGE_DTYPES = {"double": pl.Float64, "integer": pl.Int64, "character": pl.String}


def _storage_expr(col: str, mode: str, dtype: pl.DataType) -> pl.Expr | None:
    """The cast giving column ``col`` (now ``dtype``) R's storage mode
    ``mode``, or ``None`` when it has it already: a double R stores whole
    numbers in reads back as integer, an integer with NAs as a float (its
    NaNs become nulls), a character column of numbers as a number."""
    target = _STORAGE_DTYPES.get(mode)
    if target is None or dtype == target:
        return None
    if mode == "integer" and not dtype.is_integer():
        return pl.col(col).fill_nan(None).cast(target) if dtype.is_float() else None
    if mode == "double" and dtype.is_float():
        return None
    return pl.col(col).cast(target)


def _apply_dataset_schema(df: pl.DataFrame, schema_path: Path | None) -> pl.DataFrame:
    """Apply the JSON schema sidecar at ``schema_path``, if present: its
    ``factors`` become ``pl.Enum`` columns, and its ``storage`` columns are
    cast to R's storage mode (``double`` to ``Float64``, ``integer`` to
    ``Int64``, ``character`` to ``String``)."""
    if schema_path is None or not schema_path.is_file():
        return df
    try:
        sch = json.loads(schema_path.read_text())
    except (OSError, json.JSONDecodeError):
        return df
    storage = sch.get("storage") or {}
    casts = [
        e
        for col, mode in storage.items()
        if col in df.columns
        and (e := _storage_expr(col, mode, df.schema[col])) is not None
    ]
    if casts:
        df = df.with_columns(casts)
    factors = sch.get("factors") or {}
    if not factors:
        return df
    exprs = []
    new_ordered = set()
    for col, spec in factors.items():
        if col not in df.columns:
            continue
        levels = [str(v) for v in spec.get("levels", [])]
        if not levels:
            continue
        exprs.append(pl.col(col).cast(pl.Utf8).cast(pl.Enum(levels)))
        if spec.get("ordered"):
            new_ordered.add(col)
    if exprs:
        df = df.with_columns(exprs)
    if new_ordered:
        _data_ordered_cols.update(new_ordered)
        set_ordered_cols(frozenset(_data_ordered_cols))
    return df


@functools.lru_cache(maxsize=1)
def _rdatasets_index() -> dict[str, frozenset[str]]:
    """``{name: frozenset(packages)}`` for everything rdatasets carries."""
    try:
        import rdatasets
    except ImportError:
        return {}
    index: dict[str, set[str]] = {}
    for rd_pkg in rdatasets.packages():
        display_pkg = "R" if rd_pkg == "datasets" else rd_pkg
        for it in rdatasets.items(rd_pkg):
            name = it.removesuffix(".pkl")
            index.setdefault(name, set()).add(display_pkg)
    return {name: frozenset(pkgs) for name, pkgs in index.items()}


def _bundled_index() -> dict[str, set[str]]:
    """``{name: {packages}}`` from the ``datasets/`` trees of
    :func:`_datasets_roots`."""
    index: dict[str, set[str]] = {}
    for root in _datasets_roots():
        for pkg_dir in root.iterdir():
            if not pkg_dir.is_dir():
                continue
            pkg = pkg_dir.name
            for f in pkg_dir.iterdir():
                if f.suffix == ".csv":
                    name = f.stem
                elif f.name.endswith(".schema.json"):
                    name = f.name[: -len(".schema.json")]
                else:
                    continue
                index.setdefault(name, set()).add(pkg)
    return index


def _dataset_index() -> dict[str, list[str]]:
    """Merged ``{name: sorted(packages)}`` index across rdatasets and
    locally-bundled ``datasets/``. Drives ``data()``'s name-only
    resolution and clearer error messages on missing entries.
    """
    rd = _rdatasets_index()
    bundled = _bundled_index()
    merged: dict[str, set[str]] = {n: set(pkgs) for n, pkgs in rd.items()}
    for name, pkgs in bundled.items():
        merged.setdefault(name, set()).update(pkgs)
    return {n: sorted(pkgs) for n, pkgs in merged.items()}


def data(
    name: str,
    package: str | None = None,
    save_to: str = "./data",
    overwrite: bool = False,
) -> DataFrame:
    """Load a named dataset.

    Resolution
    ----------
    Pass ``name`` alone and hea searches the merged rdatasets +
    bundled-``datasets/`` index. If exactly one package carries that
    name, it's used. If multiple do, you get an error listing the
    candidates. If none does, you get an error saying so — without a
    doomed GitHub download.

    Pass ``package`` explicitly to override (or to pick between
    ambiguous names). Resolution order with ``package`` set:

    1. ``rdatasets`` — for any of its 75 packages (``MASS``, ``lme4``,
       ``nlme``, ``HistData``, ``ggplot2``, ``palmerpenguins``, …; see
       ``rdatasets.packages()``). The label ``"R"`` is aliased to
       rdatasets's ``"datasets"`` (R's built-in data). Offline,
       deterministic, ships with the package. The ``rownames`` column
       rdatasets injects is dropped.
    2. Bundled ``datasets/{package}/{name}.csv`` walked up from CWD, then
       in the source tree beside the package —
       used for ``faraway``/``gamair``/``mgcv``/``rstanarm``/``synthetic``
       (not in rdatasets) and the few items rdatasets doesn't carry
       (e.g. ``lme4::ergoStool``).
    3. CSV download into ``save_to/{package}/{name}.csv`` — last resort,
       used when ``hea`` is installed outside the source repo and no
       bundled CSV exists. Pass ``overwrite=True`` to force a re-fetch.
       A dataset the GitHub mirror does not have raises an error naming
       it rather than the bare 404.

    A JSON schema sidecar (``datasets/{package}/{name}.schema.json``) is
    loaded next and used to restore R's types: columns listed under
    ``storage`` are cast to R's storage mode (``double`` to ``Float64``,
    ``integer`` to ``Int64``, ``character`` to ``String``), so a numeric
    column R holds as double is not read as integers from whole-number
    values; columns listed under ``factors`` are cast to ``pl.Enum``, and
    ones with ``ordered: true`` are registered for poly contrasts. The sidecar is
    looked up as the bundled CSV is, so it applies
    even when the data itself came from rdatasets (which strips factor
    info on the way out of pandas). A sidecar with ``"bundled": true``
    puts the bundled CSV ahead of rdatasets, for a dataset whose rdatasets
    copy does not hold R's values exactly (``lme4::grouseticks``'s
    ``cHEIGHT``, rounded to 16 significant digits there).
    """
    if package is None:
        idx = _dataset_index()
        candidates = idx.get(name, [])
        if not candidates:
            hint = "" if _have_rdatasets() else f"\n\n{_DATA_EXTRA_HINT}"
            raise ValueError(
                f"data(): {name!r} not found in rdatasets or any "
                "bundled datasets/ directory. Pass `package=` "
                f"explicitly to attempt a GitHub download.{hint}"
            )
        if len(candidates) > 1:
            quoted = ", ".join(repr(p) for p in candidates)
            raise ValueError(
                f"data(): {name!r} is ambiguous — found in {quoted}. "
                f"Pass `package=` to disambiguate, e.g. "
                f"data({name!r}, package={candidates[0]!r})."
            )
        package = candidates[0]
    else:
        idx = _dataset_index()
        if name in idx and package not in idx[name]:
            hint = "" if _have_rdatasets() else f"\n\n{_DATA_EXTRA_HINT}"
            quoted = ", ".join(repr(p) for p in idx[name])
            raise ValueError(
                f"data(): {name!r} not in package {package!r}. "
                f"Available packages with this name: {quoted}.{hint}"
            )

    df: pl.DataFrame | None = None

    if not overwrite:
        bundled = _find_bundled_dataset(package, name)
        if bundled is None or not _schema_prefers_bundled(package, name):
            df = _try_load_rdatasets(package, name)
        if df is None and bundled is not None:
            df = pl.read_csv(bundled, null_values="NA")

    if df is None:
        datapath = os.path.join(save_to, package)
        csv_path = Path(datapath) / f"{name}.csv"
        if not csv_path.exists() or overwrite:
            created_dirs = [
                Path(p) for p in (save_to, datapath) if not os.path.exists(p)
            ]
            os.makedirs(datapath, exist_ok=True)
            print(f"Downloading {name} (from {package})...")
            base = f"https://raw.githubusercontent.com/huangziwei/hea/main/datasets/{package}/{name}"
            try:
                urllib.request.urlretrieve(f"{base}.csv", csv_path)
            except urllib.error.HTTPError as e:
                csv_path.unlink(missing_ok=True)
                for p in reversed(created_dirs):
                    try:
                        p.rmdir()
                    except OSError:
                        pass
                if e.code == 404:
                    hint = "" if _have_rdatasets() else f"\n\n{_DATA_EXTRA_HINT}"
                    suggestions = idx.get(name, [])
                    if suggestions:
                        quoted = ", ".join(repr(p) for p in suggestions)
                        raise ValueError(
                            f"data(): {name!r} not in package {package!r} "
                            f"(404 from GitHub). Available in: {quoted}.{hint}"
                        ) from None
                    raise ValueError(
                        f"data(): {name!r} not in package {package!r} "
                        "(404 from GitHub) and not in any other known "
                        f"package.{hint}"
                    ) from None
                raise
            except Exception:
                csv_path.unlink(missing_ok=True)
                for p in reversed(created_dirs):
                    try:
                        p.rmdir()
                    except OSError:
                        pass
                raise
            try:
                urllib.request.urlretrieve(
                    f"{base}.schema.json", csv_path.with_suffix(".schema.json")
                )
            except urllib.error.HTTPError:
                pass
        df = pl.read_csv(csv_path, null_values="NA")

    df = _apply_dataset_schema(df, _find_schema(package, name))
    out = DataFrame._from_pydf(df._df)
    return _apply_ts_metadata(out, package, name)


_MAP_DATA_NAMES = (
    "world",
    "world2",
    "usa",
    "state",
    "county",
    "nz",
    "france",
    "italy",
    "lakes",
)


def _find_bundled_map(name: str) -> Path | None:
    """``datasets/maps/{name}.parquet`` (:func:`_find_datasets_file`)."""
    return _find_datasets_file("maps", f"{name}.parquet")


def map_data(
    name: str, *, save_to: str = "./data", overwrite: bool = False
) -> DataFrame:
    """Load a bundled map polygon dataset, mirroring ``ggplot2::map_data()``.

    Returns a frame with columns ``long``, ``lat``, ``group``, ``order``,
    ``region``, ``subregion`` — ready for ``geom_polygon(aes(x=long,
    y=lat, group=group))``. Pair with ``coord_quickmap()`` for a
    rough-and-ready Mercator-ish projection.

    Available names: ``world``, ``world2``, ``usa``, ``state``,
    ``county``, ``nz``, ``france``, ``italy``, ``lakes``. Data was
    extracted from R's ``maps`` package (originally CIA World Data Bank
    II — public domain).

    Resolution mirrors :func:`data`: bundled ``datasets/maps/`` walked
    up from CWD, then in the source tree; on miss, a parquet download into
    ``save_to/maps/{name}.parquet`` (set ``overwrite=True`` to refetch).
    """
    if name not in _MAP_DATA_NAMES:
        raise ValueError(
            f"map_data(): unknown map {name!r}. "
            f"Available: {', '.join(_MAP_DATA_NAMES)}."
        )

    df: pl.DataFrame | None = None
    if not overwrite:
        bundled = _find_bundled_map(name)
        if bundled is not None:
            df = pl.read_parquet(bundled)

    if df is None:
        datapath = os.path.join(save_to, "maps")
        pq_path = Path(datapath) / f"{name}.parquet"
        if not pq_path.exists() or overwrite:
            created_dirs = [
                Path(p) for p in (save_to, datapath) if not os.path.exists(p)
            ]
            os.makedirs(datapath, exist_ok=True)
            print(f"Downloading map_data({name!r})...")
            url = (
                "https://raw.githubusercontent.com/huangziwei/hea/main/"
                f"datasets/maps/{name}.parquet"
            )
            try:
                urllib.request.urlretrieve(url, pq_path)
            except Exception:
                pq_path.unlink(missing_ok=True)
                for p in reversed(created_dirs):
                    try:
                        p.rmdir()
                    except OSError:
                        pass
                raise
        df = pl.read_parquet(pq_path)

    return DataFrame._from_pydf(df._df)

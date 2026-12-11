"""base's ``paste`` and ``paste0``: paste.c's ``do_paste``."""

from __future__ import annotations

import itertools

import numpy as np
import polars as pl

from .coerce import _character_values, as_bool2


def _first_string(x, message: str) -> str:
    """``x``'s first string, R's error ``message`` unless ``x`` is a
    character vector whose first element is not NA (``isString(x) &&
    LENGTH(x) > 0 && STRING_ELT(x, 0) != NA_STRING``)."""
    if isinstance(x, str):
        return x
    if isinstance(x, pl.Series):
        vals = x.to_list() if x.dtype == pl.String else None
    elif isinstance(x, (list, tuple, np.ndarray)):
        a = np.asarray(x, dtype=object).ravel().tolist()
        vals = a if a and all(v is None or isinstance(v, str) for v in a) else None
    else:
        vals = None
    if not vals or vals[0] is None:
        raise ValueError(message)
    return vals[0]


def _do_paste(args, sep: str, collapse, recycle0: bool):
    """``do_paste`` on the evaluated ``...``: each argument as
    ``as.character`` gives it (NA as ``"NA"``), recycled to the longest,
    element ``i`` of every argument joined by ``sep`` (a zero-length
    argument contributes ``""`` and its separator); then, given
    ``collapse``, those joined by it into one string."""
    vectors = []
    maxlen = 0
    for a in args:
        v = ["NA" if s is None else s for s in _character_values(a)]
        if recycle0 and not v:
            return "" if collapse is not None else []
        maxlen = max(maxlen, len(v))
        vectors.append(v)
    if maxlen == 0:
        return "" if collapse is not None else []
    columns = [
        v
        if len(v) == maxlen
        else itertools.repeat("", maxlen)
        if not v
        else itertools.islice(itertools.cycle(v), maxlen)
        for v in vectors
    ]
    out = list(map(sep.join, zip(*columns, strict=True)))
    if collapse is not None:
        return collapse.join(out)
    return out


def _paste(args, sep: str, collapse, recycle0):
    recycle0 = as_bool2(recycle0)
    if collapse is not None:
        collapse = _first_string(collapse, "invalid 'collapse' argument")
    exprs = [i for i, a in enumerate(args) if isinstance(a, pl.Expr)]
    if exprs:

        def run(series):
            filled = list(args)
            for i, s in zip(exprs, series, strict=True):
                filled[i] = s
            out = _do_paste(filled, sep, collapse, recycle0)
            return pl.Series([out] if collapse is not None else out, dtype=pl.String)

        return pl.map_batches(
            [args[i] for i in exprs],
            run,
            return_dtype=pl.String,
            returns_scalar=collapse is not None,
        )
    out = _do_paste(args, sep, collapse, recycle0)
    if collapse is not None:
        return out
    if any(isinstance(a, pl.Series) for a in args):
        return pl.Series(out, dtype=pl.String)
    return np.array(out, dtype=str)


def paste(*args, sep=" ", collapse=None, recycle0=False, **kwargs):
    """base's ``paste(..., sep = " ", collapse = NULL, recycle0 = FALSE)``.

    Each argument becomes ``as.character`` of it (a number to 15
    significant digits, ``NA`` as ``"NA"``, ``None`` a zero-length
    argument), the arguments are recycled to the longest and element by
    element joined by ``sep``; with ``collapse`` the results are joined by
    it into one string. A zero-length argument contributes ``""``, or with
    ``recycle0 = TRUE`` makes the result zero-length (``""`` when
    collapsed). Keyword arguments other than these are more of ``...``,
    after the positional ones.

    Returns a string array, a ``pl.Series`` if an argument is one, a polars
    expression if an argument is one, or a string when collapsed.
    """
    sep = _first_string(sep, "invalid separator")
    return _paste((*args, *kwargs.values()), sep, collapse, recycle0)


def paste0(*args, collapse=None, recycle0=False, **kwargs):
    """base's ``paste0(..., collapse = NULL, recycle0 = FALSE)``:
    :func:`paste` with no separator. A ``sep=`` keyword is one more of
    ``...``, pasted as R pastes it."""
    return _paste((*args, *kwargs.values()), "", collapse, recycle0)

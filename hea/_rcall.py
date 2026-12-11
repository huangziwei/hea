"""What R's ``match.call`` keeps of a model call that Python does not:
the names the caller passed its arguments as.

A leaf module, so every model constructor can record them.
"""

from __future__ import annotations

import sys


def _user_frame():
    """The innermost frame outside the hea package: where the user's call
    was written."""
    f = sys._getframe(1)
    while f is not None:
        mod = f.f_globals.get("__name__", "")
        if mod != "hea" and not mod.startswith("hea."):
            return f
        f = f.f_back
    return None


def call_arg_names(**args) -> dict:
    """For each argument given, the variable it was passed as in the
    caller's frame — the one non-underscore name bound to that object
    among its locals, else among its globals — as ``match.call`` keeps the
    expression a print method deparses. Arguments not given, or not bound
    to exactly one name, are left out."""
    frame = _user_frame()
    out: dict = {}
    if frame is None:
        return out
    try:
        for arg, obj in args.items():
            if obj is None:
                continue
            for scope in (frame.f_locals, frame.f_globals):
                found = {
                    k for k, v in scope.items() if v is obj and not k.startswith("_")
                }
                if found:
                    if len(found) == 1:
                        out[arg] = [found.pop()]
                    break
    finally:
        del frame
    return out


def call_lines(fn: str, args) -> list[str]:
    """``deparse(call)``'s lines for the call ``fn(name = value, ...)``:
    ``args`` are ``(name, node)`` pairs of :mod:`hea.formula` nodes in the
    order ``match.call`` leaves them (the function's formals)."""
    from .formula import Call, deparse_lines

    return deparse_lines(Call(fn, [], dict(args)))

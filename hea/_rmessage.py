"""R's ``message()`` as a condition a caller can capture.

R signals a message as a condition: a ``withCallingHandlers(message = ...)``
handler that invokes ``muffleMessage`` keeps it (lme4's ``factory`` does, for
every refit of ``bootMer``), and an unhandled one is written to stderr.
:func:`message` hands the text to the innermost handler installed with
:func:`handling_messages`, else writes it and a newline to stderr.

A leaf module, so model code anywhere in hea can use it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_HANDLERS: ContextVar[tuple[Callable[[str], None], ...]] = ContextVar(
    "r_message_handlers", default=()
)


def message(text: str) -> None:
    """``message(text)``: the condition message is ``text`` and a newline."""
    handlers = _HANDLERS.get()
    if handlers:
        handlers[-1](text + "\n")
    else:
        sys.stderr.write(text + "\n")


@contextmanager
def handling_messages(handler: Callable[[str], None]) -> Iterator[None]:
    """Within the block, :func:`message` calls go to ``handler`` (with the
    condition message, newline included) instead of stderr."""
    token = _HANDLERS.set((*_HANDLERS.get(), handler))
    try:
        yield
    finally:
        _HANDLERS.reset(token)

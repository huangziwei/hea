"""No-op stand-ins for R base-graphics calls hea doesn't render yet.

The lmwr scripts pepper their plotting blocks with R-specific calls
(``pdf()`` / ``dev.off()`` to open and close PDF devices, ``image()``
for matrix heatmaps, ``stripchart()`` for 1-D scatter-by-group).
Translating each to a real matplotlib
equivalent is a separate port; for now we accept the calls and do
nothing, so scripts can run end-to-end and surface their *real*
parity gaps instead of bouncing off graphics surface that's not the
point of the test.
"""

from __future__ import annotations


def pdf(file=None, height=None, width=None, **kwargs):
    """R: open a PDF graphics device. Stub — does not write a PDF.

    The translated script still runs every subsequent plotting call;
    you just won't get a PDF on disk. Pair with :func:`dev_off`.
    """
    return


def dev_off(*args, **kwargs):
    """R: close the current graphics device. Stub — no-op."""
    return


def image(*args, **kwargs):
    """R: ``image(matrix)`` — heatmap-style render of a matrix. Stub."""
    return


def stripchart(*args, **kwargs):
    """R: 1-D scatter by group. Stub — no plot is drawn."""
    return

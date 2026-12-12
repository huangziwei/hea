"""grid's layout of a viewport's rows and columns (layout.c's
``calcViewportLayout``) for widths and heights in inches or in null
units, with ``respect``."""

from __future__ import annotations


def _allocation_remaining(initial: float, remaining: float) -> bool:
    """``allocationRemaining``: whether any of ``initial`` is left."""
    if initial == 0:
        return True
    if initial > 0:
        return remaining > 0
    return remaining < 0


def layout_sizes(widths, heights, respect, parent_w, parent_h):
    """The sizes, in inches, grid gives the columns and rows of a layout
    in a ``parent_w`` by ``parent_h`` inch viewport.

    ``widths`` and ``heights`` hold ``(value, null)`` pairs, ``value`` in
    inches or, when ``null``, in null units. ``respect`` is True, False or
    the set of ``(row, col)`` cells respected (grid's respect matrix): a
    column is respected under True, or when it holds a respected cell.
    Absolute sizes are allocated first (``allocateKnownWidths``). Then,
    while space remains, the respected null columns and rows take one
    scale, each null unit the remaining width over the sum of all null
    widths or the remaining height over that of all null heights,
    whichever is smaller (``allocateRespected``). The other null columns
    and rows share what is left in proportion, or get nothing when none
    is (``allocateRemainingWidth``/``Height``). Returns the column widths
    and the row heights."""
    ncol, nrow = len(widths), len(heights)
    if respect is True:
        col_respected = [True] * ncol
        row_respected = [True] * nrow
    elif not respect:
        col_respected = [False] * ncol
        row_respected = [False] * nrow
    else:
        col_respected = [
            any((i, j) in respect for i in range(nrow)) for j in range(ncol)
        ]
        row_respected = [
            any((i, j) in respect for j in range(ncol)) for i in range(nrow)
        ]

    out_w = [0.0] * ncol
    out_h = [0.0] * nrow
    reduced_w, reduced_h = parent_w, parent_h
    for j, (value, null) in enumerate(widths):
        if not null:
            out_w[j] = value
            reduced_w -= value
    for i, (value, null) in enumerate(heights):
        if not null:
            out_h[i] = value
            reduced_h -= value

    if (
        _allocation_remaining(parent_w, reduced_w)
        or _allocation_remaining(parent_h, reduced_h)
    ) and respect:
        sum_w = sum(value for value, null in widths if null)
        sum_h = sum(value for value, null in heights if null)
        temp_w, temp_h = reduced_w, reduced_h
        if temp_h * sum_w > sum_h * temp_w:
            denom, mult = sum_w, temp_w
        else:
            denom, mult = sum_h, temp_h
        for j, (value, null) in enumerate(widths):
            if null and col_respected[j]:
                # respect with no null height: the widths as if unrespected
                if sum_h == 0:
                    denom, mult = sum_w, temp_w
                out_w[j] = value / denom * mult
                reduced_w -= out_w[j]
        for i, (value, null) in enumerate(heights):
            if null and row_respected[i]:
                if sum_w == 0:
                    denom, mult = sum_h, temp_h
                out_h[i] = value / denom * mult
                reduced_h -= out_h[i]

    for sizes, values, respected, parent, reduced in (
        (out_w, widths, col_respected, parent_w, reduced_w),
        (out_h, heights, row_respected, parent_h, reduced_h),
    ):
        if not _allocation_remaining(parent, reduced):
            continue
        total = sum(
            value for (value, null), r in zip(values, respected) if null and not r
        )
        if total > 0:
            for k, ((value, null), r) in enumerate(zip(values, respected)):
                if null and not r:
                    sizes[k] = reduced * value / total
    return out_w, out_h

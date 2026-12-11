"""R's sort.c routines that more than one port needs."""

from __future__ import annotations


def revsort(a: list[float], ib: list[int]) -> None:
    """R's ``revsort`` (sort.c): ``a`` into descending order by heapsort,
    ``ib`` carried alongside, in place. Not stable: ties come out in the
    heap's order, which R's callers then see."""
    n = len(a)
    if n <= 1:
        return
    # 1-based, as R writes it
    lo = (n >> 1) + 1
    ir = n
    while True:
        if lo > 1:
            lo -= 1
            ra = a[lo - 1]
            ii = ib[lo - 1]
        else:
            ra = a[ir - 1]
            ii = ib[ir - 1]
            a[ir - 1] = a[0]
            ib[ir - 1] = ib[0]
            ir -= 1
            if ir == 1:
                a[0] = ra
                ib[0] = ii
                return
        i = lo
        j = lo << 1
        while j <= ir:
            if j < ir and a[j - 1] > a[j]:
                j += 1
            if ra > a[j - 1]:
                a[i - 1] = a[j - 1]
                ib[i - 1] = ib[j - 1]
                i = j
                j += i
            else:
                j = ir + 1
        a[i - 1] = ra
        ib[i - 1] = ii

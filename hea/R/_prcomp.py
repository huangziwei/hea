"""stats' ``"prcomp"`` object, as far as lme4's ``rePCA`` builds it, and
the ``"prcomplist"`` list ``rePCA`` returns."""

from __future__ import annotations

import numpy as np

from .._rformat import r_is_valid_name, r_print_matrix, r_print_vector


class Prcomp:
    """A ``prcomp``: ``sdev`` the standard deviations of the components,
    ``rotation`` their loadings (columns), ``center`` and ``scale`` as
    ``prcomp`` records them (``False`` when not applied)."""

    def __init__(self, sdev, rotation, center=False, scale=False):
        self.sdev = np.asarray(sdev, dtype=float)
        self.rotation = np.asarray(rotation, dtype=float)
        self.center = center
        self.scale = scale

    def _print_text(self) -> str:
        """``print.prcomp``: the standard deviations, then the rotation."""
        r, c = self.rotation.shape
        return (
            f"Standard deviations (1, .., p={self.sdev.size}):\n"
            + r_print_vector(self.sdev)
            + f"\nRotation (n x k) = ({r} x {c}):\n"
            + r_print_matrix(self.rotation)
        )

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")


class PrcompList(dict):
    """lme4's ``"prcomplist"``: a :class:`Prcomp` per grouping factor,
    printed as ``print.default`` prints the classed list."""

    def _print_text(self) -> str:
        out = "".join(
            f"${k if r_is_valid_name(k) else '`' + k + '`'}\n{v._print_text()}\n"
            for k, v in self.items()
        )
        return out + 'attr(,"class")\n[1] "prcomplist"\n'

    def __repr__(self) -> str:
        return self._print_text().removesuffix("\n")

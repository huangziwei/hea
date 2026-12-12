"""ggplot2's ``ggsave`` (save.R): a plot written to a file at a size in
inches, centimetres, millimetres or pixels, the format from the file's
extension, R's checks and messages."""

from __future__ import annotations

import math
import os
import re
import warnings

import numpy as np

from .._rmessage import message
from ._util import arg_match0, check_bool, r_color, stop_input_type

# the devices ggsave's ``validate_device`` lists, as matplotlib formats;
# None for one matplotlib has no writer for
_DEVICES = {
    "eps": "eps",
    "ps": "ps",
    "tex": None,
    "pdf": "pdf",
    "svg": "svg",
    "emf": None,
    "wmf": None,
    "png": "png",
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "bmp": "bmp",
    "tiff": "tiff",
    "tif": "tiff",
}

_PER_INCH = {"in": 1.0, "cm": 2.54, "mm": 2.54 * 10}


class _LastPlot:
    """ggsave's default ``plot``: :func:`get_last_plot` when it is called."""

    def __repr__(self) -> str:
        return "get_last_plot()"


_GET_LAST_PLOT = _LastPlot()


def _is_string(x) -> bool:
    return isinstance(x, (str, np.str_))


def check_string(x, arg: str, *, allow_empty=True, allow_null=False) -> None:
    """rlang's ``check_string``: one string, ``""`` only with
    ``allow_empty``, None (NULL) only with ``allow_null``."""
    if _is_string(x) and (allow_empty or x != ""):
        return
    if x is None and allow_null:
        return
    stop_input_type(x, "a single string", arg, allow_null=allow_null)


def _validate_path(path, filename, create_dir) -> str:
    """ggsave's ``validate_path``: ``filename`` (the first of several, with
    a warning) under ``path``; a missing directory made when
    ``create_dir``, else an error."""
    if (
        isinstance(filename, (list, tuple, np.ndarray))
        and len(filename) > 1
        and all(_is_string(f) for f in filename)
    ):
        warnings.warn(
            f"`filename` must have length 1, not {len(filename)}.\n"
            f"! Only the first, '{filename[0]}', will be used.",
            UserWarning,
            stacklevel=3,
        )
        filename = filename[0]
    check_string(filename, "filename", allow_empty=False)
    check_string(path, "path", allow_empty=False, allow_null=True)
    if path is not None:
        filename = os.path.join(path, filename)
    else:
        path = os.path.dirname(filename) or "."
    if os.path.isdir(path):
        return filename
    check_bool(create_dir, "create.dir")
    if create_dir:
        os.makedirs(path, exist_ok=True)
        if os.path.isdir(path):
            message(f"✔ Created directory: '{path}'.")
            return filename
    raise FileNotFoundError(
        f"Cannot find directory '{path}'.\n"
        "ℹ Please supply an existing directory or use `create.dir = TRUE`."
    )


def _parse_dpi(dpi) -> float:
    """ggsave's ``parse_dpi``: ``"screen"`` 72, ``"print"`` 300,
    ``"retina"`` 320, or one number."""
    if _is_string(dpi):
        dpi = arg_match0(dpi, ["screen", "print", "retina"], "dpi")
        return {"screen": 72, "print": 300, "retina": 320}[dpi]
    if isinstance(dpi, (int, float, np.integer, np.floating)) and not isinstance(
        dpi, (bool, np.bool_)
    ):
        return dpi
    stop_input_type(dpi, "a single number or string", "dpi")


def _file_ext(filename: str) -> str:
    """tools' ``file_ext``: the alphanumerics after the last dot."""
    m = re.search(r"\.([A-Za-z0-9]+)$", filename)
    return m.group(1) if m else ""


def _validate_device(device, filename: str) -> str:
    """ggsave's ``validate_device``: the device named, or the file's
    extension in lower case, as the matplotlib format that writes it."""
    if callable(device):
        raise NotImplementedError(
            "hea's ggsave takes a device by name: a graphics device function is R's"
        )
    if device is None:
        device = _file_ext(filename).lower()
        if device == "":
            raise ValueError(
                f"Can't save to {filename}.\n"
                "ℹ Either supply `filename` with a file extension or supply "
                "`device`."
            )
    if not _is_string(device):
        stop_input_type(device, "a string, function", "device", allow_null=True)
    if device not in _DEVICES:
        raise ValueError(f'Unknown graphics device "{device}"')
    fmt = _DEVICES[device]
    if fmt is None:
        raise NotImplementedError(
            f'matplotlib has no writer for the "{device}" graphics device'
        )
    return fmt


def _plot_dim(dim, scale=1, units="in", limitsize=True, dpi=300) -> list[float]:
    """ggsave's ``plot_dim``: the width and height in inches, times
    ``scale``; one not given (None, R's NA) 7 inches, announced. 50 inches
    or more is an error unless not ``limitsize``."""
    from .._rformat import r_format_num

    units = arg_match0(units, ["in", "cm", "mm", "px"], "units")
    per_inch = _PER_INCH.get(units, dpi)
    dim = [None if v is None else v / per_inch * scale for v in dim]
    if any(v is None for v in dim):
        dim = [7.0 if v is None else v for v in dim]
        dim_f = [r_format_num([v * per_inch], digits=3)[0] for v in dim]
        message(f"Saving {dim_f[0]} x {dim_f[1]} {units} image")
    if limitsize and any(v >= 50 for v in dim):
        name = {"in": "inches", "cm": "centimeters", "mm": "millimeters"}.get(
            units, "pixels"
        )
        msg = (
            f"Dimensions exceed 50 inches (`height` and `width` are specified in {name}"
        )
        msg += ")." if name == "pixels" else " not pixels)."
        raise ValueError(
            f"{msg}\nℹ If you're sure you want a plot that big, use "
            "`limitsize = FALSE`."
        )
    return dim


def _plot_fill(plot):
    """The plot's ``plot.background`` fill (``calc_element`` of the plot's
    theme), transparent when blank or NA; None for no ggplot."""
    from .core import ggplot
    from .theme import calc_element, element_blank, plot_theme

    if not isinstance(plot, ggplot):
        return None
    bg = calc_element("plot.background", plot_theme(plot._theme))
    if isinstance(bg, element_blank):
        return "transparent"
    fill = getattr(bg, "fill", None)
    if fill is None or (isinstance(fill, float) and math.isnan(fill)):
        return "transparent"
    return fill


def ggsave(
    filename,
    plot=_GET_LAST_PLOT,
    device=None,
    path=None,
    scale=1,
    width=None,
    height=None,
    units="in",
    dpi=300,
    limitsize=True,
    bg=None,
    create_dir=False,
    **kwargs,
):
    """ggplot2's ``ggsave``: ``plot`` (the last plot made, added to or
    shown by default) written to ``filename`` under ``path``, in the format
    of ``device`` or of the file's extension (eps, ps, pdf, svg, png, jpg,
    jpeg, bmp, tiff, tif), ``width`` by ``height`` in ``units`` (``"in"``,
    ``"cm"``, ``"mm"``, ``"px"``) times ``scale``, a missing one 7 inches,
    at ``dpi`` (a number, ``"screen"``, ``"print"`` or ``"retina"``). The
    device's background is ``bg``, else the plot's ``plot.background``
    fill, under the plot's own background. A list of plots draws each in
    turn: pages of a pdf, the last one otherwise. ``kwargs`` go to
    matplotlib's ``savefig``. Returns the file's name."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    if plot is _GET_LAST_PLOT:
        from .core import get_last_plot

        plot = get_last_plot()
    filename = _validate_path(path, filename, create_dir)
    dpi = _parse_dpi(dpi)
    fmt = _validate_device(device, filename)
    w, h = _plot_dim((width, height), scale, units, limitsize, dpi)
    plots = plot if isinstance(plot, list) else [plot]
    if bg is None:
        bg = _plot_fill(plots[0]) or "transparent"
    device_bg = to_rgba(r_color(bg))

    # the device's background on the figure's patch, the plot's own
    # background drawn over it
    figures = []
    for p in plots:
        fig = plt.figure(figsize=(w, h)) if p is None else p.draw(figsize=(w, h))
        fig.patch.set_facecolor(device_bg)
        figures.append(fig)
    try:
        if fmt == "pdf" and len(figures) > 1:
            from matplotlib.backends.backend_pdf import PdfPages

            with PdfPages(filename) as pdf:
                for fig in figures:
                    pdf.savefig(fig, dpi=dpi, facecolor=fig.patch.get_facecolor())
        elif fmt == "bmp":
            import io

            from PIL import Image

            buf = io.BytesIO()
            figures[-1].savefig(
                buf, format="png", dpi=dpi, facecolor=figures[-1].patch.get_facecolor()
            )
            buf.seek(0)
            Image.open(buf).convert("RGB").save(filename, format="BMP")
        else:
            fig = figures[-1]
            fig.savefig(
                filename,
                format=fmt,
                dpi=dpi,
                facecolor=fig.patch.get_facecolor(),
                **kwargs,
            )
    finally:
        for fig in figures:
            plt.close(fig)
    return filename


__all__ = ["ggsave"]

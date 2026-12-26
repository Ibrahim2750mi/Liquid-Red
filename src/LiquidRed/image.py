"""Save RGB frames as PNG files using only the standard library."""

import os
import struct
import zlib

import numpy as np


def _chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def png_bytes(rgb):
    """
    Encode an RGB image as PNG file contents.

    Parameters
    ----------
    rgb : array_like
        Image of shape ``(height, width, 3)`` with values in ``0..255``, such as
        :meth:`LiquidRed.grid.Renderer.to_image` or :meth:`LiquidRed.gui.Window.to_rgb`.

    Returns
    -------
    bytes
        A complete 8-bit RGB PNG file.

    Raises
    ------
    ValueError
        If the image is empty, has the wrong shape, or has values outside ``0..255``.
    """
    pixels = np.asarray(rgb)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ValueError(f"image must have shape (height, width, 3), got {pixels.shape}")
    if pixels.dtype != np.uint8:
        if pixels.dtype.kind not in "iuf" or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
            raise ValueError("image values must be numbers from 0 to 255")
        pixels = pixels.astype(np.uint8)
    height, width = pixels.shape[:2]

    # Each row starts with filter type 0 (no filter), followed by its RGB bytes.
    rows = np.zeros((height, width * 3 + 1), dtype=np.uint8)
    rows[:, 1:] = pixels.reshape(height, width * 3)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB, no interlace
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def save_png(path, rgb):
    """
    Save an RGB image as a PNG file.

    No extra packages are needed, so frames can be saved without Pillow, SDL or a display.

    Parameters
    ----------
    path : str or os.PathLike
        File to write.
    rgb : array_like
        Image of shape ``(height, width, 3)`` with values in ``0..255``.

    Examples
    --------
    >>> from LiquidRed.image import save_png
    >>> save_png("frame.png", renderer.to_image())  # doctest: +SKIP
    """
    data = png_bytes(rgb)
    with open(os.fspath(path), "wb") as f:
        f.write(data)

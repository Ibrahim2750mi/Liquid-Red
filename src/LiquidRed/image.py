"""Save and load PNG images using only the standard library."""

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


_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _unfilter(raw, height, stride, bpp):
    """Undo PNG row filters and return the image bytes as a ``(height, stride)`` array."""
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        kind = raw[pos]
        row = bytearray(raw[pos + 1 : pos + 1 + stride])
        pos += stride + 1
        if kind == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif kind == 2:  # Up
            row = bytearray((np.frombuffer(row, np.uint8) + np.frombuffer(prev, np.uint8)).tobytes())
        elif kind == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif kind == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa = abs(b - c)
                pb = abs(a - c)
                pc = abs(a + b - 2 * c)
                if pa <= pb and pa <= pc:
                    pred = a
                elif pb <= pc:
                    pred = b
                else:
                    pred = c
                row[i] = (row[i] + pred) & 0xFF
        elif kind != 0:
            raise ValueError(f"unknown PNG filter type {kind}")
        out[y] = np.frombuffer(row, np.uint8)
        prev = row
    return out


def load_png(path):
    """
    Load a PNG file as an RGB image.

    Supports greyscale, RGB and palette images, with or without alpha, at 1, 2, 4, 8 or
    16 bits per channel. Alpha is dropped and 16-bit channels keep their high byte.
    Interlaced PNGs are not supported.

    Parameters
    ----------
    path : str or os.PathLike
        PNG file to read.

    Returns
    -------
    np.ndarray
        ``uint8`` array of shape ``(height, width, 3)``.

    Raises
    ------
    ValueError
        If the file is not a PNG this function can read.
    """
    with open(os.fspath(path), "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{os.fspath(path)!r} is not a PNG file")

    pos = 8
    header = None
    palette = None
    idat = []
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    if header is None or not idat:
        raise ValueError("PNG file has no image data")

    width, height, depth, color_type, _, _, interlace = header
    if color_type not in _CHANNELS or depth not in (1, 2, 4, 8, 16):
        raise ValueError(f"unsupported PNG color type {color_type} with bit depth {depth}")
    if interlace:
        raise ValueError("interlaced PNG files are not supported")
    if color_type == 3 and palette is None:
        raise ValueError("palette PNG has no PLTE chunk")

    channels = _CHANNELS[color_type]
    stride = (width * channels * depth + 7) // 8
    bpp = max(1, channels * depth // 8)
    rows = _unfilter(zlib.decompress(b"".join(idat)), height, stride, bpp)

    if depth == 16:
        samples = rows.reshape(height, width * channels, 2)[:, :, 0]
    elif depth == 8:
        samples = rows
    else:  # 1, 2 or 4 bits, unpacked from the high bits first
        bits = np.unpackbits(rows, axis=1)[:, : width * channels * depth]
        weights = (1 << np.arange(depth - 1, -1, -1)).astype(np.uint8)
        samples = (bits.reshape(height, -1, depth) * weights).sum(axis=2).astype(np.uint8)
    samples = samples.reshape(height, width, channels)

    if color_type == 3:
        return palette[np.minimum(samples[:, :, 0], len(palette) - 1)]
    if color_type in (0, 4):
        grey = samples[:, :, 0]
        if depth < 8:
            grey = (grey.astype(np.uint16) * 255 // ((1 << depth) - 1)).astype(np.uint8)
        return np.repeat(grey[:, :, None], 3, axis=2)
    return np.ascontiguousarray(samples[:, :, :3])

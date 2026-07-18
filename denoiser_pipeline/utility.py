"""Utilities for writing NumPy images to half-float EXR and comparing results."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import numpy as np


def write_exr(path: Path, image: np.ndarray, channel_names: tuple[str, ...] | None = None) -> None:
    """Write a 2D or channel-last 3D image as a half-float EXR file.

    A 2D image is stored in one ``Y`` channel. Three- and four-channel images
    use ``R/G/B`` and optional ``A`` names by default; other channel counts use
    ``C0``, ``C1``, and so on. Values are quantized to ``float16`` because the
    training image buffer preserves the source EXR half precision.
    """
    openexr, imath = _require_openexr()
    channels = _split_channels(image, channel_names)
    height, width = next(iter(channels.values())).shape

    header = openexr.Header(width, height)
    half_pixel_type = imath.PixelType(imath.PixelType.HALF)
    header["channels"] = {
        name: imath.Channel(half_pixel_type) for name in channels
    }
    output = openexr.OutputFile(str(path), header)
    try:
        output.writePixels(
            {
                name: np.ascontiguousarray(channel, dtype=np.float16).tobytes()
                for name, channel in channels.items()
            }
        )
    finally:
        output.close()


def read_exr(path: Path) -> np.ndarray:
    """Read a half-float EXR into a 2D or channel-last 3D NumPy image."""
    openexr, imath = _require_openexr()
    exr_file = openexr.InputFile(str(path))
    try:
        header = exr_file.header()
        data_window = header["dataWindow"]
        width = data_window.max.x - data_window.min.x + 1
        height = data_window.max.y - data_window.min.y + 1
        half_pixel_type = imath.PixelType(imath.PixelType.HALF)
        channels = [
            np.frombuffer(exr_file.channel(name, half_pixel_type), dtype=np.float16)
            .reshape(height, width)
            .copy()
            for name in _ordered_channel_names(header["channels"])
        ]
    finally:
        exr_file.close()

    return channels[0] if len(channels) == 1 else np.stack(channels, axis=-1)


def mean_squared_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return MSE in float32, rejecting incompatible input shapes."""
    if reference.shape != candidate.shape:
        raise ValueError(
            f"MSE requires matching shapes, received {reference.shape} and {candidate.shape}"
        )
    difference = reference.astype(np.float32) - candidate.astype(np.float32)
    return float(np.mean(np.square(difference)))


def _split_channels(
    image: np.ndarray, channel_names: tuple[str, ...] | None
) -> dict[str, np.ndarray]:
    """Validate image dimensions and map its channels to EXR channel names."""
    if image.ndim == 2:
        names = channel_names if channel_names is not None else ("Y",)
        if len(names) != 1:
            raise ValueError("A 2D image requires exactly one channel name")
        return {names[0]: image}
    if image.ndim != 3:
        raise ValueError("EXR image must have shape (height, width) or (height, width, channels)")

    channel_count = image.shape[-1]
    names = channel_names if channel_names is not None else _default_channel_names(channel_count)
    if len(names) != channel_count:
        raise ValueError(f"Received {len(names)} names for {channel_count} image channels")
    if len(set(names)) != len(names):
        raise ValueError("EXR channel names must be unique")
    return {name: image[..., index] for index, name in enumerate(names)}


def _default_channel_names(channel_count: int) -> tuple[str, ...]:
    """Choose conventional EXR labels where a common channel count permits it."""
    if channel_count == 1:
        return ("Y",)
    if channel_count == 3:
        return ("R", "G", "B")
    if channel_count == 4:
        return ("R", "G", "B", "A")
    return tuple(f"C{index}" for index in range(channel_count))


def _ordered_channel_names(channels: object) -> tuple[str, ...]:
    """Return conventional color channels first, then remaining names stably."""
    names = tuple(channels)
    preferred = tuple(name for name in ("R", "G", "B", "A") if name in names)
    remainder = tuple(sorted(name for name in names if name not in preferred))
    return preferred + remainder


def _require_openexr() -> tuple[object, object]:
    """Load the optional EXR backend with an actionable error when absent."""
    try:
        return import_module("OpenEXR"), import_module("Imath")
    except ModuleNotFoundError as error:
        raise RuntimeError("EXR utilities require the OpenEXR Python binding.") from error
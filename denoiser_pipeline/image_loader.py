"""Decode complete multipart EXR scenes into NumPy arrays in a shuffled cyclic order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from random import Random
from typing import Any, Protocol

import numpy as np

from .image_buffer import ImageBuffer
from .models import SceneRecord


"""
DecodedScene(
    scene=SceneRecord(...),
    ground_truth={
        "ViewLayer.Combined": np.ndarray(shape=(1024, 1024, 4), dtype=np.float16),
        "ViewLayer.Denoising Albedo": np.ndarray(shape=(1024, 1024, 3), dtype=np.float16),
        "ViewLayer.Denoising Normal.X": np.ndarray(shape=(1024, 1024), dtype=np.float32),
        "ViewLayer.Denoising Normal.Y": np.ndarray(shape=(1024, 1024), dtype=np.float32),
        "ViewLayer.Denoising Normal.Z": np.ndarray(shape=(1024, 1024), dtype=np.float32),
        "ViewLayer.Denoising Depth.Z": np.ndarray(shape=(1024, 1024), dtype=np.float32),
    },
    noisy_variants=(
        {"R": np.ndarray((1024, 1024), np.float16), "G": ..., "B": ...},  # low spp 1
        {"R": np.ndarray((1024, 1024), np.float16), "G": ..., "B": ...},  # low spp 2
        {"R": np.ndarray((1024, 1024), np.float16), "G": ..., "B": ...},  # low spp 3
        {"R": np.ndarray((1024, 1024), np.float16), "G": ..., "B": ...},  # low spp 4
    ),
)
"""


@dataclass(frozen=True, slots=True)
class DecodedScene:
    """All aligned ground-truth and noisy EXR channels for one resident scene."""

    scene: SceneRecord
    ground_truth: Mapping[str, np.ndarray]
    noisy_variants: tuple[Mapping[str, np.ndarray], ...]


class ExrDecoder(Protocol):
    """Decodes one EXR file into named arrays with native EXR precision."""

    def read(self, path: Path) -> dict[str, np.ndarray]:
        """Return EXR channels as owned NumPy arrays."""


class OpenExrDecoder:
    """OpenEXR multipart backend that decodes every stored part and channel."""

    def read(self, path: Path) -> dict[str, np.ndarray]:
        """Decode one multipart EXR fully while preserving half and full precision."""
        try:
            openexr = import_module("OpenEXR")
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Image loading requires the OpenEXR Python binding. Install OpenEXR "
                "in this project's virtual environment using a supported Python version."
            ) from error

        exr_file = openexr.File(str(path))
        return {
            channel_name: np.ascontiguousarray(channel.pixels)
            for part in exr_file.parts
            for channel_name, channel in part.channels.items()
        }


class ImageLoader:
    """Loads complete scenes in one seeded random order, repeated cyclically."""

    def __init__(
        self,
        image_buffer: ImageBuffer,
        scenes: Sequence[SceneRecord],
        seed: int,
        decoder: ExrDecoder | None = None,
    ) -> None:
        if not scenes:
            raise ValueError("ImageLoader requires at least one indexed scene")
        self._image_buffer = image_buffer
        self._decoder = decoder if decoder is not None else OpenExrDecoder()
        self._scene_order = list(scenes)
        Random(seed).shuffle(self._scene_order)
        self._next_scene_index = 0

    @property
    def scene_order(self) -> tuple[SceneRecord, ...]:
        """Return the fixed randomized schedule used for every cycle."""
        return tuple(self._scene_order)

    def next_scene(self) -> SceneRecord:
        """Return the next scheduled scene and wrap to the initial shuffled order."""
        scene = self._scene_order[self._next_scene_index]
        self._next_scene_index = (self._next_scene_index + 1) % len(self._scene_order)
        return scene

    def load_next(self) -> DecodedScene:
        """Decode and insert the next scene from the randomized cyclic schedule."""
        return self.load(self.next_scene())

    def load(self, scene: SceneRecord) -> DecodedScene:
        """Decode a scene's GT, auxiliaries, and noisy variants into a buffer slot."""
        decoded_scene = DecodedScene(
            scene=scene,
            ground_truth=self._decode_file(scene.ground_truth_path, scene),
            noisy_variants=tuple(
                self._decode_file(noisy_path, scene) for noisy_path in scene.noisy_paths
            ),
        )
        self._image_buffer.put(scene, decoded_scene)
        return decoded_scene

    def _decode_file(self, path: Path, scene: SceneRecord) -> dict[str, np.ndarray]:
        """Decode one aligned file and verify every channel matches scene dimensions."""
        channels = self._decoder.read(path)
        if not channels:
            raise ValueError(f"EXR has no channels: {path}")

        expected_spatial_shape = (scene.height, scene.width)
        normalized_channels: dict[str, np.ndarray] = {}
        for channel_name, channel in channels.items():
            array = np.ascontiguousarray(channel)
            if array.dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
                array = array.astype(np.float16)
            if array.ndim < 2 or array.shape[:2] != expected_spatial_shape:
                raise ValueError(
                    f"Channel {channel_name!r} in {path} has shape {array.shape}; "
                    f"expected spatial shape {expected_spatial_shape}"
                )
            normalized_channels[channel_name] = array
        return normalized_channels

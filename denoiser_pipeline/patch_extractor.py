"""Randomly sample resident scenes and copy aligned scheduled crops into the patch queue."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from random import Random
from threading import Lock

import numpy as np

from .image_buffer import ImageBuffer
from .image_loader import DecodedScene
from .models import PatchJob, PatchState
from .patch_buffer import PatchBuffer
from .preprocessing import DatasetPreprocessor


@dataclass(frozen=True, slots=True)
class ExtractedPatch:
    """Independent aligned crops from one sampled resident scene."""

    job: PatchJob
    ground_truth: Mapping[str, np.ndarray]
    noisy_variants: tuple[Mapping[str, np.ndarray], ...]


class PatchExtractor:
    """Consumes resident images, extracts their next planned crop, and publishes it."""

    def __init__(
        self,
        image_buffer: ImageBuffer,
        patch_buffer: PatchBuffer,
        preprocessor: DatasetPreprocessor,
        patch_size: int,
        seed: int,
    ) -> None:
        if patch_size <= 0:
            raise ValueError("Patch size must be greater than zero")
        self._image_buffer = image_buffer
        self._patch_buffer = patch_buffer
        self._preprocessor = preprocessor
        self._patch_size = patch_size
        self._random = Random(seed)
        self._next_patch_id = 0
        self._id_lock = Lock()

    def extract_next(self) -> ExtractedPatch | None:
        """Randomly choose one resident scene, consume a coordinate, and publish its crop."""
        decoded_scene = self._image_buffer.get_random(self._random)
        if decoded_scene is None:
            return None
        center_x, center_y = self._preprocessor.get_patch_coords(decoded_scene.scene.scene_id)
        job = PatchJob(
            patch_id=self._allocate_patch_id(),
            scene_id=decoded_scene.scene.scene_id,
            center_x=center_x,
            center_y=center_y,
        )
        return self.extract(job)

    def extract(self, job: PatchJob) -> ExtractedPatch | None:
        """Copy one planned crop from its resident scene and enqueue it for postprocessing."""
        decoded_scene = self._image_buffer.get(job.scene_id)
        if decoded_scene is None:
            job.state = PatchState.EXPIRED
            return None
        if not isinstance(decoded_scene, DecodedScene):
            raise TypeError("Image buffer entries must be DecodedScene instances")

        start_x, start_y = self._crop_origin(decoded_scene, job.center_x, job.center_y)
        extracted_patch = ExtractedPatch(
            job=job,
            ground_truth=self._crop_channels(decoded_scene.ground_truth, start_x, start_y),
            noisy_variants=tuple(
                self._crop_channels(channels, start_x, start_y)
                for channels in decoded_scene.noisy_variants
            ),
        )
        job.state = PatchState.EXTRACTED
        self._patch_buffer.put(job, extracted_patch)
        return extracted_patch

    def _crop_origin(self, scene: DecodedScene, center_x: int, center_y: int) -> tuple[int, int]:
        """Validate a crop center and calculate its top-left coordinate."""
        start_x = center_x - self._patch_size // 2
        start_y = center_y - self._patch_size // 2
        if (
            start_x < 0
            or start_y < 0
            or start_x + self._patch_size > scene.scene.width
            or start_y + self._patch_size > scene.scene.height
        ):
            raise ValueError(f"Patch center {(center_x, center_y)} is outside scene {scene.scene.scene_id}")
        return start_x, start_y

    def _crop_channels(
        self, channels: Mapping[str, np.ndarray], start_x: int, start_y: int
    ) -> dict[str, np.ndarray]:
        """Copy one independent square crop from each aligned image channel."""
        end_x = start_x + self._patch_size
        end_y = start_y + self._patch_size
        return {
            name: channel[start_y:end_y, start_x:end_x].copy()
            for name, channel in channels.items()
        }

    def _allocate_patch_id(self) -> int:
        """Allocate a process-local patch identifier safe for concurrent workers."""
        with self._id_lock:
            patch_id = self._next_patch_id
            self._next_patch_id += 1
            return patch_id

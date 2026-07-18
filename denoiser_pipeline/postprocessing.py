"""Validate, spatially augment, and normalize extracted patches for training."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from random import Random
from typing import Any

import numpy as np

from .config import PipelineConfig
from .models import PatchState
from .patch_buffer import PatchBuffer
from .patch_extractor import ExtractedPatch


@dataclass(frozen=True, slots=True)
class SpatialTransform:
    """One shared spatial transform applied to every aligned patch buffer."""

    rotation_quadrants: int
    horizontal_flip: bool
    vertical_flip: bool


@dataclass(frozen=True, slots=True)
class ReadyPatch:
    """One normalized low-SPP input, clean target, and auxiliary feature group."""

    job: Any
    low_spp: np.ndarray
    ground_truth: np.ndarray
    auxiliary_buffers: Mapping[str, np.ndarray]
    noisy_variant_index: int
    transform: SpatialTransform


class PatchPostProcessor:
    """Transforms extracted raw patches into valid training-ready tensors."""

    def __init__(self, config: PipelineConfig, patch_buffer: PatchBuffer, seed: int | None = None) -> None:
        if config.plain_color_std_threshold < 0.0:
            raise ValueError("plain_color_std_threshold must be non-negative")
        if min(config.rgb_std, config.albedo_std, config.depth_std) <= 0.0:
            raise ValueError("Normalization standard deviations must be greater than zero")
        if min(config.rgb_scale, config.albedo_scale, config.depth_scale) <= 0.0:
            raise ValueError("Normalization scales must be greater than zero")
        if config.postprocessor_workers < 1:
            raise ValueError("postprocessor_workers must be at least one")
        self._config = config
        self._patch_buffer = patch_buffer
        self._random = Random(config.seed if seed is None else seed)
        self._executor = (
            ThreadPoolExecutor(max_workers=config.postprocessor_workers)
            if config.postprocessor_workers > 1
            else None
        )

    def process(self, patch: ExtractedPatch) -> ReadyPatch | None:
        """Reject or transform one extracted patch, replacing its queued payload when ready."""
        return self._process(patch, self._sample_transform(), self._sample_noisy_variant(patch))

    def process_many(self, patches: list[ExtractedPatch]) -> list[ReadyPatch | None]:
        """Process a batch concurrently while preserving seeded transform order."""
        transforms = [self._sample_transform() for _ in patches]
        noisy_variant_indices = [self._sample_noisy_variant(patch) for patch in patches]
        if self._config.postprocessor_workers == 1 or len(patches) < 2:
            return [
                self._process(patch, transform, noisy_variant_index)
                for patch, transform, noisy_variant_index in zip(
                    patches, transforms, noisy_variant_indices, strict=True
                )
            ]
        assert self._executor is not None
        return list(self._executor.map(self._process, patches, transforms, noisy_variant_indices))

    def close(self) -> None:
        """Release persistent postprocessing workers when the owning runtime stops."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _process(
        self, patch: ExtractedPatch, transform: SpatialTransform, noisy_variant_index: int
    ) -> ReadyPatch | None:
        """Process one patch using a preselected transform."""
        if not self.validate(patch):
            patch.job.state = PatchState.REJECTED
            self._patch_buffer.discard(patch.job)
            return None

        selected_patch = ExtractedPatch(
            job=patch.job,
            ground_truth=patch.ground_truth,
            noisy_variants=(patch.noisy_variants[noisy_variant_index],),
        )
        augmented, transform = self.augment(selected_patch, transform)
        ready_patch = self.normalize(augmented, transform, noisy_variant_index)
        patch.job.state = PatchState.READY
        self._patch_buffer.replace(patch.job, ready_patch)
        return ready_patch

    def validate(self, patch: ExtractedPatch) -> bool:
        """Reject a patch only when its clean Combined RGB has no visible variation."""
        combined = self._combined_array(patch.ground_truth)
        rgb = combined[..., :3] if combined.ndim == 3 else combined
        return float(np.std(rgb, dtype=np.float32)) > self._config.plain_color_std_threshold

    def augment(
        self, patch: ExtractedPatch, transform: SpatialTransform | None = None
    ) -> tuple[ExtractedPatch, SpatialTransform]:
        """Apply one shared random 90-degree rotation and optional flips to all arrays."""
        selected_transform = transform if transform is not None else self._sample_transform()
        return (
            ExtractedPatch(
                job=patch.job,
                ground_truth=self._transform_channels(patch.ground_truth, selected_transform),
                noisy_variants=tuple(
                    self._transform_channels(variant, selected_transform)
                    for variant in patch.noisy_variants
                ),
            ),
            selected_transform,
        )

    def normalize(
        self, patch: ExtractedPatch, transform: SpatialTransform, noisy_variant_index: int
    ) -> ReadyPatch:
        """Allocate final float32 arrays once, then apply configured buffer transforms in place."""
        ground_truth = {
            name: np.array(array, dtype=np.float32, copy=True, order="C")
            for name, array in patch.ground_truth.items()
        }
        low_spp_channels = {
            name: np.array(array, dtype=np.float32, copy=True, order="C")
            for name, array in patch.noisy_variants[0].items()
        }
        self._normalize_rgb_channels(ground_truth)
        self._normalize_rgb_channels(low_spp_channels)
        self._normalize_albedo_channels(ground_truth)
        self._normalize_normal_channels(ground_truth)
        self._normalize_depth_channels(ground_truth)
        return ReadyPatch(
            job=patch.job,
            low_spp=np.ascontiguousarray(self._combined_array(low_spp_channels)[..., :3]),
            ground_truth=np.ascontiguousarray(self._combined_array(ground_truth)[..., :3]),
            auxiliary_buffers={
                name: array for name, array in ground_truth.items() if "Combined" not in name
            },
            noisy_variant_index=noisy_variant_index,
            transform=transform,
        )

    def _sample_transform(self) -> SpatialTransform:
        """Sample one configuration-constrained transform from the local seeded RNG."""
        return SpatialTransform(
            rotation_quadrants=self._random.randrange(4) if self._config.enable_90_degree_rotations else 0,
            horizontal_flip=self._config.enable_horizontal_flip and bool(self._random.randrange(2)),
            vertical_flip=self._config.enable_vertical_flip and bool(self._random.randrange(2)),
        )

    def _sample_noisy_variant(self, patch: ExtractedPatch) -> int:
        """Validate the available noisy renders before selecting one for one training sample."""
        if not patch.noisy_variants:
            raise ValueError("Extracted patch has no noisy SPP variants")
        return self._random.randrange(len(patch.noisy_variants))

    @staticmethod
    def _transform_channels(
        channels: Mapping[str, np.ndarray], transform: SpatialTransform
    ) -> dict[str, np.ndarray]:
        """Rotate and flip HxW or HxWxC arrays without changing channel ordering."""
        transformed: dict[str, np.ndarray] = {}
        for name, array in channels.items():
            result = np.rot90(array, transform.rotation_quadrants, axes=(0, 1))
            if transform.horizontal_flip:
                result = np.flip(result, axis=1)
            if transform.vertical_flip:
                result = np.flip(result, axis=0)
            transformed[name] = np.ascontiguousarray(result)
        return transformed

    @staticmethod
    def _combined_array(channels: Mapping[str, np.ndarray]) -> np.ndarray:
        """Locate Blender's Combined array, retaining a small fallback for simple tests."""
        for name, array in channels.items():
            if "Combined" in name:
                return array
        return next(iter(channels.values()))

    def _normalize_rgb_channels(self, channels: dict[str, np.ndarray]) -> None:
        """Apply HDR log normalization to Combined arrays while preserving alpha."""
        for name, array in channels.items():
            if "Combined" not in name:
                continue
            rgb = array[..., :3] if array.ndim == 3 else array
            rgb[...] = (
                np.log1p(np.maximum(rgb, 0.0) / self._config.rgb_scale) - self._config.rgb_mean
            ) / self._config.rgb_std

    def _normalize_albedo_channels(self, channels: dict[str, np.ndarray]) -> None:
        """Apply separate HDR-safe normalization to the Denoising Albedo array."""
        for name, array in channels.items():
            if "Denoising Albedo" in name:
                array[...] = (
                    np.log1p(np.maximum(array, 0.0) / self._config.albedo_scale)
                    - self._config.albedo_mean
                ) / self._config.albedo_std

    @staticmethod
    def _normalize_normal_channels(channels: dict[str, np.ndarray]) -> None:
        """Renormalize Blender's three scalar denoising-normal components as vectors."""
        normal_names = sorted(name for name in channels if "Denoising Normal." in name)
        if len(normal_names) != 3:
            return
        normal = np.stack([channels[name] for name in normal_names], axis=-1)
        length = np.linalg.vector_norm(normal, axis=-1, keepdims=True)
        normal /= np.maximum(length, 1e-6)
        normal[length[..., 0] <= 1e-6] = 0.0
        for index, name in enumerate(normal_names):
            channels[name] = normal[..., index]

    def _normalize_depth_channels(self, channels: dict[str, np.ndarray]) -> None:
        """Log-normalize depth and append a validity feature channel for the model."""
        for name, array in tuple(channels.items()):
            if "Denoising Depth" not in name:
                continue
            valid = np.isfinite(array) & (array > 0.0)
            transformed = np.where(valid, np.log1p(array / self._config.depth_scale), 0.0)
            channels[name] = (transformed - self._config.depth_mean) / self._config.depth_std
            channels[f"{name}.Valid"] = valid.astype(np.float32)

"""Estimate frozen global normalization statistics from complete real EXR scenes.

Example:
    & './.venv/Scripts/python.exe' validation/compute_normalization_stats.py --scene-count 128
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.image_loader import OpenExrDecoder
from denoiser_pipeline.preprocessing import DatasetPreprocessor


@dataclass(slots=True)
class RunningMoments:
    """Accumulate finite scalar values in float64 without retaining pixel samples."""

    count: int = 0
    total: float = 0.0
    total_squared: float = 0.0

    def update(self, values: np.ndarray, label: str) -> None:
        """Add values after rejecting unexpected non-finite source data."""
        flattened = np.asarray(values, dtype=np.float64).ravel()
        if not np.isfinite(flattened).all():
            raise ValueError(f"Non-finite values found while estimating {label}")
        self.count += flattened.size
        self.total += float(np.sum(flattened, dtype=np.float64))
        self.total_squared += float(np.sum(np.square(flattened), dtype=np.float64))

    def summary(self, scale: float) -> dict[str, float | int]:
        """Return population moments for the already transformed scalar values."""
        if self.count == 0:
            raise ValueError("Cannot summarize an empty statistics accumulator")
        mean = self.total / self.count
        variance = max(0.0, self.total_squared / self.count - mean * mean)
        return {
            "scale": scale,
            "mean": mean,
            "std": max(float(np.sqrt(variance)), 1e-6),
            "value_count": self.count,
        }


def parse_arguments() -> argparse.Namespace:
    """Parse a deterministic scene and pixel sampling configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PipelineConfig().dataset_root)
    parser.add_argument("--scene-count", type=int, default=128)
    parser.add_argument("--pixels-per-scene", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("normalization_stats.json"),
        help="JSON file to write with the frozen values used by PipelineConfig.",
    )
    return parser.parse_args()


def main() -> int:
    """Sample real EXRs and write the RGB, albedo, and depth normalization moments."""
    arguments = parse_arguments()
    if arguments.scene_count <= 0 or arguments.pixels_per_scene <= 0:
        raise ValueError("scene-count and pixels-per-scene must be positive")

    config = PipelineConfig(dataset_root=arguments.dataset_root)
    scenes = DatasetPreprocessor(config).index_scenes(strict=False)
    if arguments.scene_count > len(scenes):
        raise ValueError(f"Requested {arguments.scene_count} scenes, but only {len(scenes)} are complete")
    random = Random(arguments.seed)
    selected_scenes = random.sample(scenes, arguments.scene_count)
    decoder = OpenExrDecoder()
    rgb_moments = RunningMoments()
    albedo_moments = RunningMoments()
    depth_moments = RunningMoments()
    depth_invalid_count = 0

    for index, scene in enumerate(selected_scenes, start=1):
        pixel_indices = _sample_pixel_indices(scene.width * scene.height, arguments.pixels_per_scene, random)
        ground_truth = decoder.read(scene.ground_truth_path)
        _update_rgb(rgb_moments, _required_pass(ground_truth, ".Combined"), pixel_indices, "GT Combined")
        _update_albedo(
            albedo_moments,
            _required_pass(ground_truth, ".Denoising Albedo"),
            pixel_indices,
        )
        depth_invalid_count += _update_depth(
            depth_moments,
            _required_pass(ground_truth, ".Denoising Depth.Z"),
            pixel_indices,
        )
        for noisy_path in scene.noisy_paths:
            _update_rgb(
                rgb_moments,
                _required_pass(decoder.read(noisy_path), ".Combined"),
                pixel_indices,
                "noisy Combined",
            )
        print(f"Sampled {index}/{len(selected_scenes)} scenes", flush=True)

    report = {
        "schema_version": 1,
        "sampling": {
            "seed": arguments.seed,
            "scene_count": len(selected_scenes),
            "pixels_per_scene": arguments.pixels_per_scene,
            "includes_clean_combined": True,
            "includes_all_noisy_variants": True,
        },
        "rgb": rgb_moments.summary(scale=1.0),
        "albedo": albedo_moments.summary(scale=1.0),
        "depth": {
            **depth_moments.summary(scale=1.0),
            "invalid_source_value_count": depth_invalid_count,
        },
    }
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _sample_pixel_indices(pixel_count: int, count: int, random: Random) -> np.ndarray:
    """Sample pixel locations with replacement from a scene without NumPy RNG dependencies."""
    return np.fromiter(
        (random.randrange(pixel_count) for _ in range(count)),
        dtype=np.intp,
        count=count,
    )


def _required_pass(channels: dict[str, np.ndarray], suffix: str) -> np.ndarray:
    """Return one required Blender pass regardless of its render-layer prefix."""
    matches = [(name, array) for name, array in channels.items() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one pass ending in {suffix!r}, found {[name for name, _ in matches]}")
    return matches[0][1]


def _update_rgb(moments: RunningMoments, array: np.ndarray, indices: np.ndarray, label: str) -> None:
    """Apply the implemented HDR RGB transform and accumulate RGB scalar moments."""
    sampled = array.reshape(-1, array.shape[-1])[indices, :3].astype(np.float32)
    moments.update(np.log1p(np.maximum(sampled, 0.0)), label)


def _update_albedo(moments: RunningMoments, array: np.ndarray, indices: np.ndarray) -> None:
    """Apply the implemented HDR albedo transform and accumulate scalar moments."""
    sampled = array.reshape(-1, array.shape[-1])[indices].astype(np.float32)
    moments.update(np.log1p(np.maximum(sampled, 0.0)), "Denoising Albedo")


def _update_depth(moments: RunningMoments, array: np.ndarray, indices: np.ndarray) -> int:
    """Accumulate log depth values and return the number of invalid sampled source pixels."""
    sampled = array.reshape(-1)[indices].astype(np.float32)
    valid = np.isfinite(sampled) & (sampled > 0.0)
    moments.update(np.log1p(sampled[valid]), "Denoising Depth")
    return int((~valid).sum())


if __name__ == "__main__":
    raise SystemExit(main())

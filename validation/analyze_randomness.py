"""Measure source, crop, SPP, and augmentation distributions in real ready patches.

Example:
    & './.venv/Scripts/python.exe' validation/analyze_randomness.py --samples 4096
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import sleep

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.preprocessing import DatasetPreprocessor
from denoiser_pipeline.runtime import TrainingPipelineRuntime


def parse_arguments() -> argparse.Namespace:
    """Parse a bounded sampling configuration for the production runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PipelineConfig().dataset_root)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-pool-size", type=int, default=4)
    parser.add_argument("--scene-count", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    """Consume real ready patches and print a JSON distribution report."""
    arguments = parse_arguments()
    if min(arguments.samples, arguments.batch_size, arguments.image_pool_size, arguments.scene_count) <= 0:
        raise ValueError("samples, batch-size, image-pool-size, and scene-count must be positive")

    config = PipelineConfig(
        dataset_root=arguments.dataset_root,
        image_buffer_capacity=arguments.image_pool_size,
        patch_buffer_capacity=max(arguments.batch_size * 8, 256),
    )
    preprocessor = DatasetPreprocessor(config)
    scenes = preprocessor.index_scenes(strict=False)[: arguments.scene_count]
    if len(scenes) < arguments.image_pool_size:
        raise ValueError("Not enough complete scenes for the requested image-pool-size")

    runtime = TrainingPipelineRuntime(config, scenes, batch_size=arguments.batch_size)
    runtime.start()
    patches = []
    try:
        while len(patches) < arguments.samples:
            patch = runtime.get_patch()
            if patch is None:
                sleep(0.0005)
            else:
                patches.append(patch)
    finally:
        runtime.stop()

    spp_counts = Counter(patch.noisy_variant_index for patch in patches)
    transform_counts = Counter(
        (patch.transform.rotation_quadrants, patch.transform.horizontal_flip, patch.transform.vertical_flip)
        for patch in patches
    )
    scene_counts = Counter(patch.job.scene_id for patch in patches)
    unique_centers_by_scene = {
        str(scene_id): len(
            {(patch.job.center_x, patch.job.center_y) for patch in patches if patch.job.scene_id == scene_id}
        )
        for scene_id in scene_counts
    }
    runtime_metrics = runtime.metrics
    print(
        json.dumps(
            {
                "sample_count": len(patches),
                "spp_counts": dict(sorted(spp_counts.items())),
                "scene_counts": dict(sorted(scene_counts.items())),
                "unique_centers_by_scene": unique_centers_by_scene,
                "total_unique_scene_center_pairs": len(
                    {(patch.job.scene_id, patch.job.center_x, patch.job.center_y) for patch in patches}
                ),
                "transform_counts": {
                    f"r{rotation}_h{int(horizontal)}_v{int(vertical)}": count
                    for (rotation, horizontal, vertical), count in sorted(transform_counts.items())
                },
                "runtime_metrics": {
                    "loaded_scenes": runtime_metrics.loaded_scenes,
                    "ready_patches": runtime_metrics.ready_patches,
                    "rejected_patches": runtime_metrics.rejected_patches,
                    "rotation_requests": runtime_metrics.rotation_requests,
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

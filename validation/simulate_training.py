"""Run a production-shaped fake training loop against the real patch pipeline.

Example:
    & './.venv/Scripts/python.exe' validation/simulate_training.py --steps 256
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.postprocessing import ReadyPatch
from denoiser_pipeline.preprocessing import DatasetPreprocessor
from denoiser_pipeline.runtime import TrainingPipelineRuntime


@dataclass(slots=True)
class SimulationMetrics:
    """Aggregate values emitted by the fake model training loop."""

    consumed_patches: int = 0
    rejected_patches: int = 0
    loss_sum: float = 0.0
    auxiliary_energy_sum: float = 0.0
    learned_bias: float = 0.0
    feed_elapsed_seconds: float = 0.0
    loaded_scenes: int = 0
    produced_patches: int = 0

    @property
    def mean_loss(self) -> float:
        return self.loss_sum / self.consumed_patches if self.consumed_patches else 0.0

    @property
    def mean_auxiliary_energy(self) -> float:
        return self.auxiliary_energy_sum / self.consumed_patches if self.consumed_patches else 0.0


class FakeDenoiserTrainer:
    """Minimal zero-copy consumer that verifies and updates from ready samples."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        self._learning_rate = learning_rate
        self._bias = np.float32(0.0)
        self.metrics = SimulationMetrics()

    @property
    def bias(self) -> float:
        """Return the fake model's learned scalar bias."""
        return float(self._bias)

    def train_batch(self, patches: list[ReadyPatch]) -> None:
        """Consume production-ready tensor groups without adding host-side batch copies."""
        if not patches:
            return
        expected_auxiliaries = (
            "ViewLayer.Denoising Albedo",
            "ViewLayer.Denoising Normal.X",
            "ViewLayer.Denoising Normal.Y",
            "ViewLayer.Denoising Normal.Z",
            "ViewLayer.Denoising Depth.Z",
            "ViewLayer.Denoising Depth.Z.Valid",
        )
        reference_shape = patches[0].low_spp.shape
        if any(
            patch.low_spp.shape != reference_shape
            or patch.ground_truth.shape != reference_shape
            or patch.low_spp.dtype != np.float32
            or patch.ground_truth.dtype != np.float32
            or any(name not in patch.auxiliary_buffers for name in expected_auxiliaries)
            for patch in patches
        ):
            raise ValueError("Ready patch batch has an invalid low-SPP, target, or auxiliary tensor")

        low_spp = np.asarray([patch.low_spp[0, 0, 0] for patch in patches], dtype=np.float32)
        target = np.asarray([patch.ground_truth[0, 0, 0] for patch in patches], dtype=np.float32)
        residual = low_spp + self._bias - target
        loss = float(np.mean(np.square(residual), dtype=np.float32))
        self._bias -= np.float32(self._learning_rate * float(np.mean(residual, dtype=np.float32)))
        auxiliary_energy = sum(
            float(np.mean([np.mean(patch.auxiliary_buffers[name][0, 0]) for patch in patches]))
            for name in expected_auxiliaries
        )
        self.metrics.consumed_patches += len(patches)
        self.metrics.loss_sum += loss * len(patches)
        self.metrics.auxiliary_energy_sum += auxiliary_energy * len(patches)


def parse_arguments() -> argparse.Namespace:
    """Parse a bounded real-data training smoke-test configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PipelineConfig().dataset_root)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-pool-size", type=int, default=4)
    parser.add_argument("--scene-count", type=int, default=8)
    parser.add_argument("--postprocessor-workers", type=int, default=4)
    return parser.parse_args()


def run_simulation(arguments: argparse.Namespace) -> SimulationMetrics:
    """Exercise loading, rotation, extraction, processing, provider consumption, and training."""
    if min(
        arguments.steps,
        arguments.batch_size,
        arguments.image_pool_size,
        arguments.scene_count,
        arguments.postprocessor_workers,
    ) <= 0:
        raise ValueError("steps, batch-size, pool-size, scene-count, and postprocessor-workers must be positive")
    config = PipelineConfig(
        dataset_root=arguments.dataset_root,
        image_buffer_capacity=arguments.image_pool_size,
        patch_buffer_capacity=max(arguments.batch_size * 8, 256),
        postprocessor_workers=arguments.postprocessor_workers,
    )
    preprocessor = DatasetPreprocessor(config)
    scenes = preprocessor.index_scenes(strict=False)[: arguments.scene_count]
    if len(scenes) < arguments.image_pool_size:
        raise ValueError("Not enough complete scenes for the requested image-pool-size")
    preprocessor.build_patch_plan(scenes)

    runtime = TrainingPipelineRuntime(config, scenes, batch_size=arguments.batch_size)
    trainer = FakeDenoiserTrainer()
    runtime.start()
    feed_started_at = perf_counter()
    try:
        while trainer.metrics.consumed_patches < arguments.steps:
            needed = min(arguments.batch_size, arguments.steps - trainer.metrics.consumed_patches)
            ready_batch: list[ReadyPatch] = []
            while len(ready_batch) < needed:
                ready_patch = runtime.get_patch()
                if ready_patch is None:
                    sleep(0.0005)
                    continue
                ready_batch.append(ready_patch)
            trainer.train_batch(ready_batch)
    finally:
        runtime.stop()

    runtime_metrics = runtime.metrics
    trainer.metrics.feed_elapsed_seconds = perf_counter() - feed_started_at
    trainer.metrics.rejected_patches = runtime_metrics.rejected_patches
    trainer.metrics.loaded_scenes = runtime_metrics.loaded_scenes
    trainer.metrics.produced_patches = runtime_metrics.ready_patches
    trainer.metrics.learned_bias = trainer.bias
    return trainer.metrics


def main() -> int:
    """Run the simulation and print concise production-facing measurements."""
    arguments = parse_arguments()
    metrics = run_simulation(arguments)
    print(
        f"Fake training consumed {metrics.consumed_patches} ready patches in "
        f"{metrics.feed_elapsed_seconds:.3f}s | "
        f"{metrics.consumed_patches / metrics.feed_elapsed_seconds:,.2f} patches/s"
    )
    print(f"Mean fake loss: {metrics.mean_loss:.6f}")
    print(f"Mean auxiliary energy: {metrics.mean_auxiliary_energy:.6f}")
    print(f"Learned fake bias: {metrics.learned_bias:.6f}")
    print(f"Rejected validation candidates: {metrics.rejected_patches}")
    print(f"Runtime produced {metrics.produced_patches} ready patches from {metrics.loaded_scenes} loaded scenes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

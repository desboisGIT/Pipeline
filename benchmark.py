"""Benchmark real EXR loading and the implemented resident-pool patch extractor.

Run with:
    .\\.venv\\Scripts\\python.exe benchmark.py

The benchmark decodes the GT and four noisy EXRs through ``ImageLoader``, then
measures extraction and postprocessing through the real image and patch buffers.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.image_buffer import ImageBuffer
from denoiser_pipeline.image_loader import ImageLoader
from denoiser_pipeline.models import SceneRecord
from denoiser_pipeline.patch_buffer import PatchBuffer
from denoiser_pipeline.patch_extractor import PatchExtractor
from denoiser_pipeline.postprocessing import PatchPostProcessor
from denoiser_pipeline.preprocessing import DatasetPreprocessor


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """One timing measurement expressed as elapsed time and work rate."""

    name: str
    item_count: int
    elapsed_seconds: float

    @property
    def items_per_second(self) -> float:
        """Return completed work per second, including a safe zero-duration case."""
        return self.item_count / self.elapsed_seconds if self.elapsed_seconds else float("inf")


def parse_arguments() -> argparse.Namespace:
    """Read benchmark sizing and scene-selection options from the command line."""
    config = PipelineConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=config.dataset_root,
        help="Dataset directory containing the data folder.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Scene directory name under data; defaults to the first available scene.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=config.patch_size,
        help="Square crop dimension in pixels.",
    )
    parser.add_argument(
        "--patch-count",
        type=int,
        default=config.patches_per_image,
        help="Number of non-sequential patch centers to benchmark.",
    )
    parser.add_argument(
        "--load-iterations",
        type=int,
        default=3,
        help="Number of complete scene decodes used for the image-loading benchmark.",
    )
    return parser.parse_args()


def require_openexr() -> tuple[Any, Any]:
    """Import the EXR decoder only when the benchmark actually needs it."""
    try:
        from importlib import import_module

        imath = import_module("Imath")
        openexr = import_module("OpenEXR")
    except ModuleNotFoundError as error:
        message = (
            "benchmark.py needs an EXR decoder. Install a Python version supported "
            "by OpenEXR (currently Python 3.13 or earlier), create its .venv, and run "
            "`python -m pip install numpy OpenEXR`."
        )
        raise RuntimeError(message) from error
    return openexr, imath


def select_scene(dataset_root: Path, requested_name: str | None) -> Path:
    """Return one complete scene directory from the dataset."""
    data_directory = dataset_root / "data"
    if requested_name is not None:
        scene_directory = data_directory / requested_name
        if not scene_directory.is_dir():
            raise FileNotFoundError(f"Scene directory does not exist: {scene_directory}")
        return scene_directory

    try:
        return next(path for path in sorted(data_directory.iterdir()) if path.is_dir())
    except StopIteration as error:
        raise FileNotFoundError(f"No scene directories found under {data_directory}") from error


def load_exr_channels(path: Path, openexr: Any, imath: Any) -> dict[str, np.ndarray]:
    """Decode every half-float channel of one EXR into HxW NumPy arrays."""
    exr_file = openexr.InputFile(str(path))
    try:
        header = exr_file.header()
        data_window = header["dataWindow"]
        width = data_window.max.x - data_window.min.x + 1
        height = data_window.max.y - data_window.min.y + 1
        half_pixel_type = imath.PixelType(imath.PixelType.HALF)
        return {
            channel_name: np.frombuffer(
                exr_file.channel(channel_name, half_pixel_type), dtype=np.float16
            ).reshape(height, width)
            for channel_name in header["channels"]
        }
    finally:
        exr_file.close()


def patch_centers(width: int, height: int, patch_size: int, count: int) -> list[tuple[int, int]]:
    """Generate a deterministic non-sequential center set valid for square crops.

    This is intentionally a deterministic stand-in for the final persisted
    Poisson-disk plan, so the benchmark remains repeatable before preprocessing
    is implemented.
    """
    if patch_size <= 0 or patch_size > width or patch_size > height:
        raise ValueError("patch_size must fit fully inside the decoded image")
    if count <= 0:
        raise ValueError("patch_count must be greater than zero")

    half_size = patch_size // 2
    generator = Random(0)
    centers: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(centers) < count:
        center = (
            generator.randrange(half_size, width - half_size + 1),
            generator.randrange(half_size, height - half_size + 1),
        )
        if center not in seen:
            centers.append(center)
            seen.add(center)
    return centers


def extract_patch(
    channels: dict[str, np.ndarray], center_x: int, center_y: int, patch_size: int
) -> dict[str, np.ndarray]:
    """Copy one aligned crop from every channel to model patch ownership."""
    half_size = patch_size // 2
    start_x = center_x - half_size
    start_y = center_y - half_size
    end_x = start_x + patch_size
    end_y = start_y + patch_size
    return {name: channel[start_y:end_y, start_x:end_x].copy() for name, channel in channels.items()}


def validate_patch(patch: dict[str, np.ndarray]) -> bool:
    """Use the intended minimum validation: finite values and exact patch shape."""
    return bool(patch) and all(np.isfinite(channel).all() for channel in patch.values())


def augment_patch(patch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Apply one aligned geometric augmentation to every channel."""
    return {name: np.flip(channel, axis=1).copy() for name, channel in patch.items()}


def normalize_patch(patch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convert data to contiguous float16 arrays without changing its range yet."""
    return {name: np.ascontiguousarray(channel, dtype=np.float16) for name, channel in patch.items()}


def measure(name: str, item_count: int, operation: Callable[[], None]) -> BenchmarkResult:
    """Measure an operation while keeping timed regions explicit and minimal."""
    started_at = perf_counter()
    operation()
    return BenchmarkResult(name, item_count, perf_counter() - started_at)


def print_result(result: BenchmarkResult) -> None:
    """Print a stable, copyable benchmark result line."""
    print(
        f"{result.name}: {result.elapsed_seconds:.3f}s total | "
        f"{result.items_per_second:,.2f} items/s ({result.item_count} items)"
    )


def run_benchmark(arguments: argparse.Namespace) -> Iterable[BenchmarkResult]:
    """Run actual image-loader and resident-pool patch-extractor measurements."""
    scene_directory = select_scene(arguments.dataset_root, arguments.scene)
    ground_truth_path = scene_directory / "GT.exr"
    if not ground_truth_path.is_file():
        raise FileNotFoundError(f"Ground-truth EXR does not exist: {ground_truth_path}")
    noisy_paths = tuple(sorted(scene_directory.glob("noisy_spp_*.exr")))
    if len(noisy_paths) != 4:
        raise ValueError(f"Expected four noisy EXRs in {scene_directory}, found {len(noisy_paths)}")
    width, height = DatasetPreprocessor._read_resolution(scene_directory / "metadata.json")
    scene = SceneRecord(
        scene_id=0,
        directory=scene_directory,
        ground_truth_path=ground_truth_path,
        metadata_path=scene_directory / "metadata.json",
        noisy_paths=noisy_paths,
        width=width,
        height=height,
    )
    config = PipelineConfig(
        dataset_root=arguments.dataset_root,
        patch_size=arguments.patch_size,
        patches_per_image=arguments.patch_count,
    )
    image_buffer = ImageBuffer(capacity=1)
    image_loader = ImageLoader(image_buffer, [scene], seed=config.seed)

    yield measure(
        "Image loading through ImageLoader",
        arguments.load_iterations,
        lambda: [image_loader.load(scene) for _ in range(arguments.load_iterations)],
    )

    preprocessor = DatasetPreprocessor(config)
    preprocessor.build_patch_plan([scene])
    patch_buffer = PatchBuffer(capacity=arguments.patch_count)
    extractor = PatchExtractor(
        image_buffer,
        patch_buffer,
        preprocessor,
        patch_size=config.patch_size,
        seed=config.seed,
    )
    extracted_patches = []

    def extract_patches() -> None:
        for _ in range(arguments.patch_count):
            extracted_patch = extractor.extract_next()
            if extracted_patch is None:
                raise RuntimeError("Image pool was empty during patch extraction")
            extracted_patches.append(extracted_patch)

    yield measure(
        "Patch extraction through PatchExtractor",
        arguments.patch_count,
        extract_patches,
    )

    postprocessor = PatchPostProcessor(config, patch_buffer)

    def make_ready() -> None:
        postprocessor.process_many(extracted_patches)

    yield measure("Extraction to ready through PatchPostProcessor", len(extracted_patches), make_ready)


def main() -> int:
    """Run the benchmark and turn expected setup problems into clear messages."""
    arguments = parse_arguments()
    try:
        for result in run_benchmark(arguments):
            print_result(result)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

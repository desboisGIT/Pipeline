"""Export extracted patches as EXRs for manual visual validation.

Example:
    & './.venv/Scripts/python.exe' validation/export_patches.py --scene s_81f_0000
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.image_buffer import ImageBuffer
from denoiser_pipeline.image_loader import ImageLoader
from denoiser_pipeline.models import SceneRecord
from denoiser_pipeline.patch_buffer import PatchBuffer
from denoiser_pipeline.patch_extractor import ExtractedPatch, PatchExtractor
from denoiser_pipeline.preprocessing import DatasetPreprocessor
from denoiser_pipeline.utility import write_exr

_PATCH_COUNT = 5


def parse_arguments() -> argparse.Namespace:
    """Parse the source scene and destination for an export run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PipelineConfig().dataset_root,
        help="Dataset root that contains the data directory.",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Scene directory name, for example s_81f_0000.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("validation") / "exports",
        help="Parent directory for the exported patch-set run.",
    )
    return parser.parse_args()


def export_patches(dataset_root: Path, scene_name: str, output_dir: Path) -> Path:
    """Extract and export five planned patches from one scene for visual inspection."""
    config = PipelineConfig(dataset_root=dataset_root, patches_per_image=_PATCH_COUNT)
    preprocessor = DatasetPreprocessor(config)
    scenes = preprocessor.index_scenes()
    try:
        scene = next(candidate for candidate in scenes if candidate.directory.name == scene_name)
    except StopIteration as error:
        raise ValueError(f"Scene {scene_name!r} was not found in {dataset_root / 'data'}") from error

    preprocessor.build_patch_plan([scene])
    image_buffer = ImageBuffer(capacity=1)
    patch_buffer = PatchBuffer(capacity=_PATCH_COUNT)
    ImageLoader(image_buffer, [scene], seed=config.seed).load(scene)
    extractor = PatchExtractor(
        image_buffer=image_buffer,
        patch_buffer=patch_buffer,
        preprocessor=preprocessor,
        patch_size=config.patch_size,
        seed=config.seed,
    )
    patches = [_require_patch(extractor.extract_next()) for _ in range(_PATCH_COUNT)]

    run_directory = _create_run_directory(output_dir, scene_name)
    manifest = {
        "scene": scene.directory.name,
        "frame_id": scene.scene_id,
        "source_files": {
            "ground_truth": str(scene.ground_truth_path),
            "noisy_variants": [str(path) for path in scene.noisy_paths],
        },
        "patch_size": config.patch_size,
        "patches": [
            _export_patch(patch, scene, config.patch_size, run_directory) for patch in patches
        ],
    }
    manifest_path = run_directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _create_run_directory(output_dir: Path, scene_name: str) -> Path:
    """Create a non-destructive export directory, even while a prior run is open."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for run_index in range(1, 10_000):
        suffix = "" if run_index == 1 else f"_{run_index:03d}"
        run_directory = output_dir / f"{scene_name}{suffix}"
        try:
            run_directory.mkdir()
        except FileExistsError:
            continue
        return run_directory
    raise RuntimeError(f"Could not create a new validation run directory in {output_dir}")


def _require_patch(patch: ExtractedPatch | None) -> ExtractedPatch:
    """Make an unexpectedly empty image pool fail with a direct validation error."""
    if patch is None:
        raise RuntimeError("Could not extract a patch from the loaded scene")
    return patch


def _export_patch(
    patch: ExtractedPatch,
    scene: SceneRecord,
    patch_size: int,
    output_dir: Path,
) -> dict[str, object]:
    """Write one GT/noisy patch set and return its exact provenance record."""
    patch_directory = output_dir / f"patch_{patch.job.patch_id:03d}"
    patch_directory.mkdir()
    write_exr(patch_directory / "gt.exr", _combined_array(patch.ground_truth))
    auxiliary_output_paths = _write_auxiliary_buffers(patch.ground_truth, patch_directory)
    noisy_output_paths: list[Path] = []
    for noisy_path, noisy_channels in zip(scene.noisy_paths, patch.noisy_variants, strict=True):
        output_path = patch_directory / noisy_path.name
        write_exr(
            output_path,
            _combined_array(noisy_channels),
        )
        noisy_output_paths.append(output_path)

    start_x = patch.job.center_x - patch_size // 2
    start_y = patch.job.center_y - patch_size // 2
    return {
        "patch_id": patch.job.patch_id,
        "scene": scene.directory.name,
        "frame_id": patch.job.scene_id,
        "center": {"x": patch.job.center_x, "y": patch.job.center_y},
        "crop": {
            "left": start_x,
            "top": start_y,
            "right_exclusive": start_x + patch_size,
            "bottom_exclusive": start_y + patch_size,
        },
        "files": {
            "ground_truth": str(Path(patch_directory.name) / "gt.exr"),
            "auxiliary_buffers": {
                name: str(path.relative_to(output_dir))
                for name, path in auxiliary_output_paths.items()
            },
            "noisy_variants": [str(path.relative_to(output_dir)) for path in noisy_output_paths],
        },
        "ground_truth_layers": sorted(patch.ground_truth),
    }


def _write_auxiliary_buffers(
    channels: Mapping[str, np.ndarray], patch_directory: Path
) -> dict[str, Path]:
    """Write GT albedo, normal, and depth arrays as inspectable EXR buffers."""
    albedo_path = patch_directory / "gt_albedo.exr"
    normal_path = patch_directory / "gt_normal.exr"
    depth_path = patch_directory / "gt_depth.exr"
    write_exr(albedo_path, _required_channel(channels, "ViewLayer.Denoising Albedo"))
    normal = np.stack(
        [
            _required_channel(channels, "ViewLayer.Denoising Normal.X"),
            _required_channel(channels, "ViewLayer.Denoising Normal.Y"),
            _required_channel(channels, "ViewLayer.Denoising Normal.Z"),
        ],
        axis=-1,
    )
    write_exr(normal_path, normal, channel_names=("X", "Y", "Z"))
    write_exr(depth_path, _required_channel(channels, "ViewLayer.Denoising Depth.Z"))
    return {"albedo": albedo_path, "normal": normal_path, "depth": depth_path}


def _combined_array(channels: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return the visual Combined color array from a decoded render mapping."""
    for name, array in channels.items():
        if "Combined" in name:
            return array
    raise ValueError("Render has no Combined layer to export for visual validation")


def _required_channel(channels: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Get one mandatory GT auxiliary channel with a useful validation error."""
    try:
        return channels[name]
    except KeyError as error:
        raise ValueError(f"Ground truth has no required auxiliary channel: {name}") from error


def main() -> int:
    """Run the manual visual-validation export."""
    arguments = parse_arguments()
    manifest_path = export_patches(arguments.dataset_root, arguments.scene, arguments.output_dir)
    print(f"Exported {_PATCH_COUNT} GT/noisy patch sets: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

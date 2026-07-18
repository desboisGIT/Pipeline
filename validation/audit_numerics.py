"""Numerically audit fixed real patches against independent normalization formulas.

Example:
    & './.venv/Scripts/python.exe' validation/audit_numerics.py --stats normalization_stats.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.image_buffer import ImageBuffer
from denoiser_pipeline.image_loader import ImageLoader
from denoiser_pipeline.models import PatchJob, PatchState, SceneRecord
from denoiser_pipeline.patch_buffer import PatchBuffer
from denoiser_pipeline.patch_extractor import PatchExtractor
from denoiser_pipeline.postprocessing import PatchPostProcessor, ReadyPatch
from denoiser_pipeline.preprocessing import DatasetPreprocessor


@dataclass(slots=True)
class PatchAuditResult:
    """Independent-reference agreement measurements for one fixed source crop."""

    scene: str
    center_x: int
    center_y: int
    noisy_variant_index: int
    max_rgb_error: float
    max_low_spp_error: float
    max_albedo_error: float
    max_normal_error: float
    max_depth_error: float
    max_depth_validity_error: float
    max_normal_length_error: float


def parse_arguments() -> argparse.Namespace:
    """Parse source scenes, frozen normalization values, and output report path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PipelineConfig().dataset_root)
    parser.add_argument("--stats", type=Path, default=Path("normalization_stats.json"))
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["s_81f_0000", "s_188f_0027"],
        help="Complete scene directory names to audit with fixed center crops.",
    )
    parser.add_argument("--output", type=Path, default=Path("validation") / "numerical_audit.json")
    return parser.parse_args()


def main() -> int:
    """Run exact-formula checks on fixed crops through the real postprocessor."""
    arguments = parse_arguments()
    stats = json.loads(arguments.stats.read_text(encoding="utf-8"))
    config = _config_from_stats(arguments.dataset_root, stats)
    indexed_scenes = DatasetPreprocessor(config).index_scenes(strict=False)
    scenes_by_name = {scene.directory.name: scene for scene in indexed_scenes}
    missing = [name for name in arguments.scenes if name not in scenes_by_name]
    if missing:
        raise ValueError(f"Requested audit scenes were not found or incomplete: {missing}")

    results = [
        result
        for name in arguments.scenes
        for result in _audit_scene(scenes_by_name[name], config)
    ]
    report = {
        "stats_file": str(arguments.stats),
        "patch_count": len(results),
        "tolerance": {"rtol": 1e-6, "atol": 1e-6},
        "results": [asdict(result) for result in results],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _config_from_stats(dataset_root: Path, stats: dict[str, object]) -> PipelineConfig:
    """Build an identity-augmentation config using only the frozen statistics report."""
    rgb = _stat_group(stats, "rgb")
    albedo = _stat_group(stats, "albedo")
    depth = _stat_group(stats, "depth")
    return PipelineConfig(
        dataset_root=dataset_root,
        enable_90_degree_rotations=False,
        enable_horizontal_flip=False,
        enable_vertical_flip=False,
        rgb_scale=float(rgb["scale"]),
        rgb_mean=float(rgb["mean"]),
        rgb_std=float(rgb["std"]),
        albedo_scale=float(albedo["scale"]),
        albedo_mean=float(albedo["mean"]),
        albedo_std=float(albedo["std"]),
        depth_scale=float(depth["scale"]),
        depth_mean=float(depth["mean"]),
        depth_std=float(depth["std"]),
    )


def _stat_group(stats: dict[str, object], name: str) -> dict[str, float | int]:
    """Read one required normalization group with a direct malformed-report error."""
    group = stats.get(name)
    if not isinstance(group, dict):
        raise ValueError(f"Statistics report has no {name!r} group")
    return group


def _audit_scene(scene: SceneRecord, config: PipelineConfig) -> list[PatchAuditResult]:
    """Audit three fixed crops and all noisy render selections from one real scene."""
    preprocessor = DatasetPreprocessor(config)
    preprocessor.build_patch_plan([scene])
    image_buffer = ImageBuffer(capacity=1)
    ImageLoader(image_buffer, [scene], seed=config.seed).load(scene)
    results: list[PatchAuditResult] = []
    patch_id = 0
    for center_x, center_y in _fixed_centers(scene, config.patch_size):
        for noisy_variant_index in range(4):
            patch_buffer = PatchBuffer(capacity=1)
            extractor = PatchExtractor(image_buffer, patch_buffer, preprocessor, config.patch_size, config.seed)
            patch = extractor.extract(
                PatchJob(patch_id, scene.scene_id, center_x, center_y, PatchState.PLANNED)
            )
            patch_id += 1
            if patch is None:
                raise RuntimeError(f"Could not extract fixed audit crop from {scene.directory.name}")
            processor = PatchPostProcessor(
                config,
                patch_buffer,
                seed=_seed_for_noisy_variant(noisy_variant_index),
            )
            try:
                ready_patch = processor.process(patch)
            finally:
                processor.close()
            if ready_patch is None:
                raise AssertionError(
                    f"Fixed audit crop was rejected as plain: {scene.directory.name} at {(center_x, center_y)}"
                )
            if ready_patch.noisy_variant_index != noisy_variant_index:
                raise AssertionError("Postprocessor did not select the requested deterministic noisy variant")
            _assert_finite_ready_patch(ready_patch)
            results.append(_compare_with_reference(scene.directory.name, patch, ready_patch, config))
    return results


def _fixed_centers(scene: SceneRecord, patch_size: int) -> tuple[tuple[int, int], ...]:
    """Return three deterministic in-bounds centers spanning each source frame."""
    minimum_x = patch_size // 2
    minimum_y = patch_size // 2
    maximum_x = scene.width - (patch_size - minimum_x)
    maximum_y = scene.height - (patch_size - minimum_y)
    return tuple(
        (
            min(maximum_x, max(minimum_x, center_x)),
            min(maximum_y, max(minimum_y, center_y)),
        )
        for center_x, center_y in (
            (scene.width // 4, scene.height // 4),
            (scene.width // 2, scene.height // 2),
            (3 * scene.width // 4, 3 * scene.height // 4),
        )
    )


def _seed_for_noisy_variant(expected_variant_index: int) -> int:
    """Find a deterministic seed whose first configured SPP draw selects the requested variant."""
    for seed in range(64):
        if Random(seed).randrange(4) == expected_variant_index:
            return seed
    raise RuntimeError(f"Could not find a deterministic seed for noisy variant {expected_variant_index}")


def _compare_with_reference(
    scene_name: str,
    patch: object,
    ready_patch: ReadyPatch,
    config: PipelineConfig,
) -> PatchAuditResult:
    """Compare the actual ready group against independent formulas applied to raw crops."""
    ground_truth = patch.ground_truth
    selected_noisy = patch.noisy_variants[ready_patch.noisy_variant_index]
    combined = _required_pass(ground_truth, ".Combined")
    noisy_combined = _required_pass(selected_noisy, ".Combined")
    albedo = _required_pass(ground_truth, ".Denoising Albedo")
    depth = _required_pass(ground_truth, ".Denoising Depth.Z")
    normal_names = _normal_names(ground_truth)

    expected_rgb = _normalize_hdr(combined[..., :3], config.rgb_scale, config.rgb_mean, config.rgb_std)
    expected_low_spp = _normalize_hdr(
        noisy_combined[..., :3], config.rgb_scale, config.rgb_mean, config.rgb_std
    )
    expected_albedo = _normalize_hdr(albedo, config.albedo_scale, config.albedo_mean, config.albedo_std)
    expected_normal = _normalize_normals(np.stack([ground_truth[name] for name in normal_names], axis=-1))
    expected_depth, expected_valid = _normalize_depth(
        depth, config.depth_scale, config.depth_mean, config.depth_std
    )

    np.testing.assert_allclose(ready_patch.ground_truth, expected_rgb, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ready_patch.low_spp, expected_low_spp, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        ready_patch.auxiliary_buffers[_required_pass_name(ground_truth, ".Denoising Albedo")],
        expected_albedo,
        rtol=1e-6,
        atol=1e-6,
    )
    for component_index, name in enumerate(normal_names):
        np.testing.assert_allclose(
            ready_patch.auxiliary_buffers[name], expected_normal[..., component_index], rtol=1e-6, atol=1e-6
        )
    depth_name = _required_pass_name(ground_truth, ".Denoising Depth.Z")
    np.testing.assert_allclose(ready_patch.auxiliary_buffers[depth_name], expected_depth, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(ready_patch.auxiliary_buffers[f"{depth_name}.Valid"], expected_valid)

    output_normal = np.stack([ready_patch.auxiliary_buffers[name] for name in normal_names], axis=-1)
    output_length = np.linalg.vector_norm(output_normal, axis=-1)
    nonzero = output_length > 1e-6
    return PatchAuditResult(
        scene=scene_name,
        center_x=patch.job.center_x,
        center_y=patch.job.center_y,
        noisy_variant_index=ready_patch.noisy_variant_index,
        max_rgb_error=_max_error(ready_patch.ground_truth, expected_rgb),
        max_low_spp_error=_max_error(ready_patch.low_spp, expected_low_spp),
        max_albedo_error=_max_error(
            ready_patch.auxiliary_buffers[_required_pass_name(ground_truth, ".Denoising Albedo")], expected_albedo
        ),
        max_normal_error=_max_error(output_normal, expected_normal),
        max_depth_error=_max_error(ready_patch.auxiliary_buffers[depth_name], expected_depth),
        max_depth_validity_error=_max_error(
            ready_patch.auxiliary_buffers[f"{depth_name}.Valid"], expected_valid
        ),
        max_normal_length_error=float(np.max(np.abs(output_length[nonzero] - 1.0))) if nonzero.any() else 0.0,
    )


def _normalize_hdr(array: np.ndarray, scale: float, mean: float, std: float) -> np.ndarray:
    """Reference implementation for RGB and albedo normalization."""
    values = array.astype(np.float32)
    return (np.log1p(np.maximum(values, 0.0) / scale) - mean) / std


def _normalize_normals(array: np.ndarray) -> np.ndarray:
    """Reference implementation for normal-vector renormalization."""
    normal = array.astype(np.float32)
    length = np.linalg.vector_norm(normal, axis=-1, keepdims=True)
    normal /= np.maximum(length, 1e-6)
    normal[length[..., 0] <= 1e-6] = 0.0
    return normal


def _normalize_depth(array: np.ndarray, scale: float, mean: float, std: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation for depth normalization and validity output."""
    values = array.astype(np.float32)
    valid = np.isfinite(values) & (values > 0.0)
    transformed = np.where(valid, np.log1p(values / scale), 0.0)
    return (transformed - mean) / std, valid.astype(np.float32)


def _assert_finite_ready_patch(patch: ReadyPatch) -> None:
    """Fail the audit if any tensor published to training has a non-finite value."""
    tensors = {"low_spp": patch.low_spp, "ground_truth": patch.ground_truth, **patch.auxiliary_buffers}
    invalid = [name for name, array in tensors.items() if not np.isfinite(array).all()]
    if invalid:
        raise AssertionError(f"Ready patch contains non-finite tensors: {invalid}")


def _required_pass(channels: object, suffix: str) -> np.ndarray:
    """Resolve one required pass array independent of Blender render-layer prefix."""
    return channels[_required_pass_name(channels, suffix)]


def _required_pass_name(channels: object, suffix: str) -> str:
    """Resolve one required pass name independent of Blender render-layer prefix."""
    matches = [name for name in channels if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one pass ending in {suffix!r}, found {matches}")
    return matches[0]


def _normal_names(channels: object) -> list[str]:
    """Return exactly the X, Y, and Z normal component names in component order."""
    names = sorted(name for name in channels if ".Denoising Normal." in name)
    if len(names) != 3:
        raise ValueError(f"Expected three denoising normal passes, found {names}")
    return names


def _max_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Return a float32-independent maximum absolute comparison error."""
    return float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))


if __name__ == "__main__":
    raise SystemExit(main())

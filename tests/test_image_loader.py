"""Tests for randomized cyclic image scheduling and decoded scene insertion."""


# python -m unittest discover -s tests -v

from pathlib import Path
import unittest

import numpy as np

from denoiser_pipeline.image_loader import ImageLoader
from denoiser_pipeline.models import SceneRecord


class RecordingBuffer:
    """Minimal image-buffer double that records inserted decoded scenes."""

    def __init__(self) -> None:
        self.insertions: list[tuple[SceneRecord, object]] = []

    def put(self, scene: SceneRecord, decoded_images: object) -> None:
        """Record a loader insertion for inspection by the test."""
        self.insertions.append((scene, decoded_images))


class ArrayDecoder:
    """Deterministic EXR-decoder double returning an intentionally non-float array."""

    def read(self, path: Path) -> dict[str, np.ndarray]:
        """Return a small named channel for each requested input file."""
        return {"R": np.arange(16, dtype=np.int16).reshape(4, 4)}


class NativePrecisionDecoder:
    """Decoder double that models native half and full precision GT auxiliaries."""

    def read(self, path: Path) -> dict[str, np.ndarray]:
        """Return representative multipart GT arrays or a half-float noisy image."""
        if path.name == "GT.exr":
            return {
                "ViewLayer.Combined": np.zeros((4, 4, 4), dtype=np.float16),
                "ViewLayer.Denoising Albedo": np.zeros((4, 4, 3), dtype=np.float16),
                "ViewLayer.Denoising Normal.X": np.zeros((4, 4), dtype=np.float32),
                "ViewLayer.Denoising Depth.Z": np.zeros((4, 4), dtype=np.float32),
            }
        return {"ViewLayer.Combined": np.zeros((4, 4, 4), dtype=np.float16)}


class ImageLoaderTests(unittest.TestCase):
    """Verify initial shuffle, cyclic reuse, and one-scene complete loading."""

    def test_schedule_is_seeded_and_cycles_in_the_same_order(self) -> None:
        scenes = [self._scene(scene_id) for scene_id in range(5)]
        loader = ImageLoader(RecordingBuffer(), scenes, seed=13, decoder=ArrayDecoder())

        first_cycle = [loader.next_scene().scene_id for _ in scenes]
        second_cycle = [loader.next_scene().scene_id for _ in scenes]

        self.assertEqual(first_cycle, second_cycle)
        self.assertCountEqual(first_cycle, [scene.scene_id for scene in scenes])
        self.assertNotEqual(first_cycle, [scene.scene_id for scene in scenes])

    def test_load_decodes_gt_and_four_noisy_variants_as_float16(self) -> None:
        scene = self._scene(1)
        buffer = RecordingBuffer()
        loader = ImageLoader(buffer, [scene], seed=0, decoder=ArrayDecoder())

        decoded_scene = loader.load_next()

        self.assertEqual(decoded_scene.scene, scene)
        self.assertEqual(len(decoded_scene.noisy_variants), 4)
        self.assertEqual(decoded_scene.ground_truth["R"].dtype, np.float16)
        self.assertEqual(decoded_scene.ground_truth["R"].shape, (4, 4))
        self.assertEqual(buffer.insertions, [(scene, decoded_scene)])

    def test_load_preserves_native_auxiliary_precision_and_channel_dimensions(self) -> None:
        scene = self._scene(1)
        loader = ImageLoader(
            RecordingBuffer(), [scene], seed=0, decoder=NativePrecisionDecoder()
        )

        decoded_scene = loader.load_next()

        self.assertEqual(decoded_scene.ground_truth["ViewLayer.Combined"].dtype, np.float16)
        self.assertEqual(decoded_scene.ground_truth["ViewLayer.Combined"].shape, (4, 4, 4))
        self.assertEqual(decoded_scene.ground_truth["ViewLayer.Denoising Albedo"].shape, (4, 4, 3))
        self.assertEqual(decoded_scene.ground_truth["ViewLayer.Denoising Normal.X"].dtype, np.float32)
        self.assertEqual(decoded_scene.ground_truth["ViewLayer.Denoising Depth.Z"].dtype, np.float32)

    @staticmethod
    def _scene(scene_id: int) -> SceneRecord:
        directory = Path(f"scene_{scene_id}")
        return SceneRecord(
            scene_id=scene_id,
            directory=directory,
            ground_truth_path=directory / "GT.exr",
            metadata_path=directory / "metadata.json",
            noisy_paths=tuple(directory / f"noisy_spp_{samples}.exr" for samples in (2, 4, 8, 16)),
            width=4,
            height=4,
        )


if __name__ == "__main__":
    unittest.main()
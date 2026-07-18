"""Tests for strict scene-file validation during dataset preprocessing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.preprocessing import DatasetPreprocessor
from denoiser_pipeline.models import SceneRecord


class DatasetPreprocessorTests(unittest.TestCase):
    """Validate required GT, metadata, and four-noisy-variant invariants."""

    def test_indexes_complete_scene(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            dataset_root = Path(temporary_directory)
            self._create_scene(dataset_root / "data" / "scene_a")

            scenes = DatasetPreprocessor(PipelineConfig(dataset_root=dataset_root)).index_scenes()

            self.assertEqual(len(scenes), 1)
            self.assertEqual(scenes[0].directory.name, "scene_a")
            self.assertEqual(len(scenes[0].noisy_paths), 4)
            self.assertEqual((scenes[0].width, scenes[0].height), (1024, 1024))

    def test_reports_each_incomplete_scene(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            dataset_root = Path(temporary_directory)
            incomplete_scene = dataset_root / "data" / "scene_missing_inputs"
            incomplete_scene.mkdir(parents=True)

            preprocessor = DatasetPreprocessor(PipelineConfig(dataset_root=dataset_root))

            with self.assertRaisesRegex(
                ValueError,
                "scene_missing_inputs: missing GT.exr, metadata.json, four noisy_spp_\\*\\.exr variants",
            ):
                preprocessor.index_scenes()

    def test_patch_plan_is_seeded_separated_and_in_bounds(self) -> None:
        config = PipelineConfig(patch_size=16, patches_per_image=12, seed=7)
        scene_a = self._scene_record(scene_id=3, width=64, height=64)
        scene_b = self._scene_record(scene_id=4, width=64, height=64)
        preprocessor = DatasetPreprocessor(config)

        jobs = preprocessor.build_patch_plan([scene_a, scene_b])

        self.assertEqual(len(jobs), 24)
        self.assertEqual(preprocessor.patch_coordinates.shape, (2, 12))
        centers_a = [preprocessor.getPatchCoords(scene_a.scene_id) for _ in range(12)]
        centers_b = [preprocessor.get_patch_coords(scene_b.scene_id) for _ in range(12)]
        self.assertNotEqual(centers_a, centers_b)
        self.assertTrue((preprocessor.patch_coordinates[0]["state"] == 1).all())
        for center_x, center_y in centers_a + centers_b:
            self.assertGreaterEqual(center_x - 8, 0)
            self.assertGreaterEqual(center_y - 8, 0)
            self.assertLessEqual(center_x + 8, 64)
            self.assertLessEqual(center_y + 8, 64)

    def test_patch_coordinates_fall_back_to_random_after_plan_is_consumed(self) -> None:
        config = PipelineConfig(patch_size=16, patches_per_image=1, seed=1)
        scene = self._scene_record(scene_id=3, width=64, height=64)
        preprocessor = DatasetPreprocessor(config)
        preprocessor.build_patch_plan([scene])

        preprocessor.get_patch_coords(scene.scene_id)
        fallback_x, fallback_y = preprocessor.get_patch_coords(scene.scene_id)

        self.assertGreaterEqual(fallback_x - 8, 0)
        self.assertGreaterEqual(fallback_y - 8, 0)
        self.assertLessEqual(fallback_x + 8, 64)
        self.assertLessEqual(fallback_y + 8, 64)

    def test_odd_patch_size_stays_in_bounds(self) -> None:
        config = PipelineConfig(patch_size=15, patches_per_image=2, seed=1)
        scene = self._scene_record(scene_id=3, width=64, height=64)
        preprocessor = DatasetPreprocessor(config)
        preprocessor.build_patch_plan([scene])

        centers = [preprocessor.get_patch_coords(scene.scene_id) for _ in range(3)]

        for center_x, center_y in centers:
            start_x = center_x - 7
            start_y = center_y - 7
            self.assertGreaterEqual(start_x, 0)
            self.assertGreaterEqual(start_y, 0)
            self.assertLessEqual(start_x + 15, 64)
            self.assertLessEqual(start_y + 15, 64)

    @staticmethod
    def _create_scene(scene_directory: Path) -> None:
        scene_directory.mkdir(parents=True)
        (scene_directory / "GT.exr").touch()
        for samples in (2, 4, 8, 16):
            (scene_directory / f"noisy_spp_{samples}.exr").touch()
        (scene_directory / "metadata.json").write_text(
            json.dumps(
                {
                    "applied_settings": {
                        "render.resolution_x": 1024,
                        "render.resolution_y": 1024,
                    }
                }
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _scene_record(scene_id: int, width: int, height: int) -> SceneRecord:
        directory = Path(f"scene_{scene_id}")
        return SceneRecord(
            scene_id=scene_id,
            directory=directory,
            ground_truth_path=directory / "GT.exr",
            metadata_path=directory / "metadata.json",
            noisy_paths=tuple(directory / f"noisy_spp_{spp}.exr" for spp in (2, 4, 8, 16)),
            width=width,
            height=height,
        )


if __name__ == "__main__":
    unittest.main()
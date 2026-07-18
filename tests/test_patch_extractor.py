"""Tests for random resident-image selection and aligned patch extraction."""

from pathlib import Path
import unittest

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.image_buffer import ImageBuffer
from denoiser_pipeline.image_loader import DecodedScene
from denoiser_pipeline.models import SceneRecord
from denoiser_pipeline.patch_buffer import PatchBuffer
from denoiser_pipeline.patch_extractor import PatchExtractor
from denoiser_pipeline.preprocessing import DatasetPreprocessor


class PatchExtractorTests(unittest.TestCase):
    """Verify patch crops are independent, aligned, queued, and in-bounds."""

    def test_extract_next_crops_all_channels_and_enqueues_patch(self) -> None:
        config = PipelineConfig(patch_size=4, patches_per_image=2, seed=9)
        scene = self._scene(3)
        preprocessor = DatasetPreprocessor(config)
        preprocessor.build_patch_plan([scene])
        image_buffer = ImageBuffer(capacity=2)
        source = np.arange(64, dtype=np.float16).reshape(8, 8)
        decoded_scene = DecodedScene(
            scene=scene,
            ground_truth={"R": source, "Depth": source + 100},
            noisy_variants=({"R": source + 200},) * 4,
        )
        image_buffer.put(scene, decoded_scene)
        patch_buffer = PatchBuffer(capacity=4)
        extractor = PatchExtractor(image_buffer, patch_buffer, preprocessor, patch_size=4, seed=1)

        patch = extractor.extract_next()

        self.assertIsNotNone(patch)
        assert patch is not None
        start_x = patch.job.center_x - 2
        start_y = patch.job.center_y - 2
        expected = source[start_y:start_y + 4, start_x:start_x + 4]
        np.testing.assert_array_equal(patch.ground_truth["R"], expected)
        np.testing.assert_array_equal(patch.ground_truth["Depth"], expected + 100)
        np.testing.assert_array_equal(patch.noisy_variants[0]["R"], expected + 200)
        self.assertEqual(patch.ground_truth["R"].dtype, np.float16)
        self.assertEqual(patch.ground_truth["R"].shape, (4, 4))
        self.assertEqual(patch_buffer.pending_count, 1)

    def test_extract_next_returns_none_for_empty_image_pool(self) -> None:
        config = PipelineConfig(patch_size=4, patches_per_image=1)
        scene = self._scene(3)
        preprocessor = DatasetPreprocessor(config)
        preprocessor.build_patch_plan([scene])
        extractor = PatchExtractor(
            ImageBuffer(capacity=1), PatchBuffer(capacity=1), preprocessor, patch_size=4, seed=0
        )

        self.assertIsNone(extractor.extract_next())

    def test_extract_next_samples_multiple_resident_scenes(self) -> None:
        config = PipelineConfig(patch_size=4, patches_per_image=2, seed=9)
        scenes = [self._scene(3), self._scene(4)]
        preprocessor = DatasetPreprocessor(config)
        preprocessor.build_patch_plan(scenes)
        image_buffer = ImageBuffer(capacity=2)
        for scene in scenes:
            source = np.full((8, 8), scene.scene_id, dtype=np.float16)
            image_buffer.put(
                scene,
                DecodedScene(
                    scene=scene,
                    ground_truth={"R": source},
                    noisy_variants=({"R": source},) * 4,
                ),
            )
        extractor = PatchExtractor(
            image_buffer, PatchBuffer(capacity=16), preprocessor, patch_size=4, seed=4
        )

        sampled_scene_ids = {extractor.extract_next().job.scene_id for _ in range(12)}

        self.assertEqual(sampled_scene_ids, {3, 4})

    @staticmethod
    def _scene(scene_id: int) -> SceneRecord:
        directory = Path(f"scene_{scene_id}")
        return SceneRecord(
            scene_id=scene_id,
            directory=directory,
            ground_truth_path=directory / "GT.exr",
            metadata_path=directory / "metadata.json",
            noisy_paths=tuple(directory / f"noisy_spp_{spp}.exr" for spp in (2, 4, 8, 16)),
            width=8,
            height=8,
        )
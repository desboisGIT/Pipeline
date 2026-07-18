"""Tests for patch validation, aligned augmentation, and buffer normalization."""

import unittest

import numpy as np

from denoiser_pipeline.config import PipelineConfig
from denoiser_pipeline.models import PatchJob, PatchState
from denoiser_pipeline.patch_buffer import PatchBuffer
from denoiser_pipeline.patch_extractor import ExtractedPatch
from denoiser_pipeline.postprocessing import PatchPostProcessor, ReadyPatch, SpatialTransform
from denoiser_pipeline.provider import TrainingPatchProvider


class PatchPostProcessorTests(unittest.TestCase):
    """Verify ready patches preserve alignment while applying domain-specific transforms."""

    def test_augment_applies_one_transform_to_every_aligned_array(self) -> None:
        processor = PatchPostProcessor(PipelineConfig(), PatchBuffer(capacity=1))
        patch = self._varying_patch()
        transform = SpatialTransform(rotation_quadrants=1, horizontal_flip=True, vertical_flip=False)

        augmented, actual_transform = processor.augment(patch, transform)

        expected = np.flip(np.rot90(patch.ground_truth["ViewLayer.Combined"], 1, axes=(0, 1)), axis=1)
        np.testing.assert_array_equal(augmented.ground_truth["ViewLayer.Combined"], expected)
        np.testing.assert_array_equal(
            augmented.ground_truth["ViewLayer.Denoising Depth.Z"],
            np.flip(np.rot90(patch.ground_truth["ViewLayer.Denoising Depth.Z"], 1), axis=1),
        )
        np.testing.assert_array_equal(
            augmented.noisy_variants[0]["ViewLayer.Combined"],
            np.flip(np.rot90(patch.noisy_variants[0]["ViewLayer.Combined"], 1, axes=(0, 1)), axis=1),
        )
        self.assertEqual(actual_transform, transform)

    def test_process_rejects_plain_combined_color(self) -> None:
        buffer = PatchBuffer(capacity=1)
        patch = self._plain_patch()
        buffer.put(patch.job, patch)
        processor = PatchPostProcessor(PipelineConfig(), buffer)

        ready_patch = processor.process(patch)

        self.assertIsNone(ready_patch)
        self.assertIs(patch.job.state, PatchState.REJECTED)
        self.assertIsNone(buffer.claim_ready())

    def test_process_normalizes_and_replaces_queued_patch_with_ready_patch(self) -> None:
        config = PipelineConfig(
            enable_90_degree_rotations=False,
            enable_horizontal_flip=False,
            enable_vertical_flip=False,
            rgb_mean=0.0,
            rgb_std=1.0,
            albedo_mean=0.0,
            albedo_std=1.0,
            depth_mean=0.0,
            depth_std=1.0,
        )
        buffer = PatchBuffer(capacity=1)
        patch = self._varying_patch()
        buffer.put(patch.job, patch)
        processor = PatchPostProcessor(config, buffer)

        ready_patch = processor.process(patch)

        self.assertIsInstance(ready_patch, ReadyPatch)
        assert ready_patch is not None
        self.assertIs(patch.job.state, PatchState.READY)
        self.assertEqual(ready_patch.ground_truth.dtype, np.float32)
        self.assertEqual(ready_patch.ground_truth.shape[-1], 3)
        self.assertTrue(np.allclose(ready_patch.ground_truth, np.log1p(patch.ground_truth["ViewLayer.Combined"][..., :3].astype(np.float32))))
        self.assertEqual(ready_patch.noisy_variant_index, 3)
        self.assertEqual(ready_patch.low_spp.dtype, np.float32)
        self.assertTrue(
            np.allclose(
                ready_patch.low_spp,
                np.log1p(patch.noisy_variants[3]["ViewLayer.Combined"][..., :3].astype(np.float32)),
            )
        )
        auxiliary = ready_patch.auxiliary_buffers
        self.assertTrue(np.allclose(auxiliary["ViewLayer.Denoising Normal.X"], 0.6))
        self.assertTrue(np.allclose(auxiliary["ViewLayer.Denoising Normal.Y"], 0.8))
        self.assertTrue(np.allclose(auxiliary["ViewLayer.Denoising Normal.Z"], 0.0))
        self.assertTrue(np.allclose(auxiliary["ViewLayer.Denoising Depth.Z"], np.log1p(3.0)))
        self.assertTrue(np.all(auxiliary["ViewLayer.Denoising Depth.Z.Valid"] == 1.0))
        self.assertIs(TrainingPatchProvider(buffer).get_patch(), ready_patch)
        self.assertIs(patch.job.state, PatchState.CONSUMED)

    def test_process_many_preserves_input_order_and_queues_ready_patches(self) -> None:
        config = PipelineConfig(
            postprocessor_workers=2,
            enable_90_degree_rotations=False,
            enable_horizontal_flip=False,
            enable_vertical_flip=False,
        )
        buffer = PatchBuffer(capacity=2)
        first_patch = self._varying_patch()
        second_patch = self._varying_patch()
        second_patch.job.patch_id = 2
        buffer.put(first_patch.job, first_patch)
        buffer.put(second_patch.job, second_patch)

        ready_patches = PatchPostProcessor(config, buffer).process_many([first_patch, second_patch])

        self.assertEqual([ready_patch.job.patch_id for ready_patch in ready_patches if ready_patch], [1, 2])
        self.assertIs(first_patch.job.state, PatchState.READY)
        self.assertIs(second_patch.job.state, PatchState.READY)
        self.assertEqual(
            {buffer.claim_ready().job.patch_id, buffer.claim_ready().job.patch_id},
            {1, 2},
        )

    @staticmethod
    def _varying_patch() -> ExtractedPatch:
        values = np.arange(12, dtype=np.float16).reshape(2, 2, 3) / 10 + 0.1
        combined = np.concatenate((values, np.ones((2, 2, 1), dtype=np.float16)), axis=-1)
        return ExtractedPatch(
            job=PatchJob(1, 1, 1, 1, PatchState.EXTRACTED),
            ground_truth={
                "ViewLayer.Combined": combined,
                "ViewLayer.Denoising Albedo": values,
                "ViewLayer.Denoising Normal.X": np.full((2, 2), 3.0, dtype=np.float32),
                "ViewLayer.Denoising Normal.Y": np.full((2, 2), 4.0, dtype=np.float32),
                "ViewLayer.Denoising Normal.Z": np.zeros((2, 2), dtype=np.float32),
                "ViewLayer.Denoising Depth.Z": np.full((2, 2), 3.0, dtype=np.float32),
            },
            noisy_variants=tuple(
                {"ViewLayer.Combined": combined + 0.1 * (variant_index + 1)}
                for variant_index in range(4)
            ),
        )

    @staticmethod
    def _plain_patch() -> ExtractedPatch:
        return ExtractedPatch(
            job=PatchJob(2, 1, 1, 1, PatchState.EXTRACTED),
            ground_truth={"ViewLayer.Combined": np.ones((2, 2, 4), dtype=np.float16)},
            noisy_variants=({"ViewLayer.Combined": np.ones((2, 2, 4), dtype=np.float16)},) * 4,
        )


if __name__ == "__main__":
    unittest.main()
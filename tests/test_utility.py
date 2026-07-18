"""Tests for half-float EXR write/read round trips and MSE comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from denoiser_pipeline.utility import mean_squared_error, read_exr, write_exr


class ExrUtilityTests(unittest.TestCase):
    """Verify EXR serialization has only the expected half-float quantization error."""

    def test_rgb_round_trip_has_low_mse(self) -> None:
        image = (np.arange(4 * 5 * 3, dtype=np.float32) / 37).reshape(4, 5, 3)
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "image.exr"
            write_exr(path, image)
            restored = read_exr(path)

        self.assertEqual(restored.dtype, np.float16)
        self.assertEqual(restored.shape, image.shape)
        self.assertLess(mean_squared_error(image, restored), 1e-6)

    def test_mse_rejects_different_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            mean_squared_error(np.zeros((2, 2)), np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
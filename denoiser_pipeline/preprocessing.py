"""Dataset indexing and reproducible Poisson-disk patch-plan generation."""

from collections.abc import Iterable
import json
from pathlib import Path
from random import Random

import numpy as np

from .config import PipelineConfig
from .models import PatchJob, PatchState, SceneRecord


PATCH_COORDINATE_DTYPE = np.dtype(
    [("center_x", np.int32), ("center_y", np.int32), ("state", np.uint8)]
)
_PLANNED_STATE = 0
_CONSUMED_STATE = 1


def poisson_disk_points(
    width: int,
    height: int,
    patch_size: int,
    count: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Generate in-bounds, well-separated crop centers using seeded dart throwing.

    The separation is derived from image area and requested density. This keeps
    center distribution uniform while allowing the necessary overlap when more
    patches are requested than a fully non-overlapping tiling can hold.
    """
    if patch_size <= 0 or patch_size > width or patch_size > height:
        raise ValueError("patch_size must fit fully inside every image")
    if count <= 0:
        raise ValueError("patches_per_image must be greater than zero")

    minimum_x, maximum_x, minimum_y, maximum_y = _center_bounds(width, height, patch_size)
    minimum_distance = max(1.0, min(float(patch_size), 0.60 * (width * height / count) ** 0.5))
    minimum_distance_squared = minimum_distance * minimum_distance
    cell_size = minimum_distance / 2**0.5
    for placement_attempt in range(32):
        grid: dict[tuple[int, int], list[tuple[int, int]]] = {}
        points: list[tuple[int, int]] = []
        random = Random(seed + placement_attempt)
        for _ in range(count * 2_000):
            if len(points) == count:
                return points

            center_x = random.randrange(minimum_x, maximum_x + 1)
            center_y = random.randrange(minimum_y, maximum_y + 1)
            cell = (int(center_x // cell_size), int(center_y // cell_size))
            is_separated = True
            for neighbor_x in range(cell[0] - 2, cell[0] + 3):
                for neighbor_y in range(cell[1] - 2, cell[1] + 3):
                    for existing_x, existing_y in grid.get((neighbor_x, neighbor_y), ()):
                        if (center_x - existing_x) ** 2 + (center_y - existing_y) ** 2 < minimum_distance_squared:
                            is_separated = False
                            break
                    if not is_separated:
                        break
                if not is_separated:
                    break
            if is_separated:
                point = (center_x, center_y)
                points.append(point)
                grid.setdefault(cell, []).append(point)

    raise RuntimeError(
        f"Could not place {count} Poisson-disk centers in {width}x{height}; "
        "reduce patches_per_image or patch_size."
    )


class DatasetPreprocessor:
    """Builds scene records and all patch jobs before pipeline workers start."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        self._patch_coordinates: np.ndarray | None = None
        self._frame_rows: dict[int, int] = {}
        self._next_patch_indices: np.ndarray | None = None
        self._scenes_by_id: dict[int, SceneRecord] = {}
        self._fallback_random = Random(config.seed)

    def index_scenes(self, strict: bool = True) -> list[SceneRecord]:
        """Discover complete scenes, optionally skipping incomplete directories."""
        data_directory = self._config.dataset_root / "data"
        if not data_directory.is_dir():
            raise FileNotFoundError(f"Dataset data directory does not exist: {data_directory}")

        scene_directories = sorted(path for path in data_directory.iterdir() if path.is_dir())
        invalid_scenes: list[str] = []
        scene_records: list[SceneRecord] = []

        for scene_id, scene_directory in enumerate(scene_directories):
            ground_truth_path = scene_directory / "GT.exr"
            metadata_path = scene_directory / "metadata.json"
            noisy_paths = tuple(sorted(scene_directory.glob("noisy_spp_*.exr")))
            missing = [
                name
                for name, exists in (
                    ("GT.exr", ground_truth_path.is_file()),
                    ("metadata.json", metadata_path.is_file()),
                    ("four noisy_spp_*.exr variants", len(noisy_paths) == 4),
                )
                if not exists
            ]
            if missing:
                invalid_scenes.append(f"{scene_directory.name}: missing {', '.join(missing)}")
                continue

            width, height = self._read_resolution(metadata_path)
            scene_records.append(
                SceneRecord(
                    scene_id=scene_id,
                    directory=scene_directory,
                    ground_truth_path=ground_truth_path,
                    metadata_path=metadata_path,
                    noisy_paths=noisy_paths,
                    width=width,
                    height=height,
                )
            )

        if invalid_scenes and strict:
            details = "\n".join(invalid_scenes)
            raise ValueError(f"Invalid dataset scenes:\n{details}")
        return scene_records

    @staticmethod
    def _read_resolution(metadata_path: Path) -> tuple[int, int]:
        """Read render dimensions from the required scene metadata file."""
        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        settings = metadata["applied_settings"]
        return int(settings["render.resolution_x"]), int(settings["render.resolution_y"])

    def build_patch_plan(self, scenes: Iterable[SceneRecord]) -> list[PatchJob]:
        """Generate seeded, non-sequential Poisson-disk coordinates per scene."""
        indexed_scenes = tuple(scenes)
        if not indexed_scenes:
            raise ValueError("Cannot build a patch plan without scenes")

        self._patch_coordinates = np.zeros(
            (len(indexed_scenes), self._config.patches_per_image), dtype=PATCH_COORDINATE_DTYPE
        )
        self._frame_rows = {}
        self._scenes_by_id = {}
        self._next_patch_indices = np.zeros(len(indexed_scenes), dtype=np.int32)
        jobs: list[PatchJob] = []

        for row, scene in enumerate(indexed_scenes):
            self._frame_rows[scene.scene_id] = row
            self._scenes_by_id[scene.scene_id] = scene
            points = poisson_disk_points(
                scene.width,
                scene.height,
                self._config.patch_size,
                self._config.patches_per_image,
                self._config.seed + scene.scene_id,
            )
            for patch_index, (center_x, center_y) in enumerate(points):
                self._patch_coordinates[row, patch_index] = (center_x, center_y, _PLANNED_STATE)
                jobs.append(
                    PatchJob(
                        patch_id=row * self._config.patches_per_image + patch_index,
                        scene_id=scene.scene_id,
                        center_x=center_x,
                        center_y=center_y,
                        state=PatchState.PLANNED,
                    )
                )
        return jobs

    def get_patch_coords(self, frame_id: int) -> tuple[int, int]:
        """Consume a planned center for one frame, or return an in-bounds random center."""
        if self._patch_coordinates is None or self._next_patch_indices is None:
            raise RuntimeError("Call build_patch_plan() before requesting patch coordinates")
        try:
            row = self._frame_rows[frame_id]
            scene = self._scenes_by_id[frame_id]
        except KeyError as error:
            raise KeyError(f"Unknown frame_id: {frame_id}") from error

        patch_index = int(self._next_patch_indices[row])
        if patch_index < self._config.patches_per_image:
            entry = self._patch_coordinates[row, patch_index]
            self._patch_coordinates[row, patch_index]["state"] = _CONSUMED_STATE
            self._next_patch_indices[row] += 1
            return int(entry["center_x"]), int(entry["center_y"])
        return self._random_in_bounds_center(scene)

    def getPatchCoords(self, frame_id: int) -> tuple[int, int]:
        """Compatibility alias for the training pipeline's requested API name."""
        return self.get_patch_coords(frame_id)

    @property
    def patch_coordinates(self) -> np.ndarray:
        """Return the global per-frame coordinate and state table."""
        if self._patch_coordinates is None:
            raise RuntimeError("Call build_patch_plan() before accessing patch coordinates")
        return self._patch_coordinates

    def _random_in_bounds_center(self, scene: SceneRecord) -> tuple[int, int]:
        """Return a random fallback center whose complete crop remains inside the frame."""
        minimum_x, maximum_x, minimum_y, maximum_y = _center_bounds(
            scene.width, scene.height, self._config.patch_size
        )
        return (
            self._fallback_random.randrange(minimum_x, maximum_x + 1),
            self._fallback_random.randrange(minimum_y, maximum_y + 1),
        )


def _center_bounds(width: int, height: int, patch_size: int) -> tuple[int, int, int, int]:
    """Return inclusive center limits whose derived square crop is in-bounds."""
    minimum_x = patch_size // 2
    minimum_y = patch_size // 2
    maximum_x = width - (patch_size - minimum_x)
    maximum_y = height - (patch_size - minimum_y)
    return minimum_x, maximum_x, minimum_y, maximum_y

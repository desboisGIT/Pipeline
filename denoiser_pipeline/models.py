"""Shared records and explicit lifecycle states used across pipeline stages."""

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


class PatchState(Enum):
    """Lifecycle states for a preplanned patch job."""

    PLANNED = auto()
    WAITING_FOR_IMAGE = auto()
    EXTRACTED = auto()
    VALIDATED = auto()
    READY = auto()
    CONSUMED = auto()
    EXPIRED = auto()
    REJECTED = auto()


@dataclass(frozen=True, slots=True)
class SceneRecord:
    """Disk locations for one aligned GT and noisy-render scene."""

    scene_id: int
    directory: Path
    ground_truth_path: Path
    metadata_path: Path
    noisy_paths: tuple[Path, ...]
    width: int
    height: int


@dataclass(slots=True)
class PatchJob:
    """One precomputed crop request and its runtime lifecycle state."""

    patch_id: int
    scene_id: int
    center_x: int
    center_y: int
    state: PatchState = PatchState.PLANNED

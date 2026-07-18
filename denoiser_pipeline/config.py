"""Central configuration for capacities, worker counts, and dataset paths."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Values that control throughput without changing pipeline code."""

    dataset_root: Path = Path(r"X:\dataset\paid")
    patch_size: int = 128
    patches_per_image: int = 120
    image_buffer_capacity: int = 34
    patch_buffer_capacity: int = 4096
    image_loader_workers: int = 2
    patch_extractor_workers: int = 4
    postprocessor_workers: int = 4
    seed: int = 0
    enable_90_degree_rotations: bool = True
    enable_horizontal_flip: bool = True
    enable_vertical_flip: bool = True
    plain_color_std_threshold: float = 1e-4
    rgb_scale: float = 1.0
    rgb_mean: float = 0.15857997290701029
    rgb_std: float = 0.3196181753512789
    albedo_scale: float = 1.0
    albedo_mean: float = 0.25769234939152347
    albedo_std: float = 0.2379018090162184
    depth_scale: float = 1.0
    depth_mean: float = 1.8944167629160678
    depth_std: float = 0.9531672444977699

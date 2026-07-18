"""Circular RAM buffer for decoded, aligned scene images and auxiliary data."""

from collections import deque
from random import Random
from threading import RLock
from typing import Any

from .models import SceneRecord


class ImageBuffer:
    """Owns scene residency, slot reuse, and image-eviction notifications."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Image buffer capacity must be greater than zero")
        self._capacity = capacity
        self._slots: dict[int, Any] = {}
        self._insertion_order: deque[int] = deque()
        self._lock = RLock()

    def put(self, scene: SceneRecord, decoded_images: Any) -> None:
        """Insert a decoded scene, evicting one old slot when necessary."""
        with self._lock:
            if scene.scene_id in self._slots:
                self._insertion_order.remove(scene.scene_id)
            elif len(self._slots) == self._capacity:
                evicted_scene_id = self._insertion_order.popleft()
                del self._slots[evicted_scene_id]
            self._slots[scene.scene_id] = decoded_images
            self._insertion_order.append(scene.scene_id)

    def get(self, scene_id: int) -> Any | None:
        """Return a resident decoded scene or None when it has been evicted."""
        with self._lock:
            return self._slots.get(scene_id)

    def get_random(self, random: Random) -> Any | None:
        """Return one uniformly selected resident scene, or None when the pool is empty."""
        with self._lock:
            if not self._insertion_order:
                return None
            scene_id = random.choice(tuple(self._insertion_order))
            return self._slots[scene_id]

    @property
    def resident_scene_ids(self) -> tuple[int, ...]:
        """Return the scene ids currently available for patch extraction."""
        with self._lock:
            return tuple(self._insertion_order)

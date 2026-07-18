"""Bounded concurrent runtime that feeds finalized patches to a training consumer."""

from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Sequence

from .config import PipelineConfig
from .image_buffer import ImageBuffer
from .image_loader import ImageLoader
from .models import SceneRecord
from .patch_buffer import PatchBuffer
from .patch_extractor import ExtractedPatch, PatchExtractor
from .postprocessing import PatchPostProcessor, ReadyPatch
from .preprocessing import DatasetPreprocessor
from .provider import TrainingPatchProvider


@dataclass(slots=True)
class RuntimeMetrics:
    """Thread-safe snapshot values for pipeline production and rejection counts."""

    loaded_scenes: int = 0
    extracted_patches: int = 0
    ready_patches: int = 0
    rejected_patches: int = 0
    rotation_requests: int = 0


class TrainingPipelineRuntime:
    """Continuously overlap scene loading with extraction and postprocessing."""

    def __init__(self, config: PipelineConfig, scenes: Sequence[SceneRecord], batch_size: int = 64) -> None:
        if not scenes:
            raise ValueError("TrainingPipelineRuntime requires at least one complete scene")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if len(scenes) < config.image_buffer_capacity:
            raise ValueError("Scene count must be at least image_buffer_capacity")
        if batch_size > config.patch_buffer_capacity:
            raise ValueError("batch_size cannot exceed patch_buffer_capacity")

        self._config = config
        self._scenes = tuple(scenes)
        self._batch_size = batch_size
        self._image_buffer = ImageBuffer(config.image_buffer_capacity)
        self._patch_buffer = PatchBuffer(config.patch_buffer_capacity)
        self._preprocessor = DatasetPreprocessor(config)
        self._preprocessor.build_patch_plan(self._scenes)
        self._image_loader = ImageLoader(self._image_buffer, self._scenes, seed=config.seed)
        self._extractor = PatchExtractor(
            image_buffer=self._image_buffer,
            patch_buffer=self._patch_buffer,
            preprocessor=self._preprocessor,
            patch_size=config.patch_size,
            seed=config.seed,
        )
        self._postprocessor = PatchPostProcessor(config, self._patch_buffer)
        self._provider = TrainingPatchProvider(self._patch_buffer)
        self._rotation_requests: Queue[None] = Queue()
        self._initial_pool_ready = Event()
        self._stop_requested = Event()
        self._metrics_lock = Lock()
        self._metrics = RuntimeMetrics()
        self._error_lock = Lock()
        self._worker_error: BaseException | None = None
        self._loader_thread: Thread | None = None
        self._producer_thread: Thread | None = None
        self._started = False

    @property
    def provider(self) -> TrainingPatchProvider:
        """Return the sole consumer API for finalized training samples."""
        return self._provider

    @property
    def metrics(self) -> RuntimeMetrics:
        """Return a stable copy of the current runtime metrics."""
        with self._metrics_lock:
            return RuntimeMetrics(
                loaded_scenes=self._metrics.loaded_scenes,
                extracted_patches=self._metrics.extracted_patches,
                ready_patches=self._metrics.ready_patches,
                rejected_patches=self._metrics.rejected_patches,
                rotation_requests=self._metrics.rotation_requests,
            )

    def start(self, startup_timeout_seconds: float = 120.0) -> None:
        """Preload the resident pool, then begin concurrent production."""
        if self._started:
            raise RuntimeError("Training pipeline runtime has already been started")
        self._started = True
        self._loader_thread = Thread(target=self._load_loop, name="image-loader", daemon=True)
        self._loader_thread.start()
        if not self._initial_pool_ready.wait(startup_timeout_seconds):
            self.stop()
            raise TimeoutError("Timed out while preloading the resident image pool")
        self.raise_if_failed()
        self._producer_thread = Thread(target=self._produce_loop, name="patch-producer", daemon=True)
        self._producer_thread.start()

    def stop(self) -> None:
        """Stop background workers and wait for their bounded loops to exit."""
        self._stop_requested.set()
        self._rotation_requests.put(None)
        for worker in (self._producer_thread, self._loader_thread):
            if worker is not None:
                worker.join(timeout=10.0)
        self._postprocessor.close()
        self.raise_if_failed()

    def get_patch(self) -> ReadyPatch | None:
        """Claim one finalized patch, raising any background runtime failure first."""
        self.raise_if_failed()
        return self._provider.get_patch()

    def raise_if_failed(self) -> None:
        """Reraise a loader or producer failure in the training consumer thread."""
        with self._error_lock:
            error = self._worker_error
        if error is not None:
            raise RuntimeError("Training pipeline worker failed") from error

    def _load_loop(self) -> None:
        """Own EXR decoding and rotate only while buffered ready patches cover its latency."""
        try:
            for _ in range(self._config.image_buffer_capacity):
                if self._stop_requested.is_set():
                    return
                self._image_loader.load_next()
                self._increment_metric("loaded_scenes")
            self._initial_pool_ready.set()
            while not self._stop_requested.is_set():
                try:
                    self._rotation_requests.get(timeout=0.1)
                except Empty:
                    continue
                if self._stop_requested.is_set():
                    return
                self._image_loader.load_next()
                self._increment_metric("loaded_scenes")
        except BaseException as error:
            self._record_worker_error(error)
        finally:
            self._initial_pool_ready.set()

    def _produce_loop(self) -> None:
        """Own patch-plan consumption and batched postprocessing for deterministic scheduling."""
        extracted_since_rotation = 0
        try:
            while not self._stop_requested.is_set():
                available_slots = self._patch_buffer.capacity - self._patch_buffer.pending_count
                if available_slots <= 0:
                    self._stop_requested.wait(0.001)
                    continue
                count = min(self._batch_size, available_slots)
                extracted_patches = [self._extract_patch() for _ in range(count)]
                ready_patches = self._postprocessor.process_many(extracted_patches)
                ready_count = sum(patch is not None for patch in ready_patches)
                self._increment_metric("extracted_patches", count)
                self._increment_metric("ready_patches", ready_count)
                self._increment_metric("rejected_patches", count - ready_count)
                extracted_since_rotation += count
                while extracted_since_rotation >= self._config.patches_per_image:
                    self._rotation_requests.put(None)
                    self._increment_metric("rotation_requests")
                    extracted_since_rotation -= self._config.patches_per_image
        except BaseException as error:
            self._record_worker_error(error)

    def _extract_patch(self) -> ExtractedPatch:
        """Extract one patch or fail explicitly if the resident pool was unexpectedly empty."""
        patch = self._extractor.extract_next()
        if patch is None:
            raise RuntimeError("Patch producer found an empty resident image pool")
        return patch

    def _increment_metric(self, name: str, amount: int = 1) -> None:
        """Update one metric without exposing mutable cross-thread state."""
        with self._metrics_lock:
            setattr(self._metrics, name, getattr(self._metrics, name) + amount)

    def _record_worker_error(self, error: BaseException) -> None:
        """Record the first worker failure and release startup waiters."""
        with self._error_lock:
            if self._worker_error is None:
                self._worker_error = error
        self._initial_pool_ready.set()
        self._stop_requested.set()

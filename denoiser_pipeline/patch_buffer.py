"""Circular patch buffer with synchronized job state and consumer expiration."""

from collections import OrderedDict
from threading import RLock
from typing import Any

from .models import PatchJob, PatchState


class PatchBuffer:
    """Stores extracted samples until the training consumer claims them."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Patch buffer capacity must be greater than zero")
        self._capacity = capacity
        self._slots: OrderedDict[int, tuple[PatchJob, Any]] = OrderedDict()
        self._lock = RLock()

    def put(self, job: PatchJob, patch_data: Any) -> None:
        """Store an extracted sample and make it eligible for postprocessing."""
        with self._lock:
            job_key = id(job)
            if job_key in self._slots:
                del self._slots[job_key]
            elif len(self._slots) == self._capacity:
                _, (evicted_job, _) = self._slots.popitem(last=False)
                evicted_job.state = PatchState.EXPIRED
            self._slots[job_key] = (job, patch_data)

    def replace(self, job: PatchJob, patch_data: Any) -> None:
        """Replace one queued payload while retaining its job and queue position."""
        with self._lock:
            job_key = id(job)
            if job_key in self._slots:
                self._slots[job_key] = (job, patch_data)
                return
        raise KeyError(f"Patch job {job.patch_id} is not queued")

    def discard(self, job: PatchJob) -> None:
        """Remove a terminal rejected or expired job without exposing it to consumers."""
        with self._lock:
            job_key = id(job)
            if job_key in self._slots:
                del self._slots[job_key]
                return
        raise KeyError(f"Patch job {job.patch_id} is not queued")

    def claim_ready(self) -> Any | None:
        """Atomically return one ready sample and mark its job consumed."""
        with self._lock:
            for job_key, (job, patch_data) in self._slots.items():
                if job.state is PatchState.READY:
                    del self._slots[job_key]
                    job.state = PatchState.CONSUMED
                    return patch_data
        return None

    def expire_scene(self, scene_id: int) -> None:
        """Expire queued samples whose backing image scene was evicted."""
        with self._lock:
            for job_key, (job, _) in tuple(self._slots.items()):
                if job.scene_id == scene_id:
                    job.state = PatchState.EXPIRED
                    del self._slots[job_key]

    @property
    def pending_count(self) -> int:
        """Return the number of extracted or postprocessing patches retained."""
        with self._lock:
            return len(self._slots)

    @property
    def capacity(self) -> int:
        """Return the bounded number of raw or ready payloads the queue can retain."""
        return self._capacity

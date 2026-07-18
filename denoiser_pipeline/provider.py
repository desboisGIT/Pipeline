"""Training-loop consumer interface for obtaining only finalized patch samples."""

from .postprocessing import ReadyPatch

from .patch_buffer import PatchBuffer


class TrainingPatchProvider:
    """Exposes the consumer API while preserving patch single-use semantics."""

    def __init__(self, patch_buffer: PatchBuffer) -> None:
        self._patch_buffer = patch_buffer

    def get_patch(self) -> ReadyPatch | None:
        """Return a ready patch, atomically marking its job as consumed."""
        patch = self._patch_buffer.claim_ready()
        if patch is not None and not isinstance(patch, ReadyPatch):
            raise TypeError("Patch buffer returned a payload that was not postprocessed")
        return patch

# Denoiser Training Pipeline

This package will provide a high-throughput, producer-consumer pipeline for
extracting 128x128 denoising patches from the EXR dataset at `X:\dataset\paid`.

## Layout

| File | Responsibility |
| --- | --- |
| `pipeline.py` | Future command-line entry point and composition root. |
| `denoiser_pipeline/config.py` | Tunable paths, patch dimensions, buffer capacities, and worker counts. |
| `denoiser_pipeline/models.py` | Shared immutable identifiers, patch jobs, scene records, and lifecycle states. |
| `denoiser_pipeline/preprocessing.py` | Dataset indexing and seeded Poisson-disk patch-plan generation. |
| `denoiser_pipeline/image_buffer.py` | Circular in-RAM storage and eviction rules for decoded scene data. |
| `denoiser_pipeline/image_loader.py` | Producer interface for loading GT and noisy EXRs into the image buffer. |
| `denoiser_pipeline/patch_buffer.py` | Circular storage and state transitions for extracted training patches. |
| `denoiser_pipeline/patch_extractor.py` | Worker interface that crops aligned patches using precomputed centers. |
| `denoiser_pipeline/postprocessing.py` | Validation, geometric augmentation, and normalization interfaces. |
| `denoiser_pipeline/provider.py` | Consumer-facing `get_patch()` interface for the training loop. |
| `denoiser_pipeline/runtime.py` | Concurrent loader/producer runtime that continuously feeds the provider. |

## Data Flow

`preprocessing -> image loader -> image buffer -> patch extractor -> patch buffer -> validation -> augmentation -> normalization -> training provider`

Patch centers are generated once per image from a seeded Poisson-disk plan. A
patch job carries its own state from `PLANNED` through `READY` to `CONSUMED` or
`EXPIRED`; it is never sampled sequentially at training time.

## Production-Path Simulation

Run the real-data provider feed simulation with:

```powershell
& '.\.venv\Scripts\python.exe' validation\simulate_training.py --steps 4096 --batch-size 64 --image-pool-size 4 --scene-count 8
```

The simulation preloads a resident image pool, rotates real EXR scenes in a
loader thread, runs extraction and batched postprocessing in a producer thread,
and claims finalized `ReadyPatch` groups only through `TrainingPatchProvider`.
It uses a zero-copy fake trainer so the reported rate measures pipeline feed,
not CPU model work.

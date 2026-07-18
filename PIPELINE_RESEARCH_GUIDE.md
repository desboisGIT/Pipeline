# Denoiser Training Data Pipeline: Research Guide

## Purpose

This document describes the implemented data pipeline used to prepare training
examples for an auxiliary-buffer image denoiser. It is written for researchers
who need to understand the provenance, transformations, randomness, throughput,
and validation evidence behind a tensor delivered to a training loop.

The pipeline is designed around real Blender/OpenEXR render data. A single
training example contains one randomly selected low-sample-count render, the
matching clean render target, and aligned denoising auxiliary buffers. The
system is deliberately explicit about data ownership and lifecycle states so
that scene rotation, asynchronous loading, and postprocessing cannot silently
change the relationship between these tensors.

The central question the implementation answers is:

> Given an aligned GT EXR and four aligned noisy EXRs from one scene, can we
> deliver a normalized, spatially aligned, numerically auditable sample to a
> training consumer at high throughput?

The current answer is yes, subject to the source dataset itself being valid.
The pipeline has been tested at more than 800 finalized patches per second at
the provider boundary while loading and rotating real scenes.

---

## Training Sample Contract

The public unit delivered by `TrainingPatchProvider.get_patch()` is a
`ReadyPatch`. It is not a bag of all source EXRs. It is one complete training
example with a single noisy input choice.

| Field | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `low_spp` | `(H, W, 3)` | `float32` | One selected normalized noisy Combined RGB input. |
| `ground_truth` | `(H, W, 3)` | `float32` | Normalized clean Combined RGB target. |
| `auxiliary_buffers` | named arrays | `float32` | Normalized GT-only denoising features. |
| `noisy_variant_index` | scalar | `int` | Index of the selected noisy render among the four source variants. |
| `transform` | record | metadata | Shared rotation and flip applied to all aligned source arrays. |
| `job` | record | metadata | Scene ID, patch ID, crop center, and lifecycle state. |

The current auxiliary mapping contains the original layer-prefixed names, for
example `ViewLayer.Denoising Albedo` or `RenderLayer.Denoising Albedo`:

- Denoising Albedo, three channels;
- Denoising Normal X, Y, and Z, one channel each;
- Denoising Depth Z, one channel;
- Denoising Depth Z Valid, one channel.

The Combined alpha channel is retained internally while decoding but is not
passed to the training sample. The model receives RGB only. This is deliberate:
alpha is not part of the denoising radiance input or target contract.

---

## Source Dataset Contract

Each complete scene directory contains:

```text
<scene>/
  GT.exr
  metadata.json
  noisy_spp_*.exr   # exactly four files
```

`metadata.json` provides `render.resolution_x` and `render.resolution_y`.
The indexer checks that all required files exist and records a `SceneRecord`
with the disk paths, image dimensions, and a stable scene ID.

### Strict and non-strict indexing

`DatasetPreprocessor.index_scenes()` is strict by default. It raises when any
scene directory is incomplete, which is appropriate for an integrity gate.

The concurrent simulation and analysis tools use `strict=False`. That mode
skips incomplete directories and returns only complete scene records. This is
necessary because the inspected dataset contains known incomplete scenes. It
does not manufacture missing data and does not treat an incomplete scene as
trainable.

### EXR structure

GT EXRs are multipart OpenEXRs. They must be read using the modern
`OpenEXR.File` API. The legacy `OpenEXR.InputFile` API reads only the first
part and can silently hide the auxiliary passes.

Observed GT pass structure is semantically consistent across scenes, although
the Blender render-layer prefix varies:

| Semantic pass | Typical storage |
| --- | --- |
| `*.Combined` | `(H, W, 4)`, `float16` RGBA |
| `*.Denoising Albedo` | `(H, W, 3)`, `float16` RGB |
| `*.Denoising Normal.X/.Y/.Z` | three `(H, W)`, `float32` arrays |
| `*.Denoising Depth.Z` | `(H, W)`, `float32` array |

Both `ViewLayer.*` and `RenderLayer.*` prefixes occur in the dataset. Runtime
normalization detects semantic names by substring, while validation tools use
strict suffix matching so that a required pass cannot disappear unnoticed.

Each noisy EXR contains an aligned `*.Combined` array. The pipeline retains
native precision in the image pool:

- Combined and albedo remain `float16`;
- normal and depth remain `float32`;
- conversion to `float32` occurs after patch extraction, immediately before
  normalization.

This limits resident-pool memory use without reducing precision below the
source EXR representation.

---

## Architecture

The data path is:

```text
complete scene index
    -> seeded scene-load schedule
    -> ImageBuffer resident pool
    -> random resident-scene selection
    -> scheduled crop extraction
    -> PatchBuffer
    -> validation / augmentation / normalization
    -> ReadyPatch
    -> TrainingPatchProvider
    -> model training loop
```

At runtime, `TrainingPipelineRuntime` owns two long-lived background workers:

```mermaid
flowchart LR
    L[Loader thread] --> I[ImageBuffer]
    I --> P[Producer thread]
    P --> Q[PatchBuffer]
    Q --> C[TrainingPatchProvider]
    C --> T[Training loop]
    P --> R[Persistent postprocessor worker pool]
    R --> Q
```

The loader thread decodes scene EXRs and rotates resident images. The producer
thread is the single owner of patch-plan consumption; it extracts batches and
submits the expensive normalization work to persistent postprocessor workers.
The training loop is the only consumer of `ReadyPatch` objects.

This ownership split matters for correctness:

- scene coordinate state is not concurrently mutated by multiple extractors;
- seeded transform and SPP selection order is decided before postprocessor
  workers run;
- raw patch data is replaced atomically by ready data in the bounded buffer;
- a consumer cannot claim a raw or rejected patch as a ready training sample;
- background failures are propagated to the consumer thread rather than being
  silently lost in a daemon worker.

---

## Module Responsibilities

### `denoiser_pipeline/config.py`

`PipelineConfig` is the central immutable tuning record. It contains dataset
location, patch dimensions, buffer capacities, worker counts, random seed,
augmentation switches, validation threshold, and frozen normalization values.

Important current defaults:

| Setting | Value |
| --- | ---: |
| Patch size | `128` |
| Poisson centers per image | `120` |
| Image-pool capacity | `34` |
| Patch-buffer capacity | `4096` |
| Postprocessor workers | `4` |
| Seed | `0` |
| Plain-color RGB standard deviation threshold | `1e-4` |

### `denoiser_pipeline/models.py`

Defines the explicit records and patch lifecycle state machine.

```text
PLANNED
  -> EXTRACTED
  -> READY
  -> CONSUMED
```

Terminal alternatives are `REJECTED` and `EXPIRED`. A job carries its scene
ID and crop center throughout the pipeline, which makes source provenance
available for an exported patch or audit failure.

### `denoiser_pipeline/preprocessing.py`

Indexes complete scenes, reads resolution metadata, precomputes patch centers,
and owns per-scene coordinate consumption.

It stores a compact table containing `center_x`, `center_y`, and plan state for
each frame and planned crop. It also supplies an in-bounds random fallback
center after a frame's planned schedule is exhausted.

### `denoiser_pipeline/image_loader.py`

Decodes all GT parts and four noisy EXRs into owned NumPy arrays. It verifies
that every decoded channel has the scene's expected spatial dimensions. The
scene order is shuffled once by the configured seed and then cycled.

### `denoiser_pipeline/image_buffer.py`

A locked circular resident-scene pool. It provides uniform random access to a
currently resident scene for extraction and evicts the oldest resident scene
when capacity is exceeded.

### `denoiser_pipeline/patch_extractor.py`

Selects one resident scene uniformly from the current pool, gets a scheduled
or fallback crop center, bounds-checks the crop, and copies every GT and noisy
channel using the same `(y, x)` crop. The copy is intentional: an extracted
patch remains valid if the source scene is later evicted from the image pool.

### `denoiser_pipeline/patch_buffer.py`

A locked, bounded, insertion-ordered patch queue. Raw extracted payloads are
placed into the queue, then atomically replaced in place with `ReadyPatch`
payloads. It uses an identity-keyed ordered mapping, so replacement and
rejection discard are constant-time even when the queue is large.

A rejected patch is removed immediately. This prevents a sustained stream of
flat-color rejects from occupying the bounded queue and reducing training
throughput.

### `denoiser_pipeline/postprocessing.py`

Implements validation, augmentation, one-of-four noisy SPP selection,
normalization, and the `ReadyPatch` contract. It owns a persistent
`ThreadPoolExecutor` for batch processing; the executor is reused across
batches and closed when the runtime stops.

### `denoiser_pipeline/provider.py`

The consumer-facing boundary. `TrainingPatchProvider.get_patch()` only claims
an object whose job is `READY`, marks the job `CONSUMED`, and returns the
finalized `ReadyPatch`.

### `denoiser_pipeline/runtime.py`

Composes the other modules into a bounded concurrent runtime. It preloads the
resident pool, processes patch batches continuously, requests scene rotations
every configured patch budget, tracks metrics, and reports worker errors to
the training consumer.

---

## Patch Coordinates and Spatial Sampling

### Poisson-disk schedule

Before runtime begins, each scene receives `patches_per_image` seeded centers.
For the default `1024 x 1024` image and `128 x 128` crop size, the schedule
contains 120 centers.

Centers are generated by seeded dart throwing. A grid accelerates nearest
neighbor checks. The minimum separation is derived from image area and desired
patch density:

$$
 d_{\min} = \max\left(1, \min\left(p, 0.60\sqrt{\frac{WH}{N}}\right)\right),
$$

where $p$ is patch size, $W,H$ are image dimensions, and $N$ is planned patch
count. This spreads early patch centers over the frame while allowing the
overlap required by the requested density.

Patch centers are always constrained so that the entire square crop lies
inside the source frame. Odd crop sizes are also tested for in-bounds behavior.

### Coordinate consumption and fallback

The plan is consumed per scene. The first 120 requests use the precomputed
centers. Requests after the plan is exhausted use seeded uniform in-bounds
fallback centers.

The plan is not a raster scan. Dart throwing produces a spatially scattered
sequence; resident-scene selection interleaves different scenes during actual
training. Fallback centers introduce additional spatial randomness but do not
have the same minimum-distance guarantee as the Poisson plan.

---

## Randomization Strategy

The pipeline uses Python's `random.Random`, not NumPy's RNG, for scheduling
and augmentation. This avoids a prior environment issue with the NumPy random
DLL while retaining deterministic seeds where scheduling order is controlled.

There are four independent forms of variation.

### 1. Resident scene selection

`PatchExtractor` draws one scene uniformly from the current `ImageBuffer`
resident IDs. This is local uniform randomness: every currently resident scene
has equal selection probability. It is not a global round-robin schedule over
all scenes because the resident pool changes as the loader rotates scenes.

### 2. Crop center selection

For each selected scene, early requests use the deterministic Poisson plan.
After the plan is exhausted, fallback centers are uniformly sampled from the
valid crop-center bounds.

### 3. Noisy SPP selection

A `ReadyPatch` uses exactly one of the four noisy Combined source arrays. The
postprocessor samples a uniform integer in `[0, 4)` and records it as
`noisy_variant_index`. All four are not passed to the model at once; doing so
would multiply CPU work and change the intended training distribution.

### 4. Geometric augmentation

One transform is sampled and applied identically to the selected noisy input,
clean target, and every auxiliary tensor:

- rotation by $0$, $90$, $180$, or $270$ degrees;
- optional horizontal flip;
- optional vertical flip.

There are $4 \times 2 \times 2 = 16$ possible transforms when all switches
are enabled. These operations preserve pixel correspondence. Because the
normal buffer components remain in the same coordinate frame under image-plane
rotation and reflection in this dataset contract, the implementation performs
spatial transformation only; it does not permute or negate normal channels.

### Seeded behavior and concurrency

The component RNGs are seeded through `PipelineConfig.seed`. The postprocessor
preselects transforms and SPP indices serially before dispatching worker
threads, so worker completion order cannot alter those choices within a batch.

The full rotating runtime is not bit-for-bit reproducible across independent
runs: scene loader timing can change which images are resident at a particular
extraction instant. This is intentional production diversity. A benchmark
requiring exact replay should use a serialized loader schedule or record the
emitted `ReadyPatch` provenance.

---

## Observed Randomness Experiment

`validation/analyze_randomness.py` consumed 4,096 real `ReadyPatch` samples
from the concurrent runtime with an 8-scene catalog and 4-scene pool.

### SPP selection

| Variant index | Observed count | Uniform expectation |
| --- | ---: | ---: |
| 0 | 1,069 | 1,024 |
| 1 | 960 | 1,024 |
| 2 | 1,046 | 1,024 |
| 3 | 1,021 | 1,024 |

For a uniform four-way choice,

$$
\sigma = \sqrt{4096(0.25)(0.75)} \approx 27.7.
$$

The largest observed deviation was 64, about $2.3\sigma$. The corresponding
chi-square statistic was approximately $6.46$ with three degrees of freedom,
which is compatible with ordinary finite-sample variation.

### Transform selection

All 16 transform combinations occurred. The expectation was 256 samples per
combination; observed counts ranged from 215 to 286. The transform chi-square
statistic was approximately $18.8$ with 15 degrees of freedom, again
consistent with uniform sampling.

### Source and coordinate diversity

The eight source scenes contributed 457 to 609 samples. This is expected under
random selection from a rotating resident pool and is not evidence of a channel
or coordinate corruption.

There were 4,090 unique `(scene_id, center_x, center_y)` pairs out of 4,096,
or 99.85% unique positions. The six repeated pairs are plausible fallback
sampling collisions after planned schedules were exhausted.

Run the same measurement with:

```powershell
& '.\.venv\Scripts\python.exe' validation\analyze_randomness.py --samples 4096 --batch-size 64 --image-pool-size 4 --scene-count 8
```

---

## Validation and Rejection

The postprocessor rejects a candidate when the clean Combined RGB standard
deviation is not greater than `plain_color_std_threshold`, currently `1e-4`.
This removes patches with effectively no clean color variation. Rejections are
counted by `TrainingPipelineRuntime` and immediately discarded from the queue.
The producer continues generating candidates until the training consumer has
ready samples.

Depth is handled differently from a rejected sample. Invalid depth is expected
in backgrounds, transparent geometry, or missing-depth regions. The depth
transform creates a binary validity channel rather than rejecting the entire
patch.

---

## Numeric Representation and Normalization

All training tensors are `float32`. The source pool remains at EXR-native
precision until postprocessing.

### Clean and noisy RGB

Combined RGB is scene-linear HDR radiance, not display-referred sRGB. It is
not clamped to `[0, 1]`, tone-mapped, or gamma corrected. Negative values are
clamped only at the lower bound before the log transform:

$$
 x' = \frac{\log(1 + \max(x,0)/s) - \mu}{\sigma}.
$$

The same transformation is used for clean target RGB and the selected noisy
RGB input.

### Albedo

Albedo receives the same HDR-safe transform, but with separate statistics.
The data contains values above one, so it is not clipped to a nominal color
range.

### Normals

The three denoising normal component planes are stacked conceptually as a
vector and renormalized:

$$
\mathbf{n}' = \frac{\mathbf{n}}{\max(\|\mathbf{n}\|_2, 10^{-6})}.
$$

Zero-length vectors remain zero. No mean/std transform is applied after this
renormalization because normal orientation is meaningful.

### Depth

Depth validity is defined as:

$$
 v = \operatorname{isfinite}(d) \wedge (d > 0).
$$

Valid values use a log transform and global normalization. Invalid values use
zero before global normalization; the validity tensor allows the model to
distinguish that fallback representation from genuine valid depth.

### Frozen statistics

`normalization_stats.json` was estimated from 256 seeded-random complete
scenes and 8,192 sampled pixels per scene. RGB statistics include clean
Combined plus all four noisy variants.

| Buffer after log transform | Scale | Mean | Std | Value count |
| --- | ---: | ---: | ---: | ---: |
| Clean/noisy RGB | 1.0 | 0.1585799729 | 0.3196181754 | 31,457,280 |
| Albedo | 1.0 | 0.2576923494 | 0.2379018090 | 6,291,456 |
| Valid depth | 1.0 | 1.8944167629 | 0.9531672445 | 2,012,714 |

The statistics sampling observed 84,438 invalid depth source values. They are
excluded from depth moments and represented through the depth-validity feature.
The values above are the active `PipelineConfig` defaults.

Recompute the report with:

```powershell
& '.\.venv\Scripts\python.exe' validation\compute_normalization_stats.py --scene-count 256 --pixels-per-scene 8192
```

---

## Data Integrity Evidence

No finite set of tests can prove an external dataset is semantically correct.
The following evidence establishes that, assuming the source EXRs are valid,
the pipeline does not alter their meaning unexpectedly on audited paths.

### Unit tests

The current suite includes tests for:

- strict complete-scene indexing and clear incomplete-scene reporting;
- seeded Poisson planning, point separation, and crop bounds;
- fallback crop bounds and odd patch sizes;
- cyclic seeded loader scheduling;
- native `float16`/`float32` decoding behavior;
- spatially aligned extraction across GT, noisy, and auxiliary arrays;
- augmentation alignment;
- plain-patch rejection;
- ReadyPatch replacement and provider consumption;
- EXR write/read round-trip mean squared error.

### EXR utility validation

`denoiser_pipeline.utility` writes half-float EXRs and reads them back with
conventional RGB(A) ordering. The utility test checks a low round-trip MSE and
rejects incompatible shapes. Visual exports in `validation/export_patches.py`
write raw GT Combined, all four noisy SPP Combined images, plus GT albedo,
normal, and depth crops together with source provenance JSON.

### Randomness audit

The runtime sampling experiment described earlier verifies that all SPP and
transform choices occur at expected rates and that nearly all sampled source
coordinates are unique over a 4,096-sample trace.

### Fixed-patch numerical oracle

`validation/audit_numerics.py` is the strongest pipeline-specific integrity
check. It runs the actual loader, extractor, buffer, and postprocessor, then
independently recomputes every ready tensor from raw extracted arrays.

The completed audit used:

- two real scenes with different render-layer prefixes;
- three fixed crop centers per scene;
- all four noisy SPP variants per crop;
- frozen production statistics;
- augmentation disabled to make raw-to-ready reference comparison direct.

That produces 24 end-to-end cases. Every audited RGB, low-SPP, albedo, normal,
depth, and depth-validity output matched the independent reference with maximum
absolute error `0.0`. All published tensors were finite. The maximum normal
unit-length residual was $1.19\times10^{-7}$, consistent with `float32`
rounding.

The generated audit report is `validation/numerical_audit.json`.

Re-run it with:

```powershell
& '.\.venv\Scripts\python.exe' validation\audit_numerics.py --stats normalization_stats.json
```

---

## Throughput and Runtime Behavior

The pipeline was measured with real EXR data, not synthetic NumPy arrays.

| Measurement | Observed result |
| --- | ---: |
| Scene decode in direct loader benchmark | about 28 scenes/s |
| Patch extraction from resident data | about 3,500 patches/s |
| Isolated extraction-to-ready processing | about 1,331 patches/s |
| Concurrent provider feed with active scene rotation | 912.46 patches/s |

The provider-feed figure was measured over 4,096 consumer-claimed ready
patches. The runtime loaded 38 real scenes during that run, so the result
includes active scene rotation rather than only a preloaded resident pool.

The throughput improvements that made the target possible were architectural,
not a change in numerical semantics:

- selected only one noisy variant before augmentation and normalization;
- retained a persistent postprocessor worker pool across batches;
- made patch replacement and discard constant-time in the bounded buffer;
- overlapped EXR loading with extraction, postprocessing, and provider
  consumption;
- removed rejected terminal jobs immediately.

The fake training simulation performs zero-copy readiness checks and a minimal
numeric update. It measures feed behavior, not the cost of a real GPU model.
Real training throughput will also depend on batch collation, host-to-device
transfer, model architecture, loss functions, and optimizer cost.

Run the production-shaped simulation with:

```powershell
& '.\.venv\Scripts\python.exe' validation\simulate_training.py --steps 4096 --batch-size 64 --image-pool-size 4 --scene-count 8
```

---

## Operational Guidance for a First Training Run

The pipeline is ready for a small model integration run. A prudent sequence is:

1. Split train and validation data at the scene level, never at the patch
   level, to avoid render-level leakage.
2. Build the framework adapter so it preserves the `ReadyPatch` field meaning
   and channel order.
3. Run an overfit experiment on 16 to 64 fixed ready patches. The model should
   strongly reduce training loss and visibly reproduce GT RGB. This exposes
   architectural or loss mistakes quickly.
4. Run a short pilot with real streaming data and monitor loss, gradients,
   value ranges, GPU utilization, and sample provenance.
5. Inspect predicted RGB images as well as any conditioning-channel handling.
6. Only then allocate a long training budget.

The outstanding uncertainty is model-level behavior, not the audited data
conversion path. The pipeline does not establish that a chosen network or
loss will learn the desired denoising function; it establishes the numerical
and provenance contract of what that model receives.

---

## Known Limits and Assumptions

- The pipeline assumes source GT/noisy EXRs are aligned and semantically valid.
  It validates file presence, shape, and audited numerical transformations; it
  cannot infer whether a renderer produced physically correct labels.
- The global statistics are a substantial seeded sample, not an exhaustive
  dataset scan. Recompute them if the dataset composition changes materially.
- Concurrent runtime scheduling intentionally introduces slight run-to-run
  scene-order differences despite seeded component RNGs.
- The postprocessor rejects flat clean-RGB patches but does not use a full
  source-array finite scan on every runtime patch; that would reduce the
  throughput budget. The numerical audit asserts finite outputs on its real
  samples, and depth invalidity is represented explicitly.
- The fallback coordinate path is uniformly random and bounded but is not
  Poisson-separated. Increase `patches_per_image` or introduce a larger cyclic
  plan if strict separation after the first 120 patches per scene is required.
- The current package exposes the runtime and provider; an application-specific
  framework adapter and model training code remain outside this repository.

---

## Reproducibility Checklist

For a fresh environment or changed dataset revision:

```powershell
# Validate package behavior.
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v

# Re-estimate statistics if data changed.
& '.\.venv\Scripts\python.exe' validation\compute_normalization_stats.py --scene-count 256 --pixels-per-scene 8192

# Confirm raw-to-ready numerical equality.
& '.\.venv\Scripts\python.exe' validation\audit_numerics.py --stats normalization_stats.json

# Inspect stochastic behavior.
& '.\.venv\Scripts\python.exe' validation\analyze_randomness.py --samples 4096

# Verify concurrent training feed.
& '.\.venv\Scripts\python.exe' validation\simulate_training.py --steps 4096 --batch-size 64 --image-pool-size 4 --scene-count 8
```

A researcher should preserve the resulting `normalization_stats.json`,
`validation/numerical_audit.json`, model configuration, scene-level split
manifest, and random seed with any training checkpoint or publication result.

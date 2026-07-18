# Buffer Format And Normalization

## EXR Layout

The ground-truth files are multipart OpenEXRs. Each `GT.exr` must be decoded
through the multipart `OpenEXR.File` API, not the legacy `OpenEXR.InputFile`
API. `InputFile` reads only the first part and silently omits the auxiliary
passes.

For example, `X:\dataset\paid\data\s_81f_0000\GT.exr` contains:

| EXR part | Array format | Meaning |
| --- | --- | --- |
| `ViewLayer.Combined` | `(H, W, 4)`, `float16` | Scene-linear Combined RGBA before compositing or denoising. |
| `ViewLayer.Denoising Albedo` | `(H, W, 3)`, `float16` | Diffuse base color without lighting or shading. |
| `ViewLayer.Denoising Normal` | three `(H, W)`, `float32` channels: `.X`, `.Y`, `.Z` | Surface-normal feature used by Cycles denoising. |
| `ViewLayer.Denoising Depth` | `(H, W)`, `float32` channel: `.Z` | Distance from the camera used by Cycles denoising. |

Blender documents Denoising Albedo as the diffuse base color without lighting
or shading, Denoising Normal as the surface-normal feature, and Denoising Depth
as distance from the camera. See the Blender [Passes documentation](https://docs.blender.org/manual/en/latest/render/layers/passes.html).

## Observed Sample Statistics

The following are finite-value ranges from `s_81f_0000/GT.exr`. They describe
one scene only and must not be used as fixed dataset-wide constants.

| Buffer | Min | P01 | Median | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined RGBA | 0.00128 | 0.03024 | 0.22717 | 1.00000 | 8.67969 |
| Denoising Albedo RGB | 0.01012 | 0.09131 | 0.40649 | 0.95898 | 9.00000 |
| Denoising Normal X | -0.99982 | -0.58689 | 0.58532 | 0.81083 | 0.99576 |
| Denoising Normal Y | -0.92704 | -0.39846 | -0.24250 | 0.91015 | 0.95731 |
| Denoising Normal Z | -0.99327 | -0.81347 | -0.53271 | 0.73797 | 0.88750 |
| Denoising Depth Z | 1.23422 | 2.15354 | 2.79907 | 5.03814 | 5.19479 |

## Recommended Model Inputs

Keep source data in its original EXR precision in the image pool: `float16`
for Combined and Albedo, `float32` for Normal and Depth. Convert to `float32`
only after patch extraction, immediately before normalization and model input.

### Combined RGB And Noisy RGB

Combined is scene-linear HDR radiance. It is not sRGB and is not bounded to
`[0, 1]`. Do not apply display transforms, tone mapping, or hard clipping.

Use the same transform for noisy RGB input and clean Combined RGB target:

```python
rgb = np.maximum(rgb, 0.0)
rgb = np.log1p(rgb / rgb_scale)
rgb = (rgb - rgb_mean) / rgb_std
```

Estimate `rgb_scale`, `rgb_mean`, and `rgb_std` once from a large random sample
of training pixels or patches. Save them with the training configuration.

## Frozen Training Statistics

`normalization_stats.json` was estimated from 256 seeded-random complete scenes,
with 8,192 sampled pixel positions per scene. The RGB estimate includes clean
Combined plus all four noisy renders. The resulting sample contains 31,457,280
RGB values, 6,291,456 albedo values, and 2,012,714 valid depth values.

These values are the active defaults in `PipelineConfig`:

| Buffer | Scale | Mean | Std |
| --- | ---: | ---: | ---: |
| Combined / noisy RGB after `log1p` | 1.0 | 0.1585799729 | 0.3196181754 |
| Denoising Albedo after `log1p` | 1.0 | 0.2576923494 | 0.2379018090 |
| Denoising Depth after `log1p` | 1.0 | 1.8944167629 | 0.9531672445 |

The statistics job found 84,438 invalid sampled depth source values. These are
expected to be represented by the depth-validity feature rather than included
in depth moment estimation.

Recompute the report with:

```powershell
& '.\.venv\Scripts\python.exe' validation\compute_normalization_stats.py --scene-count 256 --pixels-per-scene 8192
```

Verify the actual processing path against independently calculated reference
values with:

```powershell
& '.\.venv\Scripts\python.exe' validation\audit_numerics.py --stats normalization_stats.json
```

### Denoising Albedo

Albedo is linear material base color. It is usually near `[0, 1]`, but the
sample contains a valid value of `9.0`; therefore do not blindly clamp to 1.
Use a bounded HDR-safe transform consistent with RGB:

```python
albedo = np.maximum(albedo, 0.0)
albedo = np.log1p(albedo / albedo_scale)
albedo = (albedo - albedo_mean) / albedo_std
```

Calculate its global statistics separately from Combined RGB.

### Denoising Normal

Normals are signed vectors with components near `[-1, 1]`. Preserve that
orientation; do not shift them to `[0, 1]`. Normalize each valid vector after
conversion to `float32`:

```python
length = np.linalg.vector_norm(normal, axis=-1, keepdims=True)
normal = normal / np.maximum(length, 1e-6)
normal[length[..., 0] <= 1e-6] = 0.0
```

No dataset mean/std transform is normally needed after vector normalization.

### Denoising Depth

Depth is positive camera distance in Blender scene units. It is unbounded and
must retain cross-scene relative distance; do not normalize each image by its
own maximum.

```python
depth_valid = np.isfinite(depth) & (depth > 0.0)
depth = np.where(depth_valid, np.log1p(depth / depth_scale), 0.0)
depth = (depth - depth_mean) / depth_std
```

Estimate `depth_scale`, `depth_mean`, and `depth_std` globally. Include
`depth_valid` as a binary model-input channel if the dataset contains invalid,
transparent, or background depth values.

## Implementation Status

The image loader uses `OpenEXR.File` multipart decoding and loads all four EXR
parts. It preserves Combined and Albedo as `float16`, and Normal and Depth as
`float32`. The normalization stage remains responsible for converting extracted
patches to `float32` before applying the transforms above.

Each accepted patch becomes one training sample, rather than retaining all four
noisy renders. The postprocessor uses its seeded RNG to select one noisy SPP
variant and publishes a `ReadyPatch` with:

| ReadyPatch field | Contents |
| --- | --- |
| `low_spp` | Selected noisy Combined RGB, log-normalized `float32`, shape `(H, W, 3)`. |
| `ground_truth` | Clean Combined RGB target, log-normalized `float32`, shape `(H, W, 3)`. |
| `auxiliary_buffers` | Normalized `Denoising Albedo`, normalized normal X/Y/Z, normalized `Denoising Depth.Z`, and `Denoising Depth.Z.Valid`. |
| `noisy_variant_index` | Index of the selected source SPP render, retained for traceability. |

The training consumer obtains only this group through `TrainingPatchProvider`.
# demosaic

Joint Bayer demosaicing and denoising in linear camera RGB, with physical noise
conditioning, a pretrained DRUNet trunk, frozen DINOv3 context and tiled 16-bit output.

**Use V120 Small for general inference.** It scores 37.04008 dB on the fixed
427-photo FP32 benchmark and has verified 102MP RGB16 exports. Fine foliage, weak
mesh, neon and dark-field mottle remain weaknesses. The 100MP-in-10-seconds
speed target is still unmet. With cached TensorRT FP16 engines, 1152-pixel tiles
and `--trt-fp16-encoder`, V120 restored the 102 MP platform frame in **12.89 s**
(15.40 s through the linear TIFF). Compact Bayer input assembly reproduces the earlier
16-bit outputs. The encoder option itself moved fixed-photo PSNR by −0.00002 dB.
Against the 512-pixel quickstart, the throughput profile gained 0.178 dB on 64 two-stop
highlight edits and lost 0.018 dB at ISO100. Keep 512 pixels for low-noise detail and weak mesh.
[GB10 speed and native crops](docs/gb10-bayer-inputs.md) · [Encoder precision](docs/gb10-encoder-precision.md) · [Tile quality](docs/gb10-tile-geometry.md)

[Model choices and tradeoffs](docs/current-model.md) ·
[PSNR history and camera coverage](docs/performance-history.md) ·
[Research status](docs/experiments.md) · [All documentation](docs/index.md)

**Use Corpus 100k for highlight editing.** With cached FP16 engines and
`--linear-headroom auto`, it scores 25.78 dB at −2 EV on the fixed 427 photos.
Add `--neutral-highlights` for white subjects with color casts. It reaches
**26.54 dB** there and gains 0.97 dB on 192 overlapping-tile photos.
It can turn blue sky gray, so the edit is opt-in.
For low-noise, partly clipped backgrounds, `--partial-clipping` gained 0.164 dB on 128 ISO100 photos with V120. It can shift a white backdrop toward pink. [Native examples](docs/partial-clipping.md#native-exact-reference-comparisons)
[Native gains and losses](docs/neutral-highlights.md) · [Other highlight options](docs/clipped-context.md)
Corpus restores the same 102 MP frame in 13.09 s at 1152 pixels. [Full-frame timings](docs/gb10-bayer-inputs.md#full-frame-speed)

## Setup and inference

Linux, Python 3.12+, `uv` and a CUDA 13-compatible NVIDIA driver are required for
the lockfile. DINOv3 requires approved Hugging Face access through `HF_TOKEN`.

```bash
source scripts/env.sh
uv sync --extra dev
uv run demosaic infer /mnt/external/demosaic/models/v120-final20000.pt photo.raf \
  /mnt/external/demosaic/output/photo-linear.tiff \
  --preview /mnt/external/demosaic/output/photo-srgb.tiff \
  --shot 0.001 --read 0.000001 \
  --tile 512 --overlap 64 --batch-size 4 --precision float16 --fused-vst
```

For faster repeat exports, install TensorRT 11 and add `--tensorrt-cache .cache/tensorrt`.
For the throughput profile, use `--tile 1152 --overlap 64 --batch-size 1 --trt-fp16-encoder`. [Setup and first-run cost](docs/v120-tensorrt.md#run-it)
Use noise coefficients appropriate to your camera and input. For known ADC-only mosaics,
`--adc-detail --shot 0 --read 0` improves fixed-panel PSNR by 0.233 dB with V120 and 0.194 dB with Corpus. [Native comparisons](docs/adc-detail.md)
[Usage and noise conditioning](docs/usage.md) · [Editable DNG and JPEG export](docs/dng-export.md) ·
[Optional detail stages](docs/current-model.md#experimental-detail-components) ·
[Hot-pixel repair](docs/hot-pixel-clusters.md)

## Representative 100% crops

Each triplet shows noisy Malvar → restoration → exact GT with one color transform.
Bark uses native RGGB ROI `[48,48,160,160]` and V120 EMA SHA256
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.

Bark at ISO12800, shot/read 0.00256/2.62144e−5, display ×1. [Source and rendering](docs/v120-v121-primary.md#native-exact-gt-triplets).

![Bark, noisy, V120, exact synthetic GT](docs/images/v120-v121-primary-v1/crop-801b668c1c29105a.png)

Shell at ×4 exposure, shot/read 0.00008/2.56e−8, display ×0.25. Native BGGR ROI
`[432, 40, 160, 160]`, Corpus 100k EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`.
The optional highlight edit reduces the pink cast. [Source and rendering](docs/neutral-highlights.md#native-exposure-edits)

![Noisy shell, Corpus 100k with neutral highlights, exact pre-clipping GT](docs/images/neutral-highlights-v1/corpus-gain-triplet.png)

The standing real-photo tests include sky, building, foliage and coarse fence
in the [GFX100S scene](docs/gfx-qualitative.md), plus the difficult
[green cab mesh](docs/gfx-green-mesh.md). Separate ISO100 captures are qualitative
references, not exact GT. The [Q2/Sony/GFX50R gallery](docs/cross-camera-qualitative.md)
compares V120 and Corpus with both RawNIND variants and shows native crops from both export profiles.
An experimental 64-pixel Bayer fit makes both cab wire directions clearer.
The native nominal ISO6400 comparison uses shot/read `0.00128/6.5536e-6`
and display ×16. The ISO100 panel is a separate AHD reference.
[Crop fit, checkpoint and gap controls](docs/bayer-carrier-scale.md).

![Right cab, distant Bayer gate, 64-pixel fit and independent ISO100 AHD](docs/images/bayer-carrier-scale-v1/cab-right-native-comparison.png)

## Development

Reusable data, losses, checkpoints and evaluation live in `demosaic.experiments`;
model choices and composed detail stages live in `demosaic.models`.

```bash
uv sync --extra dev --extra nonlocal
uv run demosaic-experiment models
PYTHONPATH=.:src:scripts uv run pytest -q
```

[Architecture](docs/architecture.md) · [Experiment workflow](docs/experiments.md#running-an-experiment) ·
[Training pipeline](docs/training-pipeline.md) · [Training scale and runtime review](docs/training-scale-pipeline-review-2026-11-17.md)

For research findings, use the [experiment index](docs/experiments.md) and linked
reports. Historical decisions belong in the [diary](diary/index.md).
[Documentation maintenance](docs/documentation-maintenance.md) · [Storage](docs/storage.md).

# demosaic

Joint Bayer demosaicing and denoising in linear camera RGB, with physical noise
conditioning, a pretrained DRUNet trunk, frozen DINOv3 context and tiled 16-bit output.

**Use Corpus 100k EMA for general restoration.** It improves 423 of 427 fixed
photos over its V120 parent, including all seven noise and exposure condition
means. Known-camera measured CFA rises 0.02436 dB. V120 leads by 0.03046 dB
on unseen cameras and retains a better gradient on a clipped yellow dahlia.
Fine cab crossings remain incomplete and dark backgrounds can look mottled.
The quickstart uses 512-pixel tiles and native DINO context. For underexposed mesh or smooth shading, add the [scene-detail option](docs/scene-detail.md).
[Matched scores and native comparisons](docs/full-corpus-long100k.md#broader-evaluation) · [Native 102 MP timing and image quality](docs/native-corpus-100k.md#update-5000)

[Model choices and tradeoffs](docs/current-model.md) ·
[PSNR history and camera coverage](docs/performance-history.md) ·
[Research status](docs/experiments.md) · [All documentation](docs/index.md)

**For highlight editing**, enable linear headroom. With cached FP16 engines and
`--linear-headroom auto`, it scores 25.78 dB at −2 EV on the fixed 427 photos.
Add `--neutral-highlights` for white subjects with color casts. It reaches
**26.54 dB** there and gains 0.97 dB on 192 overlapping-tile photos.
It can turn blue sky gray, so the edit is opt-in.
For low-noise, partly clipped backgrounds, `--partial-clipping` gained 0.164 dB on 128 ISO100 photos with V120. It can shift a white backdrop toward pink. [Native examples](docs/partial-clipping.md#native-exact-reference-comparisons)
[Native gains and losses](docs/neutral-highlights.md) · [Other highlight options](docs/clipped-context.md)
The experimental `--fast-scene-detail` preset bins most of the sensor frame. It loses **3.50 dB** on matched photographs, including visible damage to rails and brickwork, at 8.23–8.53 s median per 102 MP export. [Full timings, outliers and native comparisons](docs/fast-scene-102.md)

## Setup and inference

Linux, Python 3.12+, `uv` and a CUDA 13-compatible NVIDIA driver are required for
the lockfile. DINOv3 requires approved Hugging Face access through `HF_TOKEN`.

```bash
source scripts/env.sh
uv sync --extra dev
uv run demosaic infer /mnt/external/demosaic/models/corpus-100k.pt photo.raf \
  /mnt/external/demosaic/output/photo-linear.tiff \
  --preview /mnt/external/demosaic/output/photo-srgb.tiff \
  --shot 0.001 --read 0.000001 \
  --tile 512 --overlap 64 --batch-size 4 --precision float16 --fused-vst
```

For faster repeat exports, install TensorRT 11 and add `--tensorrt-cache .cache/tensorrt`.
For the 10 s budget, the [native 5k checkpoint and command](docs/native-corpus-100k.md#update-5000) gained 1.85 dB over fast Corpus on matched 102 MP photo windows and exported four RAWs twice each in 8.98–9.37 s. Fine cab mesh remains weak. [Mixed output on Hasselblad and clipped highlights](docs/native-output-precision.md) · [First-run setup](docs/v120-tensorrt.md#run-it)
Use noise coefficients appropriate to your camera and input. For known ADC-only mosaics,
`--adc-detail --shot 0 --read 0` improves fixed-panel PSNR by 0.233 dB with V120 and 0.194 dB with Corpus. [Native comparisons](docs/adc-detail.md)
[Usage and noise conditioning](docs/usage.md) · [Editable DNG and JPEG export](docs/dng-export.md) ·
[Optional detail stages](docs/current-model.md#experimental-detail-components) ·
[Hot-pixel repair](docs/hot-pixel-clusters.md)

## Representative 100% crops

Each triplet shows noisy Malvar → restoration → exact GT with one color transform.
The railway crop uses native RGGB ROI
`[48,48,160,160]`, ISO12800 shot/read 0.00256/2.62144e−5 and display ×1.
Both examples use the Corpus 100k EMA hash below. [Railway source and rendering](docs/full-corpus-long100k.md#fixed-photo-native-evidence)

![Railway, noisy, Corpus 100k, exact synthetic GT](docs/images/full-corpus-long100k-primary-v1/2047006d0bc8-iso12800-prior-triplet.png)

Shell at ×4 exposure, shot/read 0.00008/2.56e−8, display ×0.25. Native BGGR ROI
`[432, 40, 160, 160]`, Corpus 100k EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`.
The optional highlight edit reduces the pink cast. [Source and rendering](docs/neutral-highlights.md#native-exposure-edits)

![Noisy shell, Corpus 100k with neutral highlights, exact pre-clipping GT](docs/images/neutral-highlights-v1/corpus-gain-triplet.png)

The standing real-photo tests include sky, building, foliage and coarse fence
in the [GFX100S scene](docs/gfx-qualitative.md), plus the difficult
[green cab mesh](docs/gfx-green-mesh.md). Separate ISO100 captures are qualitative
references, not exact GT. The [Q2/Sony/GFX50R gallery](docs/cross-camera-qualitative.md)
compares V120 and Corpus with both RawNIND variants and shows native crops from both export profiles.
For this underexposed cab, add `--scene-detail` after installing `uv sync --extra dev --extra eval`.
Both diagonals become easier to see on the right and the platform sky is more even.
Some crossings remain weak and the method can extend a wire into a gap.
DSCF3842, ROI [1026,6449,160,160], same Corpus EMA, shot/read 0.00128/6.5536e−6,
RAW display ×16. DSCF3835 ISO100 is an independent reference. [Native review and exact-target tests](docs/scene-detail.md)

![Noisy cab, Corpus 100k, scene detail, independent ISO100 AHD reference](docs/images/scene-detail-v2/cab-readme.png)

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

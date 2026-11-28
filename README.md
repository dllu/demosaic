# demosaic

Joint Bayer demosaicing and denoising in linear camera RGB, with physical noise
conditioning, a pretrained DRUNet trunk, frozen DINOv3 context and tiled 16-bit output.

**Use V120 Small for general inference.** It scores 37.04008 dB on the fixed
427-photo FP32 benchmark and has verified 102MP RGB16 exports. Fine foliage, weak
mesh, neon and dark-field mottle remain weaknesses. The 100MP-in-10-seconds
speed target is still unmet. On the GB10, V120 restores the 102 MP platform
frame in **17.04 s with cached TensorRT FP16 engines**. The FP32 input and output
kernels save 9.82% of the paired tile loop with identical RGB16 output.
The optional FP32 highlight guard took 50.92 s in its timed run and differed
from IEEE FP32 by 0.054 DN16 RMS near saturation.
[TensorRT setup](docs/v120-tensorrt.md#run-it) · [Timing, fixed panels and native crops](docs/drunet-output-speed.md)

[Model choices and tradeoffs](docs/current-model.md) ·
[PSNR history and camera coverage](docs/performance-history.md) ·
[Research status](docs/experiments.md) · [All documentation](docs/index.md)

**Use Corpus 100k for highlight editing.** With `--linear-headroom auto`,
it scores 25.78 dB against the original scene at −2 EV, ahead of V120 on
415/427 photos. Optional clipped-tile bypass reaches 25.93 dB there, with mixed
results under different camera color responses. [Transfer test](docs/clipped-context.md#transfer-across-camera-color-responses)
V120 handles unseen cameras and the dahlia crop better. [Headroom comparison](docs/v120-linear-headroom.md#choosing-a-model-for-highlight-editing)
The cached TensorRT path also restores this 102 MP frame with Corpus 100k in
16.94 s. Its two-stop recovery score changes by −0.00060 dB versus eager FP16.
[Corpus 100k timings and native crops](docs/drunet-output-speed.md#combined-input-and-output-convolutions) ·
[Checkpoint and fixed-panel scores](docs/full-corpus-long100k.md).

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
[Setup and first-run cost](docs/v120-tensorrt.md#run-it)
Use noise coefficients appropriate to your camera and input. For known ADC-only mosaics,
`--adc-detail --shot 0 --read 0` improves fixed-panel PSNR by 0.233 dB with V120 and 0.194 dB with Corpus. [Native comparisons](docs/adc-detail.md)
[Usage and noise conditioning](docs/usage.md) · [Editable DNG and JPEG export](docs/dng-export.md) ·
[Optional detail stages](docs/current-model.md#experimental-detail-components) ·
[Hot-pixel repair](docs/hot-pixel-clusters.md)

## Representative 100% crops

Both triplets show noisy Malvar → restoration → exact GT at native RGGB ROI
`[48,48,160,160]`, with shared white balance and matrix. Bark uses V120 EMA SHA256
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.

Bark at ISO12800, shot/read 0.00256/2.62144e−5, display ×1. [Source and rendering](docs/v120-v121-primary.md#native-exact-gt-triplets).

![Bark, noisy, V120, exact synthetic GT](docs/images/v120-v121-primary-v1/crop-801b668c1c29105a.png)

Dahlia exposed at ×4, shot/read 0.00008/2.56e−8, display ×0.25 against the original clean scene.
Corpus 100k EMA `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`
uses `--skip-clipped-context --linear-headroom auto`. Decode the TIFF with its recorded scale.
[Source and native comparison](docs/clipped-context.md#what-the-native-crops-show).

![Noisy dahlia, Corpus 100k TIFF with highlight bypass, exact pre-clipping GT](docs/images/clipped-context-v1/corpus-dahlia-triplet.png)

The standing real-photo tests include sky, building, foliage and coarse fence
in the [GFX100S scene](docs/gfx-qualitative.md), plus the difficult
[green cab mesh](docs/gfx-green-mesh.md). Separate ISO100 captures are qualitative
references, not exact GT. The [Q2/Sony/GFX50R gallery](docs/cross-camera-qualitative.md)
currently covers V104/V114/V115; newer models have not been published on that panel.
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
